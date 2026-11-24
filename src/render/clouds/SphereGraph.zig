//! The sphere-graph light's state on the GPU (shaders/clouds/sphere_graph.slang): the
//! spheres of the bench's clouds in the bench frame, placed by the host; their cells,
//! which shaders/modes/cloud_cells.slang's kernels measure as the spheres move; what
//! each frame's solve (shaders/modes/cloud_bench_spheres.slang) writes for them, whose
//! unknowns are kept from frame to frame; and the method's two tables, the sun's
//! correction and the forward series. `solve` runs a frame's share of it.

const SphereGraph = @This();

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../../gpu.zig");
const uniforms = @import("../uniforms.zig");
const scene = @import("../scene.zig");
const CloudBench = @import("../CloudBench.zig");
const Cascades = @import("Cascades.zig");

spheres: gpu.Buffer,
/// The cells as the shaders name them: per sphere its cells and its neighbours, the
/// neighbours, per cell its statics and its ranges, and the faces and exchanges those
/// range over.
sphere_cells: gpu.Buffer,
neighbours: gpu.Buffer,
cells: gpu.Buffer,
ranges: gpu.Buffer,
faces: gpu.Buffer,
exchange: gpu.Buffer,
/// How much of each list is claimed, the cells first, and the group counts of the
/// dispatches that run a thread to a cell or to a row of its unknowns.
counters: gpu.Buffer,
arguments: gpu.Buffer,
/// What the cells' kernels hand one another while they measure: per cell its equations,
/// its exposed points' sums, its solve and the cells it exchanges light with, and per
/// face what crosses it.
blocks: gpu.Buffer,
sums: gpu.Buffer,
solves: gpu.Buffer,
couplings: gpu.Buffer,
exchanged: gpu.Buffer,
/// Per sphere and line of its disc towards the sun, the clouds' chord past the
/// sphere, and per cell what the frame gives its equations: both written each frame.
chords: gpu.Buffer,
deposits: gpu.Buffer,
/// The unknowns: a sweep reads `solution[latest]` and writes the other.
solution: [2]gpu.Buffer,
latest: u1,
/// Whether the unknowns are zero, as when the cells have just been built.
cold: bool,
/// What the cells were built for, or null before the first build.
built: ?CellKey,
/// Counts the times the spheres or their cells have changed.
generation: u64,
/// What the deposits were last gathered for, and the frames the sweeps still run for.
solved: ?SolveKey,
settling: u32,
kernels: Kernels,
/// The sun's correction for the `walls` exchange, then for `through`.
sun_tables: [2]gpu.Texture,
series: gpu.Texture,
/// Filled by the first frame that solves.
series_baked: bool,
/// The spheres as last uploaded, of which `shared.counts[0]` are in use, and the least
/// and the greatest corner of the box about them.
placed: [sphere_count_max][4]f32,
bounds: [2][3]f32,
/// What the kernels share, as the shaders' `graph` holds it.
shared: uniforms.SphereGraphUniforms,

/// Every sphere of the clouds at most, and every cell.
const sphere_count_max = 1024;
const cell_count_max = 4096;
/// The room of the lists the cells' kernels fill, per sphere or per cell on average.
const neighbours_per_sphere = 32;
const faces_per_cell = 8;
const exchanges_per_cell = 64;
/// shaders/clouds/sphere_graph.slang's: a field's monomials to the second order and to
/// the first, the sky's harmonics, a cell's rows in the solve's buffers (GRAPH_UNKNOWNS)
/// and the sun's and the sky's numbers in them, GRAPH_ROW_VALUES, GRAPH_CELL_STATICS,
/// RANGE_VALUES, GRAPH_FACE_VALUES and COUNTERS.
const basis = 10;
const linear = 4;
const harmonics = 9;
pub const unknowns = 7;
const sun_rows = basis + 1;
const sky_rows = linear + 1;
const row_values = 3;
pub const cell_values = 1 + sun_rows * row_values + (sky_rows * harmonics + 3) / 4;
const range_values = 5;
const face_values = 1 + sun_rows * row_values + sky_rows;
const counter_count = 5;
/// shaders/modes/cloud_cells.slang's SUM_VALUES, SOLVE_VALUES, EXCHANGES_MAX and
/// EXCHANGE_VALUES.
const sum_values = basis + 1 + linear * harmonics + harmonics;
const solve_values = sun_rows * basis + sky_rows * linear + 1;
const exchanges_max = 128;
const exchange_values = basis + 2;
/// The group counts' bytes in `arguments`, per dispatch.
const argument_size = 3 * @sizeOf(u32);
/// Where `arguments` holds the group counts of a dispatch a thread to a cell, and of
/// one a thread to a row of a cell's unknowns.
const cell_arguments = 0;
const row_arguments = argument_size;
/// TABLE_NODES in shaders/clouds/sphere_light.slang.
const table_nodes = 24;
/// The sun's correction per exchange, written by python/clouds/sphere_graph_table.py:
/// f16, the transport depth towards the sun fastest, then the depth past the point,
/// the solve's value, and its slope.
const tables = [2][]const u8{ @embedFile("../sphere_graph_sun_table_walls.f16"), @embedFile("../sphere_graph_sun_table_through.f16") };
/// The forward series' texels over the optical depth and the angle.
pub const series_size = [2]u32{ 256, 128 };

comptime {
    for (tables) |table| assert(table.len == table_nodes * table_nodes * table_nodes * table_nodes * @sizeOf(f16));
}

/// A cloud's spheres in its own frame, and where its volume lies.
pub const Cluster = struct {
    spheres: []const [4]f32,
    volume: uniforms.CloudBenchVolumeUniforms,
    scale: f32,
};

/// What the cells are built of: the spheres, by the count of their uploads, the
/// cloud's transport extinction per bench unit, the cells' cap, and how a fan's ray
/// meets a sphere.
const CellKey = struct { spheres: u64, transport: f32, depth_cap: f32, exchange_through: bool };

pub fn init(device: gpu.Device) gpu.Kernel.LayoutError!SphereGraph {
    const written: gpu.Buffer.Usage = .{ .shader_resource = true, .unordered_access = true };
    // Read back by `save`.
    const saved: gpu.Buffer.Usage = .{ .shader_resource = true, .unordered_access = true, .copy_source = true };
    var buffers: Buffers = undefined;
    var made: usize = 0;
    errdefer inline for (@typeInfo(Buffers).@"struct".field_names, 0..) |name, index| {
        if (index < made) @field(buffers, name).deinit();
    };
    inline for (@typeInfo(Buffers).@"struct".field_names) |name| {
        const face_count = cell_count_max * faces_per_cell;
        @field(buffers, name) = switch (@field(std.meta.FieldEnum(Buffers), name)) {
            .spheres => try initBuffer(device, sphere_count_max, [4]f32, .{ .shader_resource = true, .copy_source = true, .copy_destination = true }, "sphere graph spheres"),
            .sphere_cells => try initBuffer(device, sphere_count_max, [4]u32, written, "sphere graph sphere cells"),
            .neighbours => try initBuffer(device, sphere_count_max * neighbours_per_sphere, u32, written, "sphere graph neighbours"),
            .cells => try initBuffer(device, cell_count_max * cell_values, [4]f32, saved, "sphere graph cells"),
            .ranges => try initBuffer(device, cell_count_max * range_values, u32, written, "sphere graph ranges"),
            .faces => try initBuffer(device, face_count * face_values, [4]f32, written, "sphere graph faces"),
            .exchange => try initBuffer(device, cell_count_max * exchanges_per_cell * unknowns, [4]f32, written, "sphere graph exchange"),
            .counters => try initBuffer(device, counter_count, u32, saved, "sphere graph counters"),
            .arguments => try initBuffer(device, 2 * argument_size / @sizeOf(u32), u32, .{ .unordered_access = true, .indirect_arguments = true }, "sphere graph arguments"),
            .blocks => try initBuffer(device, cell_count_max * basis * basis, f32, written, "sphere graph blocks"),
            .sums => try initBuffer(device, cell_count_max * sum_values, f32, written, "sphere graph sums"),
            .solves => try initBuffer(device, cell_count_max * solve_values, f32, written, "sphere graph solves"),
            .couplings => try initBuffer(device, face_count * basis * basis, f32, written, "sphere graph couplings"),
            .exchanged => try initBuffer(device, cell_count_max * exchanges_max * exchange_values, f32, written, "sphere graph exchanged"),
            .chords => try initBuffer(device, sphere_count_max * scene.CloudBench.graph_lines_max, f32, written, "sphere graph chords"),
            .deposits, .solution_a, .solution_b => try initBuffer(device, cell_count_max * unknowns, [4]f32, saved, "sphere graph " ++ name),
        };
        made += 1;
    }
    var sun_tables: [2]gpu.Texture = undefined;
    var uploaded_tables: usize = 0;
    errdefer for (sun_tables[0..uploaded_tables]) |table| table.deinit();
    for (&sun_tables, tables) |*texture, table| {
        texture.* = try initSunTable(device, table);
        uploaded_tables += 1;
    }
    const series: gpu.Texture = try .init(device, .{
        .kind = .@"2d",
        .format = .r32_float,
        .width = series_size[0],
        .height = series_size[1],
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "sphere graph series",
    });
    errdefer series.deinit();
    const kernels: Kernels = try .init(device);
    return .{
        .spheres = buffers.spheres,
        .sphere_cells = buffers.sphere_cells,
        .neighbours = buffers.neighbours,
        .cells = buffers.cells,
        .ranges = buffers.ranges,
        .faces = buffers.faces,
        .exchange = buffers.exchange,
        .counters = buffers.counters,
        .arguments = buffers.arguments,
        .blocks = buffers.blocks,
        .sums = buffers.sums,
        .solves = buffers.solves,
        .couplings = buffers.couplings,
        .exchanged = buffers.exchanged,
        .chords = buffers.chords,
        .deposits = buffers.deposits,
        .solution = .{ buffers.solution_a, buffers.solution_b },
        .latest = 0,
        .cold = true,
        .built = null,
        .generation = 0,
        .solved = null,
        .settling = 0,
        .kernels = kernels,
        .sun_tables = sun_tables,
        .series = series,
        .series_baked = false,
        .placed = undefined,
        .bounds = @splat(@splat(0)),
        .shared = .{
            .counts = .{ 0, cell_count_max, 0, 0 },
            .capacities = .{ sphere_count_max * neighbours_per_sphere, cell_count_max * faces_per_cell, cell_count_max * exchanges_per_cell, 0 },
        },
    };
}

/// The buffers `init` makes, in the order it makes them.
const Buffers = struct {
    spheres: gpu.Buffer,
    sphere_cells: gpu.Buffer,
    neighbours: gpu.Buffer,
    cells: gpu.Buffer,
    ranges: gpu.Buffer,
    faces: gpu.Buffer,
    exchange: gpu.Buffer,
    counters: gpu.Buffer,
    arguments: gpu.Buffer,
    blocks: gpu.Buffer,
    sums: gpu.Buffer,
    solves: gpu.Buffer,
    couplings: gpu.Buffer,
    exchanged: gpu.Buffer,
    chords: gpu.Buffer,
    deposits: gpu.Buffer,
    solution_a: gpu.Buffer,
    solution_b: gpu.Buffer,
};

pub fn deinit(graph: *SphereGraph) void {
    graph.kernels.deinit();
    graph.series.deinit();
    for (graph.sun_tables) |table| table.deinit();
    for (graph.solution) |solution| solution.deinit();
    inline for (.{ "deposits", "chords", "exchanged", "couplings", "solves", "sums", "blocks", "arguments", "counters", "exchange", "faces", "ranges", "cells", "neighbours", "sphere_cells", "spheres" }) |name| @field(graph, name).deinit();
    graph.* = undefined;
}

/// A 3D texture holding `table`, one of `tables`.
fn initSunTable(device: gpu.Device, table: []const u8) gpu.Error!gpu.Texture {
    const size = [3]u32{ table_nodes, table_nodes, table_nodes * table_nodes };
    const texture: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .r16_float,
        .width = size[0],
        .height = size[1],
        .depth_or_layers = size[2],
        .usage = .{ .shader_resource = true, .copy_destination = true },
        .label = "sphere graph sun table",
    });
    errdefer texture.deinit();
    try texture.upload(device, .{ .x = 0, .y = 0, .z = 0, .width = size[0], .height = size[1], .depth = size[2] }, table, size[0] * @sizeOf(f16));
    return texture;
}

fn initBuffer(device: gpu.Device, count: u64, comptime Element: type, usage: gpu.Buffer.Usage, label: [*:0]const u8) gpu.Error!gpu.Buffer {
    return .init(device, .{ .size = count * @sizeOf(Element), .element_size = @sizeOf(Element), .usage = usage, .memory = .device, .label = label }, null);
}

/// Where the point `q` of a volume's own frame lies in the bench frame, the volume
/// scaled by `scale` about its pivot and turned and shifted as `volume` says
/// (shaders/shared/uniforms.slang's CloudBenchVolumeUniforms).
fn benchPosition(volume: *const uniforms.CloudBenchVolumeUniforms, scale: f32, q: [3]f32) [3]f32 {
    const pivot = [3]f32{ volume.turn[2], volume.grid_min[1], volume.turn[3] };
    var rel: [3]f32 = undefined;
    for (&rel, q, pivot) |*r, at, p| r.* = scale * (at - p);
    const c = volume.turn[0];
    const n = volume.turn[1];
    return .{
        c * rel[0] + n * rel[2] + pivot[0] + volume.shift[0],
        rel[1] + pivot[1] + volume.shift[1],
        c * rel[2] - n * rel[0] + pivot[2] + volume.shift[2],
    };
}

/// The globals of shaders/clouds/sphere_graph.slang, clouds/sphere_light.slang and the
/// light's kernels, named as declared there.
pub const Global = enum {
    graph,
    graph_spheres,
    graph_sphere_cells,
    graph_sphere_cells_target,
    graph_cells,
    graph_cells_target,
    graph_ranges,
    graph_ranges_target,
    graph_faces,
    graph_faces_target,
    graph_exchange,
    graph_exchange_target,
    graph_neighbours,
    graph_neighbours_target,
    graph_counters,
    graph_counters_target,
    graph_arguments,
    graph_blocks,
    graph_sums,
    graph_solves,
    graph_couplings,
    graph_exchanged,
    graph_chords,
    graph_chords_target,
    graph_deposits,
    graph_deposits_target,
    graph_solution,
    graph_solution_target,
    graph_sun_table,
    graph_series,
    graph_series_target,
};
pub const Params = std.EnumArray(Global, ?gpu.Kernel.Param);

/// The light's globals that `kernel` declares.
pub fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    if (params.get(.graph) != null) try kernel.checkLayout(uniforms.SphereGraphUniforms, "graph");
    return params;
}

/// What `global` binds.
pub fn resource(graph: *const SphereGraph, global: Global) gpu.CommandList.Binding.Resource {
    return switch (global) {
        .graph => .{ .data = std.mem.asBytes(&graph.shared) },
        .graph_spheres => .{ .buffer = graph.spheres },
        .graph_sphere_cells, .graph_sphere_cells_target => .{ .buffer = graph.sphere_cells },
        .graph_cells, .graph_cells_target => .{ .buffer = graph.cells },
        .graph_ranges, .graph_ranges_target => .{ .buffer = graph.ranges },
        .graph_faces, .graph_faces_target => .{ .buffer = graph.faces },
        .graph_exchange, .graph_exchange_target => .{ .buffer = graph.exchange },
        .graph_neighbours, .graph_neighbours_target => .{ .buffer = graph.neighbours },
        .graph_counters, .graph_counters_target => .{ .buffer = graph.counters },
        .graph_arguments => .{ .buffer = graph.arguments },
        .graph_blocks => .{ .buffer = graph.blocks },
        .graph_sums => .{ .buffer = graph.sums },
        .graph_solves => .{ .buffer = graph.solves },
        .graph_couplings => .{ .buffer = graph.couplings },
        .graph_exchanged => .{ .buffer = graph.exchanged },
        .graph_chords, .graph_chords_target => .{ .buffer = graph.chords },
        .graph_deposits, .graph_deposits_target => .{ .buffer = graph.deposits },
        .graph_solution => .{ .buffer = graph.solution[graph.latest] },
        .graph_solution_target => .{ .buffer = graph.solution[graph.latest ^ 1] },
        // Bound before the first build to whichever: nothing reads it by then.
        .graph_sun_table => .{ .texture = graph.sun_tables[@intFromBool(if (graph.built) |built| built.exchange_through else false)] },
        .graph_series, .graph_series_target => .{ .texture = graph.series },
    };
}

/// A build of the cells: shaders/modes/cloud_cells.slang's entries in the order they
/// run, each one thread or a thread to a sphere or to a cell.
const cell_steps = [_]struct { entry: [*:0]const u8, over: enum { once, spheres, cells }, lap: []const u8 }{
    .{ .entry = "place_cells", .over = .once, .lap = "cells: sites" },
    .{ .entry = "list_neighbours", .over = .spheres, .lap = "cells: neighbours" },
    .{ .entry = "measure_volumes", .over = .cells, .lap = "cells: volumes" },
    .{ .entry = "measure_faces", .over = .cells, .lap = "cells: faces" },
    .{ .entry = "measure_fans", .over = .cells, .lap = "cells: fans" },
    .{ .entry = "solve_cells", .over = .cells, .lap = "cells: inverses" },
    .{ .entry = "fold_faces", .over = .cells, .lap = "cells: fold faces" },
    .{ .entry = "fold_exchanges", .over = .cells, .lap = "cells: fold exchanges" },
};

/// The light's kernels: those that measure its cells, in `cell_steps`' order, and those
/// of a frame's solve (shaders/modes/cloud_bench_spheres.slang).
const Kernels = struct {
    cells: [cell_steps.len]CloudBench.Kernel,
    chords: CloudBench.Kernel,
    deposits: CloudBench.Kernel,
    sweep: CloudBench.Kernel,
    series: CloudBench.Kernel,

    const solve_entries = .{ .chords = "measure_chords", .deposits = "gather_deposits", .sweep = "sweep", .series = "bake_series" };

    fn init(device: gpu.Device) gpu.Kernel.LayoutError!Kernels {
        var kernels: Kernels = undefined;
        var measured: usize = 0;
        errdefer for (kernels.cells[0..measured]) |kernel| kernel.deinit();
        for (&kernels.cells, cell_steps) |*kernel, step| {
            kernel.* = try .init(device, "modes/cloud_cells", step.entry, &.{});
            measured += 1;
        }
        var solved: usize = 0;
        errdefer inline for (@typeInfo(@TypeOf(solve_entries)).@"struct".field_names, 0..) |name, index| {
            if (index < solved) @field(kernels, name).deinit();
        };
        inline for (@typeInfo(@TypeOf(solve_entries)).@"struct".field_names) |name| {
            @field(kernels, name) = try .init(device, "modes/cloud_bench_spheres", @field(solve_entries, name), &.{});
            solved += 1;
        }
        return kernels;
    }

    fn deinit(kernels: Kernels) void {
        inline for (@typeInfo(@TypeOf(solve_entries)).@"struct".field_names) |name| @field(kernels, name).deinit();
        for (kernels.cells) |kernel| kernel.deinit();
    }
};

/// What a frame's deposits are made of: the light, which of the sun and the sky are on,
/// the sun's lines a sphere, and the cells, by the count of their builds.
const SolveKey = struct { light: CloudBench.LightKey, sun: bool, sky: bool, lines: u32, cells: u64 };

/// The frames that sweep once the deposits have changed: two frames' sweeps bring the
/// unknowns of another sun within a thousandth of converged
/// (docs/research/20261124-sphere-light-scaling.md), and with no change none are due.
const settle_frames = 2;

/// The sweeps a frame takes whose unknowns start from nothing, as when the cells have
/// just been built: what the most finely cut cells need to come within a hundredth of
/// converged (docs/research/20261121-sphere-graph-light.md).
const cold_sweeps = 256;

/// One minus the mean cosine of the droplets' phase past the first scatter
/// (shaders/atmosphere/phase.slang's `cloud_phase_mean_cosine(true)`): the share of
/// the cloud's extinction that is its transport extinction.
fn transportShare() f64 {
    const diameter = 8.0;
    const g_hg = 0.91;
    const g = @exp(-2.20679 / (diameter + 3.91029) - 0.428934);
    const alpha = @exp(3.62489 - 8.29288 / (diameter + 5.52825));
    const draine = g * (1.0 + alpha * (3.0 + 2.0 * g * g) / 5.0) / (1.0 + alpha * (1.0 + 2.0 * g * g) / 3.0);
    const w_draine = @exp(-0.599085 / (diameter - 0.641583) - 0.665888);
    return 1.0 - (g_hg + w_draine * (draine - g_hg));
}

/// The light's share of the frame `run` records: the cells anew where `clusters`'
/// spheres or the cloud's extinction have changed; the spheres' lists in `cascades`,
/// about `camera` in the bench frame, the clouds' surfaces within `reach` of their
/// spheres'; and, where `light`, the cells or the solve's settings have changed, the
/// sun's deposit, the sky's light and the sweeps that follow, from the unknowns the
/// last frame left.
pub fn solve(graph: *SphereGraph, run: CloudBench.Run, cascades: *Cascades, clusters: []const Cluster, light: CloudBench.LightKey, reach: f32, camera: [3]f32) gpu.Error!void {
    const bench = &run.frame.cloud_bench;
    const transport: f32 = @floatCast(transportShare() * bench.medium[0] * bench.origin[3]);
    const flags: uniforms.CloudBenchFlags = @bitCast(bench.options[2]);
    cascades.follow(camera);
    cascades.uniforms.edge[1] = reach;
    var source: Cascades.ListKey.Source = .{ .spheres = graph.generation, .measured = true, .transport = transport, .blend_across = flags.graph_blend_across };
    if (try graph.place(run.mode.device, clusters, transport, @bitCast(bench.graph[2]), flags.graph_exchange_through)) {
        cascades.uniforms.bounds_low[0..3].* = graph.bounds[0];
        cascades.uniforms.bounds_high[0..3].* = graph.bounds[1];
        // The cells' kernels find a sphere's neighbours by the lists.
        source.measured = false;
        try cascades.list(run, graph.shared.counts[0], source);
        for (graph.kernels.cells, cell_steps) |kernel, step| {
            switch (step.over) {
                .once => try run.dispatch(kernel, .{ 1, 1, 1 }),
                .spheres => try run.dispatch(kernel, kernel.groups(.{ graph.shared.counts[0], 1, 1 })),
                .cells => try run.dispatchIndirect(kernel, graph.arguments, cell_arguments),
            }
            try run.lap(step.lap);
        }
        graph.cellsBuilt();
        source = .{ .spheres = graph.generation, .measured = true, .transport = transport, .blend_across = flags.graph_blend_across };
    }
    try cascades.list(run, graph.shared.counts[0], source);
    if (!graph.series_baked) {
        try run.dispatch(graph.kernels.series, graph.kernels.series.groups(.{ series_size[0], series_size[1], 1 }));
        graph.series_baked = true;
        try run.lap("light: series");
    }
    const solve_key: SolveKey = .{ .light = light, .sun = flags.sun, .sky = flags.sky, .lines = bench.graph[1], .cells = graph.generation };
    if (graph.solved == null or !std.meta.eql(graph.solved.?, solve_key)) {
        try run.dispatch(graph.kernels.chords, graph.kernels.chords.groups(.{ graph.shared.counts[0] * bench.graph[1], 1, 1 }));
        try run.lap("light: sun chords");
        try run.dispatchIndirect(graph.kernels.deposits, graph.arguments, cell_arguments);
        try run.lap("light: deposits");
        graph.solved = solve_key;
        graph.settling = settle_frames;
    }
    if (graph.settling == 0) return;
    for (0..if (graph.cold) @max(bench.graph[0], cold_sweeps) else bench.graph[0]) |_| {
        try run.dispatchIndirect(graph.kernels.sweep, graph.arguments, row_arguments);
        graph.latest ^= 1;
    }
    graph.cold = false;
    graph.settling -= 1;
    try run.lap("light: sweeps");
}

/// Places `clusters`' spheres in the bench frame and uploads them where they have
/// moved; spheres past `sphere_count_max` are left out. Returns whether the cells are
/// to be built anew, which `cellsBuilt` then records: the spheres have moved, or the
/// cloud's transport extinction per bench unit, the cells' cap or `exchange_through`
/// has changed.
fn place(graph: *SphereGraph, device: gpu.Device, clusters: []const Cluster, transport: f32, depth_cap: f32, exchange_through: bool) gpu.Error!bool {
    var placed: [sphere_count_max][4]f32 = undefined;
    var count: u32 = 0;
    for (clusters) |cluster| {
        for (cluster.spheres) |sphere| {
            if (count == sphere_count_max) break;
            const radius = cluster.scale * sphere[3];
            const centre = benchPosition(&cluster.volume, cluster.scale, sphere[0..3].*);
            placed[count] = .{ centre[0], centre[1], centre[2], radius };
            count += 1;
        }
    }
    var spheres = if (graph.built) |built| built.spheres else 0;
    if (graph.built == null or count != graph.shared.counts[0] or !std.mem.eql(u8, std.mem.sliceAsBytes(placed[0..count]), std.mem.sliceAsBytes(graph.placed[0..count]))) {
        // Frames in flight may still read what the upload replaces.
        try device.waitIdle();
        if (count > 0) try graph.spheres.upload(device, 0, std.mem.sliceAsBytes(placed[0..count]));
        graph.placed = placed;
        graph.shared.counts[0] = count;
        graph.bounds = .{ @splat(std.math.floatMax(f32)), @splat(-std.math.floatMax(f32)) };
        for (placed[0..count]) |sphere| {
            for (&graph.bounds[0], &graph.bounds[1], sphere[0..3]) |*low, *high, centre| {
                low.* = @min(low.*, centre - sphere[3]);
                high.* = @max(high.*, centre + sphere[3]);
            }
        }
        spheres += 1;
    }
    const key: CellKey = .{ .spheres = spheres, .transport = transport, .depth_cap = depth_cap, .exchange_through = exchange_through };
    if (graph.built) |built| {
        if (std.meta.eql(built, key)) return false;
    }
    graph.built = key;
    return true;
}

/// Records that the cells' kernels have run for what `place` found changed: the
/// unknowns start from nothing, in the buffer the kernels cleared.
fn cellsBuilt(graph: *SphereGraph) void {
    graph.latest ^= 1;
    graph.cold = true;
    graph.generation += 1;
}

/// Writes the solve as the last frame left it to `path`, for validation
/// (python/clouds/sphere_graph_solve.py): little-endian, the counts of spheres and of
/// cells as u32s, the spheres, 4 floats each, and then per cell `cell_values` times 4 floats of the cell, then `unknowns` times 4 of what the frame
/// gave its unknowns and as many of the unknowns. Blocks until the GPU is done.
pub fn save(graph: *const SphereGraph, gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, device: gpu.Device) !void {
    try device.waitIdle();
    var cell_count: [1]u32 = undefined;
    try graph.counters.read(device, 0, std.mem.asBytes(&cell_count));
    const counts = [2]u32{ graph.shared.counts[0], cell_count[0] };
    const Row = extern struct { cell: [cell_values][4]f32, deposits: [unknowns][4]f32, unknowns: [unknowns][4]f32 };
    const cells = try gpa.alloc([cell_values][4]f32, counts[1]);
    defer gpa.free(cells);
    const deposits = try gpa.alloc([unknowns][4]f32, counts[1]);
    defer gpa.free(deposits);
    const solution = try gpa.alloc([unknowns][4]f32, counts[1]);
    defer gpa.free(solution);
    try graph.cells.read(device, 0, std.mem.sliceAsBytes(cells));
    try graph.deposits.read(device, 0, std.mem.sliceAsBytes(deposits));
    try graph.solution[graph.latest].read(device, 0, std.mem.sliceAsBytes(solution));
    const spheres = std.mem.sliceAsBytes(graph.placed[0..counts[0]]);
    const bytes = try gpa.alloc(u8, @sizeOf(@TypeOf(counts)) + spheres.len + counts[1] * @sizeOf(Row));
    defer gpa.free(bytes);
    @memcpy(bytes[0..@sizeOf(@TypeOf(counts))], std.mem.asBytes(&counts));
    @memcpy(bytes[@sizeOf(@TypeOf(counts))..][0..spheres.len], spheres);
    for (std.mem.bytesAsSlice(Row, bytes[@sizeOf(@TypeOf(counts)) + spheres.len ..]), cells, deposits, solution) |*row, cell, deposit, solved| {
        row.* = .{ .cell = cell, .deposits = deposit, .unknowns = solved };
    }
    try dir.writeFile(io, .{ .sub_path = path, .data = bytes });
}
