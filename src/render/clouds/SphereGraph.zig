//! The sphere light on the GPU (shaders/clouds/sphere_graph.slang), a cell to a place
//! of the sphere pool: shaders/modes/cloud_cells.slang's kernels measure the cells
//! anew each frame from the frame's spheres, their lists and the bricks (`build`), and
//! shaders/modes/cloud_light.slang's solve them from nothing (`solve`). Nothing of a
//! frame's light outlives it but the tables every cloud shares.

const SphereGraph = @This();

const std = @import("std");
const gpu = @import("../../gpu.zig");
const uniforms = @import("../uniforms.zig");
const CloudBench = @import("../CloudBench.zig");
const Spheres = @import("Spheres.zig");

/// What the shaders' `graph` holds.
shared: uniforms.SphereGraphUniforms,
/// Per `Global` that is a buffer, in `buffers`' order.
buffers: [buffer_layouts.len]gpu.Buffer,
/// The kernels that make the cells, in `steps`' order.
kernels: [steps.len]CloudBench.Kernel,
/// The cells' numbers, twice: a sweep reads `latest` and replaces the other.
solution: [2]gpu.Buffer,
latest: u1,
clear: CloudBench.Kernel,
sweep: CloudBench.Kernel,
spread: CloudBench.Kernel,
sweep_cut: CloudBench.Kernel,
light_bricks: CloudBench.Kernel,
/// The light of the clouds past the rays' reach (shaders/modes/cloud_far.slang): its
/// kernels in `far_steps`' order, and per voxel the light its cloud leaves and the
/// optical depth across it.
far_kernels: [far_steps.len]CloudBench.Kernel,
far_light: gpu.Texture,
far_depth: gpu.Texture,
/// The sun's correction and the forward series (shaders/clouds/sphere_light.slang).
sun_table: gpu.Texture,
series: gpu.Texture,
series_bake: CloudBench.Kernel,
series_baked: bool,

/// RANGE_VALUES, NEIGHBOUR_VALUES, GRAPH_CELL_VALUES, EXCHANGES_MAX, EXCHANGE_VALUES,
/// GRAPH_UNKNOWNS, COUNTERS, CUT_FACES_MAX and CUT_FACE_VALUES in
/// shaders/clouds/sphere_graph.slang; BASIS squared and SUM_VALUES in
/// shaders/modes/cloud_cells.slang.
const range_values = 5;
const neighbour_values = 3;
const cell_values = 40;
const exchanges_max = 32;
const exchange_values = 12;
const unknowns = 7;
const counters = 6;
const cut_faces_max = 32;
const cut_face_values = 4;
const block_values = 100;
const sum_values = 110;

/// FAR_SIDE, FAR_LAYERS and FAR_SUMS in shaders/modes/cloud_far.slang.
const far_side = 256;
const far_layers = 64;
const far_voxels = far_side * far_side * far_layers;
const far_sums = 5;
/// shaders/modes/cloud_far.slang's entries in the order they run, and what each runs
/// over: one group, a thread to a sum of the voxels', to a place of the sphere pool or
/// to a voxel, or a group to a place and then to a cut cell.
const far_steps = [_]struct { entry: [*:0]const u8, over: enum { one, sums, places, voxels, cell_groups } }{
    .{ .entry = "far_bounds", .over = .one },
    .{ .entry = "far_clear", .over = .sums },
    .{ .entry = "far_splat", .over = .places },
    .{ .entry = "far_resolve", .over = .voxels },
    .{ .entry = "far_given", .over = .cell_groups },
};

/// GROUP_ROW in shaders/modes/cloud_cells.slang.
const group_row = 1 << 10;

/// shaders/modes/cloud_cells.slang's entries in the order they run, and what each runs
/// over: a thread or a group to a place of the sphere pool, or to a cut cell; `cut`
/// marks those that run only where spheres are cut.
const steps = [_]struct { entry: [*:0]const u8, over: enum { spheres, sphere_groups, cut_cells, cut_cell_groups }, cut: bool = false, lap: ?[]const u8 }{
    .{ .entry = "clear_cells", .over = .spheres, .lap = null },
    .{ .entry = "count_neighbours", .over = .spheres, .lap = null },
    .{ .entry = "place_neighbours", .over = .spheres, .lap = null },
    .{ .entry = "fill_neighbours", .over = .spheres, .lap = "cells: neighbours" },
    .{ .entry = "place_cuts", .over = .spheres, .cut = true, .lap = "cells: cuts" },
    .{ .entry = "measure_volumes", .over = .spheres, .lap = "cells: volumes" },
    .{ .entry = "measure_cut_volumes", .over = .sphere_groups, .cut = true, .lap = "cells: cut volumes" },
    .{ .entry = "measure_faces", .over = .spheres, .lap = "cells: faces" },
    .{ .entry = "measure_cut_faces", .over = .sphere_groups, .cut = true, .lap = "cells: cut faces" },
    .{ .entry = "measure_fans", .over = .sphere_groups, .lap = "cells: fans" },
    .{ .entry = "measure_cut_fans", .over = .cut_cell_groups, .cut = true, .lap = "cells: cut fans" },
    .{ .entry = "solve_cells", .over = .spheres, .lap = "cells: solve" },
    .{ .entry = "solve_cut_cells", .over = .cut_cells, .cut = true, .lap = "cells: cut solve" },
    .{ .entry = "gather_deposits", .over = .sphere_groups, .lap = "cells: deposits" },
    .{ .entry = "gather_cut_deposits", .over = .sphere_groups, .cut = true, .lap = "cells: cut deposits" },
};

/// TABLE_NODES in shaders/clouds/sphere_light.slang.
const table_nodes = 24;
/// The sun's correction, slope-major, as python/clouds/sphere_graph_table.py writes it.
const sun_table_values = @embedFile("sphere_light_sun_table.f16");
/// The forward series' texels over the optical depth and the angle.
const series_size = [2]u32{ 256, 128 };

comptime {
    std.debug.assert(sun_table_values.len == table_nodes * table_nodes * table_nodes * table_nodes * @sizeOf(f16));
}

pub const Settings = struct {
    /// The places of the sphere pool, a sphere's whole cell each; the cut spheres'
    /// cells lie past them.
    places: u32,
    /// The neighbours the pool of them has room for, over all spheres.
    neighbours: u32,
    /// The cells the cut spheres have room for, over all of them.
    cut_cells: u32,
};

/// The globals of shaders/clouds/sphere_graph.slang and modes/cloud_cells.slang, named
/// as declared there.
pub const Global = enum {
    graph,
    graph_counters_target,
    graph_ranges,
    graph_ranges_target,
    graph_neighbours,
    graph_neighbours_target,
    graph_cells,
    graph_cells_target,
    graph_cut_owners,
    graph_cut_owners_target,
    graph_cut_faces,
    graph_cut_faces_target,
    graph_blocks,
    graph_sums,
    graph_exchanges,
    graph_exchanges_target,
    graph_given,
    graph_given_target,
    graph_solution,
    graph_solution_target,
    graph_sun_table,
    graph_series,
    graph_series_target,
    graph_far_bounds,
    graph_far_sums,
    graph_far_light,
    graph_far_light_target,
    graph_far_depth,
    graph_far_depth_target,
};
pub const Params = std.EnumArray(Global, ?gpu.Kernel.Param);

/// Per buffer: its global, its elements' size and how many of them a place, a cell
/// whole or cut, and a cut cell has, or how many it has in all where it is by none
/// of those.
const buffer_layouts = [_]struct { global: Global, element: u32, per_place: u32 = 0, per_cell: u32 = 0, per_cut_cell: u32 = 0, total: u32 = 0 }{
    .{ .global = .graph_counters_target, .element = @sizeOf(u32), .total = counters },
    .{ .global = .graph_ranges_target, .element = @sizeOf(u32), .per_place = range_values },
    .{ .global = .graph_neighbours_target, .element = @sizeOf(u32) },
    .{ .global = .graph_cells_target, .element = @sizeOf([4]f32), .per_cell = cell_values },
    .{ .global = .graph_cut_owners_target, .element = @sizeOf(u32), .per_cut_cell = 1 },
    .{ .global = .graph_cut_faces_target, .element = @sizeOf(u32), .per_cut_cell = cut_faces_max * cut_face_values },
    .{ .global = .graph_blocks, .element = @sizeOf(f32), .per_cell = block_values },
    .{ .global = .graph_sums, .element = @sizeOf(f32), .per_cell = sum_values },
    .{ .global = .graph_exchanges_target, .element = @sizeOf(f32), .per_cell = exchanges_max * exchange_values },
    .{ .global = .graph_given_target, .element = @sizeOf([4]f32), .per_cell = unknowns },
    .{ .global = .graph_far_bounds, .element = @sizeOf([4]f32), .total = 2 },
    .{ .global = .graph_far_sums, .element = @sizeOf(u32), .total = far_sums * far_voxels },
};

/// The cells' globals that `kernel` declares.
pub fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    if (params.get(.graph) != null) try kernel.checkLayout(uniforms.SphereGraphUniforms, "graph");
    return params;
}

pub fn init(device: gpu.Device, settings: Settings) gpu.Kernel.LayoutError!SphereGraph {
    var buffers: [buffer_layouts.len]gpu.Buffer = undefined;
    var made: usize = 0;
    errdefer for (buffers[0..made]) |held| held.deinit();
    for (&buffers, buffer_layouts) |*held, layout| {
        const elements: u64 = if (layout.global == .graph_neighbours_target)
            @as(u64, settings.neighbours) * neighbour_values
        else
            @as(u64, settings.places) * layout.per_place + (@as(u64, settings.places) + settings.cut_cells) * layout.per_cell + @as(u64, settings.cut_cells) * layout.per_cut_cell + layout.total;
        held.* = try .init(device, .{
            .size = elements * layout.element,
            .element_size = layout.element,
            .usage = .{ .shader_resource = true, .unordered_access = true, .copy_source = true },
            .memory = .device,
            .label = @tagName(layout.global),
        }, null);
        made += 1;
    }
    var kernels: [steps.len]CloudBench.Kernel = undefined;
    var compiled: usize = 0;
    errdefer for (kernels[0..compiled]) |kernel| kernel.deinit();
    for (&kernels, steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_cells", step.entry, &.{});
        compiled += 1;
    }
    var solution: [2]gpu.Buffer = undefined;
    var solutions: usize = 0;
    errdefer for (solution[0..solutions]) |held| held.deinit();
    for (&solution) |*held| {
        held.* = try .init(device, .{
            .size = (@as(u64, settings.places) + settings.cut_cells) * unknowns * @sizeOf([4]f32),
            .element_size = @sizeOf([4]f32),
            .usage = .{ .shader_resource = true, .unordered_access = true, .copy_source = true },
            .memory = .device,
            .label = "graph_solution",
        }, null);
        solutions += 1;
    }
    const clear: CloudBench.Kernel = try .init(device, "modes/cloud_light", "clear_solution", &.{});
    errdefer clear.deinit();
    const sweep: CloudBench.Kernel = try .init(device, "modes/cloud_light", "sweep", &.{});
    errdefer sweep.deinit();
    const spread: CloudBench.Kernel = try .init(device, "modes/cloud_light", "spread_cells", &.{});
    errdefer spread.deinit();
    const sweep_cut: CloudBench.Kernel = try .init(device, "modes/cloud_light", "sweep_cut", &.{});
    errdefer sweep_cut.deinit();
    const light_bricks: CloudBench.Kernel = try .init(device, "modes/cloud_light", "light_bricks", &.{});
    errdefer light_bricks.deinit();
    const series_bake: CloudBench.Kernel = try .init(device, "modes/cloud_light", "bake_series", &.{});
    errdefer series_bake.deinit();
    var far_kernels: [far_steps.len]CloudBench.Kernel = undefined;
    var far_compiled: usize = 0;
    errdefer for (far_kernels[0..far_compiled]) |kernel| kernel.deinit();
    for (&far_kernels, far_steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_far", step.entry, &.{});
        far_compiled += 1;
    }
    const far_light: gpu.Texture = try .init(device, .{ .kind = .@"3d", .format = .rgba16_float, .width = far_side, .height = far_layers, .depth_or_layers = far_side, .usage = .{ .shader_resource = true, .unordered_access = true }, .label = "sphere light far light" });
    errdefer far_light.deinit();
    const far_depth: gpu.Texture = try .init(device, .{ .kind = .@"3d", .format = .r16_float, .width = far_side, .height = far_layers, .depth_or_layers = far_side, .usage = .{ .shader_resource = true, .unordered_access = true }, .label = "sphere light far cover" });
    errdefer far_depth.deinit();
    const table_size = [3]u32{ table_nodes, table_nodes, table_nodes * table_nodes };
    const sun_table: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .r16_float,
        .width = table_size[0],
        .height = table_size[1],
        .depth_or_layers = table_size[2],
        .usage = .{ .shader_resource = true, .copy_destination = true },
        .label = "sphere light sun table",
    });
    errdefer sun_table.deinit();
    try sun_table.upload(device, .{ .x = 0, .y = 0, .z = 0, .width = table_size[0], .height = table_size[1], .depth = table_size[2] }, sun_table_values, table_size[0] * @sizeOf(f16));
    const series: gpu.Texture = try .init(device, .{
        .kind = .@"2d",
        .format = .r32_float,
        .width = series_size[0],
        .height = series_size[1],
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "sphere light series",
    });
    return .{
        .shared = .{ .capacities = .{ settings.neighbours, settings.cut_cells, settings.places, 0 }, .reach = @splat(0) },
        .buffers = buffers,
        .kernels = kernels,
        .solution = solution,
        .latest = 0,
        .clear = clear,
        .sweep = sweep,
        .spread = spread,
        .sweep_cut = sweep_cut,
        .light_bricks = light_bricks,
        .far_kernels = far_kernels,
        .far_light = far_light,
        .far_depth = far_depth,
        .sun_table = sun_table,
        .series = series,
        .series_bake = series_bake,
        .series_baked = false,
    };
}

pub fn deinit(graph: SphereGraph) void {
    graph.series.deinit();
    graph.sun_table.deinit();
    graph.series_bake.deinit();
    graph.far_depth.deinit();
    graph.far_light.deinit();
    for (graph.far_kernels) |kernel| kernel.deinit();
    graph.light_bricks.deinit();
    graph.sweep_cut.deinit();
    graph.spread.deinit();
    graph.sweep.deinit();
    graph.clear.deinit();
    for (graph.solution) |held| held.deinit();
    for (graph.kernels) |kernel| kernel.deinit();
    for (graph.buffers) |held| held.deinit();
}

/// Makes the cells of the spheres in the pool's first `pool_threads` places, whose
/// lists and bricks the frame has made, a cell's rays followed as far as `reach`, in
/// the frame the spheres are in, and a sphere more than `cell_depth` transport mean
/// free paths in radius cut, none where that is zero.
pub fn build(graph: *SphereGraph, run: CloudBench.Run, pool_threads: u32, reach: f32, cell_depth: f32) gpu.Error!void {
    if (pool_threads == 0) return;
    graph.shared.reach[0] = reach;
    graph.shared.reach[2] = cell_depth;
    for (graph.kernels, steps) |kernel, step| {
        if (step.cut and cell_depth == 0) continue;
        try run.dispatch(kernel, switch (step.over) {
            .spheres => kernel.groups(Spheres.rows(pool_threads)),
            .sphere_groups => .{ @min(pool_threads, group_row), std.math.divCeil(u32, pool_threads, group_row) catch unreachable, 1 },
            .cut_cells => kernel.groups(Spheres.rows(graph.shared.capacities[1])),
            .cut_cell_groups => .{ @min(graph.shared.capacities[1], group_row), std.math.divCeil(u32, graph.shared.capacities[1], group_row) catch unreachable, 1 },
        });
        if (step.lap) |name| try run.lap(name);
    }
}

/// Solves the cells `build` made, from nothing: `sweeps` sweeps of the spheres' whole
/// cells, each weighted with the one before it by Chebyshev's recurrence for an
/// iteration whose eigenvalues lie within `radius` of zero; then, unless `far_sweeps`
/// is zero, the light of the clouds past the rays' reach from those numbers and as
/// many sweeps again on from them with it; then, where `build` cut spheres,
/// `cut_sweeps` plain sweeps of their cells, on from the whole cells' numbers.
pub fn solve(graph: *SphereGraph, run: CloudBench.Run, pool_threads: u32, sweeps: u32, radius: f32, cut_sweeps: u32, far_sweeps: u32) gpu.Error!void {
    if (pool_threads == 0) return;
    try graph.bakeSeries(run);
    for (0..2) |_| {
        try run.dispatch(graph.clear, graph.clear.groups(Spheres.rows(@as(u64, pool_threads) * unknowns)));
        graph.latest ^= 1;
    }
    graph.shared.reach[3] = 0;
    try graph.sweepWhole(run, pool_threads, sweeps, radius);
    try run.lap("light: sweeps");
    if (far_sweeps > 0) {
        for (graph.far_kernels, far_steps) |kernel, step| {
            try run.dispatch(kernel, switch (step.over) {
                .one => .{ 1, 1, 1 },
                .sums => kernel.groups(Spheres.rows(far_sums * far_voxels)),
                .places => kernel.groups(Spheres.rows(pool_threads)),
                .voxels => kernel.groups(.{ far_side, far_layers, far_side }),
                .cell_groups => .{ group_row, std.math.divCeil(u32, pool_threads + graph.shared.capacities[1], group_row) catch unreachable, 1 },
            });
        }
        try run.lap("light: far");
        try graph.sweepWhole(run, pool_threads, far_sweeps, radius);
        try run.lap("light: far sweeps");
    }
    if (graph.shared.reach[2] == 0) return;
    const cut_cells = graph.shared.capacities[1];
    try run.dispatch(graph.spread, graph.spread.groups(Spheres.rows(@max(pool_threads, cut_cells))));
    graph.latest ^= 1;
    graph.shared.reach[1] = 1;
    graph.shared.reach[3] = 1;
    for (0..cut_sweeps) |_| {
        try run.dispatch(graph.sweep_cut, graph.sweep_cut.groups(Spheres.rows(cut_cells)));
        graph.latest ^= 1;
    }
    try run.lap("light: cut sweeps");
}

/// `sweeps` sweeps of the spheres' whole cells on from the numbers they hold, weighted
/// by Chebyshev's recurrence from its start.
fn sweepWhole(graph: *SphereGraph, run: CloudBench.Run, pool_threads: u32, sweeps: u32, radius: f32) gpu.Error!void {
    var weight: f32 = 1;
    for (0..sweeps) |done| {
        weight = switch (done) {
            0 => 1,
            1 => 1 / (1 - 0.5 * radius * radius),
            else => 1 / (1 - 0.25 * radius * radius * weight),
        };
        graph.shared.reach[1] = weight;
        try run.dispatch(graph.sweep, graph.sweep.groups(Spheres.rows(pool_threads)));
        graph.latest ^= 1;
    }
}

/// Writes the solved light at the nodes of every brick that has a slot, a group to
/// each, as `slot_groups` counts them (the bricks' own counts for a group to a slot).
pub fn lightBricks(graph: *const SphereGraph, run: CloudBench.Run, slot_groups: gpu.Buffer) gpu.Error!void {
    try run.dispatchIndirect(graph.light_bricks, slot_groups, 0);
    try run.lap("light: bricks");
}

/// Fills the forward series' table, which the light's march reads, where no frame has.
pub fn bakeSeries(graph: *SphereGraph, run: CloudBench.Run) gpu.Error!void {
    if (graph.series_baked) return;
    try run.dispatch(graph.series_bake, graph.series_bake.groups(.{ series_size[0], series_size[1], 1 }));
    graph.series_baked = true;
    try run.lap("light: series");
}

/// What a kernel that declares the light's globals binds while no frame has asked for
/// the light: a kernel declares every global of the modules it imports, read or not.
pub const Placeholder = struct {
    shared: uniforms.SphereGraphUniforms,
    words: gpu.Buffer,
    vectors: gpu.Buffer,
    table: gpu.Texture,
    series: gpu.Texture,

    pub fn init(device: gpu.Device) gpu.Error!Placeholder {
        const words = try initElement(device, @sizeOf(u32));
        errdefer words.deinit();
        const vectors = try initElement(device, @sizeOf([4]f32));
        errdefer vectors.deinit();
        const table: gpu.Texture = try .init(device, .{ .kind = .@"3d", .format = .r16_float, .width = 1, .height = 1, .depth_or_layers = 1, .usage = .{ .shader_resource = true }, .label = "sphere light sun table placeholder" });
        errdefer table.deinit();
        const series: gpu.Texture = try .init(device, .{ .kind = .@"2d", .format = .r32_float, .width = 1, .height = 1, .depth_or_layers = 1, .usage = .{ .shader_resource = true, .unordered_access = true }, .label = "sphere light series placeholder" });
        return .{ .shared = .{ .capacities = @splat(0), .reach = @splat(0) }, .words = words, .vectors = vectors, .table = table, .series = series };
    }

    fn initElement(device: gpu.Device, size: u32) gpu.Error!gpu.Buffer {
        return .init(device, .{ .size = size, .element_size = size, .usage = .{ .shader_resource = true, .unordered_access = true }, .memory = .device, .label = "sphere light placeholder" }, null);
    }

    pub fn deinit(placeholder: Placeholder) void {
        placeholder.series.deinit();
        placeholder.table.deinit();
        placeholder.vectors.deinit();
        placeholder.words.deinit();
    }

    pub fn resource(placeholder: *const Placeholder, global: Global) gpu.CommandList.Binding.Resource {
        return switch (global) {
            .graph => .{ .data = std.mem.asBytes(&placeholder.shared) },
            .graph_cells, .graph_cells_target, .graph_given, .graph_given_target, .graph_solution, .graph_solution_target => .{ .buffer = placeholder.vectors },
            .graph_sun_table, .graph_far_light, .graph_far_light_target, .graph_far_depth, .graph_far_depth_target => .{ .texture = placeholder.table },
            .graph_series, .graph_series_target => .{ .texture = placeholder.series },
            else => .{ .buffer = placeholder.words },
        };
    }
};

/// What the last frame's cells took of their pools, as the shaders' counters hold it:
/// the neighbours, the spheres the neighbours' pool had no room for, the cells whose
/// exchanges had no slot left, the cut spheres' cells, the spheres left whole for
/// want of room for theirs, and the cut cells with more faces than slots.
pub const Usage = extern struct {
    neighbours: u32,
    neighbour_spills: u32,
    exchange_spills: u32,
    cut_cells: u32,
    cut_spills: u32,
    cut_face_spills: u32,
};

/// Read back, for a report.
pub fn usage(graph: *const SphereGraph, device: gpu.Device) gpu.Error!Usage {
    var taken: Usage = undefined;
    try graph.buffer(.graph_counters_target).read(device, 0, std.mem.asBytes(&taken));
    return taken;
}

/// Writes the last frame's cells of the pool's first `pool_threads` places to `path`,
/// for python/clouds/sphere_graph_solve.py: the places' count, the neighbours', the
/// cut cells' and the first cut cell, then `spheres`, every buffer of the cells that a sweep reads and the
/// numbers the frame's sweeps left, each whole for those places, and the cut cells'
/// words and their own of each of those buffers that is by the cell.
pub fn save(graph: *const SphereGraph, gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, device: gpu.Device, spheres: gpu.Buffer, pool_threads: u32) !void {
    try device.waitIdle();
    const taken = try graph.usage(device);
    const header = [4]u32{ pool_threads, @min(taken.neighbours, graph.shared.capacities[0]), @min(taken.cut_cells, graph.shared.capacities[1]), graph.shared.capacities[2] };
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(gpa);
    try bytes.appendSlice(gpa, std.mem.asBytes(&header));
    const parts = [_]struct { source: gpu.Buffer, size: u64, offset: u64 = 0 }{
        .{ .source = spheres, .size = @as(u64, pool_threads) * @sizeOf([4]f32) },
        .{ .source = graph.buffer(.graph_ranges_target), .size = @as(u64, pool_threads) * range_values * @sizeOf(u32) },
        .{ .source = graph.buffer(.graph_neighbours_target), .size = @as(u64, header[1]) * neighbour_values * @sizeOf(u32) },
        .{ .source = graph.buffer(.graph_cells_target), .size = @as(u64, pool_threads) * cell_values * @sizeOf([4]f32) },
        .{ .source = graph.buffer(.graph_exchanges_target), .size = @as(u64, pool_threads) * exchanges_max * exchange_values * @sizeOf(f32) },
        .{ .source = graph.buffer(.graph_given_target), .size = @as(u64, pool_threads) * unknowns * @sizeOf([4]f32) },
        .{ .source = graph.solution[graph.latest], .size = @as(u64, pool_threads) * unknowns * @sizeOf([4]f32) },
        .{ .source = graph.buffer(.graph_cut_owners_target), .size = @as(u64, header[2]) * @sizeOf(u32) },
        .{ .source = graph.buffer(.graph_cells_target), .size = @as(u64, header[2]) * cell_values * @sizeOf([4]f32), .offset = @as(u64, header[3]) * cell_values * @sizeOf([4]f32) },
        .{ .source = graph.buffer(.graph_cut_faces_target), .size = @as(u64, header[2]) * cut_faces_max * cut_face_values * @sizeOf(u32) },
        .{ .source = graph.buffer(.graph_exchanges_target), .size = @as(u64, header[2]) * exchanges_max * exchange_values * @sizeOf(f32), .offset = @as(u64, header[3]) * exchanges_max * exchange_values * @sizeOf(f32) },
        .{ .source = graph.buffer(.graph_given_target), .size = @as(u64, header[2]) * unknowns * @sizeOf([4]f32), .offset = @as(u64, header[3]) * unknowns * @sizeOf([4]f32) },
        .{ .source = graph.solution[graph.latest], .size = @as(u64, header[2]) * unknowns * @sizeOf([4]f32), .offset = @as(u64, header[3]) * unknowns * @sizeOf([4]f32) },
    };
    for (parts) |part| {
        const start = bytes.items.len;
        try bytes.resize(gpa, start + part.size);
        if (part.size > 0) try part.source.read(device, part.offset, bytes.items[start..]);
    }
    try dir.writeFile(io, .{ .sub_path = path, .data = bytes.items });
}

fn buffer(graph: *const SphereGraph, comptime global: Global) gpu.Buffer {
    return inline for (buffer_layouts, 0..) |layout, index| {
        if (layout.global == global) break graph.buffers[index];
    } else @compileError("no buffer of the cells is declared as " ++ @tagName(global));
}

/// What `global` binds.
pub fn resource(graph: *const SphereGraph, global: Global) gpu.CommandList.Binding.Resource {
    return switch (global) {
        .graph => .{ .data = std.mem.asBytes(&graph.shared) },
        .graph_ranges => .{ .buffer = graph.buffer(.graph_ranges_target) },
        .graph_neighbours => .{ .buffer = graph.buffer(.graph_neighbours_target) },
        .graph_cells => .{ .buffer = graph.buffer(.graph_cells_target) },
        .graph_cut_owners => .{ .buffer = graph.buffer(.graph_cut_owners_target) },
        .graph_cut_faces => .{ .buffer = graph.buffer(.graph_cut_faces_target) },
        .graph_exchanges => .{ .buffer = graph.buffer(.graph_exchanges_target) },
        .graph_given => .{ .buffer = graph.buffer(.graph_given_target) },
        .graph_solution => .{ .buffer = graph.solution[graph.latest] },
        .graph_solution_target => .{ .buffer = graph.solution[graph.latest ^ 1] },
        .graph_sun_table => .{ .texture = graph.sun_table },
        .graph_series, .graph_series_target => .{ .texture = graph.series },
        .graph_far_light, .graph_far_light_target => .{ .texture = graph.far_light },
        .graph_far_depth, .graph_far_depth_target => .{ .texture = graph.far_depth },
        inline else => |held| .{ .buffer = graph.buffer(held) },
    };
}
