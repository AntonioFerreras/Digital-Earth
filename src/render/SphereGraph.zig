//! The sphere-graph light's state on the GPU (shaders/clouds/sphere_graph.slang): the
//! spheres of the bench's clouds in the bench frame and their cells, both from the host
//! as the clouds are placed (SphereCells.zig); what each frame's solve
//! (shaders/modes/cloud_bench_spheres.slang) writes for them, whose unknowns are kept
//! from frame to frame; and the method's two tables, the sun's correction and the
//! forward series. CloudBench.zig runs the kernels.

const SphereGraph = @This();

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../gpu.zig");
const uniforms = @import("uniforms.zig");
const SphereCells = @import("SphereCells.zig");
const Laps = @import("../Laps.zig");

const log = std.log.scoped(.sphere_graph);

spheres: gpu.Buffer,
/// SphereCells' arrays, under the same names.
sphere_cells: gpu.Buffer,
cells: gpu.Buffer,
ranges: gpu.Buffer,
faces: gpu.Buffer,
exchange: gpu.Buffer,
points: gpu.Buffer,
/// Per deposit point, the sun's deposit rate there, and per cell what the frame gives
/// its equations: both written each frame.
rates: gpu.Buffer,
deposits: gpu.Buffer,
/// The unknowns: a sweep reads `solution[latest]` and writes the other.
solution: [2]gpu.Buffer,
latest: u1,
/// Whether the unknowns are zero, as when the cells have just been built.
cold: bool,
/// What the cells were built for, beyond the spheres.
transport: f64,
depth_cap: f64,
exchange_through: bool,
lists: gpu.Buffer,
/// The sun's correction for the `walls` exchange, then for `through`.
sun_tables: [2]gpu.Texture,
series: gpu.Texture,
/// Filled by the first frame that solves.
series_baked: bool,
/// The spheres as last uploaded, of which `shared.counts[0]` are in use.
placed: [sphere_count_max][4]f32,
/// What the kernels share, as the shaders' `graph` holds it.
shared: uniforms.SphereGraphUniforms,

/// Every sphere of the clouds at most.
const sphere_count_max = 1024;
/// The lists' elements at most, per cell on average: past them the cells are built
/// coarser.
const faces_per_cell = 48;
const exchanges_per_cell = 96;
const points_per_sphere = 3072;
/// GRAPH_LIST_LENGTH in shaders/clouds/sphere_graph.slang.
const list_length = 16;
pub const unknowns = SphereCells.unknown_rows;
/// Cells per axis of the grid of sphere lists at most.
const grid_cells_max = 96;
/// TABLE_NODES in shaders/clouds/sphere_light.slang.
const table_nodes = 24;
/// The sun's correction per exchange, written by python/clouds/sphere_graph_table.py:
/// f16, the transport depth towards the sun fastest, then the depth past the point,
/// the solve's value, and its slope.
const tables = [2][]const u8{ @embedFile("sphere_graph_sun_table_walls.f16"), @embedFile("sphere_graph_sun_table_through.f16") };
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

pub fn init(device: gpu.Device) gpu.Error!SphereGraph {
    const uploaded: gpu.Buffer.Usage = .{ .shader_resource = true, .copy_destination = true };
    const written: gpu.Buffer.Usage = .{ .shader_resource = true, .unordered_access = true };
    // Read back by `save`; the unknowns are also cleared from the host.
    const solved: gpu.Buffer.Usage = .{ .shader_resource = true, .unordered_access = true, .copy_source = true, .copy_destination = true };
    const cell_count = SphereCells.cell_count_max;
    const spheres = try initBuffer(device, sphere_count_max, [4]f32, .{ .shader_resource = true, .copy_source = true, .copy_destination = true }, "sphere graph spheres");
    errdefer spheres.deinit();
    const sphere_cells = try initBuffer(device, sphere_count_max, [4]u32, uploaded, "sphere graph sphere cells");
    errdefer sphere_cells.deinit();
    const cells = try initBuffer(device, cell_count * SphereCells.cell_values, [4]f32, .{ .shader_resource = true, .copy_source = true, .copy_destination = true }, "sphere graph cells");
    errdefer cells.deinit();
    const ranges = try initBuffer(device, cell_count * 8, u32, uploaded, "sphere graph ranges");
    errdefer ranges.deinit();
    // Both grow as the cells need (`place`).
    const faces = try initBuffer(device, SphereCells.face_values, [4]f32, uploaded, "sphere graph faces");
    errdefer faces.deinit();
    const exchange = try initBuffer(device, unknowns, [4]f32, uploaded, "sphere graph exchange");
    errdefer exchange.deinit();
    const points = try initBuffer(device, sphere_count_max * points_per_sphere, [4]f32, uploaded, "sphere graph points");
    errdefer points.deinit();
    const rates = try initBuffer(device, sphere_count_max * points_per_sphere, f32, written, "sphere graph rates");
    errdefer rates.deinit();
    const deposits = try initBuffer(device, cell_count * unknowns, [4]f32, solved, "sphere graph deposits");
    errdefer deposits.deinit();
    const solution_a = try initBuffer(device, cell_count * unknowns, [4]f32, solved, "sphere graph solution");
    errdefer solution_a.deinit();
    const solution_b = try initBuffer(device, cell_count * unknowns, [4]f32, solved, "sphere graph solution");
    errdefer solution_b.deinit();
    const lists = try initBuffer(device, grid_cells_max * grid_cells_max * grid_cells_max * list_length, u32, written, "sphere graph lists");
    errdefer lists.deinit();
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
    return .{
        .spheres = spheres,
        .sphere_cells = sphere_cells,
        .cells = cells,
        .ranges = ranges,
        .faces = faces,
        .exchange = exchange,
        .points = points,
        .rates = rates,
        .deposits = deposits,
        .solution = .{ solution_a, solution_b },
        .latest = 0,
        .cold = true,
        .transport = 0,
        .depth_cap = 0,
        .exchange_through = false,
        .lists = lists,
        .sun_tables = sun_tables,
        .series = series,
        .series_baked = false,
        .placed = undefined,
        .shared = .{ .counts = @splat(0), .grid_origin = @splat(0), .grid_cells = @splat(1) },
    };
}

pub fn deinit(graph: *SphereGraph) void {
    graph.series.deinit();
    for (graph.sun_tables) |table| table.deinit();
    graph.lists.deinit();
    for (graph.solution) |solution| solution.deinit();
    graph.deposits.deinit();
    graph.rates.deinit();
    graph.points.deinit();
    graph.exchange.deinit();
    graph.faces.deinit();
    graph.ranges.deinit();
    graph.cells.deinit();
    graph.sphere_cells.deinit();
    graph.spheres.deinit();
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

/// Places `clusters`' spheres in the bench frame and, where they have moved or the
/// cloud's transport extinction per bench unit or the cells' cap or `exchange_through`
/// has changed, builds their cells anew, uploads both and clears the unknowns; and
/// sizes the grid of sphere lists over the volumes' boxes. Spheres past
/// `sphere_count_max` are left out.
pub fn place(
    graph: *SphereGraph,
    gpa: std.mem.Allocator,
    io: std.Io,
    device: gpu.Device,
    clusters: []const Cluster,
    transport: f64,
    depth_cap: f64,
    exchange_through: bool,
) (gpu.Error || std.mem.Allocator.Error)!void {
    var placed: [sphere_count_max][4]f32 = undefined;
    var count: u32 = 0;
    var radius_min: f32 = std.math.floatMax(f32);
    var low: [3]f32 = @splat(std.math.floatMax(f32));
    var high: [3]f32 = @splat(-std.math.floatMax(f32));
    for (clusters) |cluster| {
        for (cluster.spheres) |sphere| {
            if (count == sphere_count_max) break;
            const radius = cluster.scale * sphere[3];
            const centre = benchPosition(&cluster.volume, cluster.scale, sphere[0..3].*);
            placed[count] = .{ centre[0], centre[1], centre[2], radius };
            radius_min = @min(radius_min, radius);
            count += 1;
        }
        // The grid's corners as placed, which its minimum corner is scaled to already.
        const volume = cluster.volume;
        for (0..8) |bits| {
            var corner: [3]f32 = undefined;
            for (&corner, volume.grid_min[0..3], volume.grid_size[0..3], 0..) |*at, min, voxels, axis| {
                at.* = min + if (bits >> @intCast(axis) & 1 != 0) @as(f32, @floatFromInt(voxels)) * volume.grid_min[3] else 0;
            }
            for (&low, &high, benchPosition(&volume, 1, corner)) |*l, *h, at| {
                l.* = @min(l.*, at);
                h.* = @max(h.*, at);
            }
        }
    }
    var laps: Laps = .start(io);
    const moved = count != graph.shared.counts[0] or !std.mem.eql(u8, std.mem.sliceAsBytes(placed[0..count]), std.mem.sliceAsBytes(graph.placed[0..count]));
    const rebuilt = moved or transport != graph.transport or depth_cap != graph.depth_cap or exchange_through != graph.exchange_through;
    var cell_count = graph.shared.counts[1];
    var point_count = graph.shared.counts[3];
    if (rebuilt) {
        // Frames in flight may still read what the upload replaces.
        try device.waitIdle();
        var cap = depth_cap;
        var cells = try SphereCells.build(gpa, io, placed[0..count], transport, cap, exchange_through);
        while (cells.faces.len > SphereCells.cell_count_max * faces_per_cell or cells.exchange.len > SphereCells.cell_count_max * exchanges_per_cell) {
            cells.deinit(gpa);
            cap *= 2;
            cells = try SphereCells.build(gpa, io, placed[0..count], transport, cap, exchange_through);
        }
        defer cells.deinit(gpa);
        laps.end("cells");
        try graph.spheres.upload(device, 0, std.mem.sliceAsBytes(placed[0..count]));
        inline for (.{ "faces", "exchange" }) |name| {
            const buffer = &@field(graph, name);
            const size = std.mem.sliceAsBytes(@field(cells, name)).len;
            if (size > buffer.size) {
                const grown = try initBuffer(device, size / @sizeOf([4]f32), [4]f32, .{ .shader_resource = true, .copy_destination = true }, "sphere graph " ++ name);
                buffer.deinit();
                buffer.* = grown;
            }
        }
        inline for (.{ "sphere_cells", "cells", "ranges", "faces", "exchange", "points" }) |name| {
            const bytes = std.mem.sliceAsBytes(@field(cells, name));
            if (bytes.len > 0) try @field(graph, name).upload(device, 0, bytes);
        }
        const zeros = try gpa.alloc(u8, cells.cells.len * unknowns * @sizeOf([4]f32));
        defer gpa.free(zeros);
        @memset(zeros, 0);
        if (zeros.len > 0) try graph.solution[graph.latest].upload(device, 0, zeros);
        graph.cold = true;
        graph.placed = placed;
        graph.transport = transport;
        graph.depth_cap = depth_cap;
        graph.exchange_through = exchange_through;
        cell_count = @intCast(cells.cells.len);
        point_count = @intCast(cells.points.len);
        laps.end("upload");
        var text: [Laps.text_len]u8 = undefined;
        log.info("{d} cells of {d} spheres, {d} faces, {d} exchanges, {d} deposit points: {s}", .{ cells.cells.len, count, cells.faces.len, cells.exchange.len, cells.points.len, laps.write(&text) });
    }
    var extent_max: f32 = 0;
    for (low, high) |l, h| extent_max = @max(extent_max, h - l);
    // Cells half as wide as the smallest sphere, at which the default cloud's longest
    // list takes 14 of the lists' 16 places.
    const edge = @max(0.5 * radius_min, extent_max / grid_cells_max);
    var cells: [4]u32 = @splat(0);
    for (cells[0..3], low, high) |*n, l, h| n.* = std.math.clamp(@as(u32, @intFromFloat(@ceil((h - l) / edge))), 1, grid_cells_max);
    graph.shared = .{
        .counts = .{ count, cell_count, 0, point_count },
        .grid_origin = .{ low[0], low[1], low[2], edge },
        .grid_cells = cells,
    };
}

/// Writes the solve as the last frame left it to `path`, for validation
/// (python/clouds/sphere_graph_solve.py): little-endian, the counts of spheres and of
/// cells as u32s, the spheres, 4 floats each, and then per cell SphereCells'
/// `cell_values` times 4 floats of the cell, then `unknowns` times 4 of what the frame
/// gave its unknowns and as many of the unknowns. Blocks until the GPU is done.
pub fn save(graph: *const SphereGraph, gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, device: gpu.Device) !void {
    try device.waitIdle();
    const counts = [2]u32{ graph.shared.counts[0], graph.shared.counts[1] };
    const Row = extern struct { cell: [SphereCells.cell_values][4]f32, deposits: [unknowns][4]f32, unknowns: [unknowns][4]f32 };
    const cells = try gpa.alloc([SphereCells.cell_values][4]f32, counts[1]);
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
