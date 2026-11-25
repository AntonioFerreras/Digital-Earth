//! The sphere light's cells on the GPU (shaders/clouds/sphere_graph.slang), a cell to a
//! place of the sphere pool: shaders/modes/cloud_cells.slang's kernels measure them
//! anew each frame from the frame's spheres, their lists and the bricks (`build`).
//! Nothing of a frame's cells outlives it.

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

/// The places of the sphere pool, a cell each.
const places = Spheres.clouds_max * Spheres.cloud_spheres_max;

/// RANGE_VALUES, NEIGHBOUR_VALUES, GRAPH_CELL_VALUES, EXCHANGES_MAX, EXCHANGE_VALUES,
/// GRAPH_UNKNOWNS and COUNTERS in shaders/clouds/sphere_graph.slang; BASIS squared and
/// SUM_VALUES in shaders/modes/cloud_cells.slang.
const range_values = 3;
const neighbour_values = 3;
const cell_values = 40;
const exchanges_max = 32;
const exchange_values = 12;
const unknowns = 7;
const counters = 3;
const block_values = 100;
const sum_values = 56;

/// GROUP_ROW in shaders/modes/cloud_cells.slang.
const group_row = 1 << 10;

/// shaders/modes/cloud_cells.slang's entries in the order they run, and what each runs
/// over: a thread or a group to a place of the sphere pool.
const steps = [_]struct { entry: [*:0]const u8, over: enum { spheres, sphere_groups }, lap: ?[]const u8 }{
    .{ .entry = "clear_cells", .over = .spheres, .lap = null },
    .{ .entry = "count_neighbours", .over = .spheres, .lap = null },
    .{ .entry = "place_neighbours", .over = .spheres, .lap = null },
    .{ .entry = "fill_neighbours", .over = .spheres, .lap = "cells: neighbours" },
    .{ .entry = "measure_volumes", .over = .spheres, .lap = "cells: volumes" },
    .{ .entry = "measure_faces", .over = .spheres, .lap = "cells: faces" },
    .{ .entry = "measure_fans", .over = .sphere_groups, .lap = "cells: fans" },
    .{ .entry = "solve_cells", .over = .spheres, .lap = "cells: solve" },
    .{ .entry = "gather_deposits", .over = .sphere_groups, .lap = "cells: deposits" },
};

pub const Settings = struct {
    /// The neighbours the pool of them has room for, over all spheres.
    neighbours: u32,
};

/// The globals of shaders/clouds/sphere_graph.slang and modes/cloud_cells.slang, named
/// as declared there.
pub const Global = enum {
    graph,
    graph_counters_target,
    graph_ranges_target,
    graph_neighbours_target,
    graph_cells_target,
    graph_blocks,
    graph_sums,
    graph_exchanges_target,
    graph_given_target,
};
pub const Params = std.EnumArray(Global, ?gpu.Kernel.Param);

/// Per buffer: its global, its elements' size and how many a place has of them, or
/// how many it has in all where they are not per place.
const buffer_layouts = [_]struct { global: Global, element: u32, per_place: u32 = 0, total: u32 = 0 }{
    .{ .global = .graph_counters_target, .element = @sizeOf(u32), .total = counters },
    .{ .global = .graph_ranges_target, .element = @sizeOf(u32), .per_place = range_values },
    .{ .global = .graph_neighbours_target, .element = @sizeOf(u32) },
    .{ .global = .graph_cells_target, .element = @sizeOf([4]f32), .per_place = cell_values },
    .{ .global = .graph_blocks, .element = @sizeOf(f32), .per_place = block_values },
    .{ .global = .graph_sums, .element = @sizeOf(f32), .per_place = sum_values },
    .{ .global = .graph_exchanges_target, .element = @sizeOf(f32), .per_place = exchanges_max * exchange_values },
    .{ .global = .graph_given_target, .element = @sizeOf([4]f32), .per_place = unknowns },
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
        const elements: u64 = if (layout.global == .graph_neighbours_target) @as(u64, settings.neighbours) * neighbour_values else @as(u64, places) * layout.per_place + layout.total;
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
    return .{ .shared = .{ .capacities = .{ settings.neighbours, 0, 0, 0 }, .reach = @splat(0) }, .buffers = buffers, .kernels = kernels };
}

pub fn deinit(graph: SphereGraph) void {
    for (graph.kernels) |kernel| kernel.deinit();
    for (graph.buffers) |held| held.deinit();
}

/// Makes the cells of the spheres in the pool's first `pool_threads` places, whose
/// lists and bricks the frame has made, a cell's rays followed as far as `reach`, in
/// the frame the spheres are in.
pub fn build(graph: *SphereGraph, run: CloudBench.Run, pool_threads: u32, reach: f32) gpu.Error!void {
    if (pool_threads == 0) return;
    graph.shared.reach[0] = reach;
    for (graph.kernels, steps) |kernel, step| {
        try run.dispatch(kernel, switch (step.over) {
            .spheres => kernel.groups(Spheres.rows(pool_threads)),
            .sphere_groups => .{ @min(pool_threads, group_row), std.math.divCeil(u32, pool_threads, group_row) catch unreachable, 1 },
        });
        if (step.lap) |name| try run.lap(name);
    }
}

/// What the last frame's cells took of their pools, as the shaders' counters hold it:
/// the neighbours, the spheres the neighbours' pool had no room for, and the cells
/// whose exchanges had no slot left.
pub const Usage = extern struct {
    neighbours: u32,
    neighbour_spills: u32,
    exchange_spills: u32,
};

/// Read back, for a report.
pub fn usage(graph: *const SphereGraph, device: gpu.Device) gpu.Error!Usage {
    var taken: Usage = undefined;
    try graph.buffer(.graph_counters_target).read(device, 0, std.mem.asBytes(&taken));
    return taken;
}

/// Writes the last frame's cells of the pool's first `pool_threads` places to `path`,
/// for python/clouds/sphere_graph_check.py: the places' count and the neighbours',
/// then `spheres` and every buffer of the cells that a sweep reads, each whole for
/// those places.
pub fn save(graph: *const SphereGraph, gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, device: gpu.Device, spheres: gpu.Buffer, pool_threads: u32) !void {
    try device.waitIdle();
    const taken = try graph.usage(device);
    const header = [2]u32{ pool_threads, @min(taken.neighbours, graph.shared.capacities[0]) };
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(gpa);
    try bytes.appendSlice(gpa, std.mem.asBytes(&header));
    const parts = [_]struct { source: gpu.Buffer, size: u64 }{
        .{ .source = spheres, .size = @as(u64, pool_threads) * @sizeOf([4]f32) },
        .{ .source = graph.buffer(.graph_ranges_target), .size = @as(u64, pool_threads) * range_values * @sizeOf(u32) },
        .{ .source = graph.buffer(.graph_neighbours_target), .size = @as(u64, header[1]) * neighbour_values * @sizeOf(u32) },
        .{ .source = graph.buffer(.graph_cells_target), .size = @as(u64, pool_threads) * cell_values * @sizeOf([4]f32) },
        .{ .source = graph.buffer(.graph_exchanges_target), .size = @as(u64, pool_threads) * exchanges_max * exchange_values * @sizeOf(f32) },
        .{ .source = graph.buffer(.graph_given_target), .size = @as(u64, pool_threads) * unknowns * @sizeOf([4]f32) },
    };
    for (parts) |part| {
        const start = bytes.items.len;
        try bytes.resize(gpa, start + part.size);
        if (part.size > 0) try part.source.read(device, 0, bytes.items[start..]);
    }
    try dir.writeFile(io, .{ .sub_path = path, .data = bytes.items });
}

fn buffer(graph: *const SphereGraph, global: Global) gpu.Buffer {
    return inline for (buffer_layouts, 0..) |layout, index| {
        if (layout.global == global) break graph.buffers[index];
    } else unreachable;
}

/// What `global` binds.
pub fn resource(graph: *const SphereGraph, global: Global) gpu.CommandList.Binding.Resource {
    return switch (global) {
        .graph => .{ .data = std.mem.asBytes(&graph.shared) },
        inline else => |held| .{ .buffer = graph.buffer(held) },
    };
}
