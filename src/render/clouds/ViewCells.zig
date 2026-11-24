//! The cells of the camera's view on the GPU (shaders/clouds/view_cells.slang): the
//! frame in tiles and each tile's rays in slices by distance, each cell listing the
//! spheres a ray may meet there. shaders/modes/cloud_view_cells.slang's kernels list
//! the pool's spheres anew each frame (`list`).

const ViewCells = @This();

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../../gpu.zig");
const uniforms = @import("../uniforms.zig");
const CloudBench = @import("../CloudBench.zig");
const Spheres = @import("Spheres.zig");

/// What the shaders' `cells` holds; its tiles follow the frame's size.
shared: uniforms.ViewCellsUniforms,
table: gpu.Buffer,
lists: gpu.Buffer,
cursor: gpu.Buffer,
/// The kernels that list the spheres, in `list_steps`' order.
kernels: [list_steps.len]CloudBench.Kernel,
/// The cells the table has room for.
cell_room: u64,

/// CELL_VALUES in shaders/clouds/view_cells.slang.
const cell_values = 2;

/// shaders/modes/cloud_view_cells.slang's entries in the order they run, each a
/// thread to a cell or to a place of the pool.
const list_steps = [_]struct { entry: [*:0]const u8, over: enum { cells, pool } }{
    .{ .entry = "clear_cells", .over = .cells },
    .{ .entry = "count_cells", .over = .pool },
    .{ .entry = "claim_cells", .over = .cells },
    .{ .entry = "fill_cells", .over = .pool },
};

pub const Settings = struct {
    /// The pixels along a tile's side.
    tile: u32,
    slices: u32,
    /// Where the first slice ends and the last begins along a ray, in the frame the
    /// spheres are in.
    near: f32,
    far: f32,
    /// The largest frame the table has cells for.
    frame_max: [2]u32,
    /// The spheres the lists hold, over all the cells.
    list_capacity: u32,
};

/// The globals of shaders/clouds/view_cells.slang and modes/cloud_view_cells.slang,
/// named as declared there.
pub const Global = enum {
    cells,
    view_cell_table,
    view_cell_table_target,
    view_lists,
    view_lists_target,
    view_cursor,
};
pub const Params = std.EnumArray(Global, ?gpu.Kernel.Param);

/// The cells' globals that `kernel` declares.
pub fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    if (params.get(.cells) != null) try kernel.checkLayout(uniforms.ViewCellsUniforms, "cells");
    return params;
}

pub fn init(device: gpu.Device, settings: Settings) gpu.Kernel.LayoutError!ViewCells {
    assert(settings.slices >= 3 and settings.far > settings.near);
    const tiles_max = tiles(settings.frame_max, settings.tile);
    const cell_room = @as(u64, tiles_max[0]) * tiles_max[1] * settings.slices;
    const table = try initBuffer(device, cell_room * cell_values, "view cell table");
    errdefer table.deinit();
    const lists = try initBuffer(device, settings.list_capacity, "view cell lists");
    errdefer lists.deinit();
    const cursor = try initBuffer(device, 1, "view cell cursor");
    errdefer cursor.deinit();
    var kernels: [list_steps.len]CloudBench.Kernel = undefined;
    var compiled: usize = 0;
    errdefer for (kernels[0..compiled]) |kernel| kernel.deinit();
    for (&kernels, list_steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_view_cells", step.entry, &.{});
        compiled += 1;
    }
    // The slices between the first and the last span `near` to `far`.
    const ratio_log = @log(settings.far / settings.near) / @as(f32, @floatFromInt(settings.slices - 2));
    return .{
        .shared = .{
            .size = .{ 0, 0, settings.slices, settings.tile },
            .slices = .{ settings.near, ratio_log, 0, 0 },
            .room = .{ settings.list_capacity, 0, 0, 0 },
        },
        .table = table,
        .lists = lists,
        .cursor = cursor,
        .kernels = kernels,
        .cell_room = cell_room,
    };
}

fn tiles(frame: [2]u32, tile: u32) [2]u32 {
    return .{ std.math.divCeil(u32, frame[0], tile) catch unreachable, std.math.divCeil(u32, frame[1], tile) catch unreachable };
}

fn initBuffer(device: gpu.Device, elements: u64, label: [*:0]const u8) gpu.Error!gpu.Buffer {
    return .init(device, .{
        .size = elements * @sizeOf(u32),
        .element_size = @sizeOf(u32),
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .memory = .device,
        .label = label,
    }, null);
}

pub fn deinit(cells: ViewCells) void {
    for (cells.kernels) |kernel| kernel.deinit();
    cells.cursor.deinit();
    cells.lists.deinit();
    cells.table.deinit();
}

/// Lays the tiles over a frame of `size` pixels.
pub fn fit(cells: *ViewCells, size: [2]u32) void {
    const across = tiles(size, cells.shared.size[3]);
    assert(@as(u64, across[0]) * across[1] * cells.shared.size[2] <= cells.cell_room);
    cells.shared.size[0..2].* = across;
}

/// Lists the spheres of the pool's first `pool_threads` places in the cells.
pub fn list(cells: *const ViewCells, run: CloudBench.Run, pool_threads: u32) gpu.Error!void {
    const cell_count = @as(u64, cells.shared.size[0]) * cells.shared.size[1] * cells.shared.size[2];
    for (cells.kernels, list_steps) |kernel, step| {
        try run.dispatch(kernel, kernel.groups(Spheres.rows(switch (step.over) {
            .cells => cell_count,
            .pool => pool_threads,
        })));
    }
    try run.lap("view cells");
}

/// What `global` binds.
pub fn resource(cells: *const ViewCells, global: Global) gpu.CommandList.Binding.Resource {
    return switch (global) {
        .cells => .{ .data = std.mem.asBytes(&cells.shared) },
        .view_cell_table, .view_cell_table_target => .{ .buffer = cells.table },
        .view_lists, .view_lists_target => .{ .buffer = cells.lists },
        .view_cursor => .{ .buffer = cells.cursor },
    };
}
