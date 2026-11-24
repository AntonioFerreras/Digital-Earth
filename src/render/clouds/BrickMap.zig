//! The clouds' density on the GPU (shaders/clouds/brick_map.slang): cascades of bricks
//! about the camera, each a table of what its bricks hold, and a pool of voxels for
//! the bricks a cloud's surface may cross. shaders/modes/cloud_bricks.slang's kernels
//! make all of it anew each frame from the frame's spheres (`build`); nothing of a
//! frame's bricks outlives it.

const BrickMap = @This();

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../../gpu.zig");
const uniforms = @import("../uniforms.zig");
const CloudBench = @import("../CloudBench.zig");
const Spheres = @import("Spheres.zig");

/// What the shaders' `bricks` holds; the cascades' corners follow the camera.
shared: uniforms.BrickMapUniforms,
table: gpu.Buffer,
groups: gpu.Buffer,
rows: gpu.Buffer,
cursor: gpu.Buffer,
slots: gpu.Buffer,
clouds: gpu.Buffer,
arguments: gpu.Buffer,
voxels: gpu.Texture,
/// The kernels that make the bricks, in `steps`' order.
kernels: [steps.len]CloudBench.Kernel,

/// BRICK_SAMPLES, GROUP_BRICKS, SLOT_CLOUDS and GROUP_ROW in the shaders.
const brick_samples = 9;
const group_bricks = 8;
const slot_clouds = 4;
const group_row = 1 << 10;

/// shaders/modes/cloud_bricks.slang's entries in the order they run, and what each
/// runs over: a thread to a brick of the table, a group to a place of the sphere
/// pool, one thread, or a group to a slot of the pool.
const steps = [_]struct { entry: [*:0]const u8, over: enum { table, spheres, once, slots }, lap: ?[]const u8 }{
    .{ .entry = "clear_bricks", .over = .table, .lap = "bricks: clear" },
    .{ .entry = "mark_bricks", .over = .spheres, .lap = "bricks: mark" },
    .{ .entry = "claim_bricks", .over = .spheres, .lap = "bricks: claim" },
    .{ .entry = "attach_clouds", .over = .spheres, .lap = null },
    .{ .entry = "count_bricks", .over = .once, .lap = "bricks: attach" },
    .{ .entry = "fill_bricks", .over = .slots, .lap = "bricks: fill" },
};

pub const Settings = struct {
    /// Bricks per axis of a cascade, a multiple of four groups.
    bricks: u32,
    cascades: u32,
    /// The edge of the first cascade's bricks, in the frame the spheres are in.
    edge: f32,
    /// The pool's slots along x and y, and along z.
    pool_side: u32,
    pool_depth: u32,
};

/// The globals of shaders/clouds/brick_map.slang and modes/cloud_bricks.slang, named
/// as declared there.
pub const Global = enum {
    bricks,
    brick_table,
    brick_table_target,
    brick_groups,
    brick_groups_target,
    brick_rows,
    brick_rows_target,
    brick_cursor,
    brick_slots,
    brick_clouds,
    brick_arguments,
    brick_voxels,
    brick_voxels_target,
};
pub const Params = std.EnumArray(Global, ?gpu.Kernel.Param);

/// The bricks' globals that `kernel` declares.
pub fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    if (params.get(.bricks) != null) try kernel.checkLayout(uniforms.BrickMapUniforms, "bricks");
    return params;
}

pub fn init(device: gpu.Device, settings: Settings) gpu.Kernel.LayoutError!BrickMap {
    assert(settings.bricks % (4 * group_bricks) == 0);
    assert(settings.cascades > 0 and settings.cascades <= uniforms.brick_cascades_max);
    const slot_count = settings.pool_side * settings.pool_side * settings.pool_depth;
    const table = try initBuffer(device, tableLength(settings.bricks, settings.cascades), .{}, "cloud brick table");
    errdefer table.deinit();
    const groups = try initBuffer(device, tableLength(settings.bricks / group_bricks, settings.cascades), .{}, "cloud brick groups");
    errdefer groups.deinit();
    const rows = try initBuffer(device, 2 * settings.cascades, .{}, "cloud brick rows");
    errdefer rows.deinit();
    const cursor = try initBuffer(device, 1, .{ .copy_source = true }, "cloud brick cursor");
    errdefer cursor.deinit();
    const slots = try initBuffer(device, slot_count, .{}, "cloud brick slots");
    errdefer slots.deinit();
    const clouds = try initBuffer(device, @as(u64, slot_count) * slot_clouds, .{}, "cloud brick clouds");
    errdefer clouds.deinit();
    const arguments = try initBuffer(device, 3, .{ .indirect_arguments = true }, "cloud brick arguments");
    errdefer arguments.deinit();
    const voxels: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .r8_unorm,
        .width = settings.pool_side * brick_samples,
        .height = settings.pool_side * brick_samples,
        .depth_or_layers = settings.pool_depth * brick_samples,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud brick voxels",
    });
    errdefer voxels.deinit();
    var kernels: [steps.len]CloudBench.Kernel = undefined;
    var compiled: usize = 0;
    errdefer for (kernels[0..compiled]) |kernel| kernel.deinit();
    for (&kernels, steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_bricks", step.entry, &.{});
        compiled += 1;
    }
    return .{
        .shared = .{
            .size = .{ settings.bricks, settings.cascades, slot_count, settings.pool_side },
            .edge = .{ settings.edge, 0, 0, 0 },
            .texel = .{
                1 / @as(f32, @floatFromInt(voxels.desc.width)),
                1 / @as(f32, @floatFromInt(voxels.desc.height)),
                1 / @as(f32, @floatFromInt(voxels.desc.depth_or_layers)),
                0,
            },
            .corners = @splat(@splat(0)),
        },
        .table = table,
        .groups = groups,
        .rows = rows,
        .cursor = cursor,
        .slots = slots,
        .clouds = clouds,
        .arguments = arguments,
        .voxels = voxels,
        .kernels = kernels,
    };
}

/// The entries of a table of `cascades` cubes of `side` an axis.
fn tableLength(side: u32, cascades: u32) u64 {
    return @as(u64, side) * side * side * cascades;
}

fn initBuffer(device: gpu.Device, elements: u64, extra: struct { indirect_arguments: bool = false, copy_source: bool = false }, label: [*:0]const u8) gpu.Error!gpu.Buffer {
    return .init(device, .{
        .size = elements * @sizeOf(u32),
        .element_size = @sizeOf(u32),
        .usage = .{ .shader_resource = true, .unordered_access = true, .indirect_arguments = extra.indirect_arguments, .copy_source = extra.copy_source },
        .memory = .device,
        .label = label,
    }, null);
}

pub fn deinit(map: BrickMap) void {
    for (map.kernels) |kernel| kernel.deinit();
    map.voxels.deinit();
    map.arguments.deinit();
    map.clouds.deinit();
    map.slots.deinit();
    map.cursor.deinit();
    map.rows.deinit();
    map.groups.deinit();
    map.table.deinit();
}

/// Centres every cascade on `camera`, two groups of bricks at a time, so that its
/// voxels stay where they are while the camera moves within a group and its box is
/// made of whole groups of the next cascade, which lies about it.
pub fn follow(map: *BrickMap, camera: [3]f32) void {
    const half: f32 = @floatFromInt(map.shared.size[0] / 2);
    for (map.shared.corners[0..map.shared.size[1]], 0..) |*corner, cascade| {
        const edge = map.shared.edge[0] * @as(f32, @floatFromInt(@as(u32, 1) << @intCast(cascade)));
        const snap = 2 * group_bricks * edge;
        for (corner[0..3], camera) |*lowest, at| lowest.* = @floor(at / snap) * snap - half * edge;
    }
}

/// Makes the bricks of the spheres in the pool's first `pool_threads` places.
pub fn build(map: *const BrickMap, run: CloudBench.Run, pool_threads: u32) gpu.Error!void {
    assert(pool_threads > 0);
    for (map.kernels, steps) |kernel, step| {
        switch (step.over) {
            .table => try run.dispatch(kernel, kernel.groups(Spheres.rows(tableLength(map.shared.size[0], map.shared.size[1])))),
            .spheres => try run.dispatch(kernel, .{ @min(pool_threads, group_row), std.math.divCeil(u32, pool_threads, group_row) catch unreachable, 1 }),
            .once => try run.dispatch(kernel, .{ 1, 1, 1 }),
            .slots => try run.dispatchIndirect(kernel, map.arguments, 0),
        }
        if (step.lap) |name| try run.lap(name);
    }
}

/// The slots the last frame's bricks took, and the pool's: read back, for a report.
pub fn slotsFilled(map: *const BrickMap, device: gpu.Device) gpu.Error![2]u32 {
    var claimed: u32 = undefined;
    try map.cursor.read(device, 0, std.mem.asBytes(&claimed));
    return .{ claimed, map.shared.size[2] };
}

/// What `global` binds.
pub fn resource(map: *const BrickMap, global: Global) gpu.CommandList.Binding.Resource {
    return switch (global) {
        .bricks => .{ .data = std.mem.asBytes(&map.shared) },
        .brick_table, .brick_table_target => .{ .buffer = map.table },
        .brick_groups, .brick_groups_target => .{ .buffer = map.groups },
        .brick_rows, .brick_rows_target => .{ .buffer = map.rows },
        .brick_cursor => .{ .buffer = map.cursor },
        .brick_slots => .{ .buffer = map.slots },
        .brick_clouds => .{ .buffer = map.clouds },
        .brick_arguments => .{ .buffer = map.arguments },
        .brick_voxels, .brick_voxels_target => .{ .texture = map.voxels },
    };
}
