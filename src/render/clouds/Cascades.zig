//! The clouds' cascades on the GPU (shaders/clouds/cascade_grid.slang): nested cubes of
//! bricks that follow the camera, and per brick the spheres the light's read blends
//! there, which shaders/modes/cloud_cascades.slang's kernels list a cascade at a time.
//! A cascade's lists are built again when it steps or what they are made of changes.

const Cascades = @This();

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../../gpu.zig");

/// What the shaders' `cascades` holds.
uniforms: Uniforms,
/// What their `lists` holds while a cascade's lists are built.
building: [4]u32,
bricks: gpu.Buffer,
lists: gpu.Buffer,
scratch: gpu.Buffer,
cursors: gpu.Buffer,
/// What each cascade's lists were last built of, or null before the first build.
built: [cascades_max]?ListKey,

/// CASCADES_MAX in shaders/clouds/cascade_grid.slang.
pub const cascades_max = 12;
/// BRICK_VALUES there, and SCRATCH_VALUES in shaders/modes/cloud_cascades.slang.
const brick_values = 2;
const scratch_values = 2;

/// CascadeUniforms in shaders/clouds/cascade_grid.slang.
pub const Uniforms = extern struct {
    size: [4]u32,
    edge: [4]f32,
    bounds_low: [4]f32,
    bounds_high: [4]f32,
    firsts: [cascades_max][4]i32,
};

pub const Settings = struct {
    /// Bricks per axis of a cascade, a power of two.
    bricks: u32,
    count: u32,
    /// The edge of cascade 0's bricks, in the frame the spheres are in.
    edge: f32,
    /// The spheres a cascade's lists hold, over all its bricks.
    list_capacity: u32,
};

/// What a cascade's lists are made of: where the cascade lies, and what `source` says
/// of the spheres and of how far the read blends them.
pub const ListKey = struct {
    first: [4]i32,
    reach: f32,
    source: Source,

    pub const Source = struct {
        /// Counts the spheres' changes, and whether their light's cells are measured.
        spheres: u64,
        measured: bool,
        transport: f32,
        blend_across: bool,
    };
};

/// The globals of shaders/clouds/cascade_grid.slang, clouds/sphere_lists.slang and
/// modes/cloud_cascades.slang, named as declared there.
pub const Global = enum {
    cascades,
    lists,
    cascade_bricks,
    cascade_bricks_target,
    cascade_lists,
    cascade_lists_target,
    cascade_scratch,
    cascade_cursors,
};

pub fn init(device: gpu.Device, settings: Settings) gpu.Error!Cascades {
    assert(std.math.isPowerOfTwo(settings.bricks));
    assert(settings.count > 0 and settings.count <= cascades_max);
    const bricks_each = @as(u64, settings.bricks) * settings.bricks * settings.bricks;
    const bricks = try initBuffer(device, bricks_each * settings.count * brick_values, "cloud cascade bricks");
    errdefer bricks.deinit();
    const lists = try initBuffer(device, @as(u64, settings.list_capacity) * settings.count, "cloud cascade lists");
    errdefer lists.deinit();
    const scratch = try initBuffer(device, bricks_each * scratch_values, "cloud cascade scratch");
    errdefer scratch.deinit();
    const cursors = try initBuffer(device, settings.count, "cloud cascade cursors");
    return .{
        .uniforms = .{
            .size = .{ settings.bricks, settings.count, settings.list_capacity, 0 },
            .edge = .{ settings.edge, 0, 0, 0 },
            .bounds_low = @splat(0),
            .bounds_high = @splat(0),
            .firsts = @splat(@splat(0)),
        },
        .building = @splat(0),
        .bricks = bricks,
        .lists = lists,
        .scratch = scratch,
        .cursors = cursors,
        .built = @splat(null),
    };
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

pub fn deinit(cascades: Cascades) void {
    cascades.cursors.deinit();
    cascades.scratch.deinit();
    cascades.lists.deinit();
    cascades.bricks.deinit();
}

pub fn count(cascades: *const Cascades) u32 {
    return cascades.uniforms.size[1];
}

/// Centres every cascade on `camera`, a whole even brick at a time, so that a cascade's
/// bricks each lie in one brick of the next and none moves while the camera stays
/// within a brick.
pub fn follow(cascades: *Cascades, camera: [3]f32) void {
    const half: i32 = @intCast(cascades.uniforms.size[0] / 2);
    for (cascades.uniforms.firsts[0..cascades.count()], 0..) |*first, cascade| {
        const edge = cascades.uniforms.edge[0] * @as(f32, @floatFromInt(@as(u32, 1) << @intCast(cascade)));
        for (first[0..3], camera) |*lowest, at| lowest.* = (@as(i32, @intFromFloat(@floor(at / edge))) - half) & ~@as(i32, 1);
    }
}

/// `cascade`'s key were its lists built now, of spheres whose clouds' surfaces lie
/// within `reach` of their own.
pub fn listKey(cascades: *const Cascades, cascade: u32, reach: f32, source: ListKey.Source) ListKey {
    return .{ .first = cascades.uniforms.firsts[cascade], .reach = reach, .source = source };
}

/// What `global` binds.
pub fn resource(cascades: *const Cascades, global: Global) gpu.CommandList.Binding.Resource {
    return switch (global) {
        .cascades => .{ .data = std.mem.asBytes(&cascades.uniforms) },
        .lists => .{ .data = std.mem.asBytes(&cascades.building) },
        .cascade_bricks, .cascade_bricks_target => .{ .buffer = cascades.bricks },
        .cascade_lists, .cascade_lists_target => .{ .buffer = cascades.lists },
        .cascade_scratch => .{ .buffer = cascades.scratch },
        .cascade_cursors => .{ .buffer = cascades.cursors },
    };
}
