//! The clouds' spheres on the GPU (shaders/clouds/sphere_pool.slang), made from the
//! clouds' records alone, the host's or those of a sky that the GPU places about the
//! camera: shaders/modes/cloud_spheres.slang grows a cloud's spheres into its block of
//! the pool and measures where each one's billows may put its surface. The host's
//! clouds grow every frame; a sky's in rounds, and whenever their records change.

const Spheres = @This();

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../../gpu.zig");
const uniforms = @import("../uniforms.zig");
const CloudBench = @import("../CloudBench.zig");
const scene = @import("../scene.zig");

/// What the shaders' `pool` holds.
shared: uniforms.SpherePoolUniforms,
records: gpu.Buffer,
spheres: gpu.Buffer,
parents: gpu.Buffer,
sizes: gpu.Buffer,
boxes: gpu.Buffer,
bands: gpu.Buffer,
parts: gpu.Buffer,
towers: gpu.Buffer,
profiles: gpu.Buffer,
grows: gpu.Buffer,
distant: ?gpu.Buffer = null,
place_clouds: CloudBench.Kernel,
grow: CloudBench.Kernel,
/// The host's records the GPU holds, `shared.counts[0]` of them: the config's
/// clouds, never a sky's.
placed: [scene.CloudBench.volume_count]Record,
/// The clouds the pool has blocks for.
clouds_room: u32,
/// The frames made so far, whose count picks a sky's round.
frames: u32,
/// Remaining periodic regrow rounds after a cloud/billow shape edit (0 = skip periodic regrow).
dirty_rounds: u32,
/// Remaining budgeted placement passes after the last input change.
placement_passes: u32 = 0,
/// Whether the sky's sphere pool has completed its initial unbudgeted cold build.
initialized: bool,

/// The clouds the pool has blocks for at most.
pub const clouds_max = 96 * 96;
/// CLOUD_SPHERES_MAX in shaders/clouds/cloud_record.slang.
pub const cloud_spheres_max = 1024;
const DistantGrid = scene.CloudBench.DistantGrid;
/// One header and up to eight lobes per distant tile.
const distant_stride = 9;
/// THREAD_ROW there.
const thread_row = 1 << 16;

/// CloudRecord in shaders/clouds/cloud_record.slang.
pub const Record = extern struct {
    place: [4]f32,
    turn: [4]f32,
    seed: [4]u32,
    shape: [4]f32,
};

/// The globals of shaders/clouds/sphere_pool.slang and modes/cloud_spheres.slang,
/// named as declared there.
pub const Global = enum {
    pool,
    cloud_records,
    cloud_records_target,
    cloud_spheres,
    cloud_spheres_target,
    cloud_parents_target,
    cloud_sizes,
    cloud_sizes_target,
    cloud_boxes,
    cloud_boxes_target,
    sphere_bands,
    sphere_bands_target,
    sphere_parts,
    sphere_parts_target,
    sphere_towers,
    sphere_towers_target,
    cloud_profiles,
    cloud_profiles_target,
    cloud_grows_target,
    distant_mounds,
    distant_mounds_target,
};
pub const Params = std.EnumArray(Global, ?gpu.Kernel.Param);

/// The pool's globals that `kernel` declares.
pub fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    if (params.get(.pool) != null) try kernel.checkLayout(uniforms.SpherePoolUniforms, "pool");
    return params;
}

/// A pool with blocks for `clouds_room` clouds.
pub fn init(device: gpu.Device, clouds_room: u32) gpu.Kernel.LayoutError!Spheres {
    assert(clouds_room >= scene.CloudBench.volume_count and clouds_room <= clouds_max);
    const sphere_count: u64 = @as(u64, clouds_room) * cloud_spheres_max;
    const records: gpu.Buffer = try .init(device, .{
        .size = clouds_room * @sizeOf(Record),
        .element_size = @sizeOf(Record),
        .usage = .{ .shader_resource = true, .unordered_access = true, .copy_destination = true },
        .memory = .device,
        .label = "cloud records",
    }, null);
    errdefer records.deinit();
    const spheres = try initBuffer(device, sphere_count, [4]f32, "cloud spheres");
    errdefer spheres.deinit();
    const parents = try initBuffer(device, sphere_count, u32, "cloud sphere parents");
    errdefer parents.deinit();
    const sizes = try initBuffer(device, clouds_room, u32, "cloud sizes");
    errdefer sizes.deinit();
    const boxes = try initBuffer(device, clouds_room, [4]f32, "cloud boxes");
    errdefer boxes.deinit();
    const bands = try initBuffer(device, sphere_count, [4]f32, "cloud sphere bands");
    errdefer bands.deinit();
    const parts = try initBuffer(device, sphere_count, [4]f32, "cloud sphere parts");
    errdefer parts.deinit();
    const towers = try initBuffer(device, sphere_count, [4]f32, "cloud sphere towers");
    errdefer towers.deinit();
    const profiles = try initBuffer(device, clouds_room, [4]f32, "cloud profiles");
    errdefer profiles.deinit();
    const grows: gpu.Buffer = try .init(device, .{
        .size = (clouds_room + 1) * @sizeOf(u32),
        .element_size = @sizeOf(u32),
        .usage = .{ .shader_resource = true, .unordered_access = true, .copy_destination = true },
        .memory = .device,
        .label = "cloud grows",
    }, null);
    errdefer grows.deinit();
    const zero_counter: [1]u32 = .{0};
    try grows.upload(device, @as(u64, clouds_room) * @sizeOf(u32), std.mem.asBytes(&zero_counter));
    const place_clouds: CloudBench.Kernel = try .init(device, "modes/cloud_spheres", "place_clouds", &.{});
    errdefer place_clouds.deinit();
    const grow: CloudBench.Kernel = try .init(device, "modes/cloud_spheres", "grow", &.{});
    return .{
        .shared = .{ .counts = @splat(0), .sky = @splat(0), .drift = @splat(0), .far = @splat(0), .cover = @splat(0), .sizes = @splat(0), .footprint = @splat(0), .classes = @splat(@splat(0)), .water = @splat(0), .droplets = @splat(0), .grow = @splat(0) },
        .records = records,
        .spheres = spheres,
        .parents = parents,
        .sizes = sizes,
        .boxes = boxes,
        .bands = bands,
        .parts = parts,
        .towers = towers,
        .profiles = profiles,
        .grows = grows,
        .place_clouds = place_clouds,
        .grow = grow,
        .placed = undefined,
        .clouds_room = clouds_room,
        .frames = 0,
        .dirty_rounds = 0,
        .initialized = false,
    };
}

fn initBuffer(device: gpu.Device, count: u64, comptime Element: type, label: [*:0]const u8) gpu.Error!gpu.Buffer {
    return .init(device, .{
        .size = count * @sizeOf(Element),
        .element_size = @sizeOf(Element),
        .usage = .{ .shader_resource = true, .unordered_access = true, .copy_source = true },
        .memory = .device,
        .label = label,
    }, null);
}

pub fn deinit(spheres: Spheres) void {
    spheres.grow.deinit();
    spheres.place_clouds.deinit();
    if (spheres.distant) |buffer| buffer.deinit();
    spheres.grows.deinit();
    spheres.profiles.deinit();
    spheres.towers.deinit();
    spheres.parts.deinit();
    spheres.bands.deinit();
    spheres.boxes.deinit();
    spheres.sizes.deinit();
    spheres.parents.deinit();
    spheres.spheres.deinit();
    spheres.records.deinit();
}

/// A sky of clouds that the GPU places each frame.
pub const Sky = struct {
    /// The clouds along a side of the square about the camera.
    side: u32,
    distant: bool,
    seed: u32,
    /// The edge of a cloud's tile, the height of the clouds' recipes' origins and the
    /// lengths per recipe unit, in the frame the spheres are in.
    tile: f32,
    height: f32,
    scale: f32,
    /// How many tiles a cloud's spheres may lie from its own.
    reach: f32,
    /// How far the wind has carried the sky along x and z.
    drift: [2]f32,
    /// Living convective evolution clock in seconds (0 when wind is paused).
    evolve_s: f32 = 0,
    /// Use the previous multi-headed terraced canopy & meandering column shaping.
    canopy: bool = false,
    /// The scales of billows on every cloud.
    billows: u32,
    /// SpherePoolUniforms' `far`, but for its unused last, its `cover` and its `sizes`.
    far: [3]f32,
    cover: [4]f32,
    sizes: [4]f32,
    /// SpherePoolUniforms' `droplets.z` and `droplets.w`.
    smoothing: f32,
    dilution: f32,
};

/// The clouds are `sky`'s from the next `make` on.
pub fn placeSky(spheres: *Spheres, sky: Sky) void {
    assert(sky.side > 0 and sky.side * sky.side <= spheres.clouds_room);
    assert(sky.far[2] >= 1 and sky.far[2] <= cloud_spheres_max);
    assert(sky.sizes[0] > 0 and sky.sizes[0] <= sky.sizes[1]);
    spheres.shared.counts[0] = sky.side * sky.side;
    spheres.shared.counts[1] = sky.seed;
    spheres.shared.counts[2] = sky.side;
    spheres.shared.counts[3] = sky.billows;
    spheres.shared.sky = .{ sky.tile, sky.height, sky.scale, sky.reach };
    const grid: DistantGrid = if (sky.distant) .init(sky.tile, sky.side) else .{};
    spheres.shared.far = .{ sky.far[0], sky.far[1], sky.far[2], DistantGrid.radius };
    spheres.shared.cover = sky.cover;
    spheres.shared.sizes = sky.sizes;
    spheres.shared.drift = .{ sky.drift[0], sky.drift[1], sky.evolve_s, @floatFromInt(grid.side) };
    const cumulus = scene.CloudBench.Cumulus;
    const metres_per_unit = scene.CloudBench.origin[3];
    spheres.shared.footprint = .{ cumulus.length_least, grid.near_radius, cumulus.classes_drawn, cumulus.surface_dimension };
    const classes = if (sky.canopy) cumulus.canopy_classes else cumulus.classes;
    for (classes, 0..) |class, k| {
        const m = metres_per_unit;
        spheres.shared.classes[3 * k] = .{ @floatCast(class.width_m[0] / m), @floatCast(class.width_m[1] / m), @floatCast(class.depth_m[0] / m), @floatCast(class.depth_m[1] / m) };
        spheres.shared.classes[3 * k + 1] = .{ @floatCast(class.depth_per_width[0]), @floatCast(class.depth_per_width[1]), @floatCast(class.turrets[0]), @floatCast(class.turrets[1]) };
        spheres.shared.classes[3 * k + 2] = .{ @floatCast(class.turret_width_m[0] / m), @floatCast(class.turret_width_m[1] / m), @floatCast(class.protrusion_per_width[0]), @floatCast(class.protrusion_per_width[1]) };
    }
    spheres.shared.water = .{ @floatCast(cumulus.adiabatic_share[0]), @floatCast(cumulus.adiabatic_share[1]), @floatCast(cumulus.water_per_rise[0]), @floatCast(cumulus.water_per_rise[1]) };
    spheres.shared.droplets = .{ @floatCast(cumulus.droplets[0]), @floatCast(cumulus.droplets[1]), sky.smoothing, sky.dilution };
}

/// The clouds are `records`, which the GPU is handed where they differ from those it
/// holds.
pub fn place(spheres: *Spheres, device: gpu.Device, records: []const Record) gpu.Error!void {
    assert(records.len <= spheres.placed.len);
    // A sky's records overwrote the host's.
    const held = if (spheres.shared.counts[2] == 0) spheres.placed[0..spheres.shared.counts[0]] else spheres.placed[0..0];
    spheres.shared.counts[2] = 0;
    spheres.shared.drift[3] = 0;
    spheres.shared.footprint[1] = 0;
    // The count alone hides any old records. An empty sky has no uploads
    // to synchronize with draws still in flight.
    if (records.len == 0) {
        spheres.shared.counts[0] = 0;
        return;
    }
    if (std.mem.eql(u8, std.mem.sliceAsBytes(held), std.mem.sliceAsBytes(records))) return;
    // Frames in flight may still read what the upload replaces.
    try device.waitIdle();
    try spheres.records.upload(device, 0, std.mem.sliceAsBytes(records));
    const every: [scene.CloudBench.volume_count]u32 = @splat(1);
    try spheres.grows.upload(device, 0, std.mem.sliceAsBytes(every[0..records.len]));
    @memcpy(spheres.placed[0..records.len], records);
    spheres.shared.counts[0] = @intCast(records.len);
}

pub fn distantTiles(spheres: *const Spheres) u32 {
    const side: u32 = @intFromFloat(spheres.shared.drift[3]);
    return side * side;
}

/// Grow geometrically so dragging the slider rarely waits on frames in flight.
fn reserveDistant(spheres: *Spheres, device: gpu.Device, tiles: u32) gpu.Error!void {
    const held = if (spheres.distant) |buffer| buffer.size / (distant_stride * @sizeOf([4]f32)) else 0;
    if (tiles <= held) return;
    // Widen before multiplying by the stride. @min infers only u18 here.
    const capacity: u64 = @min(DistantGrid.max_side * DistantGrid.max_side, @max(tiles, 2 * held));
    const buffer = try initBuffer(device, capacity * distant_stride, [4]f32, "distant mounds");
    errdefer buffer.deinit();
    if (spheres.distant) |old| {
        try device.waitIdle();
        old.deinit();
    }
    spheres.distant = buffer;
}

/// The pool's places that the clouds' blocks span, a kernel's threads over them.
pub fn poolThreads(spheres: *const Spheres) u32 {
    return spheres.shared.counts[0] * cloud_spheres_max;
}

/// The thread counts of a kernel that runs a thread to each of `elements`, laid out
/// as shaders/clouds/cloud_record.slang's `thread_index` reads them.
pub fn rows(elements: u64) [3]u32 {
    return .{ @intCast(@min(elements, thread_row)), @intCast(@max(std.math.divCeil(u64, elements, thread_row) catch unreachable, 1)), 1 };
}

/// Resets initialization so the next `make` grows every cloud without a per-frame cap.
pub fn forget(spheres: *Spheres) void {
    spheres.initialized = false;
    spheres.dirty_rounds = 0;
}

/// Grows the spheres of the clouds that grow this frame, a sky's in `rounds`, with
/// their billows' bands. When `budget > 0` and the sky is already initialized, caps
/// `!same` regrows per frame and skips periodic rounds once `dirty_rounds` drains to 0.
pub fn make(spheres: *Spheres, run: CloudBench.Run, rounds: u32, budget: u32, changed: bool) gpu.Error!void {
    assert(std.math.isPowerOfTwo(rounds));
    const clouds = spheres.shared.counts[0];
    if (clouds == 0) return;
    const cold = !spheres.initialized or rounds == 1 or budget == 0;
    const active_rounds: u32 = if (cold) 1 else if (spheres.dirty_rounds > 0) rounds else 0;
    if (!cold and spheres.dirty_rounds > 0) spheres.dirty_rounds -= 1;
    const grow_budget: u32 = if (cold) 0 else budget;
    spheres.shared.grow = .{ if (active_rounds > 0) spheres.frames & (active_rounds - 1) else 0, active_rounds, grow_budget, spheres.clouds_room };
    spheres.frames +%= 1;
    spheres.initialized = true;
    if (spheres.shared.counts[2] > 0) {
        // place_clouds admits up to budget changed tiles per pass. Even
        // when every tile changes, this many identical passes suffice.
        // Cold placement visits all tiles without a budget. A shifted
        // brick grid still needs the distant tiles for its new voxels.
        if (cold) {
            spheres.placement_passes = 0;
        } else if (changed) {
            spheres.placement_passes = std.math.divCeil(u32, clouds, budget) catch unreachable;
        }
        if (!cold and active_rounds == 0 and !run.mode.bricks.any_made and spheres.placement_passes == 0) return;
        spheres.placement_passes -|= 1;
        const tiles = spheres.distantTiles();
        try spheres.reserveDistant(run.shared.device, tiles);
        // The distant grid is only sampled during voxel fill.
        const extra = if (cold or run.mode.bricks.any_made) tiles else 0;
        try run.dispatch(spheres.place_clouds, spheres.place_clouds.groups(.{ clouds + extra, 1, 1 }));
        try run.lap("spheres: place");
    }
    // A group of threads to a cloud.
    try run.dispatch(spheres.grow, .{ clouds, 1, 1 });
    try run.lap("spheres: grow");
}

/// What `global` binds.
pub fn resource(spheres: *const Spheres, global: Global) gpu.CommandList.Binding.Resource {
    return switch (global) {
        .pool => .{ .data = std.mem.asBytes(&spheres.shared) },
        .cloud_records, .cloud_records_target => .{ .buffer = spheres.records },
        .cloud_spheres, .cloud_spheres_target => .{ .buffer = spheres.spheres },
        .cloud_parents_target => .{ .buffer = spheres.parents },
        .cloud_sizes, .cloud_sizes_target => .{ .buffer = spheres.sizes },
        .cloud_boxes, .cloud_boxes_target => .{ .buffer = spheres.boxes },
        .sphere_bands, .sphere_bands_target => .{ .buffer = spheres.bands },
        .sphere_parts, .sphere_parts_target => .{ .buffer = spheres.parts },
        .sphere_towers, .sphere_towers_target => .{ .buffer = spheres.towers },
        .cloud_profiles, .cloud_profiles_target => .{ .buffer = spheres.profiles },
        .cloud_grows_target => .{ .buffer = spheres.grows },
        .distant_mounds, .distant_mounds_target => .{ .buffer = spheres.distant orelse spheres.spheres },
    };
}
