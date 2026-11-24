//! The clouds' spheres on the GPU (shaders/clouds/sphere_pool.slang), made anew each
//! frame from the clouds' records alone, the host's or those of a sky that the GPU
//! places about the camera: shaders/modes/cloud_spheres.slang grows every cloud's
//! spheres into its block of the pool, then fills each sphere's table of the cloud
//! between it and the sun. Nothing of a frame's spheres outlives it.

const Spheres = @This();

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../../gpu.zig");
const uniforms = @import("../uniforms.zig");
const CloudBench = @import("../CloudBench.zig");

/// What the shaders' `pool` holds.
shared: uniforms.SpherePoolUniforms,
records: gpu.Buffer,
spheres: gpu.Buffer,
parents: gpu.Buffer,
sizes: gpu.Buffer,
bands: gpu.Buffer,
sun_tables: gpu.Buffer,
place_clouds: CloudBench.Kernel,
grow: CloudBench.Kernel,
measure_bands: CloudBench.Kernel,
measure_sun: CloudBench.Kernel,
/// The records the GPU holds, `shared.counts[0]` of them.
placed: [clouds_max]Record,

/// The clouds the pool has blocks for.
pub const clouds_max = 2048;
/// CLOUD_SPHERES_MAX in shaders/clouds/cloud_record.slang.
pub const cloud_spheres_max = 128;
/// THREAD_ROW there.
const thread_row = 1 << 16;

/// CloudRecord in shaders/clouds/cloud_record.slang.
pub const Record = extern struct {
    place: [4]f32,
    turn: [4]f32,
    seed: [4]u32,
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
    sphere_bands,
    sphere_bands_target,
    sun_tables,
    sun_tables_target,
};
pub const Params = std.EnumArray(Global, ?gpu.Kernel.Param);

/// The pool's globals that `kernel` declares.
pub fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    if (params.get(.pool) != null) try kernel.checkLayout(uniforms.SpherePoolUniforms, "pool");
    return params;
}

/// `sun_side` lines towards the sun along a side of a sphere's table.
pub fn init(device: gpu.Device, sun_side: u32) gpu.Kernel.LayoutError!Spheres {
    assert(sun_side >= 2);
    const sphere_count: u64 = clouds_max * cloud_spheres_max;
    const records: gpu.Buffer = try .init(device, .{
        .size = clouds_max * @sizeOf(Record),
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
    const sizes = try initBuffer(device, clouds_max, u32, "cloud sizes");
    errdefer sizes.deinit();
    const bands = try initBuffer(device, sphere_count, [2]f32, "cloud sphere bands");
    errdefer bands.deinit();
    const sun_tables = try initBuffer(device, sphere_count * sun_side * sun_side, f32, "cloud sun tables");
    errdefer sun_tables.deinit();
    const place_clouds: CloudBench.Kernel = try .init(device, "modes/cloud_spheres", "place_clouds", &.{});
    errdefer place_clouds.deinit();
    const grow: CloudBench.Kernel = try .init(device, "modes/cloud_spheres", "grow", &.{});
    errdefer grow.deinit();
    const measure_bands: CloudBench.Kernel = try .init(device, "modes/cloud_spheres", "measure_bands", &.{});
    errdefer measure_bands.deinit();
    const measure_sun: CloudBench.Kernel = try .init(device, "modes/cloud_spheres", "measure_sun", &.{});
    return .{
        .shared = .{ .counts = .{ 0, sun_side, 0, 0 }, .sky = @splat(0), .drift = @splat(0) },
        .records = records,
        .spheres = spheres,
        .parents = parents,
        .sizes = sizes,
        .bands = bands,
        .sun_tables = sun_tables,
        .place_clouds = place_clouds,
        .grow = grow,
        .measure_bands = measure_bands,
        .measure_sun = measure_sun,
        .placed = undefined,
    };
}

fn initBuffer(device: gpu.Device, count: u64, comptime Element: type, label: [*:0]const u8) gpu.Error!gpu.Buffer {
    return .init(device, .{
        .size = count * @sizeOf(Element),
        .element_size = @sizeOf(Element),
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .memory = .device,
        .label = label,
    }, null);
}

pub fn deinit(spheres: Spheres) void {
    spheres.measure_sun.deinit();
    spheres.measure_bands.deinit();
    spheres.grow.deinit();
    spheres.place_clouds.deinit();
    spheres.sun_tables.deinit();
    spheres.bands.deinit();
    spheres.sizes.deinit();
    spheres.parents.deinit();
    spheres.spheres.deinit();
    spheres.records.deinit();
}

/// A sky of clouds that the GPU places each frame.
pub const Sky = struct {
    /// The clouds along a side of the square about the camera.
    side: u32,
    /// The edge of a cloud's tile, the height of the clouds' recipes' origins and the
    /// lengths per recipe unit, in the frame the spheres are in.
    tile: f32,
    height: f32,
    scale: f32,
    /// How far the wind has carried the sky along x and z.
    drift: [2]f32,
    /// The scales of billows on every cloud.
    billows: u32,
};

/// The clouds are `sky`'s from the next `make` on.
pub fn placeSky(spheres: *Spheres, sky: Sky) void {
    assert(sky.side > 0 and sky.side * sky.side <= clouds_max);
    spheres.shared.counts[0] = sky.side * sky.side;
    spheres.shared.counts[2] = sky.side;
    spheres.shared.counts[3] = sky.billows;
    spheres.shared.sky = .{ sky.tile, sky.height, sky.scale, 0 };
    spheres.shared.drift = .{ sky.drift[0], sky.drift[1], 0, 0 };
}

/// The clouds are `records`, which the GPU is handed where they differ from those it
/// holds.
pub fn place(spheres: *Spheres, device: gpu.Device, records: []const Record) gpu.Error!void {
    assert(records.len <= clouds_max);
    // A sky's records overwrote the host's.
    const held = if (spheres.shared.counts[2] == 0) spheres.placed[0..spheres.shared.counts[0]] else spheres.placed[0..0];
    spheres.shared.counts[2] = 0;
    if (held.len > 0 and std.mem.eql(u8, std.mem.sliceAsBytes(held), std.mem.sliceAsBytes(records))) return;
    // Frames in flight may still read what the upload replaces.
    try device.waitIdle();
    if (records.len > 0) try spheres.records.upload(device, 0, std.mem.sliceAsBytes(records));
    @memcpy(spheres.placed[0..records.len], records);
    spheres.shared.counts[0] = @intCast(records.len);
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

/// Grows every cloud's spheres, measures their billows' bands and fills their sun
/// tables.
pub fn make(spheres: *const Spheres, run: CloudBench.Run) gpu.Error!void {
    const clouds = spheres.shared.counts[0];
    if (spheres.shared.counts[2] > 0) {
        try run.dispatch(spheres.place_clouds, spheres.place_clouds.groups(.{ clouds, 1, 1 }));
        try run.lap("spheres: place");
    }
    // A group of threads to a cloud.
    try run.dispatch(spheres.grow, .{ clouds, 1, 1 });
    try run.lap("spheres: grow");
    try run.dispatch(spheres.measure_bands, spheres.measure_bands.groups(rows(spheres.poolThreads())));
    try run.lap("spheres: bands");
    const side = spheres.shared.counts[1];
    try run.dispatch(spheres.measure_sun, spheres.measure_sun.groups(rows(@as(u64, spheres.poolThreads()) * side * side)));
    try run.lap("spheres: sun tables");
}

/// What `global` binds.
pub fn resource(spheres: *const Spheres, global: Global) gpu.CommandList.Binding.Resource {
    return switch (global) {
        .pool => .{ .data = std.mem.asBytes(&spheres.shared) },
        .cloud_records, .cloud_records_target => .{ .buffer = spheres.records },
        .cloud_spheres, .cloud_spheres_target => .{ .buffer = spheres.spheres },
        .cloud_parents_target => .{ .buffer = spheres.parents },
        .cloud_sizes, .cloud_sizes_target => .{ .buffer = spheres.sizes },
        .sphere_bands, .sphere_bands_target => .{ .buffer = spheres.bands },
        .sun_tables, .sun_tables_target => .{ .buffer = spheres.sun_tables },
    };
}
