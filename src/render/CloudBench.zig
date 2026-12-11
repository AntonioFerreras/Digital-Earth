//! The `cloud_bench` render mode (shaders/modes/cloud_bench.slang): the clouds that
//! `Renderer.Shared.cloud_volumes` names, placed as the frame's `cloud_volumes` says,
//! or a sky of them about the camera. Every frame grows the clouds' spheres from their
//! records (clouds/Spheres.zig) and fills bricks of voxels about the camera from them
//! (clouds/BrickMap.zig), every brick or those its earlier frames cannot give. The bricks are
//! path-traced as the reference and marched as the approximation, each into an
//! accumulation of its own, then resolved into the frame as
//! `Renderer.Frame.cloud_bench`'s view asks. Each accumulation restarts only when its
//! own inputs change, so the reference keeps converging while the approximation's
//! settings are tuned, and only what the view shows is rendered. The light, the sky's
//! radiance and the sun's irradiance at the clouds
//! (shaders/modes/cloud_bench_sky.slang), is rebaked whenever the sun or the atmosphere
//! changes, and the background, the sky through the camera at a quarter of the frame,
//! whenever the reference restarts.

const std = @import("std");
const gpu = @import("../gpu.zig");
const uniforms = @import("uniforms.zig");
const scene = @import("scene.zig");
const ModeKernel = @import("ModeKernel.zig");
const MultipleScatteringLut = @import("MultipleScatteringLut.zig");
const Spheres = @import("clouds/Spheres.zig");
const BrickMap = @import("clouds/BrickMap.zig");
const SphereGraph = @import("clouds/SphereGraph.zig");
const Billows = @import("clouds/Billows.zig");
pub const LightNetwork = @import("clouds/LightNetwork.zig");
const BlueNoise = @import("BlueNoise.zig");
const GpuLaps = @import("GpuLaps.zig");
const Renderer = @import("Renderer.zig");

const CloudBench = @This();

const volume_count = scene.CloudBench.volume_count;

/// `resolve_main`, which writes the frame, and the globals it declares.
kernel: ModeKernel,
resolve_globals: Globals,
reference: Kernel,
approximation: Kernel,
/// The approximation lit by the view network: the march, which lists the network's
/// points; their groups; the network at them; and the pixels gathering their light.
view_network: Kernel,
view_network_point_groups: Kernel,
view_network_points: Kernel,
view_network_points_mips: Kernel,
view_network_gather: Kernel,
/// The approximation lit by the sphere light.
sphere_light: Kernel,
preview: Kernel,
cascades: Kernel,
parts: Kernel,
air_bake: Kernel,
sky_bake: Kernel,
sun_bake: Kernel,
sky_nodes_bake: Kernel,
/// The clouds as each frame makes them, and the bricks of voxels it fills from them.
spheres: Spheres,
bricks: BrickMap,
/// The last frame's `BrickMap.voxelPixels`.
voxel_pixels: f64,
/// The sphere light's cells, null until a frame first asks for them: they are large.
graph: ?SphereGraph,
graph_placeholder: SphereGraph.Placeholder,
/// The billows that displace the spheres' surfaces.
billows: Billows,
/// The light network's samples, null until a run asks for them.
network: ?LightNetwork,
/// The sun's direction of the last frame recorded, for the samples' header.
sun_direction: [4]f32,
/// The air in linear Rec.709 (shaders/clouds/air.slang).
air: gpu.Texture,
sky: gpu.Texture,
sun: gpu.Texture,
blue_noise: gpu.Texture,
/// The sky's march reads the atmosphere's table, rebaked when the preset changes.
atmosphere: MultipleScatteringLut,
atmosphere_stale: bool,
/// Null until the first frame sizes them.
reference_sums: ?ReferenceSums,
approximation_sums: ?ApproximationSums,
/// What the light was baked for.
light_key: ?LightKey,
device: gpu.Device,
/// Each part of a frame's work on the GPU, timed.
laps: GpuLaps,
reference_key: ?Key,
/// The approximation also restarts with the scene's model constants and with what its
/// march alone reads.
approximation_key: ?struct {
    key: Key,
    scene: uniforms.SceneUniforms,
    march: [4]f32,
},

/// The bench's globals that a kernel may declare, named as in the shaders.
const Global = enum {
    bench,
    bench_reference,
    bench_approximation,
    bench_points,
    bench_pixel_points,
    bench_point_count,
    bench_air,
    bench_air_target,
    bench_sky,
    bench_sky_target,
    bench_sun,
    bench_sun_target,
    blue_noise,
    multiple_scattering_lut,
};
const Params = std.EnumArray(Global, ?gpu.Kernel.Param);
const binding_count_max = std.enums.values(Global).len + std.enums.values(Spheres.Global).len + std.enums.values(BrickMap.Global).len + std.enums.values(SphereGraph.Global).len + std.enums.values(Billows.Global).len + std.enums.values(LightNetwork.Global).len;

/// The sphere light's cells for a pool of `clouds_room` clouds: room for 8
/// neighbours a sphere of the pool's.
fn graphSettings(clouds_room: u32) SphereGraph.Settings {
    const places = clouds_room * Spheres.cloud_spheres_max;
    return .{ .places = places, .neighbours = 8 * places, .cut_cells = 1 << 16 };
}
/// The bricks of voxels: the first cascade's bricks 64 m, so its voxels 8 m, 128
/// bricks an axis; its box is 8 km across and the seventh's 524 km. The pool
/// holds 1,048,576 bricks, room for the bricks about a camera close under a cumulus
/// base whose wisps deepen its edge (docs/research/20261127-light-network.md);
/// the spheres' lists 8,388,608 words, room for a cumulus sky's where each cascade
/// lists the spheres under the cascade before as well, as it does where a frame
/// fills one cascade.
const brick_settings: BrickMap.Settings = .{ .bricks = 128, .cascades = 7, .edge = 6.4, .pool_side = 64, .pool_depth = 256, .list_words = 1 << 23 };

const network_bricks: LightNetwork.Bricks = .{ .bricks = brick_settings.bricks, .cascades = brick_settings.cascades, .pool_side = brick_settings.pool_side, .pool_depth = brick_settings.pool_depth };

comptime {
    std.debug.assert(scene.CloudBench.sky_side_max * scene.CloudBench.sky_side_max <= Spheres.clouds_max);
    std.debug.assert(scene.CloudBench.sky_far_spheres_max == Spheres.cloud_spheres_max);
}

/// Where a kernel declares the bench's globals, the sphere pool's, the bricks' and the
/// billows'.
const Globals = struct {
    bench: Params,
    spheres: Spheres.Params,
    bricks: BrickMap.Params,
    graph: SphereGraph.Params,
    billows: Billows.Params,
    network: LightNetwork.Params,

    fn find(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Globals {
        return .{
            .bench = try findParams(kernel),
            .spheres = try Spheres.findParams(kernel),
            .bricks = try BrickMap.findParams(kernel),
            .graph = try SphereGraph.findParams(kernel),
            .billows = try Billows.findParams(kernel),
            .network = try LightNetwork.findParams(kernel),
        };
    }
};

/// A kernel on the bench's globals.
pub const Kernel = struct {
    mode_kernel: ModeKernel,
    globals: Globals,

    pub fn init(device: gpu.Device, module: [*:0]const u8, entry: [*:0]const u8, generic_args: []const [*:0]const u8) gpu.Kernel.LayoutError!Kernel {
        const mode_kernel: ModeKernel = try .init(device, module, entry, generic_args);
        errdefer mode_kernel.deinit();
        return .{ .mode_kernel = mode_kernel, .globals = try .find(mode_kernel.kernel) };
    }

    pub fn deinit(kernel: Kernel) void {
        kernel.mode_kernel.deinit();
    }

    /// The thread groups that cover `threads` of the kernel's.
    pub fn groups(kernel: Kernel, threads: [3]u32) [3]u32 {
        return kernel.mode_kernel.kernel.groupCount(threads);
    }
};

/// A frame being recorded, for those that dispatch the bench's kernels into it.
pub const Run = struct {
    mode: *const CloudBench,
    command_list: gpu.CommandList,
    shared: *const Renderer.Shared,
    frame: *const Renderer.Frame,
    laps: *GpuLaps,

    pub fn dispatch(run: Run, kernel: Kernel, groups: [3]u32) gpu.Error!void {
        try run.mode.dispatch(kernel, run.command_list, run.shared, run.frame, groups);
    }

    /// `dispatch` over the group counts `arguments` holds at `offset` once the list's
    /// work so far has run.
    pub fn dispatchIndirect(run: Run, kernel: Kernel, arguments: gpu.Buffer, offset: u64) gpu.Error!void {
        var buffer: [binding_count_max]gpu.CommandList.Binding = undefined;
        try kernel.mode_kernel.dispatchIndirect(run.command_list, run.shared, run.frame, run.mode.bind(kernel, run.frame, &buffer), arguments, offset);
    }

    /// Ends the part `name` of the frame's work.
    pub fn lap(run: Run, name: []const u8) gpu.Error!void {
        try run.laps.end(run.command_list, name);
    }
};

/// The reference's accumulation, at the image's size.
const ReferenceSums = struct {
    size: [2]u32,
    sum: gpu.Texture,
    samples: u32 = 0,

    fn init(device: gpu.Device, size: [2]u32) gpu.Error!ReferenceSums {
        return .{ .size = size, .sum = try initAccumulation(device, size, "cloud bench reference") };
    }

    fn deinit(sums: ReferenceSums) void {
        sums.sum.deinit();
    }
};

/// The approximation's accumulation, at its render size, and what the view network
/// lists of its pixels.
const ApproximationSums = struct {
    size: [2]u32,
    sum: gpu.Texture,
    /// The view network's points, its pixels' marches, and the points' count and
    /// groups (shaders/modes/cloud_bench.slang's `bench_points`, `bench_pixel_points`
    /// and `bench_point_count`).
    points: gpu.Buffer,
    pixel_points: gpu.Buffer,
    point_count: gpu.Buffer,
    samples: u32 = 0,

    fn init(device: gpu.Device, size: [2]u32) gpu.Error!ApproximationSums {
        const sum = try initAccumulation(device, size, "cloud bench approximation");
        errdefer sum.deinit();
        const pixels = @as(u64, size[0]) * size[1];
        const points = try initListBuffer(device, pixels * scene.CloudBench.view_network_points_max, "cloud bench view network points");
        errdefer points.deinit();
        const pixel_points = try initListBuffer(device, 3 * pixels, "cloud bench view network pixels");
        errdefer pixel_points.deinit();
        const point_count = try gpu.Buffer.init(device, .{
            .size = point_count_words * @sizeOf(u32),
            .element_size = @sizeOf(u32),
            .usage = .{ .shader_resource = true, .unordered_access = true, .indirect_arguments = true },
            .memory = .device,
            .label = "cloud bench view network point count",
        }, std.mem.asBytes(&@as([point_count_words]u32, @splat(0))));
        return .{ .size = size, .sum = sum, .points = points, .pixel_points = pixel_points, .point_count = point_count };
    }

    fn deinit(sums: ApproximationSums) void {
        sums.sum.deinit();
        sums.points.deinit();
        sums.pixel_points.deinit();
        sums.point_count.deinit();
    }
};

/// `held`, made anew at `size` where it is not already that size.
fn sized(comptime Sums: type, device: gpu.Device, held: *?Sums, size: [2]u32) gpu.Error!*Sums {
    if (held.*) |sums| {
        if (std.mem.eql(u32, &sums.size, &size)) return &held.*.?;
        // Frames in flight may still write them.
        try device.waitIdle();
        sums.deinit();
        held.* = null;
    }
    held.* = try .init(device, size);
    return &held.*.?;
}

/// The sky's light also depends on where it is taken.
pub const LightKey = struct { sun_direction: [4]f32, media: [4]f32, centre: [4]f32 };

/// The clouds the config names, as the sphere pool grows them where they are placed.
const Clouds = struct {
    records: [volume_count]Spheres.Record,
    count: u32,

    fn init(sources: *const Renderer.CloudVolumes, placements: *const [volume_count]scene.CloudBench.Placement) Clouds {
        const Bench = scene.CloudBench;
        var clouds: Clouds = .{ .records = @splat(std.mem.zeroes(Spheres.Record)), .count = 0 };
        for (sources, placements) |maybe_source, placement| {
            const source = maybe_source orelse continue;
            const at = placement.place(Bench.cloud_box, .{ 0, 0, 0 });
            const yaw = placement.yaw();
            clouds.records[clouds.count] = .{
                .place = .{ @floatCast(at[0]), @floatCast(at[1]), @floatCast(at[2]), @floatCast(placement.scale * Bench.recipe_unit) },
                .turn = .{ @floatCast(@cos(yaw)), @floatCast(@sin(yaw)), source.gap, 1 },
                .seed = .{ source.seed, Spheres.cloud_spheres_max, if (source.billowy) Billows.scale_count else 0, 0 },
                .shape = @splat(0),
            };
            clouds.count += 1;
        }
        return clouds;
    }

    fn slice(clouds: *const Clouds) []const Spheres.Record {
        return clouds.records[0..clouds.count];
    }

    /// Where the sky and the sun are taken for them, planet-centred metres: the middle
    /// of the recipes' origins, or the bench's own with no cloud.
    fn centre(clouds: *const Clouds) [4]f32 {
        const origin = scene.CloudBench.origin;
        var low: [3]f32 = @splat(std.math.floatMax(f32));
        var high: [3]f32 = @splat(-std.math.floatMax(f32));
        for (clouds.slice()) |cloud| {
            for (&low, &high, cloud.place[0..3]) |*least, *most, at| {
                least.* = @min(least.*, at);
                most.* = @max(most.*, at);
            }
        }
        if (clouds.count == 0) return .{ origin[0], origin[1], origin[2], 0 };
        var result: [4]f32 = @splat(0);
        for (result[0..3], origin[0..3], low, high) |*c, o, least, most| c.* = o + origin[3] * 0.5 * (least + most);
        return result;
    }
};

/// What an accumulation's image depends on: the camera, the sun, the atmosphere, the
/// clouds, and the bench but for its view and what the approximation alone reads.
const Key = struct {
    frame: uniforms.FrameUniforms,
    media: [4]f32,
    bench: uniforms.CloudBenchUniforms,
    clouds: Clouds,

    fn init(frame: *const Renderer.Frame, clouds: Clouds) Key {
        var key: Key = .{ .frame = frame.uniforms, .media = frame.scene.media, .bench = frame.cloud_bench, .clouds = clouds };
        key.frame.frame[0] = 0;
        key.bench.options[0] = 0;
        key.bench.march = @splat(0);
        key.bench.render = @splat(0);
        return key;
    }
};

/// BENCH_SKY_SIZE in shaders/clouds/bench_frame.slang.
const sky_size = [2]u32{ 256, 128 };
/// BENCH_AIR_SIZE in shaders/clouds/air.slang: the multiple-scattering table's
/// texels across, and its rows and one more.
const air_size: [2]u32 = .{ MultipleScatteringLut.size[0], MultipleScatteringLut.size[1] + 1 };
/// SH3_COUNT in shaders/common/spherical_harmonics.slang.
const sh_count = 16;
/// The sun's irradiance, then the sky's harmonics and its nodes' radiances.
const sun_texels = 1 + sh_count + LightNetwork.sky_nodes;

pub const InitError = gpu.Kernel.LayoutError || std.mem.Allocator.Error;

pub fn init(gpa: std.mem.Allocator, shared: *const Renderer.Shared) InitError!CloudBench {
    const device = shared.device;
    const kernel: ModeKernel = try .init(device, "modes/cloud_bench", "resolve_main", &.{});
    errdefer kernel.deinit();
    const reference: Kernel = try .init(device, "modes/cloud_bench", "reference_main", &.{});
    errdefer reference.deinit();
    const approximation: Kernel = try .init(device, "modes/cloud_bench", "approximation_main", &.{});
    errdefer approximation.deinit();
    const sphere_light: Kernel = try .init(device, "modes/cloud_bench", "sphere_light_main", &.{});
    errdefer sphere_light.deinit();
    const view_network: Kernel = try .init(device, "modes/cloud_bench", "view_network_main", &.{});
    errdefer view_network.deinit();
    const view_network_point_groups: Kernel = try .init(device, "modes/cloud_bench", "view_network_point_groups", &.{});
    errdefer view_network_point_groups.deinit();
    const view_network_points: Kernel = try .init(device, "modes/cloud_bench", "view_network_points", &.{});
    errdefer view_network_points.deinit();
    const view_network_points_mips: Kernel = try .init(device, "modes/cloud_bench", "view_network_points_mips", &.{});
    errdefer view_network_points_mips.deinit();
    const view_network_gather: Kernel = try .init(device, "modes/cloud_bench", "view_network_gather", &.{});
    errdefer view_network_gather.deinit();
    const preview: Kernel = try .init(device, "modes/cloud_bench", "preview_main", &.{});
    errdefer preview.deinit();
    const cascades: Kernel = try .init(device, "modes/cloud_bench", "cascades_main", &.{});
    errdefer cascades.deinit();
    const parts: Kernel = try .init(device, "modes/cloud_bench", "parts_main", &.{});
    errdefer parts.deinit();
    const air_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_air", &.{});
    errdefer air_bake.deinit();
    const sky_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_sky", &.{});
    errdefer sky_bake.deinit();
    const sun_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_sun", &.{});
    errdefer sun_bake.deinit();
    const sky_nodes_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_sky_nodes", &.{});
    errdefer sky_nodes_bake.deinit();
    const spheres: Spheres = try .init(device, shared.clouds_room);
    errdefer spheres.deinit();
    const bricks: BrickMap = try .init(device, brick_settings);
    errdefer bricks.deinit();
    const graph_placeholder: SphereGraph.Placeholder = try .init(device);
    errdefer graph_placeholder.deinit();
    const bench_defaults: scene.CloudBench = .{};
    const billows: Billows = try .init(gpa, device, .of(bench_defaults));
    errdefer billows.deinit(gpa);
    const atmosphere: MultipleScatteringLut = try .init(device);
    errdefer atmosphere.deinit();

    const air: gpu.Texture = try .init(device, .{
        .kind = .@"2d",
        .format = .rgba32_float,
        .width = air_size[0],
        .height = air_size[1],
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud bench air",
    });
    errdefer air.deinit();
    const sky: gpu.Texture = try .init(device, .{
        .kind = .@"2d",
        .format = .rgba16_float,
        .width = sky_size[0],
        .height = sky_size[1],
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true, .copy_source = true },
        .label = "cloud bench sky",
    });
    errdefer sky.deinit();
    const sun: gpu.Texture = try .init(device, .{
        .kind = .@"2d",
        .format = .rgba32_float,
        .width = sun_texels,
        .height = 1,
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true, .copy_source = true },
        .label = "cloud bench sun",
    });
    errdefer sun.deinit();
    const blue_noise: gpu.Texture = try .init(device, .{
        .kind = .@"2d",
        .format = .rgba8_unorm,
        .width = BlueNoise.size,
        .height = BlueNoise.size,
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .copy_destination = true },
        .label = "cloud bench blue noise",
    });
    errdefer blue_noise.deinit();
    try blue_noise.upload(device, .{ .x = 0, .y = 0, .z = 0, .width = BlueNoise.size, .height = BlueNoise.size, .depth = 1 }, &BlueNoise.generate(1), BlueNoise.size * BlueNoise.channels);
    const laps: GpuLaps = try .init(device);

    return .{
        .kernel = kernel,
        .resolve_globals = try .find(kernel.kernel),
        .reference = reference,
        .approximation = approximation,
        .sphere_light = sphere_light,
        .view_network = view_network,
        .view_network_point_groups = view_network_point_groups,
        .view_network_points = view_network_points,
        .view_network_points_mips = view_network_points_mips,
        .view_network_gather = view_network_gather,
        .preview = preview,
        .cascades = cascades,
        .parts = parts,
        .air_bake = air_bake,
        .sky_bake = sky_bake,
        .sun_bake = sun_bake,
        .sky_nodes_bake = sky_nodes_bake,
        .spheres = spheres,
        .bricks = bricks,
        .graph = null,
        .graph_placeholder = graph_placeholder,
        .billows = billows,
        .network = null,
        .sun_direction = @splat(0),
        .air = air,
        .sky = sky,
        .sun = sun,
        .blue_noise = blue_noise,
        .atmosphere = atmosphere,
        .atmosphere_stale = true,
        .reference_sums = null,
        .approximation_sums = null,
        .voxel_pixels = 0,
        .light_key = null,
        .device = device,
        .laps = laps,
        .reference_key = null,
        .approximation_key = null,
    };
}

pub fn deinit(mode: *CloudBench, gpa: std.mem.Allocator) void {
    if (mode.approximation_sums) |sums| sums.deinit();
    if (mode.reference_sums) |sums| sums.deinit();
    mode.laps.deinit();
    mode.blue_noise.deinit();
    mode.atmosphere.deinit();
    mode.sun.deinit();
    mode.sky.deinit();
    mode.air.deinit();
    if (mode.network) |network| network.deinit();
    mode.billows.deinit(gpa);
    mode.graph_placeholder.deinit();
    if (mode.graph) |graph| graph.deinit();
    mode.bricks.deinit();
    mode.spheres.deinit();
    mode.sky_nodes_bake.deinit();
    mode.sun_bake.deinit();
    mode.sky_bake.deinit();
    mode.air_bake.deinit();
    mode.parts.deinit();
    mode.cascades.deinit();
    mode.preview.deinit();
    mode.view_network_gather.deinit();
    mode.view_network_points.deinit();
    mode.view_network_points_mips.deinit();
    mode.view_network_point_groups.deinit();
    mode.view_network.deinit();
    mode.sphere_light.deinit();
    mode.approximation.deinit();
    mode.reference.deinit();
    mode.kernel.deinit();
    mode.* = undefined;
}

pub fn record(
    mode: *CloudBench,
    command_list: gpu.CommandList,
    shared: *const Renderer.Shared,
    frame: *const Renderer.Frame,
) gpu.Error!void {
    const clouds: Clouds = .init(&shared.cloud_volumes, &frame.cloud_volumes);
    var bench_frame = frame.*;
    const bench = &bench_frame.cloud_bench;
    bench.centre = clouds.centre();
    const size = frame.uniforms.frame[1..3].*;
    const reference_sums = try sized(ReferenceSums, shared.device, &mode.reference_sums, size);
    const approximation_sums = try sized(ApproximationSums, shared.device, &mode.approximation_sums, frame.cloud_bench.render[0..2].*);
    const laps = &mode.laps;
    try laps.begin(command_list);

    if (mode.atmosphere_stale) {
        try mode.atmosphere.bake(command_list, shared, &frame.scene);
        mode.atmosphere_stale = false;
        mode.light_key = null;
    }
    const light_key: LightKey = .{ .sun_direction = frame.uniforms.sun_direction, .media = frame.scene.media, .centre = bench.centre };
    if (mode.light_key == null or !std.meta.eql(mode.light_key.?, light_key)) {
        try mode.dispatch(mode.air_bake, command_list, shared, &bench_frame, mode.air_bake.groups(.{ air_size[0], air_size[1], 1 }));
        const sky_groups = mode.sky_bake.groups(.{ sky_size[0], sky_size[1], 1 });
        try mode.dispatch(mode.sky_bake, command_list, shared, &bench_frame, sky_groups);
        try mode.dispatch(mode.sun_bake, command_list, shared, &bench_frame, .{ 1, 1, 1 });
        try mode.dispatch(mode.sky_nodes_bake, command_list, shared, &bench_frame, .{ 1, 1, 1 });
        mode.light_key = light_key;
        try laps.end(command_list, "sky light");
    }
    const key: Key = .init(&bench_frame, clouds);
    if (mode.reference_key == null or !std.meta.eql(mode.reference_key.?, key)) {
        reference_sums.samples = 0;
        mode.reference_key = key;
    }

    const approximation_key: @typeInfo(@TypeOf(mode.approximation_key)).optional.child = .{
        .key = key,
        .scene = frame.scene,
        .march = frame.cloud_bench.march,
    };
    const restarted = mode.approximation_key == null or !std.meta.eql(mode.approximation_key.?, approximation_key);
    if (restarted) {
        approximation_sums.samples = 0;
        mode.approximation_key = approximation_key;
    }

    const sky = frame.cloud_bench.sky;
    if (sky[0] > 0 and clouds.count > 0) {
        // The sky's clouds are as high, as large and as billowy as the first named.
        const first = clouds.records[0];
        mode.spheres.placeSky(.{
            .side = @intFromFloat(sky[0]),
            .seed = @intFromFloat(frame.cloud_bench.sky_sizes[3]),
            .tile = sky[1],
            .height = first.place[1],
            .scale = first.place[3],
            .reach = frame.cloud_bench.sky_far[3],
            .drift = .{ sky[2], sky[3] },
            .billows = first.seed[2],
            .far = frame.cloud_bench.sky_far[0..3].*,
            .cover = frame.cloud_bench.sky_cover,
            .sizes = frame.cloud_bench.sky_sizes,
            .smoothing = frame.cloud_bench.sky_shape[0],
            .dilution = frame.cloud_bench.sky_shape[3],
        });
    } else try mode.spheres.place(shared.device, clouds.slice());
    // A cumulus's towers alone lean their billows out.
    const cumulus = sky[0] > 0 and clouds.count > 0 and frame.cloud_bench.sky_cover[3] == @as(f32, @floatFromInt(@backingInt(scene.CloudBench.SkyShapes.cumulus)));
    mode.billows.shared.stretch[3] = if (cumulus) frame.cloud_bench.sky_shape[1] else 0;
    mode.billows.shared.noise[2..4].* = frame.cloud_bench.billow_shape[0..2].*;
    try mode.billows.reshape(shared.device, .{
        .depth = frame.cloud_bench.billow_depth[0],
        .cells = frame.cloud_bench.sky_billows[0],
        .falloff = frame.cloud_bench.sky_billows[1],
        .detail = frame.cloud_bench.sky_billows[2],
        .variety = frame.cloud_bench.sky_billows[3],
        .fractal = frame.cloud_bench.billow_shape[2] != 0,
        .distortion = frame.cloud_bench.billow_shape[3],
        .roughness = frame.cloud_bench.billow_depth[1],
        .depth_size = frame.cloud_bench.billow_depth[2],
        .depth_falloff = frame.cloud_bench.billow_depth[3],
    });
    const flags: uniforms.CloudBenchFlags = @bitCast(frame.cloud_bench.options[2]);
    const half_height = frame.uniforms.camera_forward[3];
    const seen: ?BrickMap.View = if (flags.view_cascades) .{
        .forward = frame.uniforms.camera_forward[0..3].*,
        .right = frame.uniforms.camera_right[0..3].*,
        .up = frame.uniforms.camera_up[0..3].*,
        .half_width = half_height * frame.uniforms.camera_right[3],
        .half_height = half_height,
    } else null;
    mode.bricks.follow(toBench(bench, frame.uniforms.camera_position), frame.uniforms.sun_direction[0..3].*, seen, if (flags.bricks_kept) @as(u32, 1) << flags.bricks_slabs_log2 else null);
    mode.voxel_pixels = mode.bricks.voxelPixels(seen, half_height, frame.uniforms.frame[2]);
    const run: Run = .{ .mode = mode, .command_list = command_list, .shared = shared, .frame = &bench_frame, .laps = laps };
    try mode.spheres.make(run);
    try mode.bricks.build(run, mode.spheres.poolThreads(), cumulus);
    const view: scene.CloudBench.View = @fromBackingInt(@intCast(frame.cloud_bench.options[0]));
    const referenced = view == .reference or view == .split or view == .@"error";
    const reads: scene.CloudBench.LightNetworkReads = @fromBackingInt(@intCast(frame.cloud_bench.far_light[1]));
    const sampled = if (mode.network) |network| network.shared.counts[0] > 0 else false;
    // The frames that track no collisions spare themselves the bricks' bounds.
    if (referenced or sampled or (flags.sphere_light and flags.light_network and reads == .paths)) try mode.bricks.bound(run);
    // The view network's stencil reads the pyramid and the shadows on the air, as the
    // samples' do, and its points walk to their bricks' sun planes.
    const stencil = (sampled or flags.view_network) and mode.spheres.poolThreads() > 0;
    // Traced, one trace makes the sun's depths and the shadows on the air for every light
    // that reads them; the samples' own reads still take the depths past their bricks' sun
    // planes.
    const traced = flags.sun_trace and mode.spheres.poolThreads() > 0;
    if (traced) try mode.bricks.traceSun(run);
    if (!traced and ((flags.sky and flags.air_shadows) or stencil)) try mode.bricks.shadowLines(run);
    if (stencil) {
        if (!traced or sampled) try mode.bricks.sunDepths(run);
        try mode.bricks.makePyramid(run);
        if (flags.narrow_sun_lattice or flags.sun_lattice or flags.narrow_mips) try mode.bricks.sunLattice(run);
    }
    // The view network's weights live with the light network's.
    if (flags.view_network and mode.network == null) mode.network = LightNetwork.init(shared.device, 1, network_bricks) catch |err| switch (err) {
        error.LayoutMismatch => @panic("the light network does not match its shaders"),
        else => |other| return other,
    };
    if (flags.view_network) try mode.network.?.useViewFit(shared.device, if (flags.narrow_mips) .mip_taps else if (flags.sun_trace) .traced_sun else .walked_sun);
    // Once a run's samples are drawn its frames trace their paths and nothing else:
    // no light is made for an image no one looks at.
    const tracing = if (mode.network) |network| network.shared.counts[0] > 0 and network.drawn else false;
    if (flags.sphere_light and !tracing) {
        if (mode.graph == null) mode.graph = SphereGraph.init(shared.device, graphSettings(mode.spheres.clouds_room)) catch |err| switch (err) {
            error.LayoutMismatch => @panic("the sphere light's cells do not match their shaders"),
            else => |other| return other,
        };
        const graph = &mode.graph.?;
        if (flags.light_network) {
            // The march still reads the forward series, and the network the sun's
            // depths whether or not the sun shines.
            try graph.bakeSeries(run);
            if (mode.network == null) mode.network = LightNetwork.init(shared.device, 1, network_bricks) catch |err| switch (err) {
                error.LayoutMismatch => @panic("the light network does not match its shaders"),
                else => |other| return other,
            };
            if (mode.spheres.poolThreads() > 0) {
                const network = &mode.network.?;
                if (!stencil) try mode.bricks.sunDepths(run);
                switch (reads) {
                    .ways => {
                        try network.listCorners(run, mode.bricks.arguments);
                        try network.makeWays(run, mode.bricks.arguments);
                        try network.lightBricks(run, mode.bricks.arguments, false);
                    },
                    .walks => {
                        try network.listCorners(run, mode.bricks.arguments);
                        try network.lightBricks(run, mode.bricks.arguments, true);
                    },
                    .paths => try network.truthBricks(run, mode.bricks.arguments),
                }
            }
        } else {
            try graph.build(run, mode.spheres.poolThreads(), frame.cloud_bench.march[1], frame.cloud_bench.medium[1]);
            try graph.solve(run, mode.spheres.poolThreads(), @intFromFloat(frame.cloud_bench.march[2]), frame.cloud_bench.march[3], frame.cloud_bench.options[3], frame.cloud_bench.far_light[0]);
            if (flags.sun and flags.sun_rays and mode.spheres.poolThreads() > 0) try mode.bricks.sunDepths(run);
            if (!flags.sphere_light_direct and mode.spheres.poolThreads() > 0) try graph.lightBricks(run, mode.bricks.arguments);
        }
    }
    mode.sun_direction = frame.uniforms.sun_direction;
    if (mode.network) |*network| if (network.shared.counts[0] > 0 and mode.spheres.poolThreads() > 0) {
        // The samples take the network's inputs as the bricks' nodes do.
        if (!flags.light_network and !tracing) {
            try network.listCorners(run, mode.bricks.arguments);
            try network.makeWays(run, mode.bricks.arguments);
        }
        try network.run(run);
    };

    const pixel_groups = mode.kernel.kernel.groupCount(.{ size[0], size[1], 1 });
    if (view == .preview or view == .cascades or view == .classes or view == .parts) {
        const kernel = switch (view) {
            .preview => mode.preview,
            .cascades => mode.cascades,
            else => mode.parts,
        };
        try mode.dispatch(kernel, command_list, shared, &bench_frame, pixel_groups);
        try laps.end(command_list, @tagName(view));
        return;
    }

    if (referenced) {
        bench_frame.cloud_bench.samples = .{ reference_sums.samples, approximation_sums.samples, 0, 0 };
        try mode.dispatch(mode.reference, command_list, shared, &bench_frame, pixel_groups);
        try laps.end(command_list, "reference");
        reference_sums.samples += 1;
    }
    if (view != .reference) {
        bench_frame.cloud_bench.samples = .{ reference_sums.samples, approximation_sums.samples, 0, 0 };
        const render_groups = mode.kernel.kernel.groupCount(.{ approximation_sums.size[0], approximation_sums.size[1], 1 });
        // The sphere light stands in for the octaves, which one bounce has none of.
        const lit = if (flags.view_network) mode.view_network else if (flags.sphere_light and frame.cloud_bench.options[1] > 1) mode.sphere_light else mode.approximation;
        try mode.dispatch(lit, command_list, shared, &bench_frame, render_groups);
        try laps.end(command_list, "march");
        if (flags.view_network) {
            try mode.dispatch(mode.view_network_point_groups, command_list, shared, &bench_frame, .{ 1, 1, 1 });
            try run.dispatchIndirect(if (flags.narrow_mips) mode.view_network_points_mips else mode.view_network_points, approximation_sums.point_count, point_groups_offset);
            try laps.end(command_list, "march: network");
            try mode.dispatch(mode.view_network_gather, command_list, shared, &bench_frame, render_groups);
            try laps.end(command_list, "march: gather");
        }
        approximation_sums.samples += 1;
    }
    bench_frame.cloud_bench.samples = .{ reference_sums.samples, approximation_sums.samples, 0, 0 };
    try mode.dispatch(.{ .mode_kernel = mode.kernel, .globals = mode.resolve_globals }, command_list, shared, &bench_frame, pixel_groups);
    try laps.end(command_list, "resolve");
}

/// The bench frame's position of `world`, planet-centred metres
/// (shaders/clouds/bench_frame.slang's `to_bench`).
fn toBench(bench: *const uniforms.CloudBenchUniforms, world: [4]f32) [3]f32 {
    var at: [3]f32 = undefined;
    for (&at, world[0..3], bench.origin[0..3]) |*u, w, origin| u.* = (w - origin) / bench.origin[3];
    return at;
}

/// What the last frame's cells of the sphere light took of their pools, and the
/// neighbours' pool's size; null where no frame has made them.
pub fn graphUsage(mode: *const CloudBench) gpu.Error!?struct { SphereGraph.Usage, u32 } {
    const graph = &(mode.graph orelse return null);
    return .{ try graph.usage(mode.device), graph.shared.capacities[0] };
}

/// Writes the last frame's cells of the sphere light to `path`, where a frame has made
/// them.
pub fn saveGraph(mode: *const CloudBench, gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8) !void {
    const graph = &(mode.graph orelse return error.NoSphereLight);
    try graph.save(gpa, io, dir, path, mode.device, mode.spheres.spheres, mode.spheres.poolThreads());
}

/// Has the frames from the next on draw `request`'s samples for the light network and
/// trace their paths.
pub fn askSamples(mode: *CloudBench, request: LightNetwork.Request) gpu.Kernel.LayoutError!void {
    if (mode.network) |network| if (network.capacity < request.samples) {
        try mode.device.waitIdle();
        network.deinit();
        mode.network = null;
    };
    if (mode.network == null) mode.network = try LightNetwork.init(mode.device, samples_max, network_bricks);
    mode.network.?.ask(request);
}

/// Replaces the view network with `bytes`, python/clouds/light_network/train_view.py's.
pub fn setViewWeights(mode: *CloudBench, bytes: []const u8) !void {
    if (mode.network == null) mode.network = try LightNetwork.init(mode.device, 1, network_bricks);
    try mode.network.?.setViewWeights(mode.device, bytes);
}

/// Replaces the light network with `bytes`, python/clouds/light_network/export.py's.
pub fn setLightWeights(mode: *CloudBench, bytes: []const u8) !void {
    if (mode.network == null) mode.network = try LightNetwork.init(mode.device, 1, network_bricks);
    try mode.network.?.setWeights(mode.device, bytes);
}

/// The most samples a run may ask for.
pub const samples_max = 1 << 17;

/// Writes the samples the frames since `askSamples` made to `path`: "ELNS0002", the
/// samples' count, a sample's values, a tally's values and the paths traced from each;
/// the sun's direction, the bench's medium and origin, the camera's position; the
/// sun's irradiance, the sky's harmonics and its nodes' radiances as the bench holds
/// them, and the sky's table; then every sample's values, and every sample's tally.
pub fn saveSamples(mode: *const CloudBench, gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, frame_bench: uniforms.CloudBenchUniforms, camera_position: [4]f32) !void {
    const network = &(mode.network orelse return error.NoSamples);
    try mode.device.waitIdle();
    const Head = extern struct { magic: [8]u8, counts: [4]u32, vectors: [4][4]f32 };
    const head: Head = .{
        .magic = "ELNS0002".*,
        .counts = .{ network.shared.counts[0], LightNetwork.sample_values, LightNetwork.tally_values, @intCast(network.pathCount()) },
        .vectors = .{ mode.sun_direction, frame_bench.medium, frame_bench.origin, camera_position },
    };
    const sun_size = sun_texels * @sizeOf([4]f32);
    const header = try gpa.alloc(u8, @sizeOf(Head) + sun_size + sky_size[0] * sky_size[1] * @sizeOf([4]f16));
    defer gpa.free(header);
    @memcpy(header[0..@sizeOf(Head)], std.mem.asBytes(&head));
    try mode.sun.read(mode.device, 0, header[@sizeOf(Head)..][0..sun_size]);
    try mode.sky.read(mode.device, 0, header[@sizeOf(Head) + sun_size ..]);
    try network.save(gpa, io, dir, path, mode.device, header);
}

/// What the last frame's bricks and lists took of their pools, and the pools' sizes.
pub fn brickUsage(mode: *const CloudBench) gpu.Error![2]BrickMap.Usage {
    return .{ try mode.bricks.usage(mode.device), .{ .slots = mode.bricks.shared.size[2], .list_words = brick_settings.list_words, .brick_spheres = BrickMap.brick_spheres_max, .list_cells = mode.bricks.shared.lists[1], .free = 0, .popped = 0, .fresh = 0, .marked_groups = @intCast(mode.bricks.marked_groups.size / @sizeOf(u32)) } };
}

/// The accumulations restart on their own keys.
pub fn invalidate(mode: *CloudBench, scene_uniforms: *const uniforms.SceneUniforms) void {
    _ = scene_uniforms;
    mode.atmosphere_stale = true;
}

/// Samples in the reference and the approximation, for display.
pub fn sampleCounts(mode: *const CloudBench) [2]u32 {
    return .{
        if (mode.reference_sums) |sums| sums.samples else 0,
        if (mode.approximation_sums) |sums| sums.samples else 0,
    };
}

/// Dispatches `kernel` with the bench's globals it declares bound.
fn dispatch(
    mode: *const CloudBench,
    kernel: Kernel,
    command_list: gpu.CommandList,
    shared: *const Renderer.Shared,
    frame: *const Renderer.Frame,
    groups: [3]u32,
) gpu.Error!void {
    var buffer: [binding_count_max]gpu.CommandList.Binding = undefined;
    try kernel.mode_kernel.dispatchGroups(command_list, shared, frame, mode.bind(kernel, frame, &buffer), groups);
}

/// The bench's globals that `kernel` declares, bound, in `buffer`.
fn bind(mode: *const CloudBench, kernel: Kernel, frame: *const Renderer.Frame, buffer: *[binding_count_max]gpu.CommandList.Binding) []const gpu.CommandList.Binding {
    const reference_sums = &mode.reference_sums.?;
    const approximation_sums = &mode.approximation_sums.?;
    var bindings: std.ArrayList(gpu.CommandList.Binding) = .initBuffer(buffer);
    inline for (comptime std.enums.values(Global)) |global| {
        if (kernel.globals.bench.get(global)) |param| {
            const resource: gpu.CommandList.Binding.Resource = switch (global) {
                .bench => .{ .data = std.mem.asBytes(&frame.cloud_bench) },
                .bench_reference => .{ .texture = reference_sums.sum },
                .bench_approximation => .{ .texture = approximation_sums.sum },
                .bench_points => .{ .buffer = approximation_sums.points },
                .bench_pixel_points => .{ .buffer = approximation_sums.pixel_points },
                .bench_point_count => .{ .buffer = approximation_sums.point_count },
                .bench_air, .bench_air_target => .{ .texture = mode.air },
                .bench_sky, .bench_sky_target => .{ .texture = mode.sky },
                .bench_sun, .bench_sun_target => .{ .texture = mode.sun },
                .blue_noise => .{ .texture = mode.blue_noise },
                .multiple_scattering_lut => .{ .texture = mode.atmosphere.texture },
            };
            bindings.appendAssumeCapacity(.{ .param = param, .resource = resource });
        }
    }
    inline for (comptime std.enums.values(Spheres.Global)) |global| {
        if (kernel.globals.spheres.get(global)) |param| bindings.appendAssumeCapacity(.{ .param = param, .resource = mode.spheres.resource(global) });
    }
    inline for (comptime std.enums.values(BrickMap.Global)) |global| {
        if (kernel.globals.bricks.get(global)) |param| bindings.appendAssumeCapacity(.{ .param = param, .resource = mode.bricks.resource(global) });
    }
    inline for (comptime std.enums.values(SphereGraph.Global)) |global| {
        if (kernel.globals.graph.get(global)) |param| bindings.appendAssumeCapacity(.{ .param = param, .resource = if (mode.graph) |*graph| graph.resource(global) else mode.graph_placeholder.resource(global) });
    }
    inline for (comptime std.enums.values(Billows.Global)) |global| {
        if (kernel.globals.billows.get(global)) |param| bindings.appendAssumeCapacity(.{ .param = param, .resource = mode.billows.resource(global) });
    }
    inline for (comptime std.enums.values(LightNetwork.Global)) |global| {
        if (kernel.globals.network.get(global)) |param| bindings.appendAssumeCapacity(.{ .param = param, .resource = mode.network.?.resource(global) });
    }
    return bindings.items;
}

fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    try kernel.checkLayout(uniforms.CloudBenchUniforms, "bench");
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    return params;
}

/// `bench_point_count`'s words: the count, the groups, the count again.
const point_count_words = 5;
/// Where `bench_point_count` holds `view_network_points`' groups.
const point_groups_offset = @sizeOf(u32);

/// A buffer of `elements` uint4s.
fn initListBuffer(device: gpu.Device, elements: u64, label: [*:0]const u8) gpu.Error!gpu.Buffer {
    return .init(device, .{
        .size = elements * @sizeOf([4]u32),
        .element_size = @sizeOf([4]u32),
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .memory = .device,
        .label = label,
    }, null);
}

fn initAccumulation(device: gpu.Device, size: [2]u32, label: [*:0]const u8) gpu.Error!gpu.Texture {
    return .init(device, .{
        .kind = .@"2d",
        .format = .rgba32_float,
        .width = size[0],
        .height = size[1],
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = label,
    });
}
