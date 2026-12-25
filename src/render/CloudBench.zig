//! The `cloud_bench` render mode (shaders/modes/cloud_bench.slang): the clouds that
//! `Renderer.Shared.cloud_volumes` names, placed as the frame's `cloud_volumes` says,
//! or a sky of them about the camera. Every frame grows the clouds' spheres from their
//! records (clouds/Spheres.zig) and fills bricks of voxels about the camera from them
//! (clouds/BrickMap.zig), every brick or those its earlier frames cannot give. The bricks are
//! path-traced as the reference and marched as the approximation, each into an
//! accumulation of its own, then resolved into the frame as
//! `Renderer.Frame.cloud_bench`'s view asks. Each accumulation restarts only when its
//! own inputs change, so the reference keeps converging while the approximation's
//! settings are tuned, and only what the view shows is rendered.
//! The reference scatters through air and clouds on the same spectral path.
//! Only the approximation and network training need the baked lighting.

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
reference: ?Kernel,
approximation: ?Kernel,
/// The approximation lit by the view network: the march, which lists the network's
/// points; their groups; 3D spatial Morton binning; the network at them; and the pixels gathering their light.
view_network: Kernel,
view_network_count_cascades: Kernel,
view_network_point_groups: Kernel,
view_network_sort_points: Kernel,
view_network_points: Kernel,
view_network_gather: Kernel,
/// The approximation lit by the sphere light.
sphere_light: ?Kernel,
preview: ?Kernel,
cascades: ?Kernel,
parts: ?Kernel,
bubbles: ?Kernel,
air_bake: Kernel,
solar_bake: Kernel,
sky_bake: Kernel,
sun_bake: Kernel,
sky_texels_eval: Kernel,
sky_nodes_reduce: Kernel,
sky_nodes_solve: Kernel,
sky_probes_bake: Kernel,
sky_probes_valid: bool = false,
cirrus_bake: ?Kernel = null,
ice_trace: ?Kernel = null,
ice_depths: ?gpu.Texture = null,
ice_trace_key: ?IceTraceKey = null,
cirrus_shadow_key: ?CirrusShadowKey = null,
sky_table_bake: Kernel,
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
/// The view network's weights and tiny placeholders for unused `light_network.slang` globals,
/// separate from `LightNetwork` so default view-network rendering never compiles or allocates
/// the unused brick-light / training kernels.
view_weights: LightNetwork.ViewWeights,
/// The light network's samples and brick-lighting state, null until a run asks for them.
network: ?LightNetwork,
/// The sun's direction of the last frame recorded, for the samples' header.
sun_direction: [4]f32,
/// The air in linear Rec.709 (shaders/clouds/air.slang).
air: gpu.Texture,
solar: gpu.Texture,
sky: gpu.Texture,
sun: gpu.Texture,
sky_node_scratch: gpu.Buffer,
sky_probes: gpu.Texture,
sky_table: gpu.Texture,
blue_noise: gpu.Texture,
/// The sky's march reads the atmosphere's table, rebaked when the preset changes.
atmosphere: MultipleScatteringLut,
atmosphere_stale: bool,
/// Null until the first frame sizes them.
image_targets: ?ImageTargets,
render_targets: ?RenderTargets,
/// The clouds' shape/billow parameters as last built: an edit regrows every sphere and
/// refills every brick of every cascade in the frame it lands, and idle frames none.
shape_key: ?ShapeKey,
/// What the air table, sky-node table, and global sky light were baked for.
air_key: ?AirKey,
sky_table_key: ?SkyTableKey,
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
    jitter: bool,
},
/// The frames that have marched the approximation, which key its noise and its rays'
/// offsets while it jitters.
approximation_frames: u32,
/// The camera and the sky's drift of the last frame recorded, which the motion of this
/// one's pixels is taken from.
previous: ?Previous,
/// What DLSS shows the image at (shaders/modes/cloud_bench.slang's
/// `bench_dlss_exposure`).
exposure: gpu.Texture,
/// DLSS as the last upscaled frame ran it; null until a frame upscales.
dlss: ?Dlss,
/// Marching the approximation for DLSS's inputs, and keeping it for the next frame's
/// reprojection view.
upscale_inputs: ?Kernel,
keep_previous: ?Kernel,

/// The bench's globals that a kernel may declare, named as in the shaders.
const Global = enum {
    bench,
    bench_reference,
    bench_approximation,
    bench_points,
    bench_point_order,
    bench_pixel_points,
    bench_point_count,
    bench_depth,
    bench_previous,
    bench_dlss_color,
    bench_dlss_depth,
    bench_dlss_motion,
    bench_dlss_exposure,
    bench_upscaled,
    bench_air,
    bench_air_target,
    bench_solar,
    bench_solar_target,
    bench_sky,
    bench_sky_target,
    bench_sun,
    bench_sun_target,
    ice_depths,
    ice_depths_target,
    bench_sky_nodes_scratch,
    bench_sky_probes,
    bench_sky_probes_target,
    bench_sky_nodes_table,
    bench_sky_nodes_table_target,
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
const brick_settings: BrickMap.Settings = .{ .bricks = 256, .bricks_y = 64, .cascades = 6, .edge = 6.4, .pool_side = 64, .pool_depth = 256, .list_words = 16 << 20 };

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

    pub fn ensure(slot: *?Kernel, device: gpu.Device, module: [*:0]const u8, entry: [*:0]const u8) gpu.Error!Kernel {
        if (slot.*) |kernel| return kernel;
        const kernel = Kernel.init(device, module, entry, &.{}) catch |err| switch (err) {
            error.LayoutMismatch => @panic("cloud bench shader does not match its layout"),
            else => |other| return other,
        };
        slot.* = kernel;
        return kernel;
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

/// At the image's size: the reference's accumulation and the approximation as DLSS
/// upscales it.
const ImageTargets = struct {
    size: [2]u32,
    sum: gpu.Texture,
    upscaled: gpu.Texture,
    samples: u32 = 0,

    fn init(device: gpu.Device, size: [2]u32) gpu.Error!ImageTargets {
        const sum = try initTarget(device, size, .rgba32_float, "cloud bench reference");
        errdefer sum.deinit();
        // DLSS clears what it writes.
        const upscaled: gpu.Texture = try .init(device, .{
            .kind = .@"2d",
            .format = .rgba16_float,
            .width = size[0],
            .height = size[1],
            .depth_or_layers = 1,
            .usage = .{ .shader_resource = true, .unordered_access = true, .copy_destination = true },
            .label = "cloud bench upscaled",
        });
        return .{ .size = size, .sum = sum, .upscaled = upscaled };
    }

    fn deinit(targets: ImageTargets) void {
        targets.sum.deinit();
        targets.upscaled.deinit();
    }
};

/// At the approximation's render size: its accumulation, its hit distances, its last
/// frame's mean, DLSS's inputs, and what the view network lists of its pixels
/// (shaders/modes/cloud_bench.slang's globals of the same names).
const RenderTargets = struct {
    size: [2]u32,
    sum: gpu.Texture,
    depth: gpu.Texture,
    previous: gpu.Texture,
    dlss_color: gpu.Texture,
    dlss_depth: gpu.Texture,
    dlss_motion: gpu.Texture,
    points: gpu.Buffer,
    point_order: gpu.Buffer,
    pixel_points: gpu.Buffer,
    point_count: gpu.Buffer,
    samples: u32 = 0,

    fn init(device: gpu.Device, size: [2]u32) gpu.Error!RenderTargets {
        const sum = try initTarget(device, size, .rgba32_float, "cloud bench approximation");
        errdefer sum.deinit();
        const depth = try initTarget(device, size, .r32_float, "cloud bench depth");
        errdefer depth.deinit();
        const previous = try initTarget(device, size, .rgba32_float, "cloud bench previous");
        errdefer previous.deinit();
        const dlss_color = try initTarget(device, size, .rgba16_float, "cloud bench dlss colour");
        errdefer dlss_color.deinit();
        const dlss_depth = try initTarget(device, size, .r32_float, "cloud bench dlss depth");
        errdefer dlss_depth.deinit();
        const dlss_motion = try initTarget(device, size, .rg16_float, "cloud bench dlss motion");
        errdefer dlss_motion.deinit();
        const pixels = @as(u64, size[0]) * size[1];
        const max_points = pixels * scene.CloudBench.view_network_points_max;
        const points = try initListBuffer(device, max_points, "cloud bench view network points");
        errdefer points.deinit();
        const point_order = try gpu.Buffer.init(device, .{
            .size = max_points * @sizeOf(u32),
            .element_size = @sizeOf(u32),
            .usage = .{ .shader_resource = true, .unordered_access = true },
            .memory = .device,
            .label = "cloud bench view network point order",
        }, null);
        errdefer point_order.deinit();
        const pixel_points = try initListBuffer(device, 3 * pixels, "cloud bench view network pixels");
        errdefer pixel_points.deinit();
        const point_count = try gpu.Buffer.init(device, .{
            .size = point_count_words * @sizeOf(u32),
            .element_size = @sizeOf(u32),
            .usage = .{ .shader_resource = true, .unordered_access = true, .indirect_arguments = true },
            .memory = .device,
            .label = "cloud bench view network point count",
        }, std.mem.asBytes(&@as([point_count_words]u32, @splat(0))));
        return .{ .size = size, .sum = sum, .depth = depth, .previous = previous, .dlss_color = dlss_color, .dlss_depth = dlss_depth, .dlss_motion = dlss_motion, .points = points, .point_order = point_order, .pixel_points = pixel_points, .point_count = point_count };
    }

    fn deinit(targets: RenderTargets) void {
        targets.sum.deinit();
        targets.depth.deinit();
        targets.previous.deinit();
        targets.dlss_color.deinit();
        targets.dlss_depth.deinit();
        targets.dlss_motion.deinit();
        targets.points.deinit();
        targets.point_order.deinit();
        targets.pixel_points.deinit();
        targets.point_count.deinit();
    }
};

const Previous = struct { uniforms: uniforms.FrameUniforms, drift: [2]f32 };

/// DLSS's feature, and the scene its history holds. A cut resets the history: another
/// view, atmosphere, set of named clouds, or sky of a new size or seed. Lighting and
/// look settings do not, as DLSS follows a change of shading by itself and a reset
/// leaves it aliased and flickering while it lasts.
const Dlss = struct {
    feature: gpu.DlssFeature,
    desc: gpu.DlssFeature.Desc,
    history: ?History,

    const History = struct { view: u32, media: [4]f32, clouds: Clouds, sky: [2]f32 };
};

/// `held`, made anew at `size` where it is not already that size.
fn sized(comptime Targets: type, device: gpu.Device, held: *?Targets, size: [2]u32) gpu.Error!*Targets {
    if (held.*) |targets| {
        if (std.mem.eql(u32, &targets.size, &size)) return &held.*.?;
        // Frames in flight may still write them.
        try device.waitIdle();
        targets.deinit();
        held.* = null;
    }
    held.* = try .init(device, size);
    return &held.*.?;
}

/// Cloud/billow/sky parameters that affect sphere growth or brick voxel fill (excluding
/// camera, view, march, wind drift, and lighting-only uniforms).
const ShapeKey = struct {
    clouds: Clouds,
    sky_layout: [2]f32, // sky_side, sky_tile
    sky_far: [4]f32,
    sky_cover: [4]f32,
    sky_sizes: [4]f32,
    sky_shape: [4]f32,
    wisps: [4]f32,
    wisps_fine: [4]f32,
    bases: [4]f32,
    edges: [4]f32,
    cumulus_shape: [4]f32,
    cumulus_turrets: [4]f32,
    cumulus_columns: [4]f32,
    cumulus_sides: [4]f32,
    sky_billows: [4]f32,
    cumulus_updrafts: [4]f32,
    cumulus_domes: [4]f32,
    cumulus_footprints: [4]f32,
    cumulus_fractus: [4]f32,
    cumulus_shreds: [4]f32,
    erosion: [4]f32,
    advection: [4]f32,
    advection_edges: [4]f32,
    advection_shape: [4]f32,
    billow_shape: [4]f32,
    billow_depth: [4]f32,
    cumulus_pulses: [4]f32,
    cumulus_girths: [4]f32,
    cumulus_density: [4]f32,
    wind: [4]f32,
    shear: [4]f32,
    detail_offscreen: u32,
    shape_flags: u32,

    fn init(b: *const uniforms.CloudBenchUniforms, clouds: Clouds) ShapeKey {
        const flags: uniforms.CloudBenchFlags = @bitCast(b.options[2]);
        const shape_flags: u32 = (@as(u32, @intFromBool(flags.growth_cap)) << 0) |
            (@as(u32, @intFromBool(flags.sky_clusters)) << 1) |
            (@as(u32, @intFromBool(flags.sky_cold_pools)) << 2) |
            (@as(u32, @intFromBool(flags.cumulus_canopy)) << 3) |
            (@as(u32, @intFromBool(flags.distant_mounds)) << 4);
        return .{
            .clouds = clouds,
            .sky_layout = b.sky[0..2].*,
            .sky_far = b.sky_far,
            .sky_cover = b.sky_cover,
            .sky_sizes = b.sky_sizes,
            .sky_shape = b.sky_shape,
            .wisps = b.wisps,
            .wisps_fine = b.wisps_fine,
            .bases = b.bases,
            .edges = b.edges,
            .cumulus_shape = b.cumulus_shape,
            .cumulus_turrets = b.cumulus_turrets,
            .cumulus_columns = b.cumulus_columns,
            .cumulus_sides = b.cumulus_sides,
            .sky_billows = b.sky_billows,
            .cumulus_updrafts = b.cumulus_updrafts,
            .cumulus_domes = b.cumulus_domes,
            .cumulus_footprints = b.cumulus_footprints,
            .cumulus_fractus = b.cumulus_fractus,
            .cumulus_shreds = b.cumulus_shreds,
            .erosion = b.erosion,
            .advection = b.advection,
            .advection_edges = b.advection_edges,
            .advection_shape = b.advection_shape,
            .billow_shape = b.billow_shape,
            .billow_depth = b.billow_depth,
            .cumulus_pulses = b.cumulus_pulses,
            .cumulus_girths = b.cumulus_girths,
            .cumulus_density = b.cumulus_density,
            .wind = b.wind,
            .shear = b.shear,
            .detail_offscreen = b.detail[0],
            .shape_flags = shape_flags,
        };
    }
};

/// What `bake_air` depends on (independent of sun direction, cloud centre, and ground albedo).
pub const AirKey = struct { media: [4]f32, mie_scale: u32 };

/// What `bake_sky_table` depends on (independent of sun direction and camera position).
pub const SkyTableKey = struct { media: [4]f32, mie_scale: u32, ground_albedo: f32 };

/// Both the global sky and the shadow projection follow the same advected layer.
const CirrusKey = struct {
    layer: [4]f32,
    flow: [4]f32,
    drift: [2]f32,

    fn init(bench: *const uniforms.CloudBenchUniforms) ?CirrusKey {
        const flags: uniforms.CloudBenchFlags = @bitCast(bench.options[2]);
        if (!flags.sky or bench.cirrus[0] <= 0 or bench.cirrus[1] <= 0 or bench.cirrus[2] <= 0) return null;
        return .{ .layer = bench.cirrus, .flow = bench.cirrus_flow, .drift = bench.sky[2..4].* };
    }
};

test "cirrus lighting follows wind and formation independently of the cumulus seed" {
    var config: scene.CloudBench = .{ .sky = true, .cirrus = .mixed, .sky_wind_m_s = 10 };
    const image = [2]u32{ 1280, 720 };
    const start = CirrusKey.init(&config.benchUniforms(false, image)).?;
    config.sky_seed += 1;
    try std.testing.expectEqualDeep(start, CirrusKey.init(&config.benchUniforms(false, image)).?);
    config.sky_time_s = 5;
    const moved = CirrusKey.init(&config.benchUniforms(false, image)).?;
    try std.testing.expect(!std.meta.eql(start.drift, moved.drift));
    config.cirrus_seed += 1;
    try std.testing.expect(!std.meta.eql(moved, CirrusKey.init(&config.benchUniforms(false, image)).?));
    config.sky = false;
    try std.testing.expect(CirrusKey.init(&config.benchUniforms(false, image)) == null);
    config.sky = true;
    config.cirrus_density = 0;
    try std.testing.expect(CirrusKey.init(&config.benchUniforms(false, image)) == null);
}

/// Sun lines follow the camera in whole tiles, independently of the lower
/// cascades. Keep the tile size in sync with ice_tile in cirrus.slang.
const IceTraceKey = struct {
    ice: CirrusKey,
    sun: [4]f32,
    tile: [2]f32,

    fn init(ice: CirrusKey, sun: [4]f32, camera: [4]f32) IceTraceKey {
        return .{
            .ice = ice,
            .sun = sun,
            .tile = .{ @floor(camera[0] / 10240), @floor(camera[2] / 10240) },
        };
    }
};

test "cirrus trace follows the sun and snapped tile, independent of camera height" {
    const config: scene.CloudBench = .{ .sky = true, .cirrus = .mixed };
    const ice = CirrusKey.init(&config.benchUniforms(false, .{ 1280, 720 })).?;
    const sun = [4]f32{ 0, 1, 0, 0 };
    const key = IceTraceKey.init(ice, sun, .{ -1, 0, 0, 0 });
    try std.testing.expectEqualDeep(key, IceTraceKey.init(ice, sun, .{ -9000, 10000, 20, 0 }));
    try std.testing.expect(!std.meta.eql(key, IceTraceKey.init(ice, sun, .{ 0, 0, 0, 0 })));
    try std.testing.expect(!std.meta.eql(key, IceTraceKey.init(ice, .{ 1, 0, 0, 0 }, .{ -1, 0, 0, 0 })));
}

/// The cirrus projection follows the shadow lattice, independently of
/// which cumulus bricks are dirty or whether the camera rotates.
const CirrusShadowKey = struct {
    ice: CirrusKey,
    sun: [4]f32,
    corners: [uniforms.brick_cascades_max][4]f32,
    sun_corners: [uniforms.brick_cascades_max][2]f32,

    fn init(ice: CirrusKey, sun: [4]f32, bricks: *const uniforms.BrickMapUniforms) CirrusShadowKey {
        // zw hold the shift since the last frame for moving the liquid
        // cache. They return to zero while the ice projection stays put.
        var xy: [uniforms.brick_cascades_max][2]f32 = undefined;
        for (&xy, bricks.sun_corners) |*out, corner| out.* = corner[0..2].*;
        return .{ .ice = ice, .sun = sun, .corners = bricks.corners, .sun_corners = xy };
    }
};

test "cirrus projection ignores transient sun shifts but follows the lattice" {
    const config: scene.CloudBench = .{ .sky = true, .cirrus = .mixed };
    const ice = CirrusKey.init(&config.benchUniforms(false, .{ 1280, 720 })).?;
    const sun = [4]f32{ 0, 1, 0, 0 };
    var bricks = std.mem.zeroes(uniforms.BrickMapUniforms);
    bricks.sun_corners[0] = .{ 3, 3, -16, 8 };
    const shifted = CirrusShadowKey.init(ice, sun, &bricks);
    bricks.sun_corners[0] = .{ 3, 3, 0, 0 };
    try std.testing.expectEqualDeep(shifted, CirrusShadowKey.init(ice, sun, &bricks));
    bricks.sun_corners[0][0] += 1;
    try std.testing.expect(!std.meta.eql(shifted, CirrusShadowKey.init(ice, sun, &bricks)));
    bricks.sun_corners[0][0] -= 1;
    bricks.corners[0][2] += 64;
    try std.testing.expect(!std.meta.eql(shifted, CirrusShadowKey.init(ice, sun, &bricks)));
}

pub const LightKey = struct {
    sun_direction: [4]f32,
    media: [4]f32,
    mie_scale: u32,
    centre: [4]f32,
    ground_albedo: f32,
    ice: ?CirrusKey,
};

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
    mie_scale: u32,
    ground_albedo: f32,
    bench: uniforms.CloudBenchUniforms,
    clouds: Clouds,

    fn init(frame: *const Renderer.Frame, clouds: Clouds) Key {
        var key: Key = .{
            .frame = frame.uniforms,
            .media = frame.scene.media,
            .mie_scale = frame.scene.config[3],
            .ground_albedo = frame.scene.surface[0],
            .bench = frame.cloud_bench,
            .clouds = clouds,
        };
        key.frame.frame[0] = 0;
        key.bench.options[0] = 0;
        key.bench.march = @splat(0);
        key.bench.render = @splat(0);
        key.bench.motion = @splat(0);
        var flags: uniforms.CloudBenchFlags = @bitCast(key.bench.options[2]);
        flags.jitter = false;
        key.bench.options[2] = @bitCast(flags);
        return key;
    }

    fn forReference(key: Key) Key {
        var result = key;
        var flags: uniforms.CloudBenchFlags = @bitCast(key.bench.options[2]);
        flags.aerial_perspective = false;
        flags.air_shadows = false;
        flags.spatial_sky = false;
        result.bench.options[2] = @bitCast(flags);
        return result;
    }
};

test "bench sky probes keep sample-independent light and follow the camera and cirrus" {
    const config: scene.CloudBench = .{ .sky = true, .cirrus = .mixed };
    var frame: Renderer.Frame = .{
        .uniforms = std.mem.zeroes(uniforms.FrameUniforms),
        .scene = std.mem.zeroes(uniforms.SceneUniforms),
        .cloud_bench = config.benchUniforms(false, .{ 1280, 720 }),
        .accum = undefined,
    };
    const clouds = std.mem.zeroes(Clouds);
    const start = Key.init(&frame, clouds);
    frame.uniforms.frame[0] += 1;
    try std.testing.expectEqualDeep(start, Key.init(&frame, clouds));
    frame.uniforms.camera_forward[0] = 1;
    try std.testing.expect(!std.meta.eql(start, Key.init(&frame, clouds)));
    frame.uniforms.camera_forward[0] = 0;
    frame.cloud_bench.sky[2] += 1;
    try std.testing.expect(!std.meta.eql(start, Key.init(&frame, clouds)));
    frame.cloud_bench.sky[2] -= 1;
    frame.scene.surface[0] = 0.5;
    try std.testing.expect(!std.meta.eql(start, Key.init(&frame, clouds)));
}

test "bench reference keeps accumulating across approximation sky changes" {
    var config: scene.CloudBench = .{ .sky = true, .cirrus = .mixed };
    var before = std.mem.zeroes(Key);
    before.bench = config.benchUniforms(false, .{ 320, 180 });
    config.aerial_perspective = false;
    config.air_cloud_shadows = false;
    config.spatial_sky_light = false;
    var after = before;
    after.bench = config.benchUniforms(false, .{ 320, 180 });
    try std.testing.expect(!std.meta.eql(before, after));
    try std.testing.expectEqualDeep(before.forReference(), after.forReference());
    config.cirrus = .off;
    after.bench = config.benchUniforms(false, .{ 320, 180 });
    try std.testing.expect(!std.meta.eql(before.forReference(), after.forReference()));
}

/// BENCH_SKY_SIZE in shaders/clouds/bench_frame.slang.
const sky_size = [2]u32{ 256, 128 };
/// BENCH_AIR_SIZE in shaders/clouds/air.slang: the multiple-scattering table's
/// texels across, and its rows and one more.
const air_size: [2]u32 = .{ MultipleScatteringLut.size[0], MultipleScatteringLut.size[1] + 1 };
/// Solar disk transmittance by altitude and sun elevation, then two ground rows.
const solar_size = [2]u32{ 320, 160 + 2 };
/// SH3_COUNT in shaders/common/spherical_harmonics.slang.
const sh_count = 16;
/// The sun's irradiance, then the sky's harmonics and its nodes' radiances.
const sun_texels = 1 + sh_count + LightNetwork.sky_nodes;
const sky_node_scratch_words = 9 * sky_size[0] * sky_size[1] + LightNetwork.sky_nodes * LightNetwork.sky_nodes + LightNetwork.sky_nodes * 3;
/// SKY_PROBE_XZ and SKY_PROBE_Y in shaders/clouds/sky_probes.slang.
const sky_probe_xz = 16;
const sky_probe_y = 4;
/// SKY_TABLE_MU and SKY_TABLE_ALT in shaders/clouds/bench_frame.slang.
const sky_table_mu = 64;
const sky_table_alt = 6;

pub const InitError = gpu.Kernel.LayoutError || std.mem.Allocator.Error;

pub fn init(gpa: std.mem.Allocator, shared: *const Renderer.Shared) InitError!CloudBench {
    const device = shared.device;
    const kernel: ModeKernel = try .init(device, "modes/cloud_bench", "resolve_main", &.{});
    errdefer kernel.deinit();
    const view_network: Kernel = try .init(device, "modes/cloud_bench", "view_network_main", &.{});
    errdefer view_network.deinit();
    const view_network_count_cascades: Kernel = try .init(device, "modes/cloud_bench", "view_network_count_cascades", &.{});
    errdefer view_network_count_cascades.deinit();
    const view_network_point_groups: Kernel = try .init(device, "modes/cloud_bench", "view_network_point_groups", &.{});
    errdefer view_network_point_groups.deinit();
    const view_network_sort_points: Kernel = try .init(device, "modes/cloud_bench", "view_network_sort_points", &.{});
    errdefer view_network_sort_points.deinit();
    const view_network_points: Kernel = try .init(device, "modes/cloud_bench", "view_network_points", &.{});
    errdefer view_network_points.deinit();
    const view_network_gather: Kernel = try .init(device, "modes/cloud_bench", "view_network_gather", &.{});
    errdefer view_network_gather.deinit();
    const air_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_air", &.{});
    errdefer air_bake.deinit();
    const solar_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_solar_disk", &.{});
    errdefer solar_bake.deinit();
    const sky_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_sky", &.{});
    errdefer sky_bake.deinit();
    const sun_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_sun", &.{});
    errdefer sun_bake.deinit();
    const sky_texels_eval: Kernel = try .init(device, "modes/cloud_bench_sky", "eval_sky_texels", &.{});
    errdefer sky_texels_eval.deinit();
    const sky_nodes_reduce: Kernel = try .init(device, "modes/cloud_bench_sky", "reduce_sky_nodes", &.{});
    errdefer sky_nodes_reduce.deinit();
    const sky_nodes_solve: Kernel = try .init(device, "modes/cloud_bench_sky", "solve_sky_nodes", &.{});
    errdefer sky_nodes_solve.deinit();
    const sky_probes_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_sky_probes", &.{});
    errdefer sky_probes_bake.deinit();
    const sky_table_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_sky_table", &.{});
    errdefer sky_table_bake.deinit();
    const spheres: Spheres = try .init(device, shared.clouds_room);
    errdefer spheres.deinit();
    const bricks: BrickMap = try .init(device, brick_settings);
    errdefer bricks.deinit();
    const graph_placeholder: SphereGraph.Placeholder = try .init(device);
    errdefer graph_placeholder.deinit();
    const view_weights: LightNetwork.ViewWeights = try .init(device);
    errdefer view_weights.deinit();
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
    const solar: gpu.Texture = try .init(device, .{
        .kind = .@"2d",
        .format = .rgba16_float,
        .width = solar_size[0],
        .height = solar_size[1],
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud bench solar disk",
    });
    errdefer solar.deinit();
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
    const sky_node_scratch: gpu.Buffer = try .init(device, .{
        .size = sky_node_scratch_words * @sizeOf(u32),
        .element_size = @sizeOf(u32),
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .memory = .device,
        .label = "cloud bench sky node scratch",
    }, null);
    errdefer sky_node_scratch.deinit();
    const sky_probes: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rg16_float,
        .width = sky_probe_xz * LightNetwork.sky_nodes,
        .height = sky_probe_y * brick_settings.cascades,
        .depth_or_layers = sky_probe_xz,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud bench sky probes",
    });
    errdefer sky_probes.deinit();
    const sky_table: gpu.Texture = try .init(device, .{
        .kind = .@"2d_array",
        .format = .rgba16_float,
        .width = sky_table_mu,
        .height = sky_table_alt,
        .depth_or_layers = LightNetwork.sky_nodes,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud bench sky nodes table",
    });
    errdefer sky_table.deinit();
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
    const exposure = try initTarget(device, .{ 1, 1 }, .r32_float, "cloud bench dlss exposure");
    errdefer exposure.deinit();
    const laps: GpuLaps = try .init(device);

    return .{
        .kernel = kernel,
        .resolve_globals = try .find(kernel.kernel),
        .reference = null,
        .approximation = null,
        .sphere_light = null,
        .view_network = view_network,
        .view_network_count_cascades = view_network_count_cascades,
        .view_network_point_groups = view_network_point_groups,
        .view_network_sort_points = view_network_sort_points,
        .view_network_points = view_network_points,
        .view_network_gather = view_network_gather,
        .preview = null,
        .cascades = null,
        .parts = null,
        .bubbles = null,
        .air_bake = air_bake,
        .solar_bake = solar_bake,
        .sky_bake = sky_bake,
        .sun_bake = sun_bake,
        .sky_texels_eval = sky_texels_eval,
        .sky_nodes_reduce = sky_nodes_reduce,
        .sky_nodes_solve = sky_nodes_solve,
        .sky_probes_bake = sky_probes_bake,
        .sky_table_bake = sky_table_bake,
        .spheres = spheres,
        .bricks = bricks,
        .graph = null,
        .graph_placeholder = graph_placeholder,
        .billows = billows,
        .view_weights = view_weights,
        .network = null,
        .sun_direction = @splat(0),
        .air = air,
        .solar = solar,
        .sky = sky,
        .sun = sun,
        .sky_node_scratch = sky_node_scratch,
        .sky_probes = sky_probes,
        .sky_table = sky_table,
        .blue_noise = blue_noise,
        .atmosphere = atmosphere,
        .atmosphere_stale = true,
        .image_targets = null,
        .render_targets = null,
        .voxel_pixels = 0,
        .shape_key = null,
        .air_key = null,
        .sky_table_key = null,
        .light_key = null,
        .device = device,
        .laps = laps,
        .reference_key = null,
        .approximation_key = null,
        .approximation_frames = 0,
        .previous = null,
        .exposure = exposure,
        .dlss = null,
        .upscale_inputs = null,
        .keep_previous = null,
    };
}

pub fn deinit(mode: *CloudBench, gpa: std.mem.Allocator) void {
    if (mode.dlss) |dlss| dlss.feature.deinit();
    mode.exposure.deinit();
    if (mode.render_targets) |targets| targets.deinit();
    if (mode.image_targets) |targets| targets.deinit();
    mode.laps.deinit();
    mode.blue_noise.deinit();
    mode.atmosphere.deinit();
    mode.sky_table.deinit();
    mode.sky_probes.deinit();
    mode.sky_node_scratch.deinit();
    mode.sun.deinit();
    mode.sky.deinit();
    mode.solar.deinit();
    mode.air.deinit();
    if (mode.network) |network| network.deinit();
    mode.view_weights.deinit();
    mode.billows.deinit(gpa);
    mode.graph_placeholder.deinit();
    if (mode.graph) |graph| graph.deinit();
    mode.bricks.deinit();
    mode.spheres.deinit();
    mode.sky_table_bake.deinit();
    if (mode.ice_depths) |texture| texture.deinit();
    if (mode.ice_trace) |k| k.deinit();
    if (mode.cirrus_bake) |k| k.deinit();
    mode.sky_probes_bake.deinit();
    mode.sky_nodes_solve.deinit();
    mode.sky_nodes_reduce.deinit();
    mode.sky_texels_eval.deinit();
    mode.sun_bake.deinit();
    mode.sky_bake.deinit();
    mode.solar_bake.deinit();
    mode.air_bake.deinit();
    if (mode.parts) |k| k.deinit();
    if (mode.bubbles) |k| k.deinit();
    if (mode.cascades) |k| k.deinit();
    if (mode.keep_previous) |k| k.deinit();
    if (mode.upscale_inputs) |k| k.deinit();
    if (mode.preview) |k| k.deinit();
    mode.view_network_gather.deinit();
    mode.view_network_points.deinit();
    mode.view_network_sort_points.deinit();
    mode.view_network_point_groups.deinit();
    mode.view_network_count_cascades.deinit();
    mode.view_network.deinit();
    if (mode.sphere_light) |k| k.deinit();
    if (mode.approximation) |k| k.deinit();
    if (mode.reference) |k| k.deinit();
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
    bench.centre = if (frame.cloud_bench.sky[0] > 0) blk: {
        const origin_r: f64 = scene.CloudBench.origin[1];
        const cloud_alt_m: f64 = @as(f64, clouds.centre()[1]) - origin_r;
        const r: f64 = origin_r + cloud_alt_m;
        const cam = frame.uniforms.camera_position;
        const cam_len = @sqrt(@as(f64, cam[0]) * cam[0] + @as(f64, cam[1]) * cam[1] + @as(f64, cam[2]) * cam[2]);
        const scale = if (cam_len > 0) r / cam_len else 0;
        const cx = @round(@as(f64, cam[0]) * scale / 2000.0) * 2000.0;
        const cz = @round(@as(f64, cam[2]) * scale / 2000.0) * 2000.0;
        const cy_sq = r * r - cx * cx - cz * cz;
        if (cy_sq > 0) {
            const sign: f64 = if (cam[1] < 0) -1.0 else 1.0;
            break :blk .{ @floatCast(cx), @floatCast(sign * @sqrt(cy_sq)), @floatCast(cz), 0 };
        }
        break :blk .{ @floatCast(@as(f64, cam[0]) * scale), @floatCast(@as(f64, cam[1]) * scale), @floatCast(@as(f64, cam[2]) * scale), 0 };
    } else clouds.centre();
    const size = frame.uniforms.frame[1..3].*;
    const upscaling = frame.cloud_upscaling;
    const upscaled = upscaling.upscaler == .dlss and shared.device.dlss().available != 0;
    if (upscaled) bench.render[0..2].* = try shared.device.dlssRenderSize(@fromBackingInt(@intCast(@backingInt(upscaling.dlss_quality))), size);
    bench.render[3] = @intFromBool(upscaled);
    const image_targets = try sized(ImageTargets, shared.device, &mode.image_targets, size);
    const render_targets = try sized(RenderTargets, shared.device, &mode.render_targets, bench.render[0..2].*);
    const laps = &mode.laps;
    try laps.begin(command_list);

    const view: scene.CloudBench.View = @fromBackingInt(@intCast(frame.cloud_bench.options[0]));
    const sampled = if (mode.network) |network| network.shared.counts[0] > 0 else false;
    const lighting = view != .reference or sampled;
    if (lighting and mode.atmosphere_stale) {
        try mode.atmosphere.bake(command_list, shared, &frame.scene);
        mode.atmosphere_stale = false;
        mode.sky_probes_valid = false;
        mode.air_key = null;
        mode.sky_table_key = null;
        mode.light_key = null;
        try laps.end(command_list, "atmosphere");
    }
    const air_key: AirKey = .{
        .media = frame.scene.media,
        .mie_scale = frame.scene.config[3],
    };
    const sky_table_key: SkyTableKey = .{
        .media = frame.scene.media,
        .mie_scale = frame.scene.config[3],
        .ground_albedo = frame.scene.surface[0],
    };
    const ice = if (lighting) CirrusKey.init(bench) else null;
    // Trace before the first sky bake. The PT integrates the actual density
    // and must never depend on the approximation's sunlight cache.
    if (ice) |layer| {
        const trace_key = IceTraceKey.init(layer, frame.uniforms.sun_direction, frame.uniforms.camera_position);
        if (mode.ice_trace_key == null or !std.meta.eql(mode.ice_trace_key.?, trace_key)) {
            const kernel = try Kernel.ensure(&mode.ice_trace, shared.device, "modes/cloud_bench_sky", "trace_ice_sun");
            if (mode.ice_depths == null) mode.ice_depths = try .init(shared.device, .{
                .kind = .@"3d",
                .format = .r16_float,
                .width = 384,
                .height = 384,
                .depth_or_layers = 25,
                .usage = .{ .shader_resource = true, .unordered_access = true },
                .label = "cirrus traced sun depths",
            });
            const desc = mode.ice_depths.?.desc;
            try mode.dispatch(kernel, command_list, shared, &bench_frame, kernel.groups(.{ desc.width, desc.height, 1 }));
            mode.ice_trace_key = trace_key;
            mode.cirrus_shadow_key = null;
            mode.light_key = null;
            try laps.end(command_list, "cirrus trace");
        }
    } else if (mode.ice_depths) |texture| {
        // An earlier frame can still be sampling the cache.
        try shared.device.waitIdle();
        texture.deinit();
        mode.ice_depths = null;
        mode.ice_trace_key = null;
    }
    const light_key: LightKey = .{
        .ice = ice,
        .sun_direction = frame.uniforms.sun_direction,
        .media = frame.scene.media,
        .mie_scale = frame.scene.config[3],
        .centre = bench.centre,
        .ground_albedo = frame.scene.surface[0],
    };
    if (lighting and (mode.air_key == null or !std.meta.eql(mode.air_key.?, air_key))) {
        try mode.dispatch(mode.air_bake, command_list, shared, &bench_frame, mode.air_bake.groups(.{ air_size[0], air_size[1], 1 }));
        // Bake all sun elevations once for this atmosphere, independent of the camera and time of day.
        try mode.dispatch(mode.solar_bake, command_list, shared, &bench_frame, mode.solar_bake.groups(.{ solar_size[0], solar_size[1], 1 }));
        mode.air_key = air_key;
    }
    if (lighting and (mode.sky_table_key == null or !std.meta.eql(mode.sky_table_key.?, sky_table_key))) {
        try mode.dispatch(mode.sky_table_bake, command_list, shared, &bench_frame, .{ sky_table_mu, sky_table_alt, 1 });
        mode.sky_table_key = sky_table_key;
        // The diffuse channel also samples air corrected for ground albedo.
        mode.cirrus_shadow_key = null;
        try laps.end(command_list, "sky table");
    }
    const flags: uniforms.CloudBenchFlags = @bitCast(frame.cloud_bench.options[2]);
    // Flat views always need the global sky. Split and error use the same
    // lighting as the approximation shown on its own.
    const flat = switch (view) {
        .coverage, .preview, .cascades, .classes, .parts, .bubbles => true,
        else => false,
    };
    const needs_global_sky = lighting and (flat or !flags.view_network or !flags.spatial_sky or sampled);
    if (needs_global_sky and (mode.light_key == null or !std.meta.eql(mode.light_key.?, light_key))) {
        const sky_groups = mode.sky_bake.groups(.{ sky_size[0], sky_size[1], 1 });
        try mode.dispatch(mode.sky_bake, command_list, shared, &bench_frame, sky_groups);
        try mode.dispatch(mode.sun_bake, command_list, shared, &bench_frame, .{ 1, 1, 1 });
        try mode.dispatch(mode.sky_texels_eval, command_list, shared, &bench_frame, mode.sky_texels_eval.groups(.{ sky_size[0], sky_size[1], 1 }));
        try mode.dispatch(mode.sky_nodes_reduce, command_list, shared, &bench_frame, .{ LightNetwork.sky_nodes, 1, 1 });
        try mode.dispatch(mode.sky_nodes_solve, command_list, shared, &bench_frame, .{ 1, 1, 1 });
        mode.light_key = light_key;
        try laps.end(command_list, "sky light");
    }
    const key: Key = .init(&bench_frame, clouds);
    const reference_key = key.forReference();
    if (mode.reference_key == null or !std.meta.eql(mode.reference_key.?, reference_key)) {
        image_targets.samples = 0;
        mode.reference_key = reference_key;
    }

    const approximation_key: @typeInfo(@TypeOf(mode.approximation_key)).optional.child = .{
        .key = key,
        .scene = frame.scene,
        .march = frame.cloud_bench.march,
        .jitter = @as(uniforms.CloudBenchFlags, @bitCast(frame.cloud_bench.options[2])).jitter or upscaled,
    };
    const restarted = mode.approximation_key == null or !std.meta.eql(mode.approximation_key.?, approximation_key);
    if (restarted) {
        render_targets.samples = 0;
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
            .evolve_s = frame.cloud_evolve_s,
            .canopy = flags.cumulus_canopy,
            .distant = flags.distant_mounds,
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
    const half_height = frame.uniforms.camera_forward[3];
    const seen: ?BrickMap.View = if (flags.view_cascades) .{
        .forward = frame.uniforms.camera_forward[0..3].*,
        .right = frame.uniforms.camera_right[0..3].*,
        .up = frame.uniforms.camera_up[0..3].*,
        .half_width = half_height * frame.uniforms.camera_right[3],
        .half_height = half_height,
    } else null;
    const cam_bench = bench.exposure[1..4].*;
    const planet_bench: f64 = @as(f64, bench.origin[1]) / @as(f64, bench.origin[3]);
    const cloud_band: ?[2]f64 = if (sky[0] > 0 and clouds.count > 0) blk: {
        const base_y: f64 = clouds.records[0].place[1];
        break :blk .{ base_y - 30.0, base_y + 300.0 };
    } else null;
    const slabs: ?u32 = if (flags.bricks_kept) @as(u32, 1) << flags.bricks_slabs_log2 else null;
    const rounds: u32 = @as(u32, 1) << flags.spheres_rounds_log2;
    const shape_key: ShapeKey = .init(&frame.cloud_bench, clouds);
    if (mode.shape_key == null) {
        mode.shape_key = shape_key;
        mode.spheres.forget();
    } else if (!std.meta.eql(mode.shape_key.?, shape_key)) {
        mode.shape_key = shape_key;
        mode.spheres.forget();
        mode.bricks.forget();
    }
    const cold_build = slabs == null or !mode.bricks.placed;
    const sphere_budget: u32 = if (cold_build) 0 else 2048;
    mode.bricks.follow(shared.device, cam_bench, frame.uniforms.sun_direction[0..3].*, seen, cloud_band, planet_bench, .{
        .slabs = slabs,
        .budget = frame.cloud_bricks_budget,
        .wind_active = frame.cloud_wind_active,
        .near_grid_radius = mode.spheres.shared.footprint[1],
        .extinction = frame.cloud_bench.medium[0],
        .force_lists = (lighting and flags.sphere_light) or sampled,
    });
    mode.voxel_pixels = mode.bricks.voxelPixels(seen, cam_bench, cloud_band, planet_bench, half_height, frame.uniforms.frame[2]);
    const run: Run = .{ .mode = mode, .command_list = command_list, .shared = shared, .frame = &bench_frame, .laps = laps };
    try mode.spheres.make(run, if (cold_build) 1 else rounds, sphere_budget, restarted);
    try mode.bricks.build(run, mode.spheres.poolThreads(), cumulus);
    const referenced = view == .reference or view == .split or view == .@"error";
    const reads: scene.CloudBench.LightNetworkReads = @fromBackingInt(@intCast(frame.cloud_bench.far_light[1]));
    // The frames that track no collisions spare themselves the bricks' bounds.
    try mode.bricks.bound(run, referenced or sampled or (flags.sphere_light and flags.light_network and reads == .paths));
    // The view network's stencil reads the pyramid and the shadows on the air, as the
    // samples' do.
    const stencil = (sampled or flags.view_network) and mode.spheres.poolThreads() > 0;
    // One trace per dirty cascade makes the sun's depths and the shadows on the air.
    if (!lighting) {
        // A later approximation must trace all cascades, even if the
        // reference kept their bricks and the sun has not moved.
        mode.bricks.last_sun = null;
        mode.cirrus_shadow_key = null;
    } else if (mode.spheres.poolThreads() > 0) try mode.bricks.traceSun(run);
    if (ice) |layer| {
        const shadow_key = CirrusShadowKey.init(layer, frame.uniforms.sun_direction, &mode.bricks.shared);
        if (mode.cirrus_shadow_key == null or !std.meta.eql(mode.cirrus_shadow_key.?, shadow_key)) {
            const kernel = try Kernel.ensure(&mode.cirrus_bake, shared.device, "modes/cloud_bench_sky", "bake_cirrus_shadows");
            const desc = mode.bricks.sun_shadows.desc;
            try run.dispatch(kernel, kernel.groups(.{ desc.width, desc.height, brick_settings.cascades }));
            mode.cirrus_shadow_key = shadow_key;
            try run.lap("cirrus shadows");
        }
    }
    if (lighting and stencil) try mode.bricks.makePyramid(run);
    if (lighting and flags.view_network and flags.sky and flags.spatial_sky and mode.spheres.poolThreads() > 0) {
        // The approximation key covers the frustum used by brick_seen,
        // the sky, cirrus and the light. Probes use fixed ray offsets.
        // On repeat samples the GPU alone knows about pending brick work.
        if (restarted or !mode.sky_probes_valid) {
            try run.dispatch(mode.sky_probes_bake, .{ sky_probe_xz, sky_probe_y * brick_settings.cascades, sky_probe_xz });
        } else {
            try run.dispatchIndirect(mode.sky_probes_bake, mode.bricks.indirect, BrickMap.ind_sky_probes * @sizeOf(u32));
        }
        mode.sky_probes_valid = true;
        try laps.end(command_list, "sky probes");
    } else mode.sky_probes_valid = false;
    // Once a run's samples are drawn its frames trace their paths and nothing else:
    // no light is made for an image no one looks at.
    const tracing = if (mode.network) |network| network.shared.counts[0] > 0 and network.drawn else false;
    if (lighting and flags.sphere_light and !tracing) {
        try mode.bricks.ensureLight(shared.device);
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
    if (view == .preview or view == .cascades or view == .classes or view == .parts or view == .bubbles) {
        bench_frame.cloud_bench.exposure[0] = frame.exposure;
        const kernel = switch (view) {
            .preview => try Kernel.ensure(&mode.preview, shared.device, "modes/cloud_bench", "preview_main"),
            .cascades => try Kernel.ensure(&mode.cascades, shared.device, "modes/cloud_bench", "cascades_main"),
            .bubbles => try Kernel.ensure(&mode.bubbles, shared.device, "modes/cloud_spheres", "bubbles_main"),
            else => try Kernel.ensure(&mode.parts, shared.device, "modes/cloud_bench", "parts_main"),
        };
        try mode.dispatch(kernel, command_list, shared, &bench_frame, pixel_groups);
        try laps.end(command_list, @tagName(view));
        return;
    }

    const previous = mode.previous orelse Previous{ .uniforms = frame.uniforms, .drift = sky[2..4].* };
    mode.previous = .{ .uniforms = frame.uniforms, .drift = sky[2..4].* };
    bench.previous_forward = previous.uniforms.camera_forward;
    bench.previous_right = previous.uniforms.camera_right;
    bench.previous_up = previous.uniforms.camera_up;
    const units = bench.origin[3];
    bench.motion[0..3].* = .{
        frame.camera_step[0] / units - (sky[2] - previous.drift[0]),
        frame.camera_step[1] / units,
        frame.camera_step[2] / units - (sky[3] - previous.drift[1]),
    };
    bench.exposure[0] = frame.exposure;

    if (referenced) {
        bench_frame.cloud_bench.samples = .{ image_targets.samples, render_targets.samples, 0, 0 };
        const ref_kernel = try Kernel.ensure(&mode.reference, shared.device, "modes/cloud_bench", "reference_main");
        try mode.dispatch(ref_kernel, command_list, shared, &bench_frame, pixel_groups);
        try laps.end(command_list, "reference");
        image_targets.samples += 1;
    }
    if (view != .reference) {
        // DLSS's history accumulates the upscaled approximation in our place.
        if (upscaled) render_targets.samples = 0;
        bench_frame.cloud_bench.samples = .{ image_targets.samples, render_targets.samples, 0, 0 };
        const jittered = flags.jitter or upscaled;
        bench_frame.cloud_bench.render[2] = if (jittered) mode.approximation_frames else render_targets.samples;
        bench_frame.cloud_bench.jitter = if (jittered) jitterOffset(mode.approximation_frames, size, render_targets.size) else @splat(0);
        mode.approximation_frames +%= 1;
        const render_groups = mode.kernel.kernel.groupCount(.{ render_targets.size[0], render_targets.size[1], 1 });
        // The sphere light stands in for the octaves, which one bounce has none of.
        const lit = if (flags.view_network)
            mode.view_network
        else if (flags.sphere_light and frame.cloud_bench.options[1] > 1)
            try Kernel.ensure(&mode.sphere_light, shared.device, "modes/cloud_bench", "sphere_light_main")
        else
            try Kernel.ensure(&mode.approximation, shared.device, "modes/cloud_bench", "approximation_main");
        // A sky with no liquid volumes has no points to generate or sort.
        const empty_network = flags.view_network and mode.spheres.poolThreads() == 0;
        if (!empty_network) {
            try mode.dispatch(lit, command_list, shared, &bench_frame, render_groups);
            try laps.end(command_list, "march");
        }
        if (flags.view_network and !empty_network) {
            bench_frame.cloud_bench.samples[2] = 0;
            try mode.dispatch(mode.view_network_point_groups, command_list, shared, &bench_frame, .{ 1, 1, 1 });
            try run.dispatchIndirect(mode.view_network_count_cascades, render_targets.point_count, sort_groups_offset);
            bench_frame.cloud_bench.samples[2] = 1;
            try mode.dispatch(mode.view_network_point_groups, command_list, shared, &bench_frame, .{ 1, 1, 1 });
            bench_frame.cloud_bench.samples[2] = 0;
            try run.dispatchIndirect(mode.view_network_sort_points, render_targets.point_count, sort_groups_offset);
            try run.dispatchIndirect(mode.view_network_points, render_targets.point_count, point_groups_offset);
            try laps.end(command_list, "march: network");
        }
        if (flags.view_network) {
            try mode.dispatch(mode.view_network_gather, command_list, shared, &bench_frame, render_groups);
            try laps.end(command_list, "march: gather");
        }
        render_targets.samples += 1;
        if (upscaled) {
            const upscale_kernel = try Kernel.ensure(&mode.upscale_inputs, shared.device, "modes/cloud_bench", "upscale_inputs_main");
            try mode.dispatch(upscale_kernel, command_list, shared, &bench_frame, render_groups);
            try mode.upscale(command_list, upscaling, .{
                .view = frame.cloud_bench.options[0],
                .media = frame.scene.media,
                .clouds = clouds,
                .sky = .{ sky[0], frame.cloud_bench.sky_sizes[3] },
            }, bench_frame.cloud_bench.jitter);
            try laps.end(command_list, "dlss");
        }
    }
    bench_frame.cloud_bench.samples = .{ image_targets.samples, render_targets.samples, 0, 0 };
    try mode.dispatch(.{ .mode_kernel = mode.kernel, .globals = mode.resolve_globals }, command_list, shared, &bench_frame, pixel_groups);
    try laps.end(command_list, "resolve");
    if (view == .reprojection) {
        const keep_kernel = try Kernel.ensure(&mode.keep_previous, shared.device, "modes/cloud_bench", "keep_previous_main");
        try mode.dispatch(keep_kernel, command_list, shared, &bench_frame, mode.kernel.kernel.groupCount(.{ render_targets.size[0], render_targets.size[1], 1 }));
    }
}

/// Records DLSS's evaluation of this frame's inputs into the image's `upscaled`, making
/// its feature anew for a new quality, preset or size. Its history restarts with the
/// feature and with a cut to another `history`.
fn upscale(mode: *CloudBench, command_list: gpu.CommandList, upscaling: scene.CloudBench.Upscaling, history: Dlss.History, jitter: [4]f32) gpu.Error!void {
    const render_targets = &mode.render_targets.?;
    const image_targets = &mode.image_targets.?;
    const desc: gpu.DlssFeature.Desc = .{
        .quality = @fromBackingInt(@intCast(@backingInt(upscaling.dlss_quality))),
        .preset = @fromBackingInt(@intCast(@backingInt(upscaling.dlss_preset))),
        .render = render_targets.size,
        .display = image_targets.size,
    };
    if (mode.dlss) |dlss| if (!std.meta.eql(dlss.desc, desc)) {
        // Frames in flight may still evaluate it.
        try mode.device.waitIdle();
        dlss.feature.deinit();
        mode.dlss = null;
    };
    if (mode.dlss == null) mode.dlss = .{ .feature = try .init(mode.device, desc), .desc = desc, .history = null };
    const dlss = &mode.dlss.?;
    const reset = dlss.history == null or !std.meta.eql(dlss.history.?, history);
    dlss.history = history;
    try command_list.dlss(dlss.feature, .{
        .color = render_targets.dlss_color,
        .depth = render_targets.dlss_depth,
        .motion = render_targets.dlss_motion,
        .exposure = mode.exposure,
        .output = image_targets.upscaled,
        .jitter = .{ jitter[0], -jitter[1] },
        .reset = reset,
    });
}

comptime {
    for (std.enums.values(scene.CloudBench.DlssQuality), std.enums.values(gpu.Device.DlssQuality)) |ours, native| std.debug.assert(std.mem.eql(u8, @tagName(ours), @tagName(native)));
    for (std.enums.values(scene.CloudBench.DlssPreset), std.enums.values(gpu.DlssFeature.Preset)) |ours, native| std.debug.assert(std.mem.eql(u8, @tagName(ours), @tagName(native)));
}

/// The offset of the approximation's rays from their pixels' centres in its `frame`th
/// frame, in its pixels: the Halton (2, 3) points from the second on, less a half,
/// cycling over 8 for each pixel of the image a pixel of the approximation covers, the
/// phases DLSS's programming guide asks of its jitter.
fn jitterOffset(frame: u32, image: [2]u32, render: [2]u32) [4]f32 {
    const covered = @as(f64, @floatFromInt(image[0] * image[1])) / @as(f64, @floatFromInt(render[0] * render[1]));
    const phases: u32 = @intFromFloat(@ceil(8 * covered));
    const index = frame % phases + 1;
    return .{ halton(index, 2) - 0.5, halton(index, 3) - 0.5, 0, 0 };
}

/// The `index`th point of the van der Corput sequence in `base`.
fn halton(index: u32, base: u32) f32 {
    var point: f64 = 0;
    var digit_weight: f64 = 1;
    var rest = index;
    while (rest > 0) : (rest /= base) {
        digit_weight /= @floatFromInt(base);
        point += digit_weight * @as(f64, @floatFromInt(rest % base));
    }
    return @floatCast(point);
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
    try mode.view_weights.setWeights(mode.device, bytes);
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
        if (mode.image_targets) |sums| sums.samples else 0,
        if (mode.render_targets) |sums| sums.samples else 0,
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
    const image_targets = &mode.image_targets.?;
    const render_targets = &mode.render_targets.?;
    var bindings: std.ArrayList(gpu.CommandList.Binding) = .initBuffer(buffer);
    inline for (comptime std.enums.values(Global)) |global| {
        if (kernel.globals.bench.get(global)) |param| {
            const resource: gpu.CommandList.Binding.Resource = switch (global) {
                .bench => .{ .data = std.mem.asBytes(&frame.cloud_bench) },
                .bench_reference => .{ .texture = image_targets.sum },
                .bench_approximation => .{ .texture = render_targets.sum },
                .bench_points => .{ .buffer = render_targets.points },
                .bench_point_order => .{ .buffer = render_targets.point_order },
                .bench_pixel_points => .{ .buffer = render_targets.pixel_points },
                .bench_point_count => .{ .buffer = render_targets.point_count },
                .bench_depth => .{ .texture = render_targets.depth },
                .bench_previous => .{ .texture = render_targets.previous },
                .bench_dlss_color => .{ .texture = render_targets.dlss_color },
                .bench_dlss_depth => .{ .texture = render_targets.dlss_depth },
                .bench_dlss_motion => .{ .texture = render_targets.dlss_motion },
                .bench_dlss_exposure => .{ .texture = mode.exposure },
                .bench_upscaled => .{ .texture = image_targets.upscaled },
                .bench_air, .bench_air_target => .{ .texture = mode.air },
                .bench_solar, .bench_solar_target => .{ .texture = mode.solar },
                .bench_sky, .bench_sky_target => .{ .texture = mode.sky },
                // Reflection also lists unused descriptors. With ice off,
                // reuse the existing R16F binding. No ice kernel runs.
                .ice_depths, .ice_depths_target => .{ .texture = mode.ice_depths orelse mode.bricks.traced },
                .bench_sun, .bench_sun_target => .{ .texture = mode.sun },
                .bench_sky_nodes_scratch => .{ .buffer = mode.sky_node_scratch },
                .bench_sky_probes, .bench_sky_probes_target => .{ .texture = mode.sky_probes },
                .bench_sky_nodes_table, .bench_sky_nodes_table_target => .{ .texture = mode.sky_table },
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
        if (kernel.globals.network.get(global)) |param| {
            const resource: gpu.CommandList.Binding.Resource = if (global == .view_weights)
                .{ .buffer = mode.view_weights.buffer }
            else if (mode.network) |*network|
                network.resource(global)
            else
                mode.view_weights.placeholderResource(global);
            bindings.appendAssumeCapacity(.{ .param = param, .resource = resource });
        }
    }
    return bindings.items;
}

fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    try kernel.checkLayout(uniforms.CloudBenchUniforms, "bench");
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    return params;
}

/// `SORT_BINS` in shaders/modes/cloud_bench.slang (`BRICK_CASCADES_MAX * 32`).
const point_sort_bins = 256;
/// `bench_point_count`'s words: total count, eval groups (3), saved count, sort groups (3),
/// 256-bin (cascade, X-strip) counts (256), and 256-bin scatter cursors (256).
const point_count_words = 8 + 2 * point_sort_bins;
/// Where `bench_point_count` holds `view_network_points`' and `view_network_sort_points`' groups.
const point_groups_offset = @sizeOf(u32);
const sort_groups_offset = 5 * @sizeOf(u32);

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

fn initTarget(device: gpu.Device, size: [2]u32, format: gpu.Texture.Format, label: [*:0]const u8) gpu.Error!gpu.Texture {
    return .init(device, .{
        .kind = .@"2d",
        .format = format,
        .width = size[0],
        .height = size[1],
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = label,
    });
}
