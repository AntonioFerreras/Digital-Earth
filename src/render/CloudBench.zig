//! The `cloud_bench` render mode (shaders/modes/cloud_bench.slang): the cloud volumes
//! that `Renderer.Shared.cloud_volumes` names, placed as the frame's `cloud_volumes`
//! says, path-traced together as the reference and marched as the approximation, each
//! into an accumulation of its own, then resolved into the frame as
//! `Renderer.Frame.cloud_bench`'s view asks. Each accumulation restarts only when its
//! own inputs change, so the reference keeps converging while the approximation's
//! settings are tuned, and only what the view shows is rendered. The light, the sky's
//! radiance and the sun's irradiance at the clouds
//! (shaders/modes/cloud_bench_sky.slang), is rebaked whenever the sun or the atmosphere
//! changes, and the background, the sky through the camera at a quarter of the frame,
//! whenever the reference restarts. The volumes' density and majorants lie in 3D
//! textures they share. The approximation takes its light from the sphere-graph light
//! (shaders/clouds/sphere_graph.slang, clouds/SphereGraph.zig), a solve over the cells of the
//! clouds' spheres, measured as they move (shaders/modes/cloud_cells.slang) and swept
//! each frame on from where the last left its unknowns
//! (shaders/modes/cloud_bench_spheres.slang), read by the spheres that the cascades
//! about the camera list per brick (clouds/Cascades.zig); or from the octaves, which
//! bake and solve nothing. With `scene.CloudBench.density = .spheres` the approximation
//! reads no volume: each frame grows the clouds' spheres from their records
//! (clouds/Spheres.zig), lists them in the cells of the view (clouds/ViewCells.zig)
//! and marches their union.

const std = @import("std");
const gpu = @import("../gpu.zig");
const ProceduralCloud = @import("../assets/ProceduralCloud.zig");
const DensityAtlas = @import("DensityAtlas.zig");
const uniforms = @import("uniforms.zig");
const scene = @import("scene.zig");
const ModeKernel = @import("ModeKernel.zig");
const MultipleScatteringLut = @import("MultipleScatteringLut.zig");
const SphereGraph = @import("clouds/SphereGraph.zig");
const Cascades = @import("clouds/Cascades.zig");
const CloudShape = @import("clouds/CloudShape.zig");
const Spheres = @import("clouds/Spheres.zig");
const ViewCells = @import("clouds/ViewCells.zig");
const Billows = @import("clouds/Billows.zig");
const BlueNoise = @import("BlueNoise.zig");
const GpuLaps = @import("GpuLaps.zig");
const Renderer = @import("Renderer.zig");

const CloudBench = @This();

const volume_count = scene.CloudBench.volume_count;

/// `resolve_main`, which writes the frame.
/// `resolve_main`, which writes the frame, and the globals it declares.
kernel: ModeKernel,
resolve_globals: Globals,
reference: Kernel,
approximation: Kernel,
preview: Kernel,
sky_bake: Kernel,
sky_view_bake: Kernel,
sky_scatters_bake: Kernel,
sun_bake: Kernel,
/// The sphere-graph light, and the march that reads its solve.
graph: SphereGraph,
graph_march: Kernel,
/// The cascades the march finds a point's spheres by.
cascades: Cascades,
/// The clouds as each frame makes them, the view's cells that list them, and the march
/// that reads them there.
spheres: Spheres,
view_cells: ViewCells,
sphere_march: Kernel,
/// The billows that displace the spheres' surfaces.
billows: Billows,
sky: gpu.Texture,
/// The sky as the droplets' scatters blur it, a slice per count, as of
/// `sky_scatters_key`: baked only while the sphere-graph light's view reads it.
sky_scatters: gpu.Texture,
sky_scatters_key: ?LightKey,
sun: gpu.Texture,
blue_noise: gpu.Texture,
/// The named volumes, in the order of their slots.
volumes: []Volume,
/// Every volume's density.
density: DensityAtlas,
/// Every volume's majorant grids at walk levels 0, 1 and 2, stacked along z where
/// each volume's `uniforms.firsts` places them.
majorants: gpu.Texture,
/// The sky's march reads the atmosphere's table, rebaked when the preset changes.
atmosphere: MultipleScatteringLut,
atmosphere_stale: bool,
/// The march also declares the ray marcher's cloud shadow map, which the bench's
/// cloudless sky never reads.
cloud_shadow_placeholder: gpu.Texture,
/// Null until the first frame sizes them.
accumulations: ?Accumulations,
/// What the light was baked for.
light_key: ?LightKey,
device: gpu.Device,
/// Each part of a frame's work on the GPU, timed.
laps: GpuLaps,
reference_key: ?Key,
/// The approximation also restarts with the scene's model constants, with which light
/// it takes, and with that light's settings.
approximation_key: ?struct {
    key: Key,
    scene: uniforms.SceneUniforms,
    /// The bench's, or null where the approximation takes the sun's single scattering
    /// alone.
    flags: ?u32,
    graph: ?[4]u32,
    octaves: ?[4]f32,
    /// The sky's clouds, or null where the approximation reads the volumes.
    sky: ?[4]f32,
    billow_shade: bool,
},

/// The bench's globals that a kernel may declare, named as in the shaders.
const Global = enum {
    bench,
    bench_reference,
    bench_approximation,
    bench_sky,
    bench_sky_target,
    bench_sky_view,
    bench_sky_view_target,
    bench_sky_scatters,
    bench_sky_scatters_target,
    bench_sun,
    bench_sun_target,
    bench_density,
    bench_majorants,
    blue_noise,
    multiple_scattering_lut,
    cloud_shadow_map,
};
const Params = std.EnumArray(Global, ?gpu.Kernel.Param);
const binding_count_max = std.enums.values(Global).len + std.enums.values(SphereGraph.Global).len + std.enums.values(Cascades.Global).len +
    std.enums.values(Spheres.Global).len + std.enums.values(ViewCells.Global).len + std.enums.values(Billows.Global).len;

/// The cascades of sphere lists: bricks of 32 m, 128 an axis, so that the first reaches
/// 2 km from the camera and the seventh 131 km.
const cascade_settings: Cascades.Settings = .{ .bricks = 128, .count = 7, .edge = 3.2, .list_capacity = 1 << 21 };

comptime {
    std.debug.assert(scene.CloudBench.sky_side_max * scene.CloudBench.sky_side_max <= Spheres.clouds_max);
}

/// A sphere's sun table has this many lines a side: 64 lines a sphere are what the
/// sun's deposit was measured to need (docs/research/20261124-sphere-light-scaling.md).
const sun_side = 8;

/// The view's cells: tiles of 16 pixels, their slices from half the smallest sphere's
/// radius, 6.5 m, out to where a cloud top 10 km up sinks below the horizon of a
/// camera as high, 700 km, each slice a fifth deeper than the one before.
const view_cell_settings: ViewCells.Settings = .{
    .tile = 16,
    .slices = 64,
    .near = 0.65,
    .far = 70e3,
    .frame_max = .{ 3840, 2160 },
    .list_capacity = 1 << 22,
};

/// Where a kernel declares the bench's globals, the sphere-graph light's, the
/// cascades', the sphere pool's and the view cells'.
const Globals = struct {
    bench: Params,
    graph: SphereGraph.Params,
    cascades: Cascades.Params,
    spheres: Spheres.Params,
    view_cells: ViewCells.Params,
    billows: Billows.Params,

    fn find(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Globals {
        return .{
            .bench = try findParams(kernel),
            .graph = try SphereGraph.findParams(kernel),
            .cascades = try Cascades.findParams(kernel),
            .spheres = try Spheres.findParams(kernel),
            .view_cells = try ViewCells.findParams(kernel),
            .billows = try Billows.findParams(kernel),
        };
    }
};

/// A kernel on the bench's globals, the sphere-graph light's and the cascades'.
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

const Accumulations = struct {
    size: [2]u32,
    reference: gpu.Texture,
    approximation: gpu.Texture,
    /// The background, a texel per SKY_VIEW_STRIDE pixels.
    sky_view: gpu.Texture,
    /// Samples in each.
    reference_samples: u32 = 0,
    approximation_samples: u32 = 0,

    fn deinit(accumulations: Accumulations) void {
        accumulations.sky_view.deinit();
        accumulations.reference.deinit();
        accumulations.approximation.deinit();
    }
};

/// The sky's light also depends on where the volumes' centre lies, and on how the
/// bench frame turns, which its table's directions are of.
pub const LightKey = struct { sun_direction: [4]f32, media: [4]f32, centre: [4]f32, turn: [4]f32 };
/// What an accumulation's image depends on: the camera, the sun, the atmosphere, and
/// the bench but for its view and what the approximation alone reads.
const Key = struct {
    frame: uniforms.FrameUniforms,
    media: [4]f32,
    bench: uniforms.CloudBenchUniforms,

    fn init(frame: *const Renderer.Frame) Key {
        var key: Key = .{ .frame = frame.uniforms, .media = frame.scene.media, .bench = frame.cloud_bench };
        key.frame.frame[0] = 0;
        key.bench.options[0] = 0;
        var flags: uniforms.CloudBenchFlags = @bitCast(key.bench.options[2]);
        flags.forward_peak = false;
        flags.p1_closure = false;
        flags.sphere_graph = false;
        flags.graph_closure = false;
        flags.octaves = false;
        flags.graph_sky_scatters = false;
        flags.graph_blend_across = false;
        flags.graph_exchange_through = false;
        flags.sphere_density = false;
        flags.billow_shade = false;
        key.bench.options[2] = @bitCast(flags);
        key.bench.graph = @splat(0);
        key.bench.octaves = @splat(0);
        key.bench.sky = @splat(0);
        return key;
    }
};

/// BENCH_SKY_SIZE in shaders/clouds/bench_volume.slang.
const sky_size = [2]u32{ 256, 128 };
/// BENCH_SKY_SCATTERS there.
const sky_scatter_count = 6;
/// SKY_VIEW_STRIDE in shaders/modes/cloud_bench_sky.slang.
const sky_view_stride = 4;
/// SH3_COUNT in shaders/common/spherical_harmonics.slang.
const sh_count = 16;
/// The sun's irradiance, then the sky's harmonics.
const sun_texels = 1 + sh_count;

/// A volume on the GPU but for its density and majorants, which the bench packs with
/// the other volumes'.
const Volume = struct {
    /// Its place in the config's list, which places it.
    slot: u32,
    /// Its grid in its own frame, unscaled.
    grid: scene.CloudBench.Grid,
    /// As placed.
    scale: f32,
    /// The grid and where its data starts, as `uniforms.CloudBenchUniforms` carries
    /// them; the grid, the shift and the turn follow the placement each frame.
    uniforms: uniforms.CloudBenchVolumeUniforms,
    /// The cloud's spheres in its own frame, unscaled.
    spheres: [][4]f32,

    /// The cloud of `source` for `slot`: its spheres and its grid, whose voxels
    /// `CloudShape.bake` makes. Where its data starts is the bench's to set, as it packs
    /// every volume's.
    fn init(gpa: std.mem.Allocator, slot: u32, source: Renderer.CloudSource) std.mem.Allocator.Error!Volume {
        const cluster: ProceduralCloud.Cluster = try .init(gpa, source.seed, source.gap);
        const size = cluster.size;
        const voxel = ProceduralCloud.voxel * ProceduralCloud.unit;
        var min_corner = cluster.origin;
        for (&min_corner) |*value| value.* *= ProceduralCloud.unit;
        for (cluster.spheres) |*sphere| {
            for (sphere) |*value| value.* *= ProceduralCloud.unit;
        }
        log.info("volume {d}: " ++ ProceduralCloud.stem ++ ", seed {d}, {d} spheres", .{ slot, source.seed, cluster.spheres.len });
        return .{
            .slot = slot,
            .grid = .{ .min_corner = min_corner, .voxel = voxel, .size = size },
            .scale = 1,
            .uniforms = .{
                .shift = @splat(0),
                .turn = .{ 1, 0, 0, 0 },
                .grid_min = .{ min_corner[0], min_corner[1], min_corner[2], voxel },
                .grid_size = .{ size[0], size[1], size[2], CloudShape.brick_voxels },
                .density = @splat(0),
                .firsts = @splat(0),
            },
            .spheres = cluster.spheres,
        };
    }

    /// The cloud as the sphere pool grows it, where the volume is placed: a sphere q of
    /// the recipe lies at the pivot's place plus the placement's scale and turn of
    /// q's offset from the pivot.
    fn record(volume: *const Volume, source: Renderer.CloudSource) Spheres.Record {
        const placed = volume.uniforms;
        const pivot = [3]f32{ placed.turn[2], placed.grid_min[1], placed.turn[3] };
        const s = volume.scale;
        const c = placed.turn[0];
        const n = placed.turn[1];
        return .{
            .place = .{
                pivot[0] + placed.shift[0] - s * (c * pivot[0] + n * pivot[2]),
                pivot[1] + placed.shift[1] - s * pivot[1],
                pivot[2] + placed.shift[2] - s * (c * pivot[2] - n * pivot[0]),
                s * ProceduralCloud.unit,
            },
            .turn = .{ c, n, source.gap, 0 },
            .seed = .{ source.seed, Spheres.cloud_spheres_max, if (source.billowy) Billows.scale_count else 0, 0 },
        };
    }

    fn deinit(volume: *Volume, gpa: std.mem.Allocator) void {
        gpa.free(volume.spheres);
        volume.* = undefined;
    }
};

/// Places `volumes` as `placements` say in the bench frame, which turns with the first
/// volume about its pivot; returns that turn, as `uniforms.CloudBenchUniforms.turn`
/// holds it, and where the centre of the volumes' boxes lies, planet-centred metres.
fn place(volumes: []Volume, placements: *const [volume_count]scene.CloudBench.Placement) struct { turn: [4]f32, centre: [4]f32 } {
    const Bench = scene.CloudBench;
    const origin = Bench.origin;
    if (volumes.len == 0) return .{ .turn = .{ 1, 0, 0, 0 }, .centre = .{ origin[0], origin[1], origin[2], 0 } };
    const first = placements[volumes[0].slot];
    const yaw = first.yaw();
    const first_at = first.pivotAt(volumes[0].grid);
    var box_min: [3]f64 = @splat(std.math.floatMax(f64));
    var box_max: [3]f64 = @splat(-std.math.floatMax(f64));
    for (volumes) |*volume| {
        const placement = placements[volume.slot];
        const grid = volume.grid;
        const pivot = grid.pivot();
        const s = placement.scale;
        const at = placement.pivotAt(grid);
        const relative = placement.yaw() - yaw;
        const xz = Bench.turn(.{ at[0] - first_at[0], at[2] - first_at[2] }, -yaw);
        // Where the pivot lies in the bench frame.
        const pivot_at = [3]f64{ first_at[0] + xz[0], at[1], first_at[2] + xz[1] };
        volume.scale = @floatCast(s);
        volume.uniforms.shift = .{ @floatCast(pivot_at[0] - pivot[0]), @floatCast(pivot_at[1] - pivot[1]), @floatCast(pivot_at[2] - pivot[2]), @floatCast(placement.density_max) };
        volume.uniforms.turn = .{ @floatCast(@cos(relative)), @floatCast(@sin(relative)), @floatCast(pivot[0]), @floatCast(pivot[2]) };
        // Scaled about the pivot, written so that a scale of one keeps the corner exact.
        for (volume.uniforms.grid_min[0..3], grid.min_corner, pivot) |*min, corner, p| min.* = @floatCast(corner + (s - 1) * (corner - p));
        volume.uniforms.grid_min[3] = @floatCast(s * grid.voxel);
        const extent = grid.extent();
        for (0..8) |bits| {
            var corner: [3]f64 = undefined;
            for (&corner, grid.min_corner, extent, 0..) |*c, min, e, axis| c.* = min + if (bits >> @intCast(axis) & 1 != 0) e else 0;
            for (&box_min, &box_max, placement.place(grid, corner)) |*low, *high, p| {
                low.* = @min(low.*, p);
                high.* = @max(high.*, p);
            }
        }
    }
    const turned = Bench.turn(.{ first_at[0], first_at[2] }, -yaw);
    var centre: [4]f32 = undefined;
    for (centre[0..3], origin[0..3], box_min, box_max) |*c, o, low, high| c.* = @floatCast(o + origin[3] * 0.5 * (low + high));
    centre[3] = 0;
    return .{
        .turn = .{ @floatCast(@cos(-yaw)), @floatCast(@sin(-yaw)), @floatCast(first_at[0] - turned[0]), @floatCast(first_at[2] - turned[1]) },
        .centre = centre,
    };
}

pub const InitError = gpu.Kernel.LayoutError || std.mem.Allocator.Error;

const log = std.log.scoped(.cloud_bench);

pub fn init(gpa: std.mem.Allocator, shared: *const Renderer.Shared) InitError!CloudBench {
    const device = shared.device;
    var named: u32 = 0;
    for (shared.cloud_volumes) |source| named += @intFromBool(source != null);
    // The reference is compiled for the volumes' count.
    var count_text: [16]u8 = undefined;
    const volume_args = [_][*:0]const u8{(std.mem.printSentinel(&count_text, "{d}", .{named}, 0) catch unreachable).ptr};

    const kernel: ModeKernel = try .init(device, "modes/cloud_bench", "resolve_main", &.{});
    errdefer kernel.deinit();
    const reference: Kernel = try .init(device, "modes/cloud_bench", "reference_main", &volume_args);
    errdefer reference.deinit();
    const approximation: Kernel = try .init(device, "modes/cloud_bench", "approximation_main", &.{});
    errdefer approximation.deinit();
    const preview: Kernel = try .init(device, "modes/cloud_bench", "preview_main", &.{});
    errdefer preview.deinit();
    const sky_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_sky", &.{});
    errdefer sky_bake.deinit();
    const sky_view_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_sky_view", &.{});
    errdefer sky_view_bake.deinit();
    const sky_scatters_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_sky_scatters", &.{});
    errdefer sky_scatters_bake.deinit();
    const sun_bake: Kernel = try .init(device, "modes/cloud_bench_sky", "bake_sun", &.{});
    errdefer sun_bake.deinit();
    const graph_march: Kernel = try .init(device, "modes/cloud_bench", "sphere_graph_main", &.{});
    errdefer graph_march.deinit();
    var graph: SphereGraph = try .init(device);
    errdefer graph.deinit();
    var cascades: Cascades = try .init(device, cascade_settings);
    errdefer cascades.deinit();
    const sphere_march: Kernel = try .init(device, "modes/cloud_bench", "spheres_main", &.{});
    errdefer sphere_march.deinit();
    const spheres: Spheres = try .init(device, sun_side);
    errdefer spheres.deinit();
    const view_cells: ViewCells = try .init(device, view_cell_settings);
    errdefer view_cells.deinit();
    const billows: Billows = try .init(gpa, device);
    errdefer billows.deinit();
    const atmosphere: MultipleScatteringLut = try .init(device);
    errdefer atmosphere.deinit();

    const sky: gpu.Texture = try .init(device, .{
        .kind = .@"2d",
        .format = .rgba16_float,
        .width = sky_size[0],
        .height = sky_size[1],
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud bench sky",
    });
    errdefer sky.deinit();
    const sky_scatters_texture: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rgba16_float,
        .width = sky_size[0],
        .height = sky_size[1],
        .depth_or_layers = sky_scatter_count,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud bench sky scatters",
    });
    errdefer sky_scatters_texture.deinit();
    const sun: gpu.Texture = try .init(device, .{
        .kind = .@"2d",
        .format = .rgba32_float,
        .width = sun_texels,
        .height = 1,
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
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
    const cloud_shadow_placeholder: gpu.Texture = try .init(device, .{
        .kind = .@"2d_array",
        .format = .r16_float,
        .width = 1,
        .height = 1,
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true },
        .label = "cloud bench shadow placeholder",
    });
    errdefer cloud_shadow_placeholder.deinit();
    const laps: GpuLaps = try .init(device);
    errdefer laps.deinit();

    const volumes = try gpa.alloc(Volume, named);
    errdefer gpa.free(volumes);
    var loaded: u32 = 0;
    errdefer for (volumes[0..loaded]) |*volume| volume.deinit(gpa);
    // Without a volume the shared textures hold an empty one, which nothing reads.
    var sizes: [volume_count][3]u32 = @splat(.{ 1, 1, 1 });
    for (shared.cloud_volumes, 0..) |maybe_source, slot| {
        const source = maybe_source orelse continue;
        volumes[loaded] = try .init(gpa, @intCast(slot), source);
        sizes[loaded] = volumes[loaded].grid.size;
        loaded += 1;
    }
    if (named == 0) log.warn("no cloud volume: the bench shows the sky alone; name " ++ ProceduralCloud.stem ++ " in the config's cloud_volumes", .{});
    const packed_sizes = sizes[0..@max(named, 1)];
    var origins: [volume_count][3]u32 = undefined;
    const density: DensityAtlas = try .init(device, packed_sizes, origins[0..packed_sizes.len]);
    errdefer density.deinit();
    var majorant_firsts: [volume_count][walk_levels]u32 = undefined;
    const majorant_texture = try initMajorants(device, packed_sizes, majorant_firsts[0..packed_sizes.len]);
    errdefer majorant_texture.deinit();
    for (volumes, origins[0..named], majorant_firsts[0..named]) |*volume, origin, firsts| {
        for (volume.uniforms.density[0..3], origin) |*first, texel| first.* = @floatFromInt(texel);
        volume.uniforms.firsts[0..walk_levels].* = firsts;
    }
    var shape_kernels: ?CloudShape.Kernels = if (named > 0) try .init(device) else null;
    defer if (shape_kernels) |*kernels| kernels.deinit();
    for (volumes, origins[0..named], majorant_firsts[0..named]) |*volume, origin, *firsts| {
        const source = shared.cloud_volumes[volume.slot].?;
        const recipe_spheres = try gpa.dupe([4]f32, volume.spheres);
        defer gpa.free(recipe_spheres);
        for (recipe_spheres) |*sphere| {
            for (sphere) |*value| value.* /= ProceduralCloud.unit;
        }
        var recipe_origin = volume.grid.min_corner;
        for (&recipe_origin) |*value| value.* /= ProceduralCloud.unit;
        var shape: CloudShape = try .init(device, &shape_kernels.?, recipe_spheres, volume.grid.size, recipe_origin);
        defer shape.deinit();
        try shape.bake(source.io, source.seed, source.billowy, .{
            .density = density.texture,
            .density_first = origin,
            .majorants = majorant_texture,
            .majorant_firsts = firsts,
        });
    }

    return .{
        .kernel = kernel,
        .resolve_globals = try .find(kernel.kernel),
        .reference = reference,
        .approximation = approximation,
        .preview = preview,
        .sky_bake = sky_bake,
        .sky_view_bake = sky_view_bake,
        .sky_scatters_bake = sky_scatters_bake,
        .sun_bake = sun_bake,
        .graph_march = graph_march,
        .graph = graph,
        .cascades = cascades,
        .spheres = spheres,
        .view_cells = view_cells,
        .sphere_march = sphere_march,
        .billows = billows,
        .sky = sky,
        .sky_scatters = sky_scatters_texture,
        .sky_scatters_key = null,
        .sun = sun,
        .blue_noise = blue_noise,
        .volumes = volumes,
        .density = density,
        .majorants = majorant_texture,
        .atmosphere = atmosphere,
        .atmosphere_stale = true,
        .cloud_shadow_placeholder = cloud_shadow_placeholder,
        .accumulations = null,
        .light_key = null,
        .device = device,
        .laps = laps,
        .reference_key = null,
        .approximation_key = null,
    };
}

pub fn deinit(mode: *CloudBench, gpa: std.mem.Allocator) void {
    for (mode.volumes) |*volume| volume.deinit(gpa);
    gpa.free(mode.volumes);
    mode.majorants.deinit();
    mode.density.deinit();
    if (mode.accumulations) |accumulations| accumulations.deinit();
    mode.laps.deinit();
    mode.cloud_shadow_placeholder.deinit();
    mode.blue_noise.deinit();
    mode.atmosphere.deinit();
    mode.sun.deinit();
    mode.sky_scatters.deinit();
    mode.sky.deinit();
    mode.billows.deinit();
    mode.view_cells.deinit();
    mode.spheres.deinit();
    mode.sphere_march.deinit();
    mode.cascades.deinit();
    mode.graph.deinit();
    mode.graph_march.deinit();
    mode.sun_bake.deinit();
    mode.sky_scatters_bake.deinit();
    mode.sky_view_bake.deinit();
    mode.sky_bake.deinit();
    mode.preview.deinit();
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
    var bench_frame = frame.*;
    const bench = &bench_frame.cloud_bench;
    bench.volume_count = .{ @intCast(mode.volumes.len), 0, 0, 0 };
    bench.atlas_texel = mode.density.texel();
    const placed = place(mode.volumes, &frame.cloud_volumes);
    bench.turn = placed.turn;
    bench.centre = placed.centre;
    for (mode.volumes, bench.volumes[0..mode.volumes.len]) |volume, *placed_volume| placed_volume.* = volume.uniforms;
    const size = frame.uniforms.frame[1..3].*;
    if (mode.accumulations == null or !std.mem.eql(u32, &mode.accumulations.?.size, &size)) {
        if (mode.accumulations) |previous| {
            // Frames in flight may still write them.
            try shared.device.waitIdle();
            previous.deinit();
            mode.accumulations = null;
        }
        mode.accumulations = try initAccumulations(shared.device, size);
    }
    const accumulations = &mode.accumulations.?;
    const laps = &mode.laps;
    try laps.begin(command_list);

    if (mode.atmosphere_stale) {
        try mode.atmosphere.bake(command_list, shared, &frame.scene);
        mode.atmosphere_stale = false;
        mode.light_key = null;
        mode.sky_scatters_key = null;
    }
    const light_key: LightKey = .{ .sun_direction = frame.uniforms.sun_direction, .media = frame.scene.media, .centre = bench.centre, .turn = bench.turn };
    if (mode.light_key == null or !std.meta.eql(mode.light_key.?, light_key)) {
        const sky_groups = mode.sky_bake.groups(.{ sky_size[0], sky_size[1], 1 });
        try mode.dispatch(mode.sky_bake, command_list, shared, &bench_frame, sky_groups);
        try mode.dispatch(mode.sun_bake, command_list, shared, &bench_frame, .{ 1, 1, 1 });
        mode.light_key = light_key;
        try laps.end(command_list, "sky light");
    }
    const key: Key = .init(&bench_frame);
    if (mode.reference_key == null or !std.meta.eql(mode.reference_key.?, key)) {
        const view_groups = mode.sky_view_bake.groups(.{ accumulations.sky_view.desc.width, accumulations.sky_view.desc.height, 1 });
        try mode.dispatch(mode.sky_view_bake, command_list, shared, &bench_frame, view_groups);
        accumulations.reference_samples = 0;
        mode.reference_key = key;
        try laps.end(command_list, "sky view");
    }
    const view: scene.CloudBench.View = @fromBackingInt(@intCast(frame.cloud_bench.options[0]));
    const pixel_groups = mode.kernel.kernel.groupCount(.{ size[0], size[1], 1 });
    if (view == .preview) {
        try mode.dispatch(mode.preview, command_list, shared, &bench_frame, pixel_groups);
        try laps.end(command_list, "preview");
        return;
    }
    const flags: uniforms.CloudBenchFlags = @bitCast(frame.cloud_bench.options[2]);
    const bounce_limit = frame.cloud_bench.options[1];
    const diffuse_on = bounce_limit > 1 and view != .reference;
    const spheres_on = flags.sphere_density and view != .reference and mode.volumes.len > 0;
    // The sphere-graph light does not read the frame's spheres yet.
    const graph_on = diffuse_on and flags.sphere_graph and mode.volumes.len > 0 and !spheres_on;
    if (spheres_on) {
        var records: [volume_count]Spheres.Record = undefined;
        for (mode.volumes, records[0..mode.volumes.len]) |*volume, *cloud| cloud.* = volume.record(shared.cloud_volumes[volume.slot].?);
        const sky = frame.cloud_bench.sky;
        if (sky[0] > 0) {
            mode.spheres.placeSky(.{
                .side = @intFromFloat(sky[0]),
                .tile = sky[1],
                .height = records[0].place[1],
                .scale = records[0].place[3],
                .drift = .{ sky[2], sky[3] },
                .billows = records[0].seed[2],
            });
        } else try mode.spheres.place(shared.device, records[0..mode.volumes.len]);
        mode.view_cells.fit(size);
        const run: Run = .{ .mode = mode, .command_list = command_list, .shared = shared, .frame = &bench_frame, .laps = laps };
        try mode.spheres.make(run);
        try mode.view_cells.list(run, mode.spheres.poolThreads());
    }
    if (graph_on) {
        var clusters: [volume_count]SphereGraph.Cluster = undefined;
        var reach: f32 = 0;
        for (mode.volumes, clusters[0..mode.volumes.len]) |volume, *cluster| {
            cluster.* = .{ .spheres = volume.spheres, .volume = volume.uniforms, .scale = volume.scale };
            reach = @max(reach, volume.scale * ProceduralCloud.margin * ProceduralCloud.unit);
        }
        const run: Run = .{ .mode = mode, .command_list = command_list, .shared = shared, .frame = &bench_frame, .laps = laps };
        try mode.graph.solve(run, &mode.cascades, clusters[0..mode.volumes.len], light_key, reach, toBench(bench, frame.uniforms.camera_position));
    }
    if (graph_on and flags.graph_sky_scatters and !flags.graph_closure and (mode.sky_scatters_key == null or !std.meta.eql(mode.sky_scatters_key.?, light_key))) {
        var scatter_frame = bench_frame;
        const sky_groups = mode.sky_scatters_bake.groups(.{ sky_size[0], sky_size[1], 1 });
        for (0..sky_scatter_count) |scatter| {
            scatter_frame.cloud_bench.volume_count[1] = @intCast(scatter);
            try mode.dispatch(mode.sky_scatters_bake, command_list, shared, &scatter_frame, sky_groups);
        }
        mode.sky_scatters_key = light_key;
        try laps.end(command_list, "sky scatters");
    }

    const approximation_key: @typeInfo(@TypeOf(mode.approximation_key)).optional.child = .{
        .key = key,
        .scene = frame.scene,
        .flags = if (diffuse_on) frame.cloud_bench.options[2] else null,
        .graph = if (graph_on) frame.cloud_bench.graph else null,
        .octaves = if (diffuse_on and (flags.octaves or spheres_on)) frame.cloud_bench.octaves else null,
        .sky = if (spheres_on) frame.cloud_bench.sky else null,
        .billow_shade = spheres_on and flags.billow_shade,
    };
    if (mode.approximation_key == null or !std.meta.eql(mode.approximation_key.?, approximation_key)) {
        accumulations.approximation_samples = 0;
        mode.approximation_key = approximation_key;
    }

    if (view != .approximation and view != .coverage) {
        bench_frame.cloud_bench.samples = .{ accumulations.reference_samples, accumulations.approximation_samples, 0, 0 };
        try mode.dispatch(mode.reference, command_list, shared, &bench_frame, pixel_groups);
        try laps.end(command_list, "reference");
        accumulations.reference_samples += 1;
    }
    if (view != .reference) {
        bench_frame.cloud_bench.samples = .{ accumulations.reference_samples, accumulations.approximation_samples, 0, 0 };
        const march = if (spheres_on) mode.sphere_march else if (graph_on) mode.graph_march else mode.approximation;
        try mode.dispatch(march, command_list, shared, &bench_frame, pixel_groups);
        try laps.end(command_list, "march");
        accumulations.approximation_samples += 1;
    }
    bench_frame.cloud_bench.samples = .{ accumulations.reference_samples, accumulations.approximation_samples, 0, 0 };
    try mode.dispatch(.{ .mode_kernel = mode.kernel, .globals = mode.resolve_globals }, command_list, shared, &bench_frame, pixel_groups);
    try laps.end(command_list, "resolve");
}

/// The bench frame's position of `world`, planet-centred metres
/// (shaders/clouds/bench_volume.slang's `to_bench`).
fn toBench(bench: *const uniforms.CloudBenchUniforms, world: [4]f32) [3]f32 {
    var u: [3]f32 = undefined;
    for (&u, world[0..3], bench.origin[0..3]) |*at, w, origin| at.* = (w - origin) / bench.origin[3];
    return .{
        bench.turn[0] * u[0] + bench.turn[1] * u[2] + bench.turn[2],
        u[1],
        bench.turn[0] * u[2] - bench.turn[1] * u[0] + bench.turn[3],
    };
}

/// Writes the sphere-graph light's solve as the last frame left it, for validation.
pub fn saveGraph(mode: *const CloudBench, gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8) !void {
    try mode.graph.save(gpa, io, dir, path, mode.device);
}

/// The accumulations restart on their own keys.
pub fn invalidate(mode: *CloudBench, scene_uniforms: *const uniforms.SceneUniforms) void {
    _ = scene_uniforms;
    mode.atmosphere_stale = true;
}

/// Samples in the reference and the approximation, for display.
pub fn sampleCounts(mode: *const CloudBench) [2]u32 {
    const accumulations = mode.accumulations orelse return .{ 0, 0 };
    return .{ accumulations.reference_samples, accumulations.approximation_samples };
}

/// The grid of the config's volume `slot` in its own frame, or null for a slot without
/// a volume.
pub fn volumeGrid(mode: *const CloudBench, slot: u32) ?scene.CloudBench.Grid {
    for (mode.volumes) |volume| {
        if (volume.slot == slot) return volume.grid;
    }
    return null;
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
    const accumulations = &mode.accumulations.?;
    var bindings: std.ArrayList(gpu.CommandList.Binding) = .initBuffer(buffer);
    inline for (comptime std.enums.values(Global)) |global| {
        if (kernel.globals.bench.get(global)) |param| {
            const resource: gpu.CommandList.Binding.Resource = switch (global) {
                .bench => .{ .data = std.mem.asBytes(&frame.cloud_bench) },
                .bench_reference => .{ .texture = accumulations.reference },
                .bench_approximation => .{ .texture = accumulations.approximation },
                .bench_sky, .bench_sky_target => .{ .texture = mode.sky },
                .bench_sky_view, .bench_sky_view_target => .{ .texture = accumulations.sky_view },
                .bench_sky_scatters, .bench_sky_scatters_target => .{ .texture = mode.sky_scatters },
                .bench_sun, .bench_sun_target => .{ .texture = mode.sun },
                .bench_density => .{ .texture = mode.density.texture },
                .bench_majorants => .{ .texture = mode.majorants },
                .blue_noise => .{ .texture = mode.blue_noise },
                .multiple_scattering_lut => .{ .texture = mode.atmosphere.texture },
                .cloud_shadow_map => .{ .texture = mode.cloud_shadow_placeholder },
            };
            bindings.appendAssumeCapacity(.{ .param = param, .resource = resource });
        }
    }
    inline for (comptime std.enums.values(SphereGraph.Global)) |global| {
        if (kernel.globals.graph.get(global)) |param| bindings.appendAssumeCapacity(.{ .param = param, .resource = mode.graph.resource(global) });
    }
    inline for (comptime std.enums.values(Cascades.Global)) |global| {
        if (kernel.globals.cascades.get(global)) |param| bindings.appendAssumeCapacity(.{ .param = param, .resource = mode.cascades.resource(global) });
    }
    inline for (comptime std.enums.values(Spheres.Global)) |global| {
        if (kernel.globals.spheres.get(global)) |param| bindings.appendAssumeCapacity(.{ .param = param, .resource = mode.spheres.resource(global) });
    }
    inline for (comptime std.enums.values(ViewCells.Global)) |global| {
        if (kernel.globals.view_cells.get(global)) |param| bindings.appendAssumeCapacity(.{ .param = param, .resource = mode.view_cells.resource(global) });
    }
    inline for (comptime std.enums.values(Billows.Global)) |global| {
        if (kernel.globals.billows.get(global)) |param| bindings.appendAssumeCapacity(.{ .param = param, .resource = mode.billows.resource(global) });
    }
    return bindings.items;
}

fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    try kernel.checkLayout(uniforms.CloudBenchUniforms, "bench");
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    return params;
}

/// The walks' levels, of majorant cells 1, 2 and 4 times the volume's per axis.
const walk_levels = 3;

pub fn coarserCells(cells: [3]u32, factor: u32) [3]u32 {
    var coarse_cells: [3]u32 = undefined;
    for (&coarse_cells, cells) |*coarse, fine| coarse.* = std.math.divCeil(u32, fine, factor) catch unreachable;
    return coarse_cells;
}

/// A texture for the majorant grids of volumes of `sizes` voxels per axis, each walk
/// level's stacked along z and as wide and high as the largest, so that a read loads a
/// value at its cell plus the grid's first z; `firsts` receives each volume's.
fn initMajorants(device: gpu.Device, sizes: []const [3]u32, firsts: [][walk_levels]u32) gpu.Error!gpu.Texture {
    var size: [3]u32 = .{ 0, 0, 0 };
    for (sizes, firsts) |voxels, *volume_firsts| {
        const bricks = coarserCells(voxels, CloudShape.brick_voxels);
        for (volume_firsts, 0..) |*first, level| {
            const cells = coarserCells(bricks, @as(u32, 1) << @intCast(level));
            size[0] = @max(size[0], cells[0]);
            size[1] = @max(size[1], cells[1]);
            first.* = size[2];
            size[2] += cells[2];
        }
    }
    return .init(device, .{
        .kind = .@"3d",
        .format = .r16_float,
        .width = size[0],
        .height = size[1],
        .depth_or_layers = size[2],
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud bench majorants",
    });
}

fn initAccumulations(device: gpu.Device, size: [2]u32) gpu.Error!Accumulations {
    const reference = try initAccumulation(device, size, "cloud bench reference");
    errdefer reference.deinit();
    const approximation = try initAccumulation(device, size, "cloud bench approximation");
    errdefer approximation.deinit();
    const sky_view: gpu.Texture = try .init(device, .{
        .kind = .@"2d",
        .format = .rgba16_float,
        .width = std.math.divCeil(u32, size[0], sky_view_stride) catch unreachable,
        .height = std.math.divCeil(u32, size[1], sky_view_stride) catch unreachable,
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud bench sky view",
    });
    return .{ .size = size, .reference = reference, .approximation = approximation, .sky_view = sky_view };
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
