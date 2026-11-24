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
//! (shaders/clouds/sphere_graph.slang, SphereGraph.zig), a solve over the cells of the
//! clouds' spheres, which the host measures as they move (SphereCells.zig) and each
//! frame sweeps on from where the last left its unknowns
//! (shaders/modes/cloud_bench_spheres.slang); or from the octaves, which bake and solve
//! nothing.

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../gpu.zig");
const CloudVolume = @import("../assets/CloudVolume.zig");
const ProceduralCloud = @import("../assets/ProceduralCloud.zig");
const BillowTables = @import("../assets/BillowTables.zig");
const ErosionTables = @import("../assets/ErosionTables.zig");
const DensityAtlas = @import("DensityAtlas.zig");
const uniforms = @import("uniforms.zig");
const scene = @import("scene.zig");
const ModeKernel = @import("ModeKernel.zig");
const MultipleScatteringLut = @import("MultipleScatteringLut.zig");
const SphereGraph = @import("SphereGraph.zig");
const Laps = @import("../Laps.zig");
const CloudShape = @import("CloudShape.zig");
const BlueNoise = @import("BlueNoise.zig");
const Renderer = @import("Renderer.zig");

const CloudBench = @This();

const volume_count = scene.CloudBench.volume_count;

/// `resolve_main`, which writes the frame.
kernel: ModeKernel,
resolve_params: Params,
reference: BenchKernel,
approximation: BenchKernel,
preview: BenchKernel,
sky_bake: BenchKernel,
sky_view_bake: BenchKernel,
sky_scatters_bake: BenchKernel,
sun_bake: BenchKernel,
/// The sphere-graph light's kernels, in the order a frame runs them, and the march
/// that reads their solve.
graph_rates: BenchKernel,
graph_deposits: BenchKernel,
graph_sweep: BenchKernel,
graph_lists: BenchKernel,
graph_sun_depths: BenchKernel,
graph_series: BenchKernel,
graph_march: BenchKernel,
graph: SphereGraph,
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
/// each volume's `majorant_firsts` places them.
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
/// The volumes' sources', which times what the host builds; null without a volume.
io: ?std.Io,
device: gpu.Device,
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
    graph,
    graph_spheres,
    graph_clouds,
    graph_cloud_spheres,
    graph_cloud_cells,
    graph_cloud_lists,
    graph_noise,
    graph_features,
    graph_erosion_coarse,
    graph_erosion_detail,
    graph_sphere_cells,
    graph_cells,
    graph_ranges,
    graph_faces,
    graph_exchange,
    graph_points,
    graph_rates,
    graph_rates_target,
    graph_deposits,
    graph_deposits_target,
    graph_solution,
    graph_solution_target,
    graph_lists,
    graph_lists_target,
    graph_sun_depths,
    graph_sun_depths_target,
    graph_sun_table,
    graph_series,
    graph_series_target,
};
const Params = std.EnumArray(Global, ?gpu.Kernel.Param);
const binding_count_max = std.enums.values(Global).len;

const BenchKernel = struct {
    mode_kernel: ModeKernel,
    params: Params,

    fn init(device: gpu.Device, module: [*:0]const u8, entry: [*:0]const u8, generic_args: []const [*:0]const u8) gpu.Kernel.LayoutError!BenchKernel {
        const mode_kernel: ModeKernel = try .init(device, module, entry, generic_args);
        errdefer mode_kernel.deinit();
        return .{ .mode_kernel = mode_kernel, .params = try findParams(mode_kernel.kernel) };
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
const LightKey = struct { sun_direction: [4]f32, media: [4]f32, centre: [4]f32, turn: [4]f32 };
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
        flags.graph_sun_map = false;
        flags.graph_exchange_through = false;
        key.bench.options[2] = @bitCast(flags);
        key.bench.graph = @splat(0);
        key.bench.octaves = @splat(0);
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
    /// ProceduralCloud's.
    analytic: bool,
    erosion: ?[3]f32,
    billows: [ProceduralCloud.pass_count]ProceduralCloud.Billow,
    billow_count: u32,
    bands: [][2]f32,
    /// What the GPU makes its voxels of, where the host holds none of them.
    shaped: ?Shaped,

    const Shaped = struct { io: std.Io, seed: u32, billowy: bool };

    /// Makes the volume of `slot` from `source`, its encoded density into `density` and
    /// its majorant grids, which bound the decoded density, into `majorants`; where its
    /// data starts is the bench's to set, as it packs every volume's.
    fn init(
        gpa: std.mem.Allocator,
        slot: u32,
        source: Renderer.CloudSource,
        billow_tables: *const BillowTables,
        erosion_tables: *const ErosionTables,
        density: *DensityAtlas.Volume,
        majorants: *[walk_levels]CellGrid,
    ) InitError!Volume {
        if (source.noise == .passes or !source.billowy) return initShaped(gpa, slot, source, density, majorants);
        var laps: Laps = .start(source.io);
        var cloud = ProceduralCloud.generate(gpa, source.io, source.seed, source.billowy, source.noise, source.gap, billow_tables, erosion_tables) catch |err| switch (err) {
            // The renderer's thread is never canceled.
            error.Canceled => unreachable,
            error.OutOfMemory => |other| return other,
        };
        errdefer gpa.free(cloud.spheres);
        errdefer gpa.free(cloud.bands);
        defer cloud.volume.deinit(gpa);
        const volume = &cloud.volume;
        laps.end("density");
        const encoded: DensityAtlas.Volume = try .init(gpa, volume.size, volume.density);
        errdefer encoded.deinit(gpa);
        laps.end("encode");
        const decoded_majorant = try gpa.alloc(f16, volume.majorant.len);
        defer gpa.free(decoded_majorant);
        for (decoded_majorant, volume.majorant) |*bound, majorant| bound.* = encoded.decodedMajorant(majorant);
        var made: usize = 0;
        errdefer for (majorants[0..made]) |grid| gpa.free(grid.values);
        for (majorants, 0..) |*grid, level| {
            grid.* = try .initMajorants(gpa, volume.cells, decoded_majorant, @as(u32, 1) << @intCast(level));
            made += 1;
        }
        laps.end("majorant levels");
        density.* = encoded;
        var text: [Laps.text_len]u8 = undefined;
        log.info("volume {d}: " ++ ProceduralCloud.stem ++ ", seed {d}: {s}", .{ slot, source.seed, laps.write(&text) });
        return .{
            .slot = slot,
            .grid = .{ .min_corner = volume.min_corner, .voxel = volume.voxel, .size = volume.size },
            .scale = 1,
            .uniforms = .{
                .shift = @splat(0),
                .turn = .{ 1, 0, 0, 0 },
                .grid_min = .{ volume.min_corner[0], volume.min_corner[1], volume.min_corner[2], volume.voxel },
                .grid_size = .{ volume.size[0], volume.size[1], volume.size[2], volume.cell },
                .density = .{ 0, 0, 0, encoded.scale },
                .firsts = @splat(0),
            },
            .spheres = cloud.spheres,
            .analytic = cloud.analytic,
            .erosion = cloud.erosion,
            .billows = cloud.scales,
            .billow_count = cloud.scale_count,
            .bands = cloud.bands,
            .shaped = null,
        };
    }

    /// A procedural cloud whose voxels the GPU makes (CloudShape.zig): its spheres and
    /// its grid, with every grid of values left for `CloudShape.bake` to fill.
    fn initShaped(
        gpa: std.mem.Allocator,
        slot: u32,
        procedural: Renderer.CloudSource,
        density: *DensityAtlas.Volume,
        majorants: *[walk_levels]CellGrid,
    ) InitError!Volume {
        const cluster: ProceduralCloud.Cluster = try .init(gpa, procedural.seed, 0, procedural.gap);
        errdefer gpa.free(cluster.spheres);
        const size = cluster.size;
        const voxel = ProceduralCloud.voxel * ProceduralCloud.unit;
        var min_corner = cluster.origin;
        for (&min_corner) |*value| value.* *= ProceduralCloud.unit;
        for (cluster.spheres) |*sphere| {
            for (sphere) |*value| value.* *= ProceduralCloud.unit;
        }
        const cells = coarserCells(size, CloudVolume.majorant_cell);
        for (majorants, 0..) |*grid, level| grid.* = .{ .cells = coarserCells(cells, @as(u32, 1) << @intCast(level)), .values = &.{} };
        density.* = .{ .size = size, .scale = 1, .texels = &.{} };
        log.info("volume {d}: " ++ ProceduralCloud.stem ++ ", seed {d}, {d} spheres", .{ slot, procedural.seed, cluster.spheres.len });
        return .{
            .slot = slot,
            .grid = .{ .min_corner = min_corner, .voxel = voxel, .size = size },
            .scale = 1,
            .uniforms = .{
                .shift = @splat(0),
                .turn = .{ 1, 0, 0, 0 },
                .grid_min = .{ min_corner[0], min_corner[1], min_corner[2], voxel },
                .grid_size = .{ size[0], size[1], size[2], CloudVolume.majorant_cell },
                .density = .{ 0, 0, 0, 1 },
                .firsts = @splat(0),
            },
            .spheres = cluster.spheres,
            .analytic = false,
            .erosion = null,
            .billows = undefined,
            .billow_count = 0,
            .bands = &.{},
            .shaped = .{ .io = procedural.io, .seed = procedural.seed, .billowy = procedural.billowy },
        };
    }

    fn deinit(volume: *Volume, gpa: std.mem.Allocator) void {
        gpa.free(volume.bands);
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
    for (shared.cloud_volumes) |file| named += @intFromBool(file != null);
    // The reference and the bakes that track through the volumes are compiled for
    // their count.
    var count_text: [16]u8 = undefined;
    const volume_args = [_][*:0]const u8{(std.mem.printSentinel(&count_text, "{d}", .{named}, 0) catch unreachable).ptr};

    const kernel: ModeKernel = try .init(device, "modes/cloud_bench", "resolve_main", &.{});
    errdefer kernel.deinit();
    const reference: BenchKernel = try .init(device, "modes/cloud_bench", "reference_main", &volume_args);
    errdefer reference.mode_kernel.deinit();
    const approximation: BenchKernel = try .init(device, "modes/cloud_bench", "approximation_main", &.{});
    errdefer approximation.mode_kernel.deinit();
    const preview: BenchKernel = try .init(device, "modes/cloud_bench", "preview_main", &.{});
    errdefer preview.mode_kernel.deinit();
    const sky_bake: BenchKernel = try .init(device, "modes/cloud_bench_sky", "bake_sky", &.{});
    errdefer sky_bake.mode_kernel.deinit();
    const sky_view_bake: BenchKernel = try .init(device, "modes/cloud_bench_sky", "bake_sky_view", &.{});
    errdefer sky_view_bake.mode_kernel.deinit();
    const sky_scatters_bake: BenchKernel = try .init(device, "modes/cloud_bench_sky", "bake_sky_scatters", &.{});
    errdefer sky_scatters_bake.mode_kernel.deinit();
    const sun_bake: BenchKernel = try .init(device, "modes/cloud_bench_sky", "bake_sun", &.{});
    errdefer sun_bake.mode_kernel.deinit();
    const graph_rates: BenchKernel = try .init(device, "modes/cloud_bench_spheres", "measure_rates", &.{});
    errdefer graph_rates.mode_kernel.deinit();
    const graph_deposits: BenchKernel = try .init(device, "modes/cloud_bench_spheres", "gather_deposits", &.{});
    errdefer graph_deposits.mode_kernel.deinit();
    const graph_sweep: BenchKernel = try .init(device, "modes/cloud_bench_spheres", "sweep", &.{});
    errdefer graph_sweep.mode_kernel.deinit();
    const graph_lists: BenchKernel = try .init(device, "modes/cloud_bench_spheres", "list_spheres", &.{});
    errdefer graph_lists.mode_kernel.deinit();
    const graph_sun_depths: BenchKernel = try .init(device, "modes/cloud_bench_spheres", "bake_sun_depths", &.{});
    errdefer graph_sun_depths.mode_kernel.deinit();
    const graph_series: BenchKernel = try .init(device, "modes/cloud_bench_spheres", "bake_series", &.{});
    errdefer graph_series.mode_kernel.deinit();
    const graph_march: BenchKernel = try .init(device, "modes/cloud_bench", "sphere_graph_main", &.{});
    errdefer graph_march.mode_kernel.deinit();
    var billow_tables: BillowTables = try .init(gpa);
    defer billow_tables.deinit(gpa);
    var erosion_tables: ErosionTables = try .init(gpa);
    defer erosion_tables.deinit(gpa);
    var graph: SphereGraph = try .init(gpa, device, (scene.CloudBench{}).graph_sun_texels.texels(), &billow_tables, &erosion_tables);
    errdefer graph.deinit();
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

    const volumes = try gpa.alloc(Volume, named);
    errdefer gpa.free(volumes);
    var encoded: [volume_count]DensityAtlas.Volume = undefined;
    var loaded: u32 = 0;
    defer for (encoded[0..loaded]) |volume| volume.deinit(gpa);
    errdefer for (volumes[0..loaded]) |*volume| volume.deinit(gpa);
    var majorant_grids: [volume_count][walk_levels]CellGrid = undefined;
    defer for (majorant_grids[0..loaded]) |grids| for (grids) |grid| gpa.free(grid.values);
    for (shared.cloud_volumes, 0..) |maybe_source, slot| {
        const source = maybe_source orelse continue;
        volumes[loaded] = try .init(gpa, @intCast(slot), source, &billow_tables, &erosion_tables, &encoded[loaded], &majorant_grids[loaded]);
        loaded += 1;
    }
    if (named == 0) log.warn("no cloud volume: the bench shows the sky alone; name " ++ ProceduralCloud.stem ++ " in the config's cloud_volumes", .{});
    // Without a volume the shared resources hold an empty one, which nothing reads.
    var empty_texel = [_]u8{0};
    const empty: DensityAtlas.Volume = .{ .size = .{ 1, 1, 1 }, .scale = 1, .texels = &empty_texel };
    var origins: [volume_count][3]u32 = undefined;
    const packed_volumes: []const DensityAtlas.Volume = if (named > 0) encoded[0..named] else &.{empty};
    const density: DensityAtlas = try .init(device, packed_volumes, origins[0..packed_volumes.len]);
    errdefer density.deinit();
    for (volumes, origins[0..named]) |*volume, origin| {
        for (volume.uniforms.density[0..3], origin) |*first, texel| first.* = @floatFromInt(texel);
    }
    var empty_value = [_]f16{0};
    const empty_grids = [_]CellGrid{.{ .cells = .{ 1, 1, 1 }, .values = &empty_value }};
    var majorant_firsts: [volume_count * walk_levels]u32 = undefined;
    const packed_grids: []const CellGrid = if (named > 0) @ptrCast(majorant_grids[0..named]) else &empty_grids;
    const majorant_texture = try uploadGrids(gpa, device, packed_grids, majorant_firsts[0..packed_grids.len], "cloud bench majorants");
    errdefer majorant_texture.deinit();
    for (volumes, 0..) |*volume, index| {
        for (volume.uniforms.firsts[0..walk_levels], majorant_firsts[index * walk_levels ..][0..walk_levels]) |*first, z| first.* = z;
    }
    var shape_kernels: ?CloudShape.Kernels = null;
    defer if (shape_kernels) |*kernels| kernels.deinit();
    for (volumes, origins[0..named], 0..) |*volume, origin, index| {
        if (volume.shaped) |shaped| {
            if (shape_kernels == null) shape_kernels = try .init(device);
            const recipe_spheres = try gpa.dupe([4]f32, volume.spheres);
            defer gpa.free(recipe_spheres);
            for (recipe_spheres) |*sphere| {
                for (sphere) |*value| value.* /= ProceduralCloud.unit;
            }
            var recipe_origin = volume.grid.min_corner;
            for (&recipe_origin) |*value| value.* /= ProceduralCloud.unit;
            var shape: CloudShape = try .init(device, &shape_kernels.?, recipe_spheres, volume.grid.size, recipe_origin);
            defer shape.deinit();
            try shape.bake(shaped.io, shaped.seed, shaped.billowy, .{
                .density = density.texture,
                .density_first = origin,
                .majorants = majorant_texture,
                .majorant_firsts = majorant_firsts[index * walk_levels ..][0..walk_levels],
            });
        }
    }
    const io: ?std.Io = for (shared.cloud_volumes) |source| {
        if (source) |found| break found.io;
    } else null;

    return .{
        .kernel = kernel,
        .resolve_params = try findParams(kernel.kernel),
        .reference = reference,
        .approximation = approximation,
        .preview = preview,
        .sky_bake = sky_bake,
        .sky_view_bake = sky_view_bake,
        .sky_scatters_bake = sky_scatters_bake,
        .sun_bake = sun_bake,
        .graph_rates = graph_rates,
        .graph_deposits = graph_deposits,
        .graph_sweep = graph_sweep,
        .graph_lists = graph_lists,
        .graph_sun_depths = graph_sun_depths,
        .graph_series = graph_series,
        .graph_march = graph_march,
        .graph = graph,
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
        .io = io,
        .device = device,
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
    mode.cloud_shadow_placeholder.deinit();
    mode.blue_noise.deinit();
    mode.atmosphere.deinit();
    mode.sun.deinit();
    mode.sky_scatters.deinit();
    mode.sky.deinit();
    mode.graph.deinit();
    inline for (.{ "graph_march", "graph_series", "graph_sun_depths", "graph_lists", "graph_sweep", "graph_deposits", "graph_rates" }) |name| @field(mode, name).mode_kernel.deinit();
    mode.sun_bake.mode_kernel.deinit();
    mode.sky_scatters_bake.mode_kernel.deinit();
    mode.sky_view_bake.mode_kernel.deinit();
    mode.sky_bake.mode_kernel.deinit();
    mode.preview.mode_kernel.deinit();
    mode.approximation.mode_kernel.deinit();
    mode.reference.mode_kernel.deinit();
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

    if (mode.atmosphere_stale) {
        try mode.atmosphere.bake(command_list, shared, &frame.scene);
        mode.atmosphere_stale = false;
        mode.light_key = null;
        mode.sky_scatters_key = null;
    }
    const light_key: LightKey = .{ .sun_direction = frame.uniforms.sun_direction, .media = frame.scene.media, .centre = bench.centre, .turn = bench.turn };
    if (mode.light_key == null or !std.meta.eql(mode.light_key.?, light_key)) {
        const sky_groups = mode.sky_bake.mode_kernel.kernel.groupCount(.{ sky_size[0], sky_size[1], 1 });
        try mode.dispatch(mode.sky_bake, command_list, shared, &bench_frame, sky_groups);
        try mode.dispatch(mode.sun_bake, command_list, shared, &bench_frame, .{ 1, 1, 1 });
        mode.light_key = light_key;
    }
    const key: Key = .init(&bench_frame);
    if (mode.reference_key == null or !std.meta.eql(mode.reference_key.?, key)) {
        const view_groups = mode.sky_view_bake.mode_kernel.kernel.groupCount(.{ accumulations.sky_view.desc.width, accumulations.sky_view.desc.height, 1 });
        try mode.dispatch(mode.sky_view_bake, command_list, shared, &bench_frame, view_groups);
        accumulations.reference_samples = 0;
        mode.reference_key = key;
    }
    const view: scene.CloudBench.View = @fromBackingInt(@intCast(frame.cloud_bench.options[0]));
    const pixel_groups = mode.kernel.kernel.groupCount(.{ size[0], size[1], 1 });
    if (view == .preview) {
        try mode.dispatch(mode.preview, command_list, shared, &bench_frame, pixel_groups);
        return;
    }
    const flags: uniforms.CloudBenchFlags = @bitCast(frame.cloud_bench.options[2]);
    const bounce_limit = frame.cloud_bench.options[1];
    const diffuse_on = bounce_limit > 1 and view != .reference;
    const graph_on = diffuse_on and flags.sphere_graph and mode.volumes.len > 0;
    if (graph_on) try mode.solveGraph(command_list, shared, &bench_frame);
    if (graph_on and flags.graph_sky_scatters and !flags.graph_closure and (mode.sky_scatters_key == null or !std.meta.eql(mode.sky_scatters_key.?, light_key))) {
        var scatter_frame = bench_frame;
        const sky_groups = mode.sky_scatters_bake.mode_kernel.kernel.groupCount(.{ sky_size[0], sky_size[1], 1 });
        for (0..sky_scatter_count) |scatter| {
            scatter_frame.cloud_bench.volume_count[1] = @intCast(scatter);
            try mode.dispatch(mode.sky_scatters_bake, command_list, shared, &scatter_frame, sky_groups);
        }
        mode.sky_scatters_key = light_key;
    }

    const approximation_key: @typeInfo(@TypeOf(mode.approximation_key)).optional.child = .{
        .key = key,
        .scene = frame.scene,
        .flags = if (diffuse_on) frame.cloud_bench.options[2] else null,
        .graph = if (graph_on) frame.cloud_bench.graph else null,
        .octaves = if (diffuse_on and flags.octaves) frame.cloud_bench.octaves else null,
    };
    if (mode.approximation_key == null or !std.meta.eql(mode.approximation_key.?, approximation_key)) {
        accumulations.approximation_samples = 0;
        mode.approximation_key = approximation_key;
    }

    if (view != .approximation and view != .coverage) {
        bench_frame.cloud_bench.samples = .{ accumulations.reference_samples, accumulations.approximation_samples, 0, 0 };
        try mode.dispatch(mode.reference, command_list, shared, &bench_frame, pixel_groups);
        accumulations.reference_samples += 1;
    }
    if (view != .reference) {
        bench_frame.cloud_bench.samples = .{ accumulations.reference_samples, accumulations.approximation_samples, 0, 0 };
        try mode.dispatch(if (graph_on) mode.graph_march else mode.approximation, command_list, shared, &bench_frame, pixel_groups);
        accumulations.approximation_samples += 1;
    }
    bench_frame.cloud_bench.samples = .{ accumulations.reference_samples, accumulations.approximation_samples, 0, 0 };
    try mode.dispatch(.{ .mode_kernel = mode.kernel, .params = mode.resolve_params }, command_list, shared, &bench_frame, pixel_groups);
}

/// The sweeps a frame takes whose unknowns start from nothing, as when the cells have
/// just been built: what the most finely cut cells need to come within a hundredth of
/// converged (docs/research/20261121-sphere-graph-light.md).
const graph_cold_sweeps = 256;

/// One minus the mean cosine of the droplets' phase past the first scatter
/// (shaders/atmosphere/phase.slang's `cloud_phase_mean_cosine(true)`): the share of
/// the cloud's extinction that is its transport extinction.
fn transportShare() f64 {
    const diameter = 8.0;
    const g_hg = 0.91;
    const g = @exp(-2.20679 / (diameter + 3.91029) - 0.428934);
    const alpha = @exp(3.62489 - 8.29288 / (diameter + 5.52825));
    const draine = g * (1.0 + alpha * (3.0 + 2.0 * g * g) / 5.0) / (1.0 + alpha * (1.0 + 2.0 * g * g) / 3.0);
    const w_draine = @exp(-0.599085 / (diameter - 0.641583) - 0.665888);
    return 1.0 - (g_hg + w_draine * (draine - g_hg));
}

/// The sphere-graph light's solve for this frame: the cells anew where the spheres or
/// the cloud's extinction have changed, the sun's deposit and the sky's light for the
/// frame's sun, and the frame's sweeps from the unknowns the last frame left.
fn solveGraph(mode: *CloudBench, command_list: gpu.CommandList, shared: *const Renderer.Shared, frame: *const Renderer.Frame) gpu.Error!void {
    const graph = &mode.graph;
    var clusters: [volume_count]SphereGraph.Cluster = undefined;
    for (mode.volumes, clusters[0..mode.volumes.len]) |volume, *cluster| {
        cluster.* = .{
            .spheres = volume.spheres,
            .billows = if (volume.analytic) volume.billows[0..volume.billow_count] else null,
            .erosion = volume.erosion,
            .bands = volume.bands,
            .volume = volume.uniforms,
            .scale = volume.scale,
        };
    }
    const bench = &frame.cloud_bench;
    const transport = transportShare() * bench.medium[0] * bench.origin[3];
    const flags: uniforms.CloudBenchFlags = @bitCast(bench.options[2]);
    try graph.place(std.heap.page_allocator, mode.io.?, mode.device, clusters[0..mode.volumes.len], bench.graph[1], transport, @as(f32, @bitCast(bench.graph[2])), flags.graph_exchange_through, bench.graph[3] != 0);
    if (!graph.series_baked) {
        try mode.dispatch(mode.graph_series, command_list, shared, frame, mode.graph_series.mode_kernel.kernel.groupCount(.{ SphereGraph.series_size[0], SphereGraph.series_size[1], 1 }));
        graph.series_baked = true;
    }
    const counts = graph.shared.counts;
    try mode.dispatch(mode.graph_rates, command_list, shared, frame, mode.graph_rates.mode_kernel.kernel.groupCount(.{ counts[3], 1, 1 }));
    try mode.dispatch(mode.graph_deposits, command_list, shared, frame, mode.graph_deposits.mode_kernel.kernel.groupCount(.{ counts[1], 1, 1 }));
    const per_unknown = mode.graph_sweep.mode_kernel.kernel.groupCount(.{ counts[1] * SphereGraph.unknowns, 1, 1 });
    for (0..if (graph.cold) @max(bench.graph[0], graph_cold_sweeps) else bench.graph[0]) |_| {
        try mode.dispatch(mode.graph_sweep, command_list, shared, frame, per_unknown);
        graph.latest ^= 1;
    }
    graph.cold = false;
    try mode.dispatch(mode.graph_lists, command_list, shared, frame, mode.graph_lists.mode_kernel.kernel.groupCount(graph.shared.grid_cells[0..3].*));
    if (flags.graph_sun_map) {
        const key: SphereGraph.SunDepthsKey = .{
            .sun_direction = frame.uniforms.sun_direction,
            .turn = bench.turn,
            .origin = bench.origin,
            .extinction = bench.medium[0],
            .volume_count = bench.volume_count[0],
            .volumes = bench.volumes,
            .shared = graph.shared,
        };
        if (graph.sun_depths_key == null or !std.meta.eql(graph.sun_depths_key.?, key)) {
            try mode.dispatch(mode.graph_sun_depths, command_list, shared, frame, mode.graph_sun_depths.mode_kernel.kernel.groupCount(.{ counts[2], counts[2], 1 }));
            graph.sun_depths_key = key;
        }
    }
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
    kernel: BenchKernel,
    command_list: gpu.CommandList,
    shared: *const Renderer.Shared,
    frame: *const Renderer.Frame,
    groups: [3]u32,
) gpu.Error!void {
    const accumulations = &mode.accumulations.?;
    var buffer: [binding_count_max]gpu.CommandList.Binding = undefined;
    var bindings: std.ArrayList(gpu.CommandList.Binding) = .initBuffer(&buffer);
    inline for (comptime std.enums.values(Global)) |global| {
        if (kernel.params.get(global)) |param| {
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
                .graph => .{ .data = std.mem.asBytes(&mode.graph.shared) },
                .graph_spheres => .{ .buffer = mode.graph.spheres },
                .graph_clouds => .{ .buffer = mode.graph.clouds },
                .graph_cloud_spheres => .{ .buffer = mode.graph.cloud_spheres },
                .graph_cloud_cells => .{ .buffer = mode.graph.cloud_cells },
                .graph_cloud_lists => .{ .buffer = mode.graph.cloud_lists },
                .graph_noise => .{ .texture = mode.graph.noise },
                .graph_features => .{ .texture = mode.graph.features },
                .graph_erosion_coarse => .{ .texture = mode.graph.erosion[0] },
                .graph_erosion_detail => .{ .texture = mode.graph.erosion[1] },
                .graph_sphere_cells => .{ .buffer = mode.graph.sphere_cells },
                .graph_cells => .{ .buffer = mode.graph.cells },
                .graph_ranges => .{ .buffer = mode.graph.ranges },
                .graph_faces => .{ .buffer = mode.graph.faces },
                .graph_exchange => .{ .buffer = mode.graph.exchange },
                .graph_points => .{ .buffer = mode.graph.points },
                .graph_rates, .graph_rates_target => .{ .buffer = mode.graph.rates },
                .graph_deposits, .graph_deposits_target => .{ .buffer = mode.graph.deposits },
                .graph_solution => .{ .buffer = mode.graph.solution[mode.graph.latest] },
                .graph_solution_target => .{ .buffer = mode.graph.solution[mode.graph.latest ^ 1] },
                .graph_lists, .graph_lists_target => .{ .buffer = mode.graph.lists },
                .graph_sun_depths, .graph_sun_depths_target => .{ .texture = mode.graph.sun_depths },
                .graph_sun_table => .{ .texture = mode.graph.sun_tables[@intFromBool(mode.graph.exchange_through)] },
                .graph_series, .graph_series_target => .{ .texture = mode.graph.series },
            };
            bindings.appendAssumeCapacity(.{ .param = param, .resource = resource });
        }
    }
    try kernel.mode_kernel.dispatchGroups(command_list, shared, frame, bindings.items, groups);
}

fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    try kernel.checkLayout(uniforms.CloudBenchUniforms, "bench");
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    return params;
}

/// A 3D texture of `format` holding `bytes`, its texels x fastest, for `usage`.
pub fn uploadTexels(device: gpu.Device, size: [3]u32, format: gpu.Texture.Format, bytes: []const u8, usage: gpu.Texture.Usage, label: [*:0]const u8) gpu.Error!gpu.Texture {
    assert(bytes.len == @as(u64, size[0]) * size[1] * size[2] * format.texelSize());
    var texture_usage = usage;
    texture_usage.copy_destination = true;
    const texture: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = format,
        .width = size[0],
        .height = size[1],
        .depth_or_layers = size[2],
        .usage = texture_usage,
        .label = label,
    });
    errdefer texture.deinit();
    const row_pitch = @as(u64, size[0]) * format.texelSize();
    const slice_size = row_pitch * size[1];
    // Slabs bound the staging memory of one upload.
    const slab_slices = @max(1, upload_slab_bytes / slice_size);
    var z: u32 = 0;
    while (z < size[2]) {
        const depth: u32 = @intCast(@min(slab_slices, size[2] - z));
        const start = slice_size * z;
        try texture.upload(device, .{ .x = 0, .y = 0, .z = z, .width = size[0], .height = size[1], .depth = depth }, bytes[start..][0 .. slice_size * depth], row_pitch);
        z += depth;
    }
    return texture;
}

const upload_slab_bytes = 64 << 20;

/// The walks' levels, of majorant cells 1, 2 and 4 times the volume's per axis.
const walk_levels = 3;

/// A volume's majorants at a walk level, on the host until the bench packs them.
const CellGrid = struct {
    cells: [3]u32,
    values: []f16,

    /// Of cells `factor` times as large per axis as `majorant`'s.
    fn initMajorants(gpa: std.mem.Allocator, cells: [3]u32, majorant: []const f16, factor: u32) std.mem.Allocator.Error!CellGrid {
        const coarse_cells = coarserCells(cells, factor);
        const values = try gpa.alloc(f16, @as(usize, coarse_cells[0]) * coarse_cells[1] * coarse_cells[2]);
        coarserMajorants(cells, majorant, factor, coarse_cells, values);
        return .{ .cells = coarse_cells, .values = values };
    }
};

pub fn coarserCells(cells: [3]u32, factor: u32) [3]u32 {
    var coarse_cells: [3]u32 = undefined;
    for (&coarse_cells, cells) |*coarse, fine| coarse.* = std.math.divCeil(u32, fine, factor) catch unreachable;
    return coarse_cells;
}

/// Stacks `grids` along z in one texture as wide and high as the largest, so that a
/// read loads a value at its cell plus the grid's first z; `firsts` receives each
/// grid's.
fn uploadGrids(gpa: std.mem.Allocator, device: gpu.Device, grids: []const CellGrid, firsts: []u32, label: [*:0]const u8) (gpu.Error || std.mem.Allocator.Error)!gpu.Texture {
    var size: [3]u32 = .{ 0, 0, 0 };
    for (grids, firsts) |grid, *first| {
        size[0] = @max(size[0], grid.cells[0]);
        size[1] = @max(size[1], grid.cells[1]);
        first.* = size[2];
        size[2] += grid.cells[2];
    }
    const values = try gpa.alloc(f16, @as(usize, size[0]) * size[1] * size[2]);
    defer gpa.free(values);
    @memset(values, 0);
    for (grids, firsts) |grid, first| {
        // The GPU fills a grid the host holds no values of.
        if (grid.values.len == 0) continue;
        for (0..grid.cells[2]) |z| for (0..grid.cells[1]) |y| {
            const row = grid.values[(z * grid.cells[1] + y) * grid.cells[0] ..][0..grid.cells[0]];
            @memcpy(values[((first + z) * size[1] + y) * size[0] ..][0..grid.cells[0]], row);
        };
    }
    return uploadTexels(device, size, .r16_float, std.mem.sliceAsBytes(values), .{ .shader_resource = true, .unordered_access = true }, label);
}

/// Each of `coarse`, a cell `factor` times as large per axis, bounds the cells of
/// `majorant` it covers.
fn coarserMajorants(cells: [3]u32, majorant: []const f16, factor: u32, coarse_cells: [3]u32, coarse: []f16) void {
    @memset(coarse, 0);
    for (0..cells[2]) |z| for (0..cells[1]) |y| for (0..cells[0]) |x| {
        const bound = &coarse[x / factor + coarse_cells[0] * (y / factor + coarse_cells[1] * (z / factor))];
        bound.* = @max(bound.*, majorant[x + cells[0] * (y + cells[1] * z)]);
    };
}

test "coarserMajorants bounds the cells each covers, past the grid's end too" {
    var coarse: [2]f16 = undefined;
    coarserMajorants(.{ 3, 1, 1 }, &.{ 0.25, 0.5, 0.75 }, 2, .{ 2, 1, 1 }, &coarse);
    try std.testing.expectEqualSlices(f16, &.{ 0.5, 0.75 }, &coarse);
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
