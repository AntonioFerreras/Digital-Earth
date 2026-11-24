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
//! clouds' spheres, measured as they move (shaders/modes/cloud_cells.slang) and swept
//! each frame on from where the last left its unknowns
//! (shaders/modes/cloud_bench_spheres.slang), read by the spheres that the cascades
//! about the camera list per brick (clouds/Cascades.zig); or from the octaves, which
//! bake and solve nothing.

const std = @import("std");
const gpu = @import("../gpu.zig");
const ProceduralCloud = @import("../assets/ProceduralCloud.zig");
const DensityAtlas = @import("DensityAtlas.zig");
const uniforms = @import("uniforms.zig");
const scene = @import("scene.zig");
const ModeKernel = @import("ModeKernel.zig");
const MultipleScatteringLut = @import("MultipleScatteringLut.zig");
const SphereGraph = @import("SphereGraph.zig");
const Cascades = @import("clouds/Cascades.zig");
const CloudShape = @import("CloudShape.zig");
const BlueNoise = @import("BlueNoise.zig");
const GpuLaps = @import("GpuLaps.zig");
const Renderer = @import("Renderer.zig");

const CloudBench = @This();

const volume_count = scene.CloudBench.volume_count;

/// `resolve_main`, which writes the frame.
kernel: ModeKernel,
resolve_params: Params,
resolve_cascade_params: CascadeParams,
reference: BenchKernel,
approximation: BenchKernel,
preview: BenchKernel,
sky_bake: BenchKernel,
sky_view_bake: BenchKernel,
sky_scatters_bake: BenchKernel,
sun_bake: BenchKernel,
/// The sphere-graph light's kernels: those that measure its cells, in `cell_steps`'
/// order, those of a frame's solve in the order it runs them, and the march that reads
/// it.
cell_kernels: [cell_steps.len]BenchKernel,
graph_chords: BenchKernel,
graph_deposits: BenchKernel,
graph_sweep: BenchKernel,
graph_series: BenchKernel,
graph_march: BenchKernel,
graph: SphereGraph,
/// The cascades the march finds a point's spheres by, and the kernels that list them,
/// in `list_steps`' order.
cascades: Cascades,
list_kernels: [list_steps.len]BenchKernel,
/// What the sphere-graph light's deposits were last gathered for, and the frames its
/// sweeps still run for.
graph_solved: ?SolveKey,
graph_settling: u32,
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
    graph_sphere_cells,
    graph_sphere_cells_target,
    graph_cells,
    graph_cells_target,
    graph_ranges,
    graph_ranges_target,
    graph_faces,
    graph_faces_target,
    graph_exchange,
    graph_exchange_target,
    graph_neighbours,
    graph_neighbours_target,
    graph_counters,
    graph_counters_target,
    graph_arguments,
    graph_blocks,
    graph_sums,
    graph_solves,
    graph_couplings,
    graph_exchanged,
    graph_chords,
    graph_chords_target,
    graph_deposits,
    graph_deposits_target,
    graph_solution,
    graph_solution_target,
    graph_sun_table,
    graph_series,
    graph_series_target,
};
const Params = std.EnumArray(Global, ?gpu.Kernel.Param);
const CascadeParams = std.EnumArray(Cascades.Global, ?gpu.Kernel.Param);
const binding_count_max = std.enums.values(Global).len + std.enums.values(Cascades.Global).len;

/// A build of the sphere-graph light's cells: shaders/modes/cloud_cells.slang's entries
/// in the order they run, each one thread or a thread to a sphere or to a cell.
const cell_steps = [_]struct { entry: [*:0]const u8, over: enum { once, spheres, cells }, lap: []const u8 }{
    .{ .entry = "place_cells", .over = .once, .lap = "cells: sites" },
    .{ .entry = "list_neighbours", .over = .spheres, .lap = "cells: neighbours" },
    .{ .entry = "measure_volumes", .over = .cells, .lap = "cells: volumes" },
    .{ .entry = "measure_faces", .over = .cells, .lap = "cells: faces" },
    .{ .entry = "measure_fans", .over = .cells, .lap = "cells: fans" },
    .{ .entry = "solve_cells", .over = .cells, .lap = "cells: inverses" },
    .{ .entry = "fold_faces", .over = .cells, .lap = "cells: fold faces" },
    .{ .entry = "fold_exchanges", .over = .cells, .lap = "cells: fold exchanges" },
};

/// A build of a cascade's sphere lists: shaders/modes/cloud_cascades.slang's entries in
/// the order they run, each a thread to a brick of the cascade or to a sphere.
const list_steps = [_]struct { entry: [*:0]const u8, over: enum { bricks, spheres } }{
    .{ .entry = "clear_bricks", .over = .bricks },
    .{ .entry = "near_spheres", .over = .spheres },
    .{ .entry = "count_spheres", .over = .spheres },
    .{ .entry = "claim_lists", .over = .bricks },
    .{ .entry = "fill_lists", .over = .spheres },
    .{ .entry = "sort_lists", .over = .bricks },
};

/// The cascades of sphere lists: bricks of 32 m, 128 an axis, so that the first reaches
/// 2 km from the camera and the seventh 131 km.
const cascade_settings: Cascades.Settings = .{ .bricks = 128, .count = 7, .edge = 3.2, .list_capacity = 1 << 21 };

const BenchKernel = struct {
    mode_kernel: ModeKernel,
    params: Params,
    cascade_params: CascadeParams,

    fn init(device: gpu.Device, module: [*:0]const u8, entry: [*:0]const u8, generic_args: []const [*:0]const u8) gpu.Kernel.LayoutError!BenchKernel {
        const mode_kernel: ModeKernel = try .init(device, module, entry, generic_args);
        errdefer mode_kernel.deinit();
        return .{ .mode_kernel = mode_kernel, .params = try findParams(mode_kernel.kernel), .cascade_params = try findCascadeParams(mode_kernel.kernel) };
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
    const graph_chords: BenchKernel = try .init(device, "modes/cloud_bench_spheres", "measure_chords", &.{});
    errdefer graph_chords.mode_kernel.deinit();
    const graph_deposits: BenchKernel = try .init(device, "modes/cloud_bench_spheres", "gather_deposits", &.{});
    errdefer graph_deposits.mode_kernel.deinit();
    const graph_sweep: BenchKernel = try .init(device, "modes/cloud_bench_spheres", "sweep", &.{});
    errdefer graph_sweep.mode_kernel.deinit();
    const graph_series: BenchKernel = try .init(device, "modes/cloud_bench_spheres", "bake_series", &.{});
    errdefer graph_series.mode_kernel.deinit();
    const graph_march: BenchKernel = try .init(device, "modes/cloud_bench", "sphere_graph_main", &.{});
    errdefer graph_march.mode_kernel.deinit();
    var cell_kernels: [cell_steps.len]BenchKernel = undefined;
    var measured: usize = 0;
    errdefer for (cell_kernels[0..measured]) |cell_kernel| cell_kernel.mode_kernel.deinit();
    for (&cell_kernels, cell_steps) |*cell_kernel, step| {
        cell_kernel.* = try .init(device, "modes/cloud_cells", step.entry, &.{});
        measured += 1;
    }
    var graph: SphereGraph = try .init(device);
    errdefer graph.deinit();
    const cascades: Cascades = try .init(device, cascade_settings);
    errdefer cascades.deinit();
    var list_kernels: [list_steps.len]BenchKernel = undefined;
    var listed: usize = 0;
    errdefer for (list_kernels[0..listed]) |list_kernel| list_kernel.mode_kernel.deinit();
    for (&list_kernels, list_steps) |*list_kernel, step| {
        list_kernel.* = try .init(device, "modes/cloud_cascades", step.entry, &.{});
        listed += 1;
    }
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
        .resolve_params = try findParams(kernel.kernel),
        .resolve_cascade_params = try findCascadeParams(kernel.kernel),
        .reference = reference,
        .approximation = approximation,
        .preview = preview,
        .sky_bake = sky_bake,
        .sky_view_bake = sky_view_bake,
        .sky_scatters_bake = sky_scatters_bake,
        .sun_bake = sun_bake,
        .cell_kernels = cell_kernels,
        .graph_chords = graph_chords,
        .graph_deposits = graph_deposits,
        .graph_sweep = graph_sweep,
        .graph_series = graph_series,
        .graph_march = graph_march,
        .graph = graph,
        .cascades = cascades,
        .list_kernels = list_kernels,
        .graph_solved = null,
        .graph_settling = 0,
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
    for (mode.list_kernels) |list_kernel| list_kernel.mode_kernel.deinit();
    for (mode.cell_kernels) |cell_kernel| cell_kernel.mode_kernel.deinit();
    mode.cascades.deinit();
    mode.graph.deinit();
    inline for (.{ "graph_march", "graph_series", "graph_sweep", "graph_deposits", "graph_chords" }) |name| @field(mode, name).mode_kernel.deinit();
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
        const sky_groups = mode.sky_bake.mode_kernel.kernel.groupCount(.{ sky_size[0], sky_size[1], 1 });
        try mode.dispatch(mode.sky_bake, command_list, shared, &bench_frame, sky_groups);
        try mode.dispatch(mode.sun_bake, command_list, shared, &bench_frame, .{ 1, 1, 1 });
        mode.light_key = light_key;
        try laps.end(command_list, "sky light");
    }
    const key: Key = .init(&bench_frame);
    if (mode.reference_key == null or !std.meta.eql(mode.reference_key.?, key)) {
        const view_groups = mode.sky_view_bake.mode_kernel.kernel.groupCount(.{ accumulations.sky_view.desc.width, accumulations.sky_view.desc.height, 1 });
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
    const graph_on = diffuse_on and flags.sphere_graph and mode.volumes.len > 0;
    if (graph_on) try mode.solveGraph(command_list, shared, &bench_frame, light_key);
    if (graph_on and flags.graph_sky_scatters and !flags.graph_closure and (mode.sky_scatters_key == null or !std.meta.eql(mode.sky_scatters_key.?, light_key))) {
        var scatter_frame = bench_frame;
        const sky_groups = mode.sky_scatters_bake.mode_kernel.kernel.groupCount(.{ sky_size[0], sky_size[1], 1 });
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
        .octaves = if (diffuse_on and flags.octaves) frame.cloud_bench.octaves else null,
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
        try mode.dispatch(if (graph_on) mode.graph_march else mode.approximation, command_list, shared, &bench_frame, pixel_groups);
        try laps.end(command_list, "march");
        accumulations.approximation_samples += 1;
    }
    bench_frame.cloud_bench.samples = .{ accumulations.reference_samples, accumulations.approximation_samples, 0, 0 };
    try mode.dispatch(.{ .mode_kernel = mode.kernel, .params = mode.resolve_params, .cascade_params = mode.resolve_cascade_params }, command_list, shared, &bench_frame, pixel_groups);
    try laps.end(command_list, "resolve");
}

/// What a frame's deposits are made of: the light, which of the sun and the sky are on,
/// the sun's lines a sphere, and the cells, by the count of their builds.
const SolveKey = struct { light: LightKey, sun: bool, sky: bool, lines: u32, cells: u64 };

/// The frames that sweep once the deposits have changed: two frames' sweeps bring the
/// unknowns of another sun within a thousandth of converged
/// (docs/research/20261124-sphere-light-scaling.md), and with no change none are due.
const graph_settle_frames = 2;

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
fn solveGraph(mode: *CloudBench, command_list: gpu.CommandList, shared: *const Renderer.Shared, frame: *const Renderer.Frame, light_key: LightKey) gpu.Error!void {
    const graph = &mode.graph;
    var clusters: [volume_count]SphereGraph.Cluster = undefined;
    for (mode.volumes, clusters[0..mode.volumes.len]) |volume, *cluster| {
        cluster.* = .{ .spheres = volume.spheres, .volume = volume.uniforms, .scale = volume.scale };
    }
    const bench = &frame.cloud_bench;
    const transport: f32 = @floatCast(transportShare() * bench.medium[0] * bench.origin[3]);
    const flags: uniforms.CloudBenchFlags = @bitCast(bench.options[2]);
    const laps = &mode.laps;
    mode.cascades.follow(toBench(bench, frame.uniforms.camera_position));
    var reach: f32 = 0;
    for (mode.volumes) |volume| reach = @max(reach, volume.scale * ProceduralCloud.margin * ProceduralCloud.unit);
    mode.cascades.uniforms.edge[1] = reach;
    var source: Cascades.ListKey.Source = .{ .spheres = graph.generation, .measured = true, .transport = transport, .blend_across = flags.graph_blend_across };
    if (try graph.place(mode.device, clusters[0..mode.volumes.len], transport, @bitCast(bench.graph[2]), flags.graph_exchange_through)) {
        mode.cascades.uniforms.bounds_low[0..3].* = graph.bounds[0];
        mode.cascades.uniforms.bounds_high[0..3].* = graph.bounds[1];
        // The cells' kernels find a sphere's neighbours by the lists.
        source.measured = false;
        try mode.listSpheres(command_list, shared, frame, source);
        for (mode.cell_kernels, cell_steps) |cell_kernel, step| {
            switch (step.over) {
                .once => try mode.dispatch(cell_kernel, command_list, shared, frame, .{ 1, 1, 1 }),
                .spheres => try mode.dispatch(cell_kernel, command_list, shared, frame, cell_kernel.mode_kernel.kernel.groupCount(.{ graph.shared.counts[0], 1, 1 })),
                .cells => try mode.dispatchIndirect(cell_kernel, command_list, shared, frame, SphereGraph.cell_arguments),
            }
            try laps.end(command_list, step.lap);
        }
        graph.cellsBuilt();
        source = .{ .spheres = graph.generation, .measured = true, .transport = transport, .blend_across = flags.graph_blend_across };
    }
    try mode.listSpheres(command_list, shared, frame, source);
    if (!graph.series_baked) {
        try mode.dispatch(mode.graph_series, command_list, shared, frame, mode.graph_series.mode_kernel.kernel.groupCount(.{ SphereGraph.series_size[0], SphereGraph.series_size[1], 1 }));
        graph.series_baked = true;
        try laps.end(command_list, "light: series");
    }
    const solve_key: SolveKey = .{ .light = light_key, .sun = flags.sun, .sky = flags.sky, .lines = bench.graph[1], .cells = graph.generation };
    if (mode.graph_solved == null or !std.meta.eql(mode.graph_solved.?, solve_key)) {
        const counts = graph.shared.counts;
        try mode.dispatch(mode.graph_chords, command_list, shared, frame, mode.graph_chords.mode_kernel.kernel.groupCount(.{ counts[0] * bench.graph[1], 1, 1 }));
        try laps.end(command_list, "light: sun chords");
        try mode.dispatchIndirect(mode.graph_deposits, command_list, shared, frame, SphereGraph.cell_arguments);
        try laps.end(command_list, "light: deposits");
        mode.graph_solved = solve_key;
        mode.graph_settling = graph_settle_frames;
    }
    if (mode.graph_settling == 0) return;
    for (0..if (graph.cold) @max(bench.graph[0], graph_cold_sweeps) else bench.graph[0]) |_| {
        try mode.dispatchIndirect(mode.graph_sweep, command_list, shared, frame, SphereGraph.row_arguments);
        graph.latest ^= 1;
    }
    graph.cold = false;
    mode.graph_settling -= 1;
    try laps.end(command_list, "light: sweeps");
}

/// Builds the sphere lists of every cascade whose own were built of something else than
/// it holds now and `source`.
fn listSpheres(mode: *CloudBench, command_list: gpu.CommandList, shared: *const Renderer.Shared, frame: *const Renderer.Frame, source: Cascades.ListKey.Source) gpu.Error!void {
    const cascades = &mode.cascades;
    const bricks = cascades.uniforms.size[0];
    for (0..cascades.count()) |cascade| {
        const list_key = cascades.listKey(@intCast(cascade), cascades.uniforms.edge[1], source);
        if (cascades.built[cascade]) |built| {
            if (std.meta.eql(built, list_key)) continue;
        }
        cascades.building = .{ @intCast(cascade), @intFromBool(source.measured), 0, 0 };
        for (mode.list_kernels, list_steps) |list_kernel, step| {
            try mode.dispatch(list_kernel, command_list, shared, frame, list_kernel.mode_kernel.kernel.groupCount(switch (step.over) {
                .bricks => .{ bricks, bricks, bricks },
                .spheres => .{ mode.graph.shared.counts[0], 1, 1 },
            }));
        }
        cascades.built[cascade] = list_key;
        try mode.laps.end(command_list, "light: sphere lists");
    }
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
    kernel: BenchKernel,
    command_list: gpu.CommandList,
    shared: *const Renderer.Shared,
    frame: *const Renderer.Frame,
    groups: [3]u32,
) gpu.Error!void {
    var buffer: [binding_count_max]gpu.CommandList.Binding = undefined;
    try kernel.mode_kernel.dispatchGroups(command_list, shared, frame, mode.bind(kernel, frame, &buffer), groups);
}

/// `dispatch` over the group counts the sphere-graph light's `arguments` hold at
/// `offset` once the list's work so far has run.
fn dispatchIndirect(
    mode: *const CloudBench,
    kernel: BenchKernel,
    command_list: gpu.CommandList,
    shared: *const Renderer.Shared,
    frame: *const Renderer.Frame,
    offset: u64,
) gpu.Error!void {
    var buffer: [binding_count_max]gpu.CommandList.Binding = undefined;
    try kernel.mode_kernel.dispatchIndirect(command_list, shared, frame, mode.bind(kernel, frame, &buffer), mode.graph.arguments, offset);
}

/// The bench's globals that `kernel` declares, bound, in `buffer`.
fn bind(mode: *const CloudBench, kernel: BenchKernel, frame: *const Renderer.Frame, buffer: *[binding_count_max]gpu.CommandList.Binding) []const gpu.CommandList.Binding {
    const accumulations = &mode.accumulations.?;
    var bindings: std.ArrayList(gpu.CommandList.Binding) = .initBuffer(buffer);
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
                .graph_sphere_cells, .graph_sphere_cells_target => .{ .buffer = mode.graph.sphere_cells },
                .graph_cells, .graph_cells_target => .{ .buffer = mode.graph.cells },
                .graph_ranges, .graph_ranges_target => .{ .buffer = mode.graph.ranges },
                .graph_faces, .graph_faces_target => .{ .buffer = mode.graph.faces },
                .graph_exchange, .graph_exchange_target => .{ .buffer = mode.graph.exchange },
                .graph_neighbours, .graph_neighbours_target => .{ .buffer = mode.graph.neighbours },
                .graph_counters, .graph_counters_target => .{ .buffer = mode.graph.counters },
                .graph_arguments => .{ .buffer = mode.graph.arguments },
                .graph_blocks => .{ .buffer = mode.graph.blocks },
                .graph_sums => .{ .buffer = mode.graph.sums },
                .graph_solves => .{ .buffer = mode.graph.solves },
                .graph_couplings => .{ .buffer = mode.graph.couplings },
                .graph_exchanged => .{ .buffer = mode.graph.exchanged },
                .graph_chords, .graph_chords_target => .{ .buffer = mode.graph.chords },
                .graph_deposits, .graph_deposits_target => .{ .buffer = mode.graph.deposits },
                .graph_solution => .{ .buffer = mode.graph.solution[mode.graph.latest] },
                .graph_solution_target => .{ .buffer = mode.graph.solution[mode.graph.latest ^ 1] },
                .graph_sun_table => .{ .texture = mode.graph.sun_tables[@intFromBool(mode.graph.built.?.exchange_through)] },
                .graph_series, .graph_series_target => .{ .texture = mode.graph.series },
            };
            bindings.appendAssumeCapacity(.{ .param = param, .resource = resource });
        }
    }
    inline for (comptime std.enums.values(Cascades.Global)) |global| {
        if (kernel.cascade_params.get(global)) |param| bindings.appendAssumeCapacity(.{ .param = param, .resource = mode.cascades.resource(global) });
    }
    return bindings.items;
}

fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    try kernel.checkLayout(uniforms.CloudBenchUniforms, "bench");
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    return params;
}

fn findCascadeParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!CascadeParams {
    var params: CascadeParams = undefined;
    inline for (comptime std.enums.values(Cascades.Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    if (params.get(.cascades) != null) try kernel.checkLayout(Cascades.Uniforms, "cascades");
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
