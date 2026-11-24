//! The `cloud_bench` render mode (shaders/modes/cloud_bench.slang): the cloud volumes
//! that `Renderer.Shared.cloud_volumes` names, placed as the frame's `cloud_volumes`
//! says, path-traced together as the reference and marched with the transfer probes
//! over every volume as the approximation, each into an accumulation of its own, then
//! resolved into the frame as `Renderer.Frame.cloud_bench`'s view asks. Each
//! accumulation restarts only when its own inputs change, so the reference keeps
//! converging while the approximation's settings are tuned, and only what the view
//! shows is rendered. The light, the sky's radiance and the sun's irradiance at the
//! clouds (shaders/modes/cloud_bench_sky.slang), is rebaked whenever the sun or the
//! atmosphere changes, and the background, the sky through the camera at a quarter of
//! the frame, whenever the reference restarts. The volumes' density, majorants and the
//! sun's reach lie in 3D textures they share. The transfer probes
//! (shaders/modes/cloud_bench_probes.slang) lie over every volume, in the first one's
//! frame (ProbeLayout.zig), which the bench frame turns with, so that turning or moving
//! the volumes together keeps them: they bake and fit a few rounds per frame while the
//! approximation reads them, up to the bench's walk limit, restart only when their
//! medium, their layout, or where the volumes lie from the first changes, and are
//! relit when the light does. Their sums resume from ProbeCache's for the same
//! settings, and are stored there, read back from the GPU, when the bake stops, its
//! settings change, or the bench closes. The MRPNN light (shaders/clouds/mrpnn.slang)
//! stands in for the probes when asked, with nothing baked for any cloud: a network for
//! the sun's light whose weights the build embeds (stencil_network.zig), which reads a
//! stencil of the density's levels about each point and the sun's depths over them,
//! baked as the sun or the volumes change (shaders/modes/cloud_bench_mrpnn.slang), and
//! one for the sky's light that reads the same stencil's density (sky_network.zig).
//! The sphere-graph light (shaders/clouds/sphere_graph.slang, SphereGraph.zig) takes
//! the approximation's place where every volume is a procedural cloud: a solve over
//! the cells of the clouds' spheres, which the host measures as they move
//! (SphereCells.zig) and each frame sweeps on from where the last left its unknowns
//! (shaders/modes/cloud_bench_spheres.slang).

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../gpu.zig");
const CloudVolume = @import("../assets/CloudVolume.zig");
const ProceduralCloud = @import("../assets/ProceduralCloud.zig");
const BillowTables = @import("../assets/BillowTables.zig");
const ErosionTables = @import("../assets/ErosionTables.zig");
const DensityAtlas = @import("DensityAtlas.zig");
const LayoutDepths = @import("LayoutDepths.zig");
const uniforms = @import("uniforms.zig");
const scene = @import("scene.zig");
const ModeKernel = @import("ModeKernel.zig");
const MultipleScatteringLut = @import("MultipleScatteringLut.zig");
const ProbeCache = @import("ProbeCache.zig");
const ProbeLayout = @import("ProbeLayout.zig");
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
probe_bake: BenchKernel,
photon_clear: BenchKernel,
photon_trace: BenchKernel,
photon_counter_reset: BenchKernel,
sky_transfer_bake: BenchKernel,
/// The photons `trace_photons` has handed out in its dispatch.
photon_counter: gpu.Buffer,
sun_range_reset: BenchKernel,
probe_range: BenchKernel,
/// `range_probes`' least and greatest of each quantised coefficient.
sun_ranges: gpu.Buffer,
probe_fit: BenchKernel,
probe_lighting: BenchKernel,
probe_fill: BenchKernel,
sun_least_bake: BenchKernel,
sun_reach_bake: BenchKernel,
sun_depths_bake: BenchKernel,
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
/// What the probes' globals bind while there are none.
placeholders: Placeholders,
/// The named volumes, in the order of their slots.
volumes: []Volume,
/// Those of them that ProceduralCloud made, as ProbeCache keys them.
procedural: []ProbeCache.Procedural,
field: Field,
/// Where the walks may skip the sun: per cell of each volume, the least optical depth
/// through every volume towards any sun bin, and then over the cell's neighbours, the
/// volumes stacked along z where each one's `firsts[3]` places it; as of
/// `sun_reach_key`.
sun_least: gpu.Texture,
sun_reach: gpu.Texture,
sun_reach_key: ?SunReachKey,
/// Every volume's density.
density: DensityAtlas,
/// Every volume's majorant grids at walk levels 0, 1 and 2, stacked along z where
/// each volume's `majorant_firsts` places them.
majorants: gpu.Texture,
/// Every volume's density levels, its means over cells of 2^level voxels for levels
/// `density_lod_first` on, one after another along z from its `lods[0]`.
density_lods: gpu.Texture,
/// The MRPNN light's networks' weights, the sun's (src/render/stencil_network.zig) and
/// the sky's (src/render/sky_network.zig), and the sun's optical depths over every
/// volume's density levels that the sun's reads, laid out as `density_lods`, as of
/// `sun_depths_key`.
stencil_network: gpu.Buffer,
sky_network: gpu.Buffer,
sun_depths: gpu.Texture,
sun_depths_key: ?SunDepthsKey,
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
/// ProbeCache's data root, where the volumes' files lie, and the device to read the
/// sums back from when the bench closes; null without a volume.
data: ?struct { io: std.Io, dir: std.Io.Dir },
/// Owned by the renderer.
probe_field: Renderer.ProbeField,
device: gpu.Device,
reference_key: ?Key,
/// The approximation also restarts with the scene's model constants, with how it reads
/// the diffuse light, each time the probes double their walks, so that their first
/// noisy estimates do not linger in its mean, and with the sphere-graph light's
/// settings.
approximation_key: ?struct {
    key: Key,
    scene: uniforms.SceneUniforms,
    /// The bench's, or null where the approximation reads no diffuse light.
    flags: ?u32,
    probes: ?struct { layout: LayoutKey, doublings: u32 },
    graph: ?[4]u32,
    octaves: ?[4]f32,
},

/// The probes over the volumes, and how far their bake has come.
const Field = struct {
    /// Null until the first frame lays them out.
    probes: ?Probes = null,
    /// A layout asked for, built once asked for `layout_settle_frames` frames running,
    /// so that dragging a slider builds none of the layouts it passes.
    layout_request: ?struct { key: LayoutKey, frames: u32 } = null,
    /// What the walks were baked for, with `Probes.others`, how many each probe has,
    /// and how many of them ProbeCache holds.
    probe_key: ?ProbeKey = null,
    walks: u32 = 0,
    cached_walks: u32 = 0,
    /// Where the bake stops, or zero while the probes are off.
    walk_limit: u32 = 0,
    /// What the probes were last fitted and lit for.
    fit_key: ?ProbeFitKey = null,
    light_key: ?ProbeLightKey = null,
};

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
    bench_photon_counter,
    bench_probe_sun_ranges,
    bench_density,
    bench_majorants,
    bench_sun_least,
    bench_sun_reach,
    blue_noise,
    multiple_scattering_lut,
    cloud_shadow_map,
    bench_probe_blocks,
    bench_probe_pages,
    bench_probe_light,
    bench_probe_positions,
    bench_probe_corners,
    bench_probe_transfer,
    bench_probe_sun_bins,
    bench_probe_sun_bins_raw,
    bench_probe_volumes,
    bench_probe_sun,
    bench_probe_sky,
    bench_probe_light_values,
    bench_probe_light_target,
    bench_density_lods,
    bench_stencil_network,
    bench_sky_network,
    bench_sun_depths,
    bench_sun_depths_target,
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
/// The first volume's grid, scaled as placed, and where the others lie in its frame, as
/// ProbeCache keys them.
const Arrangement = struct { first: [4]f32, others: [volume_count - 1]ProbeCache.Other };
/// What a layout is built for: zero budget and ratio for the dense grid.
const LayoutKey = struct { adaptive: bool, budget: u32, depth_ratio: f32, arrangement: Arrangement };
const SunReachKey = struct { extinction: f32, arrangement: Arrangement, caps: [volume_count]f32 };
const SunDepthsKey = struct { sun_direction: [4]f32, turn: [4]f32, extinction: f32, arrangement: Arrangement };
const ProbeFitKey = struct { probe: ProbeKey, walks: u32, sun_order3: bool, sun_linear: bool };
const ProbeLightKey = struct { probe: ProbeKey, walks: u32, light: LightKey, flags: u32 };

/// What the walks' sums depend on: ProbeCache's key, and per volume the most density it
/// holds where that clips its own, zero where not.
const ProbeKey = struct {
    cache: ProbeCache.Key,
    caps: [volume_count]f32,

    /// `caps` as ProbeCache takes them, of `count` volumes.
    fn clipping(key: *const ProbeKey, count: usize) []const f32 {
        for (key.caps[0..count]) |cap| {
            if (cap != 0) return key.caps[0..count];
        }
        return &.{};
    }
};

/// What an accumulation's image depends on: the camera, the sun, the atmosphere, and
/// the bench but for its view, its probes, and its sample counts.
const Key = struct {
    frame: uniforms.FrameUniforms,
    media: [4]f32,
    bench: uniforms.CloudBenchUniforms,

    fn init(frame: *const Renderer.Frame) Key {
        var key: Key = .{ .frame = frame.uniforms, .media = frame.scene.media, .bench = frame.cloud_bench };
        key.frame.frame[0] = 0;
        key.bench.options[0] = 0;
        key.bench.options[3] = 0;
        var flags: uniforms.CloudBenchFlags = @bitCast(key.bench.options[2]);
        flags.probe_gather = false;
        flags.forward_peak = false;
        flags.p1_closure = false;
        flags.ratio_tracking = false;
        flags.adaptive_probes = false;
        flags.photons = false;
        flags.leaf_lengths = false;
        flags.sun_order3 = false;
        flags.mrpnn = false;
        flags.sphere_graph = false;
        flags.graph_closure = false;
        flags.octaves = false;
        flags.graph_sky_scatters = false;
        flags.graph_blend_across = false;
        flags.graph_sun_map = false;
        flags.graph_exchange_through = false;
        key.bench.options[2] = @bitCast(flags);
        key.bench.probes = @splat(0);
        key.bench.graph = @splat(0);
        key.bench.octaves = @splat(0);
        key.bench.probe_origin = @splat(0);
        key.bench.probe_spacing = @splat(0);
        key.bench.probe_cells = @splat(0);
        key.bench.probe_counts = @splat(0);
        for (&key.bench.volumes) |*volume| volume.photons = @splat(0);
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
/// SH2_COUNT there.
pub const sky_harmonics_order2 = 9;
/// The texels `sun` holds past the sky's harmonics: those of the sky's to order 2 in the
/// sun's frame, then three times as many of its light's flux (BENCH_SKY_DIRECT_FLUX in
/// shaders/clouds/bench_volume.slang).
const sun_frame_texels = 4 * sky_harmonics_order2;
const sun_texels = 1 + sh_count + sun_frame_texels;
/// Probes per axis of the dense layout.
const dense_resolution = 64;
/// The colour channels, each a third of `Probes.atlas` along z.
const channel_count = 3;
/// Leaves per row and per layer of `Probes.atlas`, of two texels per axis each.
const atlas_leaves_across = 64;
const layout_settle_frames = 10;
/// While the probes bake, their fit and light follow the walks only every this many
/// frames, as each costs about a frame's rounds.
const refit_frames = 4;
/// SUN_DEPTH_STRIDE in shaders/modes/cloud_bench_probes.slang.
const sun_depth_stride = 8;
const stencil_network_weights = @import("stencil_network.zig").weights;
const sky_network_weights = @import("sky_network.zig").weights;

comptime {
    // STENCIL_NETWORK_VECTORS and SKY_NETWORK_VECTORS in shaders/clouds/mrpnn.slang,
    // four weights each.
    assert(stencil_network_weights.len == 4 * 6537);
    assert(sky_network_weights.len == 4 * 5076);
}
/// SUN_BIN_COUNT in shaders/modes/cloud_bench_probes.slang; each bin sums four floats.
const sun_bin_count = 64;
/// SunTransfer in shaders/modes/cloud_bench_probes.slang: a float, then SUN_QUANTIZED
/// bytes of coefficients packed into uints.
const sun_quantized = 35 + 3 * 4;
const sun_transfer_bytes = @sizeOf(f32) + (sun_quantized + 3) / 4 * @sizeOf(u32);
/// SkyTransfer there: a float, then the other 4 SH3_COUNT - 1 values as bytes.
const sky_transfer_bytes = @sizeOf(f32) + (4 * sh_count - 1 + 3) / 4 * @sizeOf(u32);
/// NO_LEAF in shaders/modes/cloud_bench.slang.
const no_leaf: u32 = 0xffffffff;

/// A layout's probes on the GPU: where they lie, how a point finds its leaf, and the
/// walks' sums, fits, and light of each.
const Probes = struct {
    key: LayoutKey,
    origin: [3]f32,
    spacing: [3]f32,
    cells: [3]u32,
    count: u32,
    leaf_count: u32,
    /// The volumes past the first, as ProbeCache keys them.
    others: []const ProbeCache.Other,
    /// Per volume, the probes in its box, and the first of a round's photons that enter
    /// it and their count, in proportion.
    box_probes: [volume_count]u32,
    photons: [volume_count][2]u32,
    positions: gpu.Buffer,
    blocks: gpu.Buffer,
    pages: gpu.Buffer,
    corners: gpu.Buffer,
    /// Per probe, the integral of its trilinear weight over its leaves.
    volumes: gpu.Buffer,
    // Both copy both ways, for ProbeCache.
    transfer: gpu.Buffer,
    sun_bins: gpu.Buffer,
    sun: gpu.Buffer,
    sky: gpu.Buffer,
    light: gpu.Buffer,
    /// Each leaf's corners' light, for the approximation's filter.
    atlas: gpu.Texture,

    /// `boxes` holds each volume's box in the layout's frame.
    fn init(device: gpu.Device, key: LayoutKey, layout: *const ProbeLayout, boxes: []const ProbeLayout.Box) gpu.Error!Probes {
        const count: u32 = @intCast(layout.positions.len);
        const leaf_count: u32 = @intCast(layout.corners.len);
        var box_probes: [volume_count]u32 = @splat(0);
        for (layout.positions) |position| {
            for (boxes, box_probes[0..boxes.len]) |box, *inside| {
                // A finest cell past the box, as the lattice's last corners may lie.
                var within = true;
                for (box.min, box.extent, position[0..3], layout.spacing) |low, extent, at, h| within = within and at >= low - h and at <= low + extent + h;
                inside.* += @intFromBool(within);
            }
        }
        var total: u64 = 0;
        for (box_probes) |inside| total += inside;
        var photons: [volume_count][2]u32 = @splat(.{ count, 0 });
        var share: u64 = 0;
        for (box_probes[0..boxes.len], photons[0..boxes.len]) |inside, *range| {
            const first: u32 = @intCast(if (total > 0) count * share / total else 0);
            share += inside;
            const end: u32 = @intCast(if (total > 0) count * share / total else count);
            range.* = .{ first, end - first };
        }
        const other_list = try std.heap.page_allocator.dupe(ProbeCache.Other, key.arrangement.others[0 .. boxes.len - 1]);
        errdefer std.heap.page_allocator.free(other_list);
        // Read back by ProbeCache.savePositions.
        const positions = try gpu.Buffer.init(device, .{ .size = layout.positions.len * @sizeOf([4]f32), .element_size = @sizeOf([4]f32), .usage = .{ .shader_resource = true, .copy_source = true }, .memory = .device, .label = "cloud bench probe positions" }, std.mem.sliceAsBytes(layout.positions));
        errdefer positions.deinit();
        const blocks = try initBuffer(device, std.mem.sliceAsBytes(layout.blocks), @sizeOf(u32), "cloud bench probe blocks");
        errdefer blocks.deinit();
        // A layout of whole blocks has no pages, and a buffer holds at least one entry.
        const pages = try initBuffer(device, if (layout.pages.len > 0) std.mem.sliceAsBytes(layout.pages) else std.mem.asBytes(&no_leaf), @sizeOf(u32), "cloud bench probe pages");
        errdefer pages.deinit();
        const corners = try initBuffer(device, std.mem.sliceAsBytes(layout.corners), @sizeOf(u32), "cloud bench probe corners");
        errdefer corners.deinit();
        const probe_volumes = try std.heap.page_allocator.alloc(f32, count);
        defer std.heap.page_allocator.free(probe_volumes);
        @memset(probe_volumes, 0);
        for (layout.corners) |corner| {
            var volume: f32 = 1;
            for (0..3) |axis| volume *= layout.positions[corner[@as(usize, 1) << @intCast(axis)]][axis] - layout.positions[corner[0]][axis];
            for (corner) |probe| probe_volumes[probe] += volume / 8;
        }
        const volumes = try initBuffer(device, std.mem.sliceAsBytes(probe_volumes), @sizeOf(f32), "cloud bench probe volumes");
        errdefer volumes.deinit();
        const sums_usage: gpu.Buffer.Usage = .{ .shader_resource = true, .unordered_access = true, .copy_source = true, .copy_destination = true };
        const transfer: gpu.Buffer = try .init(device, .{
            .size = @as(u64, count) * sh_count * 4 * @sizeOf(f32),
            .element_size = 4 * @sizeOf(f32),
            .usage = sums_usage,
            .memory = .device,
            .label = "cloud bench probe transfer",
        }, null);
        errdefer transfer.deinit();
        const sun_bins: gpu.Buffer = try .init(device, .{
            .size = @as(u64, count) * sun_bin_count * 4 * @sizeOf(f32),
            .element_size = 4 * @sizeOf(f32),
            .usage = sums_usage,
            .memory = .device,
            .label = "cloud bench probe sun bins",
        }, null);
        errdefer sun_bins.deinit();
        const sun: gpu.Buffer = try .init(device, .{
            .size = @as(u64, count) * sun_transfer_bytes,
            .element_size = sun_transfer_bytes,
            .usage = .{ .shader_resource = true, .unordered_access = true },
            .memory = .device,
            .label = "cloud bench probe sun transfer",
        }, null);
        errdefer sun.deinit();
        const sky: gpu.Buffer = try .init(device, .{
            .size = @as(u64, count) * sky_transfer_bytes,
            .element_size = sky_transfer_bytes,
            .usage = .{ .shader_resource = true, .unordered_access = true },
            .memory = .device,
            .label = "cloud bench probe sky transfer",
        }, null);
        errdefer sky.deinit();
        const light: gpu.Buffer = try .init(device, .{
            .size = @as(u64, count) * channel_count * 4 * @sizeOf(f32),
            .element_size = 4 * @sizeOf(f32),
            .usage = .{ .shader_resource = true, .unordered_access = true },
            .memory = .device,
            .label = "cloud bench probe light",
        }, null);
        errdefer light.deinit();
        const layers = std.math.divCeil(u32, leaf_count, atlas_leaves_across * atlas_leaves_across) catch unreachable;
        const atlas = try initAtlas(device, 2 * atlas_leaves_across, 2 * layers);
        return .{
            .key = key,
            .origin = layout.origin,
            .spacing = layout.spacing,
            .cells = layout.cells,
            .count = count,
            .leaf_count = leaf_count,
            .others = other_list,
            .box_probes = box_probes,
            .photons = photons,
            .positions = positions,
            .blocks = blocks,
            .pages = pages,
            .corners = corners,
            .volumes = volumes,
            .transfer = transfer,
            .sun_bins = sun_bins,
            .sun = sun,
            .sky = sky,
            .light = light,
            .atlas = atlas,
        };
    }

    fn initBuffer(device: gpu.Device, data: []const u8, element_size: u32, label: [*:0]const u8) gpu.Error!gpu.Buffer {
        return .init(device, .{ .size = data.len, .element_size = element_size, .usage = .{ .shader_resource = true }, .memory = .device, .label = label }, data);
    }

    fn deinit(probes: Probes) void {
        probes.atlas.deinit();
        probes.light.deinit();
        probes.sky.deinit();
        probes.sun.deinit();
        probes.sun_bins.deinit();
        probes.transfer.deinit();
        probes.volumes.deinit();
        probes.corners.deinit();
        probes.pages.deinit();
        probes.blocks.deinit();
        probes.positions.deinit();
        std.heap.page_allocator.free(probes.others);
    }
};

/// An atlas of `side` texels per row and `depth` per colour channel.
fn initAtlas(device: gpu.Device, side: u32, depth: u32) gpu.Error!gpu.Texture {
    return .init(device, .{
        .kind = .@"3d",
        .format = .rgba16_float,
        .width = side,
        .height = side,
        .depth_or_layers = depth * channel_count,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud bench probe atlas",
    });
}

/// What the probes' globals bind while there are none, which no shader then reads.
const Placeholders = struct {
    /// One `no_leaf`, for the blocks and the pages.
    leaves: gpu.Buffer,
    atlas: gpu.Texture,

    fn init(device: gpu.Device) gpu.Error!Placeholders {
        const leaves: gpu.Buffer = try .init(device, .{
            .size = @sizeOf(u32),
            .element_size = @sizeOf(u32),
            .usage = .{ .shader_resource = true },
            .memory = .device,
            .label = "cloud bench empty probe leaves",
        }, std.mem.asBytes(&no_leaf));
        errdefer leaves.deinit();
        const atlas = try initAtlas(device, 2, 2);
        return .{ .leaves = leaves, .atlas = atlas };
    }

    fn deinit(placeholders: Placeholders) void {
        placeholders.atlas.deinit();
        placeholders.leaves.deinit();
    }
};

/// A volume on the GPU but for its density, majorants and sun's reach, which the bench
/// packs with the other volumes'.
const Volume = struct {
    /// Its place in the config's list, which places it.
    slot: u32,
    /// Its grid in its own frame, unscaled.
    grid: scene.CloudBench.Grid,
    /// As placed.
    scale: f32,
    /// The volume's occupancy, from which ProbeLayout builds layouts.
    layout_depths: LayoutDepths,
    /// The grid and where its data starts, as `uniforms.CloudBenchUniforms` carries
    /// them; the grid, the shift and the turn follow the placement, and the photons the
    /// layout, each frame.
    uniforms: uniforms.CloudBenchVolumeUniforms,
    /// A procedural cloud's spheres in its own frame, unscaled; none for a file's
    /// volume.
    spheres: [][4]f32,
    /// ProceduralCloud's, of a procedural cloud.
    analytic: bool,
    erosion: ?[3]f32,
    billows: [ProceduralCloud.pass_count]ProceduralCloud.Billow,
    billow_count: u32,
    bands: [][2]f32,
    /// What the GPU makes its voxels of, where the host holds none of them.
    shaped: ?Shaped,

    const Shaped = struct { io: std.Io, seed: u32, billowy: bool };

    /// Reads or makes the volume of `slot` from `source`, its encoded density into
    /// `density`, its majorant grids, which bound the decoded density, into
    /// `majorants`, and its density's levels into `lods`; where its data starts is the
    /// bench's to set, as it packs every volume's.
    fn init(
        gpa: std.mem.Allocator,
        device: gpu.Device,
        slot: u32,
        source: Renderer.CloudSource,
        billow_tables: *const BillowTables,
        erosion_tables: *const ErosionTables,
        density: *DensityAtlas.Volume,
        majorants: *[walk_levels]CellGrid,
        lods: *[density_lod_count]CellGrid,
    ) InitError!Volume {
        switch (source) {
            .file => {},
            .procedural => |procedural| if (procedural.noise == .passes or !procedural.billowy) return initShaped(gpa, device, slot, procedural, density, majorants, lods),
        }
        var spheres: [][4]f32 = &.{};
        errdefer gpa.free(spheres);
        var analytic = false;
        var erosion: ?[3]f32 = null;
        var billows: [ProceduralCloud.pass_count]ProceduralCloud.Billow = undefined;
        var billow_count: u32 = 0;
        var bands: [][2]f32 = &.{};
        errdefer gpa.free(bands);
        var laps: Laps = .start(switch (source) {
            inline else => |from| from.io,
        });
        var volume = switch (source) {
            .file => |file| CloudVolume.load(gpa, file.io, file.dir, file.path) catch |err| {
                log.err("{s}: {t}", .{ file.path, err });
                return err;
            },
            .procedural => |procedural| made: {
                const cloud = ProceduralCloud.generate(gpa, procedural.io, procedural.seed, procedural.billowy, procedural.noise, procedural.gap, billow_tables, erosion_tables) catch |err| switch (err) {
                    // The renderer's thread is never canceled.
                    error.Canceled => unreachable,
                    error.OutOfMemory => |other| return other,
                };
                spheres = cloud.spheres;
                analytic = cloud.analytic;
                erosion = cloud.erosion;
                billows = cloud.scales;
                billow_count = cloud.scale_count;
                bands = cloud.bands;
                break :made cloud.volume;
            },
        };
        defer volume.deinit(gpa);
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
        var lods_made: usize = 0;
        errdefer for (lods[0..lods_made]) |grid| gpa.free(grid.values);
        for (lods, 0..) |*grid, index| {
            grid.* = if (index == 0)
                try .initMeans(gpa, volume.size, volume.density, 1 << density_lod_first)
            else
                try .initMeans(gpa, lods[index - 1].cells, lods[index - 1].values, 2);
            lods_made += 1;
        }
        laps.end("density levels");
        const layout_depths: LayoutDepths = try .init(device, .init(volume.size, volume.voxel, volume.min_corner), volume.size, volume.distance);
        laps.end("layout depths");
        density.* = encoded;
        var text: [Laps.text_len]u8 = undefined;
        switch (source) {
            .file => |file| log.info("volume {d}: {s}: {s}", .{ slot, file.path, laps.write(&text) }),
            .procedural => |procedural| log.info("volume {d}: " ++ ProceduralCloud.stem ++ ", seed {d}: {s}", .{ slot, procedural.seed, laps.write(&text) }),
        }
        return .{
            .slot = slot,
            .grid = .{ .min_corner = volume.min_corner, .voxel = volume.voxel, .size = volume.size },
            .scale = 1,
            .layout_depths = layout_depths,
            .uniforms = .{
                .shift = @splat(0),
                .turn = .{ 1, 0, 0, 0 },
                .grid_min = .{ volume.min_corner[0], volume.min_corner[1], volume.min_corner[2], volume.voxel },
                .grid_size = .{ volume.size[0], volume.size[1], volume.size[2], volume.cell },
                .density = .{ 0, 0, 0, encoded.scale },
                .firsts = @splat(0),
                .photons = @splat(0),
                .lods = @splat(0),
            },
            .spheres = spheres,
            .analytic = analytic,
            .erosion = erosion,
            .billows = billows,
            .billow_count = billow_count,
            .bands = bands,
            .shaped = null,
        };
    }

    /// A procedural cloud whose voxels the GPU makes (CloudShape.zig): its spheres and
    /// its grid, with every grid of values left for `CloudShape.bake` to fill.
    fn initShaped(
        gpa: std.mem.Allocator,
        device: gpu.Device,
        slot: u32,
        procedural: Renderer.CloudSource.Procedural,
        density: *DensityAtlas.Volume,
        majorants: *[walk_levels]CellGrid,
        lods: *[density_lod_count]CellGrid,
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
        for (lods, 0..) |*grid, index| grid.* = .{ .cells = if (index == 0) coarserCells(size, 1 << density_lod_first) else coarserCells(lods[index - 1].cells, 2), .values = &.{} };
        density.* = .{ .size = size, .scale = 1, .texels = &.{} };
        const layout_depths: LayoutDepths = try .init(device, .init(size, voxel, min_corner), size, null);
        log.info("volume {d}: " ++ ProceduralCloud.stem ++ ", seed {d}, {d} spheres", .{ slot, procedural.seed, cluster.spheres.len });
        return .{
            .slot = slot,
            .grid = .{ .min_corner = min_corner, .voxel = voxel, .size = size },
            .scale = 1,
            .layout_depths = layout_depths,
            .uniforms = .{
                .shift = @splat(0),
                .turn = .{ 1, 0, 0, 0 },
                .grid_min = .{ min_corner[0], min_corner[1], min_corner[2], voxel },
                .grid_size = .{ size[0], size[1], size[2], CloudVolume.majorant_cell },
                .density = .{ 0, 0, 0, 1 },
                .firsts = @splat(0),
                .photons = @splat(0),
                .lods = @splat(0),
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
        volume.layout_depths.deinit();
        gpa.free(volume.bands);
        gpa.free(volume.spheres);
        volume.* = undefined;
    }

    /// Its cells of the sun's depths per axis, of `sun_depth_stride` voxels each.
    fn sunCells(volume: *const Volume) [3]u32 {
        var cells: [3]u32 = undefined;
        for (&cells, volume.uniforms.grid_size[0..3]) |*n, size| n.* = std.math.divCeil(u32, size, sun_depth_stride) catch unreachable;
        return cells;
    }

    /// As ProbeLayout covers it, in the frame of the first volume, whose shift is
    /// `first_shift`.
    fn layoutVolume(volume: *const Volume, first_shift: [4]f32) ProbeLayout.Volume {
        const own = volume.uniforms;
        const s = volume.scale;
        const c = own.turn[0];
        const n = own.turn[1];
        const pivot = [3]f32{ own.turn[2], own.grid_min[1], own.turn[3] };
        var shift: [3]f32 = undefined;
        for (&shift, own.shift[0..3], first_shift[0..3], pivot) |*out, at, first, p| out.* = p + (at - first);
        // Its own q lies at R (s (q - p)) + p + shift, s R q + (shift + p - s R p).
        shift[0] -= s * (c * pivot[0] + n * pivot[2]);
        shift[1] -= s * pivot[1];
        shift[2] -= s * (c * pivot[2] - n * pivot[0]);
        return .{ .grid = volume.layout_depths.grid, .scale = s, .turn = .{ c, n }, .shift = shift, .depths = volume.layout_depths.source() };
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

fn initDepthCells(device: gpu.Device, cells: [3]u32, label: [*:0]const u8) gpu.Error!gpu.Texture {
    return .init(device, .{
        .kind = .@"3d",
        .format = .r16_float,
        .width = cells[0],
        .height = cells[1],
        .depth_or_layers = cells[2],
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = label,
    });
}

fn arrangement(volumes: []const Volume) Arrangement {
    var result: Arrangement = .{ .first = @splat(0), .others = @splat(std.mem.zeroes(ProbeCache.Other)) };
    if (volumes.len == 0) return result;
    const first = volumes[0].uniforms;
    result.first = first.grid_min;
    for (volumes[1..], result.others[0 .. volumes.len - 1]) |volume, *other| {
        const own = volume.uniforms;
        other.* = .{
            .grid_size = own.grid_size,
            .grid_min = own.grid_min,
            .shift = .{ own.shift[0] - first.shift[0], own.shift[1] - first.shift[1], own.shift[2] - first.shift[2], std.math.atan2(own.turn[1], own.turn[0]) },
        };
    }
    return result;
}

/// Bakes, fits, and lights the probes as far as this frame goes, with the frame's
/// uniforms holding their layout; returns how many times their walks have doubled.
fn bakeProbes(
    mode: *CloudBench,
    command_list: gpu.CommandList,
    shared: *const Renderer.Shared,
    bench_frame: *Renderer.Frame,
    frame: *const Renderer.Frame,
    light_key: LightKey,
) gpu.Error!u32 {
    const field = &mode.field;
    const probes = &field.probes.?;
    const extinction = frame.cloud_bench.medium[0];
    const flags: uniforms.CloudBenchFlags = @bitCast(frame.cloud_bench.options[2]);
    const bounce_limit = frame.cloud_bench.options[1];
    const rounds_per_frame = frame.cloud_bench.probes[1];
    const first = mode.volumes[0].uniforms;
    var probe_key: ProbeKey = .{
        .cache = .{
            .dense_resolution = if (probes.key.adaptive) 0 else dense_resolution,
            .probe_budget = probes.key.budget,
            .depth_ratio = probes.key.depth_ratio,
            .grid_size = first.grid_size,
            .grid_min = first.grid_min,
            .extinction = extinction,
            .bounce_limit = bounce_limit,
            .options = .{ .ratio_tracking = flags.ratio_tracking, .photons = flags.photons, .leaf_lengths = flags.photons and flags.leaf_lengths },
        },
        .caps = @splat(0),
    };
    // A cap at or past the volume's largest density, which an encoded 1 stands for,
    // clips nothing.
    for (mode.volumes, probe_key.caps[0..mode.volumes.len]) |volume, *cap| {
        const most = volume.uniforms.shift[3];
        if (most < volume.uniforms.density[3]) cap.* = most;
    }
    const walk_limit = field.walk_limit;
    const changed = field.probe_key == null or !std.meta.eql(field.probe_key.?, probe_key);
    // The walks of the frame that reached the limit have run by the next one.
    if (changed or field.walks >= walk_limit)
        mode.storeProbes(std.heap.page_allocator) catch |err| log.warn("probes not stored: {t}", .{err});
    if (changed) {
        field.probe_key = probe_key;
        field.walks = mode.loadProbes(probe_key, probes);
        field.cached_walks = field.walks;
    }
    const probe_groups = mode.probe_bake.mode_kernel.kernel.groupCount(.{ probes.count, 1, 1 });
    const sun_reach_key: SunReachKey = .{ .extinction = extinction, .arrangement = probes.key.arrangement, .caps = probe_key.caps };
    if (field.walks < walk_limit and (mode.sun_reach_key == null or !std.meta.eql(mode.sun_reach_key.?, sun_reach_key))) {
        // Every volume's least depths before any's reach reads its neighbours'.
        inline for (.{ mode.sun_least_bake, mode.sun_reach_bake }) |kernel| {
            for (mode.volumes, 0..) |*volume, index| {
                bench_frame.cloud_bench.probes[2] = @intCast(index);
                try mode.dispatch(kernel, command_list, shared, bench_frame, kernel.mode_kernel.kernel.groupCount(volume.sunCells()));
            }
        }
        mode.sun_reach_key = sun_reach_key;
    }
    const frame_walks = @min(rounds_per_frame, walk_limit -| field.walks);
    if (!flags.photons) {
        for (0..frame_walks) |_| {
            bench_frame.cloud_bench.samples = .{ 0, 0, field.walks, 0 };
            try mode.dispatch(mode.probe_bake, command_list, shared, bench_frame, probe_groups);
            field.walks += 1;
        }
    } else if (frame_walks > 0) {
        // One dispatch traces the frame's rounds together.
        bench_frame.cloud_bench.samples = .{ 0, 0, field.walks, frame_walks };
        if (field.walks == 0) try mode.dispatch(mode.photon_clear, command_list, shared, bench_frame, probe_groups);
        try mode.dispatch(mode.photon_counter_reset, command_list, shared, bench_frame, .{ 1, 1, 1 });
        try mode.dispatch(mode.photon_trace, command_list, shared, bench_frame, probe_groups);
        try mode.dispatch(mode.sky_transfer_bake, command_list, shared, bench_frame, probe_groups);
        field.walks += frame_walks;
    }
    bench_frame.cloud_bench.samples = .{ 0, 0, field.walks, 0 };
    var probe_fit_key: ProbeFitKey = .{ .probe = probe_key, .walks = field.walks, .sun_order3 = flags.sun_order3, .sun_linear = flags.sun_linear };
    if (field.fit_key) |fitted| {
        const lagging = field.walks < walk_limit and field.walks > fitted.walks and
            field.walks < fitted.walks + refit_frames * rounds_per_frame;
        if (lagging and std.meta.eql(fitted.probe, probe_key) and fitted.sun_order3 == flags.sun_order3 and fitted.sun_linear == flags.sun_linear)
            probe_fit_key.walks = fitted.walks;
    }
    if (field.fit_key == null or !std.meta.eql(field.fit_key.?, probe_fit_key)) {
        try mode.dispatch(mode.sun_range_reset, command_list, shared, bench_frame, .{ 1, 1, 1 });
        try mode.dispatch(mode.probe_range, command_list, shared, bench_frame, probe_groups);
        try mode.dispatch(mode.probe_fit, command_list, shared, bench_frame, probe_groups);
        field.fit_key = probe_fit_key;
    }
    const probe_light_key: ProbeLightKey = .{ .probe = probe_key, .walks = probe_fit_key.walks, .light = light_key, .flags = frame.cloud_bench.options[2] };
    if (field.light_key == null or !std.meta.eql(field.light_key.?, probe_light_key)) {
        try mode.dispatch(mode.probe_lighting, command_list, shared, bench_frame, probe_groups);
        const leaf_groups = mode.probe_fill.mode_kernel.kernel.groupCount(.{ probes.leaf_count, 1, 1 });
        try mode.dispatch(mode.probe_fill, command_list, shared, bench_frame, leaf_groups);
        field.light_key = probe_light_key;
    }
    return std.math.log2_int(u32, @max(field.walks, 1));
}

/// Stores the probes' walks in the cache, once the GPU is done with them, if they are
/// at least ProbeCache.walks_min and it holds fewer.
fn storeProbes(mode: *CloudBench, gpa: std.mem.Allocator) !void {
    if (mode.probe_field != .cache) return;
    const field = &mode.field;
    const key = field.probe_key orelse return;
    const probes = field.probes orelse return;
    var buffer: ProbeCache.PathBuffer = undefined;
    const data = mode.data.?;
    const volumes = mode.cacheVolumes(&key, &probes);
    const path = ProbeCache.cachePath(&buffer, key.cache, volumes);
    // The positions never change for a layout, so they are written whenever the
    // probes could be, which also stores them for a field loaded whole.
    try ProbeCache.savePositions(gpa, data.io, data.dir, path, mode.device, probes.positions);
    if (field.walks <= field.cached_walks or field.walks < ProbeCache.walks_min) return;
    try mode.device.waitIdle();
    try ProbeCache.save(gpa, data.io, data.dir, path, mode.device, key.cache, volumes, field.walks, probes.transfer, probes.sun_bins);
    field.cached_walks = field.walks;
}

/// What tells the volumes of the field of `key` and `probes` apart, as ProbeCache takes
/// them.
fn cacheVolumes(mode: *const CloudBench, key: *const ProbeKey, probes: *const Probes) ProbeCache.Volumes {
    return .{ .others = probes.others, .caps = key.clipping(mode.volumes.len), .procedural = mode.procedural };
}

/// Lays the probes out for `key`: at once if none are, else once it has been asked for
/// `layout_settle_frames` frames running. The old layout's walks are stored first.
fn requestLayout(mode: *CloudBench, key: LayoutKey) gpu.Error!void {
    const field = &mode.field;
    if (field.probes) |probes| {
        if (std.meta.eql(probes.key, key)) {
            field.layout_request = null;
            return;
        }
        if (field.layout_request == null or !std.meta.eql(field.layout_request.?.key, key)) {
            field.layout_request = .{ .key = key, .frames = 0 };
            return;
        }
        field.layout_request.?.frames += 1;
        if (field.layout_request.?.frames < layout_settle_frames) return;
    }
    mode.storeProbes(std.heap.page_allocator) catch |err| log.warn("probes not stored: {t}", .{err});
    const gpa = std.heap.page_allocator;
    const io = mode.data.?.io;
    var sources: [volume_count]ProbeLayout.Volume = undefined;
    var boxes: [volume_count]ProbeLayout.Box = undefined;
    for (mode.volumes, sources[0..mode.volumes.len], boxes[0..mode.volumes.len]) |*volume, *source, *box| {
        source.* = volume.layoutVolume(mode.volumes[0].uniforms.shift);
        box.* = source.box();
    }
    const volumes = sources[0..mode.volumes.len];
    const start = std.Io.Timestamp.now(io, .awake);
    var layout = if (key.adaptive)
        ProbeLayout.adaptive(gpa, io, volumes, key.budget, key.depth_ratio) catch |err| switch (err) {
            // The renderer's thread is never canceled.
            error.Canceled => unreachable,
            else => |other| return other,
        }
    else
        try ProbeLayout.dense(gpa, volumes, dense_resolution);
    defer layout.deinit(gpa);
    log.info("probe layout: {d} probes in {d} leaves, {d} pages, finest spacing {d:.2}, built in {d} ms", .{
        layout.positions.len, layout.corners.len, layout.pages.len / ProbeLayout.page_len, layout.spacing[0], start.untilNow(io, .awake).toMilliseconds(),
    });
    // Frames in flight may still read the old probes.
    try mode.device.waitIdle();
    if (field.probes) |probes| probes.deinit();
    field.probes = null;
    field.probes = try .init(mode.device, key, &layout, boxes[0..mode.volumes.len]);
    field.layout_request = null;
    field.probe_key = null;
    field.fit_key = null;
    field.light_key = null;
}

pub const InitError = gpu.Kernel.LayoutError || CloudVolume.LoadError || std.mem.Allocator.Error;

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
    const probe_bake: BenchKernel = try .init(device, "modes/cloud_bench_probes", "bake_probes", &volume_args);
    errdefer probe_bake.mode_kernel.deinit();
    const photon_clear: BenchKernel = try .init(device, "modes/cloud_bench_probes", "clear_probe_sums", &.{});
    errdefer photon_clear.mode_kernel.deinit();
    const photon_trace: BenchKernel = try .init(device, "modes/cloud_bench_probes", "trace_photons", &volume_args);
    errdefer photon_trace.mode_kernel.deinit();
    const photon_counter_reset: BenchKernel = try .init(device, "modes/cloud_bench_probes", "reset_photon_counter", &.{});
    errdefer photon_counter_reset.mode_kernel.deinit();
    const sky_transfer_bake: BenchKernel = try .init(device, "modes/cloud_bench_probes", "bake_sky_transfer", &volume_args);
    errdefer sky_transfer_bake.mode_kernel.deinit();
    const photon_counter: gpu.Buffer = try .init(device, .{
        .size = @sizeOf(u32),
        .element_size = @sizeOf(u32),
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .memory = .device,
        .label = "cloud bench photon counter",
    }, null);
    errdefer photon_counter.deinit();
    const sun_range_reset: BenchKernel = try .init(device, "modes/cloud_bench_probes", "reset_sun_ranges", &.{});
    errdefer sun_range_reset.mode_kernel.deinit();
    const probe_range: BenchKernel = try .init(device, "modes/cloud_bench_probes", "range_probes", &.{});
    errdefer probe_range.mode_kernel.deinit();
    const sun_ranges: gpu.Buffer = try .init(device, .{
        .size = 2 * sun_quantized * @sizeOf(u32),
        .element_size = @sizeOf(u32),
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .memory = .device,
        .label = "cloud bench sun ranges",
    }, null);
    errdefer sun_ranges.deinit();
    const probe_fit: BenchKernel = try .init(device, "modes/cloud_bench_probes", "fit_probes", &.{});
    errdefer probe_fit.mode_kernel.deinit();
    const probe_lighting: BenchKernel = try .init(device, "modes/cloud_bench_probes", "light_probes", &.{});
    errdefer probe_lighting.mode_kernel.deinit();
    const probe_fill: BenchKernel = try .init(device, "modes/cloud_bench_probes", "fill_probe_atlas", &.{});
    errdefer probe_fill.mode_kernel.deinit();
    const sun_least_bake: BenchKernel = try .init(device, "modes/cloud_bench_probes", "bake_sun_least", &volume_args);
    errdefer sun_least_bake.mode_kernel.deinit();
    const sun_reach_bake: BenchKernel = try .init(device, "modes/cloud_bench_probes", "bake_sun_reach", &.{});
    errdefer sun_reach_bake.mode_kernel.deinit();
    const sun_depths_bake: BenchKernel = try .init(device, "modes/cloud_bench_mrpnn", "bake_sun_depths", &.{});
    errdefer sun_depths_bake.mode_kernel.deinit();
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
    const stencil_network: gpu.Buffer = try .init(device, .{
        .size = @sizeOf(@TypeOf(stencil_network_weights)),
        .element_size = 4 * @sizeOf(f32),
        .usage = .{ .shader_resource = true },
        .memory = .device,
        .label = "cloud bench stencil network",
    }, std.mem.asBytes(&stencil_network_weights));
    errdefer stencil_network.deinit();
    const sky_network: gpu.Buffer = try .init(device, .{
        .size = @sizeOf(@TypeOf(sky_network_weights)),
        .element_size = 4 * @sizeOf(f32),
        .usage = .{ .shader_resource = true },
        .memory = .device,
        .label = "cloud bench sky network",
    }, std.mem.asBytes(&sky_network_weights));
    errdefer sky_network.deinit();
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
        // `readSkyHarmonics` reads it back.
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
    const placeholders: Placeholders = try .init(device);
    errdefer placeholders.deinit();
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
    var procedural: std.ArrayList(ProbeCache.Procedural) = .empty;
    errdefer procedural.deinit(gpa);
    var majorant_grids: [volume_count][walk_levels]CellGrid = undefined;
    defer for (majorant_grids[0..loaded]) |grids| for (grids) |grid| gpa.free(grid.values);
    var lod_grids: [volume_count][density_lod_count]CellGrid = undefined;
    defer for (lod_grids[0..loaded]) |grids| for (grids) |grid| gpa.free(grid.values);
    for (shared.cloud_volumes, 0..) |maybe_source, slot| {
        const source = maybe_source orelse continue;
        volumes[loaded] = try .init(gpa, device, @intCast(slot), source, &billow_tables, &erosion_tables, &encoded[loaded], &majorant_grids[loaded], &lod_grids[loaded]);
        switch (source) {
            .file => {},
            .procedural => |made| try procedural.append(gpa, .{ .volume = loaded, .recipe = ProceduralCloud.recipe_version, .seed = made.seed, .billowy = if (made.billowy) 1 + @backingInt(made.noise) else 0, .gap = @bitCast(made.gap) }),
        }
        loaded += 1;
    }
    if (named == 0) log.warn("no cloud volume: the bench shows the sky alone; convert a volume into " ++
        CloudVolume.directory_path ++ " with python/clouds/convert_vdb.py and name it in the config's cloud_volumes", .{});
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
    var lod_firsts: [volume_count * density_lod_count]u32 = undefined;
    const packed_lods: []const CellGrid = if (named > 0) @ptrCast(lod_grids[0..named]) else &empty_grids;
    const density_lods = try uploadGrids(gpa, device, packed_lods, lod_firsts[0..packed_lods.len], "cloud bench density levels");
    errdefer density_lods.deinit();
    for (volumes, 0..) |*volume, index| volume.uniforms.lods[0] = lod_firsts[index * density_lod_count];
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
                .levels = density_lods,
                .level_first = lod_firsts[index * density_lod_count],
                .level_count = density_lod_count,
                .occupancy = volume.layout_depths.occupancy,
            });
        }
        try volume.layout_depths.mark(density, origin);
    }
    const sun_depths = try initDepthCells(device, .{ density_lods.desc.width, density_lods.desc.height, density_lods.desc.depth_or_layers }, "cloud bench sun depths");
    errdefer sun_depths.deinit();
    // The sun's reach stacks the volumes' cells as the majorants stack theirs.
    var sun_size: [3]u32 = .{ 1, 1, 0 };
    for (volumes) |*volume| {
        const cells = volume.sunCells();
        volume.uniforms.firsts[3] = sun_size[2];
        sun_size = .{ @max(sun_size[0], cells[0]), @max(sun_size[1], cells[1]), sun_size[2] + cells[2] };
    }
    sun_size[2] = @max(sun_size[2], 1);
    const sun_least = try initDepthCells(device, sun_size, "cloud bench sun least");
    errdefer sun_least.deinit();
    const sun_reach = try initDepthCells(device, sun_size, "cloud bench sun reach");
    errdefer sun_reach.deinit();
    // Any volume's file lies under the data root, where ProbeCache's directory is.
    const data: @FieldType(CloudBench, "data") = for (shared.cloud_volumes) |source| {
        if (source) |found| break switch (found) {
            inline else => |from| .{ .io = from.io, .dir = from.dir },
        };
    } else null;
    const procedural_list = try procedural.toOwnedSlice(gpa);
    errdefer gpa.free(procedural_list);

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
        .probe_bake = probe_bake,
        .photon_clear = photon_clear,
        .photon_trace = photon_trace,
        .photon_counter_reset = photon_counter_reset,
        .sky_transfer_bake = sky_transfer_bake,
        .photon_counter = photon_counter,
        .sun_range_reset = sun_range_reset,
        .probe_range = probe_range,
        .sun_ranges = sun_ranges,
        .probe_fit = probe_fit,
        .probe_lighting = probe_lighting,
        .probe_fill = probe_fill,
        .sun_least_bake = sun_least_bake,
        .sun_reach_bake = sun_reach_bake,
        .sun_depths_bake = sun_depths_bake,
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
        .placeholders = placeholders,
        .volumes = volumes,
        .procedural = procedural_list,
        .field = .{},
        .sun_least = sun_least,
        .sun_reach = sun_reach,
        .sun_reach_key = null,
        .density = density,
        .majorants = majorant_texture,
        .density_lods = density_lods,
        .stencil_network = stencil_network,
        .sky_network = sky_network,
        .sun_depths = sun_depths,
        .sun_depths_key = null,
        .atmosphere = atmosphere,
        .atmosphere_stale = true,
        .cloud_shadow_placeholder = cloud_shadow_placeholder,
        .accumulations = null,
        .light_key = null,
        .data = data,
        .probe_field = shared.probe_field,
        .device = device,
        .reference_key = null,
        .approximation_key = null,
    };
}

pub fn deinit(mode: *CloudBench, gpa: std.mem.Allocator) void {
    mode.storeProbes(gpa) catch |err| log.warn("probes not stored: {t}", .{err});
    if (mode.field.probes) |probes| probes.deinit();
    for (mode.volumes) |*volume| volume.deinit(gpa);
    gpa.free(mode.volumes);
    gpa.free(mode.procedural);
    mode.sun_reach.deinit();
    mode.sun_least.deinit();
    mode.stencil_network.deinit();
    mode.sky_network.deinit();
    mode.sun_depths.deinit();
    mode.density_lods.deinit();
    mode.majorants.deinit();
    mode.density.deinit();
    if (mode.accumulations) |accumulations| accumulations.deinit();
    mode.sun_ranges.deinit();
    mode.photon_counter.deinit();
    mode.cloud_shadow_placeholder.deinit();
    mode.placeholders.deinit();
    mode.blue_noise.deinit();
    mode.atmosphere.deinit();
    mode.sun.deinit();
    mode.sky_scatters.deinit();
    mode.sky.deinit();
    mode.graph.deinit();
    inline for (.{ "graph_march", "graph_series", "graph_sun_depths", "graph_lists", "graph_sweep", "graph_deposits", "graph_rates" }) |name| @field(mode, name).mode_kernel.deinit();
    mode.sun_depths_bake.mode_kernel.deinit();
    mode.sun_reach_bake.mode_kernel.deinit();
    mode.sun_least_bake.mode_kernel.deinit();
    mode.probe_fill.mode_kernel.deinit();
    mode.probe_lighting.mode_kernel.deinit();
    mode.probe_fit.mode_kernel.deinit();
    mode.probe_range.mode_kernel.deinit();
    mode.sun_range_reset.mode_kernel.deinit();
    mode.probe_bake.mode_kernel.deinit();
    mode.sky_transfer_bake.mode_kernel.deinit();
    mode.photon_counter_reset.mode_kernel.deinit();
    mode.photon_trace.mode_kernel.deinit();
    mode.photon_clear.mode_kernel.deinit();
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
        mode.field.light_key = null;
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
        mode.field.walk_limit = 0;
        try mode.dispatch(mode.preview, command_list, shared, &bench_frame, pixel_groups);
        return;
    }
    const flags: uniforms.CloudBenchFlags = @bitCast(frame.cloud_bench.options[2]);
    const bounce_limit = frame.cloud_bench.options[1];
    const diffuse_on = bounce_limit > 1 and view != .reference;
    // The sphere-graph light has spheres for procedural clouds alone; with any other
    // volume the probes stand in.
    const graph_on = diffuse_on and flags.sphere_graph and mode.volumes.len > 0 and mode.procedural.len == mode.volumes.len;
    const probes_on = diffuse_on and !flags.mrpnn and !flags.octaves and !graph_on;
    var layout_key: LayoutKey = if (flags.adaptive_probes)
        .{ .adaptive = true, .budget = frame.cloud_bench.probes[0], .depth_ratio = frame.cloud_bench.medium[1], .arrangement = undefined }
    else
        .{ .adaptive = false, .budget = 0, .depth_ratio = 0, .arrangement = undefined };
    layout_key.arrangement = arrangement(mode.volumes);
    var doublings: u32 = 0;
    mode.field.walk_limit = if (probes_on) frame.cloud_bench.options[3] else 0;
    if (mode.volumes.len > 0) {
        // The approximation binds the probes even where it does not read them.
        if (mode.field.probes == null or probes_on) try mode.requestLayout(layout_key);
        const probes = &mode.field.probes.?;
        const shift = mode.volumes[0].uniforms.shift;
        bench.probe_origin = .{ probes.origin[0] + shift[0], probes.origin[1] + shift[1], probes.origin[2] + shift[2], 0 };
        bench.probe_spacing = .{ probes.spacing[0], probes.spacing[1], probes.spacing[2], 0 };
        bench.probe_cells = .{ probes.cells[0], probes.cells[1], probes.cells[2], 0 };
        bench.probe_counts = .{ probes.count, probes.leaf_count, 0, 0 };
        for (bench.volumes[0..mode.volumes.len], probes.photons[0..mode.volumes.len]) |*placed_volume, photons| placed_volume.photons = .{ photons[0], photons[1], 0, 0 };
        if (probes_on) doublings = try mode.bakeProbes(command_list, shared, &bench_frame, frame, light_key);
    }
    if (diffuse_on and flags.mrpnn and flags.sun and mode.volumes.len > 0) {
        const sun_depths_key: SunDepthsKey = .{ .sun_direction = frame.uniforms.sun_direction, .turn = bench.turn, .extinction = frame.cloud_bench.medium[0], .arrangement = layout_key.arrangement };
        if (mode.sun_depths_key == null or !std.meta.eql(mode.sun_depths_key.?, sun_depths_key)) {
            const desc = mode.sun_depths.desc;
            try mode.dispatch(mode.sun_depths_bake, command_list, shared, &bench_frame, mode.sun_depths_bake.mode_kernel.kernel.groupCount(.{ desc.width, desc.height, desc.depth_or_layers }));
            mode.sun_depths_key = sun_depths_key;
        }
    }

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
        .probes = if (probes_on) .{ .layout = layout_key, .doublings = doublings } else null,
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
    try graph.place(std.heap.page_allocator, mode.data.?.io, mode.device, clusters[0..mode.volumes.len], bench.graph[1], transport, @as(f32, @bitCast(bench.graph[2])), flags.graph_exchange_through, bench.graph[3] != 0);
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
        var key: SphereGraph.SunDepthsKey = .{
            .sun_direction = frame.uniforms.sun_direction,
            .turn = bench.turn,
            .origin = bench.origin,
            .extinction = bench.medium[0],
            .volume_count = bench.volume_count[0],
            .volumes = bench.volumes,
            .shared = graph.shared,
        };
        // The photons' place among a volume's data is no part of its density.
        for (&key.volumes) |*volume| volume.photons = @splat(0);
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

/// The walks of the probes' field for `key`, uploaded into `probes` from the cache or
/// the field's file, or zero.
fn loadProbes(mode: *const CloudBench, key: ProbeKey, probes: *const Probes) u32 {
    var buffer: ProbeCache.PathBuffer = undefined;
    const volumes = mode.cacheVolumes(&key, probes);
    const data = mode.data.?;
    const io, const dir, const path = switch (mode.probe_field) {
        .cache => .{ data.io, data.dir, ProbeCache.cachePath(&buffer, key.cache, volumes) },
        .file => |file| .{ (file orelse return 0).io, file.?.dir, file.?.path },
    };
    const loaded = ProbeCache.load(std.heap.page_allocator, io, dir, path, mode.device, key.cache, volumes, probes.transfer, probes.sun_bins) catch |err| {
        log.err("probes {s} not loaded: {t}", .{ path, err });
        return 0;
    };
    if (mode.probe_field == .file) log.info("probes: {d} walks from {s}", .{ loaded orelse 0, path });
    return loaded orelse 0;
}

/// Writes the probe field to `path`, once the GPU is done with it, for validation.
pub fn saveProbes(mode: *CloudBench, gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8) !void {
    const key = mode.field.probe_key orelse return error.NoProbes;
    const probes = mode.field.probes orelse return error.NoProbes;
    try mode.device.waitIdle();
    try ProbeCache.save(gpa, io, dir, path, mode.device, key.cache, mode.cacheVolumes(&key, &probes), mode.field.walks, probes.transfer, probes.sun_bins);
    try ProbeCache.savePositions(gpa, io, dir, path, mode.device, probes.positions);
}

/// The sky's radiance as the approximation last baked it, projected onto the spherical
/// harmonics to order 2 in the bench's frame (`sun`'s texels from 1), per harmonic its
/// three colour channels, for `earth bake-sky`. Blocks until the GPU is done.
pub fn readSkyHarmonics(mode: *CloudBench, harmonics: *[sky_harmonics_order2][3]f32) !void {
    var texels: [sun_texels][4]f32 = undefined;
    try mode.device.waitIdle();
    try mode.sun.read(mode.device, 0, std.mem.sliceAsBytes(&texels));
    for (harmonics, texels[1..][0..sky_harmonics_order2]) |*harmonic, texel| harmonic.* = texel[0..3].*;
}

/// The walks per probe, which the validation tools report.
pub fn probeWalks(mode: *CloudBench) u32 {
    return mode.field.walks;
}

/// Deletes what ProbeCache holds for the present settings and bakes the probes anew.
pub fn resetProbes(mode: *CloudBench) void {
    if (mode.probe_field != .cache) return;
    const key = mode.field.probe_key orelse return;
    const probes = mode.field.probes orelse return;
    var buffer: ProbeCache.PathBuffer = undefined;
    const data = mode.data.?;
    ProbeCache.delete(data.io, data.dir, ProbeCache.cachePath(&buffer, key.cache, mode.cacheVolumes(&key, &probes))) catch |err| log.warn("probes not deleted: {t}", .{err});
    mode.field.walks = 0;
    mode.field.cached_walks = 0;
}

/// How far the probes' bake has come, from 0 to 1, or null while it is not running.
pub fn bakeProgress(mode: *const CloudBench) ?f32 {
    const field = &mode.field;
    if (field.walks >= field.walk_limit) return null;
    return @as(f32, @floatFromInt(field.walks)) / @as(f32, @floatFromInt(field.walk_limit));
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

/// The probes in the box of the config's volume `slot`, their spacing at its surface,
/// and the field's walks, for display, or null for a slot without a volume.
pub const VolumeStatus = struct { probes: u32, spacing: f32, walks: u32 };

pub fn volumeStatus(mode: *const CloudBench, slot: u32) ?VolumeStatus {
    const index = for (mode.volumes, 0..) |volume, index| {
        if (volume.slot == slot) break index;
    } else return null;
    const probes = mode.field.probes orelse return .{ .probes = 0, .spacing = 0, .walks = mode.field.walks };
    var finest: f32 = std.math.floatMax(f32);
    for (mode.volumes) |volume| finest = @min(finest, volume.scale * volume.layout_depths.grid.texel);
    const level = ProbeLayout.floorLevel(mode.volumes[index].scale * mode.volumes[index].layout_depths.grid.texel, finest);
    return .{
        .probes = probes.box_probes[index],
        .spacing = probes.spacing[0] * @as(f32, @floatFromInt(@as(u32, 1) << level)),
        .walks = mode.field.walks,
    };
}

/// Dispatches `kernel` with the bench's globals it declares bound, the probes' to
/// placeholders while there are none.
fn dispatch(
    mode: *const CloudBench,
    kernel: BenchKernel,
    command_list: gpu.CommandList,
    shared: *const Renderer.Shared,
    frame: *const Renderer.Frame,
    groups: [3]u32,
) gpu.Error!void {
    const accumulations = &mode.accumulations.?;
    const probes = &mode.field.probes;
    const placeholders = &mode.placeholders;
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
                .bench_photon_counter => .{ .buffer = mode.photon_counter },
                .bench_probe_sun_ranges => .{ .buffer = mode.sun_ranges },
                .bench_density => .{ .texture = mode.density.texture },
                .bench_majorants => .{ .texture = mode.majorants },
                .bench_sun_least => .{ .texture = mode.sun_least },
                .bench_sun_reach => .{ .texture = mode.sun_reach },
                .blue_noise => .{ .texture = mode.blue_noise },
                .multiple_scattering_lut => .{ .texture = mode.atmosphere.texture },
                .cloud_shadow_map => .{ .texture = mode.cloud_shadow_placeholder },
                .bench_probe_blocks => .{ .buffer = if (probes.*) |filled| filled.blocks else placeholders.leaves },
                .bench_probe_pages => .{ .buffer = if (probes.*) |filled| filled.pages else placeholders.leaves },
                .bench_probe_light => .{ .texture = if (probes.*) |filled| filled.atlas else placeholders.atlas },
                // Only the bake declares these, which runs with probes alone.
                .bench_probe_positions => .{ .buffer = probes.*.?.positions },
                .bench_probe_corners => .{ .buffer = probes.*.?.corners },
                .bench_probe_transfer => .{ .buffer = probes.*.?.transfer },
                .bench_probe_sun_bins, .bench_probe_sun_bins_raw => .{ .buffer = probes.*.?.sun_bins },
                .bench_probe_volumes => .{ .buffer = probes.*.?.volumes },
                .bench_probe_sun => .{ .buffer = probes.*.?.sun },
                .bench_probe_sky => .{ .buffer = probes.*.?.sky },
                .bench_probe_light_values => .{ .buffer = probes.*.?.light },
                .bench_probe_light_target => .{ .texture = probes.*.?.atlas },
                .bench_density_lods => .{ .texture = mode.density_lods },
                .bench_stencil_network => .{ .buffer = mode.stencil_network },
                .bench_sky_network => .{ .buffer = mode.sky_network },
                .bench_sun_depths, .bench_sun_depths_target => .{ .texture = mode.sun_depths },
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
/// DENSITY_LOD_FIRST and DENSITY_LOD_LAST in shaders/clouds/bench_volume.slang: the
/// density's levels, of cells 8 to 128 voxels per axis.
const density_lod_first = 3;
const density_lod_count = 5;

/// A volume's values per cell, on the host until the bench packs them: its majorants
/// at a walk level, or its density's mean at a level.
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

    /// The means of `fine` over cells `factor` times as large per axis as its own.
    fn initMeans(gpa: std.mem.Allocator, cells: [3]u32, fine: []const f16, factor: u32) std.mem.Allocator.Error!CellGrid {
        const coarse_cells = coarserCells(cells, factor);
        const count = @as(usize, coarse_cells[0]) * coarse_cells[1] * coarse_cells[2];
        const sums = try gpa.alloc(f32, count);
        defer gpa.free(sums);
        coarserMeans(cells, fine, factor, coarse_cells, sums);
        const values = try gpa.alloc(f16, count);
        for (values, sums) |*value, sum| value.* = @floatCast(sum);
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

/// Each of `coarse`, a cell `factor` times as large per axis, the mean of the values of
/// `fine` it covers, air past the grid's end.
fn coarserMeans(cells: [3]u32, fine: []const f16, factor: u32, coarse_cells: [3]u32, coarse: []f32) void {
    @memset(coarse, 0);
    for (0..cells[2]) |z| for (0..cells[1]) |y| {
        const row = fine[cells[0] * (y + cells[1] * z) ..][0..cells[0]];
        const coarse_row = coarse[coarse_cells[0] * (y / factor + coarse_cells[1] * (z / factor)) ..][0..coarse_cells[0]];
        for (row, 0..) |value, x| coarse_row[x / factor] += value;
    };
    const cell_voxels: f32 = @floatFromInt(factor * factor * factor);
    for (coarse) |*mean| mean.* /= cell_voxels;
}

test "coarserMeans averages the cells each covers, air past the grid's end" {
    var coarse: [2]f32 = undefined;
    coarserMeans(.{ 3, 1, 1 }, &.{ 0.25, 0.75, 1 }, 2, .{ 2, 1, 1 }, &coarse);
    try std.testing.expectEqualSlices(f32, &.{ 0.125, 0.125 }, &coarse);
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
