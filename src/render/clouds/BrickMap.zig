//! The clouds' density on the GPU (shaders/clouds/brick_map.slang): cascades of bricks
//! about the camera, each a table of what its bricks hold, and a pool of voxels for
//! the bricks a cloud's surface may cross. shaders/modes/cloud_bricks.slang's kernels
//! make all of it anew each frame from the frame's spheres (`build`), which they first
//! list by the cells of the cascades they lie in (shaders/clouds/sphere_lists.slang).
//! A frame makes every brick, or keeps those of earlier frames, their voxels and
//! their slots of the pool, as clouds move slowly, and makes only those a cascade's
//! box moved onto, those that came into view, and a slab of each cascade in turn
//! (`follow`); the lists are made anew each
//! frame.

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
occ: gpu.Buffer,
rows: gpu.Buffer,
cursor: gpu.Buffer,
slots: gpu.Buffer,
/// The slots given up, a stack that a frame's claims take from before the slots no
/// brick has held.
free: gpu.Buffer,
/// The slots a frame fills: those its claims gave, and those of kept bricks that came
/// into view.
fresh: gpu.Buffer,
/// Per slot, how many scales of billows its brick was filled with.
detail: gpu.Buffer,
list_heads: gpu.Buffer,
list_cells: gpu.Buffer,
list_spheres: gpu.Buffer,
/// The groups of the kernels a group to a slot, over every slot handed out, and of the
/// fill, over `fresh`.
arguments: gpu.Buffer,
fill_arguments: gpu.Buffer,
/// The groups of bricks the frame's spheres marked, their per-group unclaimed brick
/// counts, the compact dirty-cascade live slot list, multi-entry indirect dispatch args,
/// and a tiny host-readable ring buffer for zero-stall pending-group backpressure.
marked_groups: gpu.Buffer,
pending_counts: gpu.Buffer,
claim_arguments: gpu.Buffer,
sun_slots: gpu.Buffer,
indirect: gpu.Buffer,
pending_readback: gpu.Buffer,
voxels: gpu.Texture,
/// Per slot, the most its brick's density reads (`bound`).
bounds: gpu.Buffer,
/// Lazily allocated sphere-light / light-network textures (null in default view_network mode),
/// with 1x1x1 placeholders for bindings.
light: ?gpu.Texture,
falloff: ?gpu.Texture,
light_placeholder: gpu.Texture,
falloff_placeholder: gpu.Texture,
/// Pool dimensions kept for lazy allocation of `light` / `falloff`.
pool_side: u32,
pool_depth: u32,
/// The clouds' shadows on the air, and the heights the clouds reach
/// (shaders/modes/cloud_sun.slang's `trace_lines`).
sun_shadows: gpu.Texture,
sun_shadow_band: gpu.Buffer,
/// Per slot, its brick's mean density and mean sun's beam; and the clouds' density and
/// the sun's beam blurred at every scale (shaders/clouds/brick_map.slang's
/// `brick_means`, `brick_sunlit` and `brick_pyramid`), with the kernels that make the
/// beams and the pyramid, in `pyramid_entries`' order.
means: gpu.Buffer,
sunlit: gpu.Buffer,
sunlit_kernel: CloudBench.Kernel,
pyramid: gpu.Texture,
pyramid_kernels: [pyramid_entries.len]CloudBench.Kernel,
/// The sun's depths traced a line at a time (shaders/clouds/brick_map.slang's
/// `brick_traced` and `traced_lines`), which lines the slots' bricks hold this frame and
/// which of a slot's the trace wrote, and the kernels that mark, trace and fill them.
traced: gpu.Texture,
traced_lines: gpu.Texture,
kept_traced_lines: gpu.Texture,
traced_handoff: gpu.Texture,
traced_marks: gpu.Buffer,
traced_written: gpu.Buffer,
trace_kernels: [trace_steps.len]CloudBench.Kernel,
propagate_marks_kernel: CloudBench.Kernel,
keep_traced_lines_kernel: CloudBench.Kernel,
shift_traced_lines_kernel: CloudBench.Kernel,
/// The kernels that make the bricks, in `steps`' order (`fill_bricks` compiled on first use).
kernels: [steps.len]?CloudBench.Kernel,
/// Strip and slab clearing kernels for toroidal incremental updates.
clear_strip_kernel: CloudBench.Kernel,
clear_slab_kernel: CloudBench.Kernel,
/// Cold-build pool overflow drain kernels (no-op indirects when Pass 1 fits in the pool).
begin_drain_kernel: CloudBench.Kernel,
count_bricks_drain_kernel: CloudBench.Kernel,
/// `fill_bricks` for a cumulus sky, a thread to a run of samples.
cumulus_fill: CloudBench.Kernel,
bounds_kernel: ?CloudBench.Kernel,
/// The previous build updated every collision bound its voxels needed.
bounds_valid: bool = false,
/// Base cascade-0 brick edge from Settings (before dynamic FOV/altitude scaling).
base_edge: f32,
/// Target FOV/altitude scale tier (-1 = 0.7x, 0 = 1x, +1 = 2x).
edge_shift: i8,
/// Current per-cascade scale tier so `edge_shift` transitions one cascade at a time.
cascade_edge_shift: [uniforms.brick_cascades_max]i8,
/// Pacing frames remaining before transitioning the next fine cascade on `edge_shift`.
edge_transition_cooldown: u32,
/// Whether the bricks may be kept: false before any are made, and where the last
/// frame left out the bricks that the cascade before each covers.
placed: bool,
/// The slab the next frame that keeps bricks makes.
slab: u32,
/// Remaining periodic slab frames needed to sweep a cloud/billow parameter change.
slab_sweep_remaining: u32,
/// Camera xz when the last distance-dependent horizon refresh began.
horizon_anchor: [2]f32 = .{ 0, 0 },
/// Whether any cascade had bricks invalidated/made this frame (gates release/clear/mark).
any_made: bool,
/// Last sun direction + extinction baked into `brick_traced`, for dirty cascade tracking.
last_sun: ?[4]f32,
last_sun_changed: bool,
/// Last snapped sun-lattice origin per cascade (in traced-line units) for incremental shift.
last_sun_origin: [uniforms.brick_cascades_max][2]i32,
/// Monotonic frame sequence number for non-blocking GPU pending-group readback.
frame_seq: u32,
/// Frame sequence of the most recent shift / edge-transition / slab invalidation.
last_made_seq: u32,
/// Latest frame sequence and remaining pending groups reported back from the GPU.
completed_seq: u32,
completed_pending: u32,

/// Extended `brick_cursor` word count (first 8 words match `Usage`).
const cursor_words = 36;
const cursor_pending_remaining = 29;
const pending_ring = 16;
/// Word offsets inside `indirect` (matching IND_* in shaders/modes/cloud_bricks.slang).
const ind_words = 108;
const ind_scatter_pending = 0;
const ind_count_pending = 3;
const ind_clear_lists = 6;
const ind_sphere_lists = 9;
const ind_place_lists = 12;
const ind_collect_sun_slots = 15;
const ind_sun_slots = 18;
const ind_sun_trace = 21;
const ind_pyramid_base = 24;
const ind_pyramid_cover = 48;
const ind_pyramid_halve_base = 72;
const ind_collect_pending = 96;
const ind_drain_fill = 99;
const ind_sun_trace_far = 102;
pub const ind_sky_probes = 105;
const build_flag_force_lists: u32 = 1 << 0;
const build_flag_any_made: u32 = 1 << 1;

/// BRICK_SAMPLES, GROUP_BRICKS, LIST_LEVELS and REACHING_MAX in the shaders.
const brick_samples = 9;
const group_bricks = 8;
const list_levels = 4;
pub const brick_spheres_max = 1024;
/// LIGHT_SAMPLES in shaders/clouds/brick_map.slang.
const light_samples = 3;
/// The rays past a cascade's box on each side of its lattice: those a brick at the
/// box's edge reads beside it, and one for the rounding down of the first.
const sun_ray_margin = 3;
/// SHADOW_LINE_RAYS and SHADOW_SLICES in shaders/clouds/brick_map.slang.
const shadow_line_rays = brick_samples - 1;
const shadow_slices = 16;

/// shaders/modes/cloud_bricks.slang's entries that make the pyramid.
const pyramid_entries = [_][*:0]const u8{ "base_pyramid", "cover_pyramid", "halve_pyramid" };

const trace_steps = [_]struct { entry: [*:0]const u8, over: enum { slots, lines }, lap: []const u8 }{
    .{ .entry = "mark_traced", .over = .slots, .lap = "sun: mark" },
    .{ .entry = "trace_lines", .over = .lines, .lap = "sun: trace" },
    .{ .entry = "fill_traced", .over = .slots, .lap = "sun: fill" },
};

comptime {
    assert(1 << (list_levels - 1) == group_bricks);
}

const steps = [_]struct {
    entry: [*:0]const u8,
    over: enum {
        once,
        pool_made,
        clear_made,
        spheres_made,
        all_groups,
        ind_scatter,
        ind_count_pending,
        claims,
        pool,
        ind_clear_lists,
        ind_lists,
        ind_place_lists,
        fresh,
        filled,
        ind_collect_sun,
    },
    lap: ?[]const u8,
}{
    .{ .entry = "begin_bricks", .over = .once, .lap = null },
    .{ .entry = "release_bricks", .over = .pool_made, .lap = "bricks: release" },
    .{ .entry = "clear_cascade", .over = .clear_made, .lap = "bricks: clear" },
    .{ .entry = "mark_bricks", .over = .spheres_made, .lap = "bricks: mark" },
    .{ .entry = "collect_pending_groups", .over = .all_groups, .lap = null },
    .{ .entry = "prefix_pending_groups", .over = .once, .lap = null },
    .{ .entry = "scatter_pending_groups", .over = .ind_scatter, .lap = null },
    .{ .entry = "count_pending_bricks", .over = .ind_count_pending, .lap = null },
    .{ .entry = "count_claims", .over = .once, .lap = null },
    .{ .entry = "claim_bricks", .over = .claims, .lap = "bricks: claim" },
    .{ .entry = "prepare_review", .over = .once, .lap = null },
    .{ .entry = "review_bricks", .over = .pool, .lap = "bricks: review" },
    .{ .entry = "count_bricks", .over = .once, .lap = null },
    .{ .entry = "clear_lists", .over = .ind_clear_lists, .lap = null },
    .{ .entry = "count_lists", .over = .ind_lists, .lap = "lists: count" },
    .{ .entry = "prepare_place_lists", .over = .once, .lap = null },
    .{ .entry = "place_lists", .over = .ind_place_lists, .lap = "lists: place" },
    .{ .entry = "fill_lists", .over = .ind_lists, .lap = "lists: fill" },
    .{ .entry = "fill_bricks", .over = .fresh, .lap = "bricks: fill" },
    .{ .entry = "fill_faces", .over = .filled, .lap = "bricks: faces" },
    .{ .entry = "collect_sun_slots", .over = .ind_collect_sun, .lap = null },
    .{ .entry = "prepare_sun_args", .over = .once, .lap = null },
};

pub const Settings = struct {
    /// Horizontal bricks (x and z) of a cascade, a power of two and multiple of four groups.
    bricks: u32,
    /// Vertical bricks (y) of a cascade, a power of two <= `bricks` and multiple of four groups.
    bricks_y: u32,
    cascades: u32,
    /// The edge of the first cascade's bricks, in the frame the spheres are in.
    edge: f32,
    /// The pool's slots along x and y, and along z.
    pool_side: u32,
    pool_depth: u32,
    /// The words of the spheres' lists: a word to each listing of a sphere in a cell,
    /// and one to each cell that lists any.
    list_words: u32,
};

/// The globals of shaders/clouds/brick_map.slang and modes/cloud_bricks.slang, named
/// as declared there.
pub const Global = enum {
    bricks,
    brick_table,
    brick_table_target,
    brick_groups,
    brick_groups_target,
    brick_occ,
    brick_occ_target,
    brick_rows,
    brick_rows_target,
    brick_cursor,
    brick_slots,
    brick_free,
    brick_fresh,
    brick_detail,
    list_heads,
    list_heads_target,
    list_spheres,
    list_cells_target,
    list_spheres_target,
    brick_arguments,
    brick_fill_arguments,
    brick_marked_groups,
    brick_pending_counts,
    brick_claim_arguments,
    brick_sun_slots,
    brick_indirect,
    brick_voxels,
    brick_voxels_target,
    brick_bounds,
    brick_bounds_target,
    brick_light,
    brick_light_target,
    brick_falloff,
    brick_falloff_target,
    sun_shadows,
    sun_shadows_target,
    sun_shadow_band,
    sun_shadow_band_target,
    brick_means,
    brick_means_target,
    brick_sunlit,
    brick_sunlit_target,
    brick_pyramid,
    brick_pyramid_target,
    brick_traced,
    brick_traced_target,
    traced_lines,
    traced_lines_target,
    traced_lines_kept,
    traced_handoff,
    traced_handoff_target,
    traced_marks,
    traced_written,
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
    assert(settings.bricks % (4 * group_bricks) == 0 and std.math.isPowerOfTwo(settings.bricks));
    assert(settings.bricks_y % (4 * group_bricks) == 0 and std.math.isPowerOfTwo(settings.bricks_y) and settings.bricks_y <= settings.bricks);
    assert(settings.cascades > 0 and settings.cascades <= uniforms.brick_cascades_max);
    const slot_count = settings.pool_side * settings.pool_side * settings.pool_depth;
    const table = try initBuffer(device, tableLength(settings.bricks, settings.bricks_y, settings.cascades), .{}, "cloud brick table");
    errdefer table.deinit();
    const groups = try initBuffer(device, tableLength(settings.bricks / group_bricks, settings.bricks_y / group_bricks, settings.cascades), .{}, "cloud brick groups");
    errdefer groups.deinit();
    const occ = try initBuffer(device, tableLength(settings.bricks / group_bricks, settings.bricks_y / group_bricks, settings.cascades) * 16, .{}, "cloud brick occupancy");
    errdefer occ.deinit();
    const rows = try initBuffer(device, 2 * settings.cascades, .{}, "cloud brick rows");
    errdefer rows.deinit();
    const cursor = try initBuffer(device, cursor_words, .{ .copy_source = true }, "cloud brick cursor");
    errdefer cursor.deinit();
    const slots = try initBuffer(device, slot_count, .{}, "cloud brick slots");
    errdefer slots.deinit();
    const free = try initBuffer(device, slot_count, .{}, "cloud brick slots given up");
    errdefer free.deinit();
    const fresh = try initBuffer(device, slot_count, .{}, "cloud brick slots to fill");
    errdefer fresh.deinit();
    const detail = try initBuffer(device, slot_count, .{}, "cloud brick billow scales");
    errdefer detail.deinit();
    const list_heads = try initBuffer(device, listCells(settings.bricks, settings.bricks_y, settings.cascades), .{}, "cloud sphere list heads");
    errdefer list_heads.deinit();
    const list_cells = try initBuffer(device, listedCells(settings.list_words), .{}, "cloud sphere list cells");
    errdefer list_cells.deinit();
    const list_spheres = try initBuffer(device, settings.list_words, .{}, "cloud sphere lists");
    errdefer list_spheres.deinit();
    const arguments = try initBuffer(device, 3, .{ .indirect_arguments = true }, "cloud brick arguments");
    errdefer arguments.deinit();
    const fill_arguments = try initBuffer(device, 3, .{ .indirect_arguments = true }, "cloud brick fill arguments");
    errdefer fill_arguments.deinit();
    const marked_groups = try initBuffer(device, tableLength(settings.bricks / group_bricks, settings.bricks_y / group_bricks, settings.cascades), .{}, "cloud brick groups marked");
    errdefer marked_groups.deinit();
    const pending_counts = try initBuffer(device, tableLength(settings.bricks / group_bricks, settings.bricks_y / group_bricks, settings.cascades), .{}, "cloud brick pending counts");
    errdefer pending_counts.deinit();
    const claim_arguments = try initBuffer(device, 3, .{ .indirect_arguments = true }, "cloud brick claim arguments");
    errdefer claim_arguments.deinit();
    const sun_slots = try initBuffer(device, slot_count, .{}, "cloud brick sun slots");
    errdefer sun_slots.deinit();
    const indirect = try initBuffer(device, ind_words, .{ .indirect_arguments = true }, "cloud brick indirect arguments");
    errdefer indirect.deinit();
    const pending_readback: gpu.Buffer = try .init(device, .{
        .size = pending_ring * 2 * @sizeOf(u32),
        .element_size = 0,
        .usage = .{ .copy_destination = true },
        .memory = .readback,
        .label = "cloud brick pending readback",
    }, null);
    errdefer pending_readback.deinit();
    if (pending_readback.map(device)) |bytes| {
        @memset(bytes, 0);
        pending_readback.unmap(device) catch {};
    } else |_| {}
    const voxels_w = settings.pool_side * brick_samples;
    const raw_voxels_depth = settings.pool_depth * brick_samples;
    const raw_voxels_bytes = @as(u64, voxels_w) * voxels_w * raw_voxels_depth;
    // Pad large voxel pools past 1 GiB so the Vulkan driver backs them with 2 MB pages
    // rather than 64 KB pages, avoiding L2 TLB thrashing when slots span the full pool.
    const voxels_depth: u32 = if (raw_voxels_bytes >= (256 << 20) and raw_voxels_bytes < (1 << 30))
        @intCast(std.mem.alignForward(u64, std.math.divCeil(u64, 1 << 30, @as(u64, voxels_w) * voxels_w) catch unreachable, 64))
    else
        raw_voxels_depth;
    const voxels: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .r8_unorm,
        .width = voxels_w,
        .height = voxels_w,
        .depth_or_layers = voxels_depth,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud brick voxels",
    });
    errdefer voxels.deinit();
    const bounds = try initBuffer(device, slot_count, .{}, "cloud brick bounds");
    errdefer bounds.deinit();
    const light_placeholder: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rgba16_float,
        .width = 1,
        .height = 1,
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud brick light placeholder",
    });
    errdefer light_placeholder.deinit();
    const falloff_placeholder: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rg16_float,
        .width = 1,
        .height = 1,
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud brick falloff placeholder",
    });
    errdefer falloff_placeholder.deinit();
    // A cascade's box spans its diagonal in voxels across the sun at most.
    const w_vox: f64 = @floatFromInt(settings.bricks * (brick_samples - 1));
    const h_vox: f64 = @floatFromInt(settings.bricks_y * (brick_samples - 1));
    const box_rays: u32 = @intFromFloat(@ceil(@sqrt(2.0 * w_vox * w_vox + h_vox * h_vox)));
    const ray_side = std.mem.alignForward(u32, box_rays + 2 * sun_ray_margin + shadow_line_rays, 8);
    const shadow_side = ray_side / shadow_line_rays;
    const sun_shadows: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rg16_float,
        .width = shadow_side,
        .height = shadow_side,
        // All cumulus slices first, then one cirrus transmission plane per cascade.
        .depth_or_layers = settings.cascades * (shadow_slices + 1),
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud shadows on the air",
    });
    errdefer sun_shadows.deinit();
    const sun_shadow_band = try initBuffer(device, 2, .{}, "cloud heights");
    errdefer sun_shadow_band.deinit();
    const means = try initBuffer(device, slot_count, .{}, "cloud brick means");
    errdefer means.deinit();
    const sunlit = try initBuffer(device, slot_count, .{}, "cloud brick sun beams");
    errdefer sunlit.deinit();
    const sunlit_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_sun", "sunlit_bricks", &.{});
    errdefer sunlit_kernel.deinit();
    const traced: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .r16_float,
        .width = settings.pool_side * trace_lines,
        .height = settings.pool_side * trace_lines,
        .depth_or_layers = settings.pool_depth * trace_depths,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud brick traced sun depths",
    });
    errdefer traced.deinit();
    const line_side = ray_side / trace_spacing;
    const traced_lines: gpu.Texture = try .init(device, .{
        .kind = .@"2d_array",
        .format = .r16_float,
        .width = line_side,
        .height = line_side,
        .depth_or_layers = settings.cascades,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud traced sun lines' whole depths",
    });
    errdefer traced_lines.deinit();
    const kept_traced_lines: gpu.Texture = try .init(device, .{
        .kind = .@"2d",
        .format = .r16_float,
        .width = line_side,
        .height = line_side,
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud traced sun lines kept",
    });
    errdefer kept_traced_lines.deinit();
    const traced_handoff: gpu.Texture = try .init(device, .{
        .kind = .@"2d_array",
        .format = .rgba16_float,
        .width = line_side / 2,
        .height = line_side,
        .depth_or_layers = @max(settings.cascades - 1, 1),
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud traced sun cascade handoff",
    });
    errdefer traced_handoff.deinit();
    const traced_marks = try initBuffer(device, @as(u64, line_side) * line_side * settings.cascades, .{}, "cloud traced sun lines marked");
    errdefer traced_marks.deinit();
    const traced_written = try initBuffer(device, slot_count * trace_written_stride, .{}, "cloud brick traced lines written");
    errdefer traced_written.deinit();
    var trace_kernels: [trace_steps.len]CloudBench.Kernel = undefined;
    var trace_made: usize = 0;
    errdefer for (trace_kernels[0..trace_made]) |kernel| kernel.deinit();
    for (&trace_kernels, trace_steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_sun", step.entry, &.{});
        trace_made += 1;
    }
    const propagate_marks_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_sun", "propagate_marks", &.{});
    errdefer propagate_marks_kernel.deinit();
    const keep_traced_lines_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_sun", "keep_traced_lines", &.{});
    errdefer keep_traced_lines_kernel.deinit();
    const shift_traced_lines_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_sun", "shift_traced_lines", &.{});
    errdefer shift_traced_lines_kernel.deinit();
    const pyramid: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rg16_float,
        .width = 2 * settings.bricks,
        .height = settings.bricks_y,
        .depth_or_layers = settings.bricks * settings.cascades,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud density pyramid",
    });
    errdefer pyramid.deinit();
    var pyramid_kernels: [pyramid_entries.len]CloudBench.Kernel = undefined;
    var pyramid_compiled: usize = 0;
    errdefer for (pyramid_kernels[0..pyramid_compiled]) |kernel| kernel.deinit();
    for (&pyramid_kernels, pyramid_entries) |*kernel, entry| {
        kernel.* = try .init(device, "modes/cloud_bricks", entry, &.{});
        pyramid_compiled += 1;
    }
    var kernels: [steps.len]?CloudBench.Kernel = @splat(null);
    errdefer for (kernels) |maybe| if (maybe) |kernel| kernel.deinit();
    for (&kernels, steps) |*kernel, step| {
        // Cumulus skies use `cumulus_fill`, so defer `fill_bricks` until a non-cumulus scene needs it.
        if (step.over == .fresh) continue;
        kernel.* = try .init(device, "modes/cloud_bricks", step.entry, &.{});
    }
    const cumulus_fill: CloudBench.Kernel = try .init(device, "modes/cloud_bricks", "fill_cumulus_bricks", &.{});
    errdefer cumulus_fill.deinit();
    const clear_strip_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_bricks", "clear_strip", &.{});
    errdefer clear_strip_kernel.deinit();
    const clear_slab_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_bricks", "clear_slab", &.{});
    errdefer clear_slab_kernel.deinit();
    const begin_drain_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_bricks", "begin_drain_pass", &.{});
    errdefer begin_drain_kernel.deinit();
    const count_bricks_drain_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_bricks", "count_bricks_drain", &.{});
    errdefer count_bricks_drain_kernel.deinit();
    return .{
        .shared = .{
            .size = .{ settings.bricks, settings.cascades, slot_count, settings.pool_side },
            .extent = .{ settings.bricks, settings.bricks_y, settings.bricks, 0 },
            .lists = .{ settings.list_words, listedCells(settings.list_words), ray_side, 0 },
            .refresh = .{ 0, 1, 0, 1 },
            .edge = .{ settings.edge, 0, 0, 0 },
            .texel = .{
                1 / @as(f32, @floatFromInt(voxels.desc.width)),
                1 / @as(f32, @floatFromInt(voxels.desc.height)),
                1 / @as(f32, @floatFromInt(voxels.desc.depth_or_layers)),
                0,
            },
            .corners = @splat(@splat(0)),
            .sun_across = @splat(@splat(0)),
            .sun_corners = @splat(@splat(0)),
            .shifts = @splat(.{ 0, 0, 0, 1 }),
            .origins = @splat(@splat(0)),
        },
        .table = table,
        .groups = groups,
        .occ = occ,
        .rows = rows,
        .cursor = cursor,
        .slots = slots,
        .free = free,
        .fresh = fresh,
        .detail = detail,
        .list_heads = list_heads,
        .list_cells = list_cells,
        .list_spheres = list_spheres,
        .arguments = arguments,
        .fill_arguments = fill_arguments,
        .marked_groups = marked_groups,
        .pending_counts = pending_counts,
        .claim_arguments = claim_arguments,
        .sun_slots = sun_slots,
        .indirect = indirect,
        .pending_readback = pending_readback,
        .voxels = voxels,
        .bounds = bounds,
        .light = null,
        .falloff = null,
        .light_placeholder = light_placeholder,
        .falloff_placeholder = falloff_placeholder,
        .pool_side = settings.pool_side,
        .pool_depth = settings.pool_depth,
        .sun_shadows = sun_shadows,
        .sun_shadow_band = sun_shadow_band,
        .means = means,
        .sunlit = sunlit,
        .sunlit_kernel = sunlit_kernel,
        .traced = traced,
        .traced_lines = traced_lines,
        .kept_traced_lines = kept_traced_lines,
        .traced_handoff = traced_handoff,
        .traced_marks = traced_marks,
        .traced_written = traced_written,
        .trace_kernels = trace_kernels,
        .propagate_marks_kernel = propagate_marks_kernel,
        .keep_traced_lines_kernel = keep_traced_lines_kernel,
        .shift_traced_lines_kernel = shift_traced_lines_kernel,
        .pyramid = pyramid,
        .pyramid_kernels = pyramid_kernels,
        .kernels = kernels,
        .clear_strip_kernel = clear_strip_kernel,
        .clear_slab_kernel = clear_slab_kernel,
        .begin_drain_kernel = begin_drain_kernel,
        .count_bricks_drain_kernel = count_bricks_drain_kernel,
        .cumulus_fill = cumulus_fill,
        .bounds_kernel = null,
        .base_edge = settings.edge,
        .edge_shift = 0,
        .cascade_edge_shift = @splat(0),
        .edge_transition_cooldown = 0,
        .placed = false,
        .slab = 0,
        .slab_sweep_remaining = 0,
        .any_made = true,
        .last_sun = null,
        .last_sun_changed = true,
        .last_sun_origin = @splat(.{ 0, 0 }),
        .frame_seq = 0,
        .last_made_seq = 0,
        .completed_seq = 0,
        .completed_pending = 0,
    };
}

/// Allocates `light` and `falloff` textures on first use (only needed by sphere_light / light_network).
pub fn ensureLight(map: *BrickMap, device: gpu.Device) gpu.Error!void {
    if (map.light != null) return;
    const light: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rgba16_float,
        .width = map.pool_side * light_samples,
        .height = map.pool_side * light_samples,
        .depth_or_layers = map.pool_depth * light_samples,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud brick light",
    });
    errdefer light.deinit();
    const falloff: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rg16_float,
        .width = map.pool_side * light_samples,
        .height = map.pool_side * light_samples,
        .depth_or_layers = map.pool_depth * light_samples,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud brick light falloff",
    });
    map.light = light;
    map.falloff = falloff;
}

/// The entries of a table of `cascades` boxes of `side` x `height` x `side`.
fn tableLength(side: u32, height: u32, cascades: u32) u64 {
    return @as(u64, side) * height * side * cascades;
}

/// The cells that may list any sphere: a list takes two words at the least, its count
/// and a sphere.
fn listedCells(list_words: u32) u32 {
    return list_words / 2;
}

/// The cells of the spheres' lists: every cascade's bricks, and its cells of twice the
/// edge level by level up to a group's.
fn listCells(bricks: u32, bricks_y: u32, cascades: u32) u64 {
    var cells: u64 = 0;
    for (0..list_levels) |level| cells += tableLength(bricks >> @intCast(level), bricks_y >> @intCast(level), cascades);
    return cells;
}

/// TRACE_SPACING, TRACE_LINES and TRACE_DEPTHS in shaders/clouds/brick_map.slang, and
/// TRACE_WRITTEN_WORDS in shaders/modes/cloud_sun.slang.
const trace_spacing = 2;
const trace_lines = 9;
const trace_depths = 8;
const trace_written_words = (trace_lines * trace_lines + 31) / 32;
const trace_written_stride = trace_written_words;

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
    map.count_bricks_drain_kernel.deinit();
    map.begin_drain_kernel.deinit();
    map.clear_slab_kernel.deinit();
    map.clear_strip_kernel.deinit();
    if (map.bounds_kernel) |k| k.deinit();
    map.cumulus_fill.deinit();
    for (map.kernels) |maybe| if (maybe) |kernel| kernel.deinit();
    for (map.pyramid_kernels) |kernel| kernel.deinit();
    map.pyramid.deinit();
    map.sunlit_kernel.deinit();
    map.sunlit.deinit();
    map.shift_traced_lines_kernel.deinit();
    map.keep_traced_lines_kernel.deinit();
    map.propagate_marks_kernel.deinit();
    for (map.trace_kernels) |kernel| kernel.deinit();
    map.traced_written.deinit();
    map.traced_marks.deinit();
    map.traced_handoff.deinit();
    map.kept_traced_lines.deinit();
    map.traced_lines.deinit();
    map.traced.deinit();
    map.means.deinit();
    map.sun_shadow_band.deinit();
    map.sun_shadows.deinit();
    map.falloff_placeholder.deinit();
    map.light_placeholder.deinit();
    if (map.falloff) |t| t.deinit();
    if (map.light) |t| t.deinit();
    map.bounds.deinit();
    map.voxels.deinit();
    map.pending_readback.deinit();
    map.indirect.deinit();
    map.sun_slots.deinit();
    map.claim_arguments.deinit();
    map.pending_counts.deinit();
    map.marked_groups.deinit();
    map.fill_arguments.deinit();
    map.arguments.deinit();
    map.list_spheres.deinit();
    map.list_cells.deinit();
    map.list_heads.deinit();
    map.detail.deinit();
    map.fresh.deinit();
    map.free.deinit();
    map.slots.deinit();
    map.cursor.deinit();
    map.rows.deinit();
    map.occ.deinit();
    map.groups.deinit();
    map.table.deinit();
}

/// What a frame sees from `camera`: `forward`, `right` and `up` are unit, and a point a
/// unit of depth along `forward` is seen within `half_width` along `right` and
/// `half_height` along `up`.
pub const View = struct {
    forward: [3]f32,
    right: [3]f32,
    up: [3]f32,
    half_width: f32,
    half_height: f32,

    /// Rotation-invariant horizontal geometry of the frustum per unit depth along `forward`:
    /// `f_xz` is the horizontal length of `forward`; `r_max` is the largest horizontal
    /// radius of any of the four corner rays from `forward`; `widest_inv` is the exact
    /// yaw-invariant upper bound on horizontal box width per unit depth.
    fn horizontalSpread(view: View) struct { f_xz: f64, r_max: f64, widest_inv: f64 } {
        const fx: f64 = view.forward[0];
        const fz: f64 = view.forward[2];
        const f_xz = @sqrt(fx * fx + fz * fz);
        var r_max: f64 = 0;
        for ([_]f32{ -view.half_width, view.half_width }) |across| {
            for ([_]f32{ -view.half_height, view.half_height }) |along| {
                const dx: f64 = @as(f64, across) * view.right[0] + @as(f64, along) * view.up[0];
                const dz: f64 = @as(f64, across) * view.right[2] + @as(f64, along) * view.up[2];
                r_max = @max(r_max, @sqrt(dx * dx + dz * dz));
            }
        }
        const widest_inv = @max(@sqrt(f_xz * f_xz + 4.0 * r_max * r_max), 1e-3);
        return .{ .f_xz = f_xz, .r_max = r_max, .widest_inv = widest_inv };
    }

    /// Nearest depth along `forward` (>= 0) where the frustum meets the horizontal
    /// cloud band `[band[0], band[1]]`; 0 when the camera is inside or no ray hits it.
    fn nearCloudDepth(view: View, camera_y: f64, band: [2]f64) f64 {
        if (camera_y >= band[0] and camera_y <= band[1]) return 0;
        var min_dy: f64 = view.forward[1];
        var max_dy: f64 = view.forward[1];
        for ([_]f32{ -view.half_width, view.half_width }) |across| {
            for ([_]f32{ -view.half_height, view.half_height }) |along| {
                const dy: f64 = @as(f64, view.forward[1]) + @as(f64, across) * view.right[1] + @as(f64, along) * view.up[1];
                min_dy = @min(min_dy, dy);
                max_dy = @max(max_dy, dy);
            }
        }
        if (camera_y < band[0]) {
            if (max_dy <= 1e-3) return 0;
            return @min((band[0] - camera_y) / max_dy, 2000.0);
        }
        if (min_dy >= -1e-3) return 0;
        return @min((band[1] - camera_y) / min_dy, 15000.0);
    }
};

/// Has the next frame make every brick.
pub fn forget(map: *BrickMap) void {
    map.placed = false;
    map.slab = 0;
    map.slab_sweep_remaining = 0;
    map.edge_transition_cooldown = 0;
    map.last_sun = null;
    map.last_made_seq = 0;
    map.completed_pending = 0;
}

fn cascadeSlabGrid(cascade: u32, max_z_slabs: u32, budget: u32) struct { z_slabs: u32, x_tiles: u32 } {
    const z_slabs: u32 = if (cascade <= 2)
        @min(max_z_slabs, 16)
    else if (cascade <= 4)
        @min(max_z_slabs, 8)
    else
        @min(max_z_slabs, 4);
    const x_tiles: u32 = if (budget > 0 and budget < 3072 and cascade <= 3)
        4
    else if (budget > 0 and budget < 6144 and cascade <= 2)
        2
    else
        1;
    return .{ .z_slabs = z_slabs, .x_tiles = x_tiles };
}

fn totalSweepSteps(cascades: u32, max_z_slabs: u32, budget: u32) u32 {
    var total: u32 = 0;
    for (0..cascades) |c| {
        const g = cascadeSlabGrid(@intCast(c), max_z_slabs, budget);
        total += g.z_slabs * g.x_tiles;
    }
    return total;
}

fn clampGroupAligned(val: f64, lo: f64, hi: f64, g_edge: f64) f64 {
    const lo_g = @ceil((lo - 1e-6 * g_edge) / g_edge) * g_edge;
    const hi_g = @floor((hi + 1e-6 * g_edge) / g_edge) * g_edge;
    if (lo_g <= hi_g) return std.math.clamp(val, lo_g, hi_g);
    return std.math.clamp(val, lo, hi);
}

/// Non-blocking poll of the GPU's latest `pending_remaining` count.
fn pollPending(map: *BrickMap, device: gpu.Device) void {
    const bytes = map.pending_readback.map(device) catch return;
    defer map.pending_readback.unmap(device) catch {};
    const words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, bytes));
    for (0..pending_ring) |slot| {
        const pending = words[2 * slot];
        const seq = words[2 * slot + 1];
        if (seq > map.completed_seq) {
            map.completed_seq = seq;
            map.completed_pending = pending;
        }
    }
}

fn edgeScale(shift: i8) f32 {
    return if (shift > 0) 2.0 else 1.0;
}

fn cascadeEdge(map: *const BrickMap, cascade: usize) f64 {
    return @as(f64, map.base_edge) * @as(f64, edgeScale(map.cascade_edge_shift[cascade])) * @as(f64, @floatFromInt(@as(u32, 1) << @intCast(cascade)));
}

pub const FollowOptions = struct {
    slabs: ?u32,
    budget: u32,
    wind_active: bool,
    near_grid_radius: f32,
    extinction: f32,
    force_lists: bool,
};

/// Chooses a scale tier (`0` = 1x, `+1` = 2x) for `base_edge` with hysteresis
/// based on altitude distance from the cloud band, doubling horizon reach when
/// high above the clouds without thrashing bricks while flying near the threshold.
fn chooseEdgeShift(current: i8, alt_gap: f64) i8 {
    // Step up to 2x edge (16m voxels) at high altitude (>12km from cloud band).
    if (current > 0) return if (alt_gap < 900.0) 0 else 1;
    if (alt_gap > 1200.0) return 1;
    return 0;
}

/// Places the cascades' boxes and chooses the bricks the frame makes.
/// `cloud_band`, when present, is `[y_min, y_max]` at the bench origin before planet
/// curvature `-dot(xz, xz) / (2 * planet_radius_bench)`.
pub fn follow(map: *BrickMap, device: gpu.Device, camera: [3]f32, sun: [3]f32, view: ?View, cloud_band: ?[2]f64, planet_bench: f64, options: FollowOptions) void {
    map.pollPending(device);
    map.frame_seq = (map.frame_seq + 1) & 0x0fff_ffff;
    if (map.frame_seq == 0) {
        map.frame_seq = 1;
        map.completed_seq = 0;
        map.last_made_seq = 0;
    }
    const ext = map.shared.extent;
    const sides = [3]u32{ ext[0], ext[1], ext[2] };
    const side_xz: f64 = @floatFromInt(ext[0]);
    const side_y: f64 = @floatFromInt(ext[1]);
    const cascades = map.shared.size[1];
    const all_mask: u32 = (@as(u32, 1) << @intCast(cascades)) - 1;
    const slabs = options.slabs;

    const cam_x: f64 = camera[0];
    const cam_y: f64 = camera[1];
    const cam_z: f64 = camera[2];
    const cam_curve = if (planet_bench > 0) (cam_x * cam_x + cam_z * cam_z) / (2.0 * planet_bench) else 0;
    const local_band: ?[2]f64 = if (cloud_band) |b| .{ b[0] - cam_curve, b[1] - cam_curve } else null;

    // Altitude brick edge tier with hysteresis. On kept frames, transition ONE cascade
    // at a time (coarse-to-fine when growing, fine-to-coarse when shrinking) and ONLY
    // once the GPU has drained any pending groups from previous updates.
    const alt_gap: f64 = if (local_band) |band| blk: {
        if (cam_y < band[0]) break :blk band[0] - cam_y;
        if (cam_y > band[1]) break :blk cam_y - band[1];
        break :blk 0;
    } else 0;
    const target_shift = chooseEdgeShift(map.edge_shift, alt_gap);
    map.edge_shift = target_shift;

    const keeps = slabs != null and map.placed;
    const awaiting_report = map.last_made_seq > 0 and map.completed_seq < map.last_made_seq and (map.frame_seq -| map.last_made_seq) < 32;
    const gpu_busy = keeps and (awaiting_report or map.completed_pending > 0);

    var edge_transition_cascade: ?usize = null;
    if (!keeps) {
        for (0..cascades) |c| map.cascade_edge_shift[c] = target_shift;
        map.edge_transition_cooldown = 0;
    } else if (!gpu_busy) {
        if (map.edge_transition_cooldown > 0) {
            map.edge_transition_cooldown -= 1;
        } else {
            // Always shrink inner cascades (fine-to-coarse) before outer ones, and grow
            // outer cascades (coarse-to-fine) before inner ones, preserving `box(c) ⊆ box(c+1)`
            // even if the user reverses zoom direction mid-transition.
            for (0..cascades) |c| {
                if (map.cascade_edge_shift[c] > target_shift) {
                    edge_transition_cascade = c;
                    map.cascade_edge_shift[c] = target_shift;
                    break;
                }
            }
            if (edge_transition_cascade == null) {
                var rev: usize = cascades;
                while (rev > 0) {
                    rev -= 1;
                    if (map.cascade_edge_shift[rev] < target_shift) {
                        edge_transition_cascade = rev;
                        map.cascade_edge_shift[rev] = target_shift;
                        break;
                    }
                }
            }
        }
    }

    // The snapping down takes up to a snap of the box from the side it is on.
    const fitted_xz = side_xz - 2 * group_bricks;
    const fitted_y = side_y - 2 * group_bricks;
    const spread = if (view) |seen| seen.horizontalSpread() else null;
    const t0: f64 = if (view) |seen|
        (if (local_band) |band| seen.nearCloudDepth(cam_y, band) else 0)
    else
        0;
    const anchor_x = if (view) |seen| cam_x + t0 * seen.forward[0] else cam_x;
    const anchor_z = if (view) |seen| cam_z + t0 * seen.forward[2] else cam_z;
    const anchor_curve = if (planet_bench > 0) (anchor_x * anchor_x + anchor_z * anchor_z) / (2.0 * planet_bench) else 0;
    const anchor = [3]f64{
        anchor_x,
        if (cloud_band) |band| 0.5 * (band[0] + band[1]) - anchor_curve else cam_y,
        anchor_z,
    };

    var raw_lows: [uniforms.brick_cascades_max][3]f64 = undefined;
    var wanted: [uniforms.brick_cascades_max][3]f64 = undefined;
    var from_last: u32 = 0;
    while (from_last < cascades) : (from_last += 1) {
        const cascade = cascades - 1 - from_last;
        const edge = map.cascadeEdge(cascade);
        const snap = 2 * group_bricks * edge;
        const box_xz = fitted_xz * edge;
        const box_y = fitted_y * edge;

        var cx: f64 = cam_x;
        var cz: f64 = cam_z;
        if (from_last > 0) {
            if (view) |seen| {
                const sp = spread.?;
                const dt = @max(0.0, (box_xz - 2.0 * sp.r_max * t0) / sp.widest_inv);
                const t_mid = t0 + 0.5 * dt;
                cx = cam_x + t_mid * seen.forward[0];
                cz = cam_z + t_mid * seen.forward[2];
            }
        }
        var raw_y: f64 = cam_y - 0.5 * box_y;
        if (cloud_band) |band| {
            const c_curve = if (planet_bench > 0) (cx * cx + cz * cz) / (2.0 * planet_bench) else 0;
            const lo = band[0] - c_curve;
            const hi = band[1] - c_curve;
            const band_h = hi - lo;
            raw_y = if (box_y >= band_h)
                0.5 * (lo + hi) - 0.5 * box_y
            else
                lo;
        }
        const raw_xyz = [3]f64{ cx - 0.5 * box_xz, raw_y, cz - 0.5 * box_xz };

        for (&wanted[cascade], &raw_lows[cascade], raw_xyz, sides, 0..) |*lowest, *raw_out, raw_in, axis_bricks, axis| {
            var raw = raw_in;
            var low = @floor(raw / snap) * snap;
            if (from_last > 0) {
                const outer = wanted[cascade + 1][axis];
                const outer_span = @as(f64, @floatFromInt(axis_bricks)) * map.cascadeEdge(cascade + 1);
                const own_span = @as(f64, @floatFromInt(axis_bricks)) * edge;
                const hi_bound = outer + @max(0.0, outer_span - own_span);
                low = clampGroupAligned(low, outer, hi_bound, group_bricks * edge);
                raw = std.math.clamp(raw, outer, hi_bound);
            }
            raw_out.* = raw;
            lowest.* = low;
        }
    }

    var any_shifted = false;
    var need_slab = false;
    if (keeps) {
        const count = slabs.?;
        assert(std.math.isPowerOfTwo(count) and count * group_bricks <= sides[2]);
        const max_step: i32 = 2 * group_bricks;

        if (gpu_busy) {
            // Drain pending groups from the single active cascade before shifting or
            // invalidating anything else, guaranteeing at most 1-level fallback everywhere.
            for (0..cascades) |cascade| {
                map.shared.shifts[cascade] = .{ 0, 0, 0, 0 };
                for (0..3) |axis| wanted[cascade][axis] = map.shared.corners[cascade][axis];
            }
        } else if (edge_transition_cascade) |tc| {
            // Transition this single cascade cleanly to its new scale tier; leave all others intact.
            for (0..cascades) |cascade| {
                if (cascade == tc) {
                    map.shared.shifts[cascade] = .{ 0, 0, 0, 1 };
                    // Clamp transitioned corner inside actual current outer box if applicable.
                    if (cascade + 1 < cascades) {
                        const outer = map.shared.corners[cascade + 1];
                        const outer_edge = map.cascadeEdge(cascade + 1);
                        const own_edge = map.cascadeEdge(cascade);
                        for (0..3) |axis| {
                            const outer_span = @as(f64, @floatFromInt(sides[axis])) * outer_edge;
                            const own_span = @as(f64, @floatFromInt(sides[axis])) * own_edge;
                            wanted[cascade][axis] = clampGroupAligned(wanted[cascade][axis], outer[axis], outer[axis] + @max(0.0, outer_span - own_span), group_bricks * own_edge);
                        }
                    }
                    any_shifted = true;
                } else {
                    map.shared.shifts[cascade] = .{ 0, 0, 0, 0 };
                    for (0..3) |axis| wanted[cascade][axis] = map.shared.corners[cascade][axis];
                }
            }
        } else {
            var desired_shifts: [uniforms.brick_cascades_max][4]i32 = @splat(.{ 0, 0, 0, 0 });
            var priority_score: [uniforms.brick_cascades_max]f64 = @splat(-1);
            for (0..cascades) |cascade| {
                const edge = map.cascadeEdge(cascade);
                const snap = 2 * group_bricks * edge;
                const cur = map.shared.corners[cascade];
                var whole: i32 = 0;
                var near_edge = false;
                var max_drift: f64 = 0;
                for (0..3) |axis| {
                    const c: f64 = cur[axis];
                    const raw = raw_lows[cascade][axis];
                    const at: f64 = anchor[axis];
                    const axis_bricks = sides[axis];
                    const axis_side: f64 = @floatFromInt(axis_bricks);
                    var w = wanted[cascade][axis];
                    // Clamp desired corner to stay inside `cascade + 1`'s ACTUAL current box,
                    // keeping corners aligned to whole groups of `cascade`.
                    if (cascade + 1 < cascades) {
                        const outer_c: f64 = map.shared.corners[cascade + 1][axis];
                        const outer_span = axis_side * map.cascadeEdge(cascade + 1);
                        const own_span = axis_side * edge;
                        const hi_bound = outer_c + @max(0.0, outer_span - own_span);
                        w = clampGroupAligned(w, outer_c, hi_bound, group_bricks * edge);
                    }
                    const edge_hit = (at < c + 2.0 * edge and w < c) or (at > c + (axis_side - 2.0) * edge and w > c);
                    if (edge_hit) near_edge = true;
                    // 0.25 * snap (4-brick) deadband hysteresis around the current snapped corner.
                    if (!edge_hit and raw >= c - 0.25 * snap and raw < c + 1.25 * snap) {
                        w = c;
                    }
                    const raw_by: i32 = @intFromFloat(@round((w - c) / edge));
                    const by: i32 = if (@abs(raw_by) >= axis_bricks)
                        raw_by
                    else
                        @divTrunc(raw_by, @as(i32, group_bricks)) * @as(i32, group_bricks);
                    desired_shifts[cascade][axis] = by;
                    if (@abs(by) >= axis_bricks) {
                        whole = 1;
                    }
                    if (by != 0) {
                        const d = @abs(raw - (c + 0.5 * snap)) / snap;
                        max_drift = @max(max_drift, d);
                    }
                }
                desired_shifts[cascade][3] = whole;
                if (whole != 0 or desired_shifts[cascade][0] != 0 or desired_shifts[cascade][1] != 0 or desired_shifts[cascade][2] != 0) {
                    // Prioritize near-edge/teleport cascades, then largest drift, slight bias to finer cascades.
                    priority_score[cascade] = (if (whole != 0) @as(f64, 100.0) else if (near_edge) @as(f64, 50.0) else 0.0) +
                        max_drift + 0.05 * @as(f64, @floatFromInt(cascades - 1 - cascade));
                }
            }
            // Strictly pick AT MOST ONE cascade to shift this frame.
            var chosen: ?usize = null;
            var best_score: f64 = -1;
            for (0..cascades) |cascade| {
                if (priority_score[cascade] > best_score) {
                    best_score = priority_score[cascade];
                    chosen = cascade;
                }
            }
            for (0..cascades) |cascade| {
                const edge = map.cascadeEdge(cascade);
                const cur = map.shared.corners[cascade];
                if (chosen == null or chosen.? != cascade) {
                    map.shared.shifts[cascade] = .{ 0, 0, 0, 0 };
                    for (0..3) |axis| wanted[cascade][axis] = cur[axis];
                    continue;
                }
                var s = desired_shifts[cascade];
                if (s[3] == 0) {
                    // Move at most ONE axis by at most ONE snap (+/-16 bricks) per frame so
                    // fast pans never expose 40k-65k bricks or 4ms of `bricks: mark` in one frame.
                    var best_axis: usize = 0;
                    var best_mag: u32 = 0;
                    for (0..3) |axis| {
                        const mag = @abs(s[axis]);
                        if (mag > best_mag) {
                            best_mag = mag;
                            best_axis = axis;
                        }
                    }
                    for (0..3) |axis| {
                        if (axis != best_axis) {
                            s[axis] = 0;
                        } else {
                            s[axis] = std.math.clamp(s[axis], -max_step, max_step);
                        }
                    }
                }
                map.shared.shifts[cascade] = s;
                if (s[3] == 0) {
                    for (0..3) |axis| {
                        wanted[cascade][axis] = @as(f64, cur[axis]) + @as(f64, @floatFromInt(s[axis])) * edge;
                    }
                } else if (cascade + 1 < cascades) {
                    const outer_c = map.shared.corners[cascade + 1];
                    const outer_edge = map.cascadeEdge(cascade + 1);
                    for (0..3) |axis| {
                        const outer_span = @as(f64, @floatFromInt(sides[axis])) * outer_edge;
                        const own_span = @as(f64, @floatFromInt(sides[axis])) * edge;
                        wanted[cascade][axis] = clampGroupAligned(wanted[cascade][axis], outer_c[axis], outer_c[axis] + @max(0.0, outer_span - own_span), group_bricks * edge);
                    }
                }
                if (s[3] != 0 or s[0] != 0 or s[1] != 0 or s[2] != 0) any_shifted = true;
            }
        }
        // The blend into distant mounds and their outer fade move with
        // the camera, even in still air. Refresh only cascades that can
        // reach the blend, sharing the normal incremental brick budget.
        if (!options.wind_active and options.near_grid_radius > 0 and map.slab_sweep_remaining == 0) {
            const dx = camera[0] - map.horizon_anchor[0];
            const dz = camera[2] - map.horizon_anchor[1];
            const step = 0.05 * options.near_grid_radius;
            if (dx * dx + dz * dz >= step * step) {
                const z = sides[2] / group_bricks;
                var first: u32 = 0;
                while (first < cascades and side_xz * map.cascadeEdge(first) < 0.76 * options.near_grid_radius)
                    first += 1;
                map.slab = totalSweepSteps(first, z, options.budget);
                map.slab_sweep_remaining = totalSweepSteps(cascades, z, options.budget) - map.slab;
                map.horizon_anchor = .{ camera[0], camera[2] };
            }
        }
        // Only run single-tile slab refresh when wind is blowing or a parameter sweep
        // is active, never while draining pending groups or shifting a cascade.
        need_slab = !gpu_busy and !any_shifted and (options.wind_active or map.slab_sweep_remaining > 0);
        if (need_slab) {
            const max_z_slabs = sides[2] / group_bricks;
            const total_steps = totalSweepSteps(cascades, max_z_slabs, options.budget);
            var rem = map.slab % total_steps;
            var target_cascade: u32 = 0;
            var target_z: u32 = 0;
            var target_x: u32 = 0;
            var z_slabs: u32 = count;
            var x_tiles: u32 = 1;
            for (0..cascades) |c| {
                const g = cascadeSlabGrid(@intCast(c), max_z_slabs, options.budget);
                const c_steps = g.z_slabs * g.x_tiles;
                if (rem < c_steps) {
                    target_cascade = @intCast(c);
                    z_slabs = g.z_slabs;
                    x_tiles = g.x_tiles;
                    target_z = rem / x_tiles;
                    target_x = rem % x_tiles;
                    break;
                }
                rem -= c_steps;
            }
            map.shared.refresh = .{ 1, 0, (target_cascade << 16) | (target_x << 8) | target_z, (x_tiles << 8) | z_slabs };
            map.slab = (map.slab + 1) % total_steps;
            if (map.slab_sweep_remaining > 0) map.slab_sweep_remaining -= 1;
        } else {
            map.shared.refresh = .{ 1, 0, std.math.maxInt(u32), (1 << 8) | count };
        }
        map.any_made = any_shifted or need_slab;
        if (map.any_made) map.last_made_seq = map.frame_seq;
        // Advance toroidal wrap origins in lockstep with each cascade's shift.
        for (0..cascades) |c| {
            const s = map.shared.shifts[c];
            if (s[3] != 0) {
                map.shared.origins[c] = .{ 0, 0, 0, 0 };
            } else if (s[0] != 0 or s[1] != 0 or s[2] != 0) {
                for (0..3) |axis| {
                    const mask: u32 = ext[axis] - 1;
                    const cur_o: i32 = @intCast(map.shared.origins[c][axis]);
                    map.shared.origins[c][axis] = @as(u32, @bitCast(cur_o +% s[axis])) & mask;
                }
            }
        }
    } else {
        map.shared.refresh = .{ 0, @intFromBool(slabs == null), 0, 1 };
        map.shared.shifts = @splat(.{ 0, 0, 0, 1 });
        map.shared.origins = @splat(@splat(0));
        map.placed = slabs != null;
        map.horizon_anchor = .{ camera[0], camera[2] };
        map.slab_sweep_remaining = 0;
        map.any_made = true;
        map.last_made_seq = map.frame_seq;
    }

    for (wanted[0..cascades], map.shared.corners[0..cascades], 0..) |want, *corner, c| {
        for (corner[0..3], want) |*dst, w| dst.* = @floatCast(w);
        corner[3] = @floatCast(map.cascadeEdge(c));
    }
    map.shared.edge[0] = map.shared.corners[0][3];
    map.shared.extent[3] = if (keeps) options.budget else 0;

    // Track sun direction / extinction changes so untouched cascades skip sun trace and pyramid
    // when the sun is stationary. When the sun changes, update all cascades in lockstep because
    // `brick_traced` is indexed in the current frame's `sun_across` / `sun_corners` lattice;
    // staggering cascades across frames leaves skipped cascades sampling mismatched sun texels.
    const cur_sun = [4]f32{ sun[0], sun[1], sun[2], options.extinction };
    const sun_changed = map.last_sun == null or !std.mem.eql(f32, &map.last_sun.?, &cur_sun);
    map.last_sun = cur_sun;
    map.last_sun_changed = !keeps or sun_changed;
    const sun_force_mask: u32 = if (map.last_sun_changed) all_mask else 0;
    map.shared.edge[1] = @bitCast(sun_force_mask);
    const build_flags: u32 = (if (options.force_lists) build_flag_force_lists else 0) |
        (if (map.any_made) build_flag_any_made else 0) |
        (map.frame_seq << 4);
    map.shared.edge[3] = @bitCast(build_flags);

    // Keep `sun_across[0]` horizontal whenever the sun is clear of the zenith so
    // `sun_across[1]` stays aligned with cloud bases/tops for anisotropic low-sun spacing.
    const axis: [3]f64 = if (@abs(sun[1]) < 0.85) .{ 0, 1, 0 } else .{ 1, 0, 0 };
    const far_y_coarse: u32 = if (@abs(sun[1]) >= 0.22) 1 else 0;
    map.shared.texel[3] = @bitCast(far_y_coarse);
    const towards: [3]f64 = .{ sun[0], sun[1], sun[2] };
    const across: [2][3]f64 = across: {
        const first = normalized(cross(towards, axis));
        break :across .{ first, cross(towards, first) };
    };
    for (&map.shared.sun_across, across) |*shared, direction| shared.* = .{ @floatCast(direction[0]), @floatCast(direction[1]), @floatCast(direction[2]), 0 };
    const box_voxels = [3]f64{
        @as(f64, @floatFromInt(ext[0] * (brick_samples - 1))),
        @as(f64, @floatFromInt(ext[1] * (brick_samples - 1))),
        @as(f64, @floatFromInt(ext[2] * (brick_samples - 1))),
    };
    const lines_per_shadow: i32 = shadow_line_rays / trace_spacing;
    for (map.shared.corners[0..cascades], map.shared.sun_corners[0..cascades], 0..) |corner, *sun_corner, cascade| {
        const edge = map.cascadeEdge(cascade);
        const voxel = edge / (brick_samples - 1);
        var new_origin: [2]i32 = undefined;
        for (sun_corner[0..2], across, &new_origin) |*in_lattice, direction, *orig_line| {
            var at: f64 = 0;
            var lowest: f64 = 0;
            for (corner[0..3], direction, box_voxels) |c, d, bv| {
                at += c * d / voxel;
                lowest += @min(d, 0) * bv;
            }
            // Snap sun-lattice origin to a multiple of SHADOW_LINE_RAYS (divisible by TRACE_SPACING)
            // so kept bricks' `brick_traced` coordinates stay bit-identical across cascade shifts.
            const snap_idx: i32 = @intFromFloat(@floor((at + lowest) / @as(f64, @floatFromInt(shadow_line_rays))));
            const origin_ray: f64 = @as(f64, @floatFromInt(snap_idx * @as(i32, shadow_line_rays))) - sun_ray_margin;
            in_lattice.* = @floatCast(at - origin_ray);
            orig_line.* = snap_idx * lines_per_shadow;
        }
        const delta = [2]i32{ new_origin[0] - map.last_sun_origin[cascade][0], new_origin[1] - map.last_sun_origin[cascade][1] };
        map.last_sun_origin[cascade] = new_origin;
        sun_corner[2] = @floatFromInt(delta[0]);
        sun_corner[3] = @floatFromInt(delta[1]);
    }
}

/// How many pixels a voxel spans at most where a view `lines` pixels high is handed
/// from a cascade to the one after it, placed as `follow` places them.
pub fn voxelPixels(map: *const BrickMap, view: ?View, camera: [3]f32, cloud_band: ?[2]f64, planet_bench: f64, half_height: f32, lines: u32) f64 {
    const side: f64 = @floatFromInt(map.shared.extent[0]);
    const edge0: f64 = map.shared.edge[0];
    const fitted = side - 2 * group_bricks;
    // In voxels of the cascade after, the depth cascade 0 holds the view to.
    const next_voxel = 2.0 * edge0 / (brick_samples - 1);
    const cam_x: f64 = camera[0];
    const cam_z: f64 = camera[2];
    const cam_curve = if (planet_bench > 0) (cam_x * cam_x + cam_z * cam_z) / (2.0 * planet_bench) else 0;
    const local_band: ?[2]f64 = if (cloud_band) |b| .{ b[0] - cam_curve, b[1] - cam_curve } else null;
    const handoff_depth: f64 = if (view) |seen| blk: {
        const sp = seen.horizontalSpread();
        const t0: f64 = if (local_band) |band| seen.nearCloudDepth(camera[1], band) else 0;
        const dt = @max(0.0, (fitted * edge0 - 2.0 * sp.r_max * t0) / sp.widest_inv);
        break :blk @max(t0 + dt, fitted * edge0 / sp.widest_inv);
    } else 0.5 * fitted * edge0;
    const depth_in_voxels = handoff_depth / next_voxel;
    return @as(f64, @floatFromInt(lines)) / (2 * half_height * depth_in_voxels);
}

fn cross(a: [3]f64, b: [3]f64) [3]f64 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

fn normalized(v: [3]f64) [3]f64 {
    const length = @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return .{ v[0] / length, v[1] / length, v[2] / length };
}

fn stepIndex(comptime entry: []const u8) usize {
    @setEvalBranchQuota(10_000);
    for (steps, 0..) |step, i| {
        if (std.mem.eql(u8, std.mem.span(step.entry), entry)) return i;
    }
    @compileError("unknown BrickMap step: " ++ entry);
}

/// Makes the bricks `follow` chose of the spheres in the pool's first
/// `pool_threads` places, filled as a cumulus sky's where `cumulus`.
pub fn build(map: *BrickMap, run: CloudBench.Run, pool_threads: u32, cumulus: bool) gpu.Error!void {
    const keeps = map.shared.refresh[0] != 0;
    map.shared.edge[2] = @bitCast(pool_threads);
    const total_groups = tableLength(map.shared.extent[0] / group_bricks, map.shared.extent[1] / group_bricks, map.shared.size[1]);
    for (&map.kernels, steps) |*slot, step| {
        switch (step.over) {
            .once => try run.dispatch(slot.*.?, .{ 1, 1, 1 }),
            .pool_made => if (keeps and map.any_made) try run.dispatch(slot.*.?, slot.*.?.groups(Spheres.rows(map.shared.size[2]))) else continue,
            .pool => if (keeps) try run.dispatch(slot.*.?, slot.*.?.groups(Spheres.rows(map.shared.size[2]))) else continue,
            .clear_made => if (!keeps or map.any_made) {
                const ext = map.shared.extent;
                const cascade_bricks = tableLength(ext[0], ext[1], 1);
                const refresh_z = map.shared.refresh[2];
                const refresh_w = map.shared.refresh[3];
                var cleared_any = false;
                for (map.shared.shifts[0..map.shared.size[1]], 0..) |shift, cascade| {
                    map.shared.lists[3] = @intCast(cascade);
                    if (shift[3] != 0) {
                        try run.dispatch(slot.*.?, slot.*.?.groups(Spheres.rows(cascade_bricks)));
                        cleared_any = true;
                    } else if (shift[0] != 0 or shift[1] != 0 or shift[2] != 0) {
                        const span_x: u64 = if (shift[0] != 0) @min(@abs(shift[0]), ext[0]) else ext[0];
                        const span_y: u64 = if (shift[1] != 0) @min(@abs(shift[1]), ext[1]) else ext[1];
                        const span_z: u64 = if (shift[2] != 0) @min(@abs(shift[2]), ext[2]) else ext[2];
                        try run.dispatch(map.clear_strip_kernel, map.clear_strip_kernel.groups(Spheres.rows(span_x * span_y * span_z)));
                        cleared_any = true;
                    } else if (refresh_z != std.math.maxInt(u32) and (refresh_z >> 16) == cascade) {
                        const x_tiles: u64 = @max(refresh_w >> 8, 1);
                        const z_slabs: u64 = @min(@max(refresh_w & 0xff, 1), ext[2] / group_bricks);
                        const total_slab = (ext[0] / x_tiles) * ext[1] * (ext[2] / z_slabs);
                        try run.dispatch(map.clear_slab_kernel, map.clear_slab_kernel.groups(Spheres.rows(total_slab)));
                        cleared_any = true;
                    }
                }
                if (!cleared_any) continue;
            } else continue,
            .spheres_made => if ((!keeps or map.any_made) and pool_threads > 0) try run.dispatch(slot.*.?, slot.*.?.groups(Spheres.rows(pool_threads + run.mode.spheres.distantTiles()))) else continue,
            .all_groups => try run.dispatch(slot.*.?, slot.*.?.groups(Spheres.rows(total_groups))),
            .ind_scatter => try run.dispatchIndirect(slot.*.?, map.indirect, ind_scatter_pending * @sizeOf(u32)),
            .ind_count_pending => try run.dispatchIndirect(slot.*.?, map.indirect, ind_count_pending * @sizeOf(u32)),
            .claims => try run.dispatchIndirect(slot.*.?, map.claim_arguments, 0),
            .ind_clear_lists => try run.dispatchIndirect(slot.*.?, map.indirect, ind_clear_lists * @sizeOf(u32)),
            .ind_lists => try run.dispatchIndirect(slot.*.?, map.indirect, ind_sphere_lists * @sizeOf(u32)),
            .ind_place_lists => try run.dispatchIndirect(slot.*.?, map.indirect, ind_place_lists * @sizeOf(u32)),
            .fresh => {
                const fill_kernel = if (cumulus) map.cumulus_fill else try CloudBench.Kernel.ensure(slot, run.mode.device, "modes/cloud_bricks", step.entry);
                try run.dispatchIndirect(fill_kernel, map.fill_arguments, 0);
            },
            .filled => {
                try run.dispatchIndirect(slot.*.?, map.fill_arguments, 0);
                if (!keeps) {
                    const fill_kernel = if (cumulus) map.cumulus_fill else try CloudBench.Kernel.ensure(&map.kernels[comptime stepIndex("fill_bricks")], run.mode.device, "modes/cloud_bricks", "fill_bricks");
                    for (0..2) |_| {
                        try run.dispatch(map.begin_drain_kernel, .{ 1, 1, 1 });
                        try run.dispatchIndirect(map.kernels[comptime stepIndex("collect_pending_groups")].?, map.indirect, ind_collect_pending * @sizeOf(u32));
                        try run.dispatch(map.kernels[comptime stepIndex("prefix_pending_groups")].?, .{ 1, 1, 1 });
                        try run.dispatchIndirect(map.kernels[comptime stepIndex("scatter_pending_groups")].?, map.indirect, ind_scatter_pending * @sizeOf(u32));
                        try run.dispatchIndirect(map.kernels[comptime stepIndex("count_pending_bricks")].?, map.indirect, ind_count_pending * @sizeOf(u32));
                        try run.dispatch(map.kernels[comptime stepIndex("count_claims")].?, .{ 1, 1, 1 });
                        try run.dispatchIndirect(map.kernels[comptime stepIndex("claim_bricks")].?, map.claim_arguments, 0);
                        try run.dispatch(map.count_bricks_drain_kernel, .{ 1, 1, 1 });
                        try run.dispatchIndirect(fill_kernel, map.indirect, ind_drain_fill * @sizeOf(u32));
                        try run.dispatchIndirect(slot.*.?, map.indirect, ind_drain_fill * @sizeOf(u32));
                    }
                }
            },
            .ind_collect_sun => try run.dispatchIndirect(slot.*.?, map.indirect, ind_collect_sun_slots * @sizeOf(u32)),
        }
        if (step.lap) |name| try run.lap(name);
    }
    const readback_slot: u64 = map.frame_seq % pending_ring;
    try run.command_list.copyBuffer(
        map.pending_readback,
        readback_slot * 2 * @sizeOf(u32),
        map.cursor,
        cursor_pending_remaining * @sizeOf(u32),
        2 * @sizeOf(u32),
    );
}

const BoundPass = enum {
    skip,
    all,
    fresh,

    fn choose(needed: bool, valid: bool, kept: bool) BoundPass {
        if (!needed) return .skip;
        // Cold builds can drain the overflow queue twice, overwriting
        // the first fill's list. Re-entering PT also needs all slots.
        return if (valid and kept) .fresh else .all;
    }
};

test "bench collision bounds follow fills only on consecutive kept frames" {
    try std.testing.expectEqual(BoundPass.all, BoundPass.choose(true, false, false));
    try std.testing.expectEqual(BoundPass.fresh, BoundPass.choose(true, true, true));
    try std.testing.expectEqual(BoundPass.all, BoundPass.choose(true, true, false));
    try std.testing.expectEqual(BoundPass.skip, BoundPass.choose(false, true, true));
    try std.testing.expectEqual(BoundPass.all, BoundPass.choose(true, false, true));
}

/// Slot majorants depend only on voxels. On a kept frame both new claims
/// and detail upgrades pass through brick_fresh, including recycled slots.
pub fn bound(map: *BrickMap, run: CloudBench.Run, needed: bool) gpu.Error!void {
    const pass = BoundPass.choose(needed, map.bounds_valid, map.shared.refresh[0] != 0);
    map.bounds_valid = false;
    if (pass == .skip) return;
    const kernel = try CloudBench.Kernel.ensure(&map.bounds_kernel, run.mode.device, "modes/cloud_bricks", "bound_bricks");
    const previous = map.shared.lists[3];
    defer map.shared.lists[3] = previous;
    map.shared.lists[3] = @intFromBool(pass == .fresh);
    try run.dispatchIndirect(kernel, if (pass == .fresh) map.fill_arguments else map.arguments, 0);
    map.bounds_valid = true;
    try run.lap("bricks: bounds");
}

/// The sun's depths and the clouds' shadows on the air from one trace of each dirty
/// cascade's lines, once `build` made the bricks: dispatched indirectly over only live
/// slots in dirty cascades (0 groups when nothing changed).
pub fn traceSun(map: *BrickMap, run: CloudBench.Run) gpu.Error!void {
    if (!map.last_sun_changed) {
        const line_side = map.shared.lists[2] / trace_spacing;
        const far_y_coarse = (@as(u32, @bitCast(map.shared.texel[3])) & 1) != 0;
        for (map.shared.shifts[0..map.shared.size[1]], 0..) |shift, cascade| {
            if (shift[3] != 0 or std.mem.eql(i32, shift[0..3], &.{ 0, 0, 0 })) continue;
            map.shared.lists[3] = @intCast(cascade);
            const sx = if (cascade == 0) line_side else line_side / 2;
            const sy = if (cascade == 0 or !far_y_coarse) line_side else line_side / 2;
            try run.dispatch(map.keep_traced_lines_kernel, map.keep_traced_lines_kernel.groups(.{ sx, sy, 1 }));
            try run.dispatch(map.shift_traced_lines_kernel, map.shift_traced_lines_kernel.groups(.{ sx, sy, 1 }));
        }
    }
    const cascades = map.shared.size[1];
    for (map.trace_kernels, trace_steps) |kernel, step| {
        switch (step.over) {
            .slots => try run.dispatchIndirect(kernel, map.indirect, ind_sun_slots * @sizeOf(u32)),
            .lines => {
                if (cascades > 1) {
                    for (0..cascades - 1) |cascade| {
                        map.shared.lists[3] = @intCast(cascade);
                        const ind: u64 = if (cascade == 0) ind_sun_trace else ind_sun_trace_far;
                        try run.dispatchIndirect(map.propagate_marks_kernel, map.indirect, ind * @sizeOf(u32));
                    }
                }
                var c: u32 = cascades;
                while (c > 0) {
                    c -= 1;
                    map.shared.lists[3] = c;
                    const ind: u64 = if (c == 0) ind_sun_trace else ind_sun_trace_far;
                    try run.dispatchIndirect(kernel, map.indirect, ind * @sizeOf(u32));
                }
            },
        }
        try run.lap(step.lap);
    }
}

/// Blurs dirty cascades' bricks into the pyramid, skipped indirectly per clean cascade.
pub fn makePyramid(map: *BrickMap, run: CloudBench.Run) gpu.Error!void {
    const ext = map.shared.extent;
    const cascades = map.shared.size[1];
    const base, const cover, const halve = map.pyramid_kernels;
    try run.dispatchIndirect(map.sunlit_kernel, map.indirect, ind_sun_slots * @sizeOf(u32));
    for (0..cascades) |cascade| {
        map.shared.lists[3] = @intCast(cascade);
        try run.dispatchIndirect(base, map.indirect, (ind_pyramid_base + 3 * cascade) * @sizeOf(u32));
    }
    for (1..cascades) |cascade| {
        map.shared.lists[3] = @intCast(cascade);
        try run.dispatchIndirect(cover, map.indirect, (ind_pyramid_cover + 3 * cascade) * @sizeOf(u32));
    }
    var level: u32 = 1;
    while (ext[0] >> @intCast(level) > 0) : (level += 1) {
        map.shared.lists[3] = level;
        try run.dispatchIndirect(halve, map.indirect, (ind_pyramid_halve_base + 3 * (level - 1)) * @sizeOf(u32));
    }
    try run.lap("bricks: pyramid");
}

/// What the last frame's bricks and lists took of their pools, as the shaders'
/// `brick_cursor` holds it.
pub const Usage = extern struct {
    /// The slots handed out, past the pool's room where it ran out; given up or not.
    slots: u32,
    list_words: u32,
    /// The most spheres that reached one brick, where more than its voxels are read
    /// from; zero where no brick had more.
    brick_spheres: u32,
    list_cells: u32,
    /// Of the slots handed out, those given up.
    free: u32,
    /// How many of `free` the frame's claims took, the count past them too.
    popped: u32,
    /// The slots the frame filled: its claims' and those filled again.
    fresh: u32,
    /// The groups of bricks the frame's spheres marked.
    marked_groups: u32,
};

/// Read back, for a report.
pub fn usage(map: *const BrickMap, device: gpu.Device) gpu.Error!Usage {
    var taken: Usage = undefined;
    try map.cursor.read(device, 0, std.mem.asBytes(&taken));
    return taken;
}

/// What `global` binds.
pub fn resource(map: *const BrickMap, global: Global) gpu.CommandList.Binding.Resource {
    return switch (global) {
        .bricks => .{ .data = std.mem.asBytes(&map.shared) },
        .brick_table, .brick_table_target => .{ .buffer = map.table },
        .brick_groups, .brick_groups_target => .{ .buffer = map.groups },
        .brick_occ, .brick_occ_target => .{ .buffer = map.occ },
        .brick_rows, .brick_rows_target => .{ .buffer = map.rows },
        .brick_cursor => .{ .buffer = map.cursor },
        .brick_slots => .{ .buffer = map.slots },
        .brick_free => .{ .buffer = map.free },
        .brick_fresh => .{ .buffer = map.fresh },
        .brick_detail => .{ .buffer = map.detail },
        .list_heads, .list_heads_target => .{ .buffer = map.list_heads },
        .list_cells_target => .{ .buffer = map.list_cells },
        .list_spheres, .list_spheres_target => .{ .buffer = map.list_spheres },
        .brick_arguments => .{ .buffer = map.arguments },
        .brick_fill_arguments => .{ .buffer = map.fill_arguments },
        .brick_marked_groups => .{ .buffer = map.marked_groups },
        .brick_pending_counts => .{ .buffer = map.pending_counts },
        .brick_claim_arguments => .{ .buffer = map.claim_arguments },
        .brick_sun_slots => .{ .buffer = map.sun_slots },
        .brick_indirect => .{ .buffer = map.indirect },
        .brick_voxels, .brick_voxels_target => .{ .texture = map.voxels },
        .brick_bounds, .brick_bounds_target => .{ .buffer = map.bounds },
        .brick_light, .brick_light_target => .{ .texture = map.light orelse map.light_placeholder },
        .brick_falloff, .brick_falloff_target => .{ .texture = map.falloff orelse map.falloff_placeholder },
        .sun_shadows, .sun_shadows_target => .{ .texture = map.sun_shadows },
        .sun_shadow_band, .sun_shadow_band_target => .{ .buffer = map.sun_shadow_band },
        .brick_means, .brick_means_target => .{ .buffer = map.means },
        .brick_sunlit, .brick_sunlit_target => .{ .buffer = map.sunlit },
        .brick_pyramid, .brick_pyramid_target => .{ .texture = map.pyramid },
        .brick_traced, .brick_traced_target => .{ .texture = map.traced },
        .traced_lines, .traced_lines_target => .{ .texture = map.traced_lines },
        .traced_lines_kept => .{ .texture = map.kept_traced_lines },
        .traced_handoff, .traced_handoff_target => .{ .texture = map.traced_handoff },
        .traced_marks => .{ .buffer = map.traced_marks },
        .traced_written => .{ .buffer = map.traced_written },
    };
}
