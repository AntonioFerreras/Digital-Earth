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
rows: gpu.Buffer,
cursor: gpu.Buffer,
slots: gpu.Buffer,
/// The slots given up, a stack that a frame's claims take from before the slots no
/// brick has held.
free: gpu.Buffer,
/// The table and groups of a cascade whose box moved, as they were.
kept: gpu.Buffer,
kept_groups: gpu.Buffer,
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
/// The groups of bricks the frame's spheres marked, and the groups of `claim_bricks`,
/// a group to each.
marked_groups: gpu.Buffer,
claim_arguments: gpu.Buffer,
voxels: gpu.Texture,
/// Per slot, the most its brick's density reads (`bound`).
bounds: gpu.Buffer,
/// The sphere light at the slots' bricks (shaders/modes/cloud_light.slang).
light: gpu.Texture,
/// At the same nodes, how the light network's scattered sun falls with the depth
/// towards the sun (shaders/clouds/brick_map.slang's `brick_falloff`).
falloff: gpu.Texture,
/// The slots' bricks' sun depths, those where the rays leave the bricks, the first ray
/// of each brick, and the rays that are read (shaders/modes/cloud_sun.slang).
sun: gpu.Texture,
sun_leaving: gpu.Texture,
sun_first: gpu.Buffer,
sun_rays: gpu.Texture,
/// Per ray of `sun_rays`, the optical depth of the whole of it, and how far along it it
/// first meets cloud within its cascade's box.
sun_ray_depths: gpu.Texture,
sun_ray_clouds: gpu.Texture,
/// The clouds' shadows on the air, and the heights the clouds reach
/// (shaders/modes/cloud_sun.slang's `trace_shadow_lines`).
sun_shadows: gpu.Texture,
sun_shadow_band: gpu.Buffer,
shadow_kernel: ?CloudBench.Kernel,
/// Per slot, its brick's mean density and mean sun's beam; and the clouds' density and
/// the sun's beam blurred at every scale (shaders/clouds/brick_map.slang's
/// `brick_means`, `brick_sunlit` and `brick_pyramid`), with the kernels that make the
/// beams and the pyramid, in `pyramid_entries`' order.
means: gpu.Buffer,
sunlit: gpu.Buffer,
sunlit_kernel: CloudBench.Kernel,
pyramid: gpu.Texture,
pyramid_kernels: [pyramid_entries.len]CloudBench.Kernel,
/// Per slot, the optical depths from points through its brick to the brick's sun plane
/// (shaders/clouds/brick_map.slang's `brick_sun_lattice`), and the kernel that walks them.
sun_lattice: gpu.Buffer,
lattice_kernel: ?CloudBench.Kernel,
/// Per slot, its brick's mips (shaders/clouds/brick_map.slang's `brick_mips`), which the
/// lattice's kernel makes.
mips: gpu.Texture,
/// The sun's depths traced a line at a time (shaders/clouds/brick_map.slang's
/// `brick_traced` and `traced_lines`), which lines the slots' bricks hold this frame and
/// which of a slot's the trace wrote, and the kernels that mark, trace and fill them.
traced: gpu.Texture,
traced_lines: gpu.Texture,
traced_marks: gpu.Buffer,
traced_written: gpu.Buffer,
trace_kernels: [trace_steps.len]CloudBench.Kernel,
/// The kernels that make the sun depths, in `sun_steps`' order (compiled on first use).
sun_kernels: [sun_steps.len]?CloudBench.Kernel,
/// The kernels that make the bricks, in `steps`' order (`fill_bricks` compiled on first use).
kernels: [steps.len]?CloudBench.Kernel,
/// `fill_bricks` for a cumulus sky, a thread to a run of samples.
cumulus_fill: CloudBench.Kernel,
bounds_kernel: ?CloudBench.Kernel,
/// Base cascade-0 brick edge from Settings (before dynamic power-of-two FOV/altitude scaling).
base_edge: f32,
/// Current FOV/altitude scale tier applied to `base_edge` (-1 = 0.7x, 0 = 1x, +1 = 2x).
edge_shift: i8,
/// Whether the bricks may be kept: false before any are made, and where the last
/// frame left out the bricks that the cascade before each covers.
placed: bool,
/// The slab the next frame that keeps bricks makes.
slab: u32,
/// Consecutive shift frames on which periodic slab refresh was deferred.
slab_defer: u32,
/// Moves a cascade's table with its box, from `kept`.
shift_kernel: CloudBench.Kernel,

/// BRICK_SAMPLES, GROUP_BRICKS, LIST_LEVELS and REACHING_MAX in the shaders.
const brick_samples = 9;
const group_bricks = 8;
const list_levels = 4;
pub const brick_spheres_max = 1024;
/// LIGHT_SAMPLES and SUN_SAMPLES in shaders/clouds/brick_map.slang.
const light_samples = 3;
const sun_samples = 16;
/// The rays past a cascade's box on each side of its lattice: those a brick at the
/// box's edge reads beside it, and one for the rounding down of the first.
const sun_ray_margin = 3;
/// SHADOW_LINE_RAYS and SHADOW_SLICES in shaders/clouds/brick_map.slang.
const shadow_line_rays = brick_samples - 1;
const shadow_slices = 16;

/// shaders/modes/cloud_sun.slang's entries in the order they run, a group to a slot
/// of the pool or a thread to a ray of a cascade's lattice.
/// shaders/modes/cloud_bricks.slang's entries that make the pyramid.
const pyramid_entries = [_][*:0]const u8{ "base_pyramid", "cover_pyramid", "halve_pyramid" };

const trace_steps = [_]struct { entry: [*:0]const u8, over: enum { slots, lines }, lap: []const u8 }{
    .{ .entry = "mark_traced", .over = .slots, .lap = "sun: mark" },
    .{ .entry = "trace_lines", .over = .lines, .lap = "sun: trace" },
    .{ .entry = "fill_traced", .over = .slots, .lap = "sun: fill" },
};
const sun_steps = [_]struct { entry: [*:0]const u8, over: enum { slots, rays }, lap: []const u8 }{
    .{ .entry = "mark_sun_rays", .over = .slots, .lap = "sun: mark" },
    .{ .entry = "trace_sun_rays", .over = .rays, .lap = "sun: rays" },
    .{ .entry = "plane_sun_depths", .over = .slots, .lap = "sun: planes" },
};

comptime {
    assert(1 << (list_levels - 1) == group_bricks);
}

/// shaders/modes/cloud_bricks.slang's entries in the order they run, and what each
/// runs over: a thread to a slot of the pool, run only where the frame keeps bricks; a
/// thread to a brick of a cascade, a dispatch to each cascade whose box moved and
/// `shift_kernel` after each; a thread to a cell of the lists, which are more than the table's bricks;
/// a thread to a cell that may list any sphere; a thread to a place of the
/// sphere pool; one thread; a group to a group of bricks the frame's spheres marked; or
/// a group to a slot the frame fills, in a cumulus sky with `cumulus_fill`; or a group to
/// a slot the frame filled, whatever the sky.
const steps = [_]struct { entry: [*:0]const u8, over: enum { pool, moved, cells, listed_cells, spheres, once, claims, fresh, filled }, lap: ?[]const u8 }{
    .{ .entry = "release_bricks", .over = .pool, .lap = "bricks: release" },
    .{ .entry = "keep_bricks", .over = .moved, .lap = "bricks: shift" },
    .{ .entry = "clear_bricks", .over = .cells, .lap = "bricks: clear" },
    .{ .entry = "count_lists", .over = .spheres, .lap = "lists: count" },
    .{ .entry = "place_lists", .over = .listed_cells, .lap = "lists: place" },
    .{ .entry = "fill_lists", .over = .spheres, .lap = "lists: fill" },
    .{ .entry = "mark_bricks", .over = .spheres, .lap = "bricks: mark" },
    .{ .entry = "count_claims", .over = .once, .lap = null },
    .{ .entry = "claim_bricks", .over = .claims, .lap = "bricks: claim" },
    .{ .entry = "review_bricks", .over = .pool, .lap = "bricks: review" },
    .{ .entry = "count_bricks", .over = .once, .lap = null },
    .{ .entry = "fill_bricks", .over = .fresh, .lap = "bricks: fill" },
    .{ .entry = "fill_faces", .over = .filled, .lap = "bricks: faces" },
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
    brick_rows,
    brick_rows_target,
    brick_cursor,
    brick_slots,
    brick_free,
    brick_kept,
    brick_kept_groups,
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
    brick_claim_arguments,
    brick_voxels,
    brick_voxels_target,
    brick_bounds,
    brick_bounds_target,
    brick_light,
    brick_light_target,
    brick_falloff,
    brick_falloff_target,
    brick_sun,
    brick_sun_target,
    brick_sun_leaving_target,
    brick_sun_first,
    brick_sun_first_target,
    sun_rays_target,
    sun_ray_depths,
    sun_ray_depths_target,
    sun_ray_clouds_target,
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
    brick_sun_lattice,
    brick_sun_lattice_target,
    brick_mips,
    brick_mips_target,
    brick_traced,
    brick_traced_target,
    traced_lines,
    traced_lines_target,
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
    const rows = try initBuffer(device, 2 * settings.cascades, .{}, "cloud brick rows");
    errdefer rows.deinit();
    const cursor = try initBuffer(device, @sizeOf(Usage) / @sizeOf(u32), .{ .copy_source = true }, "cloud brick cursor");
    errdefer cursor.deinit();
    const slots = try initBuffer(device, slot_count, .{}, "cloud brick slots");
    errdefer slots.deinit();
    const free = try initBuffer(device, slot_count, .{}, "cloud brick slots given up");
    errdefer free.deinit();
    const kept = try initBuffer(device, tableLength(settings.bricks, settings.bricks_y, 1), .{}, "cloud bricks kept");
    errdefer kept.deinit();
    const kept_groups = try initBuffer(device, tableLength(settings.bricks / group_bricks, settings.bricks_y / group_bricks, 1), .{}, "cloud brick groups kept");
    errdefer kept_groups.deinit();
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
    const claim_arguments = try initBuffer(device, 3, .{ .indirect_arguments = true }, "cloud brick claim arguments");
    errdefer claim_arguments.deinit();
    const voxels: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .r8_unorm,
        .width = settings.pool_side * brick_samples,
        .height = settings.pool_side * brick_samples,
        .depth_or_layers = settings.pool_depth * brick_samples,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud brick voxels",
    });
    errdefer voxels.deinit();
    const bounds = try initBuffer(device, slot_count, .{}, "cloud brick bounds");
    errdefer bounds.deinit();
    const light: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rgba16_float,
        .width = settings.pool_side * light_samples,
        .height = settings.pool_side * light_samples,
        .depth_or_layers = settings.pool_depth * light_samples,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud brick light",
    });
    errdefer light.deinit();
    const falloff: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rg16_float,
        .width = settings.pool_side * light_samples,
        .height = settings.pool_side * light_samples,
        .depth_or_layers = settings.pool_depth * light_samples,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud brick light falloff",
    });
    errdefer falloff.deinit();
    const sun = try initSunDepths(device, settings, "cloud brick sun depths");
    errdefer sun.deinit();
    const sun_leaving = try initSunDepths(device, settings, "cloud brick sun depths, leaving");
    errdefer sun_leaving.deinit();
    const sun_first = try initBuffer(device, slot_count, .{}, "cloud brick sun rays' firsts");
    errdefer sun_first.deinit();
    // A cascade's box spans its diagonal in voxels across the sun at most.
    const w_vox: f64 = @floatFromInt(settings.bricks * (brick_samples - 1));
    const h_vox: f64 = @floatFromInt(settings.bricks_y * (brick_samples - 1));
    const box_rays: u32 = @intFromFloat(@ceil(@sqrt(2.0 * w_vox * w_vox + h_vox * h_vox)));
    const ray_side = std.mem.alignForward(u32, box_rays + 2 * sun_ray_margin, 8);
    const sun_rays: gpu.Texture = try .init(device, .{
        .kind = .@"2d_array",
        .format = .r16_float,
        .width = ray_side,
        .height = ray_side,
        .depth_or_layers = settings.cascades,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud sun rays",
    });
    errdefer sun_rays.deinit();
    const sun_ray_depths: gpu.Texture = try .init(device, .{
        .kind = .@"2d_array",
        .format = .r16_float,
        .width = ray_side,
        .height = ray_side,
        .depth_or_layers = settings.cascades,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud sun rays' whole depths",
    });
    errdefer sun_ray_depths.deinit();
    const sun_ray_clouds: gpu.Texture = try .init(device, .{
        .kind = .@"2d_array",
        .format = .r32_float,
        .width = ray_side,
        .height = ray_side,
        .depth_or_layers = settings.cascades,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud sun rays' first cloud",
    });
    errdefer sun_ray_clouds.deinit();
    const shadow_side = ray_side / shadow_line_rays;
    const sun_shadows: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .r16_float,
        .width = shadow_side,
        .height = shadow_side,
        .depth_or_layers = settings.cascades * shadow_slices,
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
    const sun_lattice = try initBuffer(device, slot_count * lattice_words, .{}, "cloud brick sun lattices");
    errdefer sun_lattice.deinit();
    const mips: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rg16_float,
        .width = settings.pool_side * mip_nodes,
        .height = settings.pool_side * mip_nodes,
        .depth_or_layers = settings.pool_depth * mip_nodes,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud brick mips",
    });
    errdefer mips.deinit();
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
    const traced_marks = try initBuffer(device, @as(u64, line_side) * line_side * settings.cascades, .{}, "cloud traced sun lines marked");
    errdefer traced_marks.deinit();
    const traced_written = try initBuffer(device, slot_count * trace_written_words, .{}, "cloud brick traced lines written");
    errdefer traced_written.deinit();
    var trace_kernels: [trace_steps.len]CloudBench.Kernel = undefined;
    var trace_made: usize = 0;
    errdefer for (trace_kernels[0..trace_made]) |kernel| kernel.deinit();
    for (&trace_kernels, trace_steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_sun", step.entry, &.{});
        trace_made += 1;
    }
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
    const shift_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_bricks", "shift_bricks", &.{});
    errdefer shift_kernel.deinit();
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
        },
        .table = table,
        .groups = groups,
        .rows = rows,
        .cursor = cursor,
        .slots = slots,
        .free = free,
        .kept = kept,
        .kept_groups = kept_groups,
        .fresh = fresh,
        .detail = detail,
        .list_heads = list_heads,
        .list_cells = list_cells,
        .list_spheres = list_spheres,
        .arguments = arguments,
        .fill_arguments = fill_arguments,
        .marked_groups = marked_groups,
        .claim_arguments = claim_arguments,
        .voxels = voxels,
        .bounds = bounds,
        .light = light,
        .falloff = falloff,
        .sun = sun,
        .sun_leaving = sun_leaving,
        .sun_first = sun_first,
        .sun_rays = sun_rays,
        .sun_ray_depths = sun_ray_depths,
        .sun_ray_clouds = sun_ray_clouds,
        .sun_shadows = sun_shadows,
        .sun_shadow_band = sun_shadow_band,
        .shadow_kernel = null,
        .means = means,
        .sunlit = sunlit,
        .sunlit_kernel = sunlit_kernel,
        .sun_lattice = sun_lattice,
        .lattice_kernel = null,
        .mips = mips,
        .traced = traced,
        .traced_lines = traced_lines,
        .traced_marks = traced_marks,
        .traced_written = traced_written,
        .trace_kernels = trace_kernels,
        .pyramid = pyramid,
        .pyramid_kernels = pyramid_kernels,
        .sun_kernels = @splat(null),
        .kernels = kernels,
        .cumulus_fill = cumulus_fill,
        .bounds_kernel = null,
        .base_edge = settings.edge,
        .edge_shift = 0,
        .placed = false,
        .slab = 0,
        .slab_defer = 0,
        .shift_kernel = shift_kernel,
    };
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

/// A pool of SUN_SAMPLES by SUN_SAMPLES depths a slot.
fn initSunDepths(device: gpu.Device, settings: Settings, label: [*:0]const u8) gpu.Error!gpu.Texture {
    return .init(device, .{
        .kind = .@"3d",
        .format = .r16_float,
        .width = settings.pool_side * sun_samples,
        .height = settings.pool_side * sun_samples,
        .depth_or_layers = settings.pool_depth,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = label,
    });
}

/// SUN_LATTICE_WORDS in shaders/clouds/brick_map.slang.
const lattice_words = (5 * 5 * 5 + 1) / 2;
/// MIP_NODES in shaders/clouds/brick_map.slang.
const mip_nodes = 5;
/// TRACE_SPACING, TRACE_LINES and TRACE_DEPTHS in shaders/clouds/brick_map.slang, and
/// TRACE_WRITTEN_WORDS in shaders/modes/cloud_sun.slang.
const trace_spacing = 2;
const trace_lines = 9;
const trace_depths = 8;
const trace_written_words = (trace_lines * trace_lines + 31) / 32;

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
    map.shift_kernel.deinit();
    if (map.bounds_kernel) |k| k.deinit();
    map.cumulus_fill.deinit();
    for (map.kernels) |maybe| if (maybe) |kernel| kernel.deinit();
    for (map.sun_kernels) |maybe| if (maybe) |kernel| kernel.deinit();
    for (map.pyramid_kernels) |kernel| kernel.deinit();
    map.pyramid.deinit();
    map.sunlit_kernel.deinit();
    map.sunlit.deinit();
    if (map.lattice_kernel) |k| k.deinit();
    map.sun_lattice.deinit();
    map.mips.deinit();
    for (map.trace_kernels) |kernel| kernel.deinit();
    map.traced_written.deinit();
    map.traced_marks.deinit();
    map.traced_lines.deinit();
    map.traced.deinit();
    map.means.deinit();
    if (map.shadow_kernel) |k| k.deinit();
    map.sun_shadow_band.deinit();
    map.sun_shadows.deinit();
    map.sun_ray_clouds.deinit();
    map.sun_ray_depths.deinit();
    map.sun_rays.deinit();
    map.sun_first.deinit();
    map.sun_leaving.deinit();
    map.sun.deinit();
    map.falloff.deinit();
    map.light.deinit();
    map.bounds.deinit();
    map.voxels.deinit();
    map.claim_arguments.deinit();
    map.marked_groups.deinit();
    map.fill_arguments.deinit();
    map.arguments.deinit();
    map.list_spheres.deinit();
    map.list_cells.deinit();
    map.list_heads.deinit();
    map.detail.deinit();
    map.fresh.deinit();
    map.kept_groups.deinit();
    map.kept.deinit();
    map.free.deinit();
    map.slots.deinit();
    map.cursor.deinit();
    map.rows.deinit();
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
    map.slab_defer = 0;
}

fn edgeScale(shift: i8) f32 {
    return if (shift < 0) 0.7 else if (shift > 0) 2.0 else 1.0;
}

/// Chooses a scale tier (`-1` = 0.7x, `0` = 1x, `+1` = 2x) for `base_edge` with
/// hysteresis based on vertical FOV (`half_height = tan(vfov/2)`) and altitude distance
/// from the cloud band, keeping voxel screen size steady across 10°-110° FOV without
/// thrashing bricks while scrolling or flying near a threshold.
fn chooseEdgeShift(current: i8, view: ?View, alt_gap: f64) i8 {
    const hh: f64 = if (view) |v| v.half_height else 0.4;
    // Step up to 2x edge (16m voxels) at wide FOV (>70°) or high altitude (>12km above clouds).
    const want_coarse = (view != null and hh > 0.70) or alt_gap > 1200.0;
    const leave_coarse = (view == null or hh < 0.58) and alt_gap < 900.0;
    if (current > 0) return if (leave_coarse) 0 else 1;
    if (want_coarse) return 1;
    // Step down to 0.7x edge (~5.6m voxels) when zoomed in (<16.5° FOV) and close to the clouds.
    const want_fine = view != null and hh < 0.145 and alt_gap < 600.0;
    const leave_fine = view == null or hh > 0.180 or alt_gap > 800.0;
    if (current < 0) return if (leave_fine) 0 else -1;
    if (want_fine) return -1;
    return 0;
}

/// Places the cascades' boxes and chooses the bricks the frame makes.
/// `cloud_band`, when present, is `[y_min, y_max]` at the bench origin before planet
/// curvature `-dot(xz, xz) / (2 * planet_radius_bench)`.
pub fn follow(map: *BrickMap, camera: [3]f32, sun: [3]f32, view: ?View, cloud_band: ?[2]f64, planet_bench: f64, slabs: ?u32) void {
    const ext = map.shared.extent;
    const sides = [3]u32{ ext[0], ext[1], ext[2] };
    const side_xz: f64 = @floatFromInt(ext[0]);
    const side_y: f64 = @floatFromInt(ext[1]);
    const cascades = map.shared.size[1];

    const cam_x: f64 = camera[0];
    const cam_y: f64 = camera[1];
    const cam_z: f64 = camera[2];
    const cam_curve = if (planet_bench > 0) (cam_x * cam_x + cam_z * cam_z) / (2.0 * planet_bench) else 0;
    const local_band: ?[2]f64 = if (cloud_band) |b| .{ b[0] - cam_curve, b[1] - cam_curve } else null;

    // Option 2: Power-of-two base brick edge scaling with FOV and altitude (with hysteresis).
    const alt_gap: f64 = if (local_band) |band| blk: {
        if (cam_y < band[0]) break :blk band[0] - cam_y;
        if (cam_y > band[1]) break :blk cam_y - band[1];
        break :blk 0;
    } else 0;
    const new_shift = chooseEdgeShift(map.edge_shift, view, alt_gap);
    if (new_shift != map.edge_shift) {
        map.edge_shift = new_shift;
        map.shared.edge[0] = map.base_edge * edgeScale(new_shift);
        map.forget();
    }

    // The snapping down takes up to a snap of the box from the side it is on.
    const fitted_xz = side_xz - 2 * group_bricks;
    const fitted_y = side_y - 2 * group_bricks;
    // Option 3: Rotation-invariant horizontal frustum spread.
    const spread = if (view) |seen| seen.horizontalSpread() else null;
    // Option 1: Near-cloud depth anchor along the view ray.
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
        const edge = @as(f64, map.shared.edge[0]) * @as(f64, @floatFromInt(@as(u32, 1) << @intCast(cascade)));
        const snap = 2 * group_bricks * edge;
        const box_xz = fitted_xz * edge;
        const box_y = fitted_y * edge;

        // Horizontal center: outermost cascade stays centered on camera; inner cascades
        // start at the near-cloud anchor `t0` and extend forward as far as the
        // rotation-invariant frustum fits inside `box_xz`.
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
        // Vertical placement: anchor to the curved cloud band at this cascade's horizontal
        // center so anisotropic Y height always covers the cloud deck without clipping.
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
                const span_axis = @as(f64, @floatFromInt(axis_bricks)) * edge;
                low = std.math.clamp(low, outer, outer + span_axis);
                raw = std.math.clamp(raw, outer, outer + span_axis);
            }
            raw_out.* = raw;
            lowest.* = low;
        }
    }
    if (slabs != null and map.placed) {
        const count = slabs.?;
        assert(std.math.isPowerOfTwo(count) and count * group_bricks <= sides[2]);
        // Apply deadband hysteresis and stagger incremental shifts so turning or flying
        // never rebuilds multiple cascades (or multiple axes of one cascade) in a single
        // frame unless the anchor is about to leave a cascade's safe margin.
        var desired_shifts: [uniforms.brick_cascades_max][4]i32 = @splat(.{ 0, 0, 0, 0 });
        var urgent: [uniforms.brick_cascades_max]bool = @splat(false);
        var drift_score: [uniforms.brick_cascades_max]f64 = @splat(0);
        var any_urgent = false;
        for (0..cascades) |cascade| {
            const edge = @as(f64, map.shared.edge[0]) * @as(f64, @floatFromInt(@as(u32, 1) << @intCast(cascade)));
            const snap = 2 * group_bricks * edge;
            const cur = map.shared.corners[cascade];
            var whole: i32 = 0;
            var is_urgent = false;
            var max_drift: f64 = 0;
            for (0..3) |axis| {
                const c: f64 = cur[axis];
                const raw = raw_lows[cascade][axis];
                const at: f64 = anchor[axis];
                const axis_bricks = sides[axis];
                const axis_side: f64 = @floatFromInt(axis_bricks);
                var w = wanted[cascade][axis];
                const near_edge = (at < c + 2.0 * edge and w < c) or (at > c + (axis_side - 2.0) * edge and w > c);
                if (near_edge) is_urgent = true;
                // 0.25 * snap (4-brick) deadband hysteresis around the current snapped corner.
                if (!near_edge and raw >= c - 0.25 * snap and raw < c + 1.25 * snap) {
                    w = c;
                }
                const by: i32 = @intFromFloat(@round((w - c) / edge));
                desired_shifts[cascade][axis] = by;
                if (@abs(by) >= axis_bricks) {
                    whole = 1;
                    is_urgent = true;
                }
                if (by != 0) {
                    const d = @abs(raw - (c + 0.5 * snap)) / snap;
                    max_drift = @max(max_drift, d);
                }
            }
            desired_shifts[cascade][3] = whole;
            urgent[cascade] = is_urgent;
            drift_score[cascade] = max_drift;
            if (is_urgent) any_urgent = true;
        }
        // Pick at most one non-urgent cascade to shift this frame (largest drift, preferring
        // finer cascades on ties).
        var chosen: ?usize = null;
        if (!any_urgent) {
            var best_score: f64 = -1;
            for (0..cascades) |cascade| {
                const s = desired_shifts[cascade];
                if (s[3] == 0 and s[0] == 0 and s[1] == 0 and s[2] == 0) continue;
                // Slight bias toward finer cascades so near-camera detail updates first.
                const score = drift_score[cascade] + 0.05 * @as(f64, @floatFromInt(cascades - 1 - cascade));
                if (score > best_score) {
                    best_score = score;
                    chosen = cascade;
                }
            }
        }
        var any_shifted = false;
        for (0..cascades) |cascade| {
            const edge = @as(f64, map.shared.edge[0]) * @as(f64, @floatFromInt(@as(u32, 1) << @intCast(cascade)));
            const cur = map.shared.corners[cascade];
            const allow = urgent[cascade] or (chosen != null and chosen.? == cascade);
            if (!allow) {
                map.shared.shifts[cascade] = .{ 0, 0, 0, 0 };
                for (0..3) |axis| wanted[cascade][axis] = cur[axis];
                continue;
            }
            var s = desired_shifts[cascade];
            // For non-urgent incremental shifts, move at most one axis per frame so a
            // diagonal pan never rebuilds 44-58% of a cascade in a single frame.
            if (!urgent[cascade] and s[3] == 0) {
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
                    if (axis != best_axis) s[axis] = 0;
                }
            }
            map.shared.shifts[cascade] = s;
            for (0..3) |axis| {
                wanted[cascade][axis] = @as(f64, cur[axis]) + @as(f64, @floatFromInt(s[axis])) * edge;
            }
            if (s[3] != 0 or s[0] != 0 or s[1] != 0 or s[2] != 0) any_shifted = true;
        }
        // On a shift frame, defer the background periodic slab refresh (up to 2 frames in
        // a row) so we don't pay for both a cascade shift and a 7-cascade slab simultaneously.
        if (any_shifted and map.slab_defer < 2) {
            map.slab_defer += 1;
            map.shared.refresh = .{ 1, 0, std.math.maxInt(u32), count };
        } else {
            map.slab_defer = 0;
            const slab = map.slab % (sides[2] / group_bricks);
            map.shared.refresh = .{ 1, 0, slab, count };
            map.slab = slab + 1;
        }
    } else {
        map.shared.refresh = .{ 0, @intFromBool(slabs == null), 0, 1 };
        map.shared.shifts = @splat(.{ 0, 0, 0, 1 });
        map.placed = slabs != null;
        map.slab_defer = 0;
    }
    for (wanted[0..cascades], map.shared.corners[0..cascades]) |want, *corner| {
        for (corner[0..3], want) |*c, w| c.* = @floatCast(w);
    }
    // The first direction is across the sun's and the axis the sun's lies least along.
    var least: usize = 0;
    for (sun, 0..) |along, axis| {
        if (@abs(along) < @abs(sun[least])) least = axis;
    }
    var axis: [3]f64 = @splat(0);
    axis[least] = 1;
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
    for (map.shared.corners[0..cascades], map.shared.sun_corners[0..cascades], 0..) |corner, *sun_corner, cascade| {
        const edge = map.shared.edge[0] * @as(f32, @floatFromInt(@as(u32, 1) << @intCast(cascade)));
        const voxel = @as(f64, edge) / (brick_samples - 1);
        for (sun_corner[0..2], across) |*in_lattice, direction| {
            var at: f64 = 0;
            var lowest: f64 = 0;
            for (corner[0..3], direction, box_voxels) |c, d, bv| {
                at += c * d / voxel;
                lowest += @min(d, 0) * bv;
            }
            in_lattice.* = @floatCast(at - (@floor(at + lowest) - sun_ray_margin));
        }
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

/// Makes the bricks `follow` chose of the spheres in the pool's first
/// `pool_threads` places, filled as a cumulus sky's where `cumulus`.
pub fn build(map: *BrickMap, run: CloudBench.Run, pool_threads: u32, cumulus: bool) gpu.Error!void {
    const keeps = map.shared.refresh[0] != 0;
    for (&map.kernels, steps) |*slot, step| {
        switch (step.over) {
            .pool => if (keeps) try run.dispatch(slot.*.?, slot.*.?.groups(Spheres.rows(map.shared.size[2]))) else continue,
            .moved => {
                const kernel = slot.*.?;
                const bricks = tableLength(map.shared.extent[0], map.shared.extent[1], 1);
                var moved = false;
                for (map.shared.shifts[0..map.shared.size[1]], 0..) |shift, cascade| {
                    if (shift[3] != 0 or std.mem.eql(i32, shift[0..3], &.{ 0, 0, 0 })) continue;
                    map.shared.lists[3] = @intCast(cascade);
                    try run.dispatch(kernel, kernel.groups(Spheres.rows(bricks)));
                    try run.dispatch(map.shift_kernel, map.shift_kernel.groups(Spheres.rows(bricks)));
                    moved = true;
                }
                if (!moved) continue;
            },
            .cells => try run.dispatch(slot.*.?, slot.*.?.groups(Spheres.rows(listCells(map.shared.extent[0], map.shared.extent[1], map.shared.size[1])))),
            .listed_cells => try run.dispatch(slot.*.?, slot.*.?.groups(Spheres.rows(map.shared.lists[1]))),
            .spheres => if (pool_threads > 0) try run.dispatch(slot.*.?, slot.*.?.groups(Spheres.rows(pool_threads))),
            .once => try run.dispatch(slot.*.?, .{ 1, 1, 1 }),
            .claims => try run.dispatchIndirect(slot.*.?, map.claim_arguments, 0),
            .fresh => {
                const fill_kernel = if (cumulus) map.cumulus_fill else try CloudBench.Kernel.ensure(slot, run.mode.device, "modes/cloud_bricks", step.entry);
                try run.dispatchIndirect(fill_kernel, map.fill_arguments, 0);
            },
            .filled => try run.dispatchIndirect(slot.*.?, map.fill_arguments, 0),
        }
        if (step.lap) |name| try run.lap(name);
    }
}

/// Finds the most the density reads in each brick `build` gave a slot, which the
/// kernels that track collisions take a brick's majorant from.
pub fn bound(map: *BrickMap, run: CloudBench.Run) gpu.Error!void {
    const kernel = try CloudBench.Kernel.ensure(&map.bounds_kernel, run.mode.device, "modes/cloud_bricks", "bound_bricks");
    try run.dispatchIndirect(kernel, map.arguments, 0);
    try run.lap("bricks: bounds");
}

/// Makes the sun depths of the bricks `build` made.
pub fn sunDepths(map: *BrickMap, run: CloudBench.Run) gpu.Error!void {
    const rays = map.shared.lists[2];
    for (&map.sun_kernels, sun_steps) |*slot, step| {
        const kernel = try CloudBench.Kernel.ensure(slot, run.mode.device, "modes/cloud_sun", step.entry);
        switch (step.over) {
            .slots => try run.dispatchIndirect(kernel, map.arguments, 0),
            .rays => try run.dispatch(kernel, kernel.groups(.{ rays, rays, map.shared.size[1] })),
        }
        try run.lap(step.lap);
    }
}

/// Traces the clouds' shadows on the air from the bricks `build` made, a cascade at a
/// time from the last, each reading the one after's.
pub fn shadowLines(map: *BrickMap, run: CloudBench.Run) gpu.Error!void {
    const kernel = try CloudBench.Kernel.ensure(&map.shadow_kernel, run.mode.device, "modes/cloud_sun", "trace_shadow_lines");
    const side = map.shared.lists[2] / shadow_line_rays;
    var cascade = map.shared.size[1];
    while (cascade > 0) {
        cascade -= 1;
        map.shared.lists[3] = cascade;
        try run.dispatch(kernel, kernel.groups(.{ side, side, 1 }));
    }
    try run.lap("air: shadows");
}

/// Walks every slot's lattice of points to its brick's sun plane, and where the view
/// network's narrow taps read the bricks' mips makes those, once `build` made the bricks.
pub fn sunLattice(map: *BrickMap, run: CloudBench.Run) gpu.Error!void {
    const kernel = try CloudBench.Kernel.ensure(&map.lattice_kernel, run.mode.device, "modes/cloud_sun", "sun_lattice");
    try run.dispatchIndirect(kernel, map.arguments, 0);
    try run.lap("bricks: sun lattice");
}

/// The sun's depths and the clouds' shadows on the air from one trace of each cascade's
/// lines, once `build` made the bricks: the lines the slots' bricks hold marked, every
/// marked line and line of the air's shadows traced, then each slot's lines that missed its
/// brick filled from the nearest that did not.
pub fn traceSun(map: *BrickMap, run: CloudBench.Run) gpu.Error!void {
    const lines = map.shared.lists[2] / trace_spacing;
    for (map.trace_kernels, trace_steps) |kernel, step| {
        switch (step.over) {
            .slots => try run.dispatchIndirect(kernel, map.arguments, 0),
            .lines => try run.dispatch(kernel, kernel.groups(.{ lines, lines, map.shared.size[1] })),
        }
        try run.lap(step.lap);
    }
}

/// Blurs the bricks `build` made into the pyramid, once `sunDepths` and `shadowLines`
/// made their sun depths and the shadows on the air: every slot's mean beam, every
/// cascade's bricks' means, the cells the cascade before covers taken from that one a
/// cascade at a time, then each level from the one before.
pub fn makePyramid(map: *BrickMap, run: CloudBench.Run) gpu.Error!void {
    const ext = map.shared.extent;
    const cascades = map.shared.size[1];
    const base, const cover, const halve = map.pyramid_kernels;
    try run.dispatchIndirect(map.sunlit_kernel, map.arguments, 0);
    try run.dispatch(base, base.groups(.{ ext[0], ext[1], ext[2] * cascades }));
    for (1..cascades) |cascade| {
        map.shared.lists[3] = @intCast(cascade);
        try run.dispatch(cover, cover.groups(.{ ext[0], ext[1], ext[2] }));
    }
    var level: u32 = 1;
    while (ext[0] >> @intCast(level) > 0) : (level += 1) {
        const cx = @max(ext[0] >> @intCast(level), 1);
        const cy = @max(ext[1] >> @intCast(level), 1);
        const cz = @max(ext[2] >> @intCast(level), 1);
        map.shared.lists[3] = level;
        try run.dispatch(halve, halve.groups(.{ cx, cy, cz * cascades }));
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
        .brick_rows, .brick_rows_target => .{ .buffer = map.rows },
        .brick_cursor => .{ .buffer = map.cursor },
        .brick_slots => .{ .buffer = map.slots },
        .brick_free => .{ .buffer = map.free },
        .brick_kept => .{ .buffer = map.kept },
        .brick_kept_groups => .{ .buffer = map.kept_groups },
        .brick_fresh => .{ .buffer = map.fresh },
        .brick_detail => .{ .buffer = map.detail },
        .list_heads, .list_heads_target => .{ .buffer = map.list_heads },
        .list_cells_target => .{ .buffer = map.list_cells },
        .list_spheres, .list_spheres_target => .{ .buffer = map.list_spheres },
        .brick_arguments => .{ .buffer = map.arguments },
        .brick_fill_arguments => .{ .buffer = map.fill_arguments },
        .brick_marked_groups => .{ .buffer = map.marked_groups },
        .brick_claim_arguments => .{ .buffer = map.claim_arguments },
        .brick_voxels, .brick_voxels_target => .{ .texture = map.voxels },
        .brick_bounds, .brick_bounds_target => .{ .buffer = map.bounds },
        .brick_light, .brick_light_target => .{ .texture = map.light },
        .brick_falloff, .brick_falloff_target => .{ .texture = map.falloff },
        .brick_sun, .brick_sun_target => .{ .texture = map.sun },
        .brick_sun_leaving_target => .{ .texture = map.sun_leaving },
        .brick_sun_first, .brick_sun_first_target => .{ .buffer = map.sun_first },
        .sun_rays_target => .{ .texture = map.sun_rays },
        .sun_ray_depths, .sun_ray_depths_target => .{ .texture = map.sun_ray_depths },
        .sun_ray_clouds_target => .{ .texture = map.sun_ray_clouds },
        .sun_shadows, .sun_shadows_target => .{ .texture = map.sun_shadows },
        .sun_shadow_band, .sun_shadow_band_target => .{ .buffer = map.sun_shadow_band },
        .brick_means, .brick_means_target => .{ .buffer = map.means },
        .brick_sunlit, .brick_sunlit_target => .{ .buffer = map.sunlit },
        .brick_sun_lattice, .brick_sun_lattice_target => .{ .buffer = map.sun_lattice },
        .brick_pyramid, .brick_pyramid_target => .{ .texture = map.pyramid },
        .brick_mips, .brick_mips_target => .{ .texture = map.mips },
        .brick_traced, .brick_traced_target => .{ .texture = map.traced },
        .traced_lines, .traced_lines_target => .{ .texture = map.traced_lines },
        .traced_marks => .{ .buffer = map.traced_marks },
        .traced_written => .{ .buffer = map.traced_written },
    };
}
