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
shadow_kernel: CloudBench.Kernel,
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
lattice_kernel: CloudBench.Kernel,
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
/// The kernels that make the sun depths, in `sun_steps`' order.
sun_kernels: [sun_steps.len]CloudBench.Kernel,
/// The kernels that make the bricks, in `steps`' order.
kernels: [steps.len]CloudBench.Kernel,
/// `fill_bricks` for a cumulus sky, a thread to a run of samples.
cumulus_fill: CloudBench.Kernel,
bounds_kernel: CloudBench.Kernel,
/// Whether the bricks may be kept: false before any are made, and where the last
/// frame left out the bricks that the cascade before each covers.
placed: bool,
/// The slab the next frame that keeps bricks makes.
slab: u32,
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
    /// Bricks per axis of a cascade, a multiple of four groups.
    bricks: u32,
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
    assert(settings.cascades > 0 and settings.cascades <= uniforms.brick_cascades_max);
    const slot_count = settings.pool_side * settings.pool_side * settings.pool_depth;
    const table = try initBuffer(device, tableLength(settings.bricks, settings.cascades), .{}, "cloud brick table");
    errdefer table.deinit();
    const groups = try initBuffer(device, tableLength(settings.bricks / group_bricks, settings.cascades), .{}, "cloud brick groups");
    errdefer groups.deinit();
    const rows = try initBuffer(device, 2 * settings.cascades, .{}, "cloud brick rows");
    errdefer rows.deinit();
    const cursor = try initBuffer(device, @sizeOf(Usage) / @sizeOf(u32), .{ .copy_source = true }, "cloud brick cursor");
    errdefer cursor.deinit();
    const slots = try initBuffer(device, slot_count, .{}, "cloud brick slots");
    errdefer slots.deinit();
    const free = try initBuffer(device, slot_count, .{}, "cloud brick slots given up");
    errdefer free.deinit();
    const kept = try initBuffer(device, tableLength(settings.bricks, 1), .{}, "cloud bricks kept");
    errdefer kept.deinit();
    const kept_groups = try initBuffer(device, tableLength(settings.bricks / group_bricks, 1), .{}, "cloud brick groups kept");
    errdefer kept_groups.deinit();
    const fresh = try initBuffer(device, slot_count, .{}, "cloud brick slots to fill");
    errdefer fresh.deinit();
    const detail = try initBuffer(device, slot_count, .{}, "cloud brick billow scales");
    errdefer detail.deinit();
    const list_heads = try initBuffer(device, listCells(settings.bricks, settings.cascades), .{}, "cloud sphere list heads");
    errdefer list_heads.deinit();
    const list_cells = try initBuffer(device, listedCells(settings.list_words), .{}, "cloud sphere list cells");
    errdefer list_cells.deinit();
    const list_spheres = try initBuffer(device, settings.list_words, .{}, "cloud sphere lists");
    errdefer list_spheres.deinit();
    const arguments = try initBuffer(device, 3, .{ .indirect_arguments = true }, "cloud brick arguments");
    errdefer arguments.deinit();
    const fill_arguments = try initBuffer(device, 3, .{ .indirect_arguments = true }, "cloud brick fill arguments");
    errdefer fill_arguments.deinit();
    const marked_groups = try initBuffer(device, tableLength(settings.bricks / group_bricks, settings.cascades), .{}, "cloud brick groups marked");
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
    // A cascade's box spans its voxels times the root of three across the sun at most.
    const box_rays: u32 = @intFromFloat(@ceil(@as(f64, @floatFromInt(settings.bricks * (brick_samples - 1))) * @sqrt(3.0)));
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
    const shadow_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_sun", "trace_shadow_lines", &.{});
    errdefer shadow_kernel.deinit();
    const means = try initBuffer(device, slot_count, .{}, "cloud brick means");
    errdefer means.deinit();
    const sunlit = try initBuffer(device, slot_count, .{}, "cloud brick sun beams");
    errdefer sunlit.deinit();
    const sunlit_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_sun", "sunlit_bricks", &.{});
    errdefer sunlit_kernel.deinit();
    const sun_lattice = try initBuffer(device, slot_count * lattice_words, .{}, "cloud brick sun lattices");
    errdefer sun_lattice.deinit();
    const lattice_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_sun", "sun_lattice", &.{});
    errdefer lattice_kernel.deinit();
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
        .height = settings.bricks,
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
    var sun_kernels: [sun_steps.len]CloudBench.Kernel = undefined;
    var sun_compiled: usize = 0;
    errdefer for (sun_kernels[0..sun_compiled]) |kernel| kernel.deinit();
    for (&sun_kernels, sun_steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_sun", step.entry, &.{});
        sun_compiled += 1;
    }
    var kernels: [steps.len]CloudBench.Kernel = undefined;
    var compiled: usize = 0;
    errdefer for (kernels[0..compiled]) |kernel| kernel.deinit();
    for (&kernels, steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_bricks", step.entry, &.{});
        compiled += 1;
    }
    const cumulus_fill: CloudBench.Kernel = try .init(device, "modes/cloud_bricks", "fill_cumulus_bricks", &.{});
    errdefer cumulus_fill.deinit();
    const bounds_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_bricks", "bound_bricks", &.{});
    errdefer bounds_kernel.deinit();
    const shift_kernel: CloudBench.Kernel = try .init(device, "modes/cloud_bricks", "shift_bricks", &.{});
    errdefer shift_kernel.deinit();
    return .{
        .shared = .{
            .size = .{ settings.bricks, settings.cascades, slot_count, settings.pool_side },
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
        .shadow_kernel = shadow_kernel,
        .means = means,
        .sunlit = sunlit,
        .sunlit_kernel = sunlit_kernel,
        .sun_lattice = sun_lattice,
        .lattice_kernel = lattice_kernel,
        .mips = mips,
        .traced = traced,
        .traced_lines = traced_lines,
        .traced_marks = traced_marks,
        .traced_written = traced_written,
        .trace_kernels = trace_kernels,
        .pyramid = pyramid,
        .pyramid_kernels = pyramid_kernels,
        .sun_kernels = sun_kernels,
        .kernels = kernels,
        .cumulus_fill = cumulus_fill,
        .bounds_kernel = bounds_kernel,
        .placed = false,
        .slab = 0,
        .shift_kernel = shift_kernel,
    };
}

/// The entries of a table of `cascades` cubes of `side` an axis.
fn tableLength(side: u32, cascades: u32) u64 {
    return @as(u64, side) * side * side * cascades;
}

/// The cells that may list any sphere: a list takes two words at the least, its count
/// and a sphere.
fn listedCells(list_words: u32) u32 {
    return list_words / 2;
}

/// The cells of the spheres' lists: every cascade's bricks, and its cells of twice the
/// edge level by level up to a group's.
fn listCells(bricks: u32, cascades: u32) u64 {
    var cells: u64 = 0;
    for (0..list_levels) |level| cells += tableLength(bricks >> @intCast(level), cascades);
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
    map.bounds_kernel.deinit();
    map.cumulus_fill.deinit();
    for (map.kernels) |kernel| kernel.deinit();
    for (map.sun_kernels) |kernel| kernel.deinit();
    for (map.pyramid_kernels) |kernel| kernel.deinit();
    map.pyramid.deinit();
    map.sunlit_kernel.deinit();
    map.sunlit.deinit();
    map.lattice_kernel.deinit();
    map.sun_lattice.deinit();
    map.mips.deinit();
    for (map.trace_kernels) |kernel| kernel.deinit();
    map.traced_written.deinit();
    map.traced_marks.deinit();
    map.traced_lines.deinit();
    map.traced.deinit();
    map.means.deinit();
    map.shadow_kernel.deinit();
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

    /// Per axis, how far the view's four corner rays reach below and above the camera
    /// by a unit of depth, neither past zero as the camera itself is seen from.
    fn spans(view: View) [3][2]f64 {
        var reach: [3][2]f64 = @splat(.{ 0, 0 });
        for ([_]f32{ -view.half_width, view.half_width }) |across| {
            for ([_]f32{ -view.half_height, view.half_height }) |along| {
                for (&reach, view.forward, view.right, view.up) |*span, f, r, u| {
                    const at: f64 = f + across * r + along * u;
                    span.* = .{ @min(span[0], at), @max(span[1], at) };
                }
            }
        }
        return reach;
    }
};

/// Has the next frame make every brick.
pub fn forget(map: *BrickMap) void {
    map.placed = false;
}

/// Places the cascades' boxes and chooses the bricks the frame makes. Each box lies
/// where it is wanted: two groups of its bricks at a time, so that its voxels stay
/// where they are while the camera moves within a group and its box is made of whole
/// groups of the next cascade, which lies about it. The last is centred on `camera`,
/// so that what lies behind is held too. The others are centred on it as well where
/// `view` is null; else each lies over the view, from the camera out to the greatest
/// depth its box holds all of, the room left along an axis split to both sides, and
/// then inside the cascade after it.
///
/// Where `slabs` is null, or no bricks may be kept, the frame makes every brick,
/// leaving out those the cascade before each covers only where `slabs` is null. Else
/// it keeps the bricks of earlier frames and makes those a box moved onto, all of a
/// cascade whose box moved by its side or more, and the next of `slabs` slabs of
/// each cascade, the bricks whose row of groups along z in the bench frame is the
/// slab's of every `slabs`, so that each brick is made anew every `slabs` frames and
/// each frame's share of the clouds is spread over the box. A cascade that is kept may come to lie partly outside the next, and the
/// cascade before may move off bricks it covered when they were made, so a frame
/// that keeps any leaves none out.
///
/// Each cascade's lattice of the rays of the sun, which lies towards the unit `sun`,
/// has a ray pass through the bench frame's origin, so that the rays too stay where
/// they are, and starts `sun_ray_margin` rays before the box.
pub fn follow(map: *BrickMap, camera: [3]f32, sun: [3]f32, view: ?View, slabs: ?u32) void {
    const side: f64 = @floatFromInt(map.shared.size[0]);
    const cascades = map.shared.size[1];
    // The snapping down takes up to a snap of the box from the side it is on.
    const fitted = side - 2 * group_bricks;
    const spans: ?[3][2]f64 = if (view) |seen| seen.spans() else null;
    var widest: f64 = 0;
    if (spans) |reach| {
        for (reach) |span| widest = @max(widest, span[1] - span[0]);
    }
    var wanted: [uniforms.brick_cascades_max][3]f64 = undefined;
    var from_last: u32 = 0;
    while (from_last < cascades) : (from_last += 1) {
        const cascade = cascades - 1 - from_last;
        const edge = @as(f64, map.shared.edge[0]) * @as(f64, @floatFromInt(@as(u32, 1) << @intCast(cascade)));
        const snap = 2 * group_bricks * edge;
        for (&wanted[cascade], camera, 0..) |*lowest, at, axis| {
            var low = @floor((at - 0.5 * fitted * edge) / snap) * snap;
            if (from_last > 0) {
                if (spans) |reach| {
                    const depth = fitted * edge / widest;
                    const room = fitted * edge - depth * (reach[axis][1] - reach[axis][0]);
                    low = @floor((at + depth * reach[axis][0] - 0.5 * room) / snap) * snap;
                }
                const outer = wanted[cascade + 1][axis];
                low = std.math.clamp(low, outer, outer + side * edge);
            }
            lowest.* = low;
        }
    }
    const sides: u32 = map.shared.size[0];
    if (slabs != null and map.placed) {
        const count = slabs.?;
        assert(std.math.isPowerOfTwo(count) and count * group_bricks <= sides);
        const slab = map.slab % (sides / group_bricks);
        map.shared.refresh = .{ 1, 0, slab, count };
        map.slab = slab + 1;
        for (wanted[0..cascades], map.shared.corners[0..cascades], map.shared.shifts[0..cascades], 0..) |want, corner, *shift, cascade| {
            const edge = @as(f64, map.shared.edge[0]) * @as(f64, @floatFromInt(@as(u32, 1) << @intCast(cascade)));
            var whole: i32 = 0;
            for (shift[0..3], want, corner[0..3]) |*by, w, c| {
                by.* = @intFromFloat(@round((w - c) / edge));
                if (@abs(by.*) >= sides) whole = 1;
            }
            shift[3] = whole;
        }
    } else {
        map.shared.refresh = .{ 0, @intFromBool(slabs == null), 0, 1 };
        map.shared.shifts = @splat(.{ 0, 0, 0, 1 });
        map.placed = slabs != null;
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
    const box_voxels: f64 = side * (brick_samples - 1);
    for (map.shared.corners[0..cascades], map.shared.sun_corners[0..cascades], 0..) |corner, *sun_corner, cascade| {
        const edge = map.shared.edge[0] * @as(f32, @floatFromInt(@as(u32, 1) << @intCast(cascade)));
        const voxel = @as(f64, edge) / (brick_samples - 1);
        for (sun_corner[0..2], across) |*in_lattice, direction| {
            var at: f64 = 0;
            var lowest: f64 = 0;
            for (corner[0..3], direction) |c, d| {
                at += c * d / voxel;
                lowest += @min(d, 0) * box_voxels;
            }
            in_lattice.* = @floatCast(at - (@floor(at + lowest) - sun_ray_margin));
        }
    }
}

/// How many pixels a voxel spans at most where a view `lines` pixels high is handed
/// from a cascade to the one after it, placed as `follow` places them.
pub fn voxelPixels(map: *const BrickMap, view: ?View, half_height: f32, lines: u32) f64 {
    const side: f64 = @floatFromInt(map.shared.size[0]);
    // A box about the camera holds the view to half its side.
    var widest: f64 = 2;
    if (view) |seen| {
        widest = 0;
        for (seen.spans()) |span| widest = @max(widest, span[1] - span[0]);
    }
    // In voxels of the cascade after, the depth a box holds all of the view to.
    const depth = 0.5 * (brick_samples - 1) * (side - 2 * group_bricks) / widest;
    return @as(f64, @floatFromInt(lines)) / (2 * half_height * depth);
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
    for (map.kernels, steps) |kernel, step| {
        switch (step.over) {
            .pool => if (keeps) try run.dispatch(kernel, kernel.groups(Spheres.rows(map.shared.size[2]))) else continue,
            .moved => {
                const bricks = tableLength(map.shared.size[0], 1);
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
            .cells => try run.dispatch(kernel, kernel.groups(Spheres.rows(listCells(map.shared.size[0], map.shared.size[1])))),
            .listed_cells => try run.dispatch(kernel, kernel.groups(Spheres.rows(map.shared.lists[1]))),
            .spheres => if (pool_threads > 0) try run.dispatch(kernel, kernel.groups(Spheres.rows(pool_threads))),
            .once => try run.dispatch(kernel, .{ 1, 1, 1 }),
            .claims => try run.dispatchIndirect(kernel, map.claim_arguments, 0),
            .fresh => try run.dispatchIndirect(if (cumulus) map.cumulus_fill else kernel, map.fill_arguments, 0),
            .filled => try run.dispatchIndirect(kernel, map.fill_arguments, 0),
        }
        if (step.lap) |name| try run.lap(name);
    }
}

/// Finds the most the density reads in each brick `build` gave a slot, which the
/// kernels that track collisions take a brick's majorant from.
pub fn bound(map: *const BrickMap, run: CloudBench.Run) gpu.Error!void {
    try run.dispatchIndirect(map.bounds_kernel, map.arguments, 0);
    try run.lap("bricks: bounds");
}

/// Makes the sun depths of the bricks `build` made.
pub fn sunDepths(map: *const BrickMap, run: CloudBench.Run) gpu.Error!void {
    const rays = map.shared.lists[2];
    for (map.sun_kernels, sun_steps) |kernel, step| {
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
    const side = map.shared.lists[2] / shadow_line_rays;
    var cascade = map.shared.size[1];
    while (cascade > 0) {
        cascade -= 1;
        map.shared.lists[3] = cascade;
        try run.dispatch(map.shadow_kernel, map.shadow_kernel.groups(.{ side, side, 1 }));
    }
    try run.lap("air: shadows");
}

/// Walks every slot's lattice of points to its brick's sun plane, and where the view
/// network's narrow taps read the bricks' mips makes those, once `build` made the bricks.
pub fn sunLattice(map: *BrickMap, run: CloudBench.Run) gpu.Error!void {
    try run.dispatchIndirect(map.lattice_kernel, map.arguments, 0);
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
    const side = map.shared.size[0];
    const cascades = map.shared.size[1];
    const base, const cover, const halve = map.pyramid_kernels;
    try run.dispatchIndirect(map.sunlit_kernel, map.arguments, 0);
    try run.dispatch(base, base.groups(.{ side, side, side * cascades }));
    for (1..cascades) |cascade| {
        map.shared.lists[3] = @intCast(cascade);
        try run.dispatch(cover, cover.groups(.{ side, side, side }));
    }
    var level: u32 = 1;
    while (side >> @intCast(level) > 0) : (level += 1) {
        const cells = side >> @intCast(level);
        map.shared.lists[3] = level;
        try run.dispatch(halve, halve.groups(.{ cells, cells, cells * cascades }));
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
