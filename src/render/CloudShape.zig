//! A procedural cloud's voxels made on the GPU (shaders/modes/cloud_shape.slang): the
//! steps of src/assets/ProceduralCloud.zig's `Noise.passes`, each a kernel over the
//! grid, from the cloud's spheres to all the bench reads of a volume: its density as
//! DensityAtlas encodes it, its majorants, its density's levels and the distances its
//! occupancy starts from. Nothing is read back: a pass's stretch and mean stay in a
//! buffer the next kernel reads, and every result is written where the bench's shaders
//! read it.
//!
//! The distance to the surface is the host's squared distance transform cut off at the
//! taps a pass needs: exact wherever a pass reads its noise or its slope, and of the
//! right sign everywhere else.

const CloudShape = @This();

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../gpu.zig");
const BillowTables = @import("../assets/BillowTables.zig");
const CloudVolume = @import("../assets/CloudVolume.zig");
const ProceduralCloud = @import("../assets/ProceduralCloud.zig");
const Laps = @import("../Laps.zig");
const CloudBench = @import("CloudBench.zig");

device: gpu.Device,
kernels: *const Kernels,
spheres: gpu.Buffer,
bricks: gpu.Buffer,
histogram: gpu.Buffer,
calibration: gpu.Buffer,
mask: gpu.Texture,
/// The two a step reads from and writes to, in turn.
fields: [2]gpu.Texture,
uniforms: Uniforms,

const Step = enum {
    classify,
    rasterize,
    blur,
    distance_first,
    distance_line,
    clear_histogram,
    measure,
    count_groups,
    stretch,
    sum_groups,
    mean,
    displace,
    majorants,
    coarser_majorants,
    levels,
    coarser_levels,
    occupancy_seed,
    occupancy_line,
};

/// The steps' kernels, which every cloud's bake shares.
pub const Kernels = struct {
    steps: std.EnumArray(Step, gpu.Kernel),

    pub fn init(device: gpu.Device) gpu.Kernel.LayoutError!Kernels {
        var steps: std.EnumArray(Step, gpu.Kernel) = .initUndefined();
        var made: usize = 0;
        errdefer for (std.enums.values(Step)[0..made]) |step| steps.get(step).deinit();
        inline for (comptime std.enums.values(Step)) |step| {
            steps.set(step, try .init(device, "modes/cloud_shape", @tagName(step), &.{}));
            made += 1;
        }
        try steps.get(.classify).checkLayout(Uniforms, "shape");
        return .{ .steps = steps };
    }

    pub fn deinit(kernels: *Kernels) void {
        for (kernels.steps.values) |kernel| kernel.deinit();
        kernels.* = undefined;
    }
};

/// Where a bake writes: the textures the bench's volumes share, and the cloud's place
/// in each.
pub const Targets = struct {
    density: gpu.Texture,
    density_first: [3]u32,
    majorants: gpu.Texture,
    /// The first slice of each walk level's cells, the finest level first.
    majorant_firsts: []const u32,
    levels: gpu.Texture,
    /// The first slice of the density's first level, the others after it, and how
    /// many there are.
    level_first: u32,
    level_count: u32,
    occupancy: gpu.Texture,
};

/// shaders/modes/cloud_shape.slang's ShapeUniforms.
const Uniforms = extern struct {
    voxels: [4]u32,
    bricks: [4]u32,
    origin: [4]f32,
    pass: [4]f32,
    line: [4]u32,
    noise_seeds: [4]u32,
    noise: [4]f32,
    features: [4]f32,
    density_first: [4]u32,
    cells: [4]u32,
    finer: [4]u32,
    scale: [4]f32,
    weights: [weight_rows][4]f32,
};

const weight_rows = 8;
/// BRICK_VALUES, HISTOGRAM_BINS, HISTOGRAM_GROUPS and FAR there.
const brick_values = 16;
const histogram_bins = 1 << 18;
const histogram_groups = 1 << 9;
const far = 4095;
/// A brick is a majorant's cell and a cell of the density's first level.
const brick_voxels = CloudVolume.majorant_cell;

const log = std.log.scoped(.cloud_shape);

comptime {
    assert(2 * ProceduralCloud.gaussian_radius + 1 <= 4 * weight_rows);
}

/// Holds what the bake of a grid of `size` voxels from `origin`, recipe units, works
/// in, and the cluster's `spheres`, recipe units.
pub fn init(device: gpu.Device, kernels: *const Kernels, spheres: []const [4]f32, size: [3]u32, origin: [3]f32) gpu.Error!CloudShape {
    const bricks = CloudBench.coarserCells(size, brick_voxels);
    const sphere_buffer: gpu.Buffer = try .init(device, .{
        .size = std.mem.sliceAsBytes(spheres).len,
        .element_size = @sizeOf([4]f32),
        .usage = .{ .shader_resource = true },
        .memory = .device,
        .label = "cloud shape spheres",
    }, std.mem.sliceAsBytes(spheres));
    errdefer sphere_buffer.deinit();
    const brick_buffer = try initWorkBuffer(device, @as(u64, bricks[0]) * bricks[1] * bricks[2] * brick_values, u32, "cloud shape bricks");
    errdefer brick_buffer.deinit();
    const histogram = try initWorkBuffer(device, 2 * histogram_bins + 3 * histogram_groups, u32, "cloud shape histogram");
    errdefer histogram.deinit();
    const calibration = try initWorkBuffer(device, ProceduralCloud.pass_count, [4]f32, "cloud shape calibration");
    errdefer calibration.deinit();
    const mask = try initGrid(device, size, .r8_unorm, "cloud shape mask");
    errdefer mask.deinit();
    const first = try initGrid(device, size, .r32_float, "cloud shape field");
    errdefer first.deinit();
    const second = try initGrid(device, size, .r32_float, "cloud shape work");
    errdefer second.deinit();

    var weights: [weight_rows][4]f32 = @splat(@splat(0));
    const radius = ProceduralCloud.gaussian_radius;
    var weight_sum: f32 = 0;
    for (0..2 * radius + 1) |tap| {
        const x = (@as(f32, @floatFromInt(tap)) - radius) * ProceduralCloud.voxel / ProceduralCloud.presmooth;
        weights[tap / 4][tap % 4] = @exp(-0.5 * x * x);
        weight_sum += weights[tap / 4][tap % 4];
    }
    for (0..2 * radius + 1) |tap| weights[tap / 4][tap % 4] /= weight_sum;

    return .{
        .device = device,
        .kernels = kernels,
        .spheres = sphere_buffer,
        .bricks = brick_buffer,
        .histogram = histogram,
        .calibration = calibration,
        .mask = mask,
        .fields = .{ first, second },
        .uniforms = .{
            .voxels = .{ size[0], size[1], size[2], brick_voxels },
            .bricks = .{ bricks[0], bricks[1], bricks[2], @intCast(spheres.len) },
            .origin = .{ origin[0], origin[1], origin[2], ProceduralCloud.voxel },
            .pass = .{ 0, 0, 0, ProceduralCloud.margin },
            .line = @splat(0),
            .noise_seeds = .{ 0, BillowTables.octave_count, BillowTables.octave_seed, BillowTables.cell_seed },
            .noise = .{ BillowTables.octave_gain, BillowTables.fold_gain, BillowTables.cell_blend, BillowTables.cell_frequency },
            .features = .{ BillowTables.feature_inset, BillowTables.bump_extent, 0, 0 },
            .density_first = @splat(0),
            .cells = @splat(0),
            .finer = @splat(0),
            .scale = @splat(0),
            .weights = weights,
        },
    };
}

pub fn deinit(shape: *CloudShape) void {
    for (shape.fields) |field| field.deinit();
    shape.mask.deinit();
    shape.calibration.deinit();
    shape.histogram.deinit();
    shape.bricks.deinit();
    shape.spheres.deinit();
    shape.* = undefined;
}

fn initWorkBuffer(device: gpu.Device, count: u64, comptime Element: type, label: [*:0]const u8) gpu.Error!gpu.Buffer {
    return .init(device, .{
        .size = count * @sizeOf(Element),
        .element_size = @sizeOf(Element),
        .usage = .{ .unordered_access = true },
        .memory = .device,
        .label = label,
    }, null);
}

fn initGrid(device: gpu.Device, size: [3]u32, format: gpu.Texture.Format, label: [*:0]const u8) gpu.Error!gpu.Texture {
    return .init(device, .{
        .kind = .@"3d",
        .format = format,
        .width = size[0],
        .height = size[1],
        .depth_or_layers = size[2],
        .usage = .{ .unordered_access = true },
        .label = label,
    });
}

/// What a step reads and writes: the fields by their indices into `fields`, and the
/// shared textures. A step binds those it does not use as well.
const Bound = struct {
    from: u1 = 0,
    to: u1 = 1,
    noise: u1 = 1,
    density: gpu.Texture,
    cells: gpu.Texture,
};

/// Records `step` over `threads` with the uniforms as they stand.
fn record(shape: *const CloudShape, commands: gpu.CommandList, step: Step, bound: Bound, threads: [3]u32) gpu.Error!void {
    const kernel = shape.kernels.steps.get(step);
    const Named = struct { name: [*:0]const u8, resource: gpu.CommandList.Binding.Resource };
    const named = [_]Named{
        .{ .name = "shape", .resource = .{ .data = std.mem.asBytes(&shape.uniforms) } },
        .{ .name = "shape_spheres", .resource = .{ .buffer = shape.spheres } },
        .{ .name = "shape_bricks", .resource = .{ .buffer = shape.bricks } },
        .{ .name = "shape_histogram", .resource = .{ .buffer = shape.histogram } },
        .{ .name = "shape_calibration", .resource = .{ .buffer = shape.calibration } },
        .{ .name = "shape_mask", .resource = .{ .texture = shape.mask } },
        .{ .name = "shape_from", .resource = .{ .texture = shape.fields[bound.from] } },
        .{ .name = "shape_to", .resource = .{ .texture = shape.fields[bound.to] } },
        .{ .name = "shape_noise", .resource = .{ .texture = shape.fields[bound.noise] } },
        .{ .name = "shape_density", .resource = .{ .texture = bound.density } },
        .{ .name = "shape_cells", .resource = .{ .texture = bound.cells } },
    };
    var bindings: [named.len]gpu.CommandList.Binding = undefined;
    var count: usize = 0;
    for (named) |entry| {
        const param = try kernel.paramOptional(entry.name) orelse continue;
        bindings[count] = .{ .param = param, .resource = entry.resource };
        count += 1;
    }
    try commands.dispatch(kernel, bindings[0..count], kernel.groupCount(threads));
}

/// A part of the bake: its steps recorded into one list, then waited for, so that the
/// part's time is its own.
const Part = struct {
    shape: *CloudShape,
    commands: gpu.CommandList,

    fn begin(shape: *CloudShape) gpu.Error!Part {
        return .{ .shape = shape, .commands = try .begin(shape.device) };
    }

    fn end(part: Part, laps: *Laps, name: []const u8) gpu.Error!void {
        try part.commands.submit(null);
        try part.shape.device.waitIdle();
        laps.end(name);
    }
};

/// Makes the cloud of `seed`, with the billows or without, into `targets`.
pub fn bake(shape: *CloudShape, io: std.Io, seed: u32, billowy: bool, targets: Targets) gpu.Error!void {
    var laps: Laps = .start(io);
    const voxels = shape.uniforms.voxels[0..3].*;
    const bricks = shape.uniforms.bricks[0..3].*;
    const voxel = ProceduralCloud.voxel;
    shape.uniforms.density_first = .{ targets.density_first[0], targets.density_first[1], targets.density_first[2], 0 };
    const work: Bound = .{ .density = targets.density, .cells = targets.majorants };

    var part: Part = try .begin(shape);
    try shape.record(part.commands, .classify, work, bricks);
    try part.end(&laps, "classify");

    part = try .begin(shape);
    try shape.record(part.commands, .rasterize, .{ .to = 0, .density = work.density, .cells = work.cells }, voxels);
    try part.end(&laps, "rasterize");

    part = try .begin(shape);
    for (0..3) |axis| {
        shape.uniforms.line = .{ 0, @intCast(axis), ProceduralCloud.gaussian_radius, @intFromBool(axis == 2) };
        const from: u1 = @intCast(axis % 2);
        try shape.record(part.commands, .blur, .{ .from = from, .to = from ^ 1, .density = work.density, .cells = work.cells }, voxels);
    }
    try part.end(&laps, "presmooth");

    var amplitude: f32 = if (billowy) ProceduralCloud.amplitude else 0;
    var element_size: f32 = ProceduralCloud.element_size;
    var pass_seed = seed;
    const passes: u32 = if (billowy) ProceduralCloud.pass_count else 1;
    for (0..passes) |index| {
        const last = index == passes - 1;
        shape.uniforms.pass = .{ amplitude, element_size, amplitude, ProceduralCloud.margin };
        // A voxel the pass reads the slope at lies a voxel past its reach, and its
        // nearest across the surface within that of it.
        const taps: u32 = @as(u32, @intFromFloat(amplitude / voxel + 2.5)) + 1;
        assert(3 * taps * taps < far);

        part = try .begin(shape);
        shape.uniforms.line = .{ pass_seed, 0, taps, 0 };
        try shape.record(part.commands, .distance_first, .{ .to = 0, .density = work.density, .cells = work.cells }, voxels);
        shape.uniforms.line = .{ pass_seed, 1, taps, 0 };
        try shape.record(part.commands, .distance_line, .{ .from = 0, .to = 1, .density = work.density, .cells = work.cells }, voxels);
        shape.uniforms.line = .{ pass_seed, 2, taps, 1 };
        try shape.record(part.commands, .distance_line, .{ .from = 1, .to = 0, .density = work.density, .cells = work.cells }, voxels);
        try part.end(&laps, "distance");

        shape.uniforms.noise_seeds[0] = @intCast(index);
        shape.uniforms.line = .{ pass_seed, 0, 0, @intFromBool(last) };
        part = try .begin(shape);
        try shape.record(part.commands, .clear_histogram, work, .{ 2 * histogram_bins, 1, 1 });
        try shape.record(part.commands, .measure, work, voxels);
        try part.end(&laps, "measure");

        part = try .begin(shape);
        try shape.record(part.commands, .count_groups, work, .{ histogram_groups, 1, 1 });
        try shape.record(part.commands, .stretch, work, .{ 1, 1, 1 });
        try shape.record(part.commands, .sum_groups, work, .{ histogram_groups, 1, 1 });
        try shape.record(part.commands, .mean, work, .{ 1, 1, 1 });
        try part.end(&laps, "calibrate");

        part = try .begin(shape);
        try shape.record(part.commands, .displace, work, voxels);
        try part.end(&laps, "displace");

        amplitude *= ProceduralCloud.amplitude_falloff;
        element_size *= ProceduralCloud.size_falloff;
        pass_seed +%= ProceduralCloud.scale_seed_step;
    }

    // The density itself is now in the first field.
    part = try .begin(shape);
    var cells = bricks;
    for (targets.majorant_firsts, 0..) |first, level| {
        if (level > 0) {
            shape.uniforms.finer = shape.uniforms.cells;
            cells = CloudBench.coarserCells(cells, 2);
        }
        shape.uniforms.cells = .{ cells[0], cells[1], cells[2], first };
        try shape.record(part.commands, if (level == 0) .majorants else .coarser_majorants, work, cells);
    }
    try part.end(&laps, "majorants");

    part = try .begin(shape);
    cells = bricks;
    var first = targets.level_first;
    const level_bound: Bound = .{ .density = targets.density, .cells = targets.levels };
    for (0..targets.level_count) |level| {
        if (level > 0) {
            shape.uniforms.finer = shape.uniforms.cells;
            first += cells[2];
            cells = CloudBench.coarserCells(cells, 2);
        }
        shape.uniforms.cells = .{ cells[0], cells[1], cells[2], first };
        shape.uniforms.scale[0] = 1.0 / @as(f32, if (level == 0) brick_voxels * brick_voxels * brick_voxels else 8);
        try shape.record(part.commands, if (level == 0) .levels else .coarser_levels, level_bound, cells);
    }
    try part.end(&laps, "density levels");

    part = try .begin(shape);
    const texels = CloudBench.coarserCells(voxels, CloudVolume.distance_downsample);
    shape.uniforms.cells = .{ texels[0], texels[1], texels[2], 0 };
    shape.uniforms.scale = .{ CloudVolume.distance_downsample * voxel * ProceduralCloud.unit, ProceduralCloud.surface_density, 0, 0 };
    try shape.record(part.commands, .occupancy_seed, .{ .from = 0, .to = 1, .density = targets.density, .cells = targets.occupancy }, texels);
    for (0..3) |axis| {
        shape.uniforms.line = .{ 0, @intCast(axis), 0, @intFromBool(axis == 2) };
        const from: u1 = @intCast((axis + 1) % 2);
        try shape.record(part.commands, .occupancy_line, .{ .from = from, .to = from ^ 1, .density = targets.density, .cells = targets.occupancy }, texels);
    }
    try part.end(&laps, "occupancy");

    var text: [Laps.text_len]u8 = undefined;
    log.info("seed {d}: {d} x {d} x {d} voxels: {s}", .{ seed, voxels[0], voxels[1], voxels[2], laps.write(&text) });
}
