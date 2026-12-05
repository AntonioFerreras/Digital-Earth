//! The billows that displace the surface of the clouds' spheres, on the GPU
//! (shaders/clouds/sphere_billows.slang): assets/BillowTables.zig's tables of
//! noise, which every cloud reads, the one stretch that turns a reading into a shift,
//! the scales' sizes and how much of the noise is rounded cells; and assets/WispTable.zig's wisps, which push cumulus
//! edges in and out.

const Billows = @This();

const std = @import("std");
const gpu = @import("../../gpu.zig");
const uniforms = @import("../uniforms.zig");
const scene = @import("../scene.zig");
const BillowTables = @import("../../assets/BillowTables.zig");
const WispTable = @import("../../assets/WispTable.zig");

/// What the shaders' `billow_scales` holds.
shared: uniforms.BillowUniforms,
gradient: gpu.Texture,
features: gpu.Texture,
detail: gpu.Texture,
flow: gpu.Texture,
wisps: gpu.Texture,
/// Room for a table and its half floats, which `reshape` fills where a table's
/// making changes.
table: [][4]f32,
halves: [][4]f16,
/// What `reshape` last made the noise as.
shape: Shape,
/// The noise's parts at the calibration's points, and room to sort a blend of
/// them: `reshape` calibrates from these.
parts: *[BillowTables.calibration_points]BillowTables.Parts,
values: *[BillowTables.calibration_points]f32,

pub const scale_count = uniforms.billow_scales;

/// The coarsest scale's billows' size, in recipe units; each further scale has
/// `size_falloff` of the size of the one before, and its seed `seed_step` past it.
const element_size = 1.3;
const size_falloff = 0.5;
const seed_step = 31;

/// What each scale's amplitude is of the recipe's. A point reads the distance to the
/// surface the scales before left as longer than it is, so a scale reaches less far
/// than a pass over voxels does: with these each adds the surface area the pass adds
/// (docs/research/20261121-sphere-graph-light.md).
const reach_gains = [scale_count]f32{ 1, 1.17, 1.55 };

/// The globals of shaders/clouds/sphere_billows.slang, named as declared there.
pub const Global = enum { billow_scales, billow_gradient, billow_features, billow_detail, billow_flow, wisp_noise };

/// What the noise is made as.
pub const Shape = struct {
    /// The coarsest scale's displacement at most, inward or outward, in recipe
    /// units.
    depth: f32,
    /// The share of the noise that is rounded cells.
    cells: f32,
    /// Each scale past the coarsest moves the surface this share as far as the one
    /// before.
    falloff: f32,
    /// The finest scale's cells have those half and a quarter as large folded in,
    /// each this share as deep as the one before; none for its cells alone.
    detail: f32,
    /// How much larger than a cell's own size the two coarser scales' largest bump
    /// is (assets/BillowTables.zig's `fillFeatures`).
    variety: f32,
    /// Whether the noise that is not rounded cells is the distorted fractal, or
    /// folded gradient noise.
    fractal: bool,
    /// How far uphill of the octaves before each of the fractal's is read, of their
    /// slopes in their own cells.
    distortion: f32,
    /// How strong each of the fractal's octaves is, of the one before.
    roughness: f32,
    /// The size of billows, bench units, whose depth is `depth`, and the power of
    /// minus which of another's size in these a sphere's depth is multiplied by.
    depth_size: f32,
    depth_falloff: f32,

    pub fn of(bench: scene.CloudBench) Shape {
        return .{ .depth = @floatCast(bench.sky_billow_depth), .cells = @floatCast(bench.sky_billow_cells), .falloff = @floatCast(bench.sky_billow_falloff), .detail = @floatCast(bench.sky_billow_detail), .variety = @floatCast(bench.sky_billow_variety), .fractal = bench.sky_billow_fractal, .distortion = @floatCast(bench.sky_billow_distortion), .roughness = @floatCast(bench.sky_billow_roughness), .depth_size = @floatCast(bench.sky_billow_depth_size_m / scene.CloudBench.metres_per_unit), .depth_falloff = @floatCast(bench.sky_billow_depth_falloff) };
    }
};
pub const Params = std.EnumArray(Global, ?gpu.Kernel.Param);

/// The billows' globals that `kernel` declares.
pub fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    if (params.get(.billow_scales) != null) try kernel.checkLayout(uniforms.BillowUniforms, "billow_scales");
    return params;
}

/// The billows, their noise of `shape`.
pub fn init(gpa: std.mem.Allocator, device: gpu.Device, shape: Shape) (gpu.Error || std.mem.Allocator.Error)!Billows {
    var tables: BillowTables = try .init(gpa, bumps(shape.variety));
    defer tables.deinit(gpa);
    const table = try gpa.alloc([4]f32, tables.features.len);
    errdefer gpa.free(table);
    const halves = try gpa.alloc([4]f16, table.len);
    errdefer gpa.free(halves);
    const parts = try gpa.create([BillowTables.calibration_points]BillowTables.Parts);
    errdefer gpa.destroy(parts);
    tables.calibrationParts(parts, shape.distortion, shape.roughness);
    const values = try gpa.create([BillowTables.calibration_points]f32);
    errdefer gpa.destroy(values);
    const gradient = try initTable(gpa, device, tables.gradient, "cloud billow gradient");
    errdefer gradient.deinit();
    const features = try initTable(gpa, device, tables.features, "cloud billow features");
    errdefer features.deinit();
    const detail = try initTable(gpa, device, tables.detail, "cloud billow detail");
    errdefer detail.deinit();
    const flow = try initTable(gpa, device, tables.flow, "cloud billow flow");
    errdefer flow.deinit();
    const wisps, const wisp_range = try initWisps(gpa, device);
    var shared: uniforms.BillowUniforms = .{
        .stretch = @splat(0),
        .seed_steps = @splat(0),
        .scales = undefined,
        .wisps = .{ wisp_range[0], wisp_range[1], 0, 0 },
        .noise = @splat(0),
        .detail = @splat(0),
        .detail_means = BillowTables.detailMeans(parts) ++ .{0},
        .reads = @splat(0),
    };
    var size: f32 = element_size;
    for (&shared.scales, shared.seed_steps[0..scale_count], 0..) |*scale, *step, index| {
        scale.* = .{ 0, size, 0, 0 };
        step.* = @intCast(index * seed_step);
        size *= size_falloff;
    }
    var billows: Billows = .{ .shared = shared, .gradient = gradient, .features = features, .detail = detail, .flow = flow, .wisps = wisps, .table = table, .halves = halves, .shape = shape, .parts = parts, .values = values };
    billows.calibrate();
    return billows;
}

/// Makes the noise of `shape`; nothing where it is that already.
pub fn reshape(billows: *Billows, device: gpu.Device, shape: Shape) gpu.Error!void {
    if (std.meta.eql(billows.shape, shape)) return;
    if (billows.shape.variety != shape.variety) {
        BillowTables.fillFeatures(billows.table, bumps(shape.variety));
        try billows.upload(device, billows.features);
        BillowTables.calibrationCells(billows.table, billows.parts);
    }
    if (billows.shape.distortion != shape.distortion or billows.shape.roughness != shape.roughness) BillowTables.calibrationFractal(billows.parts, shape.distortion, shape.roughness);
    billows.shape = shape;
    billows.calibrate();
}

/// `table`'s room as `texture` holds it from here on.
fn upload(billows: *const Billows, device: gpu.Device, texture: gpu.Texture) gpu.Error!void {
    BillowTables.toHalves(billows.halves, billows.table);
    // Frames in flight may still read the table.
    try device.waitIdle();
    try uploadTable(texture, device, billows.halves);
}

/// The stretch and the scales' amplitudes of the noise as `shape` has it.
fn calibrate(billows: *Billows) void {
    const shared = &billows.shared;
    const shape = billows.shape;
    shared.noise[0..2].* = .{ shape.cells, shape.falloff };
    shared.seed_steps[scale_count] = @intFromBool(shape.fractal);
    shared.reads = .{ shape.distortion, shape.roughness, shape.depth_size, shape.depth_falloff };
    const plain = BillowTables.calibrate(billows.parts, billows.values, shape.cells, null, shape.fractal);
    shared.stretch[0..3].* = .{ plain.low, plain.high, plain.mean };
    var reach: f32 = shape.depth;
    for (&shared.scales, reach_gains) |*scale, gain| {
        scale[0] = gain * reach;
        reach *= shape.falloff;
    }
    shared.detail = .{ plain.low, plain.high, plain.mean, shape.detail };
    if (shape.detail <= 0) return;
    const detailed = BillowTables.calibrate(billows.parts, billows.values, shape.cells, shape.detail, shape.fractal);
    shared.detail[0..3].* = .{ detailed.low, detailed.high, detailed.mean };
    // The scale's own cells are one share of the octaves' sum, which the stretch then
    // spreads over its range: it reaches as much further as leaves them their depth.
    // They are the detail table's first octave, bumps all alike whatever the variety.
    const own = BillowTables.calibrate(billows.parts, billows.values, shape.cells, 0, shape.fractal);
    var octaves: f32 = 0;
    var weight: f32 = 1;
    for (0..BillowTables.detail_octaves) |_| {
        octaves += weight;
        weight *= shape.detail;
    }
    shared.scales[scale_count - 1][0] *= octaves * (detailed.high - detailed.low) / (own.high - own.low);
}

/// Bumps the largest of which is `variety` larger than a cell's own size, as many
/// of each size as a cumulus's surface has parts of it.
fn bumps(variety: f32) BillowTables.Variety {
    return .{ .largest = 1 + variety, .dimension = scene.CloudBench.Cumulus.surface_dimension };
}

fn initTable(gpa: std.mem.Allocator, device: gpu.Device, table: []const [4]f32, label: [*:0]const u8) (gpu.Error || std.mem.Allocator.Error)!gpu.Texture {
    const halves = try BillowTables.halves(gpa, table);
    defer gpa.free(halves);
    const texture: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rgba16_float,
        .width = BillowTables.size,
        .height = BillowTables.size,
        .depth_or_layers = BillowTables.size,
        .usage = .{ .shader_resource = true, .copy_destination = true },
        .label = label,
    });
    errdefer texture.deinit();
    try uploadTable(texture, device, halves);
    return texture;
}

fn uploadTable(texture: gpu.Texture, device: gpu.Device, halves: []const [4]f16) gpu.Error!void {
    try texture.upload(device, .{ .x = 0, .y = 0, .z = 0, .width = BillowTables.size, .height = BillowTables.size, .depth = BillowTables.size }, std.mem.sliceAsBytes(halves), BillowTables.size * @sizeOf([4]f16));
}

/// The wisps' table, and its lowest and highest value as rounded to halves, between
/// which a filtered reading stays.
fn initWisps(gpa: std.mem.Allocator, device: gpu.Device) (gpu.Error || std.mem.Allocator.Error)!struct { gpu.Texture, [2]f32 } {
    var table: WispTable = try .init(gpa);
    defer table.deinit(gpa);
    const halves = try gpa.alloc([2]f16, table.noise.len);
    defer gpa.free(halves);
    var range: [2]f32 = .{ std.math.inf(f32), -std.math.inf(f32) };
    for (halves, table.noise) |*out, texel| {
        for (out, texel) |*half, value| {
            half.* = @floatCast(value);
            range = .{ @min(range[0], half.*), @max(range[1], half.*) };
        }
    }
    const texture: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rg16_float,
        .width = WispTable.size,
        .height = WispTable.size,
        .depth_or_layers = WispTable.size,
        .usage = .{ .shader_resource = true, .copy_destination = true },
        .label = "cloud wisp noise",
    });
    errdefer texture.deinit();
    try texture.upload(device, .{ .x = 0, .y = 0, .z = 0, .width = WispTable.size, .height = WispTable.size, .depth = WispTable.size }, std.mem.sliceAsBytes(halves), WispTable.size * @sizeOf([2]f16));
    return .{ texture, range };
}

pub fn deinit(billows: Billows, gpa: std.mem.Allocator) void {
    gpa.destroy(billows.values);
    gpa.destroy(billows.parts);
    gpa.free(billows.halves);
    gpa.free(billows.table);
    billows.wisps.deinit();
    billows.flow.deinit();
    billows.detail.deinit();
    billows.features.deinit();
    billows.gradient.deinit();
}

/// What `global` binds.
pub fn resource(billows: *const Billows, global: Global) gpu.CommandList.Binding.Resource {
    return switch (global) {
        .billow_scales => .{ .data = std.mem.asBytes(&billows.shared) },
        .billow_gradient => .{ .texture = billows.gradient },
        .billow_features => .{ .texture = billows.features },
        .billow_detail => .{ .texture = billows.detail },
        .billow_flow => .{ .texture = billows.flow },
        .wisp_noise => .{ .texture = billows.wisps },
    };
}
