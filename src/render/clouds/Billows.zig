//! The billows that displace the surface of the clouds' spheres, on the GPU
//! (shaders/clouds/sphere_billows.slang): assets/BillowTables.zig's two tables of
//! noise, which every cloud reads, the one stretch that turns a reading into a shift,
//! and the scales' sizes.

const Billows = @This();

const std = @import("std");
const gpu = @import("../../gpu.zig");
const uniforms = @import("../uniforms.zig");
const BillowTables = @import("../../assets/BillowTables.zig");

/// What the shaders' `billow_scales` holds.
shared: uniforms.BillowUniforms,
gradient: gpu.Texture,
features: gpu.Texture,

pub const scale_count = uniforms.billow_scales;

/// The coarsest scale's displacement at most, inward or outward, and its billows'
/// size, in recipe units, at the amplitude that reads as billowy; each further scale
/// has `amplitude_falloff` of the amplitude and `size_falloff` of the size of the one
/// before, and its seed `seed_step` past it.
const amplitude = 0.3;
const element_size = 1.3;
const amplitude_falloff = 0.35;
const size_falloff = 0.5;
const seed_step = 31;

/// What each scale's amplitude is of the recipe's. A point reads the distance to the
/// surface the scales before left as longer than it is, so a scale reaches less far
/// than a pass over voxels does: with these each adds the surface area the pass adds
/// (docs/research/20261121-sphere-graph-light.md).
const reach_gains = [scale_count]f32{ 1, 1.17, 1.55 };

/// The globals of shaders/clouds/sphere_billows.slang, named as declared there.
pub const Global = enum { billow_scales, billow_gradient, billow_features };
pub const Params = std.EnumArray(Global, ?gpu.Kernel.Param);

/// The billows' globals that `kernel` declares.
pub fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    if (params.get(.billow_scales) != null) try kernel.checkLayout(uniforms.BillowUniforms, "billow_scales");
    return params;
}

pub fn init(gpa: std.mem.Allocator, device: gpu.Device) (gpu.Error || std.mem.Allocator.Error)!Billows {
    var tables: BillowTables = try .init(gpa);
    defer tables.deinit(gpa);
    const calibration = try tables.calibrate(gpa);
    const gradient = try initTable(gpa, device, tables.gradient, "cloud billow gradient");
    errdefer gradient.deinit();
    const features = try initTable(gpa, device, tables.features, "cloud billow features");
    var shared: uniforms.BillowUniforms = .{
        .stretch = .{ calibration.low, calibration.high, calibration.mean, 0 },
        .seed_steps = @splat(0),
        .scales = undefined,
    };
    var reach: f32 = amplitude;
    var size: f32 = element_size;
    for (&shared.scales, shared.seed_steps[0..scale_count], reach_gains, 0..) |*scale, *step, gain, index| {
        scale.* = .{ gain * reach, size, 0, 0 };
        step.* = @intCast(index * seed_step);
        reach *= amplitude_falloff;
        size *= size_falloff;
    }
    return .{ .shared = shared, .gradient = gradient, .features = features };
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
    try texture.upload(device, .{ .x = 0, .y = 0, .z = 0, .width = BillowTables.size, .height = BillowTables.size, .depth = BillowTables.size }, std.mem.sliceAsBytes(halves), BillowTables.size * @sizeOf([4]f16));
    return texture;
}

pub fn deinit(billows: Billows) void {
    billows.features.deinit();
    billows.gradient.deinit();
}

/// What `global` binds.
pub fn resource(billows: *const Billows, global: Global) gpu.CommandList.Binding.Resource {
    return switch (global) {
        .billow_scales => .{ .data = std.mem.asBytes(&billows.shared) },
        .billow_gradient => .{ .texture = billows.gradient },
        .billow_features => .{ .texture = billows.features },
    };
}
