//! The cloud volumes' density on the GPU, as shaders/clouds/bench_volume.slang reads it:
//! dense, a texel of 8 bits per voxel holding the square root of the density over the
//! volume's largest, so that thin cloud keeps the precision linear steps would spend
//! on thick, and every volume in one 3D texture, side by side along the axis that
//! wastes the fewest texels, so that a read is one sample of one binding.

const DensityAtlas = @This();

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const gpu = @import("../gpu.zig");

texture: gpu.Texture,

const steps = 255;

/// A volume's encoded density on the host, until the atlas packs it.
pub const Volume = struct {
    size: [3]u32,
    /// The density an encoded 1 stands for, the volume's largest.
    scale: f32,
    /// x fastest; none where the GPU writes the volume's texels itself.
    texels: []u8,

    pub fn init(gpa: Allocator, size: [3]u32, density: []const f16) Allocator.Error!Volume {
        assert(density.len == @as(usize, size[0]) * size[1] * size[2]);
        var largest: f32 = 0;
        for (density) |value| largest = @max(largest, @as(f32, value));
        const scale = if (largest > 0) largest else 1;
        const texels = try gpa.alloc(u8, density.len);
        for (texels, density) |*encoded, value| encoded.* = encode(value, scale);
        return .{ .size = size, .scale = scale, .texels = texels };
    }

    pub fn deinit(volume: Volume, gpa: Allocator) void {
        gpa.free(volume.texels);
    }

    /// A bound on the decoded density where `majorant` bounds the volume's own: a root
    /// rounds up by at most a step. The filter interpolates roots, whose square never
    /// exceeds that of the largest.
    pub fn decodedMajorant(volume: Volume, majorant: f16) f16 {
        if (!(majorant > 0)) return 0;
        const root = @sqrt(@as(f32, majorant) / volume.scale) + 1.0 / @as(f32, steps);
        const bound = root * root * volume.scale;
        const rounded: f16 = @floatCast(bound);
        return if (@as(f32, rounded) >= bound) rounded else std.math.nextAfter(f16, rounded, std.math.inf(f16));
    }
};

/// A density never encodes to zero, so that what holds cloud keeps holding it.
fn encode(value: f16, scale: f32) u8 {
    if (!(value > 0)) return 0;
    const root = @sqrt(@min(@as(f32, value) / scale, 1));
    return @max(1, @as(u8, @intFromFloat(@round(root * steps))));
}

/// Packs `volumes`; `origins` receives each one's first texel.
pub fn init(device: gpu.Device, volumes: []const Volume, origins: [][3]u32) gpu.Error!DensityAtlas {
    const size = arrange(volumes, origins);
    const texture: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .r8_unorm,
        .width = size[0],
        .height = size[1],
        .depth_or_layers = size[2],
        .usage = .{ .shader_resource = true, .unordered_access = true, .copy_destination = true },
        .label = "cloud bench density",
    });
    errdefer texture.deinit();
    for (volumes, origins) |volume, origin| {
        if (volume.texels.len == 0) continue;
        const row = volume.size[0];
        const slice = @as(usize, row) * volume.size[1];
        // Slabs bound the staging memory of one upload.
        const slab_slices: u32 = @intCast(@max(1, upload_slab_bytes / slice));
        var z: u32 = 0;
        while (z < volume.size[2]) {
            const depth = @min(slab_slices, volume.size[2] - z);
            try texture.upload(device, .{
                .x = origin[0],
                .y = origin[1],
                .z = origin[2] + z,
                .width = volume.size[0],
                .height = volume.size[1],
                .depth = depth,
            }, volume.texels[slice * z ..][0 .. slice * depth], row);
            z += depth;
        }
    }
    return .{ .texture = texture };
}

const upload_slab_bytes = 64 << 20;

pub fn deinit(atlas: DensityAtlas) void {
    atlas.texture.deinit();
}

/// One over the atlas's texels per axis.
pub fn texel(atlas: DensityAtlas) [4]f32 {
    const desc = atlas.texture.desc;
    return .{ 1 / @as(f32, @floatFromInt(desc.width)), 1 / @as(f32, @floatFromInt(desc.height)), 1 / @as(f32, @floatFromInt(desc.depth_or_layers)), 0 };
}

/// The atlas's texels per axis with `volumes` side by side along the axis that needs
/// the fewest; `origins` receives each one's first texel.
fn arrange(volumes: []const Volume, origins: [][3]u32) [3]u32 {
    assert(volumes.len == origins.len and volumes.len > 0);
    var best: [3]u32 = undefined;
    var best_axis: usize = 0;
    var best_texels: u64 = std.math.maxInt(u64);
    for (0..3) |axis| {
        var size: [3]u32 = .{ 0, 0, 0 };
        for (volumes) |volume| {
            for (&size, volume.size, 0..) |*extent, voxels, a| extent.* = if (a == axis) extent.* + voxels else @max(extent.*, voxels);
        }
        const texels = @as(u64, size[0]) * size[1] * size[2];
        if (texels < best_texels) {
            best = size;
            best_axis = axis;
            best_texels = texels;
        }
    }
    var offset: u32 = 0;
    for (volumes, origins) |volume, *origin| {
        origin.* = .{ 0, 0, 0 };
        origin[best_axis] = offset;
        offset += volume.size[best_axis];
    }
    return best;
}

const testing = std.testing;

test "the encoding keeps thin cloud apart from air and its majorants bound the decoded density" {
    const density = [_]f16{ 0, 1e-6, 0.01, 0.5, 2 };
    const volume: Volume = try .init(testing.allocator, .{ 5, 1, 1 }, &density);
    defer volume.deinit(testing.allocator);
    try testing.expectEqual(2, volume.scale);
    try testing.expectEqualSlices(u8, &.{ 0, 1, 18, 128, 255 }, volume.texels);
    for (density, volume.texels) |value, encoded| {
        const root = @as(f32, @floatFromInt(encoded)) / steps;
        try testing.expect(root * root * volume.scale <= @as(f32, volume.decodedMajorant(value)));
    }
    try testing.expectEqual(0, volume.decodedMajorant(0));
}

test "volumes lie side by side along the axis that wastes the fewest texels" {
    const volumes = [_]Volume{
        .{ .size = .{ 8, 8, 2 }, .scale = 1, .texels = &.{} },
        .{ .size = .{ 8, 8, 3 }, .scale = 1, .texels = &.{} },
        .{ .size = .{ 4, 8, 1 }, .scale = 1, .texels = &.{} },
    };
    var origins: [3][3]u32 = undefined;
    try testing.expectEqual([3]u32{ 8, 8, 6 }, arrange(&volumes, &origins));
    try testing.expectEqualSlices([3]u32, &.{ .{ 0, 0, 0 }, .{ 0, 0, 2 }, .{ 0, 0, 5 } }, &origins);
}
