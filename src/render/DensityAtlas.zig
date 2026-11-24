//! The cloud volumes' density on the GPU, as shaders/clouds/bench_volume.slang reads it
//! and shaders/modes/cloud_shape.slang writes it: dense, a texel of 8 bits per voxel
//! holding the square root of the density, so that thin cloud keeps the precision
//! linear steps would spend on thick, and every volume in one 3D texture, side by side
//! along the axis that wastes the fewest texels, so that a read is one sample of one
//! binding.

const DensityAtlas = @This();

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../gpu.zig");

texture: gpu.Texture,

/// Holds volumes of `sizes` voxels per axis; `origins` receives each one's first texel.
pub fn init(device: gpu.Device, sizes: []const [3]u32, origins: [][3]u32) gpu.Error!DensityAtlas {
    const size = arrange(sizes, origins);
    return .{ .texture = try .init(device, .{
        .kind = .@"3d",
        .format = .r8_unorm,
        .width = size[0],
        .height = size[1],
        .depth_or_layers = size[2],
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "cloud bench density",
    }) };
}

pub fn deinit(atlas: DensityAtlas) void {
    atlas.texture.deinit();
}

/// One over the atlas's texels per axis.
pub fn texel(atlas: DensityAtlas) [4]f32 {
    const desc = atlas.texture.desc;
    return .{ 1 / @as(f32, @floatFromInt(desc.width)), 1 / @as(f32, @floatFromInt(desc.height)), 1 / @as(f32, @floatFromInt(desc.depth_or_layers)), 0 };
}

/// The atlas's texels per axis with volumes of `sizes` side by side along the axis that
/// needs the fewest; `origins` receives each one's first texel.
fn arrange(sizes: []const [3]u32, origins: [][3]u32) [3]u32 {
    assert(sizes.len == origins.len and sizes.len > 0);
    var best: [3]u32 = undefined;
    var best_axis: usize = 0;
    var best_texels: u64 = std.math.maxInt(u64);
    for (0..3) |axis| {
        var size: [3]u32 = .{ 0, 0, 0 };
        for (sizes) |volume| {
            for (&size, volume, 0..) |*extent, voxels, a| extent.* = if (a == axis) extent.* + voxels else @max(extent.*, voxels);
        }
        const texels = @as(u64, size[0]) * size[1] * size[2];
        if (texels < best_texels) {
            best = size;
            best_axis = axis;
            best_texels = texels;
        }
    }
    var offset: u32 = 0;
    for (sizes, origins) |volume, *origin| {
        origin.* = .{ 0, 0, 0 };
        origin[best_axis] = offset;
        offset += volume[best_axis];
    }
    return best;
}

test "volumes lie side by side along the axis that wastes the fewest texels" {
    const sizes = [_][3]u32{ .{ 8, 8, 2 }, .{ 8, 8, 3 }, .{ 4, 8, 1 } };
    var origins: [3][3]u32 = undefined;
    try std.testing.expectEqual([3]u32{ 8, 8, 6 }, arrange(&sizes, &origins));
    try std.testing.expectEqualSlices([3]u32, &.{ .{ 0, 0, 0 }, .{ 0, 0, 2 }, .{ 0, 0, 5 } }, &origins);
}
