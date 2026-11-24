//! A dense cloud density grid for the `cloud_bench` render mode, as ProceduralCloud.zig
//! makes one on the host.
//!
//! Layout, little-endian: a 64-byte header (`Header`), then the density as f16 per
//! voxel, x fastest, then the majorant of every cell of `cell` voxels per axis, then
//! the distance from inside the cloud to its edge per cell of `distance_downsample`
//! voxels per axis, both f16 in the same order. Positions and distances are in cloud
//! units.

const CloudVolume = @This();

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

/// Voxels per axis, x first.
size: [3]u32,
/// Voxels per cell edge of the majorant grid.
cell: u32,
/// Cells per axis.
cells: [3]u32,
/// Distance texels per axis.
distance_size: [3]u32,
/// Voxel edge length.
voxel: f32,
/// Where voxel (0, 0, 0) starts.
min_corner: [3]f32,
/// View `file`.
density: []const f16,
majorant: []const f16,
distance: []const f16,
/// Owned: the whole file.
file: []align(@alignOf(f16)) const u8,

const magic = "ECLOUD02";
/// Voxels per axis of a distance's cell, and of a majorant's.
pub const distance_downsample = 2;
pub const majorant_cell = 8;

const Header = extern struct {
    magic: [8]u8,
    size: [3]u32,
    cell: u32,
    cells: [3]u32,
    voxel: f32,
    min_corner: [3]f32,
    distance_size: [3]u32,
};

comptime {
    assert(@sizeOf(Header) == 64);
}

pub const ParseError = error{InvalidCloudVolume};

/// Validates `file` and takes ownership of it on success.
pub fn parse(file: []align(@alignOf(f16)) const u8) ParseError!CloudVolume {
    if (file.len < @sizeOf(Header)) return error.InvalidCloudVolume;
    const header = std.mem.bytesToValue(Header, file[0..@sizeOf(Header)]);
    if (!std.mem.eql(u8, &header.magic, magic)) return error.InvalidCloudVolume;
    if (!(header.voxel > 0) or header.cell == 0) return error.InvalidCloudVolume;
    var voxel_count: u64 = 1;
    var cell_count: u64 = 1;
    var distance_count: u64 = 1;
    for (header.size, header.cells, header.distance_size) |size, cells, distance_size| {
        if (size == 0 or cells != std.math.divCeil(u32, size, header.cell) catch unreachable) return error.InvalidCloudVolume;
        if (distance_size != std.math.divCeil(u32, size, distance_downsample) catch unreachable) return error.InvalidCloudVolume;
        voxel_count *= size;
        cell_count *= cells;
        distance_count *= distance_size;
    }
    if (file.len != @sizeOf(Header) + 2 * (voxel_count + cell_count + distance_count)) return error.InvalidCloudVolume;
    const values: []const f16 = @ptrCast(file[@sizeOf(Header)..]);
    return .{
        .size = header.size,
        .cell = header.cell,
        .cells = header.cells,
        .distance_size = header.distance_size,
        .voxel = header.voxel,
        .min_corner = header.min_corner,
        .density = values[0..@intCast(voxel_count)],
        .majorant = values[@intCast(voxel_count)..][0..@intCast(cell_count)],
        .distance = values[@intCast(voxel_count + cell_count)..],
        .file = file,
    };
}

/// A volume's file in memory, its header written and its values left to fill, which
/// `parse` then takes: for a volume made here instead of read.
pub const Image = struct {
    file: []align(@alignOf(f16)) u8,
    density: []f16,
    majorant: []f16,
    distance: []f16,
    cells: [3]u32,
    distance_size: [3]u32,
};

pub fn allocImage(gpa: Allocator, size: [3]u32, voxel: f32, min_corner: [3]f32) Allocator.Error!Image {
    var header: Header = .{ .magic = magic.*, .size = size, .cell = majorant_cell, .cells = undefined, .voxel = voxel, .min_corner = min_corner, .distance_size = undefined };
    var counts: [3]usize = @splat(1);
    for (size, &header.cells, &header.distance_size) |voxels, *cells, *distance_size| {
        cells.* = std.math.divCeil(u32, voxels, majorant_cell) catch unreachable;
        distance_size.* = std.math.divCeil(u32, voxels, distance_downsample) catch unreachable;
        counts[0] *= voxels;
        counts[1] *= cells.*;
        counts[2] *= distance_size.*;
    }
    const file = try gpa.alignedAlloc(u8, .of(f16), @sizeOf(Header) + 2 * (counts[0] + counts[1] + counts[2]));
    @memcpy(file[0..@sizeOf(Header)], std.mem.asBytes(&header));
    const values: []f16 = @ptrCast(file[@sizeOf(Header)..]);
    return .{
        .file = file,
        .density = values[0..counts[0]],
        .majorant = values[counts[0]..][0..counts[1]],
        .distance = values[counts[0] + counts[1] ..],
        .cells = header.cells,
        .distance_size = header.distance_size,
    };
}

pub fn deinit(volume: *CloudVolume, gpa: Allocator) void {
    gpa.free(volume.file);
    volume.* = undefined;
}

const testing = std.testing;

test "parse reads the header and splits density, majorants, and distances" {
    const size = [3]u32{ 3, 2, 1 };
    const cells = [3]u32{ 2, 1, 1 };
    const distance_size = [3]u32{ 2, 1, 1 };
    const header: Header = .{
        .magic = magic.*,
        .size = size,
        .cell = 2,
        .cells = cells,
        .voxel = 0.5,
        .min_corner = .{ -1, 0, 1 },
        .distance_size = distance_size,
    };
    var bytes: [@sizeOf(Header) + 2 * (6 + 2 + 2)]u8 align(2) = undefined;
    @memcpy(bytes[0..@sizeOf(Header)], std.mem.asBytes(&header));
    const values: *[10]f16 = @ptrCast(bytes[@sizeOf(Header)..]);
    values.* = .{ 0, 0.25, 0.5, 0.75, 1, 0.5, 1, 0.5, 0, 2 };
    const volume = try parse(&bytes);
    try testing.expectEqual(size, volume.size);
    try testing.expectEqual(6, volume.density.len);
    try testing.expectEqual(@as(f16, 0.75), volume.density[3]);
    try testing.expectEqualSlices(f16, &.{ 1, 0.5 }, volume.majorant);
    try testing.expectEqualSlices(f16, &.{ 0, 2 }, volume.distance);

    try testing.expectError(error.InvalidCloudVolume, parse(bytes[0 .. bytes.len - 2]));
    bytes[0] = 'X';
    try testing.expectError(error.InvalidCloudVolume, parse(&bytes));
}
