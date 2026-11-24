//! The cloud bench's baked probes on disk (src/render/CloudBench.zig): the walks' raw
//! sums, under <data>/cache/probes, one file per `Key`, the `Other` volumes, the
//! density caps that clip and the `Procedural` volumes, so that a bake resumes where
//! the last one with the same settings stopped, or in a file of the caller's, as
//! validation keeps its fields (TESTING.md). Fits and lighting follow from the sums
//! and are not stored. The sun's bins are probe-major in the file and bin-major on the
//! GPU (shaders/modes/cloud_bench_probes.slang).

const std = @import("std");
const Io = std.Io;
const gpu = @import("../gpu.zig");

/// Everything the walks' sums depend on.
pub const Key = extern struct {
    /// Bumped whenever the bake or the sums' layout changes.
    format: u32 = format_version,
    /// The layout (src/render/ProbeLayout.zig): the dense grid's probes per axis, or
    /// zero for the adaptive layout, whose budget and depth ratio are zero otherwise.
    dense_resolution: u32,
    probe_budget: u32,
    depth_ratio: f32,
    /// The first volume's grid, as `uniforms.CloudBenchUniforms` carries it.
    grid_size: [4]u32,
    grid_min: [4]f32,
    extinction: f32,
    bounce_limit: u32,
    options: Options,

    pub const Options = packed struct(u32) {
        ratio_tracking: bool,
        photons: bool,
        leaf_lengths: bool = false,
        _: u29 = 0,
    };
};

/// A volume past the first: its grid as scaled, and where its frame lies in the
/// first's, where the probes lie: the shift, and in w the turn, counter-clockwise seen
/// from above, radians (`uniforms.CloudBenchVolumeUniforms`).
pub const Other = extern struct {
    grid_size: [4]u32,
    grid_min: [4]f32,
    shift: [4]f32,
};

/// A volume that assets/ProceduralCloud.zig made, which its grid does not tell from
/// another seed's or recipe's: its place among the volumes, the recipe's version, the
/// seed and, where its surface has the billows, one more than their noise's tag.
pub const Procedural = extern struct {
    volume: u32,
    recipe: u32,
    seed: u32,
    billowy: u32,
    /// The bits of the gap that parts its cluster.
    gap: u32,
};

/// Fewer walks are not worth a file: a settings slider dragged through its range would
/// leave one per value it passed.
pub const walks_min = 64;

const format_version = 6;
/// SUN_BIN_COUNT in shaders/modes/cloud_bench_probes.slang, of four floats each.
const sun_bin_count = 64;
const SunBin = [4 * @sizeOf(f32)]u8;
const magic = "EPROBE01";
const directory = "cache/probes";

/// Padding-free, so that its bytes hash and compare as its values. The `Other`
/// volumes follow it, then the caps, then the `Procedural` volumes, then the sums.
const Header = extern struct {
    magic: [magic.len]u8,
    key: Key,
    walks: u32,
    others: u32,
};

comptime {
    std.debug.assert(@sizeOf(Key) == 15 * 4);
    std.debug.assert(@sizeOf(Header) == magic.len + @sizeOf(Key) + 8);
}

pub const PathBuffer = [directory.len + "/".len + 16 + ".eprb".len]u8;

/// What tells a field's volumes apart past its `Key`: `caps` holds, per volume, the
/// most density it holds where that clips its own and zero where not, or nothing
/// where none clips, so that a field the caps leave as it was keeps its file.
pub const Volumes = struct {
    others: []const Other = &.{},
    caps: []const f32 = &.{},
    procedural: []const Procedural = &.{},

    /// The bytes that follow a file's header, each part's after the one before.
    fn parts(volumes: *const Volumes) [3][]const u8 {
        return .{ std.mem.sliceAsBytes(volumes.others), std.mem.sliceAsBytes(volumes.caps), std.mem.sliceAsBytes(volumes.procedural) };
    }

    fn size(volumes: *const Volumes) usize {
        var total: usize = 0;
        for (volumes.parts()) |part| total += part.len;
        return total;
    }
};

/// The cache's file for `key` and `volumes`; a single volume from a file whose density
/// no cap clips hashes its key alone.
pub fn cachePath(buffer: *PathBuffer, key: Key, volumes: Volumes) []const u8 {
    var hasher: std.hash.Wyhash = .init(0);
    hasher.update(std.mem.asBytes(&key));
    for (volumes.parts()) |part| hasher.update(part);
    return std.fmt.bufPrint(buffer, directory ++ "/{x:0>16}.eprb", .{hasher.final()}) catch unreachable;
}

/// Uploads the sums stored for `key` and `volumes` at `sub_path` into `transfer` and
/// `sun_bins` and returns their walks, or null if there is no file.
pub fn load(
    gpa: std.mem.Allocator,
    io: Io,
    dir: Io.Dir,
    sub_path: []const u8,
    device: gpu.Device,
    key: Key,
    volumes: Volumes,
    transfer: gpu.Buffer,
    sun_bins: gpu.Buffer,
) !?u32 {
    const described = @sizeOf(Header) + volumes.size();
    const size = described + transfer.size + sun_bins.size;
    const bytes = dir.readFileAlloc(io, sub_path, gpa, .limited(size + 1)) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer gpa.free(bytes);
    if (bytes.len != size) return error.InvalidProbeCache;
    const header = std.mem.bytesToValue(Header, bytes[0..@sizeOf(Header)]);
    if (!std.mem.eql(u8, &header.magic, magic) or !std.meta.eql(header.key, key) or header.others != volumes.others.len)
        return error.InvalidProbeCache;
    var described_at: usize = @sizeOf(Header);
    for (volumes.parts()) |part| {
        if (!std.mem.eql(u8, bytes[described_at..][0..part.len], part)) return error.InvalidProbeCache;
        described_at += part.len;
    }
    const sums = bytes[described..];
    try transfer.upload(device, 0, sums[0..transfer.size]);
    const bin_major = try gpa.alloc(SunBin, sun_bins.size / @sizeOf(SunBin));
    defer gpa.free(bin_major);
    transpose(bin_major, std.mem.bytesAsSlice(SunBin, sums[transfer.size..]), sun_bin_count);
    try sun_bins.upload(device, 0, std.mem.sliceAsBytes(bin_major));
    return header.walks;
}

/// Reads `transfer` and `sun_bins` back, blocking until the GPU is done with them, and
/// stores them for `key` and `volumes` at `sub_path`, replacing what was there.
pub fn save(
    gpa: std.mem.Allocator,
    io: Io,
    dir: Io.Dir,
    sub_path: []const u8,
    device: gpu.Device,
    key: Key,
    volumes: Volumes,
    walks: u32,
    transfer: gpu.Buffer,
    sun_bins: gpu.Buffer,
) !void {
    const described = @sizeOf(Header) + volumes.size();
    const bytes = try gpa.alloc(u8, described + transfer.size + sun_bins.size);
    defer gpa.free(bytes);
    const header: Header = .{ .magic = magic.*, .key = key, .walks = walks, .others = @intCast(volumes.others.len) };
    @memcpy(bytes[0..@sizeOf(Header)], std.mem.asBytes(&header));
    var described_at: usize = @sizeOf(Header);
    for (volumes.parts()) |part| {
        @memcpy(bytes[described_at..][0..part.len], part);
        described_at += part.len;
    }
    const sums = bytes[described..];
    try transfer.read(device, 0, sums[0..transfer.size]);
    const bin_major = try gpa.alloc(SunBin, sun_bins.size / @sizeOf(SunBin));
    defer gpa.free(bin_major);
    try sun_bins.read(device, 0, std.mem.sliceAsBytes(bin_major));
    transpose(std.mem.bytesAsSlice(SunBin, sums[transfer.size..]), bin_major, bin_major.len / sun_bin_count);
    if (std.fs.path.dirname(sub_path)) |parent| try dir.createDirPath(io, parent);
    // Written aside and renamed, so that an interrupted save leaves the old file whole.
    const part = try std.mem.concat(gpa, u8, &.{ sub_path, ".part" });
    defer gpa.free(part);
    try dir.writeFile(io, .{ .sub_path = part, .data = bytes });
    try dir.rename(part, dir, sub_path, io);
}

/// Writes the probes' positions beside the cache's file at `sub_path`, as `<stem>.epos`:
/// count x float4 (w unused) in the first volume's frame, as `positions` holds them.
/// The cache leaves the layout out, as it is derived, but a tool reading the sums
/// (python/clouds/probe_slice.py) would otherwise have to rebuild it.
pub fn savePositions(gpa: std.mem.Allocator, io: Io, dir: Io.Dir, sub_path: []const u8, device: gpu.Device, positions: gpu.Buffer) !void {
    std.debug.assert(std.mem.endsWith(u8, sub_path, ".eprb"));
    const bytes = try gpa.alloc(u8, positions.size);
    defer gpa.free(bytes);
    try positions.read(device, 0, bytes);
    const path = try std.mem.concat(gpa, u8, &.{ sub_path[0 .. sub_path.len - ".eprb".len], ".epos" });
    defer gpa.free(path);
    if (std.fs.path.dirname(path)) |parent| try dir.createDirPath(io, parent);
    try dir.writeFile(io, .{ .sub_path = path, .data = bytes });
}

/// `target` as `source` transposed, `source` holding rows of `columns` elements.
fn transpose(target: []SunBin, source: []const SunBin, columns: usize) void {
    std.debug.assert(target.len == source.len and source.len % columns == 0);
    const rows = source.len / columns;
    for (0..rows) |row| {
        for (0..columns) |column| target[column * rows + row] = source[row * columns + column];
    }
}

/// Deletes the file at `sub_path`, if there is one.
pub fn delete(io: Io, dir: Io.Dir, sub_path: []const u8) !void {
    dir.deleteFile(io, sub_path) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };
}

const testing = std.testing;

test "transpose swaps rows and columns" {
    const source = [_]SunBin{ @splat(1), @splat(2), @splat(3), @splat(4), @splat(5), @splat(6) };
    var target: [6]SunBin = undefined;
    transpose(&target, &source, 3);
    try testing.expectEqualSlices(SunBin, &.{ @splat(1), @splat(4), @splat(2), @splat(5), @splat(3), @splat(6) }, &target);
}

test "each key has a file of its own" {
    const walks: Key = .{
        .dense_resolution = 64,
        .probe_budget = 0,
        .depth_ratio = 0,
        .grid_size = .{ 994, 676, 1225, 8 },
        .grid_min = .{ -200, -140, -250, 0.4 },
        .extinction = 0.1,
        .bounce_limit = 4096,
        .options = .{ .ratio_tracking = false, .photons = false },
    };
    var photons = walks;
    photons.options.photons = true;
    var a: PathBuffer = undefined;
    var b: PathBuffer = undefined;
    try testing.expectEqualStrings(cachePath(&a, walks, .{}), cachePath(&b, walks, .{}));
    try testing.expect(!std.mem.eql(u8, cachePath(&a, walks, .{}), cachePath(&b, photons, .{})));
    // A single volume's file is named by its key's bytes alone, as before there were others.
    var c: PathBuffer = undefined;
    const before_others = try std.fmt.bufPrint(&c, directory ++ "/{x:0>16}.eprb", .{std.hash.Wyhash.hash(0, std.mem.asBytes(&walks))});
    try testing.expectEqualStrings(before_others, cachePath(&a, walks, .{}));
    const other: Other = .{ .grid_size = .{ 100, 100, 100, 8 }, .grid_min = .{ 0, 0, 0, 1 }, .shift = .{ 2000, 0, 0, 0 } };
    var moved = other;
    moved.shift[0] = 3000;
    try testing.expect(!std.mem.eql(u8, cachePath(&a, walks, .{ .others = &.{other} }), cachePath(&b, walks, .{ .others = &.{moved} })));
    try testing.expect(!std.mem.eql(u8, cachePath(&a, walks, .{}), cachePath(&b, walks, .{ .caps = &.{1} })));
    const seeded: Procedural = .{ .volume = 0, .recipe = 1, .seed = 42, .billowy = 1, .gap = 0 };
    var reseeded = seeded;
    reseeded.seed = 43;
    try testing.expect(!std.mem.eql(u8, cachePath(&a, walks, .{ .procedural = &.{seeded} }), cachePath(&b, walks, .{ .procedural = &.{reseeded} })));
}
