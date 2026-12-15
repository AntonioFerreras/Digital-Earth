//! A GPU device. It must outlive every resource, kernel, and surface created from it.

const std = @import("std");
const c = @import("c");
const gpu = @import("../gpu.zig");

const Device = @This();

handle: *c.en_device,

pub const Backend = enum(c.en_backend) { default, vulkan, metal, d3d12, cuda };

comptime {
    gpu.assertMirrorsC(Backend, "EN_BACKEND_");
}

pub const Options = struct {
    backend: Backend,
    validation: bool,
    /// Directories searched for Slang modules, in order. Copied by the device.
    shader_search_paths: []const [*:0]const u8,
    /// Persistent shader cache directory; null disables the cache.
    shader_cache_path: ?[*:0]const u8,
    /// Asks for DLSS Super Resolution, which takes Vulkan on an NVIDIA adapter: the first
    /// NVIDIA one where EARTH_GPU names none. `dlss` says whether it started.
    dlss: bool,
};

pub const DlssQuality = enum(c.en_dlss_quality) { dlaa, quality, balanced, performance, ultra_performance };

comptime {
    gpu.assertMirrorsC(DlssQuality, "EN_DLSS_");
}

/// Release with `deinit` after every object created from the device.
pub fn init(options: Options) gpu.Error!Device {
    const desc: c.en_device_desc = .{
        .backend = @backingInt(options.backend),
        .enable_validation = @intFromBool(options.validation),
        .shader_search_paths = @ptrCast(options.shader_search_paths.ptr),
        .shader_search_path_count = @intCast(options.shader_search_paths.len),
        .shader_cache_path = options.shader_cache_path,
        .enable_dlss = @intFromBool(options.dlss),
    };
    var handle: ?*c.en_device = null;
    try gpu.check(c.en_device_create(&desc, &handle), "en_device_create");
    return .{ .handle = handle.? };
}

pub fn deinit(device: Device) void {
    c.en_device_destroy(device.handle);
}

pub fn info(device: Device) c.en_device_info {
    var result: c.en_device_info = .{};
    c.en_device_get_info(device.handle, &result);
    return result;
}

/// Whether the device runs DLSS Super Resolution, and why not.
pub fn dlss(device: Device) c.en_dlss_info {
    var result: c.en_dlss_info = .{};
    c.en_dlss_get_info(device.handle, &result);
    return result;
}

/// The render size DLSS takes for `quality` at a display of `display` pixels.
pub fn dlssRenderSize(device: Device, quality: DlssQuality, display: [2]u32) gpu.Error![2]u32 {
    var size: [2]u32 = undefined;
    try gpu.check(c.en_dlss_render_size(device.handle, @backingInt(quality), display[0], display[1], &size[0], &size[1]), "en_dlss_render_size");
    return size;
}

/// Blocks until all submitted work has finished.
pub fn waitIdle(device: Device) gpu.Error!void {
    try gpu.check(c.en_device_wait_idle(device.handle), "en_device_wait_idle");
}

/// Returns the byte size of an FP16 `rows x cols` cooperative-vector matrix in InferencingOptimal layout.
pub fn coopVecMatrixSize(device: Device, rows: u32, cols: u32) gpu.Error!usize {
    var out_size: u64 = 0;
    try gpu.check(c.en_device_coop_vec_matrix_size(device.handle, rows, cols, &out_size), "en_device_coop_vec_matrix_size");
    return @intCast(out_size);
}

/// Converts a tightly packed RowMajor FP16 `rows x cols` matrix into InferencingOptimal layout.
pub fn convertCoopVecMatrix(device: Device, rows: u32, cols: u32, src_row_major: []const u8, dst_optimal: []u8) gpu.Error!void {
    try gpu.check(
        c.en_device_convert_coop_vec_matrix(device.handle, rows, cols, src_row_major.ptr, src_row_major.len, dst_optimal.ptr, dst_optimal.len),
        "en_device_convert_coop_vec_matrix",
    );
}
