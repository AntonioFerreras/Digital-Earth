//! DLSS Super Resolution at one quality, preset, render size and display size, with the
//! history it keeps from frame to frame.

const c = @import("c");
const gpu = @import("../gpu.zig");

const DlssFeature = @This();

handle: *c.en_dlss_feature,

/// The model it runs; `default` is NGX's choice for the quality.
pub const Preset = enum(c.en_dlss_preset) { default, k, l, m };

comptime {
    gpu.assertMirrorsC(Preset, "EN_DLSS_PRESET_");
}

pub const Desc = struct {
    quality: gpu.Device.DlssQuality,
    preset: Preset,
    render: [2]u32,
    display: [2]u32,
};

/// Blocks while the GPU creates it.
pub fn init(device: gpu.Device, desc: Desc) gpu.Error!DlssFeature {
    const native: c.en_dlss_feature_desc = .{
        .quality = @backingInt(desc.quality),
        .preset = @backingInt(desc.preset),
        .render_width = desc.render[0],
        .render_height = desc.render[1],
        .display_width = desc.display[0],
        .display_height = desc.display[1],
    };
    var handle: ?*c.en_dlss_feature = null;
    try gpu.check(c.en_dlss_feature_create(device.handle, &native, &handle), "en_dlss_feature_create");
    return .{ .handle = handle.? };
}

/// Only once no submitted work uses it.
pub fn deinit(feature: DlssFeature) void {
    c.en_dlss_feature_destroy(feature.handle);
}

/// What an evaluation reads and writes; `en_dlss_inputs` says what each must be.
pub const Inputs = struct {
    color: gpu.Texture,
    depth: gpu.Texture,
    motion: gpu.Texture,
    exposure: gpu.Texture,
    output: gpu.Texture,
    /// The rays' offset from their pixels' centres, render pixels, x right and y down.
    jitter: [2]f32,
    reset: bool,
};
