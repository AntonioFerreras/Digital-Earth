//! The ImGui parameter panel. It edits the viewer's `Config` in place and reports the
//! buttons pressed; whether an edit restarts accumulation is the renderer's decision.

const std = @import("std");
const assert = std.debug.assert;
const c = @import("c");
const DataRoot = @import("../assets/DataRoot.zig");
const EarthMaps = @import("../assets/EarthMaps.zig");
const Renderer = @import("../render/Renderer.zig");
const View = @import("../render/View.zig");
const scene = @import("../render/scene.zig");
const uniforms = @import("../render/uniforms.zig");
const Post = @import("../render/Post.zig");
const Config = @import("Config.zig");
const InputList = @import("InputList.zig");
const PresetList = @import("PresetList.zig");
const bench_labels = @import("bench_labels.zig");

const Panel = @This();

const frame_history_len = 180;
const pass_stats_max = 48;

const PassStat = struct {
    name: []const u8 = "",
    /// Whether it ran this frame, and what it took when it last did.
    ran: bool = false,
    latest_ms: f64 = 0,
    mean_ms: f64 = 0,
    spike_hold_s: f64 = 0,
    peak_ms: f64 = 0,
};

/// Camera response names separated and terminated by NUL, as `ImGui_Combo` takes them.
camera_response_names: [:0]u8,
frame_history: [frame_history_len]f32 = @splat(0),
frame_cursor: usize = 0,
frame_filled: usize = 0,
pass_stats: [pass_stats_max]PassStat = @splat(.{}),
pass_stats_count: usize = 0,
/// How wide the panel holds the cloud field, in metres, so that the clouds' spacing can
/// change under it: the tiles a side follow from the two.
field_extent_m: f64 = 0,

pub const Range = struct { min: f64, max: f64 };

/// Slider limits, also enforced on Ctrl+click input. Loaded configs may lie outside
/// them; a slider shows such a value until it is dragged.
pub const ranges = struct {
    pub const sun_angle_degrees: Range = .{ .min = 0, .max = 360 };
    pub const sun_path_rotation_degrees: Range = .{ .min = -105, .max = 105 };
    /// From the lowest sun auto exposure knows (Post.auto_exposure_table) to overhead.
    pub const bench_sun_cos_zenith: Range = .{ .min = Post.auto_exposure_table[0][0], .max = 1 };
    pub const bench_sun_azimuth_degrees: Range = .{ .min = -180, .max = 180 };
    /// The original slider stopped at tan(half angle) = pi/2, about 115 degrees.
    pub const vertical_fov_degrees: Range = .{ .min = View.vertical_fov_degrees_min, .max = 115 };
    pub const aspect_scale: Range = .{ .min = 0.75, .max = 1.25 };
    pub const exposure: Range = .{ .min = -1, .max = 11 };
    pub const ground_albedo: Range = .{ .min = 0, .max = 1 };
    /// Multiplier on baseline Mie aerosol scattering/extinction (1.0 = turbidity 1.03, AOD 550 nm ~0.013).
    pub const mie_scattering: Range = .{ .min = 0, .max = 40 };
    pub const bounce_limit: Range = .{ .min = 1, .max = scene.atmosphere.bounce_count_max };
    pub const wind_speed: Range = .{ .min = 0, .max = 25 };
    pub const texture_strength: Range = .{ .min = 0, .max = 2 };
    pub const texture_size: Range = .{ .min = 0.05, .max = 2 };
    pub const wind_map_influence: Range = .{ .min = 0, .max = 1 };
    pub const glint_tail: Range = .{ .min = 0, .max = 1 };
    pub const streak_length: Range = .{ .min = 0, .max = 6 };
    pub const texture_warp: Range = .{ .min = 0, .max = 2 };
    pub const wind_roughness: Range = .{ .min = 0, .max = 1 };
    pub const cloud_strength: Range = .{ .min = 0, .max = 50 };
    pub const cloud_rate: Range = .{ .min = 0, .max = 1 };
    pub const cloud_relaxed_depth: Range = .{ .min = 0.1, .max = 100 };
    pub const cloud_phase_g: Range = .{ .min = -0.9, .max = 0.95 };
    pub const cloud_profile_strength: Range = .{ .min = 0, .max = 1 };
    pub const cloud_profile_depth: Range = .{ .min = 0.1, .max = 100 };
    pub const bench_bounce_limit: Range = .{ .min = 1, .max = 16384 };
    pub const bench_view_steps: Range = .{ .min = 0.05, .max = 1 };
    /// Down to DLSS's Ultra Performance, a third of the image along each axis.
    pub const bench_render_scale: Range = .{ .min = 1.0 / 3.0, .max = 1 };
    pub const bench_motion_cloud_coverage: Range = .{ .min = 0, .max = 1 };
    pub const bench_view_depth_max: Range = .{ .min = 2, .max = 16 };
    pub const bench_sun_depth_max: Range = .{ .min = 2, .max = 16 };
    pub const bench_cell_depth: Range = .{ .min = 1.5, .max = 10 };
    pub const bench_volume_base_altitude_m: Range = .{ .min = 0, .max = 14000 };
    pub const bench_volume_offset_m: Range = .{ .min = -20000, .max = 20000 };
    pub const bench_volume_yaw_degrees: Range = .{ .min = -180, .max = 180 };
    pub const bench_volume_scale: Range = .{ .min = 0.25, .max = 4 };
    pub const bench_cirrus_coverage: Range = .{ .min = 0, .max = 1 };
    pub const bench_cirrus_density: Range = .{ .min = 0, .max = 4 };
    pub const bench_cirrus_altitude_m: Range = .{ .min = 6500, .max = 15000 };
    pub const bench_cirrus_direction_degrees: Range = .{ .min = 0, .max = 360 };
    pub const bench_cirrus_stretch: Range = .{ .min = 0.25, .max = 3 };
    pub const bench_cirrus_scale: Range = .{ .min = 0.25, .max = 4 };
    pub const bench_cirrus_seed: Range = .{ .min = 0, .max = 9999 };
    pub const bench_sky_seed: Range = .{ .min = 0, .max = scene.CloudBench.sky_seed_max };
    pub const bench_sky_wind_m_s: Range = .{ .min = 0, .max = scene.CloudBench.sky_wind_max_m_s };
    pub const bench_sky_wind_direction_degrees: Range = .{ .min = 0, .max = 360 };
    pub const bench_sky_shear_m_s_km: Range = .{ .min = 0, .max = scene.CloudBench.sky_shear_max_m_s_km };
    pub const bench_sky_shear_direction_degrees: Range = .{ .min = 0, .max = 360 };
    pub const bench_sky_streets: Range = .{ .min = 0, .max = 1 };
    pub const bench_sky_coverage: Range = .{ .min = 0, .max = 1 };
    pub const bench_sky_patchiness: Range = .{ .min = 0, .max = 4 };
    pub const bench_sky_patch_m: Range = .{ .min = 3000, .max = 96000 };
    pub const bench_sky_size: Range = .{ .min = 0.25, .max = 4 };
    pub const bench_sky_size_power: Range = .{ .min = 0, .max = 3 };
    pub const bench_sky_smoothing: Range = .{ .min = 0, .max = 1 };
    pub const bench_sky_billow_lean: Range = .{ .min = 0, .max = 1 };
    pub const bench_sky_billow_cells: Range = .{ .min = 0, .max = 1 };
    pub const bench_sky_billow_falloff: Range = .{ .min = 0.2, .max = 0.8 };
    pub const bench_sky_billow_depth: Range = .{ .min = 0.02, .max = 0.8 };
    pub const bench_sky_billow_depth_size_m: Range = .{ .min = 10, .max = 2000 };
    pub const bench_sky_billow_depth_falloff: Range = .{ .min = 0, .max = 1 };
    pub const bench_sky_billow_detail: Range = .{ .min = 0, .max = 1.5 };
    pub const bench_sky_billow_variety: Range = .{ .min = 0, .max = 1.5 };
    pub const bench_sky_billow_valleys: Range = .{ .min = 0, .max = 1 };
    pub const bench_sky_billow_underside: Range = .{ .min = 0, .max = 1 };
    pub const bench_sky_billow_distortion: Range = .{ .min = -1, .max = 1 };
    pub const bench_sky_billow_roughness: Range = .{ .min = 0.2, .max = 1 };
    pub const bench_cumulus_base_height: Range = .{ .min = 0.25, .max = 1 };
    pub const bench_cumulus_column_width_least: Range = .{ .min = 0.2, .max = 1 };
    pub const bench_cumulus_turret_spread: Range = .{ .min = 0, .max = 0.45 };
    pub const bench_cumulus_sphere_size: Range = .{ .min = scene.CloudBench.cumulus_sphere_size_least, .max = 1 };
    pub const bench_cumulus_pulse_heads: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_pulse_girth: Range = .{ .min = 0.1, .max = 0.5 };
    pub const bench_cumulus_pulse_rise: Range = .{ .min = 0.3, .max = 1.2 };
    pub const bench_cumulus_pulse_balls: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_pulse_head: Range = .{ .min = 0, .max = 1.5 };
    pub const bench_cumulus_pulse_taper: Range = .{ .min = 0, .max = 0.85 };
    pub const bench_cumulus_pulse_wander: Range = .{ .min = 0, .max = 0.9 };
    pub const bench_cumulus_lobe_size: Range = .{ .min = 0.25, .max = 0.75 };
    pub const bench_cumulus_base_spheres: Range = .{ .min = 0.1, .max = 0.8 };
    pub const bench_cumulus_lobe_spheres: Range = .{ .min = 0, .max = 0.8 };
    pub const bench_cumulus_depth: Range = .{ .min = 0.25, .max = 1.5 };
    pub const bench_cumulus_layer_depth_m: Range = .{ .min = 200, .max = 3000 };
    pub const bench_cumulus_length_most: Range = .{ .min = 1, .max = 4 };
    pub const bench_cumulus_depth_spread: Range = .{ .min = 0, .max = 0.9 };
    pub const bench_cumulus_thermals_most: Range = .{ .min = 1, .max = 8 };
    pub const bench_cumulus_thermal_chaining: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_thermal_stretch: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_thermal_evenness: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_thermal_spacing_least: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_thermal_spacing_most: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_updraft_unevenness: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_dome_skew: Range = .{ .min = 0, .max = 0.9 };
    pub const bench_cumulus_dome_peak: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_fractus_patch_chance: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_fractus_most: Range = .{ .min = 0, .max = 16 };
    pub const bench_cumulus_fractus_reach: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_fractus_radius_m: Range = .{ .min = 20, .max = 200 };
    pub const bench_cumulus_fractus_mixing_m: Range = .{ .min = 2, .max = 500 };
    pub const bench_cumulus_fractus_core: Range = .{ .min = 1, .max = 1024 };
    pub const bench_cumulus_fractus_stretch: Range = .{ .min = 0.5, .max = 2.5 };
    pub const bench_cumulus_fractus_lift: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_fractus_wisps: Range = .{ .min = 0.5, .max = 2 };
    pub const bench_cumulus_fractus_warp_m: Range = .{ .min = 0, .max = 100 };
    pub const bench_cumulus_fractus_warp_period_m: Range = .{ .min = 50, .max = 1000 };
    pub const bench_sky_cumulus_tile_m: Range = .{ .min = 1000, .max = 8000 };
    pub const bench_cumulus_billow_size: Range = .{ .min = 0.2, .max = 1.5 };
    pub const bench_cumulus_dilution_radii: Range = .{ .min = 0.25, .max = 8 };
    pub const bench_cumulus_profile_drop_m: Range = .{ .min = 0, .max = 1000 };
    pub const bench_cumulus_base_spread_m: Range = .{ .min = 0, .max = 500 };
    pub const bench_cumulus_base_blend: Range = .{ .min = 0.25, .max = 4 };
    pub const bench_cumulus_base_softness_m: Range = .{ .min = 0, .max = 200 };
    pub const bench_cumulus_edge_thinning_m: Range = .{ .min = 0, .max = 1000 };
    pub const bench_cumulus_tower_age_max: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_tower_growing_share: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_wisp_depth_m: Range = .{ .min = 0, .max = 1000 };
    pub const bench_cumulus_wisped_spheres: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_wisped_spheres_max_amount: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_wisp_height: Range = .{ .min = 0, .max = 2 };
    pub const bench_cumulus_wisp_falloff: Range = .{ .min = 0.25, .max = 4 };
    pub const bench_cumulus_wisp_period_m: Range = .{ .min = 500, .max = 2000 };
    pub const bench_cumulus_wisp_fine_period_m: Range = .{ .min = 125, .max = 1000 };
    pub const bench_cumulus_wisp_fine: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_wisp_underside_power: Range = .{ .min = 0.25, .max = 16 };
    pub const bench_cumulus_erosion: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_erosion_period_m: Range = .{ .min = 200, .max = 3000 };
    pub const bench_cumulus_erosion_fine: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_advection_m: Range = .{ .min = 0, .max = 500 };
    pub const bench_cumulus_advection_eddy_size_m: Range = .{ .min = 50, .max = 4000 };
    pub const bench_cumulus_advection_octaves: Range = .{ .min = 1, .max = 3 };
    pub const bench_cumulus_advection_roughness: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_advection_stretch: Range = .{ .min = 1, .max = 8 };
    pub const bench_cumulus_advection_steps: Range = .{ .min = 1, .max = 16 };
    pub const bench_cumulus_advection_depth_m: Range = .{ .min = 10, .max = 1000 };
    pub const bench_cumulus_advection_wind_m: Range = .{ .min = 0, .max = 1000 };
    pub const bench_cumulus_advection_wind_distance_m: Range = .{ .min = 10, .max = 1000 };
    /// From the ground to the tropopause, where the storms top out.
    /// Greyscale up to a strong chroma boost; 1 keeps OpenDRT's look.
    pub const saturation: Range = .{ .min = 0, .max = 3.6 };
    /// Keeps every preset's contrast power at or above the shader's floor of 0.25.
    pub const contrast: Range = .{ .min = -0.75, .max = 1 };
    pub const gamma: Range = .{ .min = 0.45, .max = 2.2 };
};

/// Buttons pressed this frame.
pub const Actions = struct {
    restart: bool = false,
    /// To the save field's name in the presets directory, and from the picker's.
    save_preset: bool = false,
    load_preset: bool = false,
    screenshot: bool = false,
    rescan_networks: bool = false,
};

/// Throughput of progressive rendering, which adds one sample per pixel per frame.
pub const Readout = struct {
    sample_count: u32,
    frame_ms: f64,
    samples_per_second: f64,

    /// A zero frame rate, before ImGui has measured one, reads as an infinite frame time.
    pub fn init(frames_per_second: f64, image_size: [2]u32, sample_count: u32) Readout {
        assert(frames_per_second >= 0);
        const pixel_count: f64 = @floatFromInt(@as(u64, image_size[0]) * image_size[1]);
        return .{
            .sample_count = sample_count,
            .frame_ms = std.time.ms_per_s / frames_per_second,
            .samples_per_second = frames_per_second * pixel_count,
        };
    }
};

/// `names`, each NUL-terminated, as `ImGui_Combo` takes them.
pub fn joinLabels(gpa: std.mem.Allocator, names: []const []const u8) error{OutOfMemory}![:0]u8 {
    var joined: std.ArrayList(u8) = .empty;
    defer joined.deinit(gpa);
    for (names) |name| {
        assert(std.mem.findScalar(u8, name, 0) == null);
        try joined.appendSlice(gpa, name);
        try joined.append(gpa, 0);
    }
    return joined.toOwnedSliceSentinel(gpa, 0);
}

pub fn deinit(panel: *Panel, gpa: std.mem.Allocator) void {
    gpa.free(panel.camera_response_names);
    panel.* = undefined;
}

pub fn recordFrame(panel: *Panel, frame_ms: f64) void {
    panel.frame_history[panel.frame_cursor] = @floatCast(frame_ms);
    panel.frame_cursor = (panel.frame_cursor + 1) % frame_history_len;
    if (panel.frame_filled < frame_history_len) panel.frame_filled += 1;
}

/// `config.camera_response` must name a loaded camera response; `gpa` owns it and the
/// config's cloud volumes' names. The network picker edits its list's `selected`, the
/// preset picker and save field `presets`, and the cloud bench's checkbox `editing`.
/// `loaded` is the cloud bench as the config was loaded, which its sections reset to.
pub fn draw(panel: *Panel, gpa: std.mem.Allocator, config: *Config, loaded: *const scene.CloudBench, networks: *InputList, presets: *PresetList, renderer: *const Renderer, editing: *bool) Actions {
    var actions: Actions = .{};
    c.ImGui_SetNextWindowPos(.{ .x = 24, .y = 24 }, c.ImGuiCond_FirstUseEver);
    defer c.ImGui_End();
    if (!c.ImGui_Begin("Digital Earth", null, c.ImGuiWindowFlags_AlwaysAutoResize)) return actions;

    const readout: Readout = .init(c.ImGui_GetIO().*.Framerate, renderer.size(), renderer.sampleCount());
    var text: [96]u8 = undefined;
    c.ImGui_TextUnformatted(std.mem.printSentinel(&text, "{d} spp   {d:.2} ms/frame   {d:.1} Msamples/s", .{
        readout.sample_count, readout.frame_ms, readout.samples_per_second / 1e6,
    }, 0) catch unreachable);
    drawFrameGraph(panel, &text);

    if (c.ImGui_CollapsingHeader("render", c.ImGuiTreeNodeFlags_DefaultOpen)) {
        enumCombo(Renderer.ModeKind, "mode", &config.mode);
    }
    // The cloud bench has a world of its own, which uses none of the Earth's settings.
    if (config.mode == .cloud_bench) {
        drawCloudBench(panel, gpa, config, loaded, renderer, editing, &text);
    } else {
        drawEarth(config, networks, renderer, &text, &actions);
    }
    if (c.ImGui_CollapsingHeader("atmosphere", 0)) {
        logSlider("mie scattering", &config.mie_scattering, ranges.mie_scattering);
        c.ImGui_TextDisabled("%s", (std.mem.printSentinel(&text, "AOD 550 nm ~ {d:.3}", .{config.mie_scattering * 0.0134}, 0) catch unreachable).ptr);
        if (config.mode == .bruneton or config.mode == .neural) {
            c.ImGui_TextDisabled("baked into offline LUT / network");
        }
        if (c.ImGui_Button("reset atmosphere")) config.mie_scattering = 1.0;
    }
    // Only the ray marcher models the clouds' multiple scattering.
    if (config.mode == .raymarch and c.ImGui_CollapsingHeader("cloud scattering", 0)) {
        const s = &config.cloud_scattering;
        logSlider("strength", &s.strength, ranges.cloud_strength);
        slider("rate away from sun", &s.rate_away, ranges.cloud_rate);
        slider("rate to sun, surface", &s.rate_surface, ranges.cloud_rate);
        slider("rate to sun, deep", &s.rate_deep, ranges.cloud_rate);
        logSlider("relaxed depth", &s.relaxed_depth, ranges.cloud_relaxed_depth);
        slider("phase g", &s.phase_g, ranges.cloud_phase_g);
        // Only the cloud bench's volume has a shape to take the profile from.
        if (config.mode == .cloud_bench) {
            slider("profile strength", &s.profile_strength, ranges.cloud_profile_strength);
            logSlider("profile depth", &s.profile_depth, ranges.cloud_profile_depth);
        }
        if (c.ImGui_Button("reset cloud scattering")) s.* = .{};
    }
    if (c.ImGui_CollapsingHeader("camera", c.ImGuiTreeNodeFlags_DefaultOpen)) {
        const altitude_m = config.camera.altitude();
        c.ImGui_TextUnformatted(if (altitude_m < 10e3)
            std.mem.printSentinel(&text, "elevation {d:.0} m", .{altitude_m}, 0) catch unreachable
        else
            std.mem.printSentinel(&text, "elevation {d:.2} km", .{altitude_m / 1e3}, 0) catch unreachable);
        slider("vertical fov", &config.camera.vertical_fov_degrees, ranges.vertical_fov_degrees);
        slider("aspect scale", &config.camera.aspect_scale, ranges.aspect_scale);
        _ = c.ImGui_Checkbox("vsync", &config.vsync);
        _ = c.ImGui_Checkbox("auto exposure", &config.auto_exposure);
        slider("exposure", &config.exposure, ranges.exposure);
        slider("saturation", &config.saturation, ranges.saturation);
        slider("contrast", &config.contrast, ranges.contrast);
        _ = c.ImGui_Checkbox("tone mapping", &config.tone_map);
        enumCombo(Post.TonescalePreset, "tonescale", &config.tonescale);
        const luts = &renderer.shared.luts;
        var camera_response: c_int = @intCast(luts.cameraResponseIndex(config.camera_response) catch unreachable);
        if (c.ImGui_Combo("camera response", &camera_response, panel.camera_response_names)) {
            const name = luts.camera_response_names[@intCast(camera_response)];
            config.setCameraResponse(gpa, name) catch std.log.scoped(.viewer).err("out of memory selecting {s}", .{name});
        }
        slider("gamma", &config.gamma, ranges.gamma);
    }

    c.ImGui_Separator();
    if (presets.stems.len > 0) {
        var selected: c_int = @intCast(presets.selected);
        if (c.ImGui_Combo("preset", &selected, presets.labels)) presets.selected = @intCast(selected);
        c.ImGui_SameLine();
        actions.load_preset = c.ImGui_Button("load");
    }
    _ = c.ImGui_InputText("preset name", &presets.name, presets.name.len + 1, 0);
    c.ImGui_SameLine();
    actions.save_preset = c.ImGui_Button("save");
    actions.restart = c.ImGui_Button("reset accumulation");
    c.ImGui_SameLine();
    actions.screenshot = c.ImGui_Button("screenshot");
    c.ImGui_TextDisabled("G panel   I/O save/load " ++ DataRoot.config_path ++ "   P screenshot");
    return actions;
}

/// Rolling per-frame time history with 60 fps (16.7 ms) and 30 fps (33.3 ms) guides.
fn drawFrameGraph(panel: *const Panel, text: *[96]u8) void {
    const count = panel.frame_filled;
    var sum: f64 = 0;
    var max_ms: f32 = 0;
    var last_ms: f32 = 0;
    if (count > 0) {
        const last_index = (panel.frame_cursor + frame_history_len - 1) % frame_history_len;
        last_ms = panel.frame_history[last_index];
        for (0..count) |i| {
            const idx = (panel.frame_cursor + frame_history_len - count + i) % frame_history_len;
            const v = panel.frame_history[idx];
            sum += v;
            if (v > max_ms) max_ms = v;
        }
    }
    const avg_ms: f32 = if (count > 0) @floatCast(sum / @as(f64, @floatFromInt(count))) else 0;
    const scale_max: f32 = @max(33.33, max_ms * 1.15);
    const overlay = std.mem.printSentinel(text, "{d:.1} ms  avg {d:.1}  max {d:.1}", .{ last_ms, avg_ms, max_ms }, 0) catch unreachable;
    c.ImGui_PlotLinesEx("##frametime", &panel.frame_history, frame_history_len, @intCast(panel.frame_cursor), overlay.ptr, 0, scale_max, .{ .x = 280, .y = 56 }, @sizeOf(f32));
    const min_pt = c.ImGui_GetItemRectMin();
    const max_pt = c.ImGui_GetItemRectMax();
    const draw_list = c.ImGui_GetWindowDrawList();
    const guides = .{
        .{ 16.6667, @as(c.ImU32, 0x6655cc55) },
        .{ 33.3333, @as(c.ImU32, 0x6644aaff) },
    };
    inline for (guides) |guide| {
        const ms: f32 = guide[0];
        if (ms < scale_max) {
            const y = max_pt.y - (ms / scale_max) * (max_pt.y - min_pt.y);
            c.ImDrawList_AddLine(draw_list, .{ .x = min_pt.x, .y = y }, .{ .x = max_pt.x, .y = y }, guide[1]);
        }
    }
}

/// The Earth's settings.
fn drawEarth(config: *Config, networks: *InputList, renderer: *const Renderer, text: *[96]u8, actions: *Actions) void {
    if (c.ImGui_CollapsingHeader("scene", c.ImGuiTreeNodeFlags_DefaultOpen)) {
        enumCombo(scene.Preset, "scene preset", &config.preset);
        enumCombo(EarthMaps.Quality, "texture quality", &config.texture_quality);
        actions.rescan_networks = inputCombo("network", networks);
        // The ray marcher takes at most its own few bounces under the limit.
        if (config.mode == .path_tracer or config.mode == .raymarch) {
            const bounce_limit_min: u32 = @intFromFloat(ranges.bounce_limit.min);
            const bounce_limit_max: u32 = @intFromFloat(ranges.bounce_limit.max);
            _ = c.ImGui_SliderScalarEx("bounces", c.ImGuiDataType_U32, &config.bounce_limit, &bounce_limit_min, &bounce_limit_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
        }
        switch (renderer.mode) {
            .neural => |*mode| c.ImGui_TextDisabled("%s", mode.network.description.ptr),
            else => {},
        }
    }
    if (c.ImGui_CollapsingHeader("world", c.ImGuiTreeNodeFlags_DefaultOpen)) {
        _ = c.ImGui_Checkbox("clouds", &config.clouds);
        c.ImGui_SameLine();
        _ = c.ImGui_Checkbox("clouds only", &config.clouds_only);
        if (config.mode == .raymarch) {
            c.ImGui_SameLine();
            _ = c.ImGui_Checkbox("cloud shadow map", &config.cloud_shadow_map);
        }
        c.ImGui_SameLine();
        _ = c.ImGui_Checkbox("tiles", &config.tiles);
        slider("ground albedo", &config.ground_albedo, ranges.ground_albedo);
        if (renderer.tileStatus()) |status| {
            c.ImGui_TextDisabled("%s", (std.mem.printSentinel(text, "tiles: {d} height, {d} surface, {d} wanted{s}", .{
                status.height, status.surface, status.wanted, if (status.settled) "" else ", streaming",
            }, 0) catch unreachable).ptr);
        }
        sunSliders(&config.sun);
    }
    if (c.ImGui_CollapsingHeader("water", 0)) {
        _ = c.ImGui_Checkbox("wind glint", &config.water.glint);
        c.ImGui_SameLine();
        _ = c.ImGui_Checkbox("water body", &config.water.body);
        _ = c.ImGui_Checkbox("clear deep water", &config.water.clear_deep_water);
        c.ImGui_SameLine();
        _ = c.ImGui_Checkbox("calm lakes", &config.water.calm_lakes);
        _ = c.ImGui_Checkbox("ERA5 wind", &config.water.wind_map);
        c.ImGui_SameLine();
        _ = c.ImGui_Checkbox("roughness texture", &config.water.roughness_texture);
        slider("wind speed m/s", &config.water.wind_speed, ranges.wind_speed);
        slider("ERA5 influence", &config.water.wind_map_influence, ranges.wind_map_influence);
        slider("wind roughness", &config.water.wind_roughness, ranges.wind_roughness);
        slider("glint tail", &config.water.glint_tail, ranges.glint_tail);
        slider("streak length", &config.water.streak_length, ranges.streak_length);
        slider("texture warp", &config.water.texture_warp, ranges.texture_warp);
        slider("texture strength", &config.water.texture_strength, ranges.texture_strength);
        slider("texture size", &config.water.texture_size, ranges.texture_size);
    }
}

/// A picker over `list` with a rescan button; returns whether that was pressed.
fn inputCombo(label: [*:0]const u8, list: *InputList) bool {
    var selected: c_int = @intCast(list.selected);
    if (list.files.len > 0 and c.ImGui_Combo(label, &selected, list.labels)) list.selected = @intCast(selected);
    c.ImGui_SameLine();
    return c.ImGui_Button("rescan");
}

/// Draws a line for every GPU pass seen so far, in the frame's order, whether or not it
/// ran this frame: the passes that run change from frame to frame, and a list of this
/// frame's alone would shift everything below it. A spike over a pass's rolling mean
/// shows red with a 1.2 s peak hold so that a single frame's stutter stays legible.
fn drawPassTimings(panel: *Panel, names: []const []const u8, milliseconds: []const f64, dt_s: f64, text: *[96]u8) void {
    const stats = &panel.pass_stats;
    for (stats[0..panel.pass_stats_count]) |*stat| stat.ran = false;
    // A pass first seen takes its place after the one that ran before it.
    var after: usize = 0;
    for (names, milliseconds) |name, elapsed| {
        const at = for (stats[0..panel.pass_stats_count], 0..) |entry, index| {
            if (std.mem.eql(u8, entry.name, name)) break index;
        } else if (panel.pass_stats_count < pass_stats_max) at: {
            std.mem.copyBackwards(PassStat, stats[after + 1 .. panel.pass_stats_count + 1], stats[after..panel.pass_stats_count]);
            panel.pass_stats_count += 1;
            stats[after] = .{ .name = name, .mean_ms = elapsed };
            break :at after;
        } else continue;
        const stat = &stats[at];
        stat.ran = true;
        stat.latest_ms = elapsed;
        const spiked = stat.mean_ms > 0 and elapsed >= @max(stat.mean_ms * 1.75, stat.mean_ms + 1.0) and elapsed >= 1.5;
        if (spiked) {
            stat.spike_hold_s = 1.2;
            stat.peak_ms = @max(stat.peak_ms, elapsed);
        } else {
            stat.mean_ms += 0.05 * (elapsed - stat.mean_ms);
        }
        after = at + 1;
    }
    for (stats[0..panel.pass_stats_count]) |*stat| {
        if (!stat.ran or stat.latest_ms < @max(stat.mean_ms * 1.75, stat.mean_ms + 1.0)) {
            stat.spike_hold_s = @max(0.0, stat.spike_hold_s - dt_s);
            if (stat.spike_hold_s == 0) stat.peak_ms = 0;
        }
        if (stat.spike_hold_s > 0) {
            const fade: f32 = @floatCast(@min(stat.spike_hold_s / 0.4, 1.0));
            const col: c.ImVec4 = .{
                .x = 0.55 + 0.45 * fade,
                .y = 0.55 - 0.27 * fade,
                .z = 0.55 - 0.30 * fade,
                .w = 1.0,
            };
            const line = std.mem.printSentinel(text, "{d:7.3} ms  {s}  (peak {d:.2})", .{ stat.latest_ms, stat.name, stat.peak_ms }, 0) catch unreachable;
            c.ImGui_TextColoredUnformatted(col, line.ptr);
        } else if (stat.ran) {
            const line = std.mem.printSentinel(text, "{d:7.3} ms  {s}", .{ stat.latest_ms, stat.name }, 0) catch unreachable;
            c.ImGui_TextDisabled("%s", line.ptr);
        } else {
            const line = std.mem.printSentinel(text, "      - ms  {s}", .{stat.name}, 0) catch unreachable;
            c.ImGui_TextDisabled("%s", line.ptr);
        }
    }
}

fn drawCloudBench(panel: *Panel, gpa: std.mem.Allocator, config: *Config, loaded: *const scene.CloudBench, renderer: *const Renderer, editing: *bool, text: *[96]u8) void {
    if (!c.ImGui_CollapsingHeader("cloud bench", c.ImGuiTreeNodeFlags_DefaultOpen)) return;
    const bench = &config.cloud_bench;
    _ = c.ImGui_Checkbox("edit clouds (Tab)", editing);
    // The first of the config's clouds: the one a sky's clouds take after.
    var picked: c_int = @intFromBool(config.cloud_volumes[0].len > 0);
    if (c.ImGui_Combo("cloud", &picked, "none\x00" ++ scene.CloudBench.cloud_name ++ "\x00")) {
        config.setCloudVolume(gpa, 0, if (picked != 0) scene.CloudBench.cloud_name else "") catch std.log.scoped(.viewer).err("out of memory naming the cloud volume", .{});
    }
    if (config.cloud_volumes[0].len > 0) {
        // Taken on Enter, so that typing a seed makes its cloud alone.
        var seed = config.cloud_seeds[0];
        if (c.ImGui_InputScalarEx("cloud seed", c.ImGuiDataType_U32, &seed, null, null, "%u", c.ImGuiInputTextFlags_EnterReturnsTrue)) config.cloud_seeds[0] = seed;
    }
    switch (renderer.mode) {
        .cloud_bench => |*mode| {
            const counts = mode.sampleCounts();
            c.ImGui_TextDisabled("%s", (std.mem.printSentinel(text, "reference {d} spp, approximation {d} spp", .{ counts[0], counts[1] }, 0) catch unreachable).ptr);
            const report = &mode.laps.latest;
            const dt_s: f64 = @floatCast(@max(c.ImGui_GetIO().*.DeltaTime, 0));
            drawPassTimings(panel, report.names[0..report.count], report.milliseconds[0..report.count], dt_s, text);
        },
        else => {},
    }
    enumCombo(scene.CloudBench.View, "view", &bench.view);
    if (bench.view == .bubbles) {
        const seed_min: u32 = 0;
        const seed_max: u32 = scene.CloudBench.sky_seed_max;
        _ = c.ImGui_SliderScalarEx("bubble map seed", c.ImGuiDataType_U32, &bench.bubble_seed, &seed_min, &seed_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
    }
    enumCombo(scene.CloudBench.Upscaler, "upscaler", &bench.upscaling.upscaler);
    if (bench.upscaling.upscaler == .dlss) {
        const dlss = renderer.shared.device.dlss();
        if (dlss.available == 0) c.ImGui_TextDisabled("DLSS is off: %s", &dlss.reason);
        enumCombo(scene.CloudBench.DlssQuality, "dlss quality", &bench.upscaling.dlss_quality);
        enumCombo(scene.CloudBench.DlssPreset, "dlss preset", &bench.upscaling.dlss_preset);
    } else {
        slider("render scale", &bench.render_scale, ranges.bench_render_scale);
        _ = c.ImGui_Checkbox("jitter", &bench.jitter);
    }
    slider("motion cloud coverage", &bench.motion_cloud_coverage, ranges.bench_motion_cloud_coverage);
    _ = c.ImGui_Checkbox("sun", &bench.sun);
    _ = c.ImGui_Checkbox("sky", &bench.sky);
    slider("ground albedo", &config.ground_albedo, ranges.ground_albedo);
    if (bench.sky) {
        c.ImGui_TextDisabled("Approximation only");
        _ = c.ImGui_Checkbox("aerial perspective", &bench.aerial_perspective);
        _ = c.ImGui_Checkbox("cloud shadows on air", &bench.air_cloud_shadows);
        _ = c.ImGui_Checkbox("spatial sky light", &bench.spatial_sky_light);
    }
    slider("sun cos zenith", &config.bench_sun.cos_zenith, ranges.bench_sun_cos_zenith);
    slider("sun azimuth", &config.bench_sun.azimuth_degrees, ranges.bench_sun_azimuth_degrees);
    var extinction_index: c_int = @intCast(closestIndex(&bench_extinctions, bench.extinction));
    var extinction_text: [16]u8 = undefined;
    const extinction_label = std.mem.printSentinel(&extinction_text, "{d}", .{bench_extinctions[@intCast(extinction_index)]}, 0) catch unreachable;
    if (c.ImGui_SliderIntEx("extinction /m", &extinction_index, 0, bench_extinctions.len - 1, extinction_label.ptr, c.ImGuiSliderFlags_AlwaysClamp))
        bench.extinction = bench_extinctions[@intCast(extinction_index)];
    const bounce_limit_min: u32 = @intFromFloat(ranges.bench_bounce_limit.min);
    const bounce_limit_max: u32 = @intFromFloat(ranges.bench_bounce_limit.max);
    _ = c.ImGui_SliderScalarEx("bounces", c.ImGuiDataType_U32, &bench.bounce_limit, &bounce_limit_min, &bounce_limit_max, "%u", c.ImGuiSliderFlags_AlwaysClamp | c.ImGuiSliderFlags_Logarithmic);
    _ = c.ImGui_Checkbox("blue noise", &bench.blue_noise);
    slider("view steps", &bench.view_steps, ranges.bench_view_steps);
    _ = c.ImGui_Checkbox("view steps lengthen", &bench.view_steps_lengthen);
    slider("view depth max", &bench.view_depth_max, ranges.bench_view_depth_max);
    slider("sun depth max", &bench.sun_depth_max, ranges.bench_sun_depth_max);
    fieldSection(panel, bench, loaded, text);
    section("cirrus", bench, loaded, &cirrus_fields);
    const cumulus = bench.sky_shapes == .cumulus;
    _ = c.ImGui_Checkbox("disable all noise", &bench.disable_noise);
    section("billows", bench, loaded, &billows_fields);
    if (cumulus) {
        // A cumulus's spheres: where they stand, then how its density fills them.
        section("footprint", bench, loaded, &footprint_fields);
        section("base", bench, loaded, &base_fields);
        section("pulses", bench, loaded, &pulses_fields);
        section("domes", bench, loaded, &domes_fields);
        section("lobes", bench, loaded, &lobes_fields);
        if (bench.cumulus_shaping == .mounds)
            section("fractus", bench, loaded, &mound_fractus_fields)
        else
            section("fractus", bench, loaded, &fractus_fields);
        section("density and edges", bench, loaded, &density_edges_fields);
        section("wisps", bench, loaded, &wisps_fields);
        section("erosion", bench, loaded, &erosion_fields);
        section("advection", bench, loaded, &advection_fields);
    }
    _ = c.ImGui_Checkbox(comptime bench_labels.of("growth_capped"), &bench.growth_capped);
    if (c.ImGui_TreeNode("distant clouds")) {
        defer c.ImGui_TreePop();
        // To the corners of the sky's square.
        const far_min: f64 = 0;
        const far_max: f64 = @as(f64, @floatFromInt(bench.sky_side)) * bench.skyTileM() * std.math.sqrt1_2;
        _ = c.ImGui_SliderScalarEx(comptime bench_labels.of("sky_near_m"), c.ImGuiDataType_Double, &bench.sky_near_m, &far_min, &far_max, "%.0f", c.ImGuiSliderFlags_AlwaysClamp);
        _ = c.ImGui_SliderScalarEx(comptime bench_labels.of("sky_far_m"), c.ImGuiDataType_Double, &bench.sky_far_m, &far_min, &far_max, "%.0f", c.ImGuiSliderFlags_AlwaysClamp);
        const far_spheres_min: u32 = 1;
        const far_spheres_max: u32 = scene.CloudBench.sky_far_spheres_max;
        _ = c.ImGui_SliderScalarEx(comptime bench_labels.of("sky_far_spheres"), c.ImGuiDataType_U32, &bench.sky_far_spheres, &far_spheres_min, &far_spheres_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
    }
    enumCombo(scene.CloudBench.Light, "cloud light", &bench.light);
    enumCombo(scene.CloudBench.CascadesAbout, "cascades about", &bench.cascades_about);
    enumCombo(scene.CloudBench.BricksFill, "bricks fill", &bench.bricks_fill);
    if (bench.bricks_fill == .slabs) {
        enumCombo(scene.CloudBench.Rounds, "bricks slabs", &bench.bricks_slabs);
        const budget_min: u32 = 2048;
        const budget_max: u32 = 32768;
        _ = c.ImGui_SliderScalarEx("bricks budget / frame", c.ImGuiDataType_U32, &bench.bricks_budget, &budget_min, &budget_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
    }
    enumCombo(scene.CloudBench.Rounds, "spheres rounds", &bench.spheres_rounds);
    if (bench.light == .view_network) {
        const points_min: u32 = 1;
        const points_max: u32 = scene.CloudBench.view_network_points_max;
        _ = c.ImGui_SliderScalarEx("view network points", c.ImGuiDataType_U32, &bench.view_network_points, &points_min, &points_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
        enumCombo(scene.CloudBench.NarrowTaps, "view network narrow taps", &bench.view_network_narrow_taps);
        _ = c.ImGui_Checkbox("view network averaged over a mean free path", &bench.view_network_average);
        if (bench.view_network_average) _ = c.ImGui_Checkbox("cap view network average radius", &bench.view_network_average_cap);
    }
    if (bench.light == .light_network) {
        const cascade_min: u32 = 0;
        const cascade_max: u32 = uniforms.brick_cascades_max;
        _ = c.ImGui_SliderScalarEx("network every node from cascade", c.ImGuiDataType_U32, &bench.light_network_every_node_from, &cascade_min, &cascade_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
        enumCombo(scene.CloudBench.LightNetworkNodeReads, "network node reads", &bench.light_network_node_reads);
        if (bench.light_network_node_reads != .corner_mean) enumCombo(scene.CloudBench.LightNetworkWalkSun, "network walk sun", &bench.light_network_walk_sun);
        enumCombo(scene.CloudBench.LightNetworkFalloff, "network falloff", &bench.light_network_falloff);
    }
    if (bench.light == .sphere_light) {
        const sweeps_min: u32 = 1;
        const sweeps_max: u32 = scene.CloudBench.sphere_light_sweeps_max;
        enumCombo(scene.CloudBench.SphereLightRead, "sphere light read from", &bench.sphere_light_read);
        _ = c.ImGui_SliderScalarEx("sphere light sweeps", c.ImGuiDataType_U32, &bench.sphere_light_sweeps, &sweeps_min, &sweeps_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
        enumCombo(scene.CloudBench.SphereLightCells, "sphere light cells", &bench.sphere_light_cells);
        switch (bench.sphere_light_cells) {
            .whole => {},
            .cut => {
                slider("sphere light cell depth", &bench.sphere_light_cell_depth, ranges.bench_cell_depth);
                _ = c.ImGui_SliderScalarEx("sphere light cut sweeps", c.ImGuiDataType_U32, &bench.sphere_light_cut_sweeps, &sweeps_min, &sweeps_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
                _ = c.ImGui_Checkbox("sphere light cut skips table", &bench.sphere_light_cut_skips_table);
            },
        }
        _ = c.ImGui_Checkbox("sphere light surface floor", &bench.sphere_light_surface_floor);
        // No far sweeps leave the far light out.
        var far_light = bench.sphere_light_far_sweeps > 0;
        if (c.ImGui_Checkbox("sphere light far light", &far_light))
            bench.sphere_light_far_sweeps = if (far_light) (scene.CloudBench{}).sphere_light_far_sweeps else 0;
        if (far_light)
            _ = c.ImGui_SliderScalarEx("sphere light far sweeps", c.ImGuiDataType_U32, &bench.sphere_light_far_sweeps, &sweeps_min, &sweeps_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
    }
    if (c.ImGui_Button("reset cloud bench")) bench.* = .{};
}

/// Per metre: the slider's stops, a factor of two apart.
const bench_extinctions = [_]f64{ 0.05, 0.1, 0.2, 0.4 };

fn closestIndex(values: []const f64, value: f64) usize {
    var closest: usize = 0;
    for (values, 0..) |candidate, i| {
        if (@abs(candidate - value) < @abs(values[closest] - value)) closest = i;
    }
    return closest;
}

fn sunSliders(sun: *View.Sun) void {
    slider("sun angle", &sun.angle_degrees, ranges.sun_angle_degrees);
    slider("sun path rotation", &sun.path_rotation_degrees, ranges.sun_path_rotation_degrees);
}

/// A setting of the cloud bench that a section draws: a checkbox for a bool, a combo
/// for an enum, else a slider over `ranges`' `bench_` and its name, or `range`. A
/// `cumulus` one shows for a cumulus sky alone, and one `when` names a bool only while
/// that is set.
const Field = struct {
    name: []const u8,
    log: bool = false,
    range: ?[]const u8 = null,
    cumulus: bool = false,
    when: ?[]const u8 = null,
};

/// The cloud bench's `fields` in a section closed until opened, labelled by their names,
/// with a button that sets them as `loaded`, the preset last loaded, has them.
fn section(label: [*:0]const u8, bench: *scene.CloudBench, loaded: *const scene.CloudBench, comptime fields: []const Field) void {
    if (!c.ImGui_TreeNode(label)) return;
    defer c.ImGui_TreePop();
    _ = sectionFields(bench, loaded, fields);
}

/// A section's button and `fields`, inside its tree node; returns whether the button
/// was pressed.
fn sectionFields(bench: *scene.CloudBench, loaded: *const scene.CloudBench, comptime fields: []const Field) bool {
    const reset = c.ImGui_SmallButton("reset to preset");
    if (reset) {
        inline for (fields) |field| @field(bench, field.name) = @field(loaded, field.name);
    }
    inline for (fields) |field| {
        const shown = (!field.cumulus or bench.sky_shapes == .cumulus) and if (field.when) |name| @field(bench, name) else true;
        if (shown) {
            const label_z = comptime bench_labels.of(field.name);
            const value = &@field(bench, field.name);
            switch (@typeInfo(@TypeOf(value.*))) {
                .bool => _ = c.ImGui_Checkbox(label_z, value),
                .@"enum" => enumCombo(@TypeOf(value.*), label_z, value),
                .int => {
                    const range = @field(ranges, "bench_" ++ (field.range orelse field.name));
                    const least: u32 = @intFromFloat(range.min);
                    const most: u32 = @intFromFloat(range.max);
                    _ = c.ImGui_SliderScalarEx(label_z, c.ImGuiDataType_U32, value, &least, &most, "%u", c.ImGuiSliderFlags_AlwaysClamp);
                },
                else => {
                    const range = @field(ranges, "bench_" ++ (field.range orelse field.name));
                    if (field.log) logSlider(label_z, value, range) else slider(label_z, value, range);
                },
            }
        }
    }
    return reset;
}

/// The cloud field's section: its width in place of its tiles a side, which follow
/// from it and the clouds' spacing, so that a change of spacing changes how many
/// clouds there are and not how far they reach.
fn fieldSection(panel: *Panel, bench: *scene.CloudBench, loaded: *const scene.CloudBench, text: *[96]u8) void {
    const room: u32 = @min(bench.sky_side_room, scene.CloudBench.sky_side_max);
    // A side the panel did not set, a preset's, sets the width.
    if (sideOf(panel.field_extent_m, bench.skyTileM(), room) != bench.sky_side)
        panel.field_extent_m = @as(f64, @floatFromInt(bench.sky_side)) * bench.skyTileM();
    if (!c.ImGui_TreeNode("cloud field")) return;
    defer c.ImGui_TreePop();
    var extent_km = panel.field_extent_m / 1000;
    const extent_min: f64 = 0;
    const extent_max: f64 = @as(f64, @floatFromInt(room)) * bench.skyTileM() / 1000;
    if (c.ImGui_SliderScalarEx("field width (km)", c.ImGuiDataType_Double, &extent_km, &extent_min, &extent_max, "%.0f", c.ImGuiSliderFlags_AlwaysClamp))
        panel.field_extent_m = extent_km * 1000;
    if (sectionFields(bench, loaded, &field_fields))
        panel.field_extent_m = @as(f64, @floatFromInt(loaded.sky_side)) * bench.skyTileM();
    bench.sky_side = sideOf(panel.field_extent_m, bench.skyTileM(), room);
    c.ImGui_TextDisabled("%s", (std.mem.printSentinel(text, "{d} clouds per side, {d} at most", .{ bench.sky_side, room }, 0) catch unreachable).ptr);
}

/// The tiles a side of a field `extent_m` wide, of tiles `tile_m` wide, `room` at most.
fn sideOf(extent_m: f64, tile_m: f64, room: u32) u32 {
    return @intFromFloat(std.math.clamp(@round(extent_m / tile_m), 0, @as(f64, @floatFromInt(room))));
}

const cirrus_fields = [_]Field{
    .{ .name = "cirrus" },
    .{ .name = "cirrus_coverage" },
    .{ .name = "cirrus_density" },
    .{ .name = "cirrus_altitude_m" },
    .{ .name = "cirrus_direction_degrees" },
    .{ .name = "cirrus_stretch" },
    .{ .name = "cirrus_scale" },
    .{ .name = "cirrus_seed" },
};

const field_fields = [_]Field{
    .{ .name = "sky_seed" },
    .{ .name = "sky_wind_m_s" },
    .{ .name = "sky_wind_direction_degrees" },
    .{ .name = "sky_shear_m_s_km", .cumulus = true },
    .{ .name = "sky_shear_direction_degrees", .cumulus = true },
    .{ .name = "sky_streets", .cumulus = true },
    .{ .name = "sky_coverage" },
    .{ .name = "sky_patchiness" },
    .{ .name = "sky_patch_m", .log = true },
    .{ .name = "sky_size_min", .log = true, .range = "sky_size" },
    .{ .name = "sky_size_max", .log = true, .range = "sky_size" },
    .{ .name = "sky_size_power" },
    .{ .name = "sky_shapes" },
    .{ .name = "cumulus_shaping", .cumulus = true },
    .{ .name = "sky_cumulus_tile_m", .log = true, .cumulus = true },
    .{ .name = "sky_clusters", .cumulus = true },
    .{ .name = "sky_cold_pools", .cumulus = true },
};

const billows_fields = [_]Field{
    .{ .name = "sky_billow_cells" },
    .{ .name = "sky_billow_falloff" },
    .{ .name = "sky_billow_depth" },
    .{ .name = "sky_billow_depth_size_m", .log = true },
    .{ .name = "sky_billow_depth_falloff" },
    .{ .name = "sky_billow_detail" },
    .{ .name = "sky_billow_variety" },
    .{ .name = "sky_billow_valleys" },
    .{ .name = "sky_billow_underside" },
    .{ .name = "sky_billow_fractal" },
    .{ .name = "sky_billow_distortion" },
    .{ .name = "sky_billow_roughness" },
    .{ .name = "sky_billow_lean", .cumulus = true },
    .{ .name = "cumulus_billow_size", .cumulus = true },
};

const footprint_fields = [_]Field{
    .{ .name = "cumulus_length_most" },
    .{ .name = "cumulus_thermals_most" },
    .{ .name = "cumulus_thermal_spacing_least" },
    .{ .name = "cumulus_thermal_spacing_most" },
    .{ .name = "cumulus_thermal_chaining" },
    .{ .name = "cumulus_thermal_stretch" },
    .{ .name = "cumulus_thermal_evenness" },
};

const base_fields = [_]Field{
    .{ .name = "cumulus_base_height" },
    .{ .name = "cumulus_base_spheres" },
    .{ .name = "sky_smoothing" },
    .{ .name = "cumulus_profile_drop_m" },
    .{ .name = "cumulus_base_spread_m" },
    .{ .name = "cumulus_base_blend", .log = true },
    .{ .name = "cumulus_base_softness_m" },
};

const pulses_fields = [_]Field{
    .{ .name = "cumulus_sphere_size" },
    .{ .name = "cumulus_column_width_least" },
    .{ .name = "cumulus_turret_spread" },
    .{ .name = "cumulus_pulse_girth" },
    .{ .name = "cumulus_pulse_balls" },
    .{ .name = "cumulus_pulse_heads" },
    .{ .name = "cumulus_pulse_head" },
    .{ .name = "cumulus_pulse_taper" },
    .{ .name = "cumulus_pulse_wander" },
    .{ .name = "cumulus_pulse_rise" },
    .{ .name = "cumulus_updraft_unevenness" },
};

const domes_fields = [_]Field{
    .{ .name = "cumulus_depth" },
    .{ .name = "cumulus_layer_depth_m" },
    .{ .name = "cumulus_depth_spread" },
    .{ .name = "cumulus_dome_skew" },
    .{ .name = "cumulus_dome_peak" },
};

const lobes_fields = [_]Field{
    .{ .name = "cumulus_lobe_size" },
    .{ .name = "cumulus_lobe_spheres" },
};

const fractus_fields = [_]Field{
    .{ .name = "cumulus_fractus_most" },
    .{ .name = "cumulus_fractus_reach" },
    .{ .name = "cumulus_fractus_radius_m" },
    .{ .name = "cumulus_fractus_mixing_m", .log = true },
    .{ .name = "cumulus_fractus_core", .log = true },
    .{ .name = "cumulus_fractus_stretch" },
    .{ .name = "cumulus_fractus_lift" },
    .{ .name = "cumulus_fractus_wisps" },
    .{ .name = "cumulus_fractus_warp_m" },
    .{ .name = "cumulus_fractus_warp_period_m", .log = true },
};

const mound_fractus_fields = [_]Field{.{ .name = "cumulus_fractus_patch_chance" }} ++ fractus_fields;

const density_edges_fields = [_]Field{
    .{ .name = "cumulus_dilution_radii" },
    .{ .name = "cumulus_edge_thinning_m" },
    .{ .name = "cumulus_density_fade" },
    .{ .name = "cumulus_fringe" },
    .{ .name = "cumulus_tower_age_max" },
    .{ .name = "cumulus_tower_growing_share" },
};

const wisps_fields = [_]Field{
    .{ .name = "cumulus_wisp_depth_m" },
    .{ .name = "cumulus_wisp_height" },
    .{ .name = "cumulus_wisp_falloff", .log = true },
    .{ .name = "cumulus_wisp_period_m", .log = true },
    .{ .name = "cumulus_wisp_fine_period_m", .log = true },
    .{ .name = "cumulus_wisp_fine" },
    .{ .name = "cumulus_wisp_underside_power", .log = true },
    .{ .name = "cumulus_wisped_spheres" },
    .{ .name = "cumulus_wisped_spheres_max_amount" },
};

const erosion_fields = [_]Field{
    .{ .name = "cumulus_erosion" },
    .{ .name = "cumulus_erosion_period_m", .log = true },
    .{ .name = "cumulus_erosion_fine_period_m", .log = true, .range = "cumulus_erosion_period_m" },
    .{ .name = "cumulus_erosion_fine" },
};

const advection_fields = [_]Field{
    .{ .name = "cumulus_advection" },
    .{ .name = "cumulus_advection_m", .when = "cumulus_advection" },
    .{ .name = "cumulus_advection_eddy_size_m", .log = true, .when = "cumulus_advection" },
    .{ .name = "cumulus_advection_octaves", .when = "cumulus_advection" },
    .{ .name = "cumulus_advection_roughness", .when = "cumulus_advection" },
    .{ .name = "cumulus_advection_stretch", .log = true, .when = "cumulus_advection" },
    .{ .name = "cumulus_advection_steps", .when = "cumulus_advection" },
    .{ .name = "cumulus_advection_depth_m", .log = true, .when = "cumulus_advection" },
    .{ .name = "cumulus_advection_wind_m", .when = "cumulus_advection" },
    .{ .name = "cumulus_advection_wind_distance_m", .log = true, .when = "cumulus_advection" },
};

fn slider(label: [*:0]const u8, value: *f64, range: Range) void {
    _ = c.ImGui_SliderScalarEx(label, c.ImGuiDataType_Double, value, &range.min, &range.max, "%.3f", c.ImGuiSliderFlags_AlwaysClamp);
}

/// For values that span orders of magnitude.
fn logSlider(label: [*:0]const u8, value: *f64, range: Range) void {
    _ = c.ImGui_SliderScalarEx(label, c.ImGuiDataType_Double, value, &range.min, &range.max, "%.4g", c.ImGuiSliderFlags_AlwaysClamp | c.ImGuiSliderFlags_Logarithmic);
}

/// A combo over every tag of `T`, labelled by tag name.
fn enumCombo(comptime T: type, label: [*:0]const u8, value: *T) void {
    const names = comptime names: {
        var names: [std.enums.values(T).len][*:0]const u8 = undefined;
        for (&names, std.enums.values(T)) |*name, tag| name.* = @tagName(tag);
        break :names names;
    };
    var index: c_int = @intCast(@backingInt(value.*));
    if (c.ImGui_ComboChar(label, &index, &names, names.len)) value.* = @fromBackingInt(@as(@typeInfo(T).@"enum".tag_type, @intCast(index)));
}

const testing = std.testing;

test "defaults lie inside the slider ranges, and the ranges inside what View accepts" {
    const defaults: Config = .{};
    const values = .{
        .sun_angle_degrees = defaults.sun.angle_degrees,
        .sun_path_rotation_degrees = defaults.sun.path_rotation_degrees,
        .bench_sun_cos_zenith = defaults.bench_sun.cos_zenith,
        .bench_sun_azimuth_degrees = defaults.bench_sun.azimuth_degrees,
        .vertical_fov_degrees = defaults.camera.vertical_fov_degrees,
        .aspect_scale = defaults.camera.aspect_scale,
        .exposure = defaults.exposure,
        .ground_albedo = defaults.ground_albedo,
        .mie_scattering = defaults.mie_scattering,
        .bounce_limit = @as(f64, @floatFromInt(defaults.bounce_limit)),
        .wind_speed = defaults.water.wind_speed,
        .texture_strength = defaults.water.texture_strength,
        .texture_size = defaults.water.texture_size,
        .wind_map_influence = defaults.water.wind_map_influence,
        .glint_tail = defaults.water.glint_tail,
        .streak_length = defaults.water.streak_length,
        .texture_warp = defaults.water.texture_warp,
        .wind_roughness = defaults.water.wind_roughness,
        .cloud_rate = defaults.cloud_scattering.rate_away,
        .cloud_strength = defaults.cloud_scattering.strength,
        .cloud_relaxed_depth = defaults.cloud_scattering.relaxed_depth,
        .cloud_phase_g = defaults.cloud_scattering.phase_g,
        .cloud_profile_strength = defaults.cloud_scattering.profile_strength,
        .cloud_profile_depth = defaults.cloud_scattering.profile_depth,
        .bench_cell_depth = defaults.cloud_bench.sphere_light_cell_depth,
        .bench_sky_size = defaults.cloud_bench.sky_size_min,
        .bench_volume_base_altitude_m = defaults.cloud_bench.volumes[0].base_altitude_m,
        .bench_volume_offset_m = defaults.cloud_bench.volumes[0].x_m,
        .bench_volume_yaw_degrees = defaults.cloud_bench.volumes[0].yaw_degrees,
        .bench_volume_scale = defaults.cloud_bench.volumes[0].scale,
        .saturation = defaults.saturation,
        .contrast = defaults.contrast,
        .gamma = defaults.gamma,
    };
    inline for (comptime std.meta.declarations(ranges)) |name| {
        const range: Range = @field(ranges, name);
        // Most bench ranges share their suffix with the config field.
        const value: f64 = if (@hasField(@TypeOf(values), name)) @field(values, name) else blk: {
            const v = @field(defaults.cloud_bench, name["bench_".len..]);
            break :blk switch (@typeInfo(@TypeOf(v))) {
                .int => @floatFromInt(v),
                .float => v,
                else => unreachable,
            };
        };
        try testing.expect(range.min < range.max);
        try testing.expect(value >= range.min and value <= range.max);
    }
    try testing.expect(defaults.cloud_bench.sky_size_max <= ranges.bench_sky_size.max);
    try testing.expect(ranges.vertical_fov_degrees.max <= View.vertical_fov_degrees_max);
    try testing.expect(ranges.aspect_scale.min > 0);
    try testing.expect(std.mem.indexOfScalar(f64, &bench_extinctions, defaults.cloud_bench.extinction) != null);
}

test "readout converts the frame rate to frame time and pixel samples" {
    const readout: Readout = .init(50, .{ 1920, 1080 }, 7);
    try testing.expectEqual(7, readout.sample_count);
    try testing.expectApproxEqAbs(20, readout.frame_ms, 1e-12);
    try testing.expectApproxEqAbs(50 * 1920 * 1080, readout.samples_per_second, 1e-6);
}

test "labels join into one NUL-separated list" {
    const labels = try joinLabels(testing.allocator, &.{ "Neutral", "FP2900ZG" });
    defer testing.allocator.free(labels);
    try testing.expectEqualStrings("Neutral\x00FP2900ZG\x00", labels);
}
