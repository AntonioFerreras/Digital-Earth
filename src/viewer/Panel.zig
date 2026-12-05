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

const Panel = @This();

/// Camera response names separated and terminated by NUL, as `ImGui_Combo` takes them.
camera_response_names: [:0]u8,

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
    pub const bench_view_depth_max: Range = .{ .min = 2, .max = 16 };
    pub const bench_sun_depth_max: Range = .{ .min = 2, .max = 16 };
    pub const bench_cell_depth: Range = .{ .min = 1.5, .max = 10 };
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
    pub const bench_cumulus_body_height: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_column_width_least: Range = .{ .min = 0.2, .max = 1 };
    pub const bench_cumulus_turret_width: Range = .{ .min = 0.1, .max = 1 };
    pub const bench_cumulus_turret_reach_power: Range = .{ .min = 0.25, .max = 8 };
    pub const bench_cumulus_turret_widening: Range = .{ .min = 0, .max = 0.25 };
    pub const bench_cumulus_turret_height_most: Range = .{ .min = 0.5, .max = 4 };
    pub const bench_cumulus_turret_spread: Range = .{ .min = 0, .max = 0.45 };
    pub const bench_cumulus_pulse_size: Range = .{ .min = 0.2, .max = 1 };
    pub const bench_cumulus_pulse_heads: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_pulse_girth: Range = .{ .min = 0.1, .max = 0.5 };
    pub const bench_cumulus_pulse_rise: Range = .{ .min = 0.3, .max = 1.2 };
    pub const bench_cumulus_pulse_balls: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_pulse_head: Range = .{ .min = 0, .max = 1.5 };
    pub const bench_cumulus_pulse_taper: Range = .{ .min = 0, .max = 0.85 };
    pub const bench_cumulus_pulse_wander: Range = .{ .min = 0, .max = 0.9 };
    pub const bench_cumulus_pulse_lean: Range = .{ .min = 0, .max = 0.6 };
    pub const bench_cumulus_lobe_size: Range = .{ .min = 0.25, .max = 0.75 };
    pub const bench_cumulus_base_spheres: Range = .{ .min = 0.1, .max = 0.8 };
    pub const bench_cumulus_lobe_spheres: Range = .{ .min = 0, .max = 0.8 };
    pub const bench_cumulus_side_turrets: Range = .{ .min = 0, .max = 4 };
    pub const bench_cumulus_side_turret_width: Range = .{ .min = 0.1, .max = 0.6 };
    pub const bench_cumulus_side_turret_reach: Range = .{ .min = 0, .max = 0.9 };
    pub const bench_cumulus_depth: Range = .{ .min = 0.25, .max = 1.5 };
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
    pub const bench_cumulus_fractus_most: Range = .{ .min = 0, .max = 16 };
    pub const bench_cumulus_fractus_reach: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_fractus_radius_m: Range = .{ .min = 20, .max = 200 };
    pub const bench_cumulus_fractus_mixing_m: Range = .{ .min = 2, .max = 500 };
    pub const bench_cumulus_fractus_core: Range = .{ .min = 1, .max = 64 };
    pub const bench_cumulus_fractus_stretch: Range = .{ .min = 0.5, .max = 2.5 };
    pub const bench_cumulus_fractus_lift: Range = .{ .min = 0, .max = 1 };
    pub const bench_cumulus_fractus_wisps: Range = .{ .min = 0.5, .max = 2 };
    pub const bench_sky_cumulus_tile_m: Range = .{ .min = 1500, .max = 8000 };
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
    pub const bench_cumulus_wisp_height: Range = .{ .min = 0, .max = 2 };
    pub const bench_cumulus_wisp_falloff: Range = .{ .min = 0.25, .max = 4 };
    pub const bench_cumulus_wisp_period_m: Range = .{ .min = 500, .max = 2000 };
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
    pub const bench_volume_base_altitude_m: Range = .{ .min = 0, .max = 14000 };
    pub const bench_volume_offset_m: Range = .{ .min = -20000, .max = 20000 };
    pub const bench_volume_yaw_degrees: Range = .{ .min = -180, .max = 180 };
    pub const bench_volume_scale: Range = .{ .min = 0.25, .max = 4 };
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

/// `config.camera_response` must name a loaded camera response; `gpa` owns it and the
/// config's cloud volumes' names. The network picker edits its list's `selected`, the
/// preset picker and save field `presets`, and the cloud bench's checkbox `editing`.
pub fn draw(panel: Panel, gpa: std.mem.Allocator, config: *Config, networks: *InputList, presets: *PresetList, renderer: *const Renderer, editing: *bool) Actions {
    var actions: Actions = .{};
    c.ImGui_SetNextWindowPos(.{ .x = 24, .y = 24 }, c.ImGuiCond_FirstUseEver);
    defer c.ImGui_End();
    if (!c.ImGui_Begin("Digital Earth", null, c.ImGuiWindowFlags_AlwaysAutoResize)) return actions;

    const readout: Readout = .init(c.ImGui_GetIO().*.Framerate, renderer.size(), renderer.sampleCount());
    var text: [96]u8 = undefined;
    c.ImGui_TextUnformatted(std.mem.printSentinel(&text, "{d} spp   {d:.2} ms/frame   {d:.1} Msamples/s", .{
        readout.sample_count, readout.frame_ms, readout.samples_per_second / 1e6,
    }, 0) catch unreachable);

    if (c.ImGui_CollapsingHeader("render", c.ImGuiTreeNodeFlags_DefaultOpen)) {
        enumCombo(Renderer.ModeKind, "mode", &config.mode);
    }
    // The cloud bench has a world of its own, which uses none of the Earth's settings.
    if (config.mode == .cloud_bench) {
        drawCloudBench(gpa, config, renderer, editing, &text);
    } else {
        drawEarth(config, networks, renderer, &text, &actions);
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

fn drawCloudBench(gpa: std.mem.Allocator, config: *Config, renderer: *const Renderer, editing: *bool, text: *[96]u8) void {
    if (!c.ImGui_CollapsingHeader("cloud bench", c.ImGuiTreeNodeFlags_DefaultOpen)) return;
    const bench = &config.cloud_bench;
    _ = c.ImGui_Checkbox("edit clouds (Tab)", editing);
    for (&bench.volumes, 0..) |*placement, slot| {
        // Each slot's widgets need an identity of their own.
        c.ImGui_PushIDInt(@intCast(slot));
        defer c.ImGui_PopID();
        var label: [32]u8 = undefined;
        const picker = std.mem.printSentinel(&label, "volume {d}", .{slot}, 0) catch unreachable;
        var picked: c_int = @intFromBool(config.cloud_volumes[slot].len > 0);
        if (c.ImGui_Combo(picker.ptr, &picked, "none\x00" ++ scene.CloudBench.cloud_name ++ "\x00")) {
            config.setCloudVolume(gpa, @intCast(slot), if (picked != 0) scene.CloudBench.cloud_name else "") catch std.log.scoped(.viewer).err("out of memory naming the cloud volume {d}", .{slot});
        }
        if (config.cloud_volumes[slot].len == 0) continue;
        // Taken on Enter, so that typing a seed makes its cloud alone.
        var seed = config.cloud_seeds[slot];
        if (c.ImGui_InputScalarEx("seed", c.ImGuiDataType_U32, &seed, null, null, "%u", c.ImGuiInputTextFlags_EnterReturnsTrue)) config.cloud_seeds[slot] = seed;
        _ = c.ImGui_Checkbox("billowy noise", &config.cloud_billows[slot]);
        // Taken on Enter, as the seed is.
        var gap = config.cloud_gap;
        if (c.ImGui_InputScalarEx("gap, 100 m (every cloud's)", c.ImGuiDataType_Float, &gap, null, null, "%.2f", c.ImGuiInputTextFlags_EnterReturnsTrue)) config.cloud_gap = @max(gap, 0);
        slider("base altitude m", &placement.base_altitude_m, ranges.bench_volume_base_altitude_m);
        slider("x m", &placement.x_m, ranges.bench_volume_offset_m);
        slider("z m", &placement.z_m, ranges.bench_volume_offset_m);
        slider("yaw degrees", &placement.yaw_degrees, ranges.bench_volume_yaw_degrees);
        slider("scale", &placement.scale, ranges.bench_volume_scale);
    }
    switch (renderer.mode) {
        .cloud_bench => |*mode| {
            const counts = mode.sampleCounts();
            c.ImGui_TextDisabled("%s", (std.mem.printSentinel(text, "reference {d} spp, approximation {d} spp", .{ counts[0], counts[1] }, 0) catch unreachable).ptr);
            const report = &mode.laps.latest;
            for (report.names[0..report.count], report.milliseconds[0..report.count]) |name, elapsed| {
                c.ImGui_TextDisabled("%s", (std.mem.printSentinel(text, "{d:7.3} ms  {s}", .{ elapsed, name }, 0) catch unreachable).ptr);
            }
        },
        else => {},
    }
    enumCombo(scene.CloudBench.View, "view", &bench.view);
    _ = c.ImGui_Checkbox("sun", &bench.sun);
    _ = c.ImGui_Checkbox("sky", &bench.sky);
    if (bench.sky) {
        _ = c.ImGui_Checkbox("aerial perspective", &bench.aerial_perspective);
        _ = c.ImGui_Checkbox("cloud shadows on air", &bench.air_cloud_shadows);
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
    const side_min: u32 = 0;
    const side_max: u32 = scene.CloudBench.sky_side_max;
    _ = c.ImGui_SliderScalarEx("sky clouds a side", c.ImGuiDataType_U32, &bench.sky_side, &side_min, &side_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
    const wind_min: f64 = 0;
    const wind_max: f64 = scene.CloudBench.sky_wind_max_m_s;
    _ = c.ImGui_SliderScalarEx("sky wind m/s", c.ImGuiDataType_Double, &bench.sky_wind_m_s, &wind_min, &wind_max, "%.1f", c.ImGuiSliderFlags_AlwaysClamp);
    const seed_min: u32 = 0;
    const seed_max: u32 = scene.CloudBench.sky_seed_max;
    _ = c.ImGui_SliderScalarEx("sky seed", c.ImGuiDataType_U32, &bench.sky_seed, &seed_min, &seed_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
    slider("sky coverage", &bench.sky_coverage, ranges.bench_sky_coverage);
    slider("sky patchiness", &bench.sky_patchiness, ranges.bench_sky_patchiness);
    logSlider("sky patch m", &bench.sky_patch_m, ranges.bench_sky_patch_m);
    logSlider("sky size least", &bench.sky_size_min, ranges.bench_sky_size);
    logSlider("sky size most", &bench.sky_size_max, ranges.bench_sky_size);
    slider("sky size power", &bench.sky_size_power, ranges.bench_sky_size_power);
    enumCombo(scene.CloudBench.SkyShapes, "sky shapes", &bench.sky_shapes);
    slider("sky billow cells", &bench.sky_billow_cells, ranges.bench_sky_billow_cells);
    slider("sky billow falloff", &bench.sky_billow_falloff, ranges.bench_sky_billow_falloff);
    slider("sky billow depth", &bench.sky_billow_depth, ranges.bench_sky_billow_depth);
    logSlider("sky billow depth size m", &bench.sky_billow_depth_size_m, ranges.bench_sky_billow_depth_size_m);
    slider("sky billow depth falloff", &bench.sky_billow_depth_falloff, ranges.bench_sky_billow_depth_falloff);
    slider("sky billow detail", &bench.sky_billow_detail, ranges.bench_sky_billow_detail);
    slider("sky billow variety", &bench.sky_billow_variety, ranges.bench_sky_billow_variety);
    slider("sky billow valleys", &bench.sky_billow_valleys, ranges.bench_sky_billow_valleys);
    slider("sky billow underside", &bench.sky_billow_underside, ranges.bench_sky_billow_underside);
    _ = c.ImGui_Checkbox("sky billow fractal", &bench.sky_billow_fractal);
    slider("sky billow distortion", &bench.sky_billow_distortion, ranges.bench_sky_billow_distortion);
    slider("sky billow roughness", &bench.sky_billow_roughness, ranges.bench_sky_billow_roughness);
    if (bench.sky_shapes == .cumulus) {
        logSlider("sky cumulus tile m", &bench.sky_cumulus_tile_m, ranges.bench_sky_cumulus_tile_m);
        slider("sky smoothing", &bench.sky_smoothing, ranges.bench_sky_smoothing);
        slider("sky billow lean", &bench.sky_billow_lean, ranges.bench_sky_billow_lean);
        slider("cumulus base height", &bench.cumulus_base_height, ranges.bench_cumulus_base_height);
        slider("cumulus body height", &bench.cumulus_body_height, ranges.bench_cumulus_body_height);
        slider("cumulus column width least", &bench.cumulus_column_width_least, ranges.bench_cumulus_column_width_least);
        slider("cumulus turret width", &bench.cumulus_turret_width, ranges.bench_cumulus_turret_width);
        logSlider("cumulus turret reach power", &bench.cumulus_turret_reach_power, ranges.bench_cumulus_turret_reach_power);
        slider("cumulus turret widening", &bench.cumulus_turret_widening, ranges.bench_cumulus_turret_widening);
        slider("cumulus turret height most", &bench.cumulus_turret_height_most, ranges.bench_cumulus_turret_height_most);
        slider("cumulus turret spread", &bench.cumulus_turret_spread, ranges.bench_cumulus_turret_spread);
        slider("cumulus pulse size", &bench.cumulus_pulse_size, ranges.bench_cumulus_pulse_size);
        slider("cumulus pulse girth", &bench.cumulus_pulse_girth, ranges.bench_cumulus_pulse_girth);
        slider("cumulus pulse balls", &bench.cumulus_pulse_balls, ranges.bench_cumulus_pulse_balls);
        slider("cumulus pulse heads", &bench.cumulus_pulse_heads, ranges.bench_cumulus_pulse_heads);
        slider("cumulus pulse head", &bench.cumulus_pulse_head, ranges.bench_cumulus_pulse_head);
        slider("cumulus pulse taper", &bench.cumulus_pulse_taper, ranges.bench_cumulus_pulse_taper);
        slider("cumulus pulse wander", &bench.cumulus_pulse_wander, ranges.bench_cumulus_pulse_wander);
        slider("cumulus pulse rise", &bench.cumulus_pulse_rise, ranges.bench_cumulus_pulse_rise);
        slider("cumulus pulse lean", &bench.cumulus_pulse_lean, ranges.bench_cumulus_pulse_lean);
        slider("cumulus lobe size", &bench.cumulus_lobe_size, ranges.bench_cumulus_lobe_size);
        slider("cumulus base spheres", &bench.cumulus_base_spheres, ranges.bench_cumulus_base_spheres);
        slider("cumulus lobe spheres", &bench.cumulus_lobe_spheres, ranges.bench_cumulus_lobe_spheres);
        slider("cumulus depth", &bench.cumulus_depth, ranges.bench_cumulus_depth);
        slider("cumulus length most", &bench.cumulus_length_most, ranges.bench_cumulus_length_most);
        slider("cumulus depth spread", &bench.cumulus_depth_spread, ranges.bench_cumulus_depth_spread);
        slider("cumulus thermals most", &bench.cumulus_thermals_most, ranges.bench_cumulus_thermals_most);
        slider("cumulus thermal spacing least", &bench.cumulus_thermal_spacing_least, ranges.bench_cumulus_thermal_spacing_least);
        slider("cumulus thermal spacing most", &bench.cumulus_thermal_spacing_most, ranges.bench_cumulus_thermal_spacing_most);
        slider("cumulus thermal chaining", &bench.cumulus_thermal_chaining, ranges.bench_cumulus_thermal_chaining);
        slider("cumulus thermal stretch", &bench.cumulus_thermal_stretch, ranges.bench_cumulus_thermal_stretch);
        slider("cumulus thermal evenness", &bench.cumulus_thermal_evenness, ranges.bench_cumulus_thermal_evenness);
        slider("cumulus updraft unevenness", &bench.cumulus_updraft_unevenness, ranges.bench_cumulus_updraft_unevenness);
        slider("cumulus dome skew", &bench.cumulus_dome_skew, ranges.bench_cumulus_dome_skew);
        slider("cumulus dome peak", &bench.cumulus_dome_peak, ranges.bench_cumulus_dome_peak);
        slider("cumulus fractus most", &bench.cumulus_fractus_most, ranges.bench_cumulus_fractus_most);
        slider("cumulus fractus reach", &bench.cumulus_fractus_reach, ranges.bench_cumulus_fractus_reach);
        slider("cumulus fractus radius m", &bench.cumulus_fractus_radius_m, ranges.bench_cumulus_fractus_radius_m);
        logSlider("cumulus fractus mixing m", &bench.cumulus_fractus_mixing_m, ranges.bench_cumulus_fractus_mixing_m);
        logSlider("cumulus fractus core", &bench.cumulus_fractus_core, ranges.bench_cumulus_fractus_core);
        slider("cumulus fractus stretch", &bench.cumulus_fractus_stretch, ranges.bench_cumulus_fractus_stretch);
        slider("cumulus fractus lift", &bench.cumulus_fractus_lift, ranges.bench_cumulus_fractus_lift);
        slider("cumulus fractus wisps", &bench.cumulus_fractus_wisps, ranges.bench_cumulus_fractus_wisps);
        slider("cumulus billow size", &bench.cumulus_billow_size, ranges.bench_cumulus_billow_size);
        slider("cumulus dilution radii", &bench.cumulus_dilution_radii, ranges.bench_cumulus_dilution_radii);
        slider("cumulus side turrets", &bench.cumulus_side_turrets, ranges.bench_cumulus_side_turrets);
        slider("cumulus side turret width", &bench.cumulus_side_turret_width, ranges.bench_cumulus_side_turret_width);
        slider("cumulus side turret reach", &bench.cumulus_side_turret_reach, ranges.bench_cumulus_side_turret_reach);
        slider("cumulus profile drop m", &bench.cumulus_profile_drop_m, ranges.bench_cumulus_profile_drop_m);
        slider("cumulus base spread m", &bench.cumulus_base_spread_m, ranges.bench_cumulus_base_spread_m);
        logSlider("cumulus base blend", &bench.cumulus_base_blend, ranges.bench_cumulus_base_blend);
        slider("cumulus base softness m", &bench.cumulus_base_softness_m, ranges.bench_cumulus_base_softness_m);
        slider("cumulus edge thinning m", &bench.cumulus_edge_thinning_m, ranges.bench_cumulus_edge_thinning_m);
        enumCombo(scene.CloudBench.CumulusDensityFade, "cumulus density fade", &bench.cumulus_density_fade);
        enumCombo(scene.CloudBench.CumulusFringe, "cumulus fringe", &bench.cumulus_fringe);
        slider("cumulus tower age max", &bench.cumulus_tower_age_max, ranges.bench_cumulus_tower_age_max);
        slider("cumulus tower growing share", &bench.cumulus_tower_growing_share, ranges.bench_cumulus_tower_growing_share);
        slider("cumulus wisp depth m", &bench.cumulus_wisp_depth_m, ranges.bench_cumulus_wisp_depth_m);
        slider("cumulus wisp height", &bench.cumulus_wisp_height, ranges.bench_cumulus_wisp_height);
        logSlider("cumulus wisp falloff", &bench.cumulus_wisp_falloff, ranges.bench_cumulus_wisp_falloff);
        logSlider("cumulus wisp period m", &bench.cumulus_wisp_period_m, ranges.bench_cumulus_wisp_period_m);
        logSlider("cumulus wisp underside power", &bench.cumulus_wisp_underside_power, ranges.bench_cumulus_wisp_underside_power);
        slider("cumulus erosion", &bench.cumulus_erosion, ranges.bench_cumulus_erosion);
        logSlider("cumulus erosion period m", &bench.cumulus_erosion_period_m, ranges.bench_cumulus_erosion_period_m);
        logSlider("cumulus erosion fine period m", &bench.cumulus_erosion_fine_period_m, ranges.bench_cumulus_erosion_period_m);
        slider("cumulus erosion fine", &bench.cumulus_erosion_fine, ranges.bench_cumulus_erosion_fine);
        _ = c.ImGui_Checkbox("cumulus advection", &bench.cumulus_advection);
        slider("cumulus advection m", &bench.cumulus_advection_m, ranges.bench_cumulus_advection_m);
        logSlider("cumulus advection eddy size m", &bench.cumulus_advection_eddy_size_m, ranges.bench_cumulus_advection_eddy_size_m);
        slider("cumulus advection octaves", &bench.cumulus_advection_octaves, ranges.bench_cumulus_advection_octaves);
        slider("cumulus advection roughness", &bench.cumulus_advection_roughness, ranges.bench_cumulus_advection_roughness);
        logSlider("cumulus advection stretch", &bench.cumulus_advection_stretch, ranges.bench_cumulus_advection_stretch);
        slider("cumulus advection steps", &bench.cumulus_advection_steps, ranges.bench_cumulus_advection_steps);
        logSlider("cumulus advection depth m", &bench.cumulus_advection_depth_m, ranges.bench_cumulus_advection_depth_m);
        slider("cumulus advection wind m", &bench.cumulus_advection_wind_m, ranges.bench_cumulus_advection_wind_m);
        logSlider("cumulus advection wind distance m", &bench.cumulus_advection_wind_distance_m, ranges.bench_cumulus_advection_wind_distance_m);
    }
    _ = c.ImGui_Checkbox("cap sphere growth", &bench.growth_capped);
    // To the corners of the sky's square.
    const far_min: f64 = 0;
    const far_max: f64 = @as(f64, @floatFromInt(bench.sky_side)) * bench.skyTileM() * std.math.sqrt1_2;
    _ = c.ImGui_SliderScalarEx("sky near to m", c.ImGuiDataType_Double, &bench.sky_near_m, &far_min, &far_max, "%.0f", c.ImGuiSliderFlags_AlwaysClamp);
    _ = c.ImGui_SliderScalarEx("sky far from m", c.ImGuiDataType_Double, &bench.sky_far_m, &far_min, &far_max, "%.0f", c.ImGuiSliderFlags_AlwaysClamp);
    const far_spheres_min: u32 = 1;
    const far_spheres_max: u32 = scene.CloudBench.sky_far_spheres_max;
    _ = c.ImGui_SliderScalarEx("sky far spheres", c.ImGuiDataType_U32, &bench.sky_far_spheres, &far_spheres_min, &far_spheres_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
    {
        const billows_min: u32 = 0;
        const billows_max: u32 = uniforms.billow_scales;
        _ = c.ImGui_SliderScalarEx("billows off screen", c.ImGuiDataType_U32, &bench.off_screen_billows, &billows_min, &billows_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
    }
    enumCombo(scene.CloudBench.Light, "cloud light", &bench.light);
    enumCombo(scene.CloudBench.CascadesAbout, "cascades about", &bench.cascades_about);
    enumCombo(scene.CloudBench.BricksFill, "bricks fill", &bench.bricks_fill);
    if (bench.bricks_fill == .slabs) enumCombo(scene.CloudBench.BricksSlabs, "bricks slabs", &bench.bricks_slabs);
    if (bench.light != .octaves) enumCombo(scene.CloudBench.SunDepthRead, "sun depth read from", &bench.sun_depth_read);
    if (bench.light == .view_network) {
        const points_min: u32 = 1;
        const points_max: u32 = scene.CloudBench.view_network_points_max;
        _ = c.ImGui_SliderScalarEx("view network points", c.ImGuiDataType_U32, &bench.view_network_points, &points_min, &points_max, "%u", c.ImGuiSliderFlags_AlwaysClamp);
        enumCombo(scene.CloudBench.NarrowSun, "view network narrow sun", &bench.view_network_narrow_sun);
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
        .bench_bounce_limit = @as(f64, @floatFromInt(defaults.cloud_bench.bounce_limit)),
        .bench_view_steps = defaults.cloud_bench.view_steps,
        .bench_view_depth_max = defaults.cloud_bench.view_depth_max,
        .bench_sun_depth_max = defaults.cloud_bench.sun_depth_max,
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
        const value: f64 = @field(values, name);
        try testing.expect(range.min < range.max);
        try testing.expect(value >= range.min and value <= range.max);
    }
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
