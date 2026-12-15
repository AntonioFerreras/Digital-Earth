//! The interactive viewer: owns the window, the device, the surface, the UI, and the
//! renderer, and runs the frame loop until the window closes. The loop only records and
//! submits GPU work; it never waits on or reads back from the GPU.

const std = @import("std");
const Io = std.Io;
const c = @import("c");
const gpu = @import("../gpu.zig");
const DataRoot = @import("../assets/DataRoot.zig");
const Network = @import("../assets/Network.zig");
const Image = @import("../assets/Image.zig");
const Luts = @import("../assets/Luts.zig");
const GpuEarthMaps = @import("../render/GpuEarthMaps.zig");
const TilePool = @import("../render/TilePool.zig");
const Renderer = @import("../render/Renderer.zig");
const Post = @import("../render/Post.zig");
const scene = @import("../render/scene.zig");
const View = @import("../render/View.zig");
const Window = @import("../platform/Window.zig");
const Config = @import("Config.zig");
const Camera = @import("Camera.zig");
const Controls = @import("Controls.zig");
const CloudEditor = @import("CloudEditor.zig");
const Panel = @import("Panel.zig");
const InputList = @import("InputList.zig");
const PresetList = @import("PresetList.zig");
const SettingToast = @import("SettingToast.zig");

const Viewer = @This();

io: Io,
gpa: std.mem.Allocator,
window: Window,
device: gpu.Device,
surface: gpu.Surface,
/// What the surface was last configured with, so that the config's change takes.
vsync: bool,
renderer: Renderer,
panel: Panel,
toast: SettingToast = .{},
config: Config,
/// The cloud bench as the config was last loaded, which the panel's sections reset to.
loaded_bench: scene.CloudBench,
networks: InputList,
presets: PresetList,
controls: Controls,
editor: CloudEditor,
/// The sun as rendered, easing towards the config's: its direction, and its elevation
/// and azimuth at the camera with their velocities, radians and radians per second. The
/// azimuths are unwrapped: the goal follows the config's the shorter way each frame, and
/// stays within `azimuth_lead_max` ahead, so that the eased one never turns back however
/// fast it is dragged, nor runs on for turns after.
sun_shown: View.Vec3,
sun_elevation: f64,
sun_azimuth: f64,
sun_azimuth_goal: f64,
sun_velocities: [2]f64,
/// The camera's eased thrust (forward, left, up) and two-stage smoothed mouse look.
thrust_shown: [3]f64,
look_pending: [2]f64,
look_filtered: [2]f64,
/// Filtered frame delta (seconds) for jitter-free camera integration and easing.
dt_smooth: f64,
/// Bounds CPU/GPU frames in flight to 2 for consistent frame pacing and low latency.
frame_fence: gpu.Fence,
frame_submitted: u64,
/// The camera's vertical FOV wheel-zoom goal and the value shown last frame, so manual
/// slider edits or config loads override the goal immediately.
fov_goal: f64,
fov_shown: f64,
/// The axis a sun drag has locked to, 0 azimuth and 1 elevation, and the travel before
/// it has, until the button comes up.
sun_drag_axis: ?u1,
sun_drag_pending: [2]f64,
/// Borrowed; outlives the viewer.
data_root: DataRoot,

const log = std.log.scoped(.viewer);
const volume_count = scene.CloudBench.volume_count;

pub const Options = struct {
    backend: gpu.Device.Backend,
    validation: bool,
    shader_search_paths: []const [*:0]const u8,
    shader_cache_path: ?[*:0]const u8 = null,
    data_root: DataRoot,
    /// Copied; the caller keeps ownership.
    config: Config,
    /// Without it only the presets that need no Earth maps run. Must outlive the viewer.
    earth_map_cache: ?GpuEarthMaps.Cache,
    /// The neural mode's first network; the path is copied.
    network: ?Renderer.InputFile,
    /// The bruneton mode's table; the path is copied.
    lut4d: ?Renderer.InputFile,
    /// Must outlive the viewer.
    tile_files: ?*const TilePool.Files,
};

pub const Error = Window.Error || gpu.Error || Luts.LoadError || Renderer.InitError ||
    error{UnknownCameraResponse};

const window_size_default = [2]u32{ 1920, 1080 };
/// The cloud bench's clouds span a few kilometres, seen from about as high, and its
/// camera flies as if at least this high, past the slowdown near the surface.
const cloud_bench_speed_scale = 0.16;
const cloud_bench_speed_altitude_min_m = 3500;
/// The eased sun moves its elevation and azimuth at the camera apart: each speeds up at
/// `sun_acceleration` to `sun_speed` and brakes at the same rate to stop on the config's,
/// so that rising and setting cross each height alike. The elevation moves
/// `low_sun_slowdown` times as slowly at or below `low_sun_cos_zenith`, where the light
/// changes fastest, blending by a smoothstep up to `high_sun_cos_zenith`.
const sun_speed = std.math.degreesToRadians(90.0);
const sun_acceleration = std.math.degreesToRadians(360.0);
/// Azimuth moves take a third of the time: three times the speed, and nine times the
/// acceleration, so that speeding up and braking shrink alike.
const azimuth_speed = 3 * sun_speed;
const azimuth_acceleration = 9 * sun_acceleration;
const low_sun_slowdown = 2.0;
const low_sun_cos_zenith = 0.1;
const sun_drag_range_px = 600.0;
/// The azimuth's whole turn takes twice the travel of the elevation's quarter turn.
const sun_drag_azimuth_px = 2 * sun_drag_range_px;
/// Travel before a sun drag locks to the axis it went further along.
const sun_drag_lock_px = 6.0;
const azimuth_lead_max = 0.9 * std.math.pi;
/// Time constants of the camera's eased thrust and look, and the thrust below which it
/// stops, so that accumulation resumes.
const move_smoothing_s = 0.15;
const look_smoothing_s = 0.05;
const fov_smoothing_s = 0.12;
const fov_zoom_factor = 1.12;
const motion_settled = 1e-3;
const high_sun_cos_zenith = 0.2;
/// Bounds the camera step after a stall (window drag, breakpoint).
const frame_seconds_max = 0.5;

/// Whether DLSS started, and if so the render size of each quality at `display`.
fn logDlss(device: gpu.Device, display: [2]u32) void {
    const dlss = device.dlss();
    if (dlss.available == 0) return log.info("DLSS: unavailable, {s}", .{std.mem.sliceTo(&dlss.reason, 0)});
    log.info("DLSS: available at {d}x{d}", .{ display[0], display[1] });
    for (std.enums.values(gpu.Device.DlssQuality)) |quality| {
        const size = device.dlssRenderSize(quality, display) catch |err| {
            log.info("  {t}: {t}", .{ quality, err });
            continue;
        };
        log.info("  {t}: renders {d}x{d}", .{ quality, size[0], size[1] });
    }
}

pub fn init(gpa: std.mem.Allocator, io: Io, options: Options) Error!Viewer {
    // The device comes first so a machine without a usable GPU fails before a window opens.
    const device: gpu.Device = try .init(.{
        .backend = options.backend,
        .validation = options.validation,
        .shader_search_paths = options.shader_search_paths,
        .shader_cache_path = options.shader_cache_path,
        .dlss = true,
    });
    errdefer device.deinit();
    const info = device.info();
    log.info("adapter: {s}", .{std.mem.sliceTo(&info.adapter_name, 0)});
    const window: Window = try .init("Digital Earth", window_size_default);
    errdefer window.deinit();

    const surface: gpu.Surface = try .init(device, try window.nativeHandle());
    errdefer surface.deinit();
    const frame_fence: gpu.Fence = try .init(device);
    errdefer frame_fence.deinit();
    try surface.configure(window.pixelSize(), options.config.vsync);
    logDlss(device, window.pixelSize());
    try gpu.check(c.en_ui_init(device.handle, surface.handle, window.sdl_window), "en_ui_init");
    errdefer c.en_ui_shutdown();

    var config = try options.config.clone(gpa);
    errdefer config.deinit(gpa);
    if (options.earth_map_cache == null) config.preset = .symmetric;
    var lut_dir = try options.data_root.openSubdir(io, .lut, .{});
    defer lut_dir.close(io);
    var luts: Luts = try .load(gpa, io, lut_dir);
    defer luts.deinit(gpa);
    var panel: Panel = .{ .camera_response_names = try Panel.joinLabels(gpa, luts.crf_names) };
    errdefer panel.deinit(gpa);
    var networks: InputList = try .init(gpa, io, options.data_root, Network.directory_path, Network.file_extension, options.network);
    errdefer networks.deinit(gpa);
    var cloud_volumes: Renderer.CloudVolumes = undefined;
    for (&cloud_volumes, 0..) |*volume, slot| volume.* = config.cloudSource(slot);
    var presets: PresetList = try .init(gpa, io, options.data_root);
    errdefer presets.deinit(gpa);
    var renderer_options: Renderer.Options = .{
        .size = window.pixelSize(),
        .mode = config.mode,
        .preset = config.preset,
        .clouds = config.clouds,
        .water = config.water,
        .cloud_scattering = config.cloud_scattering,
        .cloud_bench = config.cloud_bench,
        .clouds_only = config.clouds_only,
        .ground_albedo = config.ground_albedo,
        .mie_scattering = config.mie_scattering,
        .cloud_shadow_map = config.cloud_shadow_map,
        .bounce_limit = config.bounce_limit,
        .tile_files = options.tile_files,
        .tiles = config.tiles,
        .texture_quality = config.texture_quality,
        .earth_map_cache = options.earth_map_cache,
        .network = options.network,
        .lut4d = options.lut4d,
        .cloud_volumes = cloud_volumes,
    };
    // A mode whose input is missing or broken must not keep the viewer from starting.
    var renderer: Renderer = Renderer.init(gpa, device, &luts, renderer_options) catch |err| fallback: {
        log.err("starting in the {t} mode failed: {t}; starting in debug", .{ config.mode, err });
        config.mode = .debug;
        renderer_options.mode = .debug;
        break :fallback try .init(gpa, device, &luts, renderer_options);
    };
    errdefer renderer.deinit();
    // The panel relies on the config naming a loaded camera response.
    _ = try renderer.shared.luts.cameraResponseIndex(config.camera_response);
    const sun_at_camera = config.camera.horizon().elevationAzimuth(config.sunDirection());
    return .{
        .io = io,
        .gpa = gpa,
        .window = window,
        .device = device,
        .surface = surface,
        .vsync = options.config.vsync,
        .renderer = renderer,
        .panel = panel,
        .config = config,
        .loaded_bench = config.cloud_bench,
        .networks = networks,
        .presets = presets,
        .controls = .{},
        .editor = .{},
        .sun_shown = config.sunDirection(),
        .sun_elevation = sun_at_camera[0],
        .sun_azimuth = sun_at_camera[1],
        .sun_azimuth_goal = sun_at_camera[1],
        .sun_velocities = @splat(0),
        .thrust_shown = @splat(0),
        .look_pending = @splat(0),
        .look_filtered = @splat(0),
        .dt_smooth = 0,
        .frame_fence = frame_fence,
        .frame_submitted = 0,
        .fov_goal = config.camera.vertical_fov_degrees,
        .fov_shown = config.camera.vertical_fov_degrees,
        .sun_drag_axis = null,
        .sun_drag_pending = @splat(0),
        .data_root = options.data_root,
    };
}

/// Releases in reverse creation order once the GPU is idle.
pub fn deinit(viewer: *Viewer) void {
    viewer.device.waitIdle() catch {};
    viewer.presets.deinit(viewer.gpa);
    viewer.networks.deinit(viewer.gpa);
    viewer.panel.deinit(viewer.gpa);
    viewer.config.deinit(viewer.gpa);
    viewer.renderer.deinit();
    c.en_ui_shutdown();
    viewer.frame_fence.deinit();
    viewer.surface.deinit();
    viewer.window.deinit();
    viewer.device.deinit();
    viewer.* = undefined;
}

pub fn run(viewer: *Viewer) Post.RecordError!void {
    var frame_start = Io.Timestamp.now(viewer.io, .awake);
    while (true) {
        // Cap in-flight GPU work to 2 frames so CPU/GPU overlap cleanly without erratic
        // swapchain queue stalls or multi-frame input latency bursts.
        if (viewer.frame_submitted >= 2) {
            try viewer.frame_fence.wait(viewer.device, viewer.frame_submitted - 1);
        }
        const editing = viewer.config.mode == .cloud_bench and viewer.editor.active;
        const input = viewer.window.pump(if (editing) .right else .left);
        if (input.quit) return;
        const size = viewer.window.pixelSize();
        if (size[0] == 0 or size[1] == 0) {
            // Minimized: nothing to present until the window comes back.
            c.SDL_Delay(16);
            continue;
        }
        if (input.resized or viewer.config.vsync != viewer.vsync) {
            try viewer.surface.configure(size, viewer.config.vsync);
            viewer.vsync = viewer.config.vsync;
        }
        try viewer.renderer.resize(size);

        const now = Io.Timestamp.now(viewer.io, .awake);
        const frame_ns: f64 = @floatFromInt(frame_start.durationTo(now).toNanoseconds());
        frame_start = now;
        if (frame_ns > 0) viewer.panel.recordFrame(frame_ns / std.time.ns_per_ms);
        const dt_s = @min(frame_ns / std.time.ns_per_s, frame_seconds_max);
        const dt_motion = viewer.smoothDt(dt_s);

        const intent = viewer.controls.map(input, editing);
        var motion = intent.motion;
        viewer.easeMotion(&motion, dt_motion);
        if (viewer.config.mode == .cloud_bench) {
            motion.speed_scale = cloud_bench_speed_scale;
            motion.speed_altitude_min_m = cloud_bench_speed_altitude_min_m;
        }
        _ = viewer.config.camera.update(motion, dt_motion);
        viewer.easeFov(intent.zoom, dt_motion);
        if (intent.toggle_gui) viewer.config.gui_visible = !viewer.config.gui_visible;
        if (intent.toggle_edit) viewer.editor.active = !viewer.editor.active;
        if (viewer.config.mode == .cloud_bench) viewer.dragSun(intent.sun_drag, intent.sun_drag_held);
        const bench = &viewer.config.cloud_bench;
        if (viewer.config.mode == .cloud_bench and bench.sky_side > 0) bench.sky_time_s += dt_s;

        // A hidden panel still needs ImGui frames, or its input capture flags go stale.
        c.en_ui_new_frame();
        const before = viewer.config;
        const actions: Panel.Actions = if (viewer.config.gui_visible)
            viewer.panel.draw(viewer.gpa, &viewer.config, &viewer.loaded_bench, &viewer.networks, &viewer.presets, &viewer.renderer, &viewer.editor.active)
        else
            .{};
        const now_s = c.ImGui_GetTime();
        viewer.toast.note(&before, &viewer.config, now_s);
        viewer.toast.draw(now_s);
        if (editing) viewer.editClouds(input, intent.edit);
        if (intent.save_config) viewer.saveConfig(DataRoot.config_path);
        if (intent.load_config) viewer.loadConfig(DataRoot.config_path);
        if (actions.save_preset) viewer.savePreset();
        if (actions.load_preset) viewer.loadPreset();
        if (actions.rescan_networks) viewer.rescanNetworks();
        viewer.applySelections();
        if (actions.restart) viewer.renderer.restart();
        viewer.easeSun(dt_motion);
        try viewer.renderer.renderSignaled(
            viewer.config.camera.view(viewer.sun_shown),
            viewer.config.tone(),
            .{ .fence = viewer.frame_fence, .value = viewer.frame_submitted + 1 },
        );
        viewer.frame_submitted += 1;
        if (viewer.config.auto_exposure) viewer.config.exposure = Post.autoExposure(viewer.config.camera.cosZenith(viewer.sun_shown));
        if (intent.screenshot or actions.screenshot) viewer.saveScreenshot();
        viewer.surface.present(viewer.device, viewer.renderer.image) catch |err| switch (err) {
            error.SurfaceOutOfDate => try viewer.surface.configure(size, viewer.vsync),
            else => return err,
        };
    }
}

/// Hands the frame's input to the cloud editor, which edits the config's placements,
/// and draws its boxes and handles.
fn editClouds(viewer: *Viewer, input: Window.Input, keys: CloudEditor.Keys) void {
    const display = c.ImGui_GetIO().*.DisplaySize;
    var frame: CloudEditor.Frame = .{
        .view = viewer.config.camera.view(viewer.sun_shown),
        .display = .{ display.x, display.y },
        .boxes = @splat(null),
    };
    if (viewer.renderer.mode != .cloud_bench) return;
    for (&frame.boxes, viewer.renderer.shared.cloud_volumes) |*box, source| {
        if (source != null) box.* = scene.CloudBench.cloud_box;
    }
    viewer.editor.update(input, keys, &viewer.config.cloud_bench.volumes, frame);
    viewer.editor.draw(&viewer.config.cloud_bench.volumes, frame, input.cursor);
}

/// Smooths frame-to-frame `dt_s` outliers so single-frame GPU bumps do not cause
/// phase-inverted camera jump-and-hold judder while still tracking real framerate shifts.
fn smoothDt(viewer: *Viewer, dt_s: f64) f64 {
    if (dt_s <= 0) return 0;
    if (viewer.dt_smooth == 0 or dt_s > 0.1) {
        viewer.dt_smooth = dt_s;
        return dt_s;
    }
    const clamped = std.math.clamp(dt_s, 0.5 * viewer.dt_smooth, 1.5 * viewer.dt_smooth);
    viewer.dt_smooth += (clamped - viewer.dt_smooth) * 0.2;
    return viewer.dt_smooth;
}

/// Moves the rendered sun towards the config's along the sphere.
/// Eases the keys' thrust, and passes mouse look through a two-stage critically smooth
/// filter (same total lag as `look_smoothing_s`, C1-smooth across mouse-polling bursts).
fn easeMotion(viewer: *Viewer, motion: *Camera.Motion, dt_s: f64) void {
    const thrust = [3]f64{ motion.forward, motion.left, motion.up };
    const thrust_blend = 1 - @exp(-dt_s / move_smoothing_s);
    for (&viewer.thrust_shown, thrust) |*shown, wanted| {
        shown.* += (wanted - shown.*) * thrust_blend;
        if (wanted == 0 and @abs(shown.*) < motion_settled) shown.* = 0;
    }
    motion.forward, motion.left, motion.up = viewer.thrust_shown;
    const look_blend = 1 - @exp(-dt_s / (0.5 * look_smoothing_s));
    const settled = motion_settled * 1e-3;
    for (&viewer.look_pending, &viewer.look_filtered, &motion.drag) |*stage1, *stage2, *drag| {
        stage1.* += drag.*;
        const step1 = if (@abs(stage1.*) < settled) stage1.* else stage1.* * look_blend;
        stage1.* -= step1;
        stage2.* += step1;
        const step2 = if (@abs(stage2.*) < settled and stage1.* == 0) stage2.* else stage2.* * look_blend;
        stage2.* -= step2;
        drag.* = step2;
    }
}

/// Eases the camera's vertical field of view logarithmically towards its wheel goal,
/// like a zoom lens; slider edits or config loads override the goal immediately.
fn easeFov(viewer: *Viewer, zoom: f64, dt_s: f64) void {
    const fov = &viewer.config.camera.vertical_fov_degrees;
    if (fov.* != viewer.fov_shown) viewer.fov_goal = fov.*;
    const range = Panel.ranges.vertical_fov_degrees;
    if (zoom != 0) {
        viewer.fov_goal = std.math.clamp(
            viewer.fov_goal * std.math.pow(f64, fov_zoom_factor, -zoom),
            range.min,
            range.max,
        );
    }
    if (fov.* != viewer.fov_goal) {
        const log_fov = @log(fov.*);
        const gap = @log(viewer.fov_goal) - log_fov;
        if (@abs(gap) < motion_settled * 0.25) {
            fov.* = viewer.fov_goal;
        } else {
            fov.* = @exp(log_fov + gap * (1 - @exp(-dt_s / fov_smoothing_s)));
        }
    }
    viewer.fov_shown = fov.*;
}

/// Sideways turns the azimuth through its slider's range per `sun_drag_azimuth_px`, up
/// raises the sun through its per `sun_drag_range_px`, as a slider about that wide
/// moves it; one or the other, by the axis the drag set out along.
fn dragSun(viewer: *Viewer, drag_px: [2]f64, held: bool) void {
    if (!held) {
        viewer.sun_drag_axis = null;
        viewer.sun_drag_pending = @splat(0);
        return;
    }
    var travel = drag_px;
    if (viewer.sun_drag_axis == null) {
        const pending = &viewer.sun_drag_pending;
        pending.* = .{ pending[0] + drag_px[0], pending[1] + drag_px[1] };
        if (@max(@abs(pending[0]), @abs(pending[1])) < sun_drag_lock_px) return;
        viewer.sun_drag_axis = @intFromBool(@abs(pending[1]) > @abs(pending[0]));
        travel = pending.*;
    }
    const sun = &viewer.config.bench_sun;
    switch (viewer.sun_drag_axis.?) {
        0 => {
            const azimuth = Panel.ranges.bench_sun_azimuth_degrees;
            const turned = sun.azimuth_degrees - travel[0] / sun_drag_azimuth_px * (azimuth.max - azimuth.min);
            sun.azimuth_degrees = turned - 360 * @round(turned / 360);
        },
        1 => {
            const height = Panel.ranges.bench_sun_cos_zenith;
            sun.cos_zenith = std.math.clamp(sun.cos_zenith - travel[1] / sun_drag_range_px * (height.max - height.min), height.min, height.max);
        },
    }
}

fn easeSun(viewer: *Viewer, dt_s: f64) void {
    const target = viewer.config.sunDirection();
    const horizon = viewer.config.camera.horizon();
    const wanted = horizon.elevationAzimuth(target);
    const turn = wanted[1] - viewer.sun_azimuth_goal;
    viewer.sun_azimuth_goal += std.math.atan2(@sin(turn), @cos(turn));
    // A goal more than half a turn ahead would be reached the long way round.
    const lead = std.math.clamp(viewer.sun_azimuth_goal - viewer.sun_azimuth, -azimuth_lead_max, azimuth_lead_max);
    viewer.sun_azimuth_goal = viewer.sun_azimuth + lead;
    const t = std.math.clamp((@sin(viewer.sun_elevation) - low_sun_cos_zenith) / (high_sun_cos_zenith - low_sun_cos_zenith), 0, 1);
    const pace = std.math.lerp(1.0 / low_sun_slowdown, 1.0, t * t * (3 - 2 * t));
    const velocities = &viewer.sun_velocities;
    viewer.sun_elevation = approach(viewer.sun_elevation, wanted[0], &velocities[0], pace * sun_speed, pace * sun_acceleration, dt_s);
    viewer.sun_azimuth = approach(viewer.sun_azimuth, viewer.sun_azimuth_goal, &velocities[1], azimuth_speed, azimuth_acceleration, dt_s);
    // Arrived, the config's own direction, so that accumulation resumes.
    const arrived = viewer.sun_elevation == wanted[0] and viewer.sun_azimuth == viewer.sun_azimuth_goal;
    viewer.sun_shown = if (arrived) target else horizon.direction(viewer.sun_elevation, viewer.sun_azimuth);
}

/// `value` moved towards `target` at `velocity`, which changes by at most `acceleration`
/// a second, up to `max_speed`, and never so fast that it cannot brake to a stop on the
/// target; it lands there exactly.
fn approach(value: f64, target: f64, velocity: *f64, max_speed: f64, acceleration: f64, dt_s: f64) f64 {
    const gap = target - value;
    const wanted = std.math.copysign(@min(max_speed, @sqrt(2 * acceleration * @abs(gap))), gap);
    velocity.* += std.math.clamp(wanted - velocity.*, -acceleration * dt_s, acceleration * dt_s);
    const step = velocity.* * dt_s;
    if (step * gap >= 0 and @abs(step) >= @abs(gap)) {
        velocity.* = 0;
        return target;
    }
    return value + step;
}

/// A mode or input that fails to load or build (e.g. a broken file or a shader
/// compile error, already logged) leaves the previous one running and selected.
fn applySelections(viewer: *Viewer) void {
    viewer.applyNetwork();
    for (0..volume_count) |slot| viewer.applyCloud(@intCast(slot));
    viewer.renderer.setMode(viewer.config.mode) catch |err| {
        log.err("switching to {t} failed: {t}", .{ viewer.config.mode, err });
        viewer.config.mode = viewer.renderer.mode;
    };
    viewer.renderer.setPreset(viewer.config.preset) catch |err| {
        log.err("switching to the {t} preset failed: {t}", .{ viewer.config.preset, err });
        viewer.config.preset = viewer.renderer.preset;
    };
    viewer.renderer.setClouds(viewer.config.clouds);
    viewer.renderer.setWater(viewer.config.water);
    viewer.renderer.setCloudScattering(viewer.config.cloud_scattering);
    viewer.renderer.cloud_bench = viewer.config.cloud_bench;
    // The editor shows the preview while it places the clouds, which runs no accumulation.
    if (viewer.editor.active) viewer.renderer.cloud_bench.view = .preview;
    viewer.renderer.setCloudsOnly(viewer.config.clouds_only);
    viewer.renderer.setGroundAlbedo(viewer.config.ground_albedo);
    viewer.renderer.setMieScattering(viewer.config.mie_scattering);
    viewer.renderer.setCloudShadowMap(viewer.config.cloud_shadow_map);
    viewer.renderer.setBounceLimit(viewer.config.bounce_limit);
    viewer.renderer.setTiles(viewer.config.tiles);
    viewer.renderer.setTextureQuality(viewer.config.texture_quality) catch |err| {
        log.err("switching to Earth maps {t} failed: {t}", .{ viewer.config.texture_quality, err });
        viewer.config.texture_quality = viewer.renderer.texture_quality;
    };
}

/// Hands the network picker's selection to the renderer.
fn applyNetwork(viewer: *Viewer) void {
    const list = &viewer.networks;
    if (list.selected == list.active) return;
    viewer.renderer.setNetwork(list.files[list.selected]) catch |err| {
        log.err("switching to the network {s} failed: {t}", .{ list.label(list.selected), err });
        list.selected = list.active;
        return;
    };
    list.active = list.selected;
}

/// Hands the config's cloud for `slot` to the renderer.
fn applyCloud(viewer: *Viewer, slot: u32) void {
    viewer.renderer.setCloudVolume(slot, viewer.config.cloudSource(slot));
}

/// Lists the networks afresh, after the renderer's.
fn rescanNetworks(viewer: *Viewer) void {
    const fresh = InputList.init(viewer.gpa, viewer.io, viewer.data_root, Network.directory_path, Network.file_extension, viewer.renderer.shared.network) catch {
        log.err("out of memory listing {s}", .{Network.directory_path});
        return;
    };
    viewer.networks.deinit(viewer.gpa);
    viewer.networks = fresh;
}

/// A failed save, load, or screenshot leaves the session running; the cause is logged.
/// `path` is relative to the data root.
fn saveConfig(viewer: *Viewer, path: []const u8) void {
    viewer.config.save(viewer.gpa, viewer.io, viewer.data_root.dir, path) catch |err| {
        viewer.data_root.logFailure(path, err);
        return;
    };
    log.info("saved {s}", .{path});
}

/// Saves to the presets directory under the save field's name, then lists it.
fn savePreset(viewer: *Viewer) void {
    const name = viewer.presets.savedName() orelse {
        log.err("a preset needs a name, without path separators or a leading dot", .{});
        return;
    };
    var dir = viewer.data_root.createSubdir(viewer.io, .presets) catch return;
    dir.close(viewer.io);
    var buffer: PresetList.PathBuffer = undefined;
    viewer.saveConfig(PresetList.path(&buffer, name));
    viewer.presets.rescan(viewer.gpa, viewer.io, viewer.data_root, name) catch log.err("out of memory listing the presets", .{});
}

/// Loads the picker's preset and puts its name in the save field.
fn loadPreset(viewer: *Viewer) void {
    const presets = &viewer.presets;
    const name = presets.stems[presets.selected];
    var buffer: PresetList.PathBuffer = undefined;
    viewer.loadConfig(PresetList.path(&buffer, name));
    presets.setName(name);
}

/// `path` is relative to the data root.
fn loadConfig(viewer: *Viewer, path: []const u8) void {
    var config = Config.load(viewer.gpa, viewer.io, viewer.data_root.dir, path) catch |err| {
        viewer.data_root.logFailure(path, err);
        return;
    };
    _ = viewer.renderer.shared.luts.cameraResponseIndex(config.camera_response) catch {
        config.deinit(viewer.gpa);
        return;
    };
    viewer.config.deinit(viewer.gpa);
    viewer.config = config;
    viewer.loaded_bench = config.cloud_bench;
    viewer.fov_goal = config.camera.vertical_fov_degrees;
    viewer.fov_shown = config.camera.vertical_fov_degrees;
    log.info("loaded {s}", .{path});
}

/// Writes the display image, as presented, to `screenshots/<UTC time>.png`. Reading it
/// back waits for the GPU once.
fn saveScreenshot(viewer: *Viewer) void {
    var name_buffer: [screenshot_name_max]u8 = undefined;
    const now: u64 = @intCast(Io.Timestamp.now(viewer.io, .real).toSeconds());
    const name = screenshotName(&name_buffer, now);
    viewer.writeScreenshot(name) catch |err| {
        var path_buffer: [screenshot_name_max + 32]u8 = undefined;
        const path = std.fmt.bufPrint(&path_buffer, "{s}/{s}", .{ DataRoot.Subdir.screenshots.path(), name }) catch unreachable;
        viewer.data_root.logFailure(path, err);
        return;
    };
    log.info("saved {s}/{s}", .{ DataRoot.Subdir.screenshots.path(), name });
}

fn writeScreenshot(viewer: *Viewer, name: []const u8) !void {
    var dir = try viewer.data_root.createSubdir(viewer.io, .screenshots);
    defer dir.close(viewer.io);
    const image = viewer.renderer.image;
    const pixels = try viewer.gpa.alloc(u8, @as(usize, image.desc.width) * image.desc.height * 4);
    defer viewer.gpa.free(pixels);
    try image.read(viewer.device, 0, pixels);
    try Image.writePng(viewer.io, dir, name, image.desc.width, image.desc.height, 4, pixels);
}

const screenshot_name_max = "YYYY-MM-DD-HHMMSS.png".len;

/// The original viewer's timestamp format, in UTC.
fn screenshotName(buffer: *[screenshot_name_max]u8, epoch_seconds: u64) []const u8 {
    const seconds: std.time.epoch.EpochSeconds = .{ .secs = epoch_seconds };
    const year_day = seconds.getEpochDay().calculateYearDay();
    const month_day = year_day.calculateMonthDay();
    const day_seconds = seconds.getDaySeconds();
    return std.fmt.bufPrint(buffer, "{d:0>4}-{d:0>2}-{d:0>2}-{d:0>2}{d:0>2}{d:0>2}.png", .{
        year_day.year,
        @backingInt(month_day.month),
        month_day.day_index + 1,
        day_seconds.getHoursIntoDay(),
        day_seconds.getMinutesIntoHour(),
        day_seconds.getSecondsIntoMinute(),
    }) catch unreachable;
}

test "screenshot names are UTC timestamps" {
    var buffer: [screenshot_name_max]u8 = undefined;
    try std.testing.expectEqualStrings("1970-01-01-000000.png", screenshotName(&buffer, 0));
    try std.testing.expectEqualStrings("2026-10-18-153007.png", screenshotName(&buffer, 1792337407));
}
