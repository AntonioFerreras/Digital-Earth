//! The interactive viewer: owns the window, the device, the surface, the UI, and the
//! renderer, and runs the frame loop until the window closes. The loop only records and
//! submits GPU work; it never waits on or reads back from the GPU.

const std = @import("std");
const Io = std.Io;
const c = @import("c");
const gpu = @import("../gpu.zig");
const DataRoot = @import("../assets/DataRoot.zig");
const CloudVolume = @import("../assets/CloudVolume.zig");
const ProceduralCloud = @import("../assets/ProceduralCloud.zig");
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
config: Config,
networks: InputList,
/// A cloud bench volume picker per slot.
clouds: [volume_count]InputList,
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
/// The camera's eased thrust (forward, left, up) and the look not yet turned.
thrust_shown: [3]f64,
look_pending: [2]f64,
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
    data_root: DataRoot,
    /// Copied; the caller keeps ownership.
    config: Config,
    /// Without it only the presets that need no Earth maps run. Must outlive the viewer.
    earth_map_cache: ?GpuEarthMaps.Cache,
    /// The neural mode's first network; the path is copied.
    network: ?Renderer.InputFile,
    /// The bruneton mode's table; the path is copied.
    lut4d: ?Renderer.InputFile,
    /// The cloud bench's volumes from the command line, per slot, which outrank the
    /// config's; the paths are copied.
    cloud_volumes: [volume_count]?Renderer.InputFile,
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
const motion_settled = 1e-3;
const high_sun_cos_zenith = 0.2;
/// Bounds the camera step after a stall (window drag, breakpoint), above the frame
/// times of a probe bake, so that the camera keeps its speed through one.
const frame_seconds_max = 0.5;

pub fn init(gpa: std.mem.Allocator, io: Io, options: Options) Error!Viewer {
    // The device comes first so a machine without a usable GPU fails before a window opens.
    const device: gpu.Device = try .init(.{
        .backend = options.backend,
        .validation = options.validation,
        .shader_search_paths = options.shader_search_paths,
        .shader_cache_path = null,
    });
    errdefer device.deinit();
    const info = device.info();
    log.info("adapter: {s}", .{std.mem.sliceTo(&info.adapter_name, 0)});
    const window: Window = try .init("Digital Earth", window_size_default);
    errdefer window.deinit();

    const surface: gpu.Surface = try .init(device, try window.nativeHandle());
    errdefer surface.deinit();
    try surface.configure(window.pixelSize(), options.config.vsync);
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
    var networks: InputList = try .init(gpa, io, options.data_root, Network.directory_path, Network.file_extension, options.network, false, null);
    errdefer networks.deinit(gpa);
    var clouds: [volume_count]InputList = undefined;
    var listed: usize = 0;
    errdefer for (clouds[0..listed]) |*list| list.deinit(gpa);
    var cloud_volumes: Renderer.CloudVolumes = @splat(null);
    for (&clouds, &cloud_volumes, options.cloud_volumes, 0..) |*list, *volume, startup, slot| {
        list.* = try .init(gpa, io, options.data_root, CloudVolume.directory_path, CloudVolume.file_extension, startup, true, ProceduralCloud.stem);
        listed += 1;
        // The command line's volume outranks the config's, which then names it; an
        // unlisted one leaves the slot empty.
        const stem = config.cloud_volumes[slot];
        if (startup == null and !list.select(stem)) log.err("no cloud volume {s} in {s}", .{ stem, CloudVolume.directory_path });
        list.active = list.selected;
        try config.setCloudVolume(gpa, @intCast(slot), list.stem(list.active));
        volume.* = cloudSource(io, options.data_root, list, list.active, config.cloud_seeds[slot], config.cloud_billows[slot], config.cloud_noise, config.cloud_gap);
    }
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
        .networks = networks,
        .clouds = clouds,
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
        .sun_drag_axis = null,
        .sun_drag_pending = @splat(0),
        .data_root = options.data_root,
    };
}

/// Releases in reverse creation order once the GPU is idle.
pub fn deinit(viewer: *Viewer) void {
    viewer.device.waitIdle() catch {};
    viewer.presets.deinit(viewer.gpa);
    for (&viewer.clouds) |*list| list.deinit(viewer.gpa);
    viewer.networks.deinit(viewer.gpa);
    viewer.panel.deinit(viewer.gpa);
    viewer.config.deinit(viewer.gpa);
    viewer.renderer.deinit();
    c.en_ui_shutdown();
    viewer.surface.deinit();
    viewer.window.deinit();
    viewer.device.deinit();
    viewer.* = undefined;
}

pub fn run(viewer: *Viewer) Post.RecordError!void {
    var frame_start = Io.Timestamp.now(viewer.io, .awake);
    while (true) {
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
        const dt_s = @min(frame_ns / std.time.ns_per_s, frame_seconds_max);

        const intent = viewer.controls.map(input, editing);
        var motion = intent.motion;
        viewer.easeMotion(&motion, dt_s);
        if (viewer.config.mode == .cloud_bench) {
            motion.speed_scale = cloud_bench_speed_scale;
            motion.speed_altitude_min_m = cloud_bench_speed_altitude_min_m;
        }
        _ = viewer.config.camera.update(motion, dt_s);
        if (intent.toggle_gui) viewer.config.gui_visible = !viewer.config.gui_visible;
        if (intent.toggle_edit) viewer.editor.active = !viewer.editor.active;
        if (viewer.config.mode == .cloud_bench) viewer.dragSun(intent.sun_drag, intent.sun_drag_held);

        // A hidden panel still needs ImGui frames, or its input capture flags go stale.
        c.en_ui_new_frame();
        const actions: Panel.Actions = if (viewer.config.gui_visible)
            viewer.panel.draw(viewer.gpa, &viewer.config, &viewer.networks, &viewer.clouds, &viewer.presets, &viewer.renderer, &viewer.editor.active)
        else
            .{};
        Panel.drawBakeProgress(&viewer.renderer);
        if (editing) viewer.editClouds(input, intent.edit);
        if (intent.save_config) viewer.saveConfig(DataRoot.config_path);
        if (intent.load_config) viewer.loadConfig(DataRoot.config_path);
        if (actions.save_preset) viewer.savePreset();
        if (actions.load_preset) viewer.loadPreset();
        if (actions.rescan_networks) viewer.rescan(&viewer.networks, Network.directory_path, Network.file_extension, viewer.renderer.shared.network, false, null);
        if (actions.rescan_clouds) |slot| viewer.rescanClouds(slot);
        viewer.applySelections();
        if (actions.restart) viewer.renderer.restart();
        if (actions.reset_probes) switch (viewer.renderer.mode) {
            .cloud_bench => |*mode| mode.resetProbes(),
            else => {},
        };
        viewer.easeSun(dt_s);
        try viewer.renderer.render(viewer.config.camera.view(viewer.sun_shown), viewer.config.tone());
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
        .grids = @splat(null),
    };
    switch (viewer.renderer.mode) {
        .cloud_bench => |*mode| for (&frame.grids, 0..) |*grid, slot| {
            grid.* = mode.volumeGrid(@intCast(slot));
        },
        else => return,
    }
    viewer.editor.update(input, keys, &viewer.config.cloud_bench.volumes, frame);
    viewer.editor.draw(&viewer.config.cloud_bench.volumes, frame, input.cursor);
}

/// Moves the rendered sun towards the config's along the sphere.
/// Eases the keys' thrust, and releases the look's travel over a few frames.
fn easeMotion(viewer: *Viewer, motion: *Camera.Motion, dt_s: f64) void {
    const thrust = [3]f64{ motion.forward, motion.left, motion.up };
    const thrust_blend = 1 - @exp(-dt_s / move_smoothing_s);
    for (&viewer.thrust_shown, thrust) |*shown, wanted| {
        shown.* += (wanted - shown.*) * thrust_blend;
        if (wanted == 0 and @abs(shown.*) < motion_settled) shown.* = 0;
    }
    motion.forward, motion.left, motion.up = viewer.thrust_shown;
    const look_blend = 1 - @exp(-dt_s / look_smoothing_s);
    for (&viewer.look_pending, &motion.drag) |*pending, *drag| {
        pending.* += drag.*;
        drag.* = if (@abs(pending.*) < motion_settled * 1e-3) pending.* else pending.* * look_blend;
        pending.* -= drag.*;
    }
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
    _ = viewer.applyInput(&viewer.networks, "network", Renderer.setNetwork, .{});
    for (&viewer.clouds, 0..) |*list, index| viewer.applyCloud(list, @intCast(index));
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
    // The editor shows the preview while it places the clouds, so that nothing bakes.
    if (viewer.editor.active) viewer.renderer.cloud_bench.view = .preview;
    viewer.renderer.setCloudsOnly(viewer.config.clouds_only);
    viewer.renderer.setCloudShadowMap(viewer.config.cloud_shadow_map);
    viewer.renderer.setBounceLimit(viewer.config.bounce_limit);
    viewer.renderer.setTiles(viewer.config.tiles);
    viewer.renderer.setTextureQuality(viewer.config.texture_quality) catch |err| {
        log.err("switching to Earth maps {t} failed: {t}", .{ viewer.config.texture_quality, err });
        viewer.config.texture_quality = viewer.renderer.texture_quality;
    };
}

/// Hands `list`'s selection to the renderer through `set`; returns whether it changed.
/// `set` takes `args` before the file, optional from a list with none.
fn applyInput(viewer: *Viewer, list: *InputList, what: []const u8, comptime set: anytype, args: anytype) bool {
    if (list.selected == list.active) return false;
    const param_types = @typeInfo(@TypeOf(set)).@"fn".param_types;
    const takes_optional = comptime param_types[param_types.len - 1].? == ?Renderer.InputFile;
    const file = list.entry(list.selected);
    const result = if (takes_optional) @call(.auto, set, .{&viewer.renderer} ++ args ++ .{file}) else @call(.auto, set, .{&viewer.renderer} ++ args ++ .{file.?});
    if (result) {
        list.active = list.selected;
        return true;
    } else |err| {
        log.err("switching to the {s} {s} failed: {t}", .{ what, list.label(list.selected), err });
        list.selected = list.active;
        return false;
    }
}

/// What entry `index` of a cloud picker names: for its generated entry, the procedural
/// cloud of `seed`, with its billows of `noise` where `billowy`.
fn cloudSource(io: Io, data_root: DataRoot, list: *const InputList, index: usize, seed: u32, billowy: bool, noise: ProceduralCloud.Noise, gap: f32) ?Renderer.CloudSource {
    if (list.isGenerated(index)) return .{ .procedural = .{ .io = io, .dir = data_root.dir, .seed = seed, .billowy = billowy, .noise = noise, .gap = gap } };
    return if (list.entry(index)) |file| .{ .file = file } else null;
}

/// Hands the picker's selection for `slot` to the renderer when it or the procedural
/// cloud's seed, billows, noise or gap have changed; a failure leaves the previous volume
/// selected.
fn applyCloud(viewer: *Viewer, list: *InputList, slot: u32) void {
    const seed = viewer.config.cloud_seeds[slot];
    const billowy = viewer.config.cloud_billows[slot];
    const noise = viewer.config.cloud_noise;
    const gap = viewer.config.cloud_gap;
    const remade = if (viewer.renderer.shared.cloud_volumes[slot]) |active|
        active == .procedural and (active.procedural.seed != seed or active.procedural.billowy != billowy or active.procedural.noise != noise or active.procedural.gap != gap)
    else
        false;
    if (list.selected == list.active and !(remade and list.isGenerated(list.active))) return;
    viewer.renderer.setCloudVolume(slot, cloudSource(viewer.io, viewer.data_root, list, list.selected, seed, billowy, noise, gap)) catch |err| {
        log.err("switching to the cloud volume {s} failed: {t}", .{ list.label(list.selected), err });
        list.selected = list.active;
        return;
    };
    list.active = list.selected;
    const stem = list.stem(list.active);
    viewer.config.setCloudVolume(viewer.gpa, slot, stem) catch log.err("out of memory naming the cloud volume {s}", .{stem});
}

/// Lists the cloud volumes afresh, after the renderer's for `slot`.
fn rescanClouds(viewer: *Viewer, slot: u32) void {
    const list = &viewer.clouds[slot];
    const active = viewer.renderer.shared.cloud_volumes[slot];
    const file: ?Renderer.InputFile = if (active) |source| switch (source) {
        .file => |file| file,
        .procedural => null,
    } else null;
    viewer.rescan(list, CloudVolume.directory_path, CloudVolume.file_extension, file, true, ProceduralCloud.stem);
    if (active != null and file == null) {
        _ = list.select(ProceduralCloud.stem);
        list.active = list.selected;
    }
}

/// Lists `directory_path` afresh, after the renderer's `active` file.
fn rescan(viewer: *Viewer, list: *InputList, directory_path: []const u8, file_extension: []const u8, active: ?Renderer.InputFile, optional: bool, generated: ?[]const u8) void {
    const fresh = InputList.init(viewer.gpa, viewer.io, viewer.data_root, directory_path, file_extension, active, optional, generated) catch {
        log.err("out of memory listing {s}", .{directory_path});
        return;
    };
    list.deinit(viewer.gpa);
    list.* = fresh;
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
    log.info("loaded {s}", .{path});
    // An unlisted cloud leaves the slot's active one, which the config then names.
    for (&viewer.clouds, viewer.config.cloud_volumes, 0..) |*list, wanted, slot| {
        if (list.select(wanted)) continue;
        log.err("no cloud volume {s} in {s}", .{ wanted, CloudVolume.directory_path });
        const stem = list.stem(list.active);
        viewer.config.setCloudVolume(viewer.gpa, @intCast(slot), stem) catch log.err("out of memory naming the cloud volume {s}", .{stem});
    }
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
