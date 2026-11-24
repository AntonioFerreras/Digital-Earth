//! The cloud bench's editor: the volumes' boxes drawn over the image, one picked with
//! the left button and moved, turned or scaled with Blender's handles: arrows along the
//! axes and a square for the horizontal plane to move it, a ring about the vertical to
//! turn it, and a circle about its pivot whose radius scales it. It edits the config's
//! placements, which the bench follows.

const CloudEditor = @This();

const std = @import("std");
const math = std.math;
const c = @import("c");
const View = @import("../render/View.zig");
const scene = @import("../render/scene.zig");
const Window = @import("../platform/Window.zig");
const Panel = @import("Panel.zig");

const Bench = scene.CloudBench;
const Placement = Bench.Placement;
const Vec3 = View.Vec3;
const volume_count = Bench.volume_count;

active: bool = false,
/// The slot of the volume the handles act on.
selected: ?u32 = null,
tool: Tool = .move,
drag: ?Drag = null,

pub const Tool = enum { move, turn, scale };

/// The keys of a frame that the editor takes.
pub const Keys = struct {
    tool: ?Tool = null,
    /// x, y (up) or z, which a move keeps to from then on.
    axis: ?u2 = null,
    /// Puts a dragged volume back where it was, or else drops the selection.
    cancel: bool = false,
};

/// What the editor sees of a frame.
pub const Frame = struct {
    view: View,
    /// The image's size in window coordinates.
    display: [2]f64,
    /// Per slot, its volume's grid, or null for none.
    grids: [volume_count]?Bench.Grid,
};

const Handle = union(enum) {
    /// Along x, y or z.
    axis: u2,
    /// Over the horizontal plane through the pivot.
    plane,
    ring,
    circle,
};

const Drag = struct {
    handle: Handle,
    /// The placement and the cursor as the drag began, which it sets the placement
    /// from, so that the handle may change on the way and a cancel undo it.
    placement: Placement,
    cursor: [2]f64,
    /// A turn's angle so far, unwrapped, and the cursor's angle about the pivot on
    /// screen at the last frame.
    turned: f64 = 0,
    angle: f64 = 0,
};

/// In window units: the handles' size, how near the cursor picks one, and the plane
/// square's half side.
const gizmo_size = 110;
const pick_distance = 8;
const plane_half_side = 9;
const ring_segments = 64;

const up: Vec3 = .{ 0, 1, 0 };
const axis_colours = [3]u32{ 0xff4b4bff, 0xff4bd84b, 0xffff8c4b };
const hover_colour = 0xff3cf0ff;
const box_colour = 0x90ffffff;
const selected_colour = 0xff2f9cff;

pub fn update(editor: *CloudEditor, input: Window.Input, keys: Keys, placements: *[volume_count]Placement, frame: Frame) void {
    if (editor.selected) |slot| {
        if (frame.grids[slot] == null) {
            editor.selected = null;
            editor.drag = null;
        }
    }
    if (keys.cancel) {
        if (editor.drag) |drag| placements[editor.selected.?] = drag.placement else editor.selected = null;
        editor.drag = null;
    }
    if (keys.tool) |tool| {
        if (editor.drag == null) editor.tool = tool;
    }
    if (keys.axis) |axis| {
        if (editor.drag) |*drag| {
            if (editor.tool == .move) drag.handle = .{ .axis = axis };
        }
    }
    if (input.left_pressed) {
        if (editor.hovered(placements, frame, input.cursor)) |handle| {
            const slot = editor.selected.?;
            const gizmo = Gizmo.init(placements[slot], frame.grids[slot].?, frame).?;
            editor.drag = .{ .handle = handle, .placement = placements[slot], .cursor = input.cursor, .angle = screenAngle(gizmo.centre, input.cursor) };
        } else editor.selected = pick(placements, frame, input.cursor);
    }
    if (editor.drag) |*drag| {
        const slot = editor.selected.?;
        placements[slot] = dragged(drag, frame.grids[slot].?, frame, input.cursor);
        if (input.left_released) editor.drag = null;
    }
}

/// The boxes, the selected one's handles, and the keys, behind ImGui's windows.
pub fn draw(editor: *const CloudEditor, placements: *const [volume_count]Placement, frame: Frame, cursor: [2]f64) void {
    const list = c.ImGui_GetBackgroundDrawList();
    for (frame.grids, placements, 0..) |maybe_grid, placement, slot| {
        const grid = maybe_grid orelse continue;
        const selected = editor.selected == @as(u32, @intCast(slot));
        var corners: [8]?[2]f64 = undefined;
        const extent = grid.extent();
        for (&corners, 0..) |*corner, bits| {
            var q: [3]f64 = undefined;
            for (&q, grid.min_corner, extent, 0..) |*at, min, e, axis| at.* = min + if (bits >> @intCast(axis) & 1 != 0) e else 0;
            corner.* = project(frame, toWorld(placement.place(grid, q)));
        }
        for (0..8) |a| for (0..3) |axis| {
            const b = a | @as(usize, 1) << @intCast(axis);
            if (b == a) continue;
            line(list, corners[a] orelse continue, corners[b] orelse continue, if (selected) selected_colour else box_colour, if (selected) 2 else 1);
        };
    }
    if (editor.selected) |slot| {
        if (Gizmo.init(placements[slot], frame.grids[slot].?, frame)) |gizmo| {
            const active: ?Handle = if (editor.drag) |drag| drag.handle else editor.hovered(placements, frame, cursor);
            gizmo.draw(list, editor.tool, active, frame);
        }
    }
    const hint = "Edit clouds: click picks, G move, R turn, S scale, X Y Z keep to an axis, Esc cancels, hold the right button to fly, Tab leaves";
    c.ImDrawList_AddText(list, vec2(.{ 16, frame.display[1] - 32 }), 0xffffffff, hint);
}

/// The handle of the selected volume's tool under `cursor`, if any.
fn hovered(editor: *const CloudEditor, placements: *const [volume_count]Placement, frame: Frame, cursor: [2]f64) ?Handle {
    const slot = editor.selected orelse return null;
    const gizmo = Gizmo.init(placements[slot], frame.grids[slot] orelse return null, frame) orelse return null;
    const from_centre = [2]f64{ cursor[0] - gizmo.centre[0], cursor[1] - gizmo.centre[1] };
    switch (editor.tool) {
        .move => {
            if (@max(@abs(from_centre[0]), @abs(from_centre[1])) <= plane_half_side) return .plane;
            var nearest: f64 = pick_distance;
            var found: ?Handle = null;
            for (0..3) |axis| {
                const tip = project(frame, gizmo.pivot + unit(axis) * splat(gizmo.length)) orelse continue;
                const distance = segmentDistance(cursor, gizmo.centre, tip);
                if (distance < nearest) {
                    nearest = distance;
                    found = .{ .axis = @intCast(axis) };
                }
            }
            return found;
        },
        .turn => {
            var previous: ?[2]f64 = null;
            for (0..ring_segments + 1) |i| {
                const point = project(frame, gizmo.ringPoint(i));
                if (previous != null and point != null and segmentDistance(cursor, previous.?, point.?) < pick_distance) return .ring;
                previous = point;
            }
            return null;
        },
        .scale => return if (@abs(math.hypot(from_centre[0], from_centre[1]) - gizmo_size) < pick_distance) .circle else null,
    }
}

/// The placement a drag sets for the cursor at `cursor`.
fn dragged(drag: *Drag, grid: Bench.Grid, frame: Frame, cursor: [2]f64) Placement {
    var placement = drag.placement;
    const gizmo = Gizmo.init(drag.placement, grid, frame) orelse return placement;
    switch (drag.handle) {
        .axis => |axis| {
            const along = unit(axis);
            const travel = alongLine(frame, gizmo.pivot, along, cursor) - alongLine(frame, gizmo.pivot, along, drag.cursor);
            const offsets = [3]*f64{ &placement.x_m, &placement.base_altitude_m, &placement.z_m };
            offsets[axis].* += travel;
        },
        .plane => {
            const from = onPlane(frame, gizmo.pivot, drag.cursor) orelse return placement;
            const to = onPlane(frame, gizmo.pivot, cursor) orelse return placement;
            placement.x_m += to[0] - from[0];
            placement.z_m += to[2] - from[2];
        },
        .ring => {
            const angle = screenAngle(gizmo.centre, cursor);
            drag.turned += math.atan2(@sin(angle - drag.angle), @cos(angle - drag.angle));
            drag.angle = angle;
            // Counter-clockwise on screen is so seen from above only when the camera is above.
            const seen_from_above = dot(frame.view.position - gizmo.pivot, up) > 0;
            const yaw = placement.yaw_degrees + math.radiansToDegrees(if (seen_from_above) drag.turned else -drag.turned);
            placement.yaw_degrees = yaw - 360 * @round(yaw / 360);
        },
        .circle => {
            const start = math.hypot(drag.cursor[0] - gizmo.centre[0], drag.cursor[1] - gizmo.centre[1]);
            const now = math.hypot(cursor[0] - gizmo.centre[0], cursor[1] - gizmo.centre[1]);
            const range = Panel.ranges.bench_volume_scale;
            placement.scale = math.clamp(placement.scale * now / @max(start, 1), range.min, range.max);
        },
    }
    return placement;
}

/// The nearest volume whose box the cursor's ray enters, if any.
fn pick(placements: *const [volume_count]Placement, frame: Frame, cursor: [2]f64) ?u32 {
    const direction = cursorRay(frame, cursor);
    var nearest = math.inf(f64);
    var found: ?u32 = null;
    for (frame.grids, placements, 0..) |maybe_grid, placement, slot| {
        const grid = maybe_grid orelse continue;
        const t = boxEntry(placement, grid, frame.view.position, direction) orelse continue;
        if (t < nearest) {
            nearest = t;
            found = @intCast(slot);
        }
    }
    return found;
}

/// Where the ray from `position` along `direction` enters the placed grid's box, in
/// metres along it, or null if it misses.
fn boxEntry(placement: Placement, grid: Bench.Grid, position: Vec3, direction: Vec3) ?f64 {
    const pivot = grid.pivot();
    const at = placement.pivotAt(grid);
    const metres = Bench.origin[3];
    const scale = placement.scale * metres;
    const position_array: [3]f64 = position;
    var start: [3]f64 = undefined;
    for (&start, position_array, Bench.origin[0..3], at) |*s, p, o, a| s.* = (p - o) / metres - a;
    var along: [3]f64 = direction;
    // Into the grid's own frame, unturned and unscaled.
    const start_xz = Bench.turn(.{ start[0], start[2] }, -placement.yaw());
    const along_xz = Bench.turn(.{ along[0], along[2] }, -placement.yaw());
    start = .{ start_xz[0] * metres / scale, start[1] * metres / scale, start_xz[1] * metres / scale };
    along = .{ along_xz[0] / scale, along[1] / scale, along_xz[1] / scale };
    var near: f64 = 0;
    var far = math.inf(f64);
    const extent = grid.extent();
    for (start, along, grid.min_corner, extent, pivot) |s, a, min, e, p| {
        const low = min - p;
        const high = low + e;
        if (@abs(a) < 1e-12) {
            if (s < low or s > high) return null;
            continue;
        }
        const t0 = (low - s) / a;
        const t1 = (high - s) / a;
        near = @max(near, @min(t0, t1));
        far = @min(far, @max(t0, t1));
    }
    return if (near <= far) near else null;
}

/// A volume's handles: at its pivot, as long in metres as `gizmo_size` on screen there.
const Gizmo = struct {
    pivot: Vec3,
    centre: [2]f64,
    length: f64,

    /// Null while the pivot lies behind the camera.
    fn init(placement: Placement, grid: Bench.Grid, frame: Frame) ?Gizmo {
        const pivot = toWorld(placement.pivotAt(grid));
        const centre = project(frame, pivot) orelse return null;
        const depth = dot(pivot - frame.view.position, frame.view.forward);
        const half_height = @tan(math.degreesToRadians(frame.view.vertical_fov_degrees) / 2);
        return .{ .pivot = pivot, .centre = centre, .length = gizmo_size * depth * 2 * half_height / frame.display[1] };
    }

    fn ringPoint(gizmo: Gizmo, i: usize) Vec3 {
        const angle = 2 * math.pi * @as(f64, @floatFromInt(i)) / ring_segments;
        return gizmo.pivot + Vec3{ @cos(angle), 0, @sin(angle) } * splat(gizmo.length);
    }

    fn draw(gizmo: Gizmo, list: *c.ImDrawList, tool: Tool, active: ?Handle, frame: Frame) void {
        switch (tool) {
            .move => {
                for (axis_colours, 0..) |colour, axis| {
                    const tip = project(frame, gizmo.pivot + unit(axis) * splat(gizmo.length)) orelse continue;
                    const lit = if (active) |handle| handle == .axis and handle.axis == axis else false;
                    arrow(list, gizmo.centre, tip, if (lit) hover_colour else colour);
                }
                const lit = if (active) |handle| handle == .plane else false;
                const corner = splat2(plane_half_side);
                c.ImDrawList_AddRectFilled(list, vec2(.{ gizmo.centre[0] - corner[0], gizmo.centre[1] - corner[1] }), vec2(.{ gizmo.centre[0] + corner[0], gizmo.centre[1] + corner[1] }), if (lit) hover_colour else 0xc0ffffff);
            },
            .turn => {
                const colour: u32 = if (active != null) hover_colour else axis_colours[1];
                var previous: ?[2]f64 = null;
                for (0..ring_segments + 1) |i| {
                    const point = project(frame, gizmo.ringPoint(i));
                    if (previous != null and point != null) line(list, previous.?, point.?, colour, 3);
                    previous = point;
                }
            },
            .scale => c.ImDrawList_AddCircleEx(list, vec2(gizmo.centre), gizmo_size, if (active != null) hover_colour else 0xffffffff, 64, 3, 0),
        }
        c.ImDrawList_AddCircleFilled(list, vec2(gizmo.centre), 3, 0xffffffff, 12);
    }
};

/// Where `world` lies in the image, window coordinates, or null behind the camera.
fn project(frame: Frame, world: Vec3) ?[2]f64 {
    const view = frame.view;
    const d = world - view.position;
    const depth = dot(d, view.forward);
    if (depth <= 1e-3) return null;
    const half_height = @tan(math.degreesToRadians(view.vertical_fov_degrees) / 2);
    const half_width = half_height * view.aspect_scale * frame.display[0] / frame.display[1];
    const x = dot(d, view.right) / (depth * half_width);
    const y = dot(d, view.up) / (depth * half_height);
    return .{ (x + 1) / 2 * frame.display[0], (1 - y) / 2 * frame.display[1] };
}

/// The unit direction through `cursor`, as shared/bindings.slang's camera_direction.
fn cursorRay(frame: Frame, cursor: [2]f64) Vec3 {
    const view = frame.view;
    const half_height = @tan(math.degreesToRadians(view.vertical_fov_degrees) / 2);
    const half_width = half_height * view.aspect_scale * frame.display[0] / frame.display[1];
    const x = 2 * cursor[0] / frame.display[0] - 1;
    const y = 1 - 2 * cursor[1] / frame.display[1];
    return normalize(view.forward + view.right * splat(x * half_width) + view.up * splat(y * half_height));
}

/// How far along the line through `point` along the unit `along` the cursor's ray
/// passes nearest, in metres.
fn alongLine(frame: Frame, point: Vec3, along: Vec3, cursor: [2]f64) f64 {
    const ray = cursorRay(frame, cursor);
    const w = point - frame.view.position;
    const b = dot(along, ray);
    const denominator = 1 - b * b;
    // Looking along the line, any point of it lies under the cursor.
    if (denominator < 1e-6) return 0;
    return (b * dot(ray, w) - dot(along, w)) / denominator;
}

/// Where the cursor's ray meets the horizontal plane through `point`, if it does.
fn onPlane(frame: Frame, point: Vec3, cursor: [2]f64) ?Vec3 {
    const ray = cursorRay(frame, cursor);
    const facing = dot(ray, up);
    if (@abs(facing) < 1e-6) return null;
    const t = dot(point - frame.view.position, up) / facing;
    if (t <= 0) return null;
    return frame.view.position + ray * splat(t);
}

/// The angle of `cursor` about `centre`, counter-clockwise on screen.
fn screenAngle(centre: [2]f64, cursor: [2]f64) f64 {
    return math.atan2(centre[1] - cursor[1], cursor[0] - centre[0]);
}

fn segmentDistance(point: [2]f64, a: [2]f64, b: [2]f64) f64 {
    const ab = [2]f64{ b[0] - a[0], b[1] - a[1] };
    const length_squared = ab[0] * ab[0] + ab[1] * ab[1];
    const t = if (length_squared > 0) math.clamp(((point[0] - a[0]) * ab[0] + (point[1] - a[1]) * ab[1]) / length_squared, 0, 1) else 0;
    return math.hypot(point[0] - (a[0] + t * ab[0]), point[1] - (a[1] + t * ab[1]));
}

/// Planet-centred metres of a position of the bench frame before it turns.
fn toWorld(u: [3]f64) Vec3 {
    const origin = Bench.origin;
    return .{ origin[0] + origin[3] * u[0], origin[1] + origin[3] * u[1], origin[2] + origin[3] * u[2] };
}

fn arrow(list: *c.ImDrawList, from: [2]f64, tip: [2]f64, colour: u32) void {
    line(list, from, tip, colour, 3);
    const length = math.hypot(tip[0] - from[0], tip[1] - from[1]);
    if (length < 1) return;
    const d = [2]f64{ (tip[0] - from[0]) / length, (tip[1] - from[1]) / length };
    const head = 14;
    const half_width = 6;
    c.ImDrawList_AddTriangleFilled(
        list,
        vec2(.{ tip[0] + d[0] * head, tip[1] + d[1] * head }),
        vec2(.{ tip[0] - d[1] * half_width, tip[1] + d[0] * half_width }),
        vec2(.{ tip[0] + d[1] * half_width, tip[1] - d[0] * half_width }),
        colour,
    );
}

fn line(list: *c.ImDrawList, a: [2]f64, b: [2]f64, colour: u32, thickness: f32) void {
    c.ImDrawList_AddLineEx(list, vec2(a), vec2(b), colour, thickness, 0);
}

fn vec2(point: [2]f64) c.ImVec2 {
    return .{ .x = @floatCast(point[0]), .y = @floatCast(point[1]) };
}

fn unit(axis: usize) Vec3 {
    var result: [3]f64 = @splat(0);
    result[axis] = 1;
    return result;
}

fn splat(value: f64) Vec3 {
    return @splat(value);
}

fn splat2(value: f64) [2]f64 {
    return .{ value, value };
}

fn dot(a: Vec3, b: Vec3) f64 {
    return @reduce(.Add, a * b);
}

fn normalize(vector: Vec3) Vec3 {
    return vector / splat(@sqrt(dot(vector, vector)));
}

const testing = std.testing;

fn testFrame() Frame {
    const origin = Bench.origin;
    const target: Vec3 = .{ origin[0], origin[1] + 2000, origin[2] };
    const position: Vec3 = .{ origin[0], origin[1] + 2000, origin[2] + 8000 };
    return .{
        .view = .{
            .position = position,
            .forward = normalize(target - position),
            .right = .{ 1, 0, 0 },
            .up = .{ 0, 1, 0 },
            .vertical_fov_degrees = 40,
            .aspect_scale = 1,
            .sun_direction = .{ 0, 1, 0 },
        },
        .display = .{ 1600, 900 },
        .grids = .{ .{ .min_corner = .{ -100, 0, -100 }, .voxel = 1, .size = .{ 200, 100, 200 } }, null, null, null },
    };
}

test "the cursor's ray through a projected point comes back to it" {
    const frame = testFrame();
    const point: Vec3 = .{ 300, Bench.origin[1] + 2500, -400 };
    const screen = project(frame, point).?;
    const direction = normalize(point - frame.view.position);
    const ray = cursorRay(frame, screen);
    inline for (0..3) |axis| try testing.expectApproxEqAbs(direction[axis], ray[axis], 1e-9);
}

test "a click on a box picks it, and dragging the x arrow moves it along x by the cursor's travel" {
    var placements: [volume_count]Placement = @splat(.{});
    const frame = testFrame();
    var editor: CloudEditor = .{ .active = true };
    const pivot = toWorld(placements[0].pivotAt(frame.grids[0].?));
    const centre = project(frame, pivot).?;
    // Just above the pivot, inside the box but clear of the plane's square.
    editor.update(.{ .left_pressed = true, .left_released = true, .cursor = .{ centre[0], centre[1] - 40 } }, .{}, &placements, frame);
    try testing.expectEqual(0, editor.selected.?);

    const gizmo = Gizmo.init(placements[0], frame.grids[0].?, frame).?;
    const tip = project(frame, gizmo.pivot + unit(0) * splat(gizmo.length)).?;
    const grab = [2]f64{ (centre[0] + tip[0]) / 2, (centre[1] + tip[1]) / 2 };
    editor.update(.{ .left_pressed = true, .cursor = grab }, .{}, &placements, frame);
    try testing.expectEqual(Handle{ .axis = 0 }, editor.drag.?.handle);
    const moved = project(frame, gizmo.pivot + Vec3{ 500, 0, 0 }).?;
    editor.update(.{ .cursor = .{ grab[0] + moved[0] - centre[0], grab[1] } }, .{}, &placements, frame);
    try testing.expectApproxEqAbs(500, placements[0].x_m, 1);
    try testing.expectEqual(0, placements[0].z_m);

    editor.update(.{ .cursor = grab }, .{ .cancel = true }, &placements, frame);
    try testing.expectEqual(0, placements[0].x_m);
    try testing.expectEqual(null, editor.drag);
}

test "a turned, scaled box is entered where its turned faces lie" {
    // 100 units by 50 about the pivot along x and z, then 200 by 100, along z and x.
    const grid: Bench.Grid = .{ .min_corner = .{ -100, 0, -50 }, .voxel = 1, .size = .{ 200, 100, 100 } };
    const placement: Placement = .{ .yaw_degrees = 90, .scale = 2 };
    const metres = Bench.origin[3];
    const at = toWorld(placement.pivotAt(grid)) + Vec3{ 0, 10 * metres, 0 };
    try testing.expectApproxEqAbs(1000, boxEntry(placement, grid, at + Vec3{ 2000, 0, 0 }, .{ -1, 0, 0 }).?, 1e-6);
    try testing.expectApproxEqAbs(1000, boxEntry(placement, grid, at + Vec3{ 0, 0, 3000 }, .{ 0, 0, -1 }).?, 1e-6);
    try testing.expectEqual(null, boxEntry(placement, grid, at + Vec3{ 2000, 0, 0 }, .{ 1, 0, 0 }));
}
