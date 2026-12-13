//! Key bindings of the viewer, by physical key (scancode) so WASD keeps its shape on
//! every keyboard layout.

const std = @import("std");
const c = @import("c");
const Camera = @import("Camera.zig");
const CloudEditor = @import("CloudEditor.zig");
const Window = @import("../platform/Window.zig");

const Controls = @This();

move_forward: Scancode = c.SDL_SCANCODE_W,
move_back: Scancode = c.SDL_SCANCODE_S,
move_left: Scancode = c.SDL_SCANCODE_A,
move_right: Scancode = c.SDL_SCANCODE_D,
move_up: Scancode = c.SDL_SCANCODE_SPACE,
move_down: Scancode = c.SDL_SCANCODE_LCTRL,
boost: Scancode = c.SDL_SCANCODE_LSHIFT,
up_radial: Scancode = c.SDL_SCANCODE_Q,
up_world_y: Scancode = c.SDL_SCANCODE_E,
teleport: Scancode = c.SDL_SCANCODE_R,
save_config: Scancode = c.SDL_SCANCODE_I,
load_config: Scancode = c.SDL_SCANCODE_O,
screenshot: Scancode = c.SDL_SCANCODE_P,
toggle_gui: Scancode = c.SDL_SCANCODE_G,
/// The cloud bench's editor, Blender's keys: G, R and S pick the handles that move,
/// turn and scale, and X, Y and Z the axis a move keeps to.
toggle_edit: Scancode = c.SDL_SCANCODE_TAB,
edit_move: Scancode = c.SDL_SCANCODE_G,
edit_turn: Scancode = c.SDL_SCANCODE_R,
edit_scale: Scancode = c.SDL_SCANCODE_S,
edit_axes: [3]Scancode = .{ c.SDL_SCANCODE_X, c.SDL_SCANCODE_Y, c.SDL_SCANCODE_Z },
edit_cancel: Scancode = c.SDL_SCANCODE_ESCAPE,

pub const Scancode = u16;

/// Everything one frame of input asks for.
pub const Intent = struct {
    motion: Camera.Motion,
    /// Right-button travel in pixels, which moves the cloud bench's sun, and whether the
    /// button is still down.
    sun_drag: [2]f64,
    sun_drag_held: bool,
    /// Mouse-wheel zoom notches (positive = scroll up = zoom in).
    zoom: f64,
    save_config: bool,
    load_config: bool,
    screenshot: bool,
    toggle_gui: bool,
    toggle_edit: bool,
    edit: CloudEditor.Keys,
};

/// Movement keys act while held; every other binding acts once per press. While
/// `editing`, the camera flies and looks only while the right button is held, and the
/// editor takes the keys the rest of the time.
pub fn map(controls: Controls, input: Window.Input, editing: bool) Intent {
    const held = input.held;
    const pressed = input.pressed;
    const flying = !editing or input.right_held;
    const editor_keys = editing and !flying;
    return .{
        .motion = if (!flying) .{} else .{
            .forward = axis(held, controls.move_forward, controls.move_back),
            .left = axis(held, controls.move_left, controls.move_right),
            .up = axis(held, controls.move_up, controls.move_down),
            .boost = held.isSet(controls.boost),
            .drag = input.drag,
            // E wins over Q, matching the order the original viewer applied them in.
            .up_mode = if (pressed.isSet(controls.up_world_y))
                .world_y
            else if (pressed.isSet(controls.up_radial))
                .radial
            else
                null,
            .teleport = pressed.isSet(controls.teleport),
        },
        .sun_drag = if (editing) .{ 0, 0 } else input.right_drag,
        .sun_drag_held = !editing and input.right_held,
        .zoom = input.wheel,
        .save_config = pressed.isSet(controls.save_config),
        .load_config = pressed.isSet(controls.load_config),
        .screenshot = pressed.isSet(controls.screenshot),
        .toggle_gui = !editing and pressed.isSet(controls.toggle_gui),
        .toggle_edit = pressed.isSet(controls.toggle_edit),
        .edit = if (!editor_keys) .{} else .{
            .tool = if (pressed.isSet(controls.edit_move))
                .move
            else if (pressed.isSet(controls.edit_turn))
                .turn
            else if (pressed.isSet(controls.edit_scale))
                .scale
            else
                null,
            .axis = for (controls.edit_axes, 0..) |key, index| {
                if (pressed.isSet(key)) break @intCast(index);
            } else null,
            .cancel = pressed.isSet(controls.edit_cancel),
        },
    };
}

fn axis(held: Window.KeySet, positive: Scancode, negative: Scancode) f64 {
    const positive_value: f64 = @floatFromInt(@intFromBool(held.isSet(positive)));
    const negative_value: f64 = @floatFromInt(@intFromBool(held.isSet(negative)));
    return positive_value - negative_value;
}

test "held keys thrust, opposite keys cancel, presses fire once" {
    const controls: Controls = .{};
    var input: Window.Input = .{ .drag = .{ 0.25, -0.5 } };
    input.held.set(controls.move_forward);
    input.held.set(controls.move_left);
    input.held.set(controls.move_right);
    input.held.set(controls.boost);
    input.pressed.set(controls.up_radial);
    input.pressed.set(controls.toggle_gui);

    const intent = controls.map(input, false);
    try std.testing.expectEqual(1, intent.motion.forward);
    try std.testing.expectEqual(0, intent.motion.left);
    try std.testing.expectEqual(0, intent.motion.up);
    try std.testing.expect(intent.motion.boost);
    try std.testing.expectEqual(input.drag, intent.motion.drag);
    try std.testing.expectEqual(Camera.UpMode.radial, intent.motion.up_mode.?);
    try std.testing.expect(!intent.motion.teleport);
    try std.testing.expect(intent.toggle_gui);
    try std.testing.expect(!intent.save_config);

    input.pressed.set(controls.up_world_y);
    try std.testing.expectEqual(Camera.UpMode.world_y, controls.map(input, false).motion.up_mode.?);
}

test "editing, the keys go to the editor until the right button flies the camera" {
    const controls: Controls = .{};
    var input: Window.Input = .{ .drag = .{ 0.25, 0 }, .right_drag = .{ 3, 4 } };
    input.held.set(controls.move_back);
    // G toggles the panel, but picks the move handles while editing.
    input.pressed.set(controls.edit_move);
    input.pressed.set(controls.edit_axes[2]);

    const editing = controls.map(input, true);
    try std.testing.expectEqual(0, editing.motion.forward);
    try std.testing.expectEqual([2]f64{ 0, 0 }, editing.motion.drag);
    try std.testing.expectEqual(CloudEditor.Tool.move, editing.edit.tool.?);
    try std.testing.expectEqual(2, editing.edit.axis.?);
    try std.testing.expect(!editing.toggle_gui);
    try std.testing.expect(!editing.sun_drag_held);

    input.right_held = true;
    const flying = controls.map(input, true);
    try std.testing.expectEqual(-1, flying.motion.forward);
    try std.testing.expectEqual(input.drag, flying.motion.drag);
    try std.testing.expectEqual(null, flying.edit.tool);
    try std.testing.expectEqual([2]f64{ 0, 0 }, flying.sun_drag);
}
