//! A line at the top middle of the screen naming the setting the panel last changed and
//! the value it took. It holds for `hold_s`, then fades out over `fade_s`.

const std = @import("std");
const c = @import("c");
const scene = @import("../render/scene.zig");
const Config = @import("Config.zig");
const bench_labels = @import("bench_labels.zig");

const SettingToast = @This();

const hold_s = 2;
const fade_s = 2;
const top_px = 24;
const text_scale = 6;
const outline_px = 4;
/// Copies of the text in black around a ring, enough that a thick outline stays round.
const outline_stamps = 16;

/// The camera and the sun are steered continuously, and a line for each step would
/// cover the view; the panel's visibility is no setting of the image.
const unannounced = [_][]const u8{ "camera", "sun", "bench_sun", "gui_visible" };

text: [160:0]u8 = @splat(0),
shown_at_s: ?f64 = null,

/// Announces what differs between `before` and `after`, the config either side of the
/// panel's draw. Strings are compared by address, so a freed `before` string is never read.
pub fn note(toast: *SettingToast, before: *const Config, after: *const Config, now_s: f64) void {
    var diff: Diff = .{ .text = &toast.text };
    const info = @typeInfo(Config).@"struct";
    inline for (info.field_names, info.field_types) |name, Field| {
        const announced = comptime for (unannounced) |skipped| {
            if (std.mem.eql(u8, skipped, name)) break false;
        } else true;
        if (announced) {
            // The bench's settings are the panel's own section; their prefix adds nothing.
            const path = if (comptime std.mem.eql(u8, name, "cloud_bench")) "" else name;
            diff.walk(Field, &@field(before, name), &@field(after, name), path);
        }
    }
    if (diff.count == 0) return;
    if (diff.count > 1) {
        const end = std.mem.findScalar(u8, &toast.text, 0).?;
        _ = std.mem.printSentinel(toast.text[end..], "  (+{d} more)", .{diff.count - 1}, 0) catch {};
    }
    toast.shown_at_s = now_s;
}

pub fn draw(toast: *const SettingToast, now_s: f64) void {
    const shown_at_s = toast.shown_at_s orelse return;
    const age_s = now_s - shown_at_s;
    if (age_s >= hold_s + fade_s) return;
    const opacity = 1 - std.math.clamp((age_s - hold_s) / fade_s, 0, 1);
    const alpha: c.ImU32 = @intFromFloat(@round(opacity * 255));
    const black = alpha << 24;
    const white = black | 0x00ffffff;

    const list = c.ImGui_GetForegroundDrawList();
    const font = c.ImGui_GetFont();
    const size = c.ImGui_GetFontSize() * text_scale;
    const width = c.ImGui_CalcTextSize(&toast.text).x * text_scale;
    const left = (c.ImGui_GetIO().*.DisplaySize.x - width) / 2;
    for (0..outline_stamps) |stamp| {
        const angle = std.math.tau * @as(f32, @floatFromInt(stamp)) / outline_stamps;
        c.ImDrawList_AddTextImFontPtr(list, font, size, .{ .x = left + @cos(angle) * outline_px, .y = top_px + @sin(angle) * outline_px }, black, &toast.text);
    }
    c.ImDrawList_AddTextImFontPtr(list, font, size, .{ .x = left, .y = top_px }, white, &toast.text);
}

const Diff = struct {
    text: *[160:0]u8,
    count: usize = 0,

    fn walk(diff: *Diff, comptime T: type, before: *const T, after: *const T, path: []const u8) void {
        var label: [96]u8 = undefined;
        switch (@typeInfo(T)) {
            .@"struct" => |info| inline for (info.field_names, info.field_types) |name, Field| {
                // The bench's settings go by the names the panel shows them under.
                const shown = if (T == scene.CloudBench) comptime bench_labels.of(name) else name;
                diff.walk(Field, &@field(before, name), &@field(after, name), join(&label, path, shown));
            },
            .array => |info| for (before, after, 0..) |*from, *to, index| {
                const indexed = std.fmt.bufPrint(&label, "{s} {d}", .{ path, index }) catch path;
                diff.walk(info.child, from, to, indexed);
            },
            else => if (!std.meta.eql(before.*, after.*)) diff.record(T, path, after.*),
        }
    }

    /// Writes the first change only; the rest are counted.
    fn record(diff: *Diff, comptime T: type, path: []const u8, value: T) void {
        diff.count += 1;
        if (diff.count > 1) return;
        var label: [96]u8 = undefined;
        const spaced = label[0..@min(path.len, label.len)];
        for (spaced, path[0..spaced.len]) |*to, from| to.* = if (from == '_') ' ' else from;
        const text = diff.text;
        _ = switch (@typeInfo(T)) {
            .float => std.mem.printSentinel(text, "{s}: {d:.3}", .{ spaced, value }, 0),
            .bool => std.mem.printSentinel(text, "{s}: {s}", .{ spaced, if (value) "on" else "off" }, 0),
            .@"enum" => std.mem.printSentinel(text, "{s}: {t}", .{ spaced, value }, 0),
            .pointer => std.mem.printSentinel(text, "{s}: {s}", .{ spaced, if (value.len > 0) value else "none" }, 0),
            else => std.mem.printSentinel(text, "{s}: {any}", .{ spaced, value }, 0),
        } catch {
            text[text.len - 1] = 0;
        };
    }
};

fn join(buffer: []u8, path: []const u8, name: []const u8) []const u8 {
    if (path.len == 0) return name;
    return std.fmt.bufPrint(buffer, "{s} {s}", .{ path, name }) catch name;
}
