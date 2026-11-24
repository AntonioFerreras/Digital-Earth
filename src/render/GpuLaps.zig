//! The parts of a frame's GPU work timed one after another by the GPU's own clock: a
//! part runs from the stamp before it to its own, so that the parts add up to the work
//! between `begin` and the last `end`. A frame's stamps are read once its work has run,
//! which nothing waits for: while every place for a frame's stamps holds one not yet
//! read, frames go untimed.

const GpuLaps = @This();

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../gpu.zig");

/// Null where the device has no timestamps: nothing is then stamped or reported.
timer: ?gpu.Timer,
ticks_per_millisecond: f64,
frames: [ring]Frame,
/// The place of the frame being recorded, or null for a frame that goes untimed.
frame: ?usize,
/// The frame read last, and every frame read so far summed.
latest: Report,
total: Report,

/// Frames whose stamps may wait to be read at once.
const ring = 4;
pub const parts_max = 47;
/// A frame's stamps: where it begins, then each part's end.
const stamps = parts_max + 1;

const Frame = struct {
    names: [parts_max][]const u8 = undefined,
    /// The parts stamped and not yet read; none for a free place.
    count: usize = 0,
    /// Where the frame read from this place before began.
    read_from: ?u64 = null,
};

pub const Report = struct {
    names: [parts_max][]const u8 = undefined,
    milliseconds: [parts_max]f64 = undefined,
    /// The frames each part ran in.
    runs: [parts_max]u32 = undefined,
    count: usize = 0,
    /// The frames summed.
    frames: u32 = 0,

    /// What `write` fills at most.
    pub const text_len = 48 * parts_max;

    /// Each part's milliseconds, over the frames it ran in and then how many of the
    /// report's those are, in the order the parts first ended.
    pub fn write(report: *const Report, buffer: *[text_len]u8) []const u8 {
        var writer: std.Io.Writer = .fixed(buffer);
        for (report.names[0..report.count], report.milliseconds[0..report.count], report.runs[0..report.count], 0..) |name, elapsed, runs, index| {
            writer.print("{s}{s} {d:.3} ({d})", .{ if (index > 0) ", " else "", name, elapsed / @as(f64, @floatFromInt(runs)), runs }) catch break;
        }
        return writer.buffered();
    }

    /// Adds `elapsed` to the part `name`, as `runs` more frames'.
    fn add(report: *Report, name: []const u8, elapsed: f64, runs: u32) void {
        for (report.names[0..report.count], report.milliseconds[0..report.count], report.runs[0..report.count]) |known, *sum, *ran| {
            if (std.mem.eql(u8, known, name)) {
                sum.* += elapsed;
                ran.* += runs;
                return;
            }
        }
        report.names[report.count] = name;
        report.milliseconds[report.count] = elapsed;
        report.runs[report.count] = runs;
        report.count += 1;
    }
};

pub fn init(device: gpu.Device) gpu.Error!GpuLaps {
    const frequency = device.info().timestamp_frequency;
    return .{
        .timer = if (frequency > 0) try .init(device, ring * stamps) else null,
        .ticks_per_millisecond = @as(f64, @floatFromInt(frequency)) / std.time.ms_per_s,
        .frames = @splat(.{}),
        .frame = null,
        .latest = .{},
        .total = .{},
    };
}

pub fn deinit(laps: GpuLaps) void {
    if (laps.timer) |timer| timer.deinit();
}

/// Starts a frame's clock in `command_list`, in a place whose last frame has been read.
pub fn begin(laps: *GpuLaps, command_list: gpu.CommandList) gpu.Error!void {
    const timer = laps.timer orelse return;
    try laps.finish();
    laps.frame = for (laps.frames, 0..) |frame, place| {
        if (frame.count == 0) break place;
    } else null;
    if (laps.frame) |place| try command_list.timestamp(timer, @intCast(place * stamps));
}

/// Ends the part `name`, which must outlive the reports, in `command_list`.
pub fn end(laps: *GpuLaps, command_list: gpu.CommandList, name: []const u8) gpu.Error!void {
    const place = laps.frame orelse return;
    const frame = &laps.frames[place];
    assert(frame.count < parts_max);
    frame.names[frame.count] = name;
    frame.count += 1;
    try command_list.timestamp(laps.timer.?, @intCast(place * stamps + frame.count));
}

/// Reads every frame whose work has run: all of them, once the device is idle.
pub fn finish(laps: *GpuLaps) gpu.Error!void {
    if (laps.timer == null) return;
    for (0..ring) |place| try laps.read(place);
}

/// Adds the frame at `place` to the reports and frees the place, if its work has run.
fn read(laps: *GpuLaps, place: usize) gpu.Error!void {
    const frame = &laps.frames[place];
    if (frame.count == 0) return;
    var ticks: [stamps]u64 = undefined;
    if (!try laps.timer.?.read(@intCast(place * stamps), ticks[0 .. frame.count + 1])) return;
    // A stamp keeps the frame before's value until this frame's work reaches it: the
    // frame has run once its first stamp is new and none comes before the one ahead.
    if (frame.read_from == ticks[0]) return;
    for (ticks[0..frame.count], ticks[1 .. frame.count + 1]) |from, to| {
        if (to < from) return;
    }
    defer frame.count = 0;
    frame.read_from = ticks[0];
    laps.latest = .{ .frames = 1 };
    laps.total.frames += 1;
    for (frame.names[0..frame.count], ticks[0..frame.count], ticks[1 .. frame.count + 1]) |name, from, to| {
        const elapsed = @as(f64, @floatFromInt(to -% from)) / laps.ticks_per_millisecond;
        // A loop's parts add up over its rounds within the frame.
        laps.latest.add(name, elapsed, 0);
    }
    for (laps.latest.names[0..laps.latest.count], laps.latest.milliseconds[0..laps.latest.count], laps.latest.runs[0..laps.latest.count]) |name, elapsed, *runs| {
        runs.* = 1;
        laps.total.add(name, elapsed, 1);
    }
}
