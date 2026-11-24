//! The parts of a job timed one after another, for one line of the log: a part runs
//! from where the one before ended, so that the parts add up to the whole.

const Laps = @This();

const std = @import("std");
const Io = std.Io;

io: Io,
last: Io.Timestamp,
names: [parts_max][]const u8,
milliseconds: [parts_max]f64,
count: usize,

const parts_max = 24;
/// What `write` fills at most.
pub const text_len = 40 * parts_max;

pub fn start(io: Io) Laps {
    return .{ .io = io, .last = .now(io, .awake), .names = undefined, .milliseconds = undefined, .count = 0 };
}

/// Ends the part `name`. A name ended before takes this time too: a loop's parts add up
/// over its rounds.
pub fn end(laps: *Laps, name: []const u8) void {
    const now: Io.Timestamp = .now(laps.io, .awake);
    const elapsed = @as(f64, @floatFromInt(laps.last.durationTo(now).toNanoseconds())) / std.time.ns_per_ms;
    laps.last = now;
    for (laps.names[0..laps.count], laps.milliseconds[0..laps.count]) |known, *sum| {
        if (std.mem.eql(u8, known, name)) {
            sum.* += elapsed;
            return;
        }
    }
    laps.names[laps.count] = name;
    laps.milliseconds[laps.count] = elapsed;
    laps.count += 1;
}

/// Each part's milliseconds in the order they first ended, then their sum.
pub fn write(laps: *const Laps, buffer: *[text_len]u8) []const u8 {
    var writer: Io.Writer = .fixed(buffer);
    var total: f64 = 0;
    for (laps.names[0..laps.count], laps.milliseconds[0..laps.count]) |name, elapsed| {
        total += elapsed;
        writer.print("{s} {d:.1}, ", .{ name, elapsed }) catch break;
    }
    writer.print("total {d:.1} ms", .{total}) catch {};
    return writer.buffered();
}
