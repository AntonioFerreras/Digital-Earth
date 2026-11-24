//! Stamps of the GPU's clock, each written as a command list runs (`CommandList.timestamp`)
//! and read by the host once that work is done, without waiting for it.

const c = @import("c");
const gpu = @import("../gpu.zig");

const Timer = @This();

handle: *c.en_timer,

/// `error.Unsupported` where the device has no timestamp queries.
pub fn init(device: gpu.Device, count: u32) gpu.Error!Timer {
    var handle: ?*c.en_timer = null;
    try gpu.check(c.en_timer_create(device.handle, count, &handle), "en_timer_create");
    return .{ .handle = handle.? };
}

pub fn deinit(timer: Timer) void {
    c.en_timer_destroy(timer.handle);
}

/// The stamps from `first`, in ticks of `Device.info().timestamp_frequency` a second, or
/// false while the work that last wrote any of them is still running; never blocks.
pub fn read(timer: Timer, first: u32, ticks: []u64) gpu.Error!bool {
    var ready: u32 = 0;
    try gpu.check(c.en_timer_read(timer.handle, first, @intCast(ticks.len), ticks.ptr, &ready), "en_timer_read");
    return ready != 0;
}
