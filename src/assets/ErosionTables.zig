//! The billows as games' clouds take them, for ProceduralCloud's `Noise.eroded`: every
//! scale's shift of the surface summed ahead of time into two tables that tile, the
//! coarsest scale's and the finer ones' together, which a march reads at the point it
//! stands at, a fetch each (shaders/clouds/sphere_density.slang).
//!
//! The noise is ProceduralCloud's billows on lattices that repeat with their table.
//! Each scale is stretched and centred over its table as a pass calibrates it over a
//! cloud's surface, so the tables are every cloud's; a cloud reads them from a place
//! of its own, by its seed.
//!
//! Both sides read a table as BillowTables' are read, between its texels' centres.

const ErosionTables = @This();

const std = @import("std");
const Allocator = std.mem.Allocator;
const BillowTables = @import("BillowTables.zig");
const ProceduralCloud = @import("ProceduralCloud.zig");

/// Per texel, how far out the coarsest scale moves the surface, in recipe units, and
/// how far the finer scales do together; both hold what a half float holds.
coarse: []f32,
detail: []f32,

/// The coarsest scale's billows in a period of `coarse`, and the next scale's in one
/// of `detail`.
pub const billows_per_period = 4;
/// The tables' periods, in recipe units.
pub const coarse_period = billows_per_period * ProceduralCloud.element_size;
pub const detail_period = coarse_period * ProceduralCloud.size_falloff;
pub const size = BillowTables.size;
const texels = size - 1;
/// The most the tables move the surface, either way: both, and `detail` alone.
pub const reach = ProceduralCloud.reach_max;
pub const detail_reach = reach - ProceduralCloud.amplitude;
/// A finer scale's billows for one of the scale before.
const finer_billows: comptime_int = @intFromFloat(@round(1.0 / ProceduralCloud.size_falloff));

comptime {
    // A period of `detail` holds a whole number of every finer scale's billows.
    std.debug.assert(finer_billows * ProceduralCloud.size_falloff == 1);
}

pub fn init(gpa: Allocator) Allocator.Error!ErosionTables {
    const coarse = try gpa.alloc(f32, size * size * size);
    errdefer gpa.free(coarse);
    const detail = try gpa.alloc(f32, size * size * size);
    errdefer gpa.free(detail);
    @memset(coarse, 0);
    @memset(detail, 0);
    const noise = try gpa.alloc(f32, texels * texels * texels);
    defer gpa.free(noise);
    const sorted = try gpa.alloc(f32, noise.len);
    defer gpa.free(sorted);
    const threads = try gpa.alloc(std.Thread, (std.Thread.getCpuCount() catch 1) - 1);
    defer gpa.free(threads);

    var amplitude: f32 = ProceduralCloud.amplitude;
    var billows: i32 = billows_per_period;
    var seed: u32 = 0;
    for (0..ProceduralCloud.pass_count) |scale| {
        if (scale > 1) billows *= finer_billows;
        const fill: Fill = .{ .noise = noise, .billows = billows, .seed = seed };
        const slices = std.math.divCeil(usize, texels, threads.len + 1) catch unreachable;
        var started: usize = 0;
        while (started < threads.len) : (started += 1) {
            threads[started] = std.Thread.spawn(.{}, Fill.run, .{ fill, @min(started * slices, texels), @min((started + 1) * slices, texels) }) catch break;
        }
        // This thread takes what is left: all of it where none was spawned.
        fill.run(@min(started * slices, texels), texels);
        for (threads[0..started]) |thread| thread.join();
        // The stretch and the mean of `Pass.calibrate`, over the whole period.
        @memcpy(sorted, noise);
        std.mem.sortUnstable(f32, sorted, {}, std.sort.asc(f32));
        const low = ProceduralCloud.percentile(sorted, 0.02);
        const high = ProceduralCloud.percentile(sorted, 0.98);
        var sum: f64 = 0;
        for (noise) |*value| {
            value.* = std.math.clamp((value.* - low) / (high - low), 0, 1);
            sum += value.*;
        }
        const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(noise.len)));
        const table = if (scale == 0) coarse else detail;
        // The last texel along an axis is the first again.
        for (0..size) |z| for (0..size) |y| for (0..size) |x| {
            const normalized = noise[x % texels + texels * (y % texels + texels * (z % texels))];
            table[x + size * (y + size * z)] += std.math.clamp(2 * amplitude * (normalized - mean), -amplitude, amplitude);
        };
        amplitude *= ProceduralCloud.amplitude_falloff;
        seed +%= ProceduralCloud.scale_seed_step;
    }
    for ([2][]f32{ coarse, detail }) |table| {
        for (table) |*value| value.* = @as(f16, @floatCast(value.*));
    }
    return .{ .coarse = coarse, .detail = detail };
}

/// One scale's noise over a period, a slice of the table's z to a thread.
const Fill = struct {
    noise: []f32,
    billows: i32,
    seed: u32,

    fn run(fill: Fill, first: usize, end: usize) void {
        const per_texel = @as(f32, @floatFromInt(fill.billows)) / texels;
        for (first..end) |z| for (0..texels) |y| for (0..texels) |x| {
            const point = [3]f32{ @as(f32, @floatFromInt(x)) * per_texel, @as(f32, @floatFromInt(y)) * per_texel, @as(f32, @floatFromInt(z)) * per_texel };
            fill.noise[x + texels * (y + texels * z)] = ProceduralCloud.billows(point, 1, fill.seed, fill.billows);
        };
    }
};

pub fn deinit(tables: *ErosionTables, gpa: Allocator) void {
    gpa.free(tables.detail);
    gpa.free(tables.coarse);
    tables.* = undefined;
}

/// `table` as the half floats a texture takes; the caller frees them.
pub fn halves(gpa: Allocator, table: []const f32) Allocator.Error![]f16 {
    const result = try gpa.alloc(f16, table.len);
    for (result, table) |*out, value| out.* = @floatCast(value);
    return result;
}

/// `table`, of `period` recipe units, at `point`.
fn read(table: []const f32, point: [3]f32, period: f32) f32 {
    var cells: [3]f32 = undefined;
    for (&cells, point) |*cell, p| cell.* = p * BillowTables.period / period;
    var sum: f32 = 0;
    for (BillowTables.corners(cells)) |corner| sum += corner.weight * table[corner.index];
    return sum;
}

/// How far out the billows move the surface at `point`, in recipe units.
pub fn shift(tables: *const ErosionTables, point: [3]f32) f32 {
    return read(tables.coarse, point, coarse_period) + read(tables.detail, point, detail_period);
}

/// Where a cloud of seed `seed` reads the tables from, in recipe units from its point.
pub fn offset(seed: u32) [3]f32 {
    var result = BillowTables.offset(seed);
    for (&result) |*out| out.* *= coarse_period / @as(f32, BillowTables.period);
    return result;
}

test "the tables read the same a period on, within their reach" {
    const gpa = std.testing.allocator;
    var tables = try init(gpa);
    defer tables.deinit(gpa);
    const here = tables.shift(.{ 0.3, 4.9, 0.02 });
    const on = tables.shift(.{ 0.3 + coarse_period, 4.9 - coarse_period, 0.02 + 2 * coarse_period });
    try std.testing.expectApproxEqAbs(here, on, 1e-4);
    for (tables.coarse, tables.detail) |coarse, detail| try std.testing.expect(@abs(coarse + detail) <= reach + 1e-3);
}
