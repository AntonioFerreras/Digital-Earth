//! The wisps that push a cumulus's edge in and out as its bricks are filled
//! (shaders/modes/cloud_bricks.slang), after the voxel cloud noise of Nubis³ (Schneider,
//! "Nubis Cubed", SIGGRAPH 2023 Advances): one table that tiles, which every cloud
//! reads, of "Curly-Alligator" noise at a low frequency in x and a high one in y.
//!
//! Alligator noise is Houdini's (SideFX's HDK example `alligator.C`): a point jittered
//! within each lattice cell raises a smooth bump a cell in radius, as tall as a height
//! drawn for the cell, and the noise is the tallest bump at a place less the next
//! tallest, so the cells are rounded and crease where they meet. Curly-Alligator is
//! its octaves turned inside out and read where curl noise carries the place: holes
//! where the tall bumps were, dragged into curled streaks, as the slide's images are.

const WispTable = @This();

const std = @import("std");
const Allocator = std.mem.Allocator;
const BillowTables = @import("BillowTables.zig");

/// Per texel: the low and the high frequency's noise, each stretched to span one and
/// taken about its mean, so that the wisps push a cloud's edge out as much as in.
noise: [][2]f32,

/// Texels per axis: a period's, and the first again, so that a reading between the
/// last and the first needs no wrap.
pub const texels_per_period = 128;
pub const size = texels_per_period + 1;

/// The alligator cells across a period at each frequency's coarsest octave, counted
/// off the Nubis³ slide's images of its table.
const frequency_cells = [2]i32{ 4, 8 };
/// Houdini's fractal defaults: octaves each of twice the frequency and half the
/// height of the one before.
const octave_count = 3;
const octave_gain = 0.5;
/// The curl noise's lattice cells across a period at its coarsest octave, as many as
/// the alligator's, and how far it carries a place, in the alligator's cells for a
/// curl of unit gradients: matched by eye to the slide's images.
const curl_octave_count = 2;
const curl_carry = 0.25;
/// The length of the gradient noise's lattice gradients, Perlin's edge directions.
const gradient_length = std.math.sqrt2;

const value_seed = 3;
const jitter_seeds = [3]u32{ 11, 29, 47 };
const curl_seed = 61;
const frequency_seed = 97;

/// Fills the table on every core, a slice along z to a thread at a time; the slices of
/// a thread that would not start, on this one.
pub fn init(gpa: Allocator) Allocator.Error!WispTable {
    const noise = try gpa.alloc([2]f32, size * size * size);
    errdefer gpa.free(noise);
    const threads = try gpa.alloc(std.Thread, std.Thread.getCpuCount() catch 1);
    defer gpa.free(threads);
    var spawned: usize = 0;
    for (threads) |*thread| {
        thread.* = std.Thread.spawn(.{}, fillSlices, .{ noise, spawned, threads.len }) catch break;
        spawned += 1;
    }
    for (spawned..threads.len) |first| fillSlices(noise, first, threads.len);
    for (threads[0..spawned]) |thread| thread.join();
    for (0..2) |channel| try stretch(gpa, noise, channel);
    return .{ .noise = noise };
}

/// The slices along z from `first` on, every `stride`th.
fn fillSlices(noise: [][2]f32, first: usize, stride: usize) void {
    var z = first;
    while (z < size) : (z += stride) for (0..size) |y| for (0..size) |x| {
        var place: [3]f32 = undefined;
        for (&place, [3]usize{ x, y, z }) |*p, texel| p.* = @as(f32, @floatFromInt(texel)) / texels_per_period;
        const index = x + size * (y + size * z);
        for (&noise[index], frequency_cells, 0..) |*out, cells, frequency| {
            out.* = curlyAlligator(place, cells, @as(u32, @intCast(frequency)) * frequency_seed);
        }
    };
}

pub fn deinit(table: *WispTable, gpa: Allocator) void {
    gpa.free(table.noise);
    table.* = undefined;
}

/// Curly-Alligator at `place`, in periods, of `cells` cells a period at its coarsest.
fn curlyAlligator(place: [3]f32, cells: i32, seed: u32) f32 {
    var carried = place;
    var curl_cells = cells;
    var gain: f32 = 1;
    for (0..curl_octave_count) |octave| {
        const curl_seeds = seed +% curl_seed +% 2 * @as(u32, @intCast(octave));
        var at: [3]f32 = undefined;
        for (&at, place) |*a, p| a.* = p * @as(f32, @floatFromInt(curl_cells));
        const across = BillowTables.gradientNoise(at, curl_cells, curl_seeds);
        const along = BillowTables.gradientNoise(at, curl_cells, curl_seeds +% 1);
        const curl = cross(across[0..3].*, along[0..3].*);
        for (&carried, curl) |*c, flow| c.* += gain * curl_carry * flow / (gradient_length * gradient_length * @as(f32, @floatFromInt(cells)));
        curl_cells *= 2;
        gain *= octave_gain;
    }
    var sum: f32 = 0;
    var total: f32 = 0;
    gain = 1;
    var octave_cells = cells;
    for (0..octave_count) |octave| {
        var at: [3]f32 = undefined;
        for (&at, carried) |*a, c| a.* = c * @as(f32, @floatFromInt(octave_cells));
        sum += gain * alligator(at, octave_cells, seed +% 5 * @as(u32, @intCast(octave)));
        total += gain;
        gain *= octave_gain;
        octave_cells *= 2;
    }
    return 1 - sum / total;
}

/// Houdini's alligator noise at `at`, in cells of a lattice that repeats every
/// `lattice_period` cells.
fn alligator(at: [3]f32, lattice_period: i32, seed: u32) f32 {
    var cell: [3]i32 = undefined;
    for (at, &cell) |a, *c| c.* = @intFromFloat(@floor(a));
    // The tallest two bumps.
    var tallest: f32 = 0;
    var next: f32 = 0;
    var dz: i32 = -1;
    while (dz <= 1) : (dz += 1) {
        var dy: i32 = -1;
        while (dy <= 1) : (dy += 1) {
            var dx: i32 = -1;
            while (dx <= 1) : (dx += 1) {
                const wrapped = BillowTables.wrapped(.{ cell[0] + dx, cell[1] + dy, cell[2] + dz }, lattice_period);
                var squared: f32 = 0;
                for (at, cell, [3]i32{ dx, dy, dz }, jitter_seeds) |a, c, d, jitter_seed| {
                    const centre = @as(f32, @floatFromInt(c + d)) + unit(BillowTables.latticeHash(wrapped, seed +% jitter_seed));
                    squared += (a - centre) * (a - centre);
                }
                if (squared >= 1) continue;
                const falloff = 1 - @sqrt(squared);
                const bump = unit(BillowTables.latticeHash(wrapped, seed +% value_seed)) * falloff * falloff * (3 - 2 * falloff);
                if (bump > tallest) {
                    next = tallest;
                    tallest = bump;
                } else if (bump > next) next = bump;
            }
        }
    }
    return tallest - next;
}

fn unit(hash: u32) f32 {
    return @as(f32, @floatFromInt(hash)) / 4294967296.0;
}

fn cross(a: [3]f32, b: [3]f32) [3]f32 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

/// Stretches `channel` of `noise` so that its 2nd and 98th percentiles land on 0 and 1,
/// then takes it about its mean.
fn stretch(gpa: Allocator, noise: [][2]f32, channel: usize) Allocator.Error!void {
    const values = try gpa.alloc(f32, noise.len);
    defer gpa.free(values);
    for (values, noise) |*value, texel| value.* = texel[channel];
    std.mem.sortUnstable(f32, values, {}, std.sort.asc(f32));
    const low = values[values.len / 50];
    const high = values[values.len - values.len / 50];
    var sum: f64 = 0;
    for (noise) |*texel| {
        texel[channel] = std.math.clamp((texel[channel] - low) / (high - low), 0, 1);
        sum += texel[channel];
    }
    const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(noise.len)));
    for (noise) |*texel| texel[channel] -= mean;
}
