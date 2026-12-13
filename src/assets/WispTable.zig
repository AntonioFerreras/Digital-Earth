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

const AlligatorCell = struct {
    jitter: [3]f32,
    height: f32,
};

const WispTables = struct {
    curl_across_f0_o0: [4 * 4 * 4]u8,
    curl_along_f0_o0: [4 * 4 * 4]u8,
    curl_across_f0_o1: [8 * 8 * 8]u8,
    curl_along_f0_o1: [8 * 8 * 8]u8,
    curl_across_f1_o0: [8 * 8 * 8]u8,
    curl_along_f1_o0: [8 * 8 * 8]u8,
    curl_across_f1_o1: [16 * 16 * 16]u8,
    curl_along_f1_o1: [16 * 16 * 16]u8,
    alli_f0_o0: [4 * 4 * 4]AlligatorCell,
    alli_f0_o1: [8 * 8 * 8]AlligatorCell,
    alli_f0_o2: [16 * 16 * 16]AlligatorCell,
    alli_f1_o0: [8 * 8 * 8]AlligatorCell,
    alli_f1_o1: [16 * 16 * 16]AlligatorCell,
    alli_f1_o2: []AlligatorCell,
};

fn buildAlligatorCells(out: []AlligatorCell, lattice_period: i32, seed: u32) void {
    const p: usize = @intCast(lattice_period);
    std.debug.assert(out.len == p * p * p);
    for (0..p) |z| for (0..p) |y| for (0..p) |x| {
        const cell = [3]i32{ @intCast(x), @intCast(y), @intCast(z) };
        var jitter: [3]f32 = undefined;
        for (&jitter, jitter_seeds) |*j, jitter_seed| {
            j.* = unit(BillowTables.latticeHash(cell, seed +% jitter_seed));
        }
        out[x + p * (y + p * z)] = .{
            .jitter = jitter,
            .height = unit(BillowTables.latticeHash(cell, seed +% value_seed)),
        };
    };
}

/// Fills the table on every core, a slice along z to a thread at a time; the slices of
/// a thread that would not start, on this one.
pub fn init(gpa: Allocator) Allocator.Error!WispTable {
    const noise = try gpa.alloc([2]f32, size * size * size);
    errdefer gpa.free(noise);
    const alli_f1_o2 = try gpa.alloc(AlligatorCell, 32 * 32 * 32);
    defer gpa.free(alli_f1_o2);

    var tables: WispTables = undefined;
    tables.alli_f1_o2 = alli_f1_o2;
    const s0: u32 = 0;
    const s1: u32 = frequency_seed;
    BillowTables.buildGradientTable(&tables.curl_across_f0_o0, 4, s0 +% curl_seed);
    BillowTables.buildGradientTable(&tables.curl_along_f0_o0, 4, s0 +% curl_seed +% 1);
    BillowTables.buildGradientTable(&tables.curl_across_f0_o1, 8, s0 +% curl_seed +% 2);
    BillowTables.buildGradientTable(&tables.curl_along_f0_o1, 8, s0 +% curl_seed +% 3);
    BillowTables.buildGradientTable(&tables.curl_across_f1_o0, 8, s1 +% curl_seed);
    BillowTables.buildGradientTable(&tables.curl_along_f1_o0, 8, s1 +% curl_seed +% 1);
    BillowTables.buildGradientTable(&tables.curl_across_f1_o1, 16, s1 +% curl_seed +% 2);
    BillowTables.buildGradientTable(&tables.curl_along_f1_o1, 16, s1 +% curl_seed +% 3);
    buildAlligatorCells(&tables.alli_f0_o0, 4, s0);
    buildAlligatorCells(&tables.alli_f0_o1, 8, s0 +% 5);
    buildAlligatorCells(&tables.alli_f0_o2, 16, s0 +% 10);
    buildAlligatorCells(&tables.alli_f1_o0, 8, s1);
    buildAlligatorCells(&tables.alli_f1_o1, 16, s1 +% 5);
    buildAlligatorCells(tables.alli_f1_o2, 32, s1 +% 10);

    const cpu_count = @min(texels_per_period, std.Thread.getCpuCount() catch 1);
    var stack_threads: [64]std.Thread = undefined;
    const n_threads = @min(cpu_count, stack_threads.len);
    var spawned: usize = 0;
    if (n_threads > 1) {
        for (stack_threads[0 .. n_threads - 1]) |*thread| {
            thread.* = std.Thread.spawn(.{}, fillSlices, .{ noise, &tables, spawned + 1, n_threads }) catch break;
            spawned += 1;
        }
    }
    fillSlices(noise, &tables, 0, n_threads);
    for (spawned + 1..n_threads) |first| fillSlices(noise, &tables, first, n_threads);
    for (stack_threads[0..spawned]) |thread| thread.join();

    copyPeriodicBorder(noise);
    for (0..2) |channel| try stretch(gpa, noise, channel);
    return .{ .noise = noise };
}

fn copyPeriodicBorder(noise: [][2]f32) void {
    const last = size - 1;
    for (0..last) |z| {
        const z_off = size * size * z;
        for (0..last) |y| {
            const row = z_off + size * y;
            noise[row + last] = noise[row];
        }
        const y_last = z_off + size * last;
        @memcpy(noise[y_last .. y_last + size], noise[z_off .. z_off + size]);
    }
    const z_last = size * size * last;
    @memcpy(noise[z_last .. z_last + size * size], noise[0 .. size * size]);
}

/// The slices along z from `first` on, every `stride`th.
fn fillSlices(noise: [][2]f32, tables: *const WispTables, first: usize, stride: usize) void {
    var z = first;
    while (z < texels_per_period) : (z += stride) {
        const pz = @as(f32, @floatFromInt(z)) / texels_per_period;
        for (0..texels_per_period) |y| {
            const py = @as(f32, @floatFromInt(y)) / texels_per_period;
            const row = size * (y + size * z);
            for (0..texels_per_period) |x| {
                const place = [3]f32{ @as(f32, @floatFromInt(x)) / texels_per_period, py, pz };
                noise[x + row] = .{
                    curlyAlligatorCached(
                        place,
                        2,
                        &tables.curl_across_f0_o0,
                        &tables.curl_along_f0_o0,
                        &tables.curl_across_f0_o1,
                        &tables.curl_along_f0_o1,
                        &tables.alli_f0_o0,
                        &tables.alli_f0_o1,
                        &tables.alli_f0_o2,
                    ),
                    curlyAlligatorCached(
                        place,
                        3,
                        &tables.curl_across_f1_o0,
                        &tables.curl_along_f1_o0,
                        &tables.curl_across_f1_o1,
                        &tables.curl_along_f1_o1,
                        &tables.alli_f1_o0,
                        &tables.alli_f1_o1,
                        tables.alli_f1_o2,
                    ),
                };
            }
        }
    }
}

pub fn deinit(table: *WispTable, gpa: Allocator) void {
    gpa.free(table.noise);
    table.* = undefined;
}

fn curlyAlligatorCached(
    place: [3]f32,
    comptime base_shift: u5,
    curl_across_0: []const u8,
    curl_along_0: []const u8,
    curl_across_1: []const u8,
    curl_along_1: []const u8,
    alli_0: []const AlligatorCell,
    alli_1: []const AlligatorCell,
    alli_2: []const AlligatorCell,
) f32 {
    const cells_f: f32 = @floatFromInt(@as(i32, 1) << base_shift);
    const inv_denom: f32 = curl_carry / (gradient_length * gradient_length * cells_f);
    var carried = place;
    {
        const at = [3]f32{ place[0] * cells_f, place[1] * cells_f, place[2] * cells_f };
        const across = BillowTables.gradientNoiseCached(at, base_shift, curl_across_0);
        const along = BillowTables.gradientNoiseCached(at, base_shift, curl_along_0);
        const curl = cross(across[0..3].*, along[0..3].*);
        carried[0] += curl[0] * inv_denom;
        carried[1] += curl[1] * inv_denom;
        carried[2] += curl[2] * inv_denom;
    }
    {
        const c2 = cells_f * 2;
        const at = [3]f32{ place[0] * c2, place[1] * c2, place[2] * c2 };
        const across = BillowTables.gradientNoiseCached(at, base_shift + 1, curl_across_1);
        const along = BillowTables.gradientNoiseCached(at, base_shift + 1, curl_along_1);
        const curl = cross(across[0..3].*, along[0..3].*);
        const scale = octave_gain * inv_denom;
        carried[0] += curl[0] * scale;
        carried[1] += curl[1] * scale;
        carried[2] += curl[2] * scale;
    }
    const c0 = cells_f;
    const c1 = cells_f * 2;
    const c2 = cells_f * 4;
    const a0 = alligatorCached(.{ carried[0] * c0, carried[1] * c0, carried[2] * c0 }, base_shift, alli_0);
    const a1 = alligatorCached(.{ carried[0] * c1, carried[1] * c1, carried[2] * c1 }, base_shift + 1, alli_1);
    const a2 = alligatorCached(.{ carried[0] * c2, carried[1] * c2, carried[2] * c2 }, base_shift + 2, alli_2);
    const total: f32 = 1 + octave_gain + octave_gain * octave_gain;
    return 1 - (a0 + octave_gain * a1 + (octave_gain * octave_gain) * a2) / total;
}

/// Houdini's alligator noise at `at`, using precomputed periodic lattice cells.
fn alligatorCached(at: [3]f32, comptime shift: u5, cells_table: []const AlligatorCell) f32 {
    const cx: i32 = @intFromFloat(@floor(at[0]));
    const cy: i32 = @intFromFloat(@floor(at[1]));
    const cz: i32 = @intFromFloat(@floor(at[2]));
    const mask: i32 = (@as(i32, 1) << shift) - 1;
    var tallest: f32 = 0;
    var next: f32 = 0;
    var dz: i32 = -1;
    while (dz <= 1) : (dz += 1) {
        const az = cz + dz;
        const z_off = @as(usize, @intCast(az & mask)) << (shift * 2);
        const az_f: f32 = @floatFromInt(az);
        var dy: i32 = -1;
        while (dy <= 1) : (dy += 1) {
            const ay = cy + dy;
            const yz_off = z_off | (@as(usize, @intCast(ay & mask)) << shift);
            const ay_f: f32 = @floatFromInt(ay);
            var dx: i32 = -1;
            while (dx <= 1) : (dx += 1) {
                const ax = cx + dx;
                const c = &cells_table[yz_off | @as(usize, @intCast(ax & mask))];
                const fx = at[0] - (@as(f32, @floatFromInt(ax)) + c.jitter[0]);
                const fy = at[1] - (ay_f + c.jitter[1]);
                const fz = at[2] - (az_f + c.jitter[2]);
                const squared = fx * fx + fy * fy + fz * fz;
                if (squared >= 1) continue;
                const falloff = 1 - @sqrt(squared);
                const bump = c.height * falloff * falloff * (3 - 2 * falloff);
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

/// Partitions `values` in-place so `values[k]` holds the k-th smallest element.
fn selectNth(values: []f32, k: usize) f32 {
    var lo: usize = 0;
    var hi: usize = values.len - 1;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (values[mid] < values[lo]) std.mem.swap(f32, &values[lo], &values[mid]);
        if (values[hi] < values[lo]) std.mem.swap(f32, &values[lo], &values[hi]);
        if (values[hi] < values[mid]) std.mem.swap(f32, &values[mid], &values[hi]);
        const pivot = values[mid];
        var i = lo;
        var j = hi;
        while (true) {
            while (values[i] < pivot) i += 1;
            while (values[j] > pivot) j -= 1;
            if (i >= j) break;
            std.mem.swap(f32, &values[i], &values[j]);
            i += 1;
            j -= 1;
        }
        if (k <= j) hi = j else lo = j + 1;
    }
    return values[k];
}

/// Stretches `channel` of `noise` so that its 2nd and 98th percentiles land on 0 and 1,
/// then takes it about its mean.
fn stretch(gpa: Allocator, noise: [][2]f32, channel: usize) Allocator.Error!void {
    const values = try gpa.alloc(f32, noise.len);
    defer gpa.free(values);
    for (values, noise) |*value, texel| value.* = texel[channel];
    const low_idx = values.len / 50;
    const high_idx = values.len - values.len / 50;
    const low = selectNth(values, low_idx);
    const high = selectNth(values[low_idx + 1 ..], high_idx - (low_idx + 1));
    var sum: f64 = 0;
    for (noise) |*texel| {
        texel[channel] = std.math.clamp((texel[channel] - low) / (high - low), 0, 1);
        sum += texel[channel];
    }
    const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(noise.len)));
    for (noise) |*texel| texel[channel] -= mean;
}
