//! The billows' noise from two tables that tile, for the march that reads a cloud from
//! its spheres with no voxels (shaders/clouds/sphere_billows.slang): what the noise
//! costs to compute at every step of a march, a few fetches give. Every cloud reads
//! the same two.
//!
//! The tables hold the noise's two smooth parts alone: one octave of gradient noise
//! with its slope, and the way to the nearest of the rounded cells' feature points.
//! The octaves' sum, the fold that makes the creases and the cells' profile stay with
//! whoever reads them, so the creases are as sharp as computed ones. Every reading
//! has its own size and, by its seed, its own place in a table, so the octaves and the
//! scales repeat at different lengths and their sum does not repeat with them.
//!
//! `calibrate` measures, over the noise itself, how a reading stretches to the whole
//! of a scale's shift: one stretch for every scale of every cloud.

const BillowTables = @This();

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Per texel: xyz the gradient noise's slope, per lattice cell, and w its value. Both
/// tables hold what a half float holds, as the march's textures do.
gradient: [][4]f32,
/// Per texel: xyz from the nearest feature point to the texel, in cells, and w that
/// distance's square.
features: [][4]f32,

/// A table's period, in the noise's lattice cells, and its texels a cell.
pub const period = 16;
pub const texels_per_cell = 8;
/// Texels per axis: a period's, and the first again, so that a reading between the
/// last and the first needs no wrap.
pub const size = period * texels_per_cell + 1;

pub const octave_count = 3;
pub const octave_gain = 0.45;
/// Stretches the folded gradient noise, which seldom passes 0.42, to one.
pub const fold_gain = 2.4;
pub const cell_blend = 0.5;
/// The rounded cells' size in the billows'.
pub const cell_frequency = 1.3;
pub const cell_seed = 101;
pub const octave_seed = 7;
/// A feature point keeps this far from its cell's faces.
pub const feature_inset = 0.15;
/// The squared distance at which a bump reaches zero.
pub const bump_extent = 0.6;
/// The bump's profile at least where its slope divides by it: it is upright at the rim.
pub const profile_min = 1e-6;

/// The lattices' seed: a reading's own seed moves it through the table instead.
const table_seed = 0;

pub fn init(gpa: Allocator) Allocator.Error!BillowTables {
    const gradient = try gpa.alloc([4]f32, size * size * size);
    errdefer gpa.free(gradient);
    const features = try gpa.alloc([4]f32, size * size * size);
    errdefer gpa.free(features);
    for (0..size) |z| for (0..size) |y| for (0..size) |x| {
        var point: [3]f32 = undefined;
        for (&point, [3]usize{ x, y, z }) |*p, texel| p.* = @as(f32, @floatFromInt(texel)) / texels_per_cell;
        const index = x + size * (y + size * z);
        for (&gradient[index], gradientNoise(point)) |*out, value| out.* = @as(f16, @floatCast(value));
        for (&features[index], nearestFeature(point)) |*out, value| out.* = @as(f16, @floatCast(value));
    };
    return .{ .gradient = gradient, .features = features };
}

/// The lattice's gradients, Perlin's twelve edge directions and four of them again.
const gradients = [16][3]f32{
    .{ 1, 1, 0 }, .{ -1, 1, 0 }, .{ 1, -1, 0 }, .{ -1, -1, 0 },
    .{ 1, 0, 1 }, .{ -1, 0, 1 }, .{ 1, 0, -1 }, .{ -1, 0, -1 },
    .{ 0, 1, 1 }, .{ 0, -1, 1 }, .{ 0, 1, -1 }, .{ 0, -1, -1 },
    .{ 1, 1, 0 }, .{ -1, 1, 0 }, .{ 0, -1, 1 }, .{ 0, -1, -1 },
};

fn latticeHash(cell: [3]i32, seed: u32) u32 {
    const x: u32 = @bitCast(cell[0]);
    const y: u32 = @bitCast(cell[1]);
    const z: u32 = @bitCast(cell[2]);
    var h = x *% 374761393 +% y *% 668265263 +% z *% 2246822519 +% seed *% 3266489917;
    h = (h ^ (h >> 13)) *% 1274126177;
    return h ^ (h >> 16);
}

/// How a reading of the noise becomes a shift: the values that stretch to 0 and 1,
/// the noise's 2nd and 98th percentiles, and the stretched noise's mean, which a
/// shift is taken about so that the billows add no volume.
pub const Calibration = struct { low: f32, high: f32, mean: f32 };

/// Points the calibration reads the noise at.
const calibration_points = 1 << 16;

/// Measured over points spread evenly through a period of the tables, at the size and
/// seed that read the tables as they are.
pub fn calibrate(tables: *const BillowTables, gpa: Allocator) Allocator.Error!Calibration {
    const values = try gpa.alloc(f32, calibration_points);
    defer gpa.free(values);
    // Roberts' R3 sequence: the plastic-like constant of three dimensions.
    const g = 1.2207440846057596;
    const steps = [3]f64{ 1.0 / g, 1.0 / (g * g), 1.0 / (g * g * g) };
    for (values, 0..) |*value, index| {
        var point: [3]f32 = undefined;
        for (&point, steps) |*p, step| {
            const along = @as(f64, @floatFromInt(index)) * step;
            p.* = @floatCast(period * (along - @floor(along)));
        }
        value.* = tables.billows(point, 1, table_seed)[3];
    }
    std.mem.sortUnstable(f32, values, {}, std.sort.asc(f32));
    const low = values[@intFromFloat(0.02 * calibration_points)];
    const high = values[@intFromFloat(0.98 * calibration_points)];
    var sum: f64 = 0;
    for (values) |value| sum += std.math.clamp((value - low) / (high - low), 0, 1);
    return .{ .low = low, .high = high, .mean = @floatCast(sum / calibration_points) };
}

/// `table` as the half floats a texture takes; the caller frees them.
pub fn halves(gpa: Allocator, table: []const [4]f32) Allocator.Error![][4]f16 {
    const result = try gpa.alloc([4]f16, table.len);
    for (result, table) |*out, texel| {
        for (out, texel) |*half, value| half.* = @floatCast(value);
    }
    return result;
}

pub fn deinit(tables: *BillowTables, gpa: Allocator) void {
    gpa.free(tables.features);
    gpa.free(tables.gradient);
    tables.* = undefined;
}

fn wrapped(cell: [3]i32) [3]i32 {
    var result: [3]i32 = undefined;
    for (&result, cell) |*out, c| out.* = @mod(c, period);
    return result;
}

/// Perlin's improved noise over the periodic lattice at `point`: its slope and value.
fn gradientNoise(point: [3]f32) [4]f32 {
    var cell: [3]i32 = undefined;
    var within: [3]f32 = undefined;
    var fade: [3]f32 = undefined;
    var fade_slope: [3]f32 = undefined;
    for (point, &cell, &within, &fade, &fade_slope) |p, *c, *f, *u, *du| {
        const floor = @floor(p);
        c.* = @intFromFloat(floor);
        f.* = p - floor;
        u.* = f.* * f.* * f.* * (f.* * (f.* * 6 - 15) + 10);
        du.* = 30 * f.* * f.* * (f.* - 1) * (f.* - 1);
    }
    var noise: [4]f32 = @splat(0);
    for (0..8) |corner| {
        var weight: [3]f32 = undefined;
        var weight_slope: [3]f32 = undefined;
        var at: [3]i32 = undefined;
        var from: [3]f32 = undefined;
        for (0..3) |axis| {
            const up = corner >> @intCast(axis) & 1 != 0;
            at[axis] = cell[axis] + @intFromBool(up);
            from[axis] = within[axis] - @as(f32, @floatFromInt(@intFromBool(up)));
            weight[axis] = if (up) fade[axis] else 1 - fade[axis];
            weight_slope[axis] = if (up) fade_slope[axis] else -fade_slope[axis];
        }
        const gradient = gradients[latticeHash(wrapped(at), table_seed) & 15];
        var product: f32 = 0;
        for (gradient, from) |g, f| product += g * f;
        const whole = weight[0] * weight[1] * weight[2];
        noise[3] += whole * product;
        noise[0] += whole * gradient[0] + product * weight_slope[0] * weight[1] * weight[2];
        noise[1] += whole * gradient[1] + product * weight[0] * weight_slope[1] * weight[2];
        noise[2] += whole * gradient[2] + product * weight[0] * weight[1] * weight_slope[2];
    }
    return noise;
}

/// From the nearest feature point of the periodic cells to `point`, and that
/// distance's square.
fn nearestFeature(point: [3]f32) [4]f32 {
    const axis_seeds = [3]u32{ 11, 29, 47 };
    var cell: [3]i32 = undefined;
    for (point, &cell) |p, *c| c.* = @intFromFloat(@floor(p));
    var nearest: [4]f32 = .{ 0, 0, 0, std.math.floatMax(f32) };
    var dz: i32 = -1;
    while (dz <= 1) : (dz += 1) {
        var dy: i32 = -1;
        while (dy <= 1) : (dy += 1) {
            var dx: i32 = -1;
            while (dx <= 1) : (dx += 1) {
                const at = [3]i32{ cell[0] + dx, cell[1] + dy, cell[2] + dz };
                var from: [3]f32 = undefined;
                var squared: f32 = 0;
                for (&from, point, at, axis_seeds) |*f, p, a, axis_seed| {
                    const u = @as(f32, @floatFromInt(latticeHash(wrapped(at), table_seed +% axis_seed))) / 4294967296.0;
                    f.* = p - (@as(f32, @floatFromInt(a)) + feature_inset + (1 - 2 * feature_inset) * u);
                    squared += f.* * f.*;
                }
                if (squared < nearest[3]) nearest = .{ from[0], from[1], from[2], squared };
            }
        }
    }
    return nearest;
}

pub const Corner = struct { index: usize, weight: f32 };

/// The eight texels a table is read from at `point`, in lattice cells, between its
/// texels' centres, and each one's weight.
pub fn corners(point: [3]f32) [8]Corner {
    var first: [3]usize = undefined;
    var within: [3]f32 = undefined;
    for (point, &first, &within) |p, *texel, *f| {
        const x = (p / period - @floor(p / period)) * (size - 1);
        // Rounding may take the fraction of a period to one.
        texel.* = @min(@as(usize, @intFromFloat(x)), size - 2);
        f.* = x - @as(f32, @floatFromInt(texel.*));
    }
    var result: [8]Corner = undefined;
    for (&result, 0..) |*corner, bits| {
        corner.* = .{ .index = 0, .weight = 1 };
        var stride: usize = 1;
        for (0..3) |axis| {
            const up = bits >> @intCast(axis) & 1;
            corner.weight *= if (up != 0) within[axis] else 1 - within[axis];
            corner.index += stride * (first[axis] + up);
            stride *= size;
        }
    }
    return result;
}

/// `table` at `point`, in lattice cells.
fn read(table: []const [4]f32, point: [3]f32) [4]f32 {
    var result: [4]f32 = @splat(0);
    for (corners(point)) |corner| {
        for (&result, table[corner.index]) |*out, value| out.* += corner.weight * value;
    }
    return result;
}

/// Where a reading of seed `seed` starts in a table, in lattice cells.
pub fn offset(seed: u32) [3]f32 {
    const multipliers = [3]u32{ 2654435761, 2246822519, 3266489917 };
    var result: [3]f32 = undefined;
    for (&result, multipliers) |*out, multiplier| out.* = period * @as(f32, @floatFromInt(seed *% multiplier)) / 4294967296.0;
    return result;
}

/// Rounded puffs with sharp creases between them, of `element_size`, at `point`: the
/// slope in xyz and the value in w. After Houdini's cloud billowy noise: folded
/// gradient noise over three octaves, half blended with rounded cells.
pub fn billows(tables: *const BillowTables, point: [3]f32, element_size: f32, seed: u32) [4]f32 {
    var sum: [4]f32 = @splat(0);
    var total: f32 = 0;
    var gain: f32 = 1;
    var frequency = 1 / element_size;
    for (0..octave_count) |octave| {
        const start = offset(seed +% octave_seed * @as(u32, @intCast(octave)));
        const noise = read(tables.gradient, .{ point[0] * frequency + start[0], point[1] * frequency + start[1], point[2] * frequency + start[2] });
        const folded = @abs(noise[3]) * fold_gain;
        if (folded < 1) {
            const steepness = gain * std.math.sign(noise[3]) * fold_gain * frequency;
            for (sum[0..3], noise[0..3]) |*out, slope| out.* += steepness * slope;
            sum[3] += gain * folded;
        } else sum[3] += gain;
        total += gain;
        gain *= octave_gain;
        frequency *= 2;
    }
    const cell_scale = cell_frequency / element_size;
    const start = offset(seed +% cell_seed);
    const feature = read(tables.features, .{ point[0] * cell_scale + start[0], point[1] * cell_scale + start[1], point[2] * cell_scale + start[2] });
    var cells: [4]f32 = @splat(0);
    const inner = 1 - feature[3] / bump_extent;
    if (inner > 0) {
        cells[3] = @sqrt(inner);
        for (cells[0..3], feature[0..3]) |*out, from| out.* = -from * cell_scale / (bump_extent * @max(cells[3], profile_min));
    }
    var result: [4]f32 = undefined;
    for (&result, sum, cells) |*out, octaves, cell| out.* = std.math.lerp(octaves / total, cell, cell_blend);
    return result;
}

test "a table reads the same a period on" {
    const gpa = std.testing.allocator;
    var tables = try init(gpa);
    defer tables.deinit(gpa);
    const here = read(tables.gradient, .{ 3.3, 15.9, 0.02 });
    const on = read(tables.gradient, .{ 3.3 + period, 15.9 - period, 0.02 + 2 * period });
    for (here, on) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
}
