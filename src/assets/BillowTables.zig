//! The billows' noise from tables that tile, for the march that reads a cloud from
//! its spheres with no voxels (shaders/clouds/sphere_billows.slang): what the noise
//! costs to compute at every step of a march, a few fetches give. Every cloud reads
//! the same ones.
//!
//! Two tables hold the noise's two smooth parts alone: one octave of gradient noise
//! with its slope, and the way to the feature point of the rounded cell that stands
//! highest, each cell a ball of its own size.
//! A third holds the cells' profile at three sizes, a channel each, for the scale
//! that reads its finer bumps with its own in one fetch. A fourth holds a flow that
//! neither gathers nor spreads, for whoever carries cloud along it.
//! The octaves' sum, the fold that makes the creases and the cells' profile stay with
//! whoever reads them, so the creases are as sharp as computed ones. Every reading
//! has its own size and, by its seed, its own place in a table, so the octaves and the
//! scales repeat at different lengths and their sum does not repeat with them.
//!
//! `calibrate` measures, over the noise itself, how a reading stretches to the whole
//! of a scale's shift: one stretch for every scale of every cloud, for whatever share
//! of the noise is rounded cells.

const BillowTables = @This();

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Per texel: xyz the gradient noise's slope, per lattice cell, and w its value. Both
/// tables hold what a half float holds, as the march's textures do.
gradient: [][4]f32,
/// Per texel, of the bump that stands highest there, as a share of the largest's
/// size squared: xyz from its feature point to the texel, in cells, and w that
/// distance's square, and `bump_extent` by what the bump's size squared lacks of the
/// largest's more: a ball that much smaller than the largest reads as `profile` of
/// it, the largest as high as one.
features: [][4]f32,
/// Per texel, a channel to an octave: the rounded cells' profile, and those of cells
/// half and a quarter as large, so that one reading gives a scale its finer bumps too.
/// The last channel is unused.
detail: [][4]f32,
/// Per texel: xyz curl noise, the cross of two gradient noises' slopes, of strength
/// one on the whole. The last channel is unused.
flow: [][4]f32,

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
/// The rounded cells' size in the billows'.
pub const cell_frequency = 1.3;
pub const cell_seed = 101;
pub const octave_seed = 7;
/// A feature point keeps this far from its cell's faces.
pub const feature_inset = 0.15;
/// The squared distance at which a bump of a cell's own size reaches zero.
pub const bump_extent = 0.6;
/// The seed of a bump's size past its lattice's.
const bump_seed = 71;

/// The detail table's octaves, its period in its coarsest octave's cells and its
/// texels to one: half the others' period for twice the texels, which leaves its
/// finest octave four to a cell.
pub const detail_octaves = 3;
pub const detail_period = 8;
pub const detail_texels_per_cell = 16;
comptime {
    std.debug.assert(detail_period * detail_texels_per_cell + 1 == size);
}
/// The detail table's lattices' seeds start here, an octave each.
const detail_seed = 211;

/// The flow's two gradient noises' lattices' seeds start here.
const flow_seed = 307;

/// A reading of the distorted fractal starts this seed's place past its own in the
/// gradient table.
pub const fractal_seed = 401;

/// The lattices' seed: a reading's own seed moves it through the table instead.
const table_seed = 0;

/// The tables, their bumps as `fillFeatures` makes them of `variety`.
pub fn init(gpa: Allocator, variety: Variety) Allocator.Error!BillowTables {
    const gradient = try gpa.alloc([4]f32, size * size * size);
    errdefer gpa.free(gradient);
    const features = try gpa.alloc([4]f32, size * size * size);
    errdefer gpa.free(features);
    const detail = try gpa.alloc([4]f32, size * size * size);
    errdefer gpa.free(detail);
    const flow = try gpa.alloc([4]f32, size * size * size);
    errdefer gpa.free(flow);

    var feature_cells: [period * period * period]BumpCell = undefined;
    buildBumpCells(&feature_cells, period, table_seed, variety);
    var grad_table: [period * period * period]u8 = undefined;
    var flow_across_table: [period * period * period]u8 = undefined;
    var flow_along_table: [period * period * period]u8 = undefined;
    buildGradientTable(&grad_table, period, table_seed);
    buildGradientTable(&flow_across_table, period, table_seed +% flow_seed);
    buildGradientTable(&flow_along_table, period, table_seed +% flow_seed +% 1);

    const detail0_len = detail_period * detail_period * detail_period;
    const detail1_len = (detail_period * 2) * (detail_period * 2) * (detail_period * 2);
    const detail2_len = (detail_period * 4) * (detail_period * 4) * (detail_period * 4);
    const detail_cells = try gpa.alloc([3]f32, detail0_len + detail1_len + detail2_len);
    defer gpa.free(detail_cells);
    const detail_octs = [detail_octaves][]const [3]f32{
        detail_cells[0..detail0_len],
        detail_cells[detail0_len .. detail0_len + detail1_len],
        detail_cells[detail0_len + detail1_len ..],
    };
    buildAlikeCells(detail_cells[0..detail0_len], detail_period, table_seed +% detail_seed);
    buildAlikeCells(detail_cells[detail0_len .. detail0_len + detail1_len], detail_period * 2, table_seed +% detail_seed +% 1);
    buildAlikeCells(detail_cells[detail0_len + detail1_len ..], detail_period * 4, table_seed +% detail_seed +% 2);

    const ctx = InitContext{
        .gradient = gradient,
        .features = features,
        .detail = detail,
        .flow = flow,
        .feature_cells = &feature_cells,
        .variety = variety,
        .grad_table = &grad_table,
        .flow_across_table = &flow_across_table,
        .flow_along_table = &flow_along_table,
        .detail_octs = detail_octs,
    };
    runParallel(size - 1, initSlices, ctx);
    copyPeriodicBorder(gradient);
    copyPeriodicBorder(features);
    copyPeriodicBorder(detail);
    copyPeriodicBorder(flow);
    return .{ .gradient = gradient, .features = features, .detail = detail, .flow = flow };
}

const BumpCell = struct {
    jitter: [3]f32,
    offset: f32,
};

const InitContext = struct {
    gradient: [][4]f32,
    features: [][4]f32,
    detail: [][4]f32,
    flow: [][4]f32,
    feature_cells: *const [period * period * period]BumpCell,
    variety: Variety,
    grad_table: *const [period * period * period]u8,
    flow_across_table: *const [period * period * period]u8,
    flow_along_table: *const [period * period * period]u8,
    detail_octs: [detail_octaves][]const [3]f32,
};

fn runParallel(count: usize, comptime worker: anytype, ctx: anytype) void {
    const cpu_count = @min(count, std.Thread.getCpuCount() catch 1);
    var stack_threads: [64]std.Thread = undefined;
    const n_threads = @min(cpu_count, stack_threads.len);
    if (n_threads <= 1) {
        worker(ctx, 0, 1);
        return;
    }
    var spawned: usize = 0;
    for (stack_threads[0 .. n_threads - 1]) |*thread| {
        thread.* = std.Thread.spawn(.{}, worker, .{ ctx, spawned + 1, n_threads }) catch break;
        spawned += 1;
    }
    worker(ctx, 0, n_threads);
    for (spawned + 1..n_threads) |first| worker(ctx, first, n_threads);
    for (stack_threads[0..spawned]) |thread| thread.join();
}

/// Copies the periodic border faces at x/y/z = size - 1 from index 0.
fn copyPeriodicBorder(table: [][4]f32) void {
    const last = size - 1;
    for (0..last) |z| {
        const z_off = size * size * z;
        for (0..last) |y| {
            const row = z_off + size * y;
            table[row + last] = table[row];
        }
        const y_last = z_off + size * last;
        @memcpy(table[y_last .. y_last + size], table[z_off .. z_off + size]);
    }
    const z_last = size * size * last;
    @memcpy(table[z_last .. z_last + size * size], table[0 .. size * size]);
}

/// Precomputes the gradient index [0..15] for every cell of a power-of-two periodic lattice.
pub fn buildGradientTable(out: []u8, lattice_period: i32, seed: u32) void {
    const p: usize = @intCast(lattice_period);
    std.debug.assert(out.len == p * p * p);
    for (0..p) |z| for (0..p) |y| for (0..p) |x| {
        out[x + p * (y + p * z)] = @intCast(latticeHash(.{ @intCast(x), @intCast(y), @intCast(z) }, seed) & 15);
    };
}

fn buildBumpCells(out: []BumpCell, lattice_period: i32, seed: u32, variety: Variety) void {
    const axis_seeds = [3]u32{ 11, 29, 47 };
    const p: usize = @intCast(lattice_period);
    const alike = variety.largest == 1;
    const beyond = if (alike) 1 else std.math.pow(f32, variety.largest, -variety.dimension);
    const inv_dim = if (alike) 0 else -1 / variety.dimension;
    for (0..p) |z| for (0..p) |y| for (0..p) |x| {
        const cell = [3]i32{ @intCast(x), @intCast(y), @intCast(z) };
        var jitter: [3]f32 = undefined;
        for (&jitter, axis_seeds) |*j, axis_seed| {
            const u = @as(f32, @floatFromInt(latticeHash(cell, seed +% axis_seed))) / 4294967296.0;
            j.* = feature_inset + (1 - 2 * feature_inset) * u;
        }
        const offset_val: f32 = if (alike) 0 else blk: {
            const draw = @as(f32, @floatFromInt(latticeHash(cell, seed +% bump_seed))) / 4294967296.0;
            const bump = std.math.pow(f32, 1 - draw * (1 - beyond), inv_dim) / variety.largest;
            break :blk bump_extent * (1 - bump * bump);
        };
        out[x + p * (y + p * z)] = .{ .jitter = jitter, .offset = offset_val };
    };
}

fn buildAlikeCells(out: [][3]f32, lattice_period: i32, seed: u32) void {
    const axis_seeds = [3]u32{ 11, 29, 47 };
    const p: usize = @intCast(lattice_period);
    for (0..p) |z| for (0..p) |y| for (0..p) |x| {
        const cell = [3]i32{ @intCast(x), @intCast(y), @intCast(z) };
        var jitter: [3]f32 = undefined;
        for (&jitter, axis_seeds) |*j, axis_seed| {
            const u = @as(f32, @floatFromInt(latticeHash(cell, seed +% axis_seed))) / 4294967296.0;
            j.* = feature_inset + (1 - 2 * feature_inset) * u;
        }
        out[x + p * (y + p * z)] = jitter;
    };
}

/// Evaluates Perlin gradient noise using a precomputed power-of-two gradient table.
pub fn gradientNoiseCached(point: [3]f32, comptime shift: u5, table: []const u8) [4]f32 {
    const mask: i32 = (@as(i32, 1) << shift) - 1;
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
    const cx0: usize = @intCast(cell[0] & mask);
    const cy0: usize = @intCast(cell[1] & mask);
    const cz0: usize = @intCast(cell[2] & mask);
    const cx1: usize = @intCast((cell[0] + 1) & mask);
    const cy1: usize = @intCast((cell[1] + 1) & mask);
    const cz1: usize = @intCast((cell[2] + 1) & mask);
    const w0x = 1 - fade[0];
    const w0y = 1 - fade[1];
    const w0z = 1 - fade[2];
    const w1x = fade[0];
    const w1y = fade[1];
    const w1z = fade[2];
    const sx = fade_slope[0];
    const sy = fade_slope[1];
    const sz = fade_slope[2];
    const fx = [2]f32{ within[0], within[0] - 1 };
    const fy = [2]f32{ within[1], within[1] - 1 };
    const fz = [2]f32{ within[2], within[2] - 1 };
    const cxs = [2]usize{ cx0, cx1 };
    const cys = [2]usize{ cy0, cy1 };
    const czs = [2]usize{ cz0, cz1 };
    const wxs = [2]f32{ w0x, w1x };
    const wys = [2]f32{ w0y, w1y };
    const wzs = [2]f32{ w0z, w1z };
    const dxs = [2]f32{ -sx, sx };
    const dys = [2]f32{ -sy, sy };
    const dzs = [2]f32{ -sz, sz };
    var noise: [4]f32 = @splat(0);
    for (0..2) |iz| {
        const z_off = czs[iz] << (shift * 2);
        const wz = wzs[iz];
        const dz = dzs[iz];
        const pz = fz[iz];
        for (0..2) |iy| {
            const yz_off = z_off | (cys[iy] << shift);
            const wy = wys[iy];
            const dy = dys[iy];
            const py = fy[iy];
            const wyz = wy * wz;
            for (0..2) |ix| {
                const g = gradients[table[yz_off | cxs[ix]]];
                const px = fx[ix];
                const product = g[0] * px + g[1] * py + g[2] * pz;
                const wx = wxs[ix];
                const whole = wx * wyz;
                noise[3] += whole * product;
                noise[0] += whole * g[0] + product * dxs[ix] * wyz;
                noise[1] += whole * g[1] + product * wx * dy * wz;
                noise[2] += whole * g[2] + product * wx * wy * dz;
            }
        }
    }
    return noise;
}

fn highestBumpCached(point: [3]f32, cells_table: *const [period * period * period]BumpCell, reach: i32, shrink: f32) [4]f32 {
    const cx: i32 = @intFromFloat(@floor(point[0]));
    const cy: i32 = @intFromFloat(@floor(point[1]));
    const cz: i32 = @intFromFloat(@floor(point[2]));
    var nearest: [4]f32 = .{ 0, 0, 0, std.math.floatMax(f32) };
    const mask: i32 = period - 1;
    var dz: i32 = -reach;
    while (dz <= reach) : (dz += 1) {
        const az = cz + dz;
        const wz: usize = @intCast(az & mask);
        const z_off = wz << 8;
        const az_f: f32 = @floatFromInt(az);
        var dy: i32 = -reach;
        while (dy <= reach) : (dy += 1) {
            const ay = cy + dy;
            const wy: usize = @intCast(ay & mask);
            const yz_off = z_off | (wy << 4);
            const ay_f: f32 = @floatFromInt(ay);
            var dx: i32 = -reach;
            while (dx <= reach) : (dx += 1) {
                const ax = cx + dx;
                const wx: usize = @intCast(ax & mask);
                const c = &cells_table[yz_off | wx];
                const fx = point[0] - (@as(f32, @floatFromInt(ax)) + c.jitter[0]);
                const fy = point[1] - (ay_f + c.jitter[1]);
                const fz = point[2] - (az_f + c.jitter[2]);
                const squared = fx * fx + fy * fy + fz * fz;
                const under = shrink * squared + c.offset;
                if (under < nearest[3]) nearest = .{ shrink * fx, shrink * fy, shrink * fz, under };
            }
        }
    }
    return nearest;
}

fn nearestAlikeSquared(point: [3]f32, comptime shift: u5, cells_table: []const [3]f32) f32 {
    const cx: i32 = @intFromFloat(@floor(point[0]));
    const cy: i32 = @intFromFloat(@floor(point[1]));
    const cz: i32 = @intFromFloat(@floor(point[2]));
    const mask: i32 = (@as(i32, 1) << shift) - 1;
    var best: f32 = std.math.floatMax(f32);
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
                const j = cells_table[yz_off | @as(usize, @intCast(ax & mask))];
                const fx = point[0] - (@as(f32, @floatFromInt(ax)) + j[0]);
                const fy = point[1] - (ay_f + j[1]);
                const fz = point[2] - (az_f + j[2]);
                const sq = fx * fx + fy * fy + fz * fz;
                if (sq < best) best = sq;
            }
        }
    }
    return best;
}

fn initSlices(ctx: InitContext, first: usize, stride: usize) void {
    const reach = ctx.variety.reach();
    const shrink = 1 / (ctx.variety.largest * ctx.variety.largest);
    var z = first;
    while (z < size - 1) : (z += stride) {
        const pz = @as(f32, @floatFromInt(z)) / texels_per_cell;
        const dz0 = @as(f32, @floatFromInt(z)) / detail_texels_per_cell;
        const dz1 = dz0 * 2;
        const dz2 = dz0 * 4;
        for (0..size - 1) |y| {
            const py = @as(f32, @floatFromInt(y)) / texels_per_cell;
            const dy0 = @as(f32, @floatFromInt(y)) / detail_texels_per_cell;
            const dy1 = dy0 * 2;
            const dy2 = dy0 * 4;
            const row = size * (y + size * z);
            for (0..size - 1) |x| {
                const index = x + row;
                const point = [3]f32{ @as(f32, @floatFromInt(x)) / texels_per_cell, py, pz };
                for (&ctx.features[index], highestBumpCached(point, ctx.feature_cells, reach, shrink)) |*out, value| out.* = @as(f16, @floatCast(value));
                for (&ctx.gradient[index], gradientNoiseCached(point, 4, ctx.grad_table)) |*out, value| out.* = @as(f16, @floatCast(value));
                const across = gradientNoiseCached(point, 4, ctx.flow_across_table);
                const along = gradientNoiseCached(point, 4, ctx.flow_along_table);
                const curl = [4]f32{ across[1] * along[2] - across[2] * along[1], across[2] * along[0] - across[0] * along[2], across[0] * along[1] - across[1] * along[0], 0 };
                for (&ctx.flow[index], curl) |*out, value| out.* = @as(f16, @floatCast(value));
                const dx0 = @as(f32, @floatFromInt(x)) / detail_texels_per_cell;
                ctx.detail[index] = .{
                    @as(f16, @floatCast(profile(nearestAlikeSquared(.{ dx0, dy0, dz0 }, 3, ctx.detail_octs[0])))),
                    @as(f16, @floatCast(profile(nearestAlikeSquared(.{ dx0 * 2, dy1, dz1 }, 4, ctx.detail_octs[1])))),
                    @as(f16, @floatCast(profile(nearestAlikeSquared(.{ dx0 * 4, dy2, dz2 }, 5, ctx.detail_octs[2])))),
                    0,
                };
            }
        }
    }
}

/// Where texel `texel` of a table lies, in lattice cells.
fn texelPoint(texel: [3]usize) [3]f32 {
    var point: [3]f32 = undefined;
    for (&point, texel) |*p, t| p.* = @as(f32, @floatFromInt(t)) / texels_per_cell;
    return point;
}

/// How a table's bumps vary in size: each a ball of a cell's own size or larger, in
/// height and width alike, up to `largest` times; as many of a size or more as a
/// surface of `dimension` has parts of it, that size's power of minus `dimension`.
/// The smallest still meet their neighbours, so that a bump ends at a crease and
/// not at a rim in the open.
pub const Variety = struct {
    largest: f32,
    dimension: f32,

    pub const alike: Variety = .{ .largest = 1, .dimension = 1 };

    /// A bump's size, of the largest's, from `draw` in [0, 1).
    fn size(variety: Variety, draw: f32) f32 {
        const beyond = std.math.pow(f32, variety.largest, -variety.dimension);
        return std.math.pow(f32, 1 - draw * (1 - beyond), -1 / variety.dimension) / variety.largest;
    }

    /// The cells either way that may hold the bump highest at a point: as far as
    /// the largest reaches.
    fn reach(variety: Variety) i32 {
        return @intFromFloat(@ceil(@sqrt(@as(f32, bump_extent)) * variety.largest));
    }
};

const FeaturesContext = struct {
    features: [][4]f32,
    cells_table: *const [period * period * period]BumpCell,
    reach: i32,
    shrink: f32,
};

fn fillFeatureSlices(ctx: FeaturesContext, first: usize, stride: usize) void {
    var z = first;
    while (z < size - 1) : (z += stride) {
        const pz = @as(f32, @floatFromInt(z)) / texels_per_cell;
        for (0..size - 1) |y| {
            const py = @as(f32, @floatFromInt(y)) / texels_per_cell;
            const row = size * (y + size * z);
            for (0..size - 1) |x| {
                const point = [3]f32{ @as(f32, @floatFromInt(x)) / texels_per_cell, py, pz };
                for (&ctx.features[x + row], highestBumpCached(point, ctx.cells_table, ctx.reach, ctx.shrink)) |*out, value| out.* = @as(f16, @floatCast(value));
            }
        }
    }
}

/// Fills `features`, a table's texels, with bumps of `variety`.
pub fn fillFeatures(features: [][4]f32, variety: Variety) void {
    var feature_cells: [period * period * period]BumpCell = undefined;
    buildBumpCells(&feature_cells, period, table_seed, variety);
    const ctx = FeaturesContext{
        .features = features,
        .cells_table = &feature_cells,
        .reach = variety.reach(),
        .shrink = 1 / (variety.largest * variety.largest),
    };
    runParallel(size - 1, fillFeatureSlices, ctx);
    copyPeriodicBorder(features);
}

/// A rounded cell's height where its feature point is `squared`'s root away: a ball's
/// profile, none past `bump_extent`.
fn profile(squared: f32) f32 {
    return @sqrt(@max(1 - squared / bump_extent, 0));
}

/// The lattice's gradients, Perlin's twelve edge directions and four of them again.
const gradients = [16][3]f32{
    .{ 1, 1, 0 }, .{ -1, 1, 0 }, .{ 1, -1, 0 }, .{ -1, -1, 0 },
    .{ 1, 0, 1 }, .{ -1, 0, 1 }, .{ 1, 0, -1 }, .{ -1, 0, -1 },
    .{ 0, 1, 1 }, .{ 0, -1, 1 }, .{ 0, 1, -1 }, .{ 0, -1, -1 },
    .{ 1, 1, 0 }, .{ -1, 1, 0 }, .{ 0, -1, 1 }, .{ 0, -1, -1 },
};

pub fn latticeHash(cell: [3]i32, seed: u32) u32 {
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
pub const calibration_points = 1 << 16;

/// A calibration point's folded octaves, its distorted fractal, its rounded cells
/// and the detail table's octaves, apart: any blend of them is calibrated from these.
pub const Parts = struct {
    folds: f32,
    fractal: f32,
    cells: f32,
    detail: [detail_octaves]f32,

    /// The detail table's octaves as one, each `gain` of the one before.
    fn detailed(part: Parts, gain: f32) f32 {
        var sum: f32 = 0;
        var total: f32 = 0;
        var weight: f32 = 1;
        for (part.detail) |octave| {
            sum += weight * octave;
            total += weight;
            weight *= gain;
        }
        return sum / total;
    }
};

/// Calibration point `index` of those spread evenly through a period of the tables.
fn calibrationPoint(index: usize) [3]f32 {
    // Roberts' R3 sequence: the plastic-like constant of three dimensions.
    const g = 1.2207440846057596;
    const steps = [3]f64{ 1.0 / g, 1.0 / (g * g), 1.0 / (g * g * g) };
    var point: [3]f32 = undefined;
    for (&point, steps) |*p, step| {
        const along = @as(f64, @floatFromInt(index)) * step;
        p.* = @floatCast(period * (along - @floor(along)));
    }
    return point;
}

/// The noise's parts at the calibration's points, at the size and seed that read the
/// tables as they are.
pub fn calibrationParts(tables: *const BillowTables, parts: *[calibration_points]Parts, distortion: f32, roughness: f32) void {
    for (parts, 0..) |*part, index| {
        const point = calibrationPoint(index);
        const start = offset(table_seed +% cell_seed);
        const octaves = read(tables.detail, .{ point[0] * cell_frequency + start[0], point[1] * cell_frequency + start[1], point[2] * cell_frequency + start[2] }, detail_period);
        part.* = .{ .folds = tables.folds(point, 1, table_seed), .fractal = distortedFractal(point, 1, table_seed, distortion, roughness), .cells = cells(tables.features, point, 1, table_seed), .detail = octaves[0..detail_octaves].* };
    }
}

/// `parts`' distorted fractal of `distortion` and `roughness`.
pub fn calibrationFractal(parts: *[calibration_points]Parts, distortion: f32, roughness: f32) void {
    for (parts, 0..) |*part, index| part.fractal = distortedFractal(calibrationPoint(index), 1, table_seed, distortion, roughness);
}

/// Gradient noise over `octave_count` octaves, the coarsest's cells as large in
/// `element_size` as the rounded cells are and each octave `roughness` as strong as
/// the one before, at `point`, each
/// octave read as far uphill of the octaves before as `distortion` of their slopes,
/// in their own cells, at their gain: the high ground spreads into rounded patches
/// and the low is squeezed to creases between them; the other way about where
/// `distortion` is less than nothing. The noise itself and not the gradient table's
/// reading of it, which the shaders work this from.
fn distortedFractal(point: [3]f32, element_size: f32, seed: u32, distortion: f32, roughness: f32) f32 {
    var sum: f32 = 0;
    var total: f32 = 0;
    var gain: f32 = 1;
    var frequency = cell_frequency / element_size;
    var uphill: [3]f32 = @splat(0);
    for (0..octave_count) |octave| {
        const start = offset(seed +% fractal_seed +% octave_seed * @as(u32, @intCast(octave)));
        var at: [3]f32 = undefined;
        for (&at, point, uphill, start) |*a, p, u, from| a.* = (p + u) * frequency + from;
        const noise = gradientNoise(at, period, table_seed);
        sum += gain * noise[3];
        for (&uphill, noise[0..3]) |*u, slope| u.* += distortion * gain * slope / frequency;
        total += gain;
        gain *= roughness;
        frequency *= 2;
    }
    return sum / total;
}

/// `parts`' rounded cells as `features`, a table's texels, holds them.
pub fn calibrationCells(features: []const [4]f32, parts: *[calibration_points]Parts) void {
    for (parts, 0..) |*part, index| part.cells = cells(features, calibrationPoint(index), 1, table_seed);
}

/// The calibration of the noise that is `cell_share` rounded cells, those the detail
/// table's octaves at `detail_gain` where there is one, and the rest the distorted
/// fractal where `fractal`, else the folds; `values` is room to sort the points'
/// readings in.
pub fn calibrate(parts: *const [calibration_points]Parts, values: *[calibration_points]f32, cell_share: f32, detail_gain: ?f32, fractal: bool) Calibration {
    for (values, parts) |*value, part| value.* = std.math.lerp(if (fractal) part.fractal else part.folds, if (detail_gain) |gain| part.detailed(gain) else part.cells, cell_share);
    std.mem.sortUnstable(f32, values, {}, std.sort.asc(f32));
    const low = values[@intFromFloat(0.02 * calibration_points)];
    const high = values[@intFromFloat(0.98 * calibration_points)];
    var sum: f64 = 0;
    for (values) |value| sum += std.math.clamp((value - low) / (high - low), 0, 1);
    return .{ .low = low, .high = high, .mean = @floatCast(sum / calibration_points) };
}

/// Each of the detail table's octaves' mean over the calibration's points.
pub fn detailMeans(parts: *const [calibration_points]Parts) [detail_octaves]f32 {
    var sums: [detail_octaves]f64 = @splat(0);
    for (parts) |part| {
        for (&sums, part.detail) |*sum, octave| sum.* += octave;
    }
    var means: [detail_octaves]f32 = undefined;
    for (&means, sums) |*mean, sum| mean.* = @floatCast(sum / calibration_points);
    return means;
}

/// `table` as the half floats a texture takes; the caller frees them.
pub fn halves(gpa: Allocator, table: []const [4]f32) Allocator.Error![][4]f16 {
    const result = try gpa.alloc([4]f16, table.len);
    toHalves(result, table);
    return result;
}

/// `table` as half floats, in `result`.
pub fn toHalves(result: [][4]f16, table: []const [4]f32) void {
    for (result, table) |*out, texel| {
        for (out, texel) |*half, value| half.* = @floatCast(value);
    }
}

pub fn deinit(tables: *BillowTables, gpa: Allocator) void {
    gpa.free(tables.flow);
    gpa.free(tables.detail);
    gpa.free(tables.features);
    gpa.free(tables.gradient);
    tables.* = undefined;
}

/// `cell` of a lattice that repeats every `lattice_period` cells, as its first period's.
pub fn wrapped(cell: [3]i32, lattice_period: i32) [3]i32 {
    var result: [3]i32 = undefined;
    for (&result, cell) |*out, c| out.* = @mod(c, lattice_period);
    return result;
}

/// Perlin's improved noise of seed `seed` over a lattice that repeats every
/// `lattice_period` cells, at `point`, in cells: its slope per cell and its value.
pub fn gradientNoise(point: [3]f32, lattice_period: i32, seed: u32) [4]f32 {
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
        const gradient = gradients[latticeHash(wrapped(at, lattice_period), seed) & 15];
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

/// Of the cells of seed `seed`, which repeat every `lattice_period`, the bump that
/// stands highest at `point`, as `features` holds it: each a ball of the size its
/// feature point draws of `variety`.
fn highestBump(point: [3]f32, lattice_period: i32, seed: u32, variety: Variety) [4]f32 {
    const axis_seeds = [3]u32{ 11, 29, 47 };
    var cell: [3]i32 = undefined;
    for (point, &cell) |p, *c| c.* = @intFromFloat(@floor(p));
    var nearest: [4]f32 = .{ 0, 0, 0, std.math.floatMax(f32) };
    const reach = variety.reach();
    const shrink = 1 / (variety.largest * variety.largest);
    var dz: i32 = -reach;
    while (dz <= reach) : (dz += 1) {
        var dy: i32 = -reach;
        while (dy <= reach) : (dy += 1) {
            var dx: i32 = -reach;
            while (dx <= reach) : (dx += 1) {
                const at = [3]i32{ cell[0] + dx, cell[1] + dy, cell[2] + dz };
                const cell_wrapped = wrapped(at, lattice_period);
                var from: [3]f32 = undefined;
                var squared: f32 = 0;
                for (&from, point, at, axis_seeds) |*f, p, a, axis_seed| {
                    const u = @as(f32, @floatFromInt(latticeHash(cell_wrapped, seed +% axis_seed))) / 4294967296.0;
                    f.* = p - (@as(f32, @floatFromInt(a)) + feature_inset + (1 - 2 * feature_inset) * u);
                    squared += f.* * f.*;
                }
                // A ball of `bump` the largest's size is, of the largest's height,
                // sqrt(bump^2 - shrink * squared / bump_extent) high: the highest has the
                // least of this.
                const bump = variety.size(@as(f32, @floatFromInt(latticeHash(cell_wrapped, seed +% bump_seed))) / 4294967296.0);
                const under = shrink * squared + bump_extent * (1 - bump * bump);
                if (under < nearest[3]) nearest = .{ shrink * from[0], shrink * from[1], shrink * from[2], under };
            }
        }
    }
    return nearest;
}

pub const Corner = struct { index: usize, weight: f32 };

/// The eight texels a table of period `table_period` is read from at `point`, in
/// lattice cells, between its texels' centres, and each one's weight.
pub fn corners(point: [3]f32, table_period: f32) [8]Corner {
    var first: [3]usize = undefined;
    var within: [3]f32 = undefined;
    for (point, &first, &within) |p, *texel, *f| {
        const x = (p / table_period - @floor(p / table_period)) * (size - 1);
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

/// `table`, of period `table_period`, at `point`, in lattice cells.
fn read(table: []const [4]f32, point: [3]f32, table_period: f32) [4]f32 {
    var result: [4]f32 = @splat(0);
    for (corners(point, table_period)) |corner| {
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

/// Gradient noise folded about zero, over three octaves, of `element_size`, at
/// `point`: bright patches between creases that wander where the noise crosses zero.
fn folds(tables: *const BillowTables, point: [3]f32, element_size: f32, seed: u32) f32 {
    var sum: f32 = 0;
    var total: f32 = 0;
    var gain: f32 = 1;
    var frequency = 1 / element_size;
    for (0..octave_count) |octave| {
        const start = offset(seed +% octave_seed * @as(u32, @intCast(octave)));
        const noise = read(tables.gradient, .{ point[0] * frequency + start[0], point[1] * frequency + start[1], point[2] * frequency + start[2] }, period);
        sum += gain * @min(@abs(noise[3]) * fold_gain, 1);
        total += gain;
        gain *= octave_gain;
        frequency *= 2;
    }
    return sum / total;
}

/// Rounded cells of `element_size` at `point`, as `features`, a table's texels, holds
/// them: a ball's profile about each feature point, a crease where two meet.
fn cells(features: []const [4]f32, point: [3]f32, element_size: f32, seed: u32) f32 {
    const cell_scale = cell_frequency / element_size;
    const start = offset(seed +% cell_seed);
    const feature = read(features, .{ point[0] * cell_scale + start[0], point[1] * cell_scale + start[1], point[2] * cell_scale + start[2] }, period);
    return profile(feature[3]);
}

test "a table reads the same a period on" {
    const gpa = std.testing.allocator;
    var tables = try init(gpa, .alike);
    defer tables.deinit(gpa);
    const here = read(tables.gradient, .{ 3.3, 15.9, 0.02 }, period);
    const on = read(tables.gradient, .{ 3.3 + period, 15.9 - period, 0.02 + 2 * period }, period);
    for (here, on) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
}
