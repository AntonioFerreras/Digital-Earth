//! The cells the sphere-graph light solves over (shaders/clouds/sphere_graph.slang),
//! measured on the host from the spheres alone: they change only as the spheres
//! move or the cloud's transport extinction does, where the sun's deposit and the
//! sweeps (shaders/modes/cloud_bench_spheres.slang) run each frame.
//!
//! A sphere owns the part of the cloud nearer to it than to any other by the power
//! distance. Where it is more than `depth_cap` transport mean free paths across, that
//! part is cut again, by the planes halfway between sites set inside the sphere, so
//! that no cell is (docs/research/20261121-sphere-graph-light.md). A cell has faces,
//! shared with the cells next to it in its own sphere and across the cuts with
//! overlapping spheres, and exposed points on its sphere's surface, each with a fan of
//! rays that end on another sphere's cell or on the sky.
//!
//! A cell's equations are the diffusion's weak form tested by each of its field's
//! monomials about its site, 1, x, y, z, x^2, y^2, z^2, xy, yz and zx: the sun's field
//! has all `basis` of them, the sky's the first `linear`. Everything of those equations
//! that the cells alone decide is summed here, and solved for the cell's own unknowns:
//! what the sun's deposit, each unknown of the cell past a face, the light leaving each
//! cell its exposed points see and each of the sky's harmonics give each of its
//! unknowns and the light leaving its own points. A sweep then only adds those up, an
//! unknown at a time.

const SphereCells = @This();

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Laps = @import("../Laps.zig");

const log = std.log.scoped(.sphere_cells);

/// Per sphere: its first cell, and how many it has.
sphere_cells: [][4]u32,
/// Per cell, GRAPH_CELL_STATICS in shaders/clouds/sphere_graph.slang.
cells: [][cell_values][4]f32,
/// Per cell: its first face and their count, its first exchange and their count, its
/// first deposit point and their count, and its sphere.
ranges: [][8]u32,
/// Per face of a cell: in x's bits the cell beyond; then what the sun's unknowns there
/// give each of this cell's `sun_rows`, a row of `row_values` each; then what the
/// sky's give each of its `sky_rows`, an element each.
faces: [][face_values][4]f32,
/// Per cell another's light reaches, an element per row of this cell's `unknown_rows`,
/// what the light leaving that cell gives the row: up to `leaving` x the sun's and y
/// the sky's, past it xyz the sun's. In w's bits the cell the light leaves.
exchange: [][unknown_rows][4]f32,
/// The points the sun's deposit is measured at, each cell's together: xyz, bench frame.
points: [][4]f32,

pub const cell_count_max = 4096;
/// A field's monomials to the second order, and to the first.
const basis = 10;
const linear = 4;
/// A cell's rows in the solve's buffers (shaders/clouds/sphere_graph.slang's
/// GRAPH_UNKNOWNS): over the right-hand sides its field's first `linear` coefficients
/// and, at `leaving`, the mean light leaving its exposed points; then the sun's
/// second order, three coefficients to a row.
pub const unknown_rows = 7;
const leaving = linear;
/// The sun's numbers in those rows, in their order, and the sky's.
const sun_rows = basis + 1;
const sky_rows = linear + 1;
/// A matrix's row over the sun's unknowns, in elements: the first `linear`, then the
/// second order's three and three.
const row_values = 3;
pub const cell_values = row_sky + (sky_rows * harmonics + 3) / 4;
pub const face_values = 1 + sun_rows * row_values + sky_rows;
/// Rows of `cells`' elements, as shaders/clouds/sphere_graph.slang names them.
const row_site = 0;
const row_solve = 1;
const row_sky = row_solve + sun_rows * row_values;

/// The cells a sphere may have: one, or a centre's with 6, 14 or 26 about it.
const cell_counts = [_]u32{ 1, 7, 15, 27 };
const sites_max = cell_counts[cell_counts.len - 1];
/// Points per cell of a sphere's ball that measure its cells, and per sphere, by its
/// cells' count, those the sun's deposit is summed over each frame and those of its
/// surface. One cell a sphere takes the counts the method was measured at; more take
/// more of each, the surface's so that an outer cell keeps a dozen or more.
const measure_points = 512;
const deposit_points = [_]u32{ 512, 1024, 2048, 3072 };
const surface_points = [_]u32{ 48, 192, 384, 576 };
const fan_rays = 16;
/// Samples per face: of the disc where two spheres' surfaces meet, and, where either
/// has several cells, of that or of the plane between two sites.
const cut_samples = 61;
const split_samples = 4 * cut_samples;
/// The weight of the fluence's jump across a face next to its mean slope there.
const jump_weight = 2.0;
const fan_offset = 1e-4;
/// The plastic number's inverse, the step of Roberts' low-discrepancy sequence.
const r1_step = 0.7548776662466927;
const harmonics = 9;
/// A cell with fewer points than it has equations is left out.
const cell_points_min = basis;

const Vec = @Vector(3, f64);

fn dot(a: Vec, b: Vec) f64 {
    return @reduce(.Add, a * b);
}

fn scaled(a: Vec, s: f64) Vec {
    return a * @as(Vec, @splat(s));
}

fn normalized(a: Vec) Vec {
    return scaled(a, 1.0 / @sqrt(dot(a, a)));
}

fn cross(a: Vec, b: Vec) Vec {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

/// Direction `index` of `count` spread evenly over the sphere by a Fibonacci spiral,
/// from +z to -z.
fn fibonacci(index: u32, count: u32) Vec {
    const i = @as(f64, @floatFromInt(index)) + 0.5;
    const z = 1.0 - 2.0 * i / @as(f64, @floatFromInt(count));
    const azimuth = i * std.math.pi * (3.0 - @sqrt(5.0));
    const ring = @sqrt(1.0 - z * z);
    return .{ ring * @cos(azimuth), ring * @sin(azimuth), z };
}

/// shaders/common/geometry.slang's `local_to_world`.
fn localToWorld(local: Vec, n: Vec) Vec {
    const h: Vec = if (@abs(n[1]) > 0.9) .{ 1, 0, 0 } else .{ 0, 1, 0 };
    const bitangent = normalized(cross(n, h));
    const tangent = cross(n, bitangent);
    return scaled(tangent, local[0]) + scaled(bitangent, local[1]) + scaled(n, local[2]);
}

/// The monomials at the offset `d` from a cell's site.
fn monomials(d: Vec) [basis]f64 {
    return .{ 1, d[0], d[1], d[2], d[0] * d[0], d[1] * d[1], d[2] * d[2], d[0] * d[1], d[1] * d[2], d[2] * d[0] };
}

/// Their gradients there.
fn gradients(d: Vec) [basis]Vec {
    return .{
        .{ 0, 0, 0 },        .{ 1, 0, 0 },        .{ 0, 1, 0 },        .{ 0, 0, 1 },
        .{ 2 * d[0], 0, 0 }, .{ 0, 2 * d[1], 0 }, .{ 0, 0, 2 * d[2] }, .{ d[1], d[0], 0 },
        .{ 0, d[2], d[1] },  .{ d[2], 0, d[0] },
    };
}

/// Point `k` of `count` spread evenly through the unit ball: the spiral's directions
/// with radii by Roberts' sequence.
fn ballPoint(k: u32, count: u32) Vec {
    const radius = std.math.cbrt(@mod(0.5 + @as(f64, @floatFromInt(k)) * r1_step, 1.0));
    return scaled(fibonacci(k, count), radius);
}

/// Point `k` of `count` spread evenly over the unit disc, in the plane square to z.
fn discPoint(k: u32, count: u32) Vec {
    const radius = @sqrt((@as(f64, @floatFromInt(k)) + 0.5) / @as(f64, @floatFromInt(count)));
    const angle = @as(f64, @floatFromInt(k)) * std.math.pi * (3.0 - @sqrt(5.0));
    return .{ radius * @cos(angle), radius * @sin(angle), 0 };
}

/// shaders/common/spherical_harmonics.slang's `sh_basis<2>`.
fn skyBasis(dir: Vec) [harmonics]f64 {
    const scale = [_]f64{ 0.2820948, 0.4886025, 0.4886025, 0.6307831, 0.3641828, 0.1820914 };
    var values: [harmonics]f64 = undefined;
    var re: f64 = 1;
    var im: f64 = 0;
    var diagonal: f64 = 1;
    for (0..3) |m| {
        var previous: f64 = 0;
        var current: f64 = 0;
        for (m..3) |l| {
            const p = if (l == m) diagonal else (@as(f64, @floatFromInt(2 * l - 1)) * dir[2] * current - @as(f64, @floatFromInt(l + m - 1)) * previous) / @as(f64, @floatFromInt(l - m));
            previous = current;
            current = p;
            const value = scale[l * (l + 1) / 2 + m] * p;
            values[l * (l + 1) + m] = value * re;
            if (m > 0) values[l * (l + 1) - m] = value * im;
        }
        const rotated = re * dir[0] - im * dir[1];
        im = re * dir[1] + im * dir[0];
        re = rotated;
        diagonal *= @floatFromInt(2 * m + 1);
    }
    return values;
}

/// The sites of a sphere of `count` cells, in its radii from its centre: the centre,
/// and the others far enough out that the cells' volumes are about equal.
fn sitePattern(count: u32, buffer: *[sites_max]Vec) []const Vec {
    const axes = [_]Vec{ .{ 1, 0, 0 }, .{ -1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, -1, 0 }, .{ 0, 0, 1 }, .{ 0, 0, -1 } };
    const Shell = struct { directions: enum { axes, corners, spiral }, radius: f64 };
    const shells: []const Shell = switch (count) {
        1 => &.{},
        7 => &.{.{ .directions = .axes, .radius = 0.84 }},
        15 => &.{ .{ .directions = .axes, .radius = 0.8 }, .{ .directions = .corners, .radius = 0.8 } },
        27 => &.{ .{ .directions = .axes, .radius = 0.45 }, .{ .directions = .corners, .radius = 0.45 }, .{ .directions = .spiral, .radius = 0.85 } },
        else => unreachable,
    };
    buffer[0] = @splat(0);
    var filled: u32 = 1;
    for (shells) |shell| {
        switch (shell.directions) {
            .axes => for (axes) |axis| {
                buffer[filled] = scaled(axis, shell.radius);
                filled += 1;
            },
            .corners => for (0..8) |bits| {
                var corner: Vec = undefined;
                inline for (0..3) |axis| corner[axis] = if (bits >> axis & 1 != 0) 1 else -1;
                buffer[filled] = scaled(corner, shell.radius / @sqrt(3.0));
                filled += 1;
            },
            .spiral => for (0..12) |index| {
                buffer[filled] = scaled(fibonacci(@intCast(index), 12), shell.radius);
                filled += 1;
            },
        }
    }
    assert(filled == count);
    return buffer[0..count];
}

/// The index into `cell_counts` of the fewest cells that are at most `depth_cap`
/// transport mean free paths across, a cell taken as its sphere's radius over the cube
/// root of their count.
fn splitOf(depth: f64, depth_cap: f64) usize {
    for (cell_counts, 0..) |count, index| {
        if (depth / std.math.cbrt(@as(f64, @floatFromInt(count))) <= depth_cap) return index;
    }
    return cell_counts.len - 1;
}

const Block = [basis][basis]f64;
const Face = struct { cell: u32, other: u32, coupling: Block };
const Exchange = struct { folded: [basis]f64 = @splat(0), raw: f64 = 0 };
/// A sphere a ray crosses, between `entry` and `exit` along it; the sphere's power
/// distance at t along the ray is t * t + slope * t + offset.
const Crossed = struct { sphere: u32, entry: f64, exit: f64, slope: f64, offset: f64 };
/// A stretch of a ray inside `sphere`'s part of the cloud, about `at` along it, and
/// the share of the ray's light that comes from it.
const Stretch = struct { sphere: u32, at: f64, share: f64 };
const Sums = struct {
    /// The monomials over the exposed points.
    values: [basis]f64 = @splat(0),
    exposed: u32 = 0,
    sky: [linear][harmonics]f64 = @splat(@splat(0)),
    sky_arriving: [harmonics]f64 = @splat(0),
};

/// The stretches of a ray through `crossed`, each in the part of the sphere nearest by
/// the power distance, from the ray's start on. With `through`, a stretch's share is
/// what a medium of extinction `transport` emits along it and passes through what lies
/// before it; without, the first stretch has it all.
fn walk(arena: Allocator, crossed: []const Crossed, transport: f64, through: bool, stretches: *std.ArrayList(Stretch)) Allocator.Error!void {
    var t: f64 = 0;
    var passed: f64 = 1;
    var owner: ?usize = null;
    while (true) {
        if (owner == null) {
            // Out of every sphere: on to the next one entered, which no other holds at
            // its surface.
            for (crossed, 0..) |sphere, index| {
                if (sphere.entry >= t and (owner == null or sphere.entry < crossed[owner.?].entry)) owner = index;
            }
            t = crossed[owner orelse return].entry;
        }
        const own = crossed[owner.?];
        // The stretch ends where the ray leaves the sphere, or sooner where another's
        // power distance falls below its own: the two differ by a line in t.
        var end = own.exit;
        var taker: ?usize = null;
        for (crossed, 0..) |sphere, index| {
            if (!(sphere.slope < own.slope)) continue;
            const crossing = (sphere.offset - own.offset) / (own.slope - sphere.slope);
            if (crossing > t and crossing < end) {
                end = crossing;
                taker = index;
            }
        }
        const kept = if (through) @exp(-transport * (end - t)) else 0;
        // A wall is met where the ray enters it.
        try stretches.append(arena, .{ .sphere = own.sphere, .at = if (through) 0.5 * (t + end) else t, .share = passed * (1 - kept) });
        passed *= kept;
        if (!(passed > 0)) return;
        t = end;
        owner = taker;
        if (taker == null) {
            // Left through its surface, where its power distance is zero: into the
            // sphere nearest there, if any holds the point.
            var least = own.slope * t + own.offset;
            for (crossed, 0..) |sphere, index| {
                const distance = sphere.slope * t + sphere.offset;
                if (sphere.entry < t and t < sphere.exit and distance < least) {
                    least = distance;
                    owner = index;
                }
            }
        }
    }
}

/// What `build` measures the cells from.
const Builder = struct {
    centres: []const Vec,
    radii: []const f64,
    first: []const u32,
    split: []const usize,
    sites: []const Vec,
    volumes: []f64,
    /// Each cell's own equations, as they depend on its own unknowns.
    blocks: []Block,
    diffusion: f64,

    fn power(builder: *const Builder, sphere: usize, pos: Vec) f64 {
        const d = pos - builder.centres[sphere];
        return dot(d, d) - builder.radii[sphere] * builder.radii[sphere];
    }

    /// Whether no sphere but `sphere` and `other` is nearer to `pos` than `nearest`.
    fn noneNearer(builder: *const Builder, sphere: usize, other: usize, pos: Vec, nearest: f64, strictly: bool) bool {
        for (0..builder.radii.len) |index| {
            if (index == sphere or index == other) continue;
            const distance = builder.power(index, pos);
            if (distance < nearest or (strictly and distance == nearest)) return false;
        }
        return true;
    }

    /// The cell of `sphere` whose site is nearest `pos`.
    fn cellAt(builder: *const Builder, sphere: usize, pos: Vec) u32 {
        const first = builder.first[sphere];
        var best: u32 = first;
        var least = std.math.floatMax(f64);
        for (first..first + cell_counts[builder.split[sphere]]) |cell| {
            const d = pos - builder.sites[cell];
            if (dot(d, d) < least) {
                least = dot(d, d);
                best = @intCast(cell);
            }
        }
        return best;
    }

    fn holds(builder: *const Builder, sphere: usize) bool {
        for (builder.first[sphere]..builder.first[sphere] + cell_counts[builder.split[sphere]]) |cell| {
            if (builder.volumes[cell] > 0) return true;
        }
        return false;
    }

    /// The face between cells `a` and `b`, sampled at `points` of area `weight` each,
    /// its normal out of `a`: the flux through it out of a cell, the fluence's jump
    /// times its weight less the two fields' mean slope, tested by that cell's
    /// monomials. The cell's own part goes to its block, the other's to the face.
    fn addFace(builder: *const Builder, arena: Allocator, faces: *std.ArrayList(Face), a: u32, b: u32, points: []const Vec, weight: f64, normal: Vec) Allocator.Error!void {
        const area = weight * @as(f64, @floatFromInt(points.len));
        const jump = jump_weight * area / @min(builder.volumes[a], builder.volumes[b]);
        const sides = [2]struct { cell: u32, other: u32, out: Vec }{ .{ .cell = a, .other = b, .out = normal }, .{ .cell = b, .other = a, .out = -normal } };
        for (sides) |side| {
            const face = try faces.addOne(arena);
            face.* = .{ .cell = side.cell, .other = side.other, .coupling = @splat(@splat(0)) };
            const block = &builder.blocks[side.cell];
            for (points) |pos| {
                const own = pos - builder.sites[side.cell];
                const beyond = pos - builder.sites[side.other];
                const tested = monomials(own);
                for (tested, gradients(own), monomials(beyond), gradients(beyond), 0..) |value, slope, value_beyond, slope_beyond, column| {
                    const kept = builder.diffusion * weight * (jump * value - 0.5 * dot(slope, side.out));
                    const passed = builder.diffusion * weight * (jump * value_beyond + 0.5 * dot(slope_beyond, side.out));
                    for (tested, 0..) |test_value, row| {
                        block[row][column] += test_value * kept;
                        face.coupling[row][column] += test_value * passed;
                    }
                }
            }
        }
    }
};

/// The inverse of `block` by Gauss-Jordan elimination with partial pivoting, or zero
/// where it has none: a cell without it stays unlit.
fn inverted(comptime n: usize, block: [n][n]f64) [n][n]f64 {
    var m = block;
    var result: [n][n]f64 = @splat(@splat(0));
    for (0..n) |index| result[index][index] = 1;
    for (0..n) |column| {
        var pivot = column;
        for (column + 1..n) |row| {
            if (@abs(m[row][column]) > @abs(m[pivot][column])) pivot = row;
        }
        if (!(@abs(m[pivot][column]) > 0)) return @splat(@splat(0));
        std.mem.swap([n]f64, &m[pivot], &m[column]);
        std.mem.swap([n]f64, &result[pivot], &result[column]);
        const scale = 1.0 / m[column][column];
        for (0..n) |k| {
            m[column][k] *= scale;
            result[column][k] *= scale;
        }
        for (0..n) |row| {
            if (row == column) continue;
            const factor = m[row][column];
            for (0..n) |k| {
                m[row][k] -= factor * m[column][k];
                result[row][k] -= factor * result[column][k];
            }
        }
    }
    return result;
}

/// A cell's equations solved: what a unit given to each gives each of the cell's
/// numbers, in the order of the buffers' rows.
const Solve = struct {
    sun: [sun_rows][basis]f64 = @splat(@splat(0)),
    sky: [sky_rows][linear]f64 = @splat(@splat(0)),
    /// What a unit of light arriving at the exposed points, summed over them, takes
    /// from the mean light leaving them.
    arriving: f64 = 0,

    fn init(block: Block, sum: Sums) Solve {
        const inverse = inverted(basis, block);
        var first_order: [linear][linear]f64 = undefined;
        for (&first_order, block[0..linear]) |*row, whole| row.* = whole[0..linear].*;
        const inverse_linear = inverted(linear, first_order);
        var solve: Solve = .{};
        for (inverse, 0..) |row, k| solve.sun[if (k < leaving) k else k + 1] = row;
        solve.sky[0..linear].* = inverse_linear;
        if (sum.exposed > 0) {
            // The light leaving is half the fluence's mean over the points, less the
            // mean light arriving.
            const points: f64 = @floatFromInt(sum.exposed);
            for (sum.values, inverse) |value, row| {
                for (&solve.sun[leaving], row) |*entry, solved| entry.* += 0.5 * value / points * solved;
            }
            for (sum.values[0..linear], inverse_linear) |value, row| {
                for (&solve.sky[leaving], row) |*entry, solved| entry.* += 0.5 * value / points * solved;
            }
            solve.arriving = 1.0 / points;
        }
        return solve;
    }

    /// What `given`, a number per equation, gives the sun's numbers.
    fn sunOf(solve: *const Solve, given: [basis]f64) [sun_rows]f64 {
        var result: [sun_rows]f64 = undefined;
        for (&result, solve.sun) |*out, row| {
            out.* = 0;
            for (row, given) |entry, value| out.* += entry * value;
        }
        return result;
    }

    /// And the sky's, of its equations' `given`.
    fn skyOf(solve: *const Solve, given: [linear]f64) [sky_rows]f64 {
        var result: [sky_rows]f64 = undefined;
        for (&result, solve.sky) |*out, row| {
            out.* = 0;
            for (row, given) |entry, value| out.* += entry * value;
        }
        return result;
    }
};

/// Column `column` of `matrix`.
fn columnOf(comptime n: usize, matrix: [n][basis]f64, column: usize) [n]f64 {
    var result: [n]f64 = undefined;
    for (&result, matrix) |*out, row| out.* = row[column];
    return result;
}

/// The cells of `spheres`, xyz the centre and w the radius in the bench frame, for a
/// cloud of transport extinction `transport` per bench unit. Should the cap ask for
/// more than `cell_count_max` cells, it is doubled until it does not. With `through`
/// a fan's ray goes on through the spheres it meets, each giving what the medium
/// along the ray inside it emits and the sky what is left; without, the ray ends on
/// the first, as on a wall.
pub fn build(gpa: Allocator, io: std.Io, spheres: []const [4]f32, transport: f64, depth_cap: f64, through: bool) Allocator.Error!SphereCells {
    var laps: Laps = .start(io);
    const count = spheres.len;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const centres = try arena.alloc(Vec, count);
    const radii = try arena.alloc(f64, count);
    for (spheres, centres, radii) |sphere, *centre, *radius| {
        centre.* = .{ sphere[0], sphere[1], sphere[2] };
        radius.* = sphere[3];
    }
    const split = try arena.alloc(usize, count);
    const first = try arena.alloc(u32, count);
    var cap = depth_cap;
    var total: u32 = undefined;
    while (true) : (cap *= 2) {
        total = 0;
        for (radii, split, first) |radius, *index, *start| {
            index.* = splitOf(transport * radius, cap);
            start.* = total;
            total += cell_counts[index.*];
        }
        if (total <= cell_count_max) break;
    }
    const sites = try arena.alloc(Vec, total);
    const sphere_of = try arena.alloc(u32, total);
    for (centres, radii, split, first, 0..) |centre, radius, index, start, sphere| {
        var buffer: [sites_max]Vec = undefined;
        for (sitePattern(cell_counts[index], &buffer), start..) |site, cell| {
            sites[cell] = centre + scaled(site, radius);
            sphere_of[cell] = @intCast(sphere);
        }
    }
    const volumes = try arena.alloc(f64, total);
    @memset(volumes, 0);
    const blocks = try arena.alloc(Block, total);
    @memset(blocks, @splat(@splat(0)));
    const builder: Builder = .{ .centres = centres, .radii = radii, .first = first, .split = split, .sites = sites, .volumes = volumes, .blocks = blocks, .diffusion = 1.0 / (3.0 * transport) };

    laps.end("sites");

    // The cells: each sphere's ball, where the sphere is the nearest, by the nearest
    // site; and the diffusion of each cell's field through its volume.
    const tallies = try arena.alloc(u32, total);
    @memset(tallies, 0);
    for (0..count) |sphere| {
        const points = measure_points * cell_counts[split[sphere]];
        for (0..points) |k| {
            const pos = centres[sphere] + scaled(ballPoint(@intCast(k), points), radii[sphere]);
            if (!builder.noneNearer(sphere, sphere, pos, builder.power(sphere, pos), false)) continue;
            const cell = builder.cellAt(sphere, pos);
            tallies[cell] += 1;
            const slopes = gradients(pos - sites[cell]);
            for (slopes, 0..) |tested, row| {
                for (slopes, 0..) |slope, column| blocks[cell][row][column] += dot(tested, slope);
            }
        }
        const weight = 4.0 / 3.0 * std.math.pi * radii[sphere] * radii[sphere] * radii[sphere] / @as(f64, @floatFromInt(points));
        for (first[sphere]..first[sphere] + cell_counts[split[sphere]]) |cell| {
            if (tallies[cell] < cell_points_min) continue;
            volumes[cell] = weight * @as(f64, @floatFromInt(tallies[cell]));
            for (&blocks[cell]) |*row| {
                for (row) |*entry| entry.* *= builder.diffusion * weight;
            }
        }
    }

    laps.end("volumes");

    // The points the sun's deposit is summed over, fewer than measure the cells.
    const Point = struct { cell: u32, pos: Vec };
    var deposits: std.ArrayList(Point) = .empty;
    for (0..count) |sphere| {
        const points = deposit_points[split[sphere]];
        for (0..points) |k| {
            const pos = centres[sphere] + scaled(ballPoint(@intCast(k), points), radii[sphere]);
            if (!builder.noneNearer(sphere, sphere, pos, builder.power(sphere, pos), false)) continue;
            const cell = builder.cellAt(sphere, pos);
            if (volumes[cell] > 0) try deposits.append(arena, .{ .cell = cell, .pos = pos });
        }
    }

    laps.end("deposit points");

    var faces: std.ArrayList(Face) = .empty;
    const tallied = try arena.alloc(u32, sites_max * sites_max);
    var kept: [split_samples]struct { pair: u32, pos: Vec } = undefined;
    var shared: [split_samples]Vec = undefined;
    for (0..count) |i| {
        if (!builder.holds(i)) continue;
        // Across the disc where another sphere's surface meets this one's, on the plane
        // of equal power distance, the part no third sphere is nearer to.
        for (i + 1..count) |j| {
            const between = centres[j] - centres[i];
            const d = @sqrt(dot(between, between));
            if (!builder.holds(j) or d >= radii[i] + radii[j] or d <= @abs(radii[i] - radii[j])) continue;
            const normal = scaled(between, 1.0 / d);
            const plane = (d * d + radii[i] * radii[i] - radii[j] * radii[j]) / (2.0 * d);
            const disc = @sqrt(@max(radii[i] * radii[i] - plane * plane, 0.0));
            const samples: u32 = if (split[i] == 0 and split[j] == 0) cut_samples else split_samples;
            const cells_j = cell_counts[split[j]];
            const pairs = tallied[0 .. cell_counts[split[i]] * cells_j];
            @memset(pairs, 0);
            var kept_count: u32 = 0;
            for (0..samples) |k| {
                const pos = centres[i] + scaled(normal, plane) + localToWorld(scaled(discPoint(@intCast(k), samples), disc), normal);
                if (!builder.noneNearer(i, j, pos, builder.power(i, pos), true)) continue;
                const pair = (builder.cellAt(i, pos) - first[i]) * cells_j + builder.cellAt(j, pos) - first[j];
                pairs[pair] += 1;
                kept[kept_count] = .{ .pair = pair, .pos = pos };
                kept_count += 1;
            }
            for (pairs, 0..) |tally, pair| {
                const a: u32 = first[i] + @as(u32, @intCast(pair / cells_j));
                const b: u32 = first[j] + @as(u32, @intCast(pair % cells_j));
                if (tally < 2 or !(volumes[a] > 0) or !(volumes[b] > 0)) continue;
                var shared_count: u32 = 0;
                for (kept[0..kept_count]) |sample| {
                    if (sample.pair != pair) continue;
                    shared[shared_count] = sample.pos;
                    shared_count += 1;
                }
                try builder.addFace(arena, &faces, a, b, shared[0..shared_count], std.math.pi * disc * disc / @as(f64, @floatFromInt(samples)), normal);
            }
        }
        // Between two cells of the sphere, on the plane halfway between their sites.
        const cells_i = cell_counts[split[i]];
        for (first[i]..first[i] + cells_i) |a| {
            for (a + 1..first[i] + cells_i) |b| {
                if (!(volumes[a] > 0) or !(volumes[b] > 0)) continue;
                const normal = normalized(sites[b] - sites[a]);
                const offset = dot(scaled(sites[a] + sites[b], 0.5) - centres[i], normal);
                if (@abs(offset) >= radii[i]) continue;
                const disc = @sqrt(radii[i] * radii[i] - offset * offset);
                var shared_count: u32 = 0;
                sampling: for (0..split_samples) |k| {
                    const pos = centres[i] + scaled(normal, offset) + localToWorld(scaled(discPoint(@intCast(k), split_samples), disc), normal);
                    if (!builder.noneNearer(i, i, pos, builder.power(i, pos), false)) continue;
                    const to_a = pos - sites[a];
                    for (first[i]..first[i] + cells_i) |c| {
                        const to_c = pos - sites[c];
                        if (c != a and c != b and dot(to_c, to_c) <= dot(to_a, to_a)) continue :sampling;
                    }
                    shared[shared_count] = pos;
                    shared_count += 1;
                }
                if (shared_count < 2) continue;
                try builder.addFace(arena, &faces, @intCast(a), @intCast(b), shared[0..shared_count], std.math.pi * disc * disc / split_samples, normal);
            }
        }
    }

    laps.end("faces");

    // The exposed points and their fans.
    const sums = try arena.alloc(Sums, total);
    @memset(sums, .{});
    var exchanges: std.AutoHashMapUnmanaged(u64, Exchange) = .empty;
    var crossed: std.ArrayList(Crossed) = .empty;
    var stretches: std.ArrayList(Stretch) = .empty;
    for (0..count) |sphere| {
        if (!builder.holds(sphere)) continue;
        const points = surface_points[split[sphere]];
        const area = 4.0 * std.math.pi * radii[sphere] * radii[sphere] / @as(f64, @floatFromInt(points));
        for (0..points) |k| {
            const normal = fibonacci(@intCast(k), points);
            const pos = centres[sphere] + scaled(normal, radii[sphere]);
            if (!builder.noneNearer(sphere, sphere, pos, 0, false)) continue;
            const cell = builder.cellAt(sphere, pos);
            if (!(volumes[cell] > 0)) continue;
            // The point leaks half the fluence there.
            const share = monomials(pos - sites[cell]);
            const sum = &sums[cell];
            for (share, 0..) |tested, row| {
                for (share, 0..) |value, column| blocks[cell][row][column] += tested * 0.5 * area * value;
                sum.values[row] += tested;
            }
            sum.exposed += 1;
            const origin = centres[sphere] + scaled(normal, (1.0 + fan_offset) * radii[sphere]);
            for (0..fan_rays) |ray| {
                // The upper half of a spiral over the sphere, about the normal, each ray
                // weighed by its cosine with it over the fan's sum.
                const dir = localToWorld(fibonacci(@intCast(ray), 2 * fan_rays), normal);
                const weight = (1.0 - (2.0 * @as(f64, @floatFromInt(ray)) + 1.0) / (2 * fan_rays)) * 2.0 / fan_rays;
                crossed.clearRetainingCapacity();
                for (0..count) |other| {
                    if (other == sphere) continue;
                    const from = origin - centres[other];
                    const b = dot(from, dir);
                    const offset = dot(from, from) - radii[other] * radii[other];
                    const discriminant = b * b - offset;
                    if (discriminant < 0 or -b - @sqrt(discriminant) <= 0) continue;
                    try crossed.append(arena, .{ .sphere = @intCast(other), .entry = -b - @sqrt(discriminant), .exit = -b + @sqrt(discriminant), .slope = 2 * b, .offset = offset });
                }
                stretches.clearRetainingCapacity();
                try walk(arena, crossed.items, transport, through, &stretches);
                var sky_share: f64 = 1;
                for (stretches.items) |stretch| {
                    const source = builder.cellAt(stretch.sphere, origin + scaled(dir, stretch.at));
                    const entry = try exchanges.getOrPutValue(arena, @as(u64, cell) << 32 | source, .{});
                    for (&entry.value_ptr.folded, share) |*folded, tested| folded.* += 2.0 * area * tested * weight * stretch.share;
                    entry.value_ptr.raw += weight * stretch.share;
                    sky_share -= stretch.share;
                }
                if (sky_share > 0) {
                    // Pi times the cosine-weighted mean radiance is the light arriving.
                    for (skyBasis(dir), 0..) |harmonic, h| {
                        for (&sum.sky, share[0..linear]) |*row, tested| row[h] += 2.0 * area * tested * std.math.pi * weight * sky_share * harmonic;
                        sum.sky_arriving[h] += std.math.pi * weight * sky_share * harmonic;
                    }
                }
            }
        }
    }

    laps.end("fans");

    var result: SphereCells = .{ .sphere_cells = &.{}, .cells = &.{}, .ranges = &.{}, .faces = &.{}, .exchange = &.{}, .points = &.{} };
    errdefer result.deinit(gpa);
    result.sphere_cells = try gpa.alloc([4]u32, count);
    for (result.sphere_cells, first, split) |*out, start, index| out.* = .{ start, cell_counts[index], 0, 0 };
    result.ranges = try gpa.alloc([8]u32, total);
    for (result.ranges, sphere_of) |*range, sphere| range.* = .{ 0, 0, 0, 0, 0, 0, sphere, 0 };
    for (faces.items) |face| result.ranges[face.cell][1] += 1;
    var exchanged = exchanges.iterator();
    while (exchanged.next()) |entry| result.ranges[@intCast(entry.key_ptr.* >> 32)][3] += 1;
    for (deposits.items) |point| result.ranges[point.cell][5] += 1;
    var starts = [3]u32{ 0, 0, 0 };
    for (result.ranges) |*range| {
        inline for (0..3) |list| {
            range[2 * list] = starts[list];
            starts[list] += range[2 * list + 1];
            // Refilled as the list's elements are placed.
            range[2 * list + 1] = 0;
        }
    }
    laps.end("ranges");
    const solves = try arena.alloc(Solve, total);
    for (solves, blocks, sums, volumes) |*solve, block, sum, volume| solve.* = if (volume > 0) .init(block, sum) else .{};
    laps.end("inverses");
    result.faces = try gpa.alloc([face_values][4]f32, faces.items.len);
    for (faces.items) |face| {
        const range = &result.ranges[face.cell];
        const out = &result.faces[range[0] + range[1]];
        out.* = @splat(@splat(0));
        out[0][0] = @bitCast(face.other);
        const solve = &solves[face.cell];
        for (0..basis) |column| {
            const given = columnOf(basis, face.coupling, column);
            for (solve.sunOf(given), 0..) |entry, row| {
                const at = if (column < linear + 3) column else column + 1;
                out[1 + row_values * row + at / 4][at % 4] = @floatCast(entry);
            }
            if (column >= linear) continue;
            for (solve.skyOf(given[0..linear].*), 0..) |entry, row| out[1 + sun_rows * row_values + row][column] = @floatCast(entry);
        }
        range[1] += 1;
    }
    result.exchange = try gpa.alloc([unknown_rows][4]f32, exchanges.count());
    exchanged = exchanges.iterator();
    while (exchanged.next()) |entry| {
        const cell: u32 = @intCast(entry.key_ptr.* >> 32);
        const range = &result.ranges[cell];
        const solve = &solves[cell];
        const folded = entry.value_ptr.folded;
        var sun = solve.sunOf(folded);
        var sky = solve.skyOf(folded[0..linear].*);
        sun[leaving] -= solve.arriving * entry.value_ptr.raw;
        sky[leaving] -= solve.arriving * entry.value_ptr.raw;
        const out = &result.exchange[range[2] + range[3]];
        const source: f32 = @bitCast(@as(u32, @truncate(entry.key_ptr.*)));
        for (out[0..sky_rows], sun[0..sky_rows], sky) |*row, of_sun, of_sky| row.* = .{ @floatCast(of_sun), @floatCast(of_sky), 0, source };
        for (out[sky_rows..], 0..) |*row, index| {
            const second = sun[sky_rows + 3 * index ..][0..3];
            row.* = .{ @floatCast(second[0]), @floatCast(second[1]), @floatCast(second[2]), source };
        }
        range[3] += 1;
    }
    result.points = try gpa.alloc([4]f32, deposits.items.len);
    for (deposits.items) |point| {
        const range = &result.ranges[point.cell];
        result.points[range[4] + range[5]] = .{ @floatCast(point.pos[0]), @floatCast(point.pos[1]), @floatCast(point.pos[2]), 0 };
        range[5] += 1;
    }
    result.cells = try gpa.alloc([cell_values][4]f32, total);
    for (result.cells, sites, volumes, sums, solves) |*cell, site, volume, sum, solve| {
        cell.* = @splat(@splat(0));
        if (!(volume > 0)) continue;
        cell[row_site] = .{ @floatCast(site[0]), @floatCast(site[1]), @floatCast(site[2]), @floatCast(volume) };
        for (solve.sun, 0..) |row, index| {
            for (row, 0..) |entry, column| {
                const at = if (column < linear + 3) column else column + 1;
                cell[row_solve + row_values * index + at / 4][at % 4] = @floatCast(entry);
            }
        }
        for (0..harmonics) |h| {
            var given: [linear]f64 = undefined;
            for (&given, sum.sky) |*value, row| value.* = row[h];
            var sky = solve.skyOf(given);
            sky[leaving] -= solve.arriving * sum.sky_arriving[h];
            for (sky, 0..) |entry, row| {
                const at = row * harmonics + h;
                cell[row_sky + at / 4][at % 4] = @floatCast(entry);
            }
        }
    }
    laps.end("fold");
    var text: [Laps.text_len]u8 = undefined;
    log.info("{d} cells of {d} spheres: {s}", .{ total, count, laps.write(&text) });
    return result;
}

pub fn deinit(cells: *SphereCells, gpa: Allocator) void {
    gpa.free(cells.points);
    gpa.free(cells.exchange);
    gpa.free(cells.faces);
    gpa.free(cells.ranges);
    gpa.free(cells.cells);
    gpa.free(cells.sphere_cells);
    cells.* = undefined;
}

test "a lone sphere is one cell, all of it exposed to the sky" {
    const gpa = std.testing.allocator;
    var cells = try build(gpa, std.testing.io, &.{.{ 1, 2, 3, 2 }}, 0.5, 4, false);
    defer cells.deinit(gpa);
    try std.testing.expectEqual(1, cells.cells.len);
    try std.testing.expectEqual(0, cells.faces.len);
    try std.testing.expectEqual(0, cells.exchange.len);
    try std.testing.expectEqual(deposit_points[0], cells.points.len);
    try std.testing.expectApproxEqRel(4.0 / 3.0 * std.math.pi * 8.0, cells.cells[0][row_site][3], 1e-6);
    // Every ray sees the sky: a uniform one fills the sphere with 4 pi times its radiance.
    try std.testing.expectApproxEqRel(4.0 * std.math.pi * 0.2820948, cells.cells[0][row_sky][0], 1e-3);
}

test "a sphere eight transport depths across is cut into seven cells that share its volume" {
    const gpa = std.testing.allocator;
    var cells = try build(gpa, std.testing.io, &.{.{ 0, 0, 0, 1 }}, 6, 4, false);
    defer cells.deinit(gpa);
    try std.testing.expectEqual(7, cells.cells.len);
    var volume: f32 = 0;
    for (cells.cells) |cell| volume += cell[row_site][3];
    try std.testing.expectApproxEqRel(4.0 / 3.0 * std.math.pi, volume, 1e-6);
    // The centre's cell meets each of the six about it.
    try std.testing.expectEqual(6, cells.ranges[0][1]);
}
