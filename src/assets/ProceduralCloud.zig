//! A procedural cumulus for the `cloud_bench` render mode: a cluster of overlapping
//! spheres grown from a seed, whose union's surface a billowy noise displaces
//! (src/render/clouds/CloudShape.zig), as the sphere-graph light
//! (shaders/clouds/sphere_graph.slang) takes its clouds: it solves the light on the
//! spheres and reads the cloud's depths from the displaced density. The cluster and
//! the displacement are those the method was measured on
//! (docs/research/20261121-sphere-graph-light.md): the 124-sphere cloud, and three
//! passes of billows along the surface's normal, each re-measuring the surface, at
//! the amplitude that reads as billowy. Without the billows the surface is the union's,
//! its creases rounded.
//!
//! Lengths are in recipe units, in which the large spheres' radii are about one.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// The config's name for a slot that holds one.
pub const stem = "procedural";

/// Cloud units per recipe unit: at the bench's ten metres a unit, a hundred metres,
/// which at its default extinction puts a recipe unit at 1.8 transport depths, inside
/// the 0.5 to 4 the method was measured over.
pub const unit = 10;
pub const voxel = 0.02;
/// The first pass's displacement at most, inward or outward, and its billows' size;
/// each later pass has `amplitude_falloff` of the amplitude and `size_falloff` of the
/// size of the one before.
pub const amplitude = 0.3;
pub const element_size = 1.3;
pub const pass_count = 3;
pub const amplitude_falloff = 0.35;
pub const size_falloff = 0.5;
/// What a pass's seed is past the one before's.
pub const scale_seed_step = 31;
/// The deviation of the Gaussian that rounds the creases between the spheres before
/// the first pass.
pub const presmooth = 0.07;
/// The Gaussian's taps reach this many deviations, as scipy's.
const gaussian_reach = 4;
pub const gaussian_radius: comptime_int = @intFromFloat(gaussian_reach * presmooth / voxel + 0.5);
/// The passes' displacements at most, summed.
const reach_max = amplitude * (1 - amplitude_falloff * amplitude_falloff * amplitude_falloff) / (1 - amplitude_falloff);
/// With the voxels past the surface that the gradient and the majorants read.
pub const margin = reach_max + 4 * voxel;

/// The passes' noise: rounded puffs with sharp creases between them, after Houdini's
/// cloud billowy noise, folded gradient noise over `octave_count` octaves, each of
/// `octave_gain` of the one before, blended by `cell_blend` with rounded cells.
pub const billows = struct {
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
};

const log = std.log.scoped(.procedural_cloud);

/// A seed's spheres and the grid its cloud's voxels take, before any voxel is made.
pub const Cluster = struct {
    /// Recipe units; the caller's to free.
    spheres: [][4]f32,
    /// Voxels per axis.
    size: [3]u32,
    /// Where voxel (0, 0, 0) starts, recipe units.
    origin: [3]f32,

    /// With `gap` above zero the cluster is parted in two with that much air between
    /// the parts where they come nearest: the spheres that cross the middle of its
    /// extent along x go, either side keeps the group of spheres hanging together that
    /// has the most volume, and the two slide towards each other until the air is `gap`.
    pub fn init(gpa: Allocator, seed: u32, gap: f32) Allocator.Error!Cluster {
        var spheres = try growCluster(gpa, seed);
        errdefer gpa.free(spheres);
        if (gap > 0) spheres = try part(gpa, spheres, gap);
        var low: [3]f32 = @splat(std.math.floatMax(f32));
        var high: [3]f32 = @splat(-std.math.floatMax(f32));
        for (spheres) |sphere| {
            for (&low, &high, sphere[0..3]) |*l, *h, c| {
                l.* = @min(l.*, c - sphere[3] - margin);
                h.* = @max(h.*, c + sphere[3] + margin);
            }
        }
        var size: [3]u32 = undefined;
        for (&size, low, high) |*n, l, h| n.* = @intFromFloat(@ceil((h - l) / voxel));
        return .{ .spheres = spheres, .size = size, .origin = low };
    }
};

/// `Cluster.init`'s parting of `spheres`, which it frees or returns shortened.
fn part(gpa: Allocator, spheres: [][4]f32, gap: f32) Allocator.Error![][4]f32 {
    var first = std.math.floatMax(f32);
    var last = -std.math.floatMax(f32);
    for (spheres) |sphere| {
        first = @min(first, sphere[0] - sphere[3]);
        last = @max(last, sphere[0] + sphere[3]);
    }
    const middle = 0.5 * (first + last);
    // Per sphere the group it hangs together with, by the least index in it; none for
    // a sphere across the middle.
    const none = std.math.maxInt(usize);
    const group = try gpa.alloc(usize, spheres.len);
    defer gpa.free(group);
    for (group, spheres, 0..) |*own, sphere, index| own.* = if (@abs(sphere[0] - middle) < sphere[3]) none else index;
    var merged = true;
    while (merged) {
        merged = false;
        for (spheres, 0..) |a, i| for (spheres[0..i], 0..) |b, j| {
            if (group[i] == none or group[j] == none or group[i] == group[j]) continue;
            if (@sqrt(distanceSquared(a[0..3].*, b[0..3].*)) >= a[3] + b[3]) continue;
            const joined = @min(group[i], group[j]);
            group[i] = joined;
            group[j] = joined;
            merged = true;
        };
    }
    // Either side's group of the most volume, by its spheres' own.
    var largest = [2]usize{ none, none };
    var most = [2]f32{ 0, 0 };
    for (group, spheres) |own, sphere| {
        if (own == none) continue;
        var volume: f32 = 0;
        for (group, spheres) |other, member| {
            if (other == own) volume += member[3] * member[3] * member[3];
        }
        const side = @intFromBool(sphere[0] > middle);
        if (volume > most[side]) {
            most[side] = volume;
            largest[side] = own;
        }
    }
    var kept: usize = 0;
    for (spheres, group) |sphere, own| {
        if (own == none or (own != largest[0] and own != largest[1])) continue;
        spheres[kept] = sphere;
        kept += 1;
    }
    const parted = try gpa.realloc(spheres, kept);
    // Along the line between the centres of the two spheres nearest across the parting, a
    // slide shortens their air by its length and no other pair's by more.
    var air = std.math.floatMax(f32);
    var towards: [3]f32 = undefined;
    for (parted) |a| {
        if (a[0] > middle) continue;
        for (parted) |b| {
            if (b[0] < middle) continue;
            const apart = @sqrt(distanceSquared(a[0..3].*, b[0..3].*));
            if (apart - a[3] - b[3] >= air) continue;
            air = apart - a[3] - b[3];
            for (&towards, a[0..3], b[0..3]) |*t, p, q| t.* = (p - q) / apart;
        }
    }
    for (parted) |*sphere| {
        const share: f32 = if (sphere[0] > middle) 0.5 else -0.5;
        for (sphere[0..3], towards) |*at, t| at.* += share * (air - gap) * t;
    }
    log.info("parted by {d:.3}: {d} of {d} spheres left, brought {d:.3} nearer", .{ gap, kept, group.len, air - gap });
    return parted;
}

/// The reference's 124-sphere cloud, y up: two rows of large spheres, lobes on them, a
/// tower with its own lobes, then small and tiny spheres over the surface.
fn growCluster(gpa: Allocator, seed: u32) Allocator.Error![][4]f32 {
    var prng: std.Random.Xoshiro256 = .init(seed);
    var grower: Grower = .{ .random = prng.random(), .spheres = .empty };
    errdefer grower.spheres.deinit(gpa);
    for ([_]f32{ -0.9, 0.9 }, 0..) |z, row| {
        var x: f32 = -3.2 + 0.5 * @as(f32, @floatFromInt(row));
        while (x < 3.2) {
            const r = grower.uniform(0.9, 1.25);
            try grower.spheres.append(gpa, .{ x, 0.55 * r + grower.uniform(-0.1, 0.1), z + grower.uniform(-0.3, 0.3), r });
            x += r * grower.uniform(1.05, 1.35);
        }
    }
    try grower.grow(gpa, 10, .{ 0.65, 0.95 }, 0.35, 0.35, null);
    const tower_first = grower.spheres.items.len;
    try grower.spheres.appendSlice(gpa, &.{ .{ 0.8, 2.6, 0.2, 0.85 }, .{ 1.0, 3.5, 0.1, 0.7 }, .{ 1.15, 4.25, 0.25, 0.55 } });
    try grower.grow(gpa, 6, .{ 0.3, 0.5 }, 0.0, 0.4, .{ tower_first, grower.spheres.items.len });
    try grower.grow(gpa, 34, .{ 0.3, 0.5 }, -0.25, 0.4, null);
    try grower.grow(gpa, 60, .{ 0.13, 0.24 }, -0.3, 0.45, null);
    return grower.spheres.toOwnedSlice(gpa);
}

const Grower = struct {
    random: std.Random,
    spheres: std.ArrayList([4]f32),

    const tries_max = 20000;
    /// How far out of its parent a new sphere's centre lies, in the parent's radii.
    const attachment = 0.95;
    const probe_count = 96;

    fn uniform(grower: *Grower, low: f32, high: f32) f32 {
        return low + (high - low) * grower.random.float(f32);
    }

    /// Attaches `count` spheres of radii within `radii` to the surfaces of the spheres
    /// `parents`, or of any so far, the new ones too, no lower on a parent than where
    /// its normal's cosine with the vertical is `cos_min`, keeping those of which more
    /// than `exposed_min` sticks out of the cluster.
    fn grow(grower: *Grower, gpa: Allocator, count: u32, radii: [2]f32, cos_min: f32, exposed_min: f32, parents: ?[2]usize) Allocator.Error!void {
        var left = count;
        var tries: u32 = 0;
        while (left > 0 and tries < tries_max) : (tries += 1) {
            const pool = if (parents) |range| grower.spheres.items[range[0]..range[1]] else grower.spheres.items;
            const parent = pool[grower.random.uintLessThan(usize, pool.len)];
            const cos_polar = grower.uniform(cos_min, 1);
            const sin_polar = @sqrt(1 - cos_polar * cos_polar);
            const azimuth = grower.uniform(0, 2 * std.math.pi);
            const r = grower.uniform(radii[0], radii[1]);
            const reach = attachment * parent[3];
            const sphere = [4]f32{ parent[0] + reach * sin_polar * @cos(azimuth), parent[1] + reach * cos_polar, parent[2] + reach * sin_polar * @sin(azimuth), r };
            if (grower.exposedFraction(sphere) > exposed_min) {
                try grower.spheres.append(gpa, sphere);
                left -= 1;
            }
        }
    }

    /// The share of `sphere`'s surface outside every sphere so far.
    fn exposedFraction(grower: *const Grower, sphere: [4]f32) f32 {
        var exposed: u32 = 0;
        for (0..probe_count) |index| {
            const direction = fibonacciDirection(index, probe_count);
            const point = [3]f32{ sphere[0] + sphere[3] * direction[0], sphere[1] + sphere[3] * direction[1], sphere[2] + sphere[3] * direction[2] };
            exposed += for (grower.spheres.items) |other| {
                if (distanceSquared(point, other[0..3].*) < other[3] * other[3]) break 0;
            } else 1;
        }
        return @as(f32, @floatFromInt(exposed)) / probe_count;
    }
};

/// Direction `index` of `count` spread evenly over the sphere by a Fibonacci spiral.
fn fibonacciDirection(index: usize, count: usize) [3]f32 {
    const i = @as(f32, @floatFromInt(index)) + 0.5;
    const y = 1 - 2 * i / @as(f32, @floatFromInt(count));
    const azimuth = i * std.math.pi * (3 - @sqrt(5.0));
    const s = @sqrt(1 - y * y);
    return .{ s * @cos(azimuth), y, s * @sin(azimuth) };
}

fn distanceSquared(a: [3]f32, b: [3]f32) f32 {
    var sum: f32 = 0;
    for (a, b) |p, q| sum += (p - q) * (p - q);
    return sum;
}

const testing = std.testing;

test "a seed's cluster is the same each time" {
    const a = try growCluster(testing.allocator, 42);
    defer testing.allocator.free(a);
    const b = try growCluster(testing.allocator, 42);
    defer testing.allocator.free(b);
    try testing.expectEqualSlices([4]f32, a, b);
}
