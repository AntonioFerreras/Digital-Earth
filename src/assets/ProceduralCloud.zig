//! A procedural cumulus for the `cloud_bench` render mode: a cluster of overlapping
//! spheres grown from a seed, whose union's surface a billowy noise displaces, as the
//! sphere-graph light (shaders/clouds/sphere_graph.slang) takes its clouds: it solves
//! the light on the spheres and reads the cloud's depths from the displaced density.
//! The cluster and the displacement are those the method was measured on
//! (docs/research/20261121-sphere-graph-light.md): the 124-sphere cloud, and three
//! passes of billows along the surface's normal, each re-measuring the surface, at
//! the amplitude that reads as billowy. The density is one inside and zero outside,
//! with the surface's cut through a voxel as that voxel's coverage. Without the
//! billows the surface is the union's, its creases rounded. `Noise`'s others are the
//! billows as a function of a point and the spheres alone, for a march that has no
//! voxels.
//!
//! Lengths are in recipe units, in which the large spheres' radii are about one,
//! until `generate` scales the volume and the spheres to cloud units.

const ProceduralCloud = @This();

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Io = std.Io;
const CloudVolume = @import("CloudVolume.zig");
const BillowTables = @import("BillowTables.zig");
const ErosionTables = @import("ErosionTables.zig");
const Laps = @import("../Laps.zig");

volume: CloudVolume,
/// The cluster's spheres in the volume's frame, cloud units: xyz the centre, w the
/// radius.
spheres: [][4]f32,
/// Whether the cloud is a function of its spheres and `scales` alone, which a march
/// can then read with no voxels (shaders/clouds/sphere_density.slang):
/// `Noise.remeasured`.
analytic: bool,
/// Where the billows are ErosionTables', the place the cloud reads them from, in
/// recipe units from a point of its own.
erosion: ?[3]f32,
/// With `analytic`, the scales of the billows that displace the spheres, coarsest
/// first.
scales: [pass_count]Billow,
scale_count: u32,
/// With `analytic`, per sphere the least and the most the coarsest scale moves its
/// surface, which that scale's shift is held to there: a small sphere sees little of
/// the scale's noise, and a march settles more of its steps by the sphere alone.
bands: [][2]f32,

/// A scale of the billows as `Noise.remeasured` reads it, lengths in recipe units: how
/// far it moves the surface at most, the billows' size, the noise's values that stretch
/// to 0 and 1 and its mean after that, and its seed.
pub const Billow = struct { amplitude: f32, element_size: f32, low: f32, high: f32, mean: f32, seed: u32 };

/// The config's name for a slot that holds one.
pub const stem = "procedural";
/// Bumped whenever a seed's cloud changes, as ProbeCache keys its bakes by it.
pub const recipe_version = 1;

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
/// What a scale's seed is past the one before's.
pub const scale_seed_step = 31;
/// The deviation of the Gaussian that rounds the creases between the spheres before
/// the first pass.
pub const presmooth = 0.07;
/// The Gaussian's taps reach this many deviations, as scipy's.
const gaussian_reach = 4;
/// The length over which the union of `UnionField` blends its spheres' distances: it fills
/// a right-angled crease as far as the Gaussian of deviation `presmooth` does, the
/// standard normal's quantile of the root of a half over the logarithm of 2.
const crease_blend = presmooth * 0.5449521 / @log(2.0);
/// The passes' displacements at most, summed.
pub const reach_max = amplitude * (1 - amplitude_falloff * amplitude_falloff * amplitude_falloff) / (1 - amplitude_falloff);
/// With the voxels past the surface that the gradient and the majorants read.
pub const margin = reach_max + 4 * voxel;
/// CloudVolume's distances take the cloud as where the density exceeds this
/// (python/clouds/convert_vdb.py's --surface-density).
pub const surface_density = 0.1;
/// Squared distance from a voxel with no member of the set on its line.
const far = 1e20;
const band_count = 64;

const log = std.log.scoped(.procedural_cloud);

/// How the billows displace the surface.
pub const Noise = enum(u32) {
    /// Three passes over the voxels, each along the normal of the surface the one
    /// before left, measured anew: the method's authors'.
    passes,
    /// All three scales read at the point of the spheres' union nearest a point and
    /// summed along the union's normal there. Where the nearest sphere changes, the
    /// nearest point jumps, and the surface is cut flat.
    surface,
    /// All three scales read at the point itself and summed, moving the union's
    /// surface as far as they say there.
    point,
    /// The passes as a point can follow them, a sphere at a time, the noise from
    /// BillowTables, which a march can afford to read at every step: each scale read at
    /// the point nearest on the surface the scale before left and pushed along that
    /// surface's normal, both to the first order, from the scale's slope there. The
    /// cloud is the union of the spheres so displaced.
    remeasured,
    /// `remeasured`, the coarsest one, two or all three of its scales as spheres that
    /// cover the cluster's surface and not as noise: a march settles a sphere with no
    /// read of the tables.
    spheres_1,
    spheres_2,
    spheres_3,
    /// As games' clouds erode a shape by a noise texture: every scale's shift summed
    /// ahead of time into ErosionTables' two, read at the point itself and taken from
    /// the distance to the spheres' union. A march reads the billows with two fetches.
    eroded,

    /// How many of the billows' scales, coarsest first, are spheres.
    pub fn sphereScales(noise: Noise) u32 {
        return switch (noise) {
            .passes, .surface, .point, .remeasured, .eroded => 0,
            .spheres_1 => 1,
            .spheres_2 => 2,
            .spheres_3 => 3,
        };
    }

    /// Whether the cloud is a function of its spheres and its scales alone.
    pub fn analytic(noise: Noise) bool {
        return noise == .remeasured or noise == .eroded or noise.sphereScales() > 0;
    }
};

pub fn generate(gpa: Allocator, io: Io, seed: u32, billowy: bool, noise: Noise, gap: f32, tables: *const BillowTables, erosion_tables: *const ErosionTables) (Allocator.Error || Io.Cancelable)!ProceduralCloud {
    var laps: Laps = .start(io);
    const sphere_scales: u32 = if (billowy) noise.sphereScales() else 0;
    const cluster: Cluster = try .init(gpa, seed, sphere_scales, gap);
    const spheres = cluster.spheres;
    errdefer gpa.free(spheres);
    laps.end("spheres");

    const size = cluster.size;
    const low = cluster.origin;
    const grid: Grid = .{ .size = size, .origin = low };
    const count = grid.count();

    const mask = try gpa.alloc(bool, count);
    defer gpa.free(mask);
    // The signed distance, and what each step works in beside it.
    const field = try gpa.alloc(f32, count);
    defer gpa.free(field);
    const work = try gpa.alloc(f32, count);
    defer gpa.free(work);
    var scratch: Scratch = try .init(gpa, @max(size[0], size[1], size[2]));
    defer scratch.deinit(gpa);
    var noise_values: std.ArrayList(f32) = .empty;
    defer noise_values.deinit(gpa);

    const image = try CloudVolume.allocImage(gpa, size, voxel * unit, .{ low[0] * unit, low[1] * unit, low[2] * unit });
    errdefer gpa.free(image.file);
    var pass: Pass = .{ .grid = grid, .mask = mask, .field = field, .noise = work, .density = image.density, .seed = seed, .amplitude = if (billowy) amplitude else 0, .element_size = element_size };
    var calibrated: [pass_count]Billow = undefined;
    var calibrated_count: u32 = 0;
    const bands = try gpa.alloc([2]f32, spheres.len);
    errdefer gpa.free(bands);
    @memset(bands, .{ 0, 0 });
    laps.end("allocate");
    const erosion: ?[3]f32 = if (billowy and noise == .eroded) ErosionTables.offset(seed) else null;
    if (erosion) |offset| {
        @memset(bands, .{ -ErosionTables.reach, ErosionTables.reach });
        try forBands(io, size[2], &Eroded{ .grid = grid, .spheres = spheres, .tables = erosion_tables, .offset = offset, .distance = field, .density = image.density }, Eroded.write);
        laps.end("write");
    } else if (noise.analytic()) {
        // Without the billows, the spheres' union as it is.
        if (billowy) calibrated_count = pass_count - sphere_scales;
        pass.tables = tables;
        // The scales the spheres stand for are not the noise's to add.
        for (0..sphere_scales) |_| pass.finer();
        var scales: [pass_count]Pass = undefined;
        // No band holds the first scale while it is calibrated.
        const unbanded = try gpa.alloc([2]f32, spheres.len);
        defer gpa.free(unbanded);
        @memset(unbanded, .{ -std.math.floatMax(f32), std.math.floatMax(f32) });
        var cascade: Cascade = .{ .grid = grid, .spheres = spheres, .bands = unbanded, .scales = &.{}, .next = &pass, .distance = field, .noise = work, .density = image.density };
        for (scales[0..calibrated_count], calibrated[0..calibrated_count], 0..) |*scale, *billow, index| {
            cascade.scales = scales[0..index];
            pass.amplitude *= reach_gains[index];
            try forBands(io, size[2], &cascade, Cascade.measure);
            laps.end("measure");
            try pass.calibrate(gpa, &noise_values);
            laps.end("calibrate");
            scale.* = pass;
            if (index == 0) {
                for (bands, spheres) |*band, sphere| band.* = pass.band(sphere);
                cascade.bands = bands;
                laps.end("bands");
            }
            billow.* = .{ .amplitude = pass.amplitude, .element_size = pass.element_size, .low = pass.noise_low, .high = pass.noise_high, .mean = pass.noise_mean, .seed = pass.seed };
            pass.amplitude /= reach_gains[index];
            pass.finer();
        }
        cascade.scales = scales[0..calibrated_count];
        try forBands(io, size[2], &cascade, Cascade.write);
        laps.end("write");
    } else if (billowy and noise != .passes) {
        const shifts = try gpa.alloc(f32, count);
        defer gpa.free(shifts);
        @memset(shifts, 0);
        try forBands(io, size[2], &UnionField{ .grid = grid, .spheres = spheres, .field = field }, UnionField.fill);
        laps.end("distance");
        // Every scale's noise wherever their sum may move the surface.
        pass.reach = reach_max;
        pass.projected = noise == .surface;
        for (0..pass_count) |_| {
            try forBands(io, size[2], &pass, Pass.measure);
            laps.end("measure");
            try pass.calibrate(gpa, &noise_values);
            laps.end("calibrate");
            for (shifts, work) |*sum, value| sum.* += pass.shift(value);
            pass.finer();
            laps.end("displace");
        }
        for (image.density, field, shifts) |*density, distance, shift| density.* = @floatCast(std.math.clamp(0.5 - (distance - shift) / voxel, 0, 1));
        laps.end("write");
    } else {
        grid.rasterize(spheres, field);
        laps.end("rasterize");
        var kernel: [2 * gaussian_radius + 1]f32 = undefined;
        var kernel_sum: f32 = 0;
        for (&kernel, 0..) |*weight, tap| {
            const x = (@as(f32, @floatFromInt(tap)) - gaussian_radius) * voxel / presmooth;
            weight.* = @exp(-0.5 * x * x);
            kernel_sum += weight.*;
        }
        for (&kernel) |*weight| weight.* /= kernel_sum;
        for (0..3) |axis| try grid.forLines(io, field, axis, &scratch, Gaussian{ .kernel = &kernel });
        for (mask, field) |*inside, smoothed| inside.* = smoothed > 0.5;
        laps.end("presmooth");
        // Without the billows, one pass of no amplitude writes the density.
        const passes: usize = if (billowy) pass_count else 1;
        for (0..passes) |index| {
            try grid.signedDistance(io, mask, field, work, &scratch);
            laps.end("distance");
            pass.reach = pass.amplitude;
            try forBands(io, size[2], &pass, Pass.measure);
            laps.end("measure");
            try pass.calibrate(gpa, &noise_values);
            laps.end("calibrate");
            pass.last = index == passes - 1;
            try forBands(io, size[2], &pass, Pass.displace);
            pass.finer();
            laps.end("displace");
        }
    }

    majorants(size, image.density, image.cells, image.majorant);
    laps.end("majorants");
    // The distances inside the cloud on the coarser grid, by the same transform.
    const coarse: Grid = .{ .size = image.distance_size, .origin = low };
    const coarse_distance = work[0..coarse.count()];
    for (0..coarse.size[2]) |z| for (0..coarse.size[1]) |y| for (0..coarse.size[0]) |x| {
        var sum: f32 = 0;
        for (0..CloudVolume.distance_downsample) |dz| for (0..CloudVolume.distance_downsample) |dy| for (0..CloudVolume.distance_downsample) |dx| {
            const at = [3]usize{ CloudVolume.distance_downsample * x + dx, CloudVolume.distance_downsample * y + dy, CloudVolume.distance_downsample * z + dz };
            if (at[0] < size[0] and at[1] < size[1] and at[2] < size[2]) sum += image.density[at[0] + size[0] * (at[1] + size[1] * at[2])];
        };
        const cell_voxels = CloudVolume.distance_downsample * CloudVolume.distance_downsample * CloudVolume.distance_downsample;
        coarse_distance[x + coarse.size[0] * (y + coarse.size[1] * z)] = if (sum / cell_voxels > surface_density) far else 0;
    };
    for (0..3) |axis| try coarse.forLines(io, coarse_distance, axis, &scratch, Envelope{});
    for (image.distance, coarse_distance) |*distance, squared| distance.* = @floatCast(@sqrt(squared) * CloudVolume.distance_downsample * voxel * unit);
    laps.end("coarse distance");

    for (spheres) |*sphere| {
        for (sphere) |*value| value.* *= unit;
    }
    var text: [Laps.text_len]u8 = undefined;
    log.info("seed {d}, {s}: {d} spheres, {d} x {d} x {d} voxels: {s}", .{
        seed, if (billowy) @tagName(noise) else "no billows", spheres.len, size[0], size[1], size[2], laps.write(&text),
    });
    return .{
        .volume = CloudVolume.parse(image.file) catch unreachable,
        .spheres = spheres,
        .analytic = noise.analytic(),
        .erosion = erosion,
        .scales = calibrated,
        .scale_count = calibrated_count,
        .bands = bands,
    };
}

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
    pub fn init(gpa: Allocator, seed: u32, sphere_scales: u32, gap: f32) Allocator.Error!Cluster {
        var spheres = try growCluster(gpa, seed, sphere_scales);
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

pub fn deinit(cloud: *ProceduralCloud, gpa: Allocator) void {
    cloud.volume.deinit(gpa);
    gpa.free(cloud.bands);
    gpa.free(cloud.spheres);
    cloud.* = undefined;
}

pub const gaussian_radius: comptime_int = @intFromFloat(gaussian_reach * presmooth / voxel + 0.5);

/// Value `fraction` of the way through `sorted`, between its neighbours as numpy's.
pub fn percentile(sorted: []const f32, fraction: f32) f32 {
    const at = fraction * @as(f32, @floatFromInt(sorted.len - 1));
    const below: usize = @intFromFloat(at);
    const above = @min(below + 1, sorted.len - 1);
    return std.math.lerp(sorted[below], sorted[above], at - @as(f32, @floatFromInt(below)));
}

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
fn growCluster(gpa: Allocator, seed: u32, sphere_scales: u32) Allocator.Error![][4]f32 {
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

    var size: f32 = element_size;
    for (0..sphere_scales) |_| {
        try grower.cover(gpa, size);
        size *= size_falloff;
    }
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

    /// The share of a plane that discs dropped at random, none on another, cover when
    /// no more fit (Feder 1980).
    const jamming_coverage = 0.5471;

    /// A scale of the billows as spheres: puffs `size` across over the surface of the
    /// spheres so far, each `attachment` out of its parent as the cluster's own are,
    /// and none more than half its parent across. A parent too small for a puff of
    /// this scale is the next scale's to cover.
    fn cover(grower: *Grower, gpa: Allocator, size: f32) Allocator.Error!void {
        // Centres dropped at random until none fits, no nearer than this share of
        // their puffs' widths, are a width apart over the surface.
        const apart = @sqrt(4 * jamming_coverage / std.math.pi);
        const parents = grower.spheres.items.len;
        var puffs: std.ArrayList([4]f32) = .empty;
        defer puffs.deinit(gpa);
        for (grower.spheres.items, 0..) |parent, parent_index| {
            const radius = @min(0.5 * size, 0.5 * parent[3]);
            if (radius < 0.5 * size_falloff * size) continue;
            // Points of the parent's surface half the least spacing apart.
            const spacing = 2 * radius * apart;
            const count: usize = @intFromFloat(@ceil(16 * std.math.pi * parent[3] * parent[3] / (spacing * spacing)));
            for (0..count) |index| {
                const direction = fibonacciDirection(index, count);
                var point: [3]f32 = undefined;
                var puff: [4]f32 = .{ 0, 0, 0, radius };
                for (&point, puff[0..3], parent[0..3], direction) |*p, *c, origin, d| {
                    p.* = origin + parent[3] * d;
                    c.* = origin + attachment * parent[3] * d;
                }
                const exposed = for (grower.spheres.items, 0..) |other, other_index| {
                    if (other_index != parent_index and distanceSquared(point, other[0..3].*) < other[3] * other[3]) break false;
                } else true;
                if (exposed) try puffs.append(gpa, puff);
            }
        }
        grower.random.shuffle([4]f32, puffs.items);
        for (puffs.items) |puff| {
            const fits = for (grower.spheres.items[parents..]) |placed| {
                const least = apart * (puff[3] + placed[3]);
                if (distanceSquared(puff[0..3].*, placed[0..3].*) < least * least) break false;
            } else true;
            if (fits) try grower.spheres.append(gpa, puff);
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

/// Runs `run(context, first, end)` over bands of [0, count) at once.
fn forBands(io: Io, count: u32, context: anytype, comptime run: anytype) Io.Cancelable!void {
    var group: Io.Group = .init;
    const band = std.math.divCeil(u32, count, band_count) catch unreachable;
    var first: u32 = 0;
    while (first < count) : (first += band) group.async(io, run, .{ context, first, @min(first + band, count) });
    try group.await(io);
}

/// What a band's lines work in.
const Scratch = struct {
    values: []f32,
    hull: []u32,
    line_len: usize,

    const values_per_line = 3;

    fn init(gpa: Allocator, line_len: usize) Allocator.Error!Scratch {
        const values = try gpa.alloc(f32, band_count * values_per_line * (line_len + 1));
        errdefer gpa.free(values);
        return .{ .values = values, .hull = try gpa.alloc(u32, band_count * line_len), .line_len = line_len };
    }

    fn deinit(scratch: *Scratch, gpa: Allocator) void {
        gpa.free(scratch.hull);
        gpa.free(scratch.values);
    }
};

/// A line smoothed by `kernel`, zero past its ends.
const Gaussian = struct {
    kernel: []const f32,

    fn apply(op: Gaussian, line: []const f32, out: []f32, bounds: []f32, hull: []u32) void {
        _ = bounds;
        _ = hull;
        const radius = op.kernel.len / 2;
        for (out, 0..) |*value, i| {
            var sum: f32 = 0;
            const first = i -| radius;
            const end = @min(i + radius + 1, line.len);
            for (line[first..end], op.kernel[first + radius - i ..][0 .. end - first]) |sample, weight| sum += sample * weight;
            value.* = sum;
        }
    }
};

/// out[i] = min over j of (i - j)^2 + line[j], by the lower envelope of the parabolas
/// (Felzenszwalb and Huttenlocher 2012): a pass of the squared Euclidean distance
/// transform.
const Envelope = struct {
    fn apply(op: Envelope, line: []const f32, out: []f32, bounds: []f32, hull: []u32) void {
        _ = op;
        var last: usize = 0;
        hull[0] = 0;
        bounds[0] = -std.math.floatMax(f32);
        bounds[1] = std.math.floatMax(f32);
        for (1..line.len) |q| {
            const fq: f32 = @floatFromInt(q);
            while (true) {
                const v: f32 = @floatFromInt(hull[last]);
                const crossing = ((line[q] + fq * fq) - (line[hull[last]] + v * v)) / (2 * fq - 2 * v);
                if (crossing > bounds[last]) {
                    last += 1;
                    hull[last] = @intCast(q);
                    bounds[last] = crossing;
                    bounds[last + 1] = std.math.floatMax(f32);
                    break;
                }
                last -= 1;
            }
        }
        var k: usize = 0;
        for (out, 0..) |*value, q| {
            const fq: f32 = @floatFromInt(q);
            while (bounds[k + 1] < fq) k += 1;
            const offset = fq - @as(f32, @floatFromInt(hull[k]));
            value.* = offset * offset + line[hull[k]];
        }
    }
};

const Grid = struct {
    size: [3]u32,
    /// Where voxel (0, 0, 0) starts.
    origin: [3]f32,

    fn count(grid: Grid) usize {
        return @as(usize, grid.size[0]) * grid.size[1] * grid.size[2];
    }

    fn centre(grid: Grid, x: usize, y: usize, z: usize) [3]f32 {
        return .{
            grid.origin[0] + (@as(f32, @floatFromInt(x)) + 0.5) * voxel,
            grid.origin[1] + (@as(f32, @floatFromInt(y)) + 0.5) * voxel,
            grid.origin[2] + (@as(f32, @floatFromInt(z)) + 0.5) * voxel,
        };
    }

    /// One where a voxel's centre lies in a sphere, zero elsewhere.
    fn rasterize(grid: Grid, spheres: []const [4]f32, values: []f32) void {
        @memset(values, 0);
        for (spheres) |sphere| {
            var first: [3]usize = undefined;
            var end: [3]usize = undefined;
            for (&first, &end, sphere[0..3], grid.origin, grid.size) |*f, *e, c, o, n| {
                f.* = @intFromFloat(@max((c - sphere[3] - o) / voxel - 1, 0));
                e.* = @min(@as(usize, @intFromFloat((c + sphere[3] - o) / voxel + 2)), n);
            }
            for (first[2]..end[2]) |z| for (first[1]..end[1]) |y| for (first[0]..end[0]) |x| {
                if (distanceSquared(grid.centre(x, y, z), sphere[0..3].*) < sphere[3] * sphere[3])
                    values[x + grid.size[0] * (y + grid.size[1] * z)] = 1;
            };
        }
    }

    /// Replaces every line of `values` along `axis` by `op` of it.
    fn forLines(grid: Grid, io: Io, values: []f32, axis: usize, scratch: *Scratch, op: anytype) Io.Cancelable!void {
        const Task = struct {
            fn run(context: struct { grid: Grid, values: []f32, axis: usize, scratch: *Scratch, op: @TypeOf(op), band: u32 }, first: u32, end: u32) void {
                const size = context.grid.size;
                const strides = [3]usize{ 1, size[0], @as(usize, size[0]) * size[1] };
                // Bands of the outer of the other two axes.
                const outer: usize = if (context.axis == 2) 1 else 2;
                const inner: usize = 3 - context.axis - outer;
                const n = size[context.axis];
                const band_index = first / context.band;
                const own = context.scratch.values[band_index * Scratch.values_per_line * (context.scratch.line_len + 1) ..];
                const line = own[0..n];
                const out = own[n..][0..n];
                const bounds = own[2 * n ..][0 .. n + 1];
                const hull = context.scratch.hull[band_index * context.scratch.line_len ..][0..n];
                for (first..end) |o| for (0..size[inner]) |i| {
                    const start = o * strides[outer] + i * strides[inner];
                    for (line, 0..) |*value, k| value.* = context.values[start + k * strides[context.axis]];
                    context.op.apply(line, out, bounds, hull);
                    for (out, 0..) |value, k| context.values[start + k * strides[context.axis]] = value;
                };
            }
        };
        const outer: usize = if (axis == 2) 1 else 2;
        const band = std.math.divCeil(u32, grid.size[outer], band_count) catch unreachable;
        var group: Io.Group = .init;
        var first: u32 = 0;
        while (first < grid.size[outer]) : (first += band) {
            group.async(io, Task.run, .{ .{ .grid = grid, .values = values, .axis = axis, .scratch = scratch, .op = op, .band = band }, first, @min(first + band, grid.size[outer]) });
        }
        try group.await(io);
    }

    /// `distance`: from each voxel's centre to the nearest centre across the surface of
    /// `mask`, negative inside, as scipy's distance transforms of a mask and of its
    /// complement give it. `work` is overwritten.
    fn signedDistance(grid: Grid, io: Io, mask: []const bool, distance: []f32, work: []f32, scratch: *Scratch) Io.Cancelable!void {
        for (mask, distance, work) |inside, *to_inside, *to_outside| {
            to_inside.* = if (inside) 0 else far;
            to_outside.* = if (inside) far else 0;
        }
        for (0..3) |axis| {
            try grid.forLines(io, distance, axis, scratch, Envelope{});
            try grid.forLines(io, work, axis, scratch, Envelope{});
        }
        for (distance, work) |*signed, to_outside| signed.* = (@sqrt(signed.*) - @sqrt(to_outside)) * voxel;
    }
};

/// `noise`'s value at the voxels no pass displaces.
const not_in_band = -1;

/// A surface as a point sees it: its distance, negative inside, and its normal at the
/// point of it nearest.
const Surface = struct {
    distance: f32,
    normal: [3]f32,

    /// That nearest point, for the point `from`.
    fn foot(surface: Surface, from: [3]f32) [3]f32 {
        var result = from;
        for (&result, surface.normal) |*p, n| p.* -= surface.distance * n;
        return result;
    }
};

/// The union of `spheres` from `point`, its creases rounded over `crease_blend`: the
/// spheres' own distances under a smooth minimum. Inside, that is the depth in the
/// sphere deepest about the point, not below the union's surface.
fn unionSurface(spheres: []const [4]f32, point: [3]f32) Surface {
    var least = std.math.floatMax(f32);
    for (spheres) |sphere| least = @min(least, @sqrt(distanceSquared(point, sphere[0..3].*)) - sphere[3]);
    // Past the noise's reach only the side matters.
    const blend: f32 = if (@abs(least) > margin) std.math.floatMin(f32) else crease_blend;
    var sum: f32 = 0;
    var normal: [3]f32 = @splat(0);
    for (spheres) |sphere| {
        const length = @sqrt(distanceSquared(point, sphere[0..3].*));
        const weight = @exp(-(length - sphere[3] - least) / blend);
        sum += weight;
        for (&normal, point, sphere[0..3]) |*n, at, centre| n.* += weight * (at - centre) / @max(length, std.math.floatMin(f32));
    }
    const length = @sqrt(distanceSquared(normal, @splat(0)));
    for (&normal) |*n| n.* /= @max(length, std.math.floatMin(f32));
    return .{ .distance = least - blend * @log(sum), .normal = normal };
}

const UnionField = struct {
    grid: Grid,
    spheres: []const [4]f32,
    field: []f32,

    fn fill(context: *const UnionField, first: u32, end: u32) void {
        const size = context.grid.size;
        for (first..end) |z| for (0..size[1]) |y| for (0..size[0]) |x| {
            context.field[x + size[0] * (y + @as(usize, size[1]) * z)] = unionSurface(context.spheres, context.grid.centre(x, y, z)).distance;
        };
    }
};

/// `Noise.eroded` over the voxels.
const Eroded = struct {
    grid: Grid,
    spheres: []const [4]f32,
    tables: *const ErosionTables,
    offset: [3]f32,
    /// The distance to the spheres' union, where a sphere comes within the tables'
    /// reach.
    distance: []f32,
    density: []f16,

    fn write(context: *const Eroded, first: u32, end: u32) void {
        const grid = context.grid;
        const strides = [2]usize{ grid.size[0], @as(usize, grid.size[0]) * grid.size[1] };
        @memset(context.distance[first * strides[1] .. end * strides[1]], std.math.floatMax(f32));
        // Past the reach and the surface's fall only the side matters.
        const bound = ErosionTables.reach + 0.5 * voxel;
        for (context.spheres) |sphere| {
            var low: [3]usize = undefined;
            var high: [3]usize = undefined;
            for (&low, &high, sphere[0..3], grid.origin, grid.size) |*l, *h, c, o, n| {
                l.* = @intFromFloat(@max((c - sphere[3] - bound - o) / voxel - 1, 0));
                h.* = @min(@as(usize, @intFromFloat(@max((c + sphere[3] + bound - o) / voxel + 2, 0))), n);
            }
            // The band's slices of the sphere's box, where it has any.
            low[2] = @max(low[2], first);
            high[2] = @max(@min(high[2], end), low[2]);
            for (low[2]..high[2]) |z| for (low[1]..high[1]) |y| for (low[0]..high[0]) |x| {
                const distance = &context.distance[x + strides[0] * y + strides[1] * z];
                distance.* = @min(distance.*, @sqrt(distanceSquared(grid.centre(x, y, z), sphere[0..3].*)) - sphere[3]);
            };
        }
        for (first..end) |z| for (0..grid.size[1]) |y| for (0..grid.size[0]) |x| {
            const index = x + strides[0] * y + strides[1] * z;
            const distance = context.distance[index];
            if (@abs(distance) > bound) {
                context.density[index] = if (distance < 0) 1 else 0;
                continue;
            }
            var point = grid.centre(x, y, z);
            for (&point, context.offset) |*p, shifted| p.* += shifted;
            context.density[index] = @floatCast(std.math.clamp(0.5 - (distance - context.tables.shift(point)) / voxel, 0, 1));
        };
    }
};

/// What `Noise.remeasured` multiplies each scale's amplitude by. A point reads the
/// distance to the surface the scales before left as longer than it is, so a scale
/// reaches less far than the passes' does: with these each adds the surface area the
/// passes' adds.
const reach_gains = [pass_count]f32{ 1, 1.17, 1.55 };

/// `Noise.remeasured` over the voxels.
const Cascade = struct {
    grid: Grid,
    spheres: []const [4]f32,
    /// Per sphere, what the coarsest scale's shift is held between.
    bands: []const [2]f32,
    /// The calibrated scales, coarsest first, that displace the union.
    scales: []const Pass,
    /// The scale `measure` reads the noise of.
    next: *const Pass,
    distance: []f32,
    noise: []f32,
    density: []f16,

    /// What `point` reads of the surface `scales` leave: its distance, and a point of
    /// that surface near it, the nearest to the first order.
    const Reading = struct { distance: f32, foot: [3]f32 };

    /// The union of the spheres' own surfaces, each displaced apart, so that nothing
    /// depends on which sphere is nearest. A scale pushes the surface so far along its
    /// normal by its shift there. Its slope across the surface says where the pushed
    /// surface comes nearest `point`, were it a plane of that slope, and tilts the
    /// normal for the next scale. The distance is to a point the surface does hold,
    /// there or straight under `point`, whichever is nearer: never less than the
    /// surface's own, so that no scale reaches past its amplitude of the one before.
    fn read(cascade: *const Cascade, point: [3]f32) Reading {
        var nearest: Reading = .{ .distance = std.math.floatMax(f32), .foot = point };
        for (cascade.spheres, cascade.bands) |sphere, band| {
            const length = @sqrt(distanceSquared(point, sphere[0..3].*));
            var surface: Surface = .{ .distance = length - sphere[3], .normal = undefined };
            // Past the noise's reach of this sphere only the side matters.
            if (surface.distance > margin and nearest.distance < margin) continue;
            for (&surface.normal, point, sphere[0..3]) |*n, at, centre| n.* = (at - centre) / @max(length, std.math.floatMin(f32));
            var foot = surface.foot(point);
            if (surface.distance < -margin) return .{ .distance = surface.distance, .foot = foot };
            if (surface.distance <= margin) {
                for (cascade.scales, 0..) |*scale, index| {
                    // The sphere's band holds the coarsest scale alone.
                    const held: [2]f32 = if (index == 0) band else .{ -std.math.floatMax(f32), std.math.floatMax(f32) };
                    // From the foot to the point is the surface's normal there, as the
                    // foot is the surface's nearest; on the surface, the normal the
                    // scale before left.
                    var out: [3]f32 = undefined;
                    for (&out, point, foot, surface.normal) |*o, at, under, n| o.* = std.math.copysign(@as(f32, 1), surface.distance) * (at - under) + std.math.floatEps(f32) * n;
                    const out_length = @sqrt(distanceSquared(out, @splat(0)));
                    for (&out) |*o| o.* /= out_length;
                    const sloped = scale.shiftSlopeAt(foot, held);
                    const shift = sloped[3];
                    var slope = sloped[0..3].*;
                    var along: f32 = 0;
                    for (slope, out) |component, n| along += component * n;
                    for (&slope, out) |*component, n| component.* -= along * n;
                    // Over the pushed surface, along the normal.
                    const height = surface.distance - shift;
                    const tilt_squared = 1 + distanceSquared(slope, @splat(0));
                    var across = foot;
                    for (&across, slope) |*at, component| at.* += height * component / tilt_squared;
                    const shift_across = scale.shiftSlopeAt(across, held)[3];
                    var under = foot;
                    for (&under, &across, out) |*below, *beside, n| {
                        below.* += shift * n;
                        beside.* += shift_across * n;
                    }
                    foot = if (distanceSquared(point, across) < distanceSquared(point, under)) across else under;
                    surface.distance = std.math.copysign(@sqrt(distanceSquared(point, foot)), height);
                    for (&surface.normal, out, slope) |*n, o, component| n.* = (o - component) / @sqrt(tilt_squared);
                }
            }
            if (surface.distance < nearest.distance) nearest = .{ .distance = surface.distance, .foot = foot };
        }
        return nearest;
    }

    /// The distance to the surface `scales` leave and, within `next`'s amplitude of
    /// it, `next`'s noise for it, in the slices `first` to `end`.
    fn measure(cascade: *const Cascade, first: u32, end: u32) void {
        const size = cascade.grid.size;
        for (first..end) |z| for (0..size[1]) |y| for (0..size[0]) |x| {
            const index = x + size[0] * (y + @as(usize, size[1]) * z);
            const reading = cascade.read(cascade.grid.centre(x, y, z));
            cascade.distance[index] = reading.distance;
            cascade.noise[index] = if (@abs(reading.distance) < cascade.next.amplitude + 1.5 * voxel)
                cascade.next.noiseAt(reading.foot)
            else
                not_in_band;
        };
    }

    /// The density, the surface's cut through a voxel as its coverage.
    fn write(cascade: *const Cascade, first: u32, end: u32) void {
        const size = cascade.grid.size;
        for (first..end) |z| for (0..size[1]) |y| for (0..size[0]) |x| {
            const distance = cascade.read(cascade.grid.centre(x, y, z)).distance;
            cascade.density[x + size[0] * (y + @as(usize, size[1]) * z)] = @floatCast(std.math.clamp(0.5 - distance / voxel, 0, 1));
        };
    }
};

/// A scale of the billows over the voxels within `reach` of the surface.
const Pass = struct {
    grid: Grid,
    mask: []bool,
    /// The signed distance.
    field: []const f32,
    noise: []f32,
    density: []f16,
    seed: u32,
    amplitude: f32,
    element_size: f32,
    reach: f32 = 0,
    /// Where the noise is read from BillowTables and not computed.
    tables: ?*const BillowTables = null,
    /// Whether a voxel reads the noise at the surface's point nearest it, or where it
    /// is.
    projected: bool = true,
    /// The noise's 2nd and 98th percentiles over the band, which stretch to 0 and 1,
    /// and its mean over the surface after that.
    noise_low: f32 = 0,
    noise_high: f32 = 1,
    noise_mean: f32 = 0,
    /// The last pass writes the density.
    last: bool = false,

    /// The noise for each voxel of the band, in the slices `first` to `end`.
    fn measure(pass: *const Pass, first: u32, end: u32) void {
        const size = pass.grid.size;
        const strides = [3]usize{ 1, size[0], @as(usize, size[0]) * size[1] };
        for (first..end) |z| for (0..size[1]) |y| for (0..size[0]) |x| {
            const index = x + strides[1] * y + strides[2] * z;
            const distance = pass.field[index];
            if (!(@abs(distance) < pass.reach + 1.5 * voxel)) {
                pass.noise[index] = not_in_band;
                continue;
            }
            var point = pass.grid.centre(x, y, z);
            if (pass.projected) {
                // The band lies `margin` inside the grid, so every neighbour exists.
                var normal: [3]f32 = undefined;
                var length_squared: f32 = 0;
                for (&normal, strides) |*component, stride| {
                    component.* = pass.field[index + stride] - pass.field[index - stride];
                    length_squared += component.* * component.*;
                }
                const scale = distance / @max(@sqrt(length_squared), std.math.floatMin(f32));
                for (&point, normal) |*p, n| p.* -= scale * n;
            }
            pass.noise[index] = pass.noiseAt(point);
        };
    }

    fn normalized(pass: *const Pass, value: f32) f32 {
        return std.math.clamp((value - pass.noise_low) / (pass.noise_high - pass.noise_low), 0, 1);
    }

    /// Sets the stretch and the mean from the noise `measure` left.
    fn calibrate(pass: *Pass, gpa: Allocator, sorted: *std.ArrayList(f32)) Allocator.Error!void {
        sorted.clearRetainingCapacity();
        for (pass.noise) |value| {
            if (value != not_in_band) try sorted.append(gpa, value);
        }
        std.mem.sortUnstable(f32, sorted.items, {}, std.sort.asc(f32));
        pass.noise_low = percentile(sorted.items, 0.02);
        pass.noise_high = percentile(sorted.items, 0.98);
        var surface_sum: f64 = 0;
        var surface_count: u64 = 0;
        for (pass.noise, pass.field) |value, distance| {
            if (value == not_in_band or !(@abs(distance) < 1.5 * voxel)) continue;
            surface_sum += pass.normalized(value);
            surface_count += 1;
        }
        pass.noise_mean = @floatCast(surface_sum / @as(f64, @floatFromInt(surface_count)));
    }

    /// The scale's noise at `point`: computed, or with `tables` read from them.
    fn noiseAt(pass: *const Pass, point: [3]f32) f32 {
        return if (pass.tables) |tables| tables.billows(point, pass.element_size, pass.seed)[3] else billows(point, pass.element_size, pass.seed, null);
    }

    /// How far out the scale moves the surface at `point`, in the last, and that
    /// shift's slope there, from the tables: held between `held`'s two.
    fn shiftSlopeAt(pass: *const Pass, point: [3]f32, held: [2]f32) [4]f32 {
        const noise = pass.tables.?.billows(point, pass.element_size, pass.seed);
        const stretch = 1 / (pass.noise_high - pass.noise_low);
        const stretched = (noise[3] - pass.noise_low) * stretch;
        const moved = 2 * pass.amplitude * (std.math.clamp(stretched, 0, 1) - pass.noise_mean);
        const low = @max(held[0], -pass.amplitude);
        const high = @min(held[1], pass.amplitude);
        // The stretch's ends and the shift's own hold it where they clamp it.
        const steepness: f32 = if (stretched > 0 and stretched < 1 and moved > low and moved < high) 2 * pass.amplitude * stretch else 0;
        return .{ steepness * noise[0], steepness * noise[1], steepness * noise[2], std.math.clamp(moved, low, high) };
    }

    /// The least and the most the scale moves `sphere`'s surface, over points of it no
    /// farther apart than a quarter of its finest octave's period.
    fn band(pass: *const Pass, sphere: [4]f32) [2]f32 {
        const spacing = pass.element_size / (4 << (BillowTables.octave_count - 1));
        const count: usize = @intFromFloat(@ceil(4 * std.math.pi * sphere[3] * sphere[3] / (spacing * spacing)));
        var result = [2]f32{ std.math.floatMax(f32), -std.math.floatMax(f32) };
        for (0..count) |index| {
            var point = fibonacciDirection(index, count);
            for (&point, sphere[0..3]) |*p, centre| p.* = centre + sphere[3] * p.*;
            const moved = pass.shiftSlopeAt(point, .{ -std.math.floatMax(f32), std.math.floatMax(f32) })[3];
            result = .{ @min(result[0], moved), @max(result[1], moved) };
        }
        return result;
    }

    /// How far out the noise `value` moves the surface: as far in as out over it all.
    fn shift(pass: *const Pass, value: f32) f32 {
        if (value == not_in_band) return 0;
        return std.math.clamp(2 * pass.amplitude * (pass.normalized(value) - pass.noise_mean), -pass.amplitude, pass.amplitude);
    }

    /// Moves the surface by the noise in the slices `first` to `end`.
    fn displace(pass: *const Pass, first: u32, end: u32) void {
        const slice = @as(usize, pass.grid.size[0]) * pass.grid.size[1];
        for (first * slice..end * slice) |index| {
            const distance = pass.field[index];
            const value = pass.noise[index];
            if (!pass.last) {
                if (value != not_in_band) pass.mask[index] = distance - pass.shift(value) < 0;
                continue;
            }
            // The transform measures between centres either side of the surface, which
            // lies half a voxel nearer; a surface through a voxel's centre covers half.
            const to_surface = distance - std.math.copysign(@as(f32, 0.5 * voxel), distance) - pass.shift(value);
            pass.density[index] = @floatCast(std.math.clamp(0.5 - to_surface / voxel, 0, 1));
        }
    }

    /// The next scale: a share of the amplitude and of the size, and another seed.
    fn finer(pass: *Pass) void {
        pass.amplitude *= amplitude_falloff;
        pass.element_size *= size_falloff;
        pass.seed +%= scale_seed_step;
    }
};

/// `majorant`'s cell: the most density in its voxels and those around them, which a
/// trilinear read anywhere in it stays below.
fn majorants(size: [3]u32, density: []const f16, cells: [3]u32, majorant: []f16) void {
    @memset(majorant, 0);
    const cell = CloudVolume.majorant_cell;
    for (0..size[2]) |z| for (0..size[1]) |y| for (0..size[0]) |x| {
        const value = density[x + size[0] * (y + size[1] * z)];
        if (value == 0) continue;
        var cz = (z -| 1) / cell;
        while (cz <= @min((z + 1) / cell, cells[2] - 1)) : (cz += 1) {
            var cy = (y -| 1) / cell;
            while (cy <= @min((y + 1) / cell, cells[1] - 1)) : (cy += 1) {
                var cx = (x -| 1) / cell;
                while (cx <= @min((x + 1) / cell, cells[0] - 1)) : (cx += 1) {
                    const bound = &majorant[cx + cells[0] * (cy + cells[1] * cz)];
                    bound.* = @max(bound.*, value);
                }
            }
        }
    };
}

/// Rounded puffs with sharp creases between them, after Houdini's cloud billowy noise:
/// folded gradient noise over three octaves, half blended with rounded cells. With
/// `period` the noise repeats every that many billows along each axis, the rounded
/// cells then as many to a period as the whole number nearest their frequency gives.
pub fn billows(point: [3]f32, size: f32, seed: u32, period: ?i32) f32 {
    const octave_count = BillowTables.octave_count;
    const octave_gain = BillowTables.octave_gain;
    const fold_gain = BillowTables.fold_gain;
    const cell_blend = BillowTables.cell_blend;
    const cell_frequency = BillowTables.cell_frequency;
    const cell_seed = BillowTables.cell_seed;
    const octave_seed = BillowTables.octave_seed;
    var sum: f32 = 0;
    var total: f32 = 0;
    var gain: f32 = 1;
    var frequency = 1 / size;
    var octave_period = period;
    for (0..octave_count) |octave| {
        const scaled = [3]f32{ point[0] * frequency, point[1] * frequency, point[2] * frequency };
        sum += gain * @min(1, @abs(gradientNoise(scaled, seed +% octave_seed * @as(u32, @intCast(octave)), octave_period)) * fold_gain);
        total += gain;
        gain *= octave_gain;
        frequency *= 2;
        if (octave_period) |*cells| cells.* *= 2;
    }
    const cell_period: ?i32 = if (period) |billows_in| @intFromFloat(@round(@as(f32, @floatFromInt(billows_in)) * cell_frequency)) else null;
    const cell_scale = if (cell_period) |cells_in| @as(f32, @floatFromInt(cells_in)) / (@as(f32, @floatFromInt(period.?)) * size) else cell_frequency / size;
    const cells = roundedCells(.{ point[0] * cell_scale, point[1] * cell_scale, point[2] * cell_scale }, seed +% cell_seed, cell_period);
    return std.math.lerp(sum / total, cells, cell_blend);
}

pub fn latticeHash(cell: [3]i32, seed: u32) u32 {
    const x: u32 = @bitCast(cell[0]);
    const y: u32 = @bitCast(cell[1]);
    const z: u32 = @bitCast(cell[2]);
    var h = x *% 374761393 +% y *% 668265263 +% z *% 2246822519 +% seed *% 3266489917;
    h = (h ^ (h >> 13)) *% 1274126177;
    return h ^ (h >> 16);
}

/// `cell` on a lattice that repeats every `period` cells, or as it is on one that does
/// not repeat.
fn latticeCell(cell: [3]i32, period: ?i32) [3]i32 {
    const cells = period orelse return cell;
    return .{ @mod(cell[0], cells), @mod(cell[1], cells), @mod(cell[2], cells) };
}

pub const gradients = [16][3]f32{
    .{ 1, 1, 0 }, .{ -1, 1, 0 }, .{ 1, -1, 0 }, .{ -1, -1, 0 },
    .{ 1, 0, 1 }, .{ -1, 0, 1 }, .{ 1, 0, -1 }, .{ -1, 0, -1 },
    .{ 0, 1, 1 }, .{ 0, -1, 1 }, .{ 0, 1, -1 }, .{ 0, -1, -1 },
    .{ 1, 1, 0 }, .{ -1, 1, 0 }, .{ 0, -1, 1 }, .{ 0, -1, -1 },
};

/// Perlin's improved noise, on the lattice `latticeCell` makes of `period`.
fn gradientNoise(point: [3]f32, seed: u32, period: ?i32) f32 {
    var cell: [3]i32 = undefined;
    var within: [3]f32 = undefined;
    var fade: [3]f32 = undefined;
    for (point, &cell, &within, &fade) |p, *c, *f, *u| {
        const floor = @floor(p);
        c.* = @intFromFloat(floor);
        f.* = p - floor;
        u.* = f.* * f.* * f.* * (f.* * (f.* * 6 - 15) + 10);
    }
    var sum: f32 = 0;
    for (0..8) |corner| {
        var weight: f32 = 1;
        var product: f32 = 0;
        var at: [3]i32 = undefined;
        for (0..3) |axis| {
            const up = corner >> @intCast(axis) & 1 != 0;
            at[axis] = cell[axis] + @intFromBool(up);
            weight *= if (up) fade[axis] else 1 - fade[axis];
        }
        const gradient = gradients[latticeHash(latticeCell(at, period), seed) & 15];
        for (0..3) |axis| product += gradient[axis] * (within[axis] - @as(f32, @floatFromInt(at[axis] - cell[axis])));
        sum += weight * product;
    }
    return sum;
}

/// A hemisphere's profile about each cell's feature point: one rounded bump a cell,
/// on the lattice `latticeCell` makes of `period`.
fn roundedCells(point: [3]f32, seed: u32, period: ?i32) f32 {
    const inset = BillowTables.feature_inset;
    const bump_extent = BillowTables.bump_extent;
    const axis_seeds = [3]u32{ 11, 29, 47 };
    var cell: [3]i32 = undefined;
    for (point, &cell) |p, *c| c.* = @intFromFloat(@floor(p));
    var nearest: f32 = std.math.floatMax(f32);
    var dz: i32 = -1;
    while (dz <= 1) : (dz += 1) {
        var dy: i32 = -1;
        while (dy <= 1) : (dy += 1) {
            var dx: i32 = -1;
            while (dx <= 1) : (dx += 1) {
                const at = [3]i32{ cell[0] + dx, cell[1] + dy, cell[2] + dz };
                var feature: [3]f32 = undefined;
                for (&feature, at, axis_seeds) |*f, a, axis_seed| {
                    const u = @as(f32, @floatFromInt(latticeHash(latticeCell(at, period), seed +% axis_seed))) / 4294967296.0;
                    f.* = @as(f32, @floatFromInt(a)) + inset + (1 - 2 * inset) * u;
                }
                nearest = @min(nearest, distanceSquared(point, feature));
            }
        }
    }
    return @sqrt(std.math.clamp(1 - nearest / bump_extent, 0, 1));
}

const testing = std.testing;

test "the envelope gives each cell's squared distance to the nearest member" {
    const line = [_]f32{ far, 0, far, far, far, 0, far };
    var out: [line.len]f32 = undefined;
    var bounds: [line.len + 1]f32 = undefined;
    var hull: [line.len]u32 = undefined;
    (Envelope{}).apply(&line, &out, &bounds, &hull);
    try testing.expectEqualSlices(f32, &.{ 1, 0, 1, 4, 1, 0, 1 }, &out);
}

test "a seed's cluster is the same each time" {
    const a = try growCluster(testing.allocator, 42, 1);
    defer testing.allocator.free(a);
    const b = try growCluster(testing.allocator, 42, 1);
    defer testing.allocator.free(b);
    try testing.expectEqualSlices([4]f32, a, b);
}
