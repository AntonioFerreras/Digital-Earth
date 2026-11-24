//! Where the cloud bench's transfer probes lie (src/render/CloudBench.zig), and which
//! of them a point interpolates: the corners of the leaves of an octree of cells over
//! the volumes' boxes, finest along the clouds' surfaces and coarser with depth
//! (docs/outlines/20261023-adaptive-cloud-probes.md,
//! docs/outlines/20261027-sparse-cloud-medium.md), or of a dense grid. A point finds
//! its finest cell's leaf through a table of blocks of cells and interpolates that
//! leaf's eight corners. The layout lies in the first volume's frame, the others
//! scaled, turned and shifted into it. The cells' depths inside each cloud come from a
//! `DepthSource`:
//! src/render/LayoutDepths.zig measures them on the GPU, and `Occupancy` on the CPU for
//! the tests.

const ProbeLayout = @This();

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Io = std.Io;
const CloudVolume = @import("../assets/CloudVolume.zig");
const gpu = @import("../gpu.zig");

/// Lattice point zero and the finest cells' edges, in the first volume's frame.
origin: [3]f32,
spacing: [3]f32,
/// Finest cells per axis.
cells: [3]u32,
/// Per probe, its position in the first volume's frame; w unused.
positions: [][4]f32,
/// Per block of `block_cells` finest cells per axis, x fastest over `blockCounts`:
/// `no_leaf` where it holds no cloud, the `Leaf` that covers it whole, or a `Leaf` of
/// level `page_level` whose slot is its page in `pages`.
blocks: []u32,
/// Pages of `page_len` entries: per finest cell of a block, x fastest, its leaf as
/// `Leaf`, or `no_leaf` where it holds no cloud.
pages: []u32,
/// Per leaf, the probes at its corners: x in bit 0 of the corner's index, y in bit 1,
/// z in bit 2.
corners: [][8]u32,

pub const no_leaf = std.math.maxInt(u32);

/// A leaf of level `level` spans 2^level finest cells per axis, aligned to multiples of
/// that; `slot` is its index in `corners`.
pub const Leaf = packed struct(u32) { slot: u27, level: u5 };

/// Leaves span at most 2^level_max finest cells per axis.
pub const level_max = 6;
/// A block spans 2^block_level finest cells per axis: a leaf of that level or more
/// covers whole blocks, and a finer one lies within a block's page.
pub const block_level = 3;
pub const block_cells = 1 << block_level;
pub const page_len = block_cells * block_cells * block_cells;
pub const page_level = level_max + 1;

pub fn deinit(layout: *ProbeLayout, gpa: Allocator) void {
    gpa.free(layout.positions);
    gpa.free(layout.blocks);
    gpa.free(layout.pages);
    gpa.free(layout.corners);
    layout.* = undefined;
}

/// Blocks per axis over `cells` finest cells.
pub fn blockCounts(cells: [3]u32) [3]u32 {
    var counts: [3]u32 = undefined;
    for (&counts, cells) |*count, n| count.* = std.math.divCeil(u32, n, block_cells) catch unreachable;
    return counts;
}

/// The leaf of finest cell `cell`, as `Leaf`, or `no_leaf`.
pub fn leafAt(layout: *const ProbeLayout, cell: [3]u32) u32 {
    const counts = blockCounts(layout.cells);
    const block = [3]u32{ cell[0] >> block_level, cell[1] >> block_level, cell[2] >> block_level };
    const entry = layout.blocks[block[0] + counts[0] * (block[1] + counts[1] * block[2])];
    if (entry == no_leaf or @as(Leaf, @bitCast(entry)).level != page_level) return entry;
    const within = [3]u32{ cell[0] % block_cells, cell[1] % block_cells, cell[2] % block_cells };
    return layout.pages[@as(usize, @as(Leaf, @bitCast(entry)).slot) * page_len + within[0] + block_cells * (within[1] + block_cells * within[2])];
}

/// The level a volume's leaves start at: its texel's over the finest texel, rounded
/// down to a power of two, so that its cells are no finer than its own voxels allow.
pub fn floorLevel(texel: f32, finest_texel: f32) u5 {
    return @intFromFloat(std.math.clamp(@floor(std.math.log2(texel / finest_texel) + floor_tolerance), 0, level_max));
}

/// Voxel sizes a power of two apart, as converted, may miss it by rounding.
const floor_tolerance = 1e-3;

/// The volume's occupancy grid, at its distance texture's resolution.
pub const Grid = struct {
    size: [3]u32,
    texel: f32,
    min_corner: [3]f32,
    /// The voxel grid's, cloud units.
    extent: [3]f32,

    /// Of a volume of `voxels` per axis, each `voxel` across, from `min_corner`.
    pub fn init(voxels: [3]u32, voxel: f32, min_corner: [3]f32) Grid {
        var size: [3]u32 = undefined;
        var extent: [3]f32 = undefined;
        for (&size, &extent, voxels) |*n, *e, s| {
            n.* = std.math.divCeil(u32, s, CloudVolume.distance_downsample) catch unreachable;
            e.* = @as(f32, @floatFromInt(s)) * voxel;
        }
        return .{ .size = size, .texel = CloudVolume.distance_downsample * voxel, .min_corner = min_corner, .extent = extent };
    }
};

/// Measures the `Depths` of `cells` cells per axis of edge `h`, the first's lowest
/// corner at `origin` in the grid's frame, at or below the grid's own.
pub const DepthSource = struct {
    context: *const anyopaque,
    measure: *const fn (context: *const anyopaque, gpa: Allocator, io: Io, h: f32, origin: [3]f32, cells: [3]u32) BuildError!Depths,
};

/// A volume the layout covers: its occupancy grid, its depths, and where its frame
/// lies in the first volume's: a position q of its own lies at `scale` R q + `shift`,
/// R turning about the vertical by the angle of cosine and sine `turn`,
/// counter-clockwise seen from above.
pub const Volume = struct {
    grid: Grid,
    scale: f32 = 1,
    turn: [2]f32 = .{ 1, 0 },
    shift: [3]f32,
    depths: DepthSource,

    fn turned(volume: Volume) bool {
        return volume.turn[0] != 1 or volume.turn[1] != 0;
    }

    fn texel(volume: Volume) f32 {
        return volume.scale * volume.grid.texel;
    }

    /// The first volume's frame's position of its own `q`.
    fn toFirst(volume: Volume, q: [3]f32) [3]f32 {
        const s = volume.scale;
        const c, const n = volume.turn;
        return .{ s * (c * q[0] + n * q[2]) + volume.shift[0], s * q[1] + volume.shift[1], s * (c * q[2] - n * q[0]) + volume.shift[2] };
    }

    /// Its own position of the first volume's frame's `f`.
    fn fromFirst(volume: Volume, f: [3]f32) [3]f32 {
        const s = volume.scale;
        const c, const n = volume.turn;
        const r = [3]f32{ f[0] - volume.shift[0], f[1] - volume.shift[1], f[2] - volume.shift[2] };
        return .{ (c * r[0] - n * r[2]) / s, r[1] / s, (c * r[2] + n * r[0]) / s };
    }

    /// Its box in the first volume's frame, or the box around it where it turns there:
    /// the lowest corner, and how far the highest lies past it.
    pub fn box(volume: Volume) Box {
        const grid = volume.grid;
        if (!volume.turned()) {
            var extent: [3]f32 = undefined;
            for (&extent, grid.extent) |*e, own| e.* = volume.scale * own;
            return .{ .min = volume.toFirst(grid.min_corner), .extent = extent };
        }
        var min: [3]f32 = @splat(std.math.floatMax(f32));
        var max: [3]f32 = @splat(-std.math.floatMax(f32));
        for (0..8) |bits| {
            var corner = grid.min_corner;
            for (&corner, grid.extent, 0..) |*c, extent, axis| {
                if (bits >> @intCast(axis) & 1 != 0) c.* += extent;
            }
            for (&min, &max, volume.toFirst(corner)) |*low, *high, at| {
                low.* = @min(low.*, at);
                high.* = @max(high.*, at);
            }
        }
        var extent: [3]f32 = undefined;
        for (&extent, min, max) |*e, low, high| e.* = high - low;
        return .{ .min = min, .extent = extent };
    }
};

pub const Box = struct { min: [3]f32, extent: [3]f32 };

/// The lowest corner of the volumes' boxes, and how far each box's highest corner lies
/// past it.
fn unionBox(volumes: []const Volume) Box {
    var min: [3]f32 = @splat(std.math.floatMax(f32));
    for (volumes) |volume| {
        for (&min, volume.box().min) |*m, corner| m.* = @min(m.*, corner);
    }
    var extent: [3]f32 = @splat(0);
    for (volumes) |volume| {
        const box = volume.box();
        // From the box's offset, so that a box at the corner spans its extent exactly.
        for (&extent, box.min, min, box.extent) |*e, corner, lowest, own| e.* = @max(e.*, (corner - lowest) + own);
    }
    return .{ .min = min, .extent = extent };
}

fn finestTexel(volumes: []const Volume) f32 {
    var finest: f32 = std.math.floatMax(f32);
    for (volumes) |volume| finest = @min(finest, volume.texel());
    return finest;
}

/// The occupancy on the CPU, the reference of LayoutDepths.zig's: per texel of `grid`,
/// the distance inside the cloud's surface, or -1 where none of the density that the
/// march's trilinear filter reads from within the texel is above zero.
pub const Occupancy = struct {
    grid: Grid,
    values: []f16,

    pub fn init(gpa: Allocator, volume: *const CloudVolume) Allocator.Error!Occupancy {
        const d = CloudVolume.distance_downsample;
        const size = volume.distance_size;
        const values = try gpa.alloc(f16, @as(usize, size[0]) * size[1] * size[2]);
        errdefer gpa.free(values);
        const plane_len = @as(usize, size[0]) * size[1];
        // Each voxel slice falls in the footprints of two texel slices; the ring keeps
        // the slices of the current footprint reduced to the texels' rows and columns.
        var ring: [d + 2][]bool = undefined;
        var ring_slice: [d + 2]?u32 = @splat(null);
        for (&ring, 0..) |*plane, i| {
            errdefer for (ring[0..i]) |done| gpa.free(done);
            plane.* = try gpa.alloc(bool, plane_len);
        }
        defer for (ring) |plane| gpa.free(plane);
        const row = try gpa.alloc(bool, @as(usize, size[0]) * volume.size[1]);
        defer gpa.free(row);

        for (0..size[2]) |tz| {
            const plane = values[tz * plane_len ..][0..plane_len];
            @memset(plane, -1);
            const z_window = footprint(@intCast(tz), volume.size[2]);
            for (z_window[0]..z_window[1]) |vz| {
                const slot = vz % ring.len;
                if (ring_slice[slot] != @as(u32, @intCast(vz))) {
                    reduceSlice(volume, @intCast(vz), size, row, ring[slot]);
                    ring_slice[slot] = @intCast(vz);
                }
                for (plane, ring[slot], volume.distance[tz * plane_len ..][0..plane_len]) |*value, occupied, distance| {
                    if (occupied) value.* = distance;
                }
            }
        }
        return .{ .grid = .init(volume.size, volume.voxel, volume.min_corner), .values = values };
    }

    pub fn depthSource(occupancy: *const Occupancy) DepthSource {
        return .{ .context = occupancy, .measure = measure };
    }

    fn measure(context: *const anyopaque, gpa: Allocator, io: Io, h: f32, origin: [3]f32, cells: [3]u32) BuildError!Depths {
        return cellDepths(gpa, io, @ptrCast(@alignCast(context)), h, origin, cells);
    }

    pub fn deinit(occupancy: *Occupancy, gpa: Allocator) void {
        gpa.free(occupancy.values);
        occupancy.* = undefined;
    }

    /// Whether any voxel of slice `vz` within each texel column's footprint holds density.
    fn reduceSlice(volume: *const CloudVolume, vz: u32, size: [3]u32, row: []bool, out: []bool) void {
        const nx: usize = volume.size[0];
        const ny: usize = volume.size[1];
        const slice = volume.density[vz * nx * ny ..][0 .. nx * ny];
        for (0..ny) |y| {
            const voxels = slice[y * nx ..][0..nx];
            for (0..size[0]) |tx| {
                const window = footprint(@intCast(tx), volume.size[0]);
                var any = false;
                for (voxels[window[0]..window[1]]) |density| any = any or density > 0;
                row[y * size[0] + tx] = any;
            }
        }
        for (0..size[1]) |ty| {
            const window = footprint(@intCast(ty), volume.size[1]);
            for (0..size[0]) |tx| {
                var any = false;
                for (window[0]..window[1]) |y| any = any or row[y * size[0] + tx];
                out[ty * size[0] + tx] = any;
            }
        }
    }

    /// The voxels along an axis of `count` that the trilinear filter reads from points in
    /// texel `t`: its own and one more on either side.
    fn footprint(t: u32, count: u32) [2]u32 {
        const d = CloudVolume.distance_downsample;
        return .{ (d * t) -| 1, @min(d * t + d + 1, count) };
    }
};

/// `resolution` probes per axis, at the centres of as many equal cells of the volumes'
/// boxes' union, x fastest; a point beyond the outermost ones takes theirs.
pub fn dense(gpa: Allocator, volumes: []const Volume, resolution: u32) Allocator.Error!ProbeLayout {
    const box = unionBox(volumes);
    var spacing: [3]f32 = undefined;
    var origin: [3]f32 = undefined;
    for (&spacing, &origin, box.extent, box.min) |*s, *o, extent, min| {
        s.* = extent / @as(f32, @floatFromInt(resolution));
        o.* = min + 0.5 * s.*;
    }
    const n: usize = resolution;
    const cells: [3]u32 = @splat(resolution - 1);
    const positions = try gpa.alloc([4]f32, n * n * n);
    errdefer gpa.free(positions);
    for (positions, 0..) |*position, i| {
        const lattice = [3]usize{ i % n, i / n % n, i / (n * n) };
        for (0..3) |a| position[a] = origin[a] + @as(f32, @floatFromInt(lattice[a])) * spacing[a];
        position[3] = 0;
    }
    const m: usize = resolution - 1;
    var table: Table = try .init(gpa, cells);
    errdefer table.deinit(gpa);
    const corners = try gpa.alloc([8]u32, m * m * m);
    errdefer gpa.free(corners);
    for (corners, 0..) |*corner, i| {
        const cell = [3]u32{ @intCast(i % m), @intCast(i / m % m), @intCast(i / (m * m)) };
        try table.set(gpa, @bitCast(Leaf{ .slot = @intCast(i), .level = 0 }), 0, cell);
        for (corner, 0..) |*probe, bits| {
            const x = cell[0] + (bits & 1);
            const y = cell[1] + (bits >> 1 & 1);
            const z = cell[2] + (bits >> 2);
            probe.* = @intCast(x + n * (y + n * z));
        }
    }
    const pages = try table.pages.toOwnedSlice(gpa);
    return .{ .origin = origin, .spacing = spacing, .cells = cells, .positions = positions, .blocks = table.blocks, .pages = pages, .corners = corners };
}

/// The adaptive layout with the most probes within `budget`: a cell may be of level L
/// where h0 2^L is at most `depth_ratio` times its least distance inside the cloud, and
/// h0, the finest cells' edge, is searched for. The count falls with h0 nearly as a
/// power of it, so the search takes secant steps in the logarithms, from the dense
/// grid's spacing, aiming a little under the budget.
pub fn adaptive(gpa: Allocator, io: Io, volumes: []const Volume, budget: u32, depth_ratio: f32) BuildError!ProbeLayout {
    var best: ?ProbeLayout = null;
    errdefer if (best) |*layout| layout.deinit(gpa);
    const extent_max = @reduce(.Max, @as(@Vector(3, f32), unionBox(volumes).extent));
    const finest = finestTexel(volumes);
    const target = @log(search_aim * @as(f64, @floatFromInt(budget)));
    var previous: ?[2]f64 = null;
    var log_h: f64 = @log(extent_max / 64);
    for (0..search_steps) |_| {
        // Below a texel, a texel could overlap three cells.
        const h0: f32 = @max(@as(f32, @floatCast(@exp(log_h))), finest);
        var layout = try build(gpa, io, volumes, h0, depth_ratio);
        const count = layout.positions.len;
        if (count <= budget and (best == null or count > best.?.positions.len)) {
            if (best) |*old| old.deinit(gpa);
            best = layout;
        } else layout.deinit(gpa);
        if (best) |found| {
            if (@as(f64, @floatFromInt(found.positions.len)) >= search_tolerance * @as(f64, @floatFromInt(budget))) break;
            if (found.spacing[0] == finest) break;
        }
        const point = [2]f64{ @log(@as(f64, h0)), @log(@as(f64, @floatFromInt(@max(count, 1)))) };
        var slope: f64 = search_slope;
        if (previous) |last| {
            const measured = (point[1] - last[1]) / (point[0] - last[0]);
            if (measured < search_slope_min) slope = measured;
        }
        previous = point;
        log_h = point[0] + (target - point[1]) / slope;
    }
    return best orelse build(gpa, io, volumes, extent_max / 4, depth_ratio);
}

pub const BuildError = Allocator.Error || Io.Cancelable || gpu.Error;

const search_steps = 8;
/// A layout within this share of the budget ends the search.
const search_tolerance = 0.97;
const search_aim = 0.985;
/// The count's power of h0 before two trials measure it: the surface's cells
/// dominate, about h0^-2, and the interior adds a little.
const search_slope = -2.3;
/// A secant flatter than this is noise in the count, not its trend.
const search_slope_min = -0.5;

/// A volume's depths on cells of its floor level, which start at cell `first` of that
/// level from the layout's origin.
const VolumeDepths = struct {
    level: u5,
    first: [3]u32,
    depths: Depths,
    cells: [3]u32,

    /// Its first and last finest cell per axis, past the last.
    fn finestRange(volume: VolumeDepths) [2][3]u32 {
        var range: [2][3]u32 = undefined;
        for (&range[0], &range[1], volume.first, volume.cells) |*low, *high, first, cells| {
            low.* = first << volume.level;
            high.* = (first + cells) << volume.level;
        }
        return range;
    }
};

/// The adaptive layout for finest cells of edge `h0`. Each volume's depths are measured
/// on cells of its floor level, and the roots of 2^level_max finest cells are built one
/// at a time from the volumes that reach them: where they overlap, a cell takes the
/// deeper's depth and the finer floor.
fn build(gpa: Allocator, io: Io, volumes: []const Volume, h0: f32, depth_ratio: f32) BuildError!ProbeLayout {
    const finest = finestTexel(volumes);
    assert(h0 >= finest);
    const box = unionBox(volumes);
    const origin = box.min;
    var cells: [3]u32 = undefined;
    for (&cells, box.extent) |*n, extent| n.* = @intFromFloat(@ceil(extent / h0));

    const measured = try gpa.alloc(VolumeDepths, volumes.len);
    defer gpa.free(measured);
    var made: usize = 0;
    defer for (measured[0..made]) |*volume| volume.depths.deinit(gpa);
    for (volumes, measured) |volume, *out| {
        const level = floorLevel(volume.texel(), finest);
        const h = h0 * @as(f32, @floatFromInt(@as(u32, 1) << level));
        const own_box = volume.box();
        var first: [3]u32 = undefined;
        var count: [3]u32 = undefined;
        for (&first, &count, own_box.min, origin, own_box.extent) |*f, *n, corner, lowest, extent| {
            const offset = corner - lowest;
            f.* = @intFromFloat(@floor(offset / h));
            n.* = @as(u32, @intFromFloat(@ceil((offset + extent) / h))) - f.*;
        }
        const depths = if (volume.turned())
            try turnedDepths(gpa, io, volume, h, origin, first, count)
        else depths: {
            var cell_origin: [3]f32 = undefined;
            for (&cell_origin, origin, volume.shift, first) |*o, lowest, shift, f| o.* = (lowest - shift + @as(f32, @floatFromInt(f)) * h) / volume.scale;
            break :depths try volume.depths.measure(volume.depths.context, gpa, io, h / volume.scale, cell_origin, count);
        };
        for (depths.depth) |*depth| depth.* *= volume.scale;
        out.* = .{ .level = level, .first = first, .cells = count, .depths = depths };
        made += 1;
    }

    const root = 1 << level_max;
    var padded: [3]u32 = undefined;
    for (&padded, cells) |*p, n| p.* = std.mem.alignForward(u32, n, root);
    var root_cells: RootCells = try .init(gpa);
    defer root_cells.deinit(gpa);
    var builder: Builder = .{ .table = try .init(gpa, cells) };
    errdefer builder.deinit(gpa);
    const log_ratio = std.math.log2(depth_ratio / h0);
    const roots = blockCount(padded, level_max);
    for (0..roots[2]) |z| for (0..roots[1]) |y| for (0..roots[0]) |x| {
        const first = [3]u32{ @intCast(x * root), @intCast(y * root), @intCast(z * root) };
        if (try root_cells.fill(measured, first, cells, log_ratio)) try builder.visit(gpa, &root_cells.pyramid, level_max, .{ 0, 0, 0 }, first);
    };

    const positions = try gpa.alloc([4]f32, builder.lattice.items.len);
    errdefer gpa.free(positions);
    for (positions, builder.lattice.items) |*position, point| {
        for (0..3) |a| position[a] = origin[a] + @as(f32, @floatFromInt(point[a])) * h0;
        position[3] = 0;
    }
    const corners = try builder.corners.toOwnedSlice(gpa);
    errdefer gpa.free(corners);
    const pages = try builder.table.pages.toOwnedSlice(gpa);
    builder.probes.deinit(gpa);
    builder.lattice.deinit(gpa);
    return .{
        .origin = origin,
        .spacing = @splat(h0),
        .cells = cells,
        .positions = positions,
        .blocks = builder.table.blocks,
        .pages = pages,
        .corners = corners,
    };
}

/// The depths, in its own units, of `count` cells of edge `h` from cell `first` of
/// those from `origin`, of a volume that turns in the first volume's frame: its own
/// cells as wide are measured over its grid, and each cell takes the least depth over
/// those that the box around the cell meets, or zero where one of them holds air or
/// lies outside the grid.
fn turnedDepths(gpa: Allocator, io: Io, volume: Volume, h: f32, origin: [3]f32, first: [3]u32, count: [3]u32) BuildError!Depths {
    const grid = volume.grid;
    const own_h = h / volume.scale;
    var own_count: [3]u32 = undefined;
    for (&own_count, grid.extent) |*n, extent| n.* = @intFromFloat(@ceil(extent / own_h));
    var own = try volume.depths.measure(volume.depths.context, gpa, io, own_h, grid.min_corner, own_count);
    defer own.deinit(gpa);
    var depths: Depths = try .init(gpa, count);
    errdefer depths.deinit(gpa);
    for (0..count[2]) |z| for (0..count[1]) |y| for (0..count[0]) |x| {
        const cell = [3]usize{ x, y, z };
        var low: [3]f32 = @splat(std.math.floatMax(f32));
        var high: [3]f32 = @splat(-std.math.floatMax(f32));
        for (0..8) |bits| {
            var corner: [3]f32 = undefined;
            for (&corner, origin, first, cell, 0..) |*c, lowest, f, i, axis| {
                c.* = lowest + @as(f32, @floatFromInt(@as(usize, f) + i + (bits >> @intCast(axis) & 1))) * h;
            }
            for (&low, &high, volume.fromFirst(corner)) |*l, *u, at| {
                l.* = @min(l.*, at);
                u.* = @max(u.*, at);
            }
        }
        var range: [2][3]usize = undefined;
        var outside = false;
        for (&range[0], &range[1], low, high, grid.min_corner, own_count) |*a, *b, l, u, min, n| {
            const from = @floor((l - min) / own_h);
            const to = @floor((u - min) / own_h);
            if (to < 0 or from >= @as(f32, @floatFromInt(n))) break;
            outside = outside or from < 0 or to >= @as(f32, @floatFromInt(n));
            a.* = @intFromFloat(@max(from, 0));
            b.* = @min(@as(usize, @intFromFloat(to)), n - 1);
        } else {
            var occupied = false;
            var least: f32 = std.math.inf(f32);
            for (range[0][2]..range[1][2] + 1) |oz| for (range[0][1]..range[1][1] + 1) |oy| for (range[0][0]..range[1][0] + 1) |ox| {
                const index = ox + own_count[0] * (oy + own_count[1] * oz);
                occupied = occupied or own.occupied[index];
                least = @min(least, if (own.occupied[index]) own.depth[index] else 0);
            };
            const index = x + count[0] * (y + count[1] * z);
            depths.occupied[index] = occupied;
            depths.depth[index] = if (outside) 0 else least;
        }
    };
    return depths;
}

const not_needed = std.math.maxInt(u8);

fn blockCount(padded: [3]u32, level: usize) [3]u32 {
    return .{ padded[0] >> @intCast(level), padded[1] >> @intCast(level), padded[2] >> @intCast(level) };
}

/// One root's levels per finest cell, and their minima per block of 2^l cells for each
/// level l: a block is a leaf when no cell in it needs finer.
const RootCells = struct {
    pyramid: [level_max + 1][]u8,
    /// Per finest cell, the greatest depth and the least floor of the volumes that hold
    /// cloud there.
    depth: []f32,
    floor: []u8,

    const side: usize = 1 << level_max;

    fn init(gpa: Allocator) Allocator.Error!RootCells {
        var cells: RootCells = undefined;
        var made: usize = 0;
        errdefer for (cells.pyramid[0..made]) |level| gpa.free(level);
        for (&cells.pyramid, 0..) |*level, l| {
            const n = side >> @intCast(l);
            level.* = try gpa.alloc(u8, n * n * n);
            made += 1;
        }
        cells.depth = try gpa.alloc(f32, side * side * side);
        errdefer gpa.free(cells.depth);
        cells.floor = try gpa.alloc(u8, side * side * side);
        return cells;
    }

    fn deinit(cells: *RootCells, gpa: Allocator) void {
        for (cells.pyramid) |level| gpa.free(level);
        gpa.free(cells.depth);
        gpa.free(cells.floor);
    }

    /// The levels of the root from finest cell `first` on, of the layout's `cells`;
    /// false where no volume reaches it.
    fn fill(cells: *RootCells, volumes: []const VolumeDepths, first: [3]u32, layout_cells: [3]u32, log_ratio: f32) Allocator.Error!bool {
        var reached = false;
        @memset(cells.depth, -1);
        for (volumes) |volume| {
            const range = volume.finestRange();
            var low: [3]u32 = undefined;
            var high: [3]u32 = undefined;
            for (&low, &high, range[0], range[1], first, layout_cells) |*l, *h, start, end, root_first, n| {
                l.* = @max(start, root_first);
                h.* = @min(@min(end, n), root_first + side);
            }
            if (low[0] >= high[0] or low[1] >= high[1] or low[2] >= high[2]) continue;
            reached = true;
            const depths = volume.depths;
            for (low[2]..high[2]) |z| for (low[1]..high[1]) |y| for (low[0]..high[0]) |x| {
                const own = [3]usize{ (x >> volume.level) - volume.first[0], (y >> volume.level) - volume.first[1], (z >> volume.level) - volume.first[2] };
                const index = own[0] + volume.cells[0] * (own[1] + volume.cells[1] * own[2]);
                if (!depths.occupied[index]) continue;
                const cell = (x - first[0]) + side * ((y - first[1]) + side * (z - first[2]));
                if (cells.depth[cell] < 0) cells.floor[cell] = volume.level;
                cells.depth[cell] = @max(cells.depth[cell], depths.depth[index]);
                cells.floor[cell] = @min(cells.floor[cell], volume.level);
            };
        }
        if (!reached) return false;
        for (cells.pyramid[0], cells.depth, cells.floor) |*level, depth, floor| {
            level.* = if (depth < 0)
                not_needed
            else if (depth == 0)
                floor
            else
                @max(floor, @as(u8, @intFromFloat(std.math.clamp(@floor(log_ratio + std.math.log2(depth)), 0, level_max))));
        }
        for (1..level_max + 1) |l| {
            const n = side >> @intCast(l);
            const finer = cells.pyramid[l - 1];
            for (0..n) |z| for (0..n) |y| for (0..n) |x| {
                var least: u8 = not_needed;
                for (0..8) |bits| {
                    const fx = 2 * x + (bits & 1);
                    const fy = 2 * y + (bits >> 1 & 1);
                    const fz = 2 * z + (bits >> 2);
                    least = @min(least, finer[fx + 2 * n * (fy + 2 * n * fz)]);
                }
                cells.pyramid[l][x + n * (y + n * z)] = least;
            };
        }
        return true;
    }
};

/// `blocks` and `pages` as they are built.
const Table = struct {
    blocks: []u32,
    counts: [3]u32,
    pages: std.ArrayList(u32) = .empty,

    fn init(gpa: Allocator, cells: [3]u32) Allocator.Error!Table {
        const counts = blockCounts(cells);
        const blocks = try gpa.alloc(u32, @as(usize, counts[0]) * counts[1] * counts[2]);
        @memset(blocks, no_leaf);
        return .{ .blocks = blocks, .counts = counts };
    }

    fn deinit(table: *Table, gpa: Allocator) void {
        gpa.free(table.blocks);
        table.pages.deinit(gpa);
    }

    /// Gives `leaf`, of level `level`, its finest cells from `first` on.
    fn set(table: *Table, gpa: Allocator, leaf: u32, level: u5, first: [3]u32) Allocator.Error!void {
        const span = @as(u32, 1) << level;
        const n = table.counts;
        if (level >= block_level) {
            const low = [3]u32{ first[0] >> block_level, first[1] >> block_level, first[2] >> block_level };
            const blocks = span >> block_level;
            for (low[2]..@min(low[2] + blocks, n[2])) |z| for (low[1]..@min(low[1] + blocks, n[1])) |y| {
                const row = table.blocks[n[0] * (y + n[1] * z) ..][0..n[0]];
                @memset(row[@min(low[0], n[0])..@min(low[0] + blocks, n[0])], leaf);
            };
            return;
        }
        const block = [3]u32{ first[0] >> block_level, first[1] >> block_level, first[2] >> block_level };
        const entry = &table.blocks[block[0] + n[0] * (block[1] + n[1] * block[2])];
        if (entry.* == no_leaf) {
            entry.* = @bitCast(Leaf{ .slot = @intCast(table.pages.items.len / page_len), .level = page_level });
            try table.pages.appendNTimes(gpa, no_leaf, page_len);
        }
        const page = table.pages.items[@as(usize, @as(Leaf, @bitCast(entry.*)).slot) * page_len ..][0..page_len];
        const within = [3]u32{ first[0] % block_cells, first[1] % block_cells, first[2] % block_cells };
        for (within[2]..within[2] + span) |z| for (within[1]..within[1] + span) |y| {
            @memset(page[block_cells * (y + block_cells * z) ..][within[0] .. within[0] + span], leaf);
        };
    }
};

const Builder = struct {
    table: Table,
    corners: std.ArrayList([8]u32) = .empty,
    /// Probe per lattice point, numbered in the order the leaves reach them, and the
    /// lattice point per probe.
    probes: std.AutoHashMapUnmanaged([3]u32, u32) = .empty,
    lattice: std.ArrayList([3]u32) = .empty,

    fn deinit(builder: *Builder, gpa: Allocator) void {
        builder.table.deinit(gpa);
        builder.corners.deinit(gpa);
        builder.probes.deinit(gpa);
        builder.lattice.deinit(gpa);
    }

    /// Block `block` of level `level` of the root whose first finest cell is
    /// `root_first`, in blocks of 2^level finest cells.
    fn visit(builder: *Builder, gpa: Allocator, pyramid: *const [level_max + 1][]u8, level: u5, block: [3]u32, root_first: [3]u32) Allocator.Error!void {
        const n = RootCells.side >> level;
        const least = pyramid[level][block[0] + n * (block[1] + n * block[2])];
        if (least == not_needed) return;
        if (least >= level) return builder.leaf(gpa, level, block, root_first);
        for (0..8) |bits| {
            const child = [3]u32{ 2 * block[0] + @as(u32, @intCast(bits & 1)), 2 * block[1] + @as(u32, @intCast(bits >> 1 & 1)), 2 * block[2] + @as(u32, @intCast(bits >> 2)) };
            try builder.visit(gpa, pyramid, level - 1, child, root_first);
        }
    }

    fn leaf(builder: *Builder, gpa: Allocator, level: u5, block: [3]u32, root_first: [3]u32) Allocator.Error!void {
        const slot: u27 = @intCast(builder.corners.items.len);
        const span = @as(u32, 1) << level;
        const first = [3]u32{ root_first[0] + block[0] * span, root_first[1] + block[1] * span, root_first[2] + block[2] * span };
        var corner: [8]u32 = undefined;
        for (&corner, 0..) |*probe, bits| {
            const point = [3]u32{ first[0] + span * @as(u32, @intCast(bits & 1)), first[1] + span * @as(u32, @intCast(bits >> 1 & 1)), first[2] + span * @as(u32, @intCast(bits >> 2)) };
            const entry = try builder.probes.getOrPut(gpa, point);
            if (!entry.found_existing) {
                entry.value_ptr.* = @intCast(builder.lattice.items.len);
                try builder.lattice.append(gpa, point);
            }
            probe.* = entry.value_ptr.*;
        }
        try builder.corners.append(gpa, corner);
        try builder.table.set(gpa, @bitCast(Leaf{ .slot = slot, .level = level }), level, first);
    }
};

/// Per cell of a grid, x fastest: whether it holds cloud, and the least distance
/// inside the cloud over it, zero where it also holds air.
pub const Depths = struct {
    occupied: []bool,
    depth: []f32,

    pub fn init(gpa: Allocator, size: [3]u32) Allocator.Error!Depths {
        const count = @as(usize, size[0]) * size[1] * size[2];
        const occupied = try gpa.alloc(bool, count);
        errdefer gpa.free(occupied);
        @memset(occupied, false);
        const depth = try gpa.alloc(f32, count);
        @memset(depth, std.math.inf(f32));
        return .{ .occupied = occupied, .depth = depth };
    }

    pub fn deinit(depths: *Depths, gpa: Allocator) void {
        gpa.free(depths.occupied);
        gpa.free(depths.depth);
        depths.* = undefined;
    }
};

/// `Depths` of the cells of edge `h` from `origin` on, reduced from the occupancy one
/// axis at a time. A texel counts in every cell it overlaps, as points of each lie in
/// it.
fn cellDepths(gpa: Allocator, io: Io, occupancy: *const Occupancy, h: f32, origin: [3]f32, cells: [3]u32) BuildError!Depths {
    const grid = occupancy.grid;
    const t = grid.size;
    var offsets: [3]f32 = undefined;
    for (&offsets, grid.min_corner, origin) |*offset, min, first| offset.* = min - first;
    var x_pass = try reduceAxis(true, gpa, io, occupancy, t, 0, cells[0], grid.texel, offsets[0], h);
    defer x_pass.deinit(gpa);
    var y_pass = try reduceAxis(false, gpa, io, &x_pass, .{ cells[0], t[1], t[2] }, 1, cells[1], grid.texel, offsets[1], h);
    defer y_pass.deinit(gpa);
    return reduceAxis(false, gpa, io, &y_pass, .{ cells[0], cells[1], t[2] }, 2, cells[2], grid.texel, offsets[2], h);
}

/// The first and last of `cell_count` cells of edge `h` that texel `i` overlaps, the
/// texels starting `offset` past the cells.
fn cellsOfTexel(i: usize, texel: f32, offset: f32, h: f32, cell_count: u32) [2]u32 {
    // Rounding may put the first texel a hair before the first cell.
    const start = @max(offset + @as(f32, @floatFromInt(i)) * texel, 0);
    return .{
        @min(@as(u32, @intFromFloat(start / h)), cell_count - 1),
        @min(@as(u32, @intFromFloat(@ceil((start + texel) / h))) -| 1, cell_count - 1),
    };
}

/// Per cell of edge `h` from `origin` on along x, then y, then z, the first and last
/// texel of `grid` that overlaps it, as `cellDepths` counts them.
pub fn texelRanges(gpa: Allocator, grid: Grid, h: f32, origin: [3]f32, cells: [3]u32) Allocator.Error![][2]u32 {
    const ranges = try gpa.alloc([2]u32, cells[0] + cells[1] + cells[2]);
    @memset(ranges, .{ std.math.maxInt(u32), 0 });
    var first: usize = 0;
    for (grid.size, cells, grid.min_corner, origin) |texels, cell_count, min, cell_origin| {
        const axis = ranges[first..][0..cell_count];
        for (0..texels) |i| {
            const overlapped = cellsOfTexel(i, grid.texel, min - cell_origin, h, cell_count);
            for (overlapped[0]..overlapped[1] + 1) |cell| {
                axis[cell][0] = @min(axis[cell][0], @as(u32, @intCast(i)));
                axis[cell][1] = @max(axis[cell][1], @as(u32, @intCast(i)));
            }
        }
        first += cell_count;
    }
    return ranges;
}

fn reduceAxis(
    comptime from_occupancy: bool,
    gpa: Allocator,
    io: Io,
    source: if (from_occupancy) *const Occupancy else *const Depths,
    size: [3]u32,
    axis: usize,
    cell_count: u32,
    texel: f32,
    offset: f32,
    h: f32,
) BuildError!Depths {
    var out_size = size;
    out_size[axis] = cell_count;
    var out: Depths = try .init(gpa, out_size);
    errdefer out.deinit(gpa);
    const cells_of = try gpa.alloc([2]u32, size[axis]);
    defer gpa.free(cells_of);
    for (cells_of, 0..) |*cells, i| cells.* = cellsOfTexel(i, texel, offset, h, cell_count);
    // Bands of the outermost axis that is kept write cells of their own.
    const band_axis: usize = if (axis == 2) 1 else 2;
    const band = std.math.divCeil(u32, size[band_axis], reduce_bands) catch unreachable;
    var group: Io.Group = .init;
    var first: u32 = 0;
    while (first < size[band_axis]) : (first += band) {
        group.async(io, BandReducer(from_occupancy).run, .{ source, &out, size, out_size, axis, cells_of, band_axis, first, @min(first + band, size[band_axis]) });
    }
    try group.await(io);
    return out;
}

const reduce_bands = 64;

fn BandReducer(comptime from_occupancy: bool) type {
    return struct {
        fn run(
            source: if (from_occupancy) *const Occupancy else *const Depths,
            out: *Depths,
            size: [3]u32,
            out_size: [3]u32,
            axis: usize,
            cells_of: []const [2]u32,
            band_axis: usize,
            first: u32,
            end: u32,
        ) void {
            var lower: [3]u32 = @splat(0);
            var upper = size;
            lower[band_axis] = first;
            upper[band_axis] = end;
            for (lower[2]..upper[2]) |z| for (lower[1]..upper[1]) |y| for (0..size[0]) |x| {
                const index = x + size[0] * (y + size[1] * z);
                var occupied: bool = undefined;
                var depth: f32 = undefined;
                if (from_occupancy) {
                    const value: f32 = source.values[index];
                    occupied = value >= 0;
                    // Air is at depth zero.
                    depth = @max(value, 0);
                } else {
                    occupied = source.occupied[index];
                    depth = source.depth[index];
                }
                var coord = [3]usize{ x, y, z };
                const cells = cells_of[coord[axis]];
                for (cells[0]..cells[1] + 1) |cell| {
                    coord[axis] = cell;
                    const o = coord[0] + out_size[0] * (coord[1] + out_size[1] * coord[2]);
                    out.occupied[o] = out.occupied[o] or occupied;
                    out.depth[o] = @min(out.depth[o], depth);
                }
            };
        }
    };
}

const testing = std.testing;

/// A ball of cloud of `radius` voxels in a cube of `side` voxels of edge `voxel`, its
/// distance texture the exact distance to its sphere inside.
const Ball = struct {
    density: []f16,
    distance: []f16,
    volume: CloudVolume,

    fn init(gpa: Allocator, side: u32, radius: f32, voxel: f32) !Ball {
        const d = CloudVolume.distance_downsample;
        const t = side / d;
        const density = try gpa.alloc(f16, side * side * side);
        errdefer gpa.free(density);
        const distance = try gpa.alloc(f16, t * t * t);
        const centre = @as(f32, @floatFromInt(side)) / 2;
        for (density, 0..) |*value, i| {
            const r = length(.{ @floatFromInt(i % side), @floatFromInt(i / side % side), @floatFromInt(i / (side * side)) }, 0.5, centre);
            value.* = if (r < radius) 1 else 0;
        }
        for (distance, 0..) |*value, i| {
            const r = length(.{ @floatFromInt(i % t), @floatFromInt(i / t % t), @floatFromInt(i / (t * t)) }, 0.5, centre / d) * d;
            value.* = @floatCast(@max(radius - r, 0) * voxel);
        }
        return .{ .density = density, .distance = distance, .volume = .{
            .size = @splat(side),
            .cell = 8,
            .cells = @splat(side / 8),
            .distance_size = @splat(t),
            .voxel = voxel,
            .min_corner = @splat(0),
            .density = density,
            .majorant = &.{},
            .distance = distance,
            .file = &.{},
        } };
    }

    fn length(index: [3]f32, offset: f32, centre: f32) f32 {
        var sum: f32 = 0;
        for (index) |i| sum += (i + offset - centre) * (i + offset - centre);
        return @sqrt(sum);
    }

    fn deinit(ball: *Ball, gpa: Allocator) void {
        gpa.free(ball.density);
        gpa.free(ball.distance);
    }
};

/// The occupancy's volume, unshifted.
fn alone(occupancy: *const Occupancy) [1]Volume {
    return .{.{ .grid = occupancy.grid, .shift = @splat(0), .depths = occupancy.depthSource() }};
}

test "every cell that holds cloud has a leaf whose corners are its own" {
    const gpa = testing.allocator;
    var ball: Ball = try .init(gpa, 64, 24, 1);
    defer ball.deinit(gpa);
    var occupancy: Occupancy = try .init(gpa, &ball.volume);
    defer occupancy.deinit(gpa);
    var layout = try build(gpa, testing.io, &alone(&occupancy), 2, 2.5);
    defer layout.deinit(gpa);
    const n = layout.cells;
    var leaves_by_level: [level_max + 1]u32 = @splat(0);
    for (0..n[2]) |z| for (0..n[1]) |y| for (0..n[0]) |x| {
        const centre = [3]f32{ (@as(f32, @floatFromInt(x)) + 0.5) * 2, (@as(f32, @floatFromInt(y)) + 0.5) * 2, (@as(f32, @floatFromInt(z)) + 0.5) * 2 };
        const entry = layout.leafAt(.{ @intCast(x), @intCast(y), @intCast(z) });
        if (Ball.length(centre, 0, 32) < 24) try testing.expect(entry != no_leaf);
        if (entry == no_leaf) continue;
        const leaf: Leaf = @bitCast(entry);
        if (x % (@as(u32, 1) << leaf.level) == 0 and y % (@as(u32, 1) << leaf.level) == 0 and z % (@as(u32, 1) << leaf.level) == 0)
            leaves_by_level[leaf.level] += 1;
        // The leaf's first corner lies at its aligned origin, its last a span further.
        const span = @as(f32, @floatFromInt(@as(u32, 1) << leaf.level)) * 2;
        const first = layout.positions[layout.corners[leaf.slot][0]];
        const last = layout.positions[layout.corners[leaf.slot][7]];
        for (0..3) |a| {
            try testing.expectApproxEqAbs(span, last[a] - first[a], 1e-4);
            try testing.expect(centre[a] >= first[a] and centre[a] <= last[a]);
        }
    };
    // The ball's core, deeper than its surface's cells, takes coarser leaves.
    try testing.expect(leaves_by_level[0] > 0 and leaves_by_level[1] > 0);
}

test "leaves sharing a corner share its probe" {
    const gpa = testing.allocator;
    var ball: Ball = try .init(gpa, 32, 12, 1);
    defer ball.deinit(gpa);
    var occupancy: Occupancy = try .init(gpa, &ball.volume);
    defer occupancy.deinit(gpa);
    var layout = try build(gpa, testing.io, &alone(&occupancy), 2, 2.5);
    defer layout.deinit(gpa);
    var seen: std.AutoHashMapUnmanaged([3]u32, void) = .empty;
    defer seen.deinit(gpa);
    for (layout.positions) |position| {
        const key: [3]u32 = .{ @bitCast(position[0]), @bitCast(position[1]), @bitCast(position[2]) };
        try testing.expect(!(try seen.getOrPut(gpa, key)).found_existing);
    }
}

test "the adaptive layout keeps within its budget, and a larger one refines it" {
    const gpa = testing.allocator;
    var ball: Ball = try .init(gpa, 64, 24, 1);
    defer ball.deinit(gpa);
    var occupancy: Occupancy = try .init(gpa, &ball.volume);
    defer occupancy.deinit(gpa);
    var small = try adaptive(gpa, testing.io, &alone(&occupancy), 2000, 2.5);
    defer small.deinit(gpa);
    var large = try adaptive(gpa, testing.io, &alone(&occupancy), 8000, 2.5);
    defer large.deinit(gpa);
    try testing.expect(small.positions.len <= 2000);
    try testing.expect(large.positions.len <= 8000);
    try testing.expect(large.spacing[0] < small.spacing[0]);
}

test "the dense layout's probes are its cells' corners" {
    const gpa = testing.allocator;
    var ball: Ball = try .init(gpa, 16, 6, 1);
    defer ball.deinit(gpa);
    var occupancy: Occupancy = try .init(gpa, &ball.volume);
    defer occupancy.deinit(gpa);
    var layout = try dense(gpa, &alone(&occupancy), 4);
    defer layout.deinit(gpa);
    try testing.expectEqual(64, layout.positions.len);
    try testing.expectEqual(27, layout.corners.len);
    try testing.expectEqualSlices(f32, &.{ 2, 2, 2, 0 }, &layout.positions[0]);
    try testing.expectEqualSlices(f32, &.{ 14, 14, 14, 0 }, &layout.positions[63]);
    try testing.expectEqual(@as(u32, 63), layout.corners[26][7]);
    try testing.expectEqual(26, @as(Leaf, @bitCast(layout.leafAt(.{ 2, 2, 2 }))).slot);
}

/// A fine ball of voxel 1 and a coarse one of voxel 4, `apart` units along x.
const TwoBalls = struct {
    fine: Ball,
    coarse: Ball,
    fine_occupancy: Occupancy,
    coarse_occupancy: Occupancy,

    fn init(gpa: Allocator) !TwoBalls {
        var balls: TwoBalls = undefined;
        balls.fine = try .init(gpa, 64, 24, 1);
        errdefer balls.fine.deinit(gpa);
        balls.coarse = try .init(gpa, 32, 12, 4);
        errdefer balls.coarse.deinit(gpa);
        balls.fine_occupancy = try .init(gpa, &balls.fine.volume);
        errdefer balls.fine_occupancy.deinit(gpa);
        balls.coarse_occupancy = try .init(gpa, &balls.coarse.volume);
        return balls;
    }

    fn deinit(balls: *TwoBalls, gpa: Allocator) void {
        balls.coarse_occupancy.deinit(gpa);
        balls.fine_occupancy.deinit(gpa);
        balls.coarse.deinit(gpa);
        balls.fine.deinit(gpa);
    }

    fn volumes(balls: *const TwoBalls, apart: f32) [2]Volume {
        return .{
            .{ .grid = balls.fine_occupancy.grid, .shift = @splat(0), .depths = balls.fine_occupancy.depthSource() },
            .{ .grid = balls.coarse_occupancy.grid, .shift = .{ apart, 0, 0 }, .depths = balls.coarse_occupancy.depthSource() },
        };
    }
};

test "volumes of different voxels far apart lay out with each one's floor level" {
    const gpa = testing.allocator;
    var balls: TwoBalls = try .init(gpa);
    defer balls.deinit(gpa);
    const apart = 1024;
    var layout = try build(gpa, testing.io, &balls.volumes(apart), 2, 2.5);
    defer layout.deinit(gpa);
    try testing.expectEqual(2, floorLevel(balls.coarse_occupancy.grid.texel, balls.fine_occupancy.grid.texel));
    var fine_levels: [level_max + 1]u32 = @splat(0);
    var coarse_levels: [level_max + 1]u32 = @splat(0);
    const n = layout.cells;
    for (0..n[2]) |z| for (0..n[1]) |y| for (0..n[0]) |x| {
        const entry = layout.leafAt(.{ @intCast(x), @intCast(y), @intCast(z) });
        const centre = [3]f32{ (@as(f32, @floatFromInt(x)) + 0.5) * 2, (@as(f32, @floatFromInt(y)) + 0.5) * 2, (@as(f32, @floatFromInt(z)) + 0.5) * 2 };
        if (centre[0] < 64) {
            if (Ball.length(centre, 0, 32) < 24) try testing.expect(entry != no_leaf);
            if (entry != no_leaf) fine_levels[@as(Leaf, @bitCast(entry)).level] += 1;
        } else if (centre[0] >= apart) {
            const local = [3]f32{ centre[0] - apart, centre[1], centre[2] };
            if (Ball.length(local, 0, 64) < 48) try testing.expect(entry != no_leaf);
            if (entry != no_leaf) coarse_levels[@as(Leaf, @bitCast(entry)).level] += 1;
        } else try testing.expectEqual(no_leaf, entry);
    };
    try testing.expect(fine_levels[0] > 0);
    try testing.expectEqual(0, coarse_levels[0] + coarse_levels[1]);
    try testing.expect(coarse_levels[2] > 0);
}

test "the table's pages grow with the occupied blocks, not with the union's box" {
    const gpa = testing.allocator;
    var balls: TwoBalls = try .init(gpa);
    defer balls.deinit(gpa);
    // Whole roots apart, so that both lie on the lattice alike.
    var near = try build(gpa, testing.io, &balls.volumes(2048), 2, 2.5);
    defer near.deinit(gpa);
    var far = try build(gpa, testing.io, &balls.volumes(4096), 2, 2.5);
    defer far.deinit(gpa);
    try testing.expectEqual(near.pages.len, far.pages.len);
    try testing.expectEqual(near.positions.len, far.positions.len);
    try testing.expect(far.blocks.len > near.blocks.len);
}

test "a volume scaled by two lays out as one of twice its voxel" {
    const gpa = testing.allocator;
    var small: Ball = try .init(gpa, 32, 12, 1);
    defer small.deinit(gpa);
    var coarse: Ball = try .init(gpa, 32, 12, 2);
    defer coarse.deinit(gpa);
    var small_occupancy: Occupancy = try .init(gpa, &small.volume);
    defer small_occupancy.deinit(gpa);
    var coarse_occupancy: Occupancy = try .init(gpa, &coarse.volume);
    defer coarse_occupancy.deinit(gpa);
    // Scaled about the centre of its base, (16, 0, 16), as a placement scales it.
    const scaled = [_]Volume{.{ .grid = small_occupancy.grid, .scale = 2, .shift = .{ -16, 0, -16 }, .depths = small_occupancy.depthSource() }};
    const shifted = [_]Volume{.{ .grid = coarse_occupancy.grid, .shift = .{ -16, 0, -16 }, .depths = coarse_occupancy.depthSource() }};
    var from_scaled = try build(gpa, testing.io, &scaled, 8, 2.5);
    defer from_scaled.deinit(gpa);
    var from_shifted = try build(gpa, testing.io, &shifted, 8, 2.5);
    defer from_shifted.deinit(gpa);
    try testing.expectEqualSlices([4]f32, from_shifted.positions, from_scaled.positions);
    try testing.expectEqualSlices([8]u32, from_shifted.corners, from_scaled.corners);
    try testing.expectEqualSlices(u32, from_shifted.blocks, from_scaled.blocks);
}

test "a turned volume's leaves cover its cloud, and few cells more" {
    const gpa = testing.allocator;
    var ball: Ball = try .init(gpa, 64, 24, 1);
    defer ball.deinit(gpa);
    var occupancy: Occupancy = try .init(gpa, &ball.volume);
    defer occupancy.deinit(gpa);
    var unturned = try build(gpa, testing.io, &alone(&occupancy), 2, 2.5);
    defer unturned.deinit(gpa);
    // Turned about the vertical through its centre, which leaves the ball where it was.
    const angle = std.math.degreesToRadians(30.0);
    const c: f32 = @cos(angle);
    const n: f32 = @sin(angle);
    const turned = [_]Volume{.{
        .grid = occupancy.grid,
        .turn = .{ c, n },
        .shift = .{ 32 - (c * 32 + n * 32), 0, 32 - (c * 32 - n * 32) },
        .depths = occupancy.depthSource(),
    }};
    var layout = try build(gpa, testing.io, &turned, 2, 2.5);
    defer layout.deinit(gpa);
    const n_cells = layout.cells;
    for (0..n_cells[2]) |z| for (0..n_cells[1]) |y| for (0..n_cells[0]) |x| {
        var centre: [3]f32 = undefined;
        for (&centre, [3]usize{ x, y, z }, layout.origin) |*at, i, o| at.* = o + (@as(f32, @floatFromInt(i)) + 0.5) * 2;
        if (Ball.length(centre, 0, 32) < 24) try testing.expect(layout.leafAt(.{ @intCast(x), @intCast(y), @intCast(z) }) != no_leaf);
    };
    const ratio = @as(f32, @floatFromInt(layout.positions.len)) / @as(f32, @floatFromInt(unturned.positions.len));
    try testing.expect(ratio > 0.8 and ratio < 1.5);
}

test "the GPU's depths, and so its layouts, are the CPU's" {
    const LayoutDepths = @import("LayoutDepths.zig");
    const DensityAtlas = @import("DensityAtlas.zig");
    const createTestDevice = @import("../gpu/test_gpu.zig").createTestDevice;
    const device = try createTestDevice();
    defer device.deinit();
    const gpa = testing.allocator;
    var ball: Ball = try .init(gpa, 64, 24, 1);
    defer ball.deinit(gpa);
    var occupancy: Occupancy = try .init(gpa, &ball.volume);
    defer occupancy.deinit(gpa);
    // Another volume comes first in the atlas, its cloud against the ball's texels, as
    // the bench packs them.
    var other_density = [_]f16{ 0, 1, 0.5, 0 };
    const other: DensityAtlas.Volume = try .init(gpa, .{ 2, 2, 1 }, &other_density);
    defer other.deinit(gpa);
    const encoded: DensityAtlas.Volume = try .init(gpa, ball.volume.size, ball.density);
    defer encoded.deinit(gpa);
    var origins: [2][3]u32 = undefined;
    const density: DensityAtlas = try .init(device, &.{ other, encoded }, &origins);
    defer density.deinit();
    var layout_depths: LayoutDepths = try .init(device, &ball.volume);
    defer layout_depths.deinit();
    try layout_depths.mark(density, origins[1]);
    const cpu = occupancy.depthSource();
    const on_gpu = layout_depths.source();
    for ([_]f32{ 2, 2.6, 3.3, 8 }) |h0| {
        var cells: [3]u32 = undefined;
        for (&cells, occupancy.grid.extent) |*n, extent| n.* = @intFromFloat(@ceil(extent / h0));
        // Cells from below the grid's corner, as a volume's that another's box extends.
        for ([_][3]f32{ occupancy.grid.min_corner, .{ -0.7, -1.3, 0 } }) |origin| {
            var expected = try cpu.measure(cpu.context, gpa, testing.io, h0, origin, cells);
            defer expected.deinit(gpa);
            var measured = try on_gpu.measure(on_gpu.context, gpa, testing.io, h0, origin, cells);
            defer measured.deinit(gpa);
            try testing.expectEqualSlices(bool, expected.occupied, measured.occupied);
            for (expected.occupied, expected.depth, measured.depth) |occupied, a, b| {
                if (occupied) try testing.expectEqual(a, b);
            }
        }
        var from_cpu = try build(gpa, testing.io, &alone(&occupancy), h0, 2.5);
        defer from_cpu.deinit(gpa);
        const gpu_volume = [_]Volume{.{ .grid = layout_depths.grid, .shift = @splat(0), .depths = on_gpu }};
        var from_gpu = try build(gpa, testing.io, &gpu_volume, h0, 2.5);
        defer from_gpu.deinit(gpa);
        try testing.expectEqualSlices([4]f32, from_cpu.positions, from_gpu.positions);
        try testing.expectEqualSlices([8]u32, from_cpu.corners, from_gpu.corners);
        try testing.expectEqualSlices(u32, from_cpu.blocks, from_gpu.blocks);
        try testing.expectEqualSlices(u32, from_cpu.pages, from_gpu.pages);
    }
}
