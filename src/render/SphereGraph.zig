//! The sphere-graph light's state on the GPU (shaders/clouds/sphere_graph.slang): the
//! spheres of the bench's procedural clouds in the bench frame and their cells,
//! both from the host as the clouds are placed (SphereCells.zig); what each frame's
//! solve (shaders/modes/cloud_bench_spheres.slang) writes for them, whose unknowns are
//! kept from frame to frame; and the method's two tables, the sun's correction and the
//! forward series. CloudBench.zig runs the kernels.

const SphereGraph = @This();

const std = @import("std");
const assert = std.debug.assert;
const gpu = @import("../gpu.zig");
const uniforms = @import("uniforms.zig");
const CloudBench = @import("CloudBench.zig");
const SphereCells = @import("SphereCells.zig");
const ProceduralCloud = @import("../assets/ProceduralCloud.zig");
const BillowTables = @import("../assets/BillowTables.zig");
const ErosionTables = @import("../assets/ErosionTables.zig");
const Laps = @import("../Laps.zig");

const log = std.log.scoped(.sphere_graph);

spheres: gpu.Buffer,
/// The clouds as their spheres and billows, for a march that reads no voxels
/// (shaders/clouds/sphere_density.slang): per cloud its record, and every cloud's
/// spheres in its own recipe frame, each with where its surface may lie; and both as
/// last uploaded.
clouds: gpu.Buffer,
cloud_spheres: gpu.Buffer,
/// Per cell of each cloud's grid over its recipe frame, where its list starts in
/// `cloud_lists` and how many spheres it holds, or a sphere that holds the cell and
/// `cell_full`; and the lists, the spheres whose surfaces may come within a cell's
/// edge of the cell, deepest about its centre first.
cloud_cells: gpu.Buffer,
cloud_lists: gpu.Buffer,
/// BillowTables' two, which that march reads the billows' noise from.
noise: gpu.Texture,
features: gpu.Texture,
/// ErosionTables' two, the coarse and the detail.
erosion: [2]gpu.Texture,
cloud_records: [cloud_count_max][cloud_values][4]f32,
cloud_placed: [sphere_count_max]PlacedSphere,
/// SphereCells' arrays, under the same names.
sphere_cells: gpu.Buffer,
cells: gpu.Buffer,
ranges: gpu.Buffer,
faces: gpu.Buffer,
exchange: gpu.Buffer,
points: gpu.Buffer,
/// Per deposit point, the sun's deposit rate there, and per cell what the frame gives
/// its equations: both written each frame.
rates: gpu.Buffer,
deposits: gpu.Buffer,
/// The unknowns: a sweep reads `solution[latest]` and writes the other.
solution: [2]gpu.Buffer,
latest: u1,
/// Whether the unknowns are zero, as when the cells have just been built.
cold: bool,
/// What the cells were built for, beyond the spheres.
transport: f64,
depth_cap: f64,
exchange_through: bool,
lists: gpu.Buffer,
sun_depths: gpu.Texture,
/// What `sun_depths` holds the bake of, where it holds one.
sun_depths_key: ?SunDepthsKey,
/// The sun's correction for the `walls` exchange, then for `through`.
sun_tables: [2]gpu.Texture,
series: gpu.Texture,
/// Filled by the first frame that solves.
series_baked: bool,
/// The spheres as last uploaded, of which `shared.counts[0]` are in use.
placed: [sphere_count_max][4]f32,
/// What the kernels share, as the shaders' `graph` holds it.
shared: uniforms.SphereGraphUniforms,

/// Every sphere of the clouds at most.
const sphere_count_max = 1024;
const cloud_count_max = uniforms.cloud_bench_volumes;
/// CLOUD_VALUES in shaders/clouds/sphere_density.slang.
const cloud_values = 5 + 2 * ProceduralCloud.pass_count;
/// A cloud's grid of sphere lists has this many cells along its longest axis at most.
const cloud_grid_cells_max = 64;
/// CELL_FULL in shaders/clouds/sphere_density.slang: a cell some sphere holds past
/// all the billows can take from it.
const cell_full = std.math.maxInt(u32);
/// A cloud's sphere in its recipe frame: xyz the centre and w the radius; then, as
/// distances from its surface, outward positive, the least and the most at which the
/// cloud's own surface may lie, and the least and the most the coarsest scale's shift
/// is held to.
const PlacedSphere = [2][4]f32;
/// The lists' elements at most, per cell on average: past them the cells are built
/// coarser.
const faces_per_cell = 48;
const exchanges_per_cell = 96;
const points_per_sphere = 3072;
/// GRAPH_LIST_LENGTH in shaders/clouds/sphere_graph.slang.
const list_length = 16;
pub const unknowns = SphereCells.unknown_rows;
/// Cells per axis of the grid of sphere lists at most.
const grid_cells_max = 96;
/// TABLE_NODES in shaders/clouds/sphere_light.slang.
const table_nodes = 24;
/// The sun's correction per exchange, written by python/clouds/sphere_graph_table.py:
/// f16, the transport depth towards the sun fastest, then the depth past the point,
/// the solve's value, and its slope.
const tables = [2][]const u8{ @embedFile("sphere_graph_sun_table_walls.f16"), @embedFile("sphere_graph_sun_table_through.f16") };
/// The forward series' texels over the optical depth and the angle.
pub const series_size = [2]u32{ 256, 128 };

comptime {
    for (tables) |table| assert(table.len == table_nodes * table_nodes * table_nodes * table_nodes * @sizeOf(f16));
}

/// What the map of the sun's depths is baked from, beyond the volumes' data and the
/// clouds' spheres: the sun, the bench's frame, the extinction, where the volumes lie,
/// and the map's own extent.
pub const SunDepthsKey = struct {
    sun_direction: [4]f32,
    turn: [4]f32,
    origin: [4]f32,
    extinction: f32,
    volume_count: u32,
    volumes: [uniforms.cloud_bench_volumes]uniforms.CloudBenchVolumeUniforms,
    shared: uniforms.SphereGraphUniforms,
};

/// A procedural cloud's spheres in its own frame, and where its volume lies; where
/// the cloud is a function of them alone, its `billows` and per sphere the coarsest's
/// `bands`, or with `erosion`, ProceduralCloud's, no billows and ErosionTables' reach
/// either way as each sphere's band.
pub const Cluster = struct {
    spheres: []const [4]f32,
    erosion: ?[3]f32,
    billows: ?[]const ProceduralCloud.Billow,
    bands: []const [2]f32,
    volume: uniforms.CloudBenchVolumeUniforms,
    scale: f32,
};

pub fn init(gpa: std.mem.Allocator, device: gpu.Device, sun_texels: u32, billow_tables: *const BillowTables, erosion_tables: *const ErosionTables) (gpu.Error || std.mem.Allocator.Error)!SphereGraph {
    const uploaded: gpu.Buffer.Usage = .{ .shader_resource = true, .copy_destination = true };
    const written: gpu.Buffer.Usage = .{ .shader_resource = true, .unordered_access = true };
    // Read back by `save`; the unknowns are also cleared from the host.
    const solved: gpu.Buffer.Usage = .{ .shader_resource = true, .unordered_access = true, .copy_source = true, .copy_destination = true };
    const cell_count = SphereCells.cell_count_max;
    const spheres = try initBuffer(device, sphere_count_max, [4]f32, .{ .shader_resource = true, .copy_source = true, .copy_destination = true }, "sphere graph spheres");
    errdefer spheres.deinit();
    const clouds = try initBuffer(device, cloud_count_max * cloud_values, [4]f32, uploaded, "sphere graph clouds");
    errdefer clouds.deinit();
    const cloud_spheres = try initBuffer(device, sphere_count_max, PlacedSphere, uploaded, "sphere graph cloud spheres");
    errdefer cloud_spheres.deinit();
    // Both grow as the clouds need (`placeClouds`).
    const cloud_cells = try initBuffer(device, 1, [2]u32, uploaded, "sphere graph cloud cells");
    errdefer cloud_cells.deinit();
    const cloud_lists = try initBuffer(device, 1, u32, uploaded, "sphere graph cloud lists");
    errdefer cloud_lists.deinit();
    const table_size: [3]u32 = @splat(BillowTables.size);
    const gradient_halves = try BillowTables.halves(gpa, billow_tables.gradient);
    defer gpa.free(gradient_halves);
    const noise = try CloudBench.uploadTexels(device, table_size, .rgba16_float, std.mem.sliceAsBytes(gradient_halves), .{ .shader_resource = true }, "sphere graph noise");
    errdefer noise.deinit();
    const feature_halves = try BillowTables.halves(gpa, billow_tables.features);
    defer gpa.free(feature_halves);
    const features = try CloudBench.uploadTexels(device, table_size, .rgba16_float, std.mem.sliceAsBytes(feature_halves), .{ .shader_resource = true }, "sphere graph features");
    errdefer features.deinit();
    var erosion: [2]gpu.Texture = undefined;
    var uploaded_erosion: usize = 0;
    errdefer for (erosion[0..uploaded_erosion]) |table| table.deinit();
    for (&erosion, [2][]const f32{ erosion_tables.coarse, erosion_tables.detail }) |*texture, table| {
        const table_halves = try ErosionTables.halves(gpa, table);
        defer gpa.free(table_halves);
        texture.* = try CloudBench.uploadTexels(device, @splat(ErosionTables.size), .r16_float, std.mem.sliceAsBytes(table_halves), .{ .shader_resource = true }, "sphere graph erosion");
        uploaded_erosion += 1;
    }
    const sphere_cells = try initBuffer(device, sphere_count_max, [4]u32, uploaded, "sphere graph sphere cells");
    errdefer sphere_cells.deinit();
    const cells = try initBuffer(device, cell_count * SphereCells.cell_values, [4]f32, .{ .shader_resource = true, .copy_source = true, .copy_destination = true }, "sphere graph cells");
    errdefer cells.deinit();
    const ranges = try initBuffer(device, cell_count * 8, u32, uploaded, "sphere graph ranges");
    errdefer ranges.deinit();
    // Both grow as the cells need (`place`).
    const faces = try initBuffer(device, SphereCells.face_values, [4]f32, uploaded, "sphere graph faces");
    errdefer faces.deinit();
    const exchange = try initBuffer(device, unknowns, [4]f32, uploaded, "sphere graph exchange");
    errdefer exchange.deinit();
    const points = try initBuffer(device, sphere_count_max * points_per_sphere, [4]f32, uploaded, "sphere graph points");
    errdefer points.deinit();
    const rates = try initBuffer(device, sphere_count_max * points_per_sphere, f32, written, "sphere graph rates");
    errdefer rates.deinit();
    const deposits = try initBuffer(device, cell_count * unknowns, [4]f32, solved, "sphere graph deposits");
    errdefer deposits.deinit();
    const solution_a = try initBuffer(device, cell_count * unknowns, [4]f32, solved, "sphere graph solution");
    errdefer solution_a.deinit();
    const solution_b = try initBuffer(device, cell_count * unknowns, [4]f32, solved, "sphere graph solution");
    errdefer solution_b.deinit();
    const lists = try initBuffer(device, grid_cells_max * grid_cells_max * grid_cells_max * list_length, u32, written, "sphere graph lists");
    errdefer lists.deinit();
    const sun_depths = try initSunDepths(device, sun_texels);
    errdefer sun_depths.deinit();
    var sun_tables: [2]gpu.Texture = undefined;
    var uploaded_tables: usize = 0;
    errdefer for (sun_tables[0..uploaded_tables]) |table| table.deinit();
    for (&sun_tables, tables) |*texture, table| {
        texture.* = try CloudBench.uploadTexels(device, .{ table_nodes, table_nodes, table_nodes * table_nodes }, .r16_float, table, .{ .shader_resource = true }, "sphere graph sun table");
        uploaded_tables += 1;
    }
    const series: gpu.Texture = try .init(device, .{
        .kind = .@"2d",
        .format = .r32_float,
        .width = series_size[0],
        .height = series_size[1],
        .depth_or_layers = 1,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "sphere graph series",
    });
    return .{
        .spheres = spheres,
        .clouds = clouds,
        .cloud_spheres = cloud_spheres,
        .cloud_cells = cloud_cells,
        .cloud_lists = cloud_lists,
        .noise = noise,
        .features = features,
        .erosion = erosion,
        // No cloud's record is all NaN, so the first frame uploads.
        .cloud_records = @splat(@splat(@splat(std.math.nan(f32)))),
        .cloud_placed = undefined,
        .sphere_cells = sphere_cells,
        .cells = cells,
        .ranges = ranges,
        .faces = faces,
        .exchange = exchange,
        .points = points,
        .rates = rates,
        .deposits = deposits,
        .solution = .{ solution_a, solution_b },
        .latest = 0,
        .cold = true,
        .transport = 0,
        .depth_cap = 0,
        .exchange_through = false,
        .lists = lists,
        .sun_depths = sun_depths,
        .sun_depths_key = null,
        .sun_tables = sun_tables,
        .series = series,
        .series_baked = false,
        .placed = undefined,
        .shared = .{ .counts = .{ 0, 0, sun_texels, 0 }, .grid_origin = @splat(0), .grid_cells = @splat(1), .bounds = @splat(0) },
    };
}

pub fn deinit(graph: *SphereGraph) void {
    graph.series.deinit();
    for (graph.sun_tables) |table| table.deinit();
    graph.sun_depths.deinit();
    graph.lists.deinit();
    for (graph.solution) |solution| solution.deinit();
    graph.deposits.deinit();
    graph.rates.deinit();
    graph.points.deinit();
    graph.exchange.deinit();
    graph.faces.deinit();
    graph.ranges.deinit();
    graph.cells.deinit();
    graph.sphere_cells.deinit();
    for (graph.erosion) |table| table.deinit();
    graph.features.deinit();
    graph.noise.deinit();
    graph.cloud_lists.deinit();
    graph.cloud_cells.deinit();
    graph.cloud_spheres.deinit();
    graph.clouds.deinit();
    graph.spheres.deinit();
    graph.* = undefined;
}

fn initBuffer(device: gpu.Device, count: u64, comptime Element: type, usage: gpu.Buffer.Usage, label: [*:0]const u8) gpu.Error!gpu.Buffer {
    return .init(device, .{ .size = count * @sizeOf(Element), .element_size = @sizeOf(Element), .usage = usage, .memory = .device, .label = label }, null);
}

fn initSunDepths(device: gpu.Device, texels: u32) gpu.Error!gpu.Texture {
    return .init(device, .{
        .kind = .@"3d",
        .format = .r16_float,
        .width = texels,
        .height = texels,
        .depth_or_layers = texels,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "sphere graph sun depths",
    });
}

/// Where the point `q` of a volume's own frame lies in the bench frame, the volume
/// scaled by `scale` about its pivot and turned and shifted as `volume` says
/// (shaders/shared/uniforms.slang's CloudBenchVolumeUniforms).
fn benchPosition(volume: *const uniforms.CloudBenchVolumeUniforms, scale: f32, q: [3]f32) [3]f32 {
    const pivot = [3]f32{ volume.turn[2], volume.grid_min[1], volume.turn[3] };
    var rel: [3]f32 = undefined;
    for (&rel, q, pivot) |*r, at, p| r.* = scale * (at - p);
    const c = volume.turn[0];
    const n = volume.turn[1];
    return .{
        c * rel[0] + n * rel[2] + pivot[0] + volume.shift[0],
        rel[1] + pivot[1] + volume.shift[1],
        c * rel[2] - n * rel[0] + pivot[2] + volume.shift[2],
    };
}

/// Places `clusters`' spheres in the bench frame and, where they have moved or the
/// cloud's transport extinction per bench unit or the cells' cap or `exchange_through` has changed, builds
/// their cells anew, uploads both and clears the unknowns; and sizes the grid of
/// sphere lists and the map of the sun's depths, of `sun_texels` per axis, over the
/// volumes' boxes. Spheres past `sphere_count_max` are left out. With `sphere_density`
/// the view's march reads the clouds from their spheres and billows, where every
/// cloud is a function of them alone.
pub fn place(
    graph: *SphereGraph,
    gpa: std.mem.Allocator,
    io: std.Io,
    device: gpu.Device,
    clusters: []const Cluster,
    sun_texels: u32,
    transport: f64,
    depth_cap: f64,
    exchange_through: bool,
    sphere_density: bool,
) (gpu.Error || std.mem.Allocator.Error)!void {
    var placed: [sphere_count_max][4]f32 = undefined;
    var count: u32 = 0;
    var radius_min: f32 = std.math.floatMax(f32);
    var low: [3]f32 = @splat(std.math.floatMax(f32));
    var high: [3]f32 = @splat(-std.math.floatMax(f32));
    for (clusters) |cluster| {
        for (cluster.spheres) |sphere| {
            if (count == sphere_count_max) break;
            const radius = cluster.scale * sphere[3];
            const centre = benchPosition(&cluster.volume, cluster.scale, sphere[0..3].*);
            placed[count] = .{ centre[0], centre[1], centre[2], radius };
            radius_min = @min(radius_min, radius);
            count += 1;
        }
        // The grid's corners as placed, which its minimum corner is scaled to already.
        const volume = cluster.volume;
        for (0..8) |bits| {
            var corner: [3]f32 = undefined;
            for (&corner, volume.grid_min[0..3], volume.grid_size[0..3], 0..) |*at, min, voxels, axis| {
                at.* = min + if (bits >> @intCast(axis) & 1 != 0) @as(f32, @floatFromInt(voxels)) * volume.grid_min[3] else 0;
            }
            for (&low, &high, benchPosition(&volume, 1, corner)) |*l, *h, at| {
                l.* = @min(l.*, at);
                h.* = @max(h.*, at);
            }
        }
    }
    var laps: Laps = .start(io);
    const analytic = try graph.placeClouds(gpa, device, clusters);
    laps.end("cloud lists");
    const moved = count != graph.shared.counts[0] or !std.mem.eql(u8, std.mem.sliceAsBytes(placed[0..count]), std.mem.sliceAsBytes(graph.placed[0..count]));
    const rebuilt = moved or transport != graph.transport or depth_cap != graph.depth_cap or exchange_through != graph.exchange_through;
    const resized = sun_texels != graph.shared.counts[2];
    var cell_count = graph.shared.counts[1];
    var point_count = graph.shared.counts[3];
    // Frames in flight may still read what either replaces.
    if (rebuilt or resized) try device.waitIdle();
    if (rebuilt) {
        var cap = depth_cap;
        var cells = try SphereCells.build(gpa, io, placed[0..count], transport, cap, exchange_through);
        while (cells.faces.len > SphereCells.cell_count_max * faces_per_cell or cells.exchange.len > SphereCells.cell_count_max * exchanges_per_cell) {
            cells.deinit(gpa);
            cap *= 2;
            cells = try SphereCells.build(gpa, io, placed[0..count], transport, cap, exchange_through);
        }
        defer cells.deinit(gpa);
        laps.end("cells");
        try graph.spheres.upload(device, 0, std.mem.sliceAsBytes(placed[0..count]));
        inline for (.{ "faces", "exchange" }) |name| {
            const buffer = &@field(graph, name);
            const size = std.mem.sliceAsBytes(@field(cells, name)).len;
            if (size > buffer.size) {
                const grown = try initBuffer(device, size / @sizeOf([4]f32), [4]f32, .{ .shader_resource = true, .copy_destination = true }, "sphere graph " ++ name);
                buffer.deinit();
                buffer.* = grown;
            }
        }
        inline for (.{ "sphere_cells", "cells", "ranges", "faces", "exchange", "points" }) |name| {
            const bytes = std.mem.sliceAsBytes(@field(cells, name));
            if (bytes.len > 0) try @field(graph, name).upload(device, 0, bytes);
        }
        const zeros = try gpa.alloc(u8, cells.cells.len * unknowns * @sizeOf([4]f32));
        defer gpa.free(zeros);
        @memset(zeros, 0);
        if (zeros.len > 0) try graph.solution[graph.latest].upload(device, 0, zeros);
        graph.cold = true;
        graph.placed = placed;
        graph.transport = transport;
        graph.depth_cap = depth_cap;
        graph.exchange_through = exchange_through;
        cell_count = @intCast(cells.cells.len);
        point_count = @intCast(cells.points.len);
        laps.end("upload");
        var text: [Laps.text_len]u8 = undefined;
        log.info("{d} cells of {d} spheres, {d} faces, {d} exchanges, {d} deposit points: {s}", .{ cells.cells.len, count, cells.faces.len, cells.exchange.len, cells.points.len, laps.write(&text) });
    }
    if (resized) {
        const sun_depths = try initSunDepths(device, sun_texels);
        graph.sun_depths.deinit();
        graph.sun_depths = sun_depths;
        graph.sun_depths_key = null;
    }
    var extent_max: f32 = 0;
    var diagonal_squared: f32 = 0;
    for (low, high) |l, h| {
        extent_max = @max(extent_max, h - l);
        diagonal_squared += (h - l) * (h - l);
    }
    // Cells half as wide as the smallest sphere, at which the default cloud's longest
    // list takes 14 of the lists' 16 places.
    const edge = @max(0.5 * radius_min, extent_max / grid_cells_max);
    var cells: [4]u32 = @splat(0);
    for (cells[0..3], low, high) |*n, l, h| n.* = std.math.clamp(@as(u32, @intFromFloat(@ceil((h - l) / edge))), 1, grid_cells_max);
    cells[3] = @intFromBool(sphere_density and analytic);
    graph.shared = .{
        .counts = .{ count, cell_count, sun_texels, point_count },
        .grid_origin = .{ low[0], low[1], low[2], edge },
        .grid_cells = cells,
        .bounds = .{ 0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1]), 0.5 * (low[2] + high[2]), 0.5 * @sqrt(diagonal_squared) },
    };
}

/// A cloud's grid of sphere lists over its recipe frame.
const CloudGrid = struct {
    low: [3]f32,
    edge: f32,
    size: [3]u32,

    fn init(spheres: []const PlacedSphere) CloudGrid {
        var low: [3]f32 = @splat(std.math.floatMax(f32));
        var high: [3]f32 = @splat(-std.math.floatMax(f32));
        var radius_min = std.math.floatMax(f32);
        for (spheres) |sphere| {
            const reach = sphere[0][3] + sphere[1][1];
            for (&low, &high, sphere[0][0..3]) |*l, *h, c| {
                l.* = @min(l.*, c - reach);
                h.* = @max(h.*, c + reach);
            }
            radius_min = @min(radius_min, sphere[0][3]);
        }
        var extent_max: f32 = 0;
        for (low, high) |l, h| extent_max = @max(extent_max, h - l);
        // Cells the size of the smallest sphere, or as many as the grid may have.
        const edge = @max(radius_min, extent_max / cloud_grid_cells_max);
        var size: [3]u32 = undefined;
        for (&size, low, high) |*n, l, h| n.* = @max(1, @as(u32, @intFromFloat(@ceil((h - l) / edge))));
        return .{ .low = low, .edge = edge, .size = size };
    }

    /// Appends the grid's cells and their lists.
    fn build(grid: CloudGrid, gpa: std.mem.Allocator, spheres: []const PlacedSphere, cells: *std.ArrayList([2]u32), lists: *std.ArrayList(u32)) std.mem.Allocator.Error!void {
        const Listed = struct { distance: f32, sphere: u32 };
        var listed: std.ArrayList(Listed) = .empty;
        defer listed.deinit(gpa);
        const half_diagonal = 0.5 * @sqrt(3.0) * grid.edge;
        for (0..grid.size[2]) |z| for (0..grid.size[1]) |y| for (0..grid.size[0]) |x| {
            listed.clearRetainingCapacity();
            const at = [3]usize{ x, y, z };
            var full: ?u32 = null;
            for (spheres, 0..) |sphere, index| {
                var squared: f32 = 0;
                for (at, grid.low, sphere[0][0..3]) |cell, low, c| {
                    const d = low + (@as(f32, @floatFromInt(cell)) + 0.5) * grid.edge - c;
                    squared += d * d;
                }
                const distance = @sqrt(squared) - sphere[0][3];
                if (distance + half_diagonal < sphere[1][0]) {
                    full = @intCast(index);
                    break;
                }
                // With a cell's edge to spare: no sphere left out comes nearer.
                if (distance - half_diagonal <= sphere[1][1] + grid.edge) try listed.append(gpa, .{ .distance = distance, .sphere = @intCast(index) });
            }
            if (full) |holder| {
                try cells.append(gpa, .{ holder, cell_full });
                continue;
            }
            std.mem.sortUnstable(Listed, listed.items, {}, struct {
                fn deeper(_: void, a: Listed, b: Listed) bool {
                    return a.distance < b.distance;
                }
            }.deeper);
            try cells.append(gpa, .{ @intCast(lists.items.len), @intCast(listed.items.len) });
            for (listed.items) |entry| try lists.append(gpa, entry.sphere);
        };
    }
};

/// Replaces `buffer` by one of `size` bytes where it holds fewer.
fn reserve(buffer: *gpu.Buffer, device: gpu.Device, size: u64, label: [*:0]const u8) gpu.Error!void {
    if (size <= buffer.size) return;
    const grown = try initBuffer(device, size / @sizeOf(u32), u32, .{ .shader_resource = true, .copy_destination = true }, label);
    buffer.deinit();
    buffer.* = grown;
}

/// Uploads the clouds' records, their spheres in each one's recipe frame and their
/// grids of sphere lists where the records or the spheres have changed. Whether every
/// cloud is a function of its spheres and billows.
fn placeClouds(graph: *SphereGraph, gpa: std.mem.Allocator, device: gpu.Device, clusters: []const Cluster) (gpu.Error || std.mem.Allocator.Error)!bool {
    var records: [cloud_count_max][cloud_values][4]f32 = @splat(@splat(@splat(0)));
    var grids: [cloud_count_max]?CloudGrid = @splat(null);
    var placed: [sphere_count_max]PlacedSphere = undefined;
    var count: u32 = 0;
    var cell_count: u32 = 0;
    var analytic = clusters.len > 0;
    for (clusters, records[0..clusters.len], grids[0..clusters.len]) |cluster, *record, *grid| {
        const first = count;
        for (cluster.spheres) |sphere| {
            if (count == sphere_count_max) break;
            placed[count] = @splat(@splat(0));
            for (&placed[count][0], sphere) |*out, value| out.* = value / ProceduralCloud.unit;
            count += 1;
        }
        const origin = benchPosition(&cluster.volume, cluster.scale, .{ 0, 0, 0 });
        record[0] = .{ origin[0], origin[1], origin[2], 1.0 / (cluster.scale * ProceduralCloud.unit) };
        record[1] = .{ cluster.volume.turn[0], cluster.volume.turn[1], @bitCast(first), @bitCast(count - first) };
        const billows = cluster.billows orelse {
            analytic = false;
            continue;
        };
        record[2] = .{ @bitCast(@as(u32, @intCast(billows.len))), ProceduralCloud.voxel, if (cluster.erosion != null) ErosionTables.reach else 0, 0 };
        if (cluster.erosion) |offset| {
            record[5] = .{ offset[0], offset[1], offset[2], ErosionTables.coarse_period };
            record[6] = .{ ErosionTables.detail_period, ErosionTables.detail_reach, 0, 0 };
        }
        // What the scales past the coarsest may add to its band, with the surface's fall.
        var rest: f32 = 0.5 * ProceduralCloud.voxel;
        for (billows, 0..) |billow, index| {
            record[5 + 2 * index] = .{ billow.amplitude, billow.element_size, billow.low, billow.high };
            record[6 + 2 * index] = .{ billow.mean, @bitCast(billow.seed), 0, 0 };
            if (index > 0) rest += billow.amplitude;
        }
        for (placed[first..count], cluster.bands[0 .. count - first]) |*sphere, band| sphere[1] = .{ band[0] - rest, band[1] + rest, band[0], band[1] };
        grid.* = .init(placed[first..count]);
        record[3] = .{ grid.*.?.low[0], grid.*.?.low[1], grid.*.?.low[2], 1.0 / grid.*.?.edge };
        record[4] = .{ @bitCast(grid.*.?.size[0]), @bitCast(grid.*.?.size[1]), @bitCast(grid.*.?.size[2]), @bitCast(cell_count) };
        cell_count += grid.*.?.size[0] * grid.*.?.size[1] * grid.*.?.size[2];
    }
    const records_bytes = std.mem.sliceAsBytes(records[0..clusters.len]);
    const placed_bytes = std.mem.sliceAsBytes(placed[0..count]);
    if (std.mem.eql(u8, records_bytes, std.mem.sliceAsBytes(graph.cloud_records[0..clusters.len])) and
        std.mem.eql(u8, placed_bytes, std.mem.sliceAsBytes(graph.cloud_placed[0..count]))) return analytic;
    var cells: std.ArrayList([2]u32) = .empty;
    defer cells.deinit(gpa);
    var lists: std.ArrayList(u32) = .empty;
    defer lists.deinit(gpa);
    for (grids[0..clusters.len], records[0..clusters.len]) |maybe_grid, record| {
        const grid = maybe_grid orelse continue;
        const first: u32 = @bitCast(record[1][2]);
        const sphere_count: u32 = @bitCast(record[1][3]);
        try grid.build(gpa, placed[first..][0..sphere_count], &cells, &lists);
    }
    log.info("{d} clouds as spheres: {d} spheres, {d} cells, {d} listed", .{ clusters.len, count, cells.items.len, lists.items.len });
    // Frames in flight may still read what these replace.
    try device.waitIdle();
    if (records_bytes.len > 0) try graph.clouds.upload(device, 0, records_bytes);
    if (placed_bytes.len > 0) try graph.cloud_spheres.upload(device, 0, placed_bytes);
    const cells_bytes = std.mem.sliceAsBytes(cells.items);
    const lists_bytes = std.mem.sliceAsBytes(lists.items);
    try reserve(&graph.cloud_cells, device, cells_bytes.len, "sphere graph cloud cells");
    try reserve(&graph.cloud_lists, device, lists_bytes.len, "sphere graph cloud lists");
    if (cells_bytes.len > 0) try graph.cloud_cells.upload(device, 0, cells_bytes);
    if (lists_bytes.len > 0) try graph.cloud_lists.upload(device, 0, lists_bytes);
    graph.cloud_records = records;
    graph.cloud_placed = placed;
    graph.sun_depths_key = null;
    return analytic;
}

/// Writes the solve as the last frame left it to `path`, for validation
/// (python/clouds/sphere_graph_solve.py): little-endian, the counts of spheres and of
/// cells as u32s, the spheres, 4 floats each, and then per cell SphereCells'
/// `cell_values` times 4 floats of the cell, then `unknowns` times 4 of what the frame
/// gave its unknowns and as many of the unknowns. Blocks until the GPU is done.
pub fn save(graph: *const SphereGraph, gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, device: gpu.Device) !void {
    try device.waitIdle();
    const counts = [2]u32{ graph.shared.counts[0], graph.shared.counts[1] };
    const Row = extern struct { cell: [SphereCells.cell_values][4]f32, deposits: [unknowns][4]f32, unknowns: [unknowns][4]f32 };
    const cells = try gpa.alloc([SphereCells.cell_values][4]f32, counts[1]);
    defer gpa.free(cells);
    const deposits = try gpa.alloc([unknowns][4]f32, counts[1]);
    defer gpa.free(deposits);
    const solution = try gpa.alloc([unknowns][4]f32, counts[1]);
    defer gpa.free(solution);
    try graph.cells.read(device, 0, std.mem.sliceAsBytes(cells));
    try graph.deposits.read(device, 0, std.mem.sliceAsBytes(deposits));
    try graph.solution[graph.latest].read(device, 0, std.mem.sliceAsBytes(solution));
    const spheres = std.mem.sliceAsBytes(graph.placed[0..counts[0]]);
    const bytes = try gpa.alloc(u8, @sizeOf(@TypeOf(counts)) + spheres.len + counts[1] * @sizeOf(Row));
    defer gpa.free(bytes);
    @memcpy(bytes[0..@sizeOf(@TypeOf(counts))], std.mem.asBytes(&counts));
    @memcpy(bytes[@sizeOf(@TypeOf(counts))..][0..spheres.len], spheres);
    for (std.mem.bytesAsSlice(Row, bytes[@sizeOf(@TypeOf(counts)) + spheres.len ..]), cells, deposits, solution) |*row, cell, deposit, solved| {
        row.* = .{ .cell = cell, .deposits = deposit, .unknowns = solved };
    }
    try dir.writeFile(io, .{ .sub_path = path, .data = bytes });
}
