//! Samples for fitting a network to the clouds' light
//! (shaders/modes/cloud_network.slang): points of a frame's clouds, what a network
//! might read about each, and the light there as paths traced from it find it, summed
//! over as many frames as are rendered, then written for
//! python/clouds/light_network.

const LightNetwork = @This();

const std = @import("std");
const gpu = @import("../../gpu.zig");
const uniforms = @import("../uniforms.zig");
const CloudBench = @import("../CloudBench.zig");
const Spheres = @import("Spheres.zig");

shared: uniforms.LightNetworkUniforms,
samples: gpu.Buffer,
tally: gpu.Buffer,
points: CloudBench.Kernel,
paths: CloudBench.Kernel,
/// The network, and the kernel that writes its light into the bricks.
weights: gpu.Buffer,
light_kernels: [light_steps.len]CloudBench.Kernel,
/// The nodes the network lights in a frame, how many they are, and the groups that
/// light them.
nodes: gpu.Buffer,
node_cursor: gpu.Buffer,
node_arguments: gpu.Buffer,
/// The ways (shaders/modes/cloud_ways.slang): the slots' bricks' depths along every
/// way, those where the rays leave the bricks, the first ray of each brick, the rays
/// that are read and the whole depth of each.
way_depths: gpu.Texture,
way_leaving: gpu.Texture,
way_first: gpu.Buffer,
way_rays: gpu.Texture,
way_kernels: [way_steps.len]CloudBench.Kernel,
/// The kernel that traces paths from the nodes and writes their light into the bricks,
/// and how many frames it has.
truth_bricks: CloudBench.Kernel,
truth_frames: u32,
/// The rays along a side of a way's lattice, and the lattices: a cascade's of a way.
way_side: u32,
way_layers: u32,
/// The samples the buffers have room for.
capacity: u32,
/// Whether the points of the samples asked for are drawn yet.
drawn: bool,
/// The paths each frame traces from every sample, in `dispatches` dispatches.
paths_each: u32,
dispatches: u32,

/// SAMPLE_VALUES and TALLY_VALUES in shaders/modes/cloud_network.slang.
pub const sample_values = 574;
pub const tally_values = 47;

/// NETWORK_INPUTS, NETWORK_WIDTH, NETWORK_LAYERS and NETWORK_OUTPUTS in
/// shaders/clouds/light_network.slang, and the floats of the network they make: the
/// inputs' means and scales, then every layer's weights and biases.
const inputs = 59;
const width = 64;
const layers = 3;
const outputs = 4;
pub const weight_count = 2 * inputs + (inputs + 1) * width + (layers - 1) * (width + 1) * width + (width + 1) * outputs;
/// The network as python/clouds/light_network/export.py wrote it.
const default_weights = @embedFile("light_network.f32");

comptime {
    std.debug.assert(default_weights.len == weight_count * @sizeOf(f32));
}

/// WAY_COUNT, WAY_SAMPLES and WAY_RAY_MARGIN in shaders/clouds/light_network.slang.
const way_count = 26;
const way_samples = 4;
const way_ray_margin = 3;
/// shaders/modes/cloud_ways.slang's entries in the order they run, a group to a slot
/// of the bricks' pool or a thread to a ray of a lattice.
const way_steps = [_]struct { entry: [*:0]const u8, over: enum { slots, rays }, lap: []const u8 }{
    .{ .entry = "mark_ways", .over = .slots, .lap = "ways: mark" },
    .{ .entry = "trace_ways", .over = .rays, .lap = "ways: rays" },
    .{ .entry = "plane_ways", .over = .slots, .lap = "ways: planes" },
};

/// shaders/modes/cloud_network.slang's entries that light the bricks, in the order they
/// run: a group to a slot of the bricks' pool, one group, or the groups `count_nodes`
/// counted. BRICK_NODES there is the nodes a slot lists at most.
const light_steps = [_]struct { entry: [*:0]const u8, over: enum { slots, one, nodes }, lap: ?[]const u8 }{
    .{ .entry = "list_nodes", .over = .slots, .lap = null },
    .{ .entry = "count_nodes", .over = .one, .lap = "network: list" },
    .{ .entry = "network_light_nodes", .over = .nodes, .lap = "network: nodes" },
    .{ .entry = "share_nodes", .over = .slots, .lap = "network: share" },
};
const brick_nodes = 27;

/// The bricks the ways are made over (clouds/BrickMap.zig's `Settings`).
pub const Bricks = struct { bricks: u32, cascades: u32, pool_side: u32, pool_depth: u32 };

pub const Global = enum {
    network,
    network_samples,
    network_tally,
    network_weights,
    network_nodes,
    network_cursor,
    network_arguments,
    way_depths,
    way_depths_target,
    way_leaving_target,
    way_first,
    way_first_target,
    way_rays_target,
};
/// The paths a frame traces from every node where the bricks' light is the paths' own.
const truth_paths = 16;
pub const Params = std.EnumArray(Global, ?gpu.Kernel.Param);

/// What a run of samples asks for.
pub const Request = struct {
    samples: u32,
    seed: u32,
    /// Paths a sample traces in each of a frame's `dispatches`.
    paths_each: u32 = 16,
    dispatches: u32 = 4,
};

pub fn findParams(kernel: gpu.Kernel) gpu.Kernel.LayoutError!Params {
    var params: Params = undefined;
    inline for (comptime std.enums.values(Global)) |global| params.set(global, try kernel.paramOptional(@tagName(global)));
    if (params.get(.network) != null) try kernel.checkLayout(uniforms.LightNetworkUniforms, "network");
    return params;
}

pub fn init(device: gpu.Device, capacity: u32, bricks: Bricks) gpu.Kernel.LayoutError!LightNetwork {
    const samples = try initBuffer(device, @as(u64, capacity) * sample_values, "network samples");
    errdefer samples.deinit();
    const tally = try initBuffer(device, @as(u64, capacity) * tally_values, "network tally");
    errdefer tally.deinit();
    const points: CloudBench.Kernel = try .init(device, "modes/cloud_network", "network_points", &.{});
    errdefer points.deinit();
    const paths: CloudBench.Kernel = try .init(device, "modes/cloud_network", "network_paths", &.{});
    errdefer paths.deinit();
    const weights: gpu.Buffer = try .init(device, .{
        .size = default_weights.len,
        .element_size = @sizeOf(f32),
        .usage = .{ .shader_resource = true, .copy_destination = true },
        .memory = .device,
        .label = "network weights",
    }, default_weights);
    errdefer weights.deinit();
    var light_kernels: [light_steps.len]CloudBench.Kernel = undefined;
    var lighting: usize = 0;
    errdefer for (light_kernels[0..lighting]) |kernel| kernel.deinit();
    for (&light_kernels, light_steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_network", step.entry, &.{});
        lighting += 1;
    }
    const slots = @as(u64, bricks.pool_side) * bricks.pool_side * bricks.pool_depth;
    const nodes = try initCounts(device, slots * brick_nodes, false, null, "network nodes");
    errdefer nodes.deinit();
    // `count_nodes` empties the list for the frame after; the first frame's starts so.
    const node_cursor = try initCounts(device, 2, false, std.mem.asBytes(&[2]u32{ 0, 0 }), "network node cursor");
    errdefer node_cursor.deinit();
    const node_arguments = try initCounts(device, 3, true, null, "network node arguments");
    errdefer node_arguments.deinit();
    const way_depths = try initWayDepths(device, bricks, "network way depths");
    errdefer way_depths.deinit();
    const way_leaving = try initWayDepths(device, bricks, "network way depths, leaving");
    errdefer way_leaving.deinit();
    const way_first: gpu.Buffer = try .init(device, .{
        .size = slots * way_count * @sizeOf(u32),
        .element_size = @sizeOf(u32),
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .memory = .device,
        .label = "network ways' firsts",
    }, null);
    errdefer way_first.deinit();
    // A cascade's box spans its bricks times the root of three across a way at most.
    const way_side: u32 = @intFromFloat(@ceil(@as(f32, @floatFromInt(bricks.bricks)) * @sqrt(@as(f32, 3.0)) + 2 * way_ray_margin));
    const way_layers = bricks.cascades * way_count;
    const way_rays: gpu.Texture = try .init(device, .{
        .kind = .@"2d_array",
        .format = .rgba16_float,
        .width = way_side,
        .height = way_side,
        .depth_or_layers = way_layers,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "network way rays",
    });
    errdefer way_rays.deinit();
    var way_kernels: [way_steps.len]CloudBench.Kernel = undefined;
    var compiled: usize = 0;
    errdefer for (way_kernels[0..compiled]) |kernel| kernel.deinit();
    for (&way_kernels, way_steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_ways", step.entry, &.{});
        compiled += 1;
    }
    const truth_bricks: CloudBench.Kernel = try .init(device, "modes/cloud_network", "network_truth_bricks", &.{});
    return .{
        .truth_bricks = truth_bricks,
        .truth_frames = 0,
        .shared = .{ .counts = @splat(0) },
        .samples = samples,
        .tally = tally,
        .points = points,
        .paths = paths,
        .weights = weights,
        .light_kernels = light_kernels,
        .nodes = nodes,
        .node_cursor = node_cursor,
        .node_arguments = node_arguments,
        .way_depths = way_depths,
        .way_leaving = way_leaving,
        .way_first = way_first,
        .way_rays = way_rays,
        .way_kernels = way_kernels,
        .way_side = way_side,
        .way_layers = way_layers,
        .capacity = capacity,
        .drawn = true,
        .paths_each = 0,
        .dispatches = 0,
    };
}

/// A pool of WAY_SAMPLES by WAY_SAMPLES depths a slot and way.
fn initWayDepths(device: gpu.Device, bricks: Bricks, label: [*:0]const u8) gpu.Error!gpu.Texture {
    return .init(device, .{
        .kind = .@"3d",
        .format = .rg16_float,
        .width = bricks.pool_side * way_samples,
        .height = bricks.pool_side * way_samples,
        .depth_or_layers = bricks.pool_depth * way_count,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = label,
    });
}

/// Makes the ways' depths of the bricks whose slots `slot_groups` counts.
pub fn makeWays(network: *const LightNetwork, bench_run: CloudBench.Run, slot_groups: gpu.Buffer) gpu.Error!void {
    for (network.way_kernels, way_steps) |kernel, step| {
        switch (step.over) {
            .slots => try bench_run.dispatchIndirect(kernel, slot_groups, 0),
            .rays => try bench_run.dispatch(kernel, kernel.groups(.{ network.way_side, network.way_side, network.way_layers })),
        }
        try bench_run.lap(step.lap);
    }
}

/// The network's light at the nodes of every brick whose slot `slot_groups` counts,
/// once the frame's bricks and their sun depths are made.
/// With `walked` every direction is walked from each node, the ways' depths unread.
pub fn lightBricks(network: *LightNetwork, bench_run: CloudBench.Run, slot_groups: gpu.Buffer, walked: bool) gpu.Error!void {
    const asked = network.shared.counts[1];
    network.shared.counts[1] = @intFromBool(walked);
    defer network.shared.counts[1] = asked;
    for (network.light_kernels, light_steps) |kernel, step| {
        switch (step.over) {
            .slots => try bench_run.dispatchIndirect(kernel, slot_groups, 0),
            .one => try bench_run.dispatch(kernel, .{ 1, 1, 1 }),
            .nodes => try bench_run.dispatchIndirect(kernel, network.node_arguments, 0),
        }
        if (step.lap) |lap| try bench_run.lap(lap);
    }
}

/// Paths from the nodes of every brick whose slot `slot_groups` counts, and their
/// light into the bricks, each frame's paths its own.
pub fn truthBricks(network: *LightNetwork, bench_run: CloudBench.Run, slot_groups: gpu.Buffer) gpu.Error!void {
    const asked = network.shared.counts;
    network.shared.counts = .{ asked[0], network.truth_frames, truth_paths, asked[3] };
    defer network.shared.counts = asked;
    try bench_run.dispatchIndirect(network.truth_bricks, slot_groups, 0);
    network.truth_frames += 1;
    try bench_run.lap("network: truth");
}

/// Replaces the network with `bytes`, export.py's.
pub fn setWeights(network: *const LightNetwork, device: gpu.Device, bytes: []const u8) !void {
    if (bytes.len != default_weights.len) return error.InvalidWeights;
    try device.waitIdle();
    try network.weights.upload(device, 0, bytes);
}

/// Counts the kernels write.
fn initCounts(device: gpu.Device, elements: u64, indirect_arguments: bool, initial: ?[]const u8, label: [*:0]const u8) gpu.Error!gpu.Buffer {
    return .init(device, .{
        .size = elements * @sizeOf(u32),
        .element_size = @sizeOf(u32),
        .usage = .{ .shader_resource = true, .unordered_access = true, .indirect_arguments = indirect_arguments },
        .memory = .device,
        .label = label,
    }, initial);
}

fn initBuffer(device: gpu.Device, elements: u64, label: [*:0]const u8) gpu.Error!gpu.Buffer {
    return .init(device, .{
        .size = elements * @sizeOf(f32),
        .element_size = @sizeOf(f32),
        .usage = .{ .shader_resource = true, .unordered_access = true, .copy_source = true },
        .memory = .device,
        .label = label,
    }, null);
}

pub fn deinit(network: LightNetwork) void {
    network.truth_bricks.deinit();
    for (network.way_kernels) |kernel| kernel.deinit();
    network.way_rays.deinit();
    network.way_first.deinit();
    network.way_leaving.deinit();
    network.way_depths.deinit();
    network.node_arguments.deinit();
    network.node_cursor.deinit();
    network.nodes.deinit();
    for (network.light_kernels) |kernel| kernel.deinit();
    network.weights.deinit();
    network.paths.deinit();
    network.points.deinit();
    network.tally.deinit();
    network.samples.deinit();
}

/// Has the frames from the next on draw `request`'s samples anew and trace their paths.
pub fn ask(network: *LightNetwork, request: Request) void {
    std.debug.assert(request.samples <= network.capacity);
    network.shared.counts = .{ request.samples, 0, request.paths_each, request.seed };
    network.paths_each = request.paths_each;
    network.dispatches = request.dispatches;
    network.drawn = false;
}

/// A frame's share of the samples' work, once the frame's bricks and light are made.
pub fn run(network: *LightNetwork, bench_run: CloudBench.Run) gpu.Error!void {
    const count = network.shared.counts[0];
    if (count == 0) return;
    if (!network.drawn) {
        try bench_run.dispatch(network.points, network.points.groups(Spheres.rows(count)));
        network.drawn = true;
        try bench_run.lap("network: points");
    }
    for (0..network.dispatches) |_| {
        try bench_run.dispatch(network.paths, network.paths.groups(Spheres.rows(count)));
        network.shared.counts[1] += 1;
    }
    try bench_run.lap("network: paths");
}

/// The paths every sample has traced so far.
pub fn pathCount(network: *const LightNetwork) u64 {
    return @as(u64, network.shared.counts[1]) * network.paths_each;
}

/// Writes the samples and their paths' sums to `path`, after `header`.
pub fn save(network: *const LightNetwork, gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, device: gpu.Device, header: []const u8) !void {
    try device.waitIdle();
    const count: u64 = network.shared.counts[0];
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(gpa);
    try bytes.appendSlice(gpa, header);
    for ([_]struct { source: gpu.Buffer, size: u64 }{
        .{ .source = network.samples, .size = count * sample_values * @sizeOf(f32) },
        .{ .source = network.tally, .size = count * tally_values * @sizeOf(f32) },
    }) |part| {
        const start = bytes.items.len;
        try bytes.resize(gpa, start + part.size);
        try part.source.read(device, 0, bytes.items[start..]);
    }
    try dir.writeFile(io, .{ .sub_path = path, .data = bytes.items });
}

pub fn resource(network: *const LightNetwork, global: Global) gpu.CommandList.Binding.Resource {
    return switch (global) {
        .network => .{ .data = std.mem.asBytes(&network.shared) },
        .network_samples => .{ .buffer = network.samples },
        .network_tally => .{ .buffer = network.tally },
        .network_weights => .{ .buffer = network.weights },
        .network_nodes => .{ .buffer = network.nodes },
        .network_cursor => .{ .buffer = network.node_cursor },
        .network_arguments => .{ .buffer = network.node_arguments },
        .way_depths, .way_depths_target => .{ .texture = network.way_depths },
        .way_leaving_target => .{ .texture = network.way_leaving },
        .way_first, .way_first_target => .{ .buffer = network.way_first },
        .way_rays_target => .{ .texture = network.way_rays },
    };
}
