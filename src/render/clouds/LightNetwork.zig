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
/// The corners the network lights in a frame, how many they are, and the groups of the
/// kernels over them.
nodes: gpu.Buffer,
node_cursor: gpu.Buffer,
node_arguments: gpu.Buffer,
/// The ways (shaders/modes/cloud_ways.slang): what every way holds at the corners of
/// the slots' bricks, and the lines of the ways' lattices that are to be traced.
way_corners: gpu.Texture,
way_marks: gpu.Texture,
list_kernels: [list_steps.len]CloudBench.Kernel,
way_kernels: [way_steps.len]CloudBench.Kernel,
/// The kernel that traces paths from the nodes and writes their light into the bricks,
/// and how many frames it has.
truth_bricks: CloudBench.Kernel,
truth_frames: u32,
/// The lines along a side of a way's lattice, and the lattices: a cascade's of a way.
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
pub const sample_values = 1137 + 4 + 2 * 192 + 1;
pub const tally_values = 52 + sky_nodes;
/// SKY_NODES in shaders/clouds/bench_frame.slang.
pub const sky_nodes = 42;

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

/// VIEW_ONWARD_ARRIVALS in shaders/clouds/view_network.slang.
const view_onward_arrivals = 2;
/// VIEW_INPUTS, VIEW_WIDTH, VIEW_LAYERS and VIEW_SUN_DEPTHS in
/// shaders/clouds/view_network.slang, and the floats of the network they make, as
/// train_view.py's `ViewNetwork.export` lays them out: the inputs' means and scales, the
/// trunk's layers, the sky's nodes, the sun's head (from the trunk, the two depths and the
/// stencil) and the sun, each weights by rows then biases.
const view_inputs = network_own + 2 + view_stencil + stencil_directions + 2 + view_onward_arrivals;
const view_width = 64;
const view_layers = 3;
const view_sun_depths = 2;
/// VIEW_SUN_ARRIVALS in shaders/clouds/view_network.slang.
const view_sun_arrivals = 2;
/// What the sun's head reads as floats: the depths, then the arrivals.
const view_sun_floats = view_sun_depths + view_sun_arrivals;
pub const view_weight_count = 2 * view_inputs + (view_inputs + 1) * view_width + (view_layers - 1) * (view_width + 1) * view_width + (view_width + 1) * sky_nodes + (view_width + view_sun_floats + view_stencil + 1) * view_width + view_width + 1;
/// The view network as python/clouds/light_network/train_view.py wrote it, fitted to the
/// sun's depths walked to the bricks' sun planes.
const default_view_weights = @embedFile("view_network.f32");
/// The view network fitted to narrow taps from the bricks' mips (CLOUD_BENCH_NARROW_MIPS).
const mips_view_weights = @embedFile("view_network_mip_taps.f32");
/// The view network fitted to the sun's depths from one trace per cascade
/// (CLOUD_BENCH_SUN_TRACE), whose blur the default one reads as light at narrow taps.
const traced_view_weights = @embedFile("view_network_traced_sun.f32");

/// Standalone GPU weights buffer for the view network (shaders/clouds/view_network.slang)
/// plus tiny placeholders for the unused `light_network.slang` globals imported alongside it,
/// so default view-network rendering never compiles or allocates `LightNetwork`'s 12 kernels
/// and large textures.
pub const ViewWeights = struct {
    buffer: gpu.Buffer,
    fit: ?ViewFit,
    network_weights_placeholder: gpu.Buffer,
    way_corners_placeholder: gpu.Texture,

    pub fn init(device: gpu.Device) gpu.Error!ViewWeights {
        const view_packed = packViewWeights(default_view_weights);
        const buffer: gpu.Buffer = try .init(device, .{
            .size = view_packed.len,
            .element_size = 0,
            .usage = .{ .shader_resource = true, .copy_destination = true },
            .memory = .device,
            .label = "view network weights",
        }, &view_packed);
        errdefer buffer.deinit();
        const zero: f32 = 0;
        const network_weights_placeholder: gpu.Buffer = try .init(device, .{
            .size = @sizeOf(f32),
            .element_size = @sizeOf(f32),
            .usage = .{ .shader_resource = true },
            .memory = .device,
            .label = "network weights placeholder",
        }, std.mem.asBytes(&zero));
        errdefer network_weights_placeholder.deinit();
        const way_corners_placeholder: gpu.Texture = try .init(device, .{
            .kind = .@"3d",
            .format = .rg16_float,
            .width = 1,
            .height = 1,
            .depth_or_layers = 1,
            .usage = .{ .shader_resource = true },
            .label = "network way corners placeholder",
        });
        return .{
            .buffer = buffer,
            .fit = .walked_sun,
            .network_weights_placeholder = network_weights_placeholder,
            .way_corners_placeholder = way_corners_placeholder,
        };
    }

    pub fn deinit(vw: ViewWeights) void {
        vw.way_corners_placeholder.deinit();
        vw.network_weights_placeholder.deinit();
        vw.buffer.deinit();
    }

    pub fn placeholderResource(vw: *const ViewWeights, global: Global) gpu.CommandList.Binding.Resource {
        return switch (global) {
            .view_weights => .{ .buffer = vw.buffer },
            .network_weights => .{ .buffer = vw.network_weights_placeholder },
            .way_corners => .{ .texture = vw.way_corners_placeholder },
            else => unreachable,
        };
    }

    pub fn setWeights(vw: *ViewWeights, device: gpu.Device, bytes: []const u8) !void {
        if (bytes.len != default_view_weights.len) return error.InvalidWeights;
        try device.waitIdle();
        const view_packed = packViewWeights(bytes);
        try vw.buffer.upload(device, 0, &view_packed);
        vw.fit = null;
    }

    pub fn useFit(vw: *ViewWeights, device: gpu.Device, fit: ViewFit) gpu.Error!void {
        if (vw.fit == null or vw.fit == fit) return;
        try device.waitIdle();
        const view_packed = packViewWeights(fit.weights());
        try vw.buffer.upload(device, 0, &view_packed);
        vw.fit = fit;
    }
};

/// What a built-in view network was fitted to.
pub const ViewFit = enum {
    walked_sun,
    mip_taps,
    traced_sun,

    fn weights(fit: ViewFit) []const u8 {
        return switch (fit) {
            .walked_sun => default_view_weights,
            .mip_taps => mips_view_weights,
            .traced_sun => traced_view_weights,
        };
    }
};
/// STENCIL_LEVELS, STENCIL_DIRECTIONS and NETWORK_OWN in shaders/clouds, and the inputs
/// of a chunk of the view network's first layer (VIEW_CHUNK): the point's own and the
/// view's in the first, each level of the stencil in one of its own.
const stencil_levels = 10;
/// VIEW_FIRST_LEVEL in shaders/clouds/view_network.slang: the stencil's levels the view
/// network reads start there.
const view_first_level = 3;
const view_levels = stencil_levels - view_first_level;
const view_level_inputs = 2 * stencil_directions + 1;
const view_stencil = view_levels * view_level_inputs;
const stencil_directions = 14;
const network_own = 7;
const view_chunk = 32;
const view_chunks = view_levels + 1;
const view_matrix_align = 64;
const view_norm_bytes = std.mem.alignForward(usize, 2 * view_inputs * @sizeOf(f32), view_matrix_align);
const view_chunk_bytes = view_width * view_chunk * @sizeOf(f16);
const view_hidden_bytes = (view_width + 1) * view_width * @sizeOf(f16);
/// The sky's and the sun's rows, padded to what the tensor cores take.
const view_sky_rows = std.mem.alignForward(usize, sky_nodes, 16);
const view_sun_rows = 16;
const view_sky_at = view_norm_bytes + view_chunks * view_chunk_bytes + view_width * @sizeOf(f16) + (view_layers - 1) * view_hidden_bytes;
const view_sun_at = std.mem.alignForward(usize, view_sky_at + (view_width + 1) * view_sky_rows * @sizeOf(f16), view_matrix_align);
const view_sun_stencil_at = view_sun_at + view_hidden_bytes;
const view_sun_depths_at = view_sun_stencil_at + view_levels * view_chunk_bytes;
const view_sun_last_at = view_sun_depths_at + view_sun_floats * view_width * @sizeOf(f32);
const view_packed_bytes = view_sun_last_at + (view_width + 1) * view_sun_rows * @sizeOf(f16);

/// The view network as shaders/clouds/view_network.slang reads it from train_view.py's
/// `trained`: the inputs' means and scales as floats, then every layer's weights as half
/// floats by rows, the first layer's split into chunks of its inputs, and its biases; the
/// sun's head's weights from the stencil in chunks as the first layer's, and from the two
/// depths and the arrivals as floats.
fn packViewWeights(trained: []const u8) [view_packed_bytes]u8 {
    const at = struct {
        fn float(bytes: []const u8, index: usize) f32 {
            return @bitCast(std.mem.readInt(u32, bytes[4 * index ..][0..4], .little));
        }
    }.float;
    const put = struct {
        fn half(bytes: []u8, offset: usize, value: f32) void {
            std.mem.writeInt(u16, bytes[offset..][0..2], @bitCast(@as(f16, @floatCast(value))), .little);
        }
    }.half;
    var bytes: [view_packed_bytes]u8 = @splat(0);
    for (0..2 * view_inputs) |i|
        std.mem.writeInt(u32, bytes[4 * i ..][0..4], @bitCast(at(trained, i)), .little);
    // The first layer: per output its weights from every input, then the biases.
    const first = 2 * view_inputs;
    for (0..view_width) |o| {
        for (0..view_inputs) |i| {
            const stencil = i >= network_own + 2 and i < network_own + 2 + view_stencil;
            const chunk = if (stencil) 1 + (i - network_own - 2) / view_level_inputs else 0;
            const column = if (stencil) (i - network_own - 2) % view_level_inputs else if (i < network_own + 2) i else i - view_stencil;
            put(&bytes, view_norm_bytes + chunk * view_chunk_bytes + (o * view_chunk + column) * @sizeOf(f16), at(trained, first + o * view_inputs + i));
        }
        put(&bytes, view_norm_bytes + view_chunks * view_chunk_bytes + o * @sizeOf(f16), at(trained, first + view_inputs * view_width + o));
    }
    // A layer of `count` outputs at `to`, `rows` of room: per output its weights from the
    // trunk's last layer, `stride` apart in `trained`, then the biases.
    const layer = struct {
        fn pack(out: []u8, weights: []const u8, from: usize, to: usize, count: usize, stride: usize, rows: usize) void {
            for (0..count) |o| {
                for (0..view_width) |i|
                    put(out, to + (o * view_width + i) * @sizeOf(f16), at(weights, from + o * stride + i));
                put(out, to + (rows * view_width + o) * @sizeOf(f16), at(weights, from + stride * count + o));
            }
        }
    }.pack;
    var from: usize = first + (view_inputs + 1) * view_width;
    var to: usize = view_norm_bytes + view_chunks * view_chunk_bytes + view_width * @sizeOf(f16);
    for (1..view_layers) |_| {
        layer(&bytes, trained, from, to, view_width, view_width, view_width);
        from += (view_width + 1) * view_width;
        to += view_hidden_bytes;
    }
    std.debug.assert(to == view_sky_at);
    layer(&bytes, trained, from, view_sky_at, sky_nodes, view_width, view_sky_rows);
    from += (view_width + 1) * sky_nodes;
    const sun_inputs = view_width + view_sun_floats + view_stencil;
    layer(&bytes, trained, from, view_sun_at, view_width, sun_inputs, view_width);
    for (0..view_width) |o| {
        const row = from + o * sun_inputs + view_width;
        for (0..view_sun_floats) |d|
            std.mem.writeInt(u32, bytes[view_sun_depths_at + 4 * (d * view_width + o) ..][0..4], @bitCast(at(trained, row + d)), .little);
        for (0..view_stencil) |i|
            put(&bytes, view_sun_stencil_at + (i / view_level_inputs) * view_chunk_bytes + (o * view_chunk + i % view_level_inputs) * @sizeOf(f16), at(trained, row + view_sun_floats + i));
    }
    from += (sun_inputs + 1) * view_width;
    layer(&bytes, trained, from, view_sun_last_at, 1, view_width, view_sun_rows);
    from += view_width + 1;
    std.debug.assert(from == view_weight_count);
    return bytes;
}

comptime {
    std.debug.assert(default_weights.len == weight_count * @sizeOf(f32));
    std.debug.assert(default_view_weights.len == view_weight_count * @sizeOf(f32));
    std.debug.assert(mips_view_weights.len == view_weight_count * @sizeOf(f32));
    std.debug.assert(traced_view_weights.len == view_weight_count * @sizeOf(f32));
}

/// WAY_COUNT and BRICK_CORNERS in shaders/clouds/light_network.slang.
const way_count = 26;
const brick_corners = 8;
/// BRICK_NODES in shaders/modes/cloud_network.slang.
const brick_nodes = 27;
/// What a kernel's groups run over: a group to a slot of the bricks' pool, one group,
/// the groups `count_nodes` counted of the listed corners or of every listed node, or a
/// thread to a line of a way's lattice.
const Over = enum { slots, one, corners, nodes, lines };
const Step = struct { entry: [*:0]const u8, over: Over, lap: ?[]const u8 };
/// shaders/modes/cloud_network.slang's entries that list the corners the network
/// lights, shaders/modes/cloud_ways.slang's that make the ways' reads there, and
/// cloud_network.slang's that light the bricks from them, each in the order they run.
const list_steps = [_]Step{
    .{ .entry = "list_nodes", .over = .slots, .lap = null },
    .{ .entry = "count_nodes", .over = .one, .lap = "network: list" },
};
const way_steps = [_]Step{
    .{ .entry = "mark_ways", .over = .corners, .lap = "ways: mark" },
    .{ .entry = "trace_ways", .over = .lines, .lap = "ways: rays" },
};
const light_steps = [_]Step{
    .{ .entry = "network_light_nodes", .over = .nodes, .lap = "network: nodes" },
    .{ .entry = "share_nodes", .over = .slots, .lap = "network: share" },
};

/// The bricks the ways are made over (clouds/BrickMap.zig's `Settings`).
pub const Bricks = struct { bricks: u32, cascades: u32, pool_side: u32, pool_depth: u32 };

pub const Global = enum {
    network,
    network_samples,
    network_tally,
    network_weights,
    view_weights,
    network_nodes,
    network_cursor,
    network_arguments,
    way_corners,
    way_corners_target,
    way_marks_target,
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
    /// The pixels across and down of a grid the samples are drawn on, one to a pixel,
    /// whose count they are; none for samples drawn anywhere in the frame.
    grid: [2]u32 = .{ 0, 0 },
    /// Whether samples drawn anywhere are where their view first collides, as those on
    /// a grid are, and not where it first scatters in the rescaled medium.
    collide: bool = false,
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
    var list_kernels: [list_steps.len]CloudBench.Kernel = undefined;
    var listing: usize = 0;
    errdefer for (list_kernels[0..listing]) |kernel| kernel.deinit();
    for (&list_kernels, list_steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_network", step.entry, &.{});
        listing += 1;
    }
    var way_kernels: [way_steps.len]CloudBench.Kernel = undefined;
    var tracing: usize = 0;
    errdefer for (way_kernels[0..tracing]) |kernel| kernel.deinit();
    for (&way_kernels, way_steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_ways", step.entry, &.{});
        tracing += 1;
    }
    var light_kernels: [light_steps.len]CloudBench.Kernel = undefined;
    var lighting: usize = 0;
    errdefer for (light_kernels[0..lighting]) |kernel| kernel.deinit();
    for (&light_kernels, light_steps) |*kernel, step| {
        kernel.* = try .init(device, "modes/cloud_network", step.entry, &.{});
        lighting += 1;
    }
    const slots = @as(u64, bricks.pool_side) * bricks.pool_side * bricks.pool_depth;
    // A slot's corners, then the nodes of its brick between them.
    const nodes = try initCounts(device, slots * brick_nodes, false, null, "network nodes");
    errdefer nodes.deinit();
    // `count_nodes` empties the lists for the frame after; the first frame's start so.
    const node_cursor = try initCounts(device, 4, false, std.mem.asBytes(&[4]u32{ 0, 0, 0, 0 }), "network node cursor");
    errdefer node_cursor.deinit();
    // The groups over the corners, then over every node.
    const node_arguments = try initCounts(device, 6, true, null, "network node arguments");
    errdefer node_arguments.deinit();
    // Two corners an axis a slot, and as many layers again a way.
    const way_corners: gpu.Texture = try .init(device, .{
        .kind = .@"3d",
        .format = .rg16_float,
        .width = bricks.pool_side * 2,
        .height = bricks.pool_side * 2,
        .depth_or_layers = bricks.pool_depth * 2 * way_count,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "network way corners",
    });
    errdefer way_corners.deinit();
    // A line a corner of the plane it is named by, shifted by as many again.
    const way_side = 2 * bricks.bricks + 1;
    const way_layers = bricks.cascades * way_count;
    const way_marks: gpu.Texture = try .init(device, .{
        .kind = .@"2d_array",
        .format = .r8_unorm,
        .width = way_side,
        .height = way_side,
        .depth_or_layers = way_layers,
        .usage = .{ .shader_resource = true, .unordered_access = true },
        .label = "network way marks",
    });
    errdefer way_marks.deinit();
    const truth_bricks: CloudBench.Kernel = try .init(device, "modes/cloud_network", "network_truth_bricks", &.{});
    return .{
        .truth_bricks = truth_bricks,
        .truth_frames = 0,
        .shared = .{ .counts = @splat(0), .grid = @splat(0) },
        .samples = samples,
        .tally = tally,
        .points = points,
        .paths = paths,
        .weights = weights,
        .list_kernels = list_kernels,
        .light_kernels = light_kernels,
        .nodes = nodes,
        .node_cursor = node_cursor,
        .node_arguments = node_arguments,
        .way_corners = way_corners,
        .way_marks = way_marks,
        .way_kernels = way_kernels,
        .way_side = way_side,
        .way_layers = way_layers,
        .capacity = capacity,
        .drawn = true,
        .paths_each = 0,
        .dispatches = 0,
    };
}

fn runSteps(network: *const LightNetwork, bench_run: CloudBench.Run, kernels: []const CloudBench.Kernel, steps: []const Step, slot_groups: gpu.Buffer) gpu.Error!void {
    for (kernels, steps) |kernel, step| {
        switch (step.over) {
            .slots => try bench_run.dispatchIndirect(kernel, slot_groups, 0),
            .one => try bench_run.dispatch(kernel, .{ 1, 1, 1 }),
            .corners => try bench_run.dispatchIndirect(kernel, network.node_arguments, 0),
            .nodes => try bench_run.dispatchIndirect(kernel, network.node_arguments, 3 * @sizeOf(u32)),
            .lines => try bench_run.dispatch(kernel, kernel.groups(.{ network.way_side, network.way_side, network.way_layers })),
        }
        if (step.lap) |lap| try bench_run.lap(lap);
    }
}

/// Lists the corners the network lights, of the bricks whose slots `slot_groups` counts
/// that the view may read, once the frame's bricks are made: what the ways and the
/// light are then made over.
pub fn listCorners(network: *const LightNetwork, bench_run: CloudBench.Run, slot_groups: gpu.Buffer) gpu.Error!void {
    try network.runSteps(bench_run, &network.list_kernels, &list_steps, slot_groups);
}

/// Makes what the ways hold at the listed corners, once the bricks' sun depths are made.
pub fn makeWays(network: *const LightNetwork, bench_run: CloudBench.Run, slot_groups: gpu.Buffer) gpu.Error!void {
    try network.runSteps(bench_run, &network.way_kernels, &way_steps, slot_groups);
}

/// The network's light at the listed corners, by the ways made there, and between them
/// at every node of their bricks. With `walked` every direction is walked from each
/// corner, the ways unread.
pub fn lightBricks(network: *LightNetwork, bench_run: CloudBench.Run, slot_groups: gpu.Buffer, walked: bool) gpu.Error!void {
    const asked = network.shared.counts[1];
    network.shared.counts[1] = @intFromBool(walked);
    defer network.shared.counts[1] = asked;
    try network.runSteps(bench_run, &network.light_kernels, &light_steps, slot_groups);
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
    network.way_marks.deinit();
    network.way_corners.deinit();
    network.node_arguments.deinit();
    network.node_cursor.deinit();
    network.nodes.deinit();
    for (network.light_kernels) |kernel| kernel.deinit();
    for (network.way_kernels) |kernel| kernel.deinit();
    for (network.list_kernels) |kernel| kernel.deinit();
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
    network.shared.grid = .{ request.grid[0], request.grid[1], @intFromBool(request.collide), 0 };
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
        .view_weights => unreachable,
        .network_nodes => .{ .buffer = network.nodes },
        .network_cursor => .{ .buffer = network.node_cursor },
        .network_arguments => .{ .buffer = network.node_arguments },
        .way_corners, .way_corners_target => .{ .texture = network.way_corners },
        .way_marks_target => .{ .texture = network.way_marks },
    };
}
