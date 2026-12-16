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

/// POINTS_BATCH in shaders/modes/cloud_network.slang.
const points_batch = 128;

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
/// train_view.py's `ViewNetwork.export` lays them out: the inputs' means, scales and
/// squashes, the trunk's layers, the sky's nodes, the sun's head (from the trunk, the two depths and the
/// stencil) and the sun, each weights by rows then biases.
const view_inputs = network_own + 2 + view_stencil + stencil_directions + 2 + view_onward_arrivals;
const view_width = 64;
const view_layers = 3;
const view_sun_depths = 2;
/// VIEW_SUN_ARRIVALS in shaders/clouds/view_network.slang.
const view_sun_arrivals = 2;
/// What the sun's head reads as floats: the depths, then the arrivals.
const view_sun_floats = view_sun_depths + view_sun_arrivals;
pub const view_weight_count = 3 * view_inputs + (view_inputs + 1) * view_width + (view_layers - 1) * (view_width + 1) * view_width + (view_width + 1) * sky_nodes + (view_width + view_sun_floats + view_stencil + 1) * view_width + view_width + 1;
/// The view network fitted to the sun's depths from one trace per cascade
/// (`modes/cloud_sun.slang`'s `trace_lines`).
const traced_view_weights = @embedFile("view_network_traced_sun.f32");

/// Standalone GPU weights buffer for the view network (shaders/clouds/view_network.slang)
/// plus tiny placeholders for the unused `light_network.slang` globals imported alongside it,
/// so default view-network rendering never compiles or allocates `LightNetwork`'s 12 kernels
/// and large textures.
pub const ViewWeights = struct {
    buffer: gpu.Buffer,
    size: usize,
    network_weights_placeholder: gpu.Buffer,
    way_corners_placeholder: gpu.Texture,

    pub fn init(device: gpu.Device) gpu.Error!ViewWeights {
        const view_packed = try packViewWeights(device, std.heap.page_allocator, traced_view_weights);
        defer std.heap.page_allocator.free(view_packed);
        const buffer: gpu.Buffer = try .init(device, .{
            .size = view_packed.len,
            .element_size = 0,
            .usage = .{ .shader_resource = true, .copy_destination = true },
            .memory = .device,
            .label = "view network weights",
        }, view_packed);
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
            .size = view_packed.len,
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
        if (bytes.len != traced_view_weights.len) return error.InvalidWeights;
        try device.waitIdle();
        const view_packed = try packViewWeights(device, std.heap.page_allocator, bytes);
        defer std.heap.page_allocator.free(view_packed);
        if (view_packed.len != vw.size) {
            const new_buffer: gpu.Buffer = try .init(device, .{
                .size = view_packed.len,
                .element_size = 0,
                .usage = .{ .shader_resource = true, .copy_destination = true },
                .memory = .device,
                .label = "view network weights",
            }, view_packed);
            vw.buffer.deinit();
            vw.buffer = new_buffer;
            vw.size = view_packed.len;
        } else {
            try vw.buffer.upload(device, 0, view_packed);
        }
    }
};
/// STENCIL_DIRECTIONS and NETWORK_OWN in shaders/clouds, and the inputs of the view
/// network's first layer: the non-stencil inputs in a 32-wide chunk (25 active), each
/// stencil level in a 16-wide chunk for the trunk (15 active: 14 densities + 1 blurred
/// beam, zero-weight beams omitted) and a 32-wide chunk for the sun head (15 shared inputs
/// at 0..14, zero at 15, and 14 density*beam inputs at 16..29).
/// VIEW_FIRST_LEVEL and VIEW_LAST_LEVEL in shaders/clouds/view_network.slang: the
/// stencil's levels the view network reads, from the first to before the last.
const view_first_level = 3;
const view_last_level = 9;
const view_levels = view_last_level - view_first_level;
const view_level_inputs = 2 * stencil_directions + 1;
const view_stencil = view_levels * view_level_inputs;
const stencil_directions = 14;
const network_own = 7;
const view_own_chunk = 32;
const view_trunk_stencil_chunk = 16;
const view_sun_stencil_chunk = 32;
const view_matrix_align = 64;
/// Self-describing header (VIEW_HDR_WORDS in shaders/clouds/view_network.slang), 64-byte aligned.
const view_hdr_words = hdr_sun_depths + 3;
const view_norm_at = 128;
/// Per input a float4: its mean, its scale, what a stencil tap is squashed by, and padding.
const view_norm_stride = 4 * @sizeOf(f32);
const view_norm_bytes = std.mem.alignForward(usize, view_inputs * view_norm_stride, view_matrix_align);
const hdr_trunk_own = 0;
const hdr_trunk_bias = 1;
/// An entry per level.
const hdr_trunk_stencil = 2;
const hdr_hidden_0 = hdr_trunk_stencil + view_levels;
const hdr_hidden_0_bias = hdr_hidden_0 + 1;
const hdr_hidden_1 = hdr_hidden_0 + 2;
const hdr_hidden_1_bias = hdr_hidden_0 + 3;
const hdr_sky = hdr_hidden_0 + 4;
const hdr_sky_bias = hdr_hidden_0 + 5;
const hdr_sun_trunk = hdr_hidden_0 + 6;
const hdr_sun_trunk_bias = hdr_hidden_0 + 7;
/// An entry per level.
const hdr_sun_stencil = hdr_hidden_0 + 8;
const hdr_sun_depths = hdr_sun_stencil + view_levels;
const hdr_sun_last = hdr_sun_depths + 1;
const hdr_sun_last_bias = hdr_sun_depths + 2;
/// The sky's and the sun's rows, padded to what the tensor cores take.
const view_sky_rows = std.mem.alignForward(usize, sky_nodes, 16);
const view_sun_rows = 16;

/// Packs the trained view network for `shaders/clouds/view_network.slang`:
/// 128-byte self-describing offset header, the interleaved normalization table, the
/// zero-weight columns pruned from trunk layer 0, and every FP16 weight matrix
/// converted to the device's hardware-optimal InferencingOptimal layout.
fn packViewWeights(device: gpu.Device, allocator: std.mem.Allocator, trained: []const u8) gpu.Error![]u8 {
    const at = struct {
        fn float(bytes: []const u8, index: usize) f32 {
            return @bitCast(std.mem.readInt(u32, bytes[4 * index ..][0..4], .little));
        }
    }.float;
    const putHalf = struct {
        fn write(bytes: []u8, offset: usize, value: f32) void {
            std.mem.writeInt(u16, bytes[offset..][0..2], @bitCast(@as(f16, @floatCast(value))), .little);
        }
    }.write;
    const putU32 = struct {
        fn write(bytes: []u8, offset: usize, value: u32) void {
            std.mem.writeInt(u32, bytes[offset..][0..4], value, .little);
        }
    }.write;

    std.debug.assert(view_norm_at >= view_hdr_words * @sizeOf(u32));
    // Query InferencingOptimal matrix sizes from the device so total buffer size is exact.
    const trunk_own_opt = try device.coopVecMatrixSize(view_width, view_own_chunk);
    const trunk_stencil_opt = try device.coopVecMatrixSize(view_width, view_trunk_stencil_chunk);
    const hidden_opt = try device.coopVecMatrixSize(view_width, view_width);
    const sky_opt = try device.coopVecMatrixSize(view_sky_rows, view_width);
    const sun_stencil_opt = try device.coopVecMatrixSize(view_width, view_sun_stencil_chunk);
    const sun_last_opt = try device.coopVecMatrixSize(view_sun_rows, view_width);

    var hdr: [view_hdr_words]u32 = undefined;
    var cursor: usize = view_norm_at + view_norm_bytes;
    const allocOffset = struct {
        fn take(cur: *usize, size: usize) u32 {
            const off: u32 = @intCast(cur.*);
            cur.* = std.mem.alignForward(usize, cur.* + size, view_matrix_align);
            return off;
        }
    }.take;

    hdr[hdr_trunk_own] = allocOffset(&cursor, trunk_own_opt);
    hdr[hdr_trunk_bias] = allocOffset(&cursor, view_width * @sizeOf(u16));
    for (0..view_levels) |l| hdr[hdr_trunk_stencil + l] = allocOffset(&cursor, trunk_stencil_opt);
    hdr[hdr_hidden_0] = allocOffset(&cursor, hidden_opt);
    hdr[hdr_hidden_0_bias] = allocOffset(&cursor, view_width * @sizeOf(u16));
    hdr[hdr_hidden_1] = allocOffset(&cursor, hidden_opt);
    hdr[hdr_hidden_1_bias] = allocOffset(&cursor, view_width * @sizeOf(u16));
    hdr[hdr_sky] = allocOffset(&cursor, sky_opt);
    hdr[hdr_sky_bias] = allocOffset(&cursor, view_sky_rows * @sizeOf(u16));
    hdr[hdr_sun_trunk] = allocOffset(&cursor, hidden_opt);
    hdr[hdr_sun_trunk_bias] = allocOffset(&cursor, view_width * @sizeOf(u16));
    for (0..view_levels) |l| hdr[hdr_sun_stencil + l] = allocOffset(&cursor, sun_stencil_opt);
    hdr[hdr_sun_depths] = allocOffset(&cursor, view_sun_floats * view_width * @sizeOf(f32));
    hdr[hdr_sun_last] = allocOffset(&cursor, sun_last_opt);
    hdr[hdr_sun_last_bias] = allocOffset(&cursor, view_sun_rows * @sizeOf(u16));

    const bytes = try allocator.alloc(u8, cursor);
    errdefer allocator.free(bytes);
    @memset(bytes, 0);

    for (hdr, 0..) |off, i| putU32(bytes, 4 * i, off);
    // Interleaved so each input's normalization is a single load.
    for (0..view_inputs) |i| {
        for (0..3) |part| putU32(bytes, view_norm_at + view_norm_stride * i + 4 * part, @bitCast(at(trained, part * view_inputs + i)));
    }

    // Scratch RowMajor FP16 buffer sized to the largest matrix (64 x 64).
    var rm_scratch: [view_width * view_width * @sizeOf(u16)]u8 = undefined;

    // Trunk layer 0: non-stencil chunk (64 x 32, 25 active inputs: own[2..6], cos_view, view.y, 14 phases, 2 axes, 2 onward).
    const first = 3 * view_inputs;
    {
        const rm = rm_scratch[0 .. view_width * view_own_chunk * @sizeOf(u16)];
        @memset(rm, 0);
        for (0..view_width) |o| {
            std.debug.assert(at(trained, first + o * view_inputs + 0) == 0.0);
            std.debug.assert(at(trained, first + o * view_inputs + 1) == 0.0);
            for (2..network_own + 2) |i|
                putHalf(rm, (o * view_own_chunk + (i - 2)) * @sizeOf(u16), at(trained, first + o * view_inputs + i));
            const tail_start = network_own + 2 + view_stencil;
            for (tail_start..view_inputs) |i|
                putHalf(rm, (o * view_own_chunk + (network_own + (i - tail_start))) * @sizeOf(u16), at(trained, first + o * view_inputs + i));
            putHalf(bytes, hdr[hdr_trunk_bias] + o * @sizeOf(u16), at(trained, first + view_inputs * view_width + o));
        }
        try device.convertCoopVecMatrix(view_width, view_own_chunk, rm, bytes[hdr[hdr_trunk_own]..][0..trunk_own_opt]);
    }
    // Trunk layer 0 stencil levels: 64 x 16 each (cols 0..13 = 14 densities, col 14 = blurred beam).
    for (0..view_levels) |l| {
        const rm = rm_scratch[0 .. view_width * view_trunk_stencil_chunk * @sizeOf(u16)];
        @memset(rm, 0);
        const level_base = network_own + 2 + l * view_level_inputs;
        for (0..view_width) |o| {
            for (0..stencil_directions) |d| {
                putHalf(rm, (o * view_trunk_stencil_chunk + d) * @sizeOf(u16), at(trained, first + o * view_inputs + level_base + 2 * d));
                std.debug.assert(at(trained, first + o * view_inputs + level_base + 2 * d + 1) == 0.0);
            }
            putHalf(rm, (o * view_trunk_stencil_chunk + stencil_directions) * @sizeOf(u16), at(trained, first + o * view_inputs + level_base + 2 * stencil_directions));
        }
        try device.convertCoopVecMatrix(view_width, view_trunk_stencil_chunk, rm, bytes[hdr[hdr_trunk_stencil + l]..][0..trunk_stencil_opt]);
    }

    const packDenseLayer = struct {
        fn convert(
            dev: gpu.Device,
            out: []u8,
            weights: []const u8,
            scratch: []u8,
            from: usize,
            mat_off: u32,
            bias_off: u32,
            mat_opt_size: usize,
            count: usize,
            stride: usize,
            rows: usize,
        ) gpu.Error!void {
            const rm = scratch[0 .. rows * view_width * @sizeOf(u16)];
            @memset(rm, 0);
            for (0..count) |o| {
                for (0..view_width) |i|
                    putHalf(rm, (o * view_width + i) * @sizeOf(u16), at(weights, from + o * stride + i));
                putHalf(out, bias_off + o * @sizeOf(u16), at(weights, from + stride * count + o));
            }
            try dev.convertCoopVecMatrix(@intCast(rows), view_width, rm, out[mat_off..][0..mat_opt_size]);
        }
    }.convert;

    var from: usize = first + (view_inputs + 1) * view_width;
    // Hidden layers 1 and 2 (64 x 64 each).
    try packDenseLayer(device, bytes, trained, &rm_scratch, from, hdr[hdr_hidden_0], hdr[hdr_hidden_0_bias], hidden_opt, view_width, view_width, view_width);
    from += (view_width + 1) * view_width;
    try packDenseLayer(device, bytes, trained, &rm_scratch, from, hdr[hdr_hidden_1], hdr[hdr_hidden_1_bias], hidden_opt, view_width, view_width, view_width);
    from += (view_width + 1) * view_width;

    // Sky head (42 active rows padded to 48 x 64).
    try packDenseLayer(device, bytes, trained, &rm_scratch, from, hdr[hdr_sky], hdr[hdr_sky_bias], sky_opt, sky_nodes, view_width, view_sky_rows);
    from += (view_width + 1) * sky_nodes;

    // Sun head: trunk contribution (64 x 64), 4 scalar depths/arrivals (float32), and the stencil's
    // levels (64 x 32 each, laid out as cols 0..13 = densities, col 14 = blurred beam,
    // cols 16..29 = density * beam so `trunk_chunk` is simply `sun_chunk[0..15]`).
    const sun_inputs = view_width + view_sun_floats + view_stencil;
    try packDenseLayer(device, bytes, trained, &rm_scratch, from, hdr[hdr_sun_trunk], hdr[hdr_sun_trunk_bias], hidden_opt, view_width, sun_inputs, view_width);
    for (0..view_width) |o| {
        const row = from + o * sun_inputs + view_width;
        for (0..view_sun_floats) |d|
            putU32(bytes, hdr[hdr_sun_depths] + 4 * (d * view_width + o), @bitCast(at(trained, row + d)));
    }
    for (0..view_levels) |l| {
        const rm = rm_scratch[0 .. view_width * view_sun_stencil_chunk * @sizeOf(u16)];
        @memset(rm, 0);
        for (0..view_width) |o| {
            const row = from + o * sun_inputs + view_width + view_sun_floats + l * view_level_inputs;
            for (0..stencil_directions) |d| {
                putHalf(rm, (o * view_sun_stencil_chunk + d) * @sizeOf(u16), at(trained, row + 2 * d));
                putHalf(rm, (o * view_sun_stencil_chunk + 16 + d) * @sizeOf(u16), at(trained, row + 2 * d + 1));
            }
            putHalf(rm, (o * view_sun_stencil_chunk + stencil_directions) * @sizeOf(u16), at(trained, row + 2 * stencil_directions));
        }
        try device.convertCoopVecMatrix(view_width, view_sun_stencil_chunk, rm, bytes[hdr[hdr_sun_stencil + l]..][0..sun_stencil_opt]);
    }
    from += (sun_inputs + 1) * view_width;

    // Sun last layer (1 active row padded to 16 x 64).
    try packDenseLayer(device, bytes, trained, &rm_scratch, from, hdr[hdr_sun_last], hdr[hdr_sun_last_bias], sun_last_opt, 1, view_width, view_sun_rows);
    from += view_width + 1;
    std.debug.assert(from == view_weight_count);
    return bytes;
}

comptime {
    std.debug.assert(default_weights.len == weight_count * @sizeOf(f32));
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
    /// Whether each sample reads MRPNN's stencil, whose sun walks a low sun's dense
    /// cloud makes take seconds.
    mrpnn: bool = true,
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
    network.shared.grid = .{ request.grid[0], request.grid[1], @as(u32, @intFromBool(request.collide)) | @as(u32, @intFromBool(!request.mrpnn)) << 1, 0 };
    network.paths_each = request.paths_each;
    network.dispatches = request.dispatches;
    network.drawn = false;
}

/// A frame's share of the samples' work, once the frame's bricks and light are made.
pub fn run(network: *LightNetwork, bench_run: CloudBench.Run) gpu.Error!void {
    const count = network.shared.counts[0];
    if (count == 0) return;
    if (!network.drawn) {
        var first: u32 = 0;
        while (first < count) : (first += points_batch) {
            network.shared.grid[3] = first;
            try bench_run.dispatch(network.points, network.points.groups(Spheres.rows(@min(points_batch, count - first))));
        }
        network.shared.grid[3] = 0;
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
