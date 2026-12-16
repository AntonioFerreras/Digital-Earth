// The bricks' traced sun depths and the clouds' shadows on the air (clouds/brick_map.slang),
// from one trace of each dirty cascade's lines along the sun:
//
//     mark_traced      per dirty slot, marks the lines of its cascade's lattice that cross it
//     propagate_marks  propagates marked/shadowed lines upward for coarse-to-fine handoff
//     trace_lines      walks each marked or shadow line along the sun, writing `brick_traced`,
//                      `sun_shadows`, `traced_handoff`, and `traced_lines`
//     fill_traced      pulls missed 1-ring border lines from occupied neighbor bricks (falling
//                      back to the nearest crossing line) so filtering stays seamless
//     sunlit_bricks    per dirty slot, computes its mean sunlit beam for the density pyramid

import atmosphere.phase;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.sphere_light;
import common.constants;
import shared.bindings;
import shared.uniforms;

// modes/cloud_bricks.slang's: the slots claimed, per slot its brick's place in the
// table, and the compact list of live slots belonging to dirty cascades.
StructuredBuffer<uint> brick_cursor;
StructuredBuffer<uint> brick_slots;
StructuredBuffer<uint> brick_sun_slots;
static const uint CURSOR_DIRTY_CASCADES = 8;
static const uint CURSOR_SUN_SLOTS = 9;
static const uint CURSOR_REVIEW_CASCADES = 31;
static const uint CURSOR_SHIFT_CASCADES = 32;
// clouds/brick_map.slang's `brick_sunlit`.
RWStructuredBuffer<float> brick_sunlit_target;
// clouds/brick_map.slang's `brick_traced` and `traced_lines`.
[format("r16f")]
RWTexture3D<float> brick_traced_target;
[format("r16f")]
RWTexture2DArray<float> traced_lines_target;
[format("r16f")]
RWTexture2D<float> traced_lines_kept;
[format("rgba16f")]
RWTexture2DArray<float4> traced_handoff_target;
// Per cascade, a word to a traced line: bit 0 = brick crossed, bit 1 = child handoff.
RWStructuredBuffer<uint> traced_marks;
// Per slot: crossed-line bitmask (`TRACE_WRITTEN_WORDS` uints).
RWStructuredBuffer<uint> traced_written;
// clouds/brick_map.slang's `sun_shadows` and `sun_shadow_band`.
[format("rg16f")]
RWTexture3D<float2> sun_shadows_target;
RWStructuredBuffer<float> sun_shadow_band_target;

// The groups of a kernel a group to a slot lie in rows of this many, as
// modes/cloud_bricks.slang's `count_bricks` counts them.
static const uint GROUP_ROW = 1u << 10;
// Ceiling for optical depths stored in r16f textures so grazing rays never overflow to +Inf.
static const float DEPTH_HALF_MAX = 16384.0;

// The brick of the slot a group runs over.
struct SlotBrick
{
    uint slot;
    uint cascade;
    float edge;
    float3 low;

    [mutating]
    bool find_sun(uint3 group)
    {
        uint listed = group.y * GROUP_ROW + group.x;
        if (listed >= brick_cursor[CURSOR_SUN_SLOTS])
            return false;
        slot = brick_sun_slots[listed];
        uint index = brick_slots[slot];
        if ((brick_table[index] >> BRICK_SLOT_SHIFT) != slot + 1)
            return false;
        cascade = brick_cascade(index);
        edge = brick_edge(cascade);
        low = bricks.corners[cascade].xyz + float3(brick_place(index)) * edge;
        return true;
    }
};

// The points a brick's mean beam is taken at: the middles of its eighths.
static const uint SUNLIT_POINTS = 8;
static groupshared float sunlit_points[SUNLIT_POINTS];

[shader("compute")]
[numthreads(SUNLIT_POINTS, 1, 1)]
void sunlit_bricks(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    SlotBrick brick;
    if (!brick.find_sun(group))
        return;
    float3 sun = frame.sun_direction.xyz;
    float3 at = brick.low + (float3(thread & 1, (thread >> 1) & 1, thread >> 2) + 0.5) * 0.5 * brick.edge;
    uint min_c = bricks.refresh.y == 0 ? brick.cascade : 0;
    BrickWalk walk = BrickWalk(at, sun, 0.0, brick.cascade, min_c);
    float share = 1.0 - cloud_phase_mean_cosine(true);
    sunlit_points[thread] = exp(-share * walk.sun_depth(at, bench.medium.x * bench.origin.w, FLOAT_MAX, 0.5));
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0)
        return;
    float sum = 0.0;
    for (uint point = 0; point < SUNLIT_POINTS; point++)
        sum += sunlit_points[point];
    brick_sunlit_target[brick.slot] = sum / float(SUNLIT_POINTS);
}

static const uint TRACE_WRITTEN_WORDS = (TRACE_LINES * TRACE_LINES + 31) / 32;
// Past this optical depth the direct sun beam is extinguished, so bricks integrate using
// their mean density rather than sampling voxels.
static const float TRACE_DEPTH_MAX = 24.0;

// Slab interval [near_t, far_t] along `dir` from `pos` against [low, high]; true on hit.
bool box_interval(float3 pos, float3 dir, float3 inverse, float3 low, float3 high, out float near_t, out float far_t)
{
    float3 a = (low - pos) * inverse;
    float3 b = (high - pos) * inverse;
    bool3 between = pos >= low && pos < high;
    float3 n = select(crosses(dir), min(a, b), select(between, float3(-FLOAT_MAX), float3(FLOAT_MAX)));
    float3 f = select(crosses(dir), max(a, b), select(between, float3(FLOAT_MAX), float3(-FLOAT_MAX)));
    near_t = max(max(n.x, n.y), n.z);
    far_t = min(min(f.x, f.y), f.z);
    return near_t < far_t;
}

// Per dirty slot, clears its crossed-line bitmask and marks lines that cross the brick.
[shader("compute")]
[numthreads(TRACE_LINES, TRACE_LINES, 1)]
void mark_traced(uint3 group: SV_GroupID, uint3 line: SV_GroupThreadID)
{
    SlotBrick brick;
    if (!brick.find_sun(group))
        return;
    uint raw_idx = line.x + TRACE_LINES * line.y;
    if (raw_idx < TRACE_WRITTEN_WORDS)
        traced_written[brick.slot * TRACE_WRITTEN_WORDS + raw_idx] = 0;
    uint2 lines_n = trace_lines2(brick.cascade);
    if (any(line.xy >= lines_n))
        return;
    uint2 sp = trace_spacing2(brick.cascade);
    uint2 side = bricks.lists.z / sp;
    uint max_side = bricks.lists.z / TRACE_SPACING;
    int2 at = traced_first(brick.cascade, brick.low) + int2(line.xy);
    if (all(at >= 0 && at < int2(side)))
    {
        float3 sun = frame.sun_direction.xyz;
        float3 ray = sun_ray_point(brick.cascade, float2(at * int2(sp)));
        if (box_entry(ray, sun, safe_inverse(sun), brick.low, brick.low + brick.edge) != FLOAT_MAX)
        {
            uint m = (brick.cascade * max_side + uint(at.y)) * max_side + uint(at.x);
            if (traced_marks[m] == 0)
                traced_marks[m] = 1;
        }
    }
}

// In cascaded full-dirty mode, propagates marked and shadowed lines from `cascade` into
// the 2x2 bilinear footprint of `cascade + 1` (bit 1 = handoff-only) so parent handoff
// texels are always traced without writing `brick_traced` on them.
[shader("compute")]
[numthreads(8, 8, 1)]
void propagate_marks(uint3 id: SV_DispatchThreadID)
{
    uint cascade = bricks.lists.w;
    uint2 sp = trace_spacing2(cascade);
    uint2 side = bricks.lists.z / sp;
    uint max_side = bricks.lists.z / TRACE_SPACING;
    if (any(id.xy >= side) || cascade + 1 >= bricks.size.y)
        return;
    uint full_dirty = brick_cursor[CURSOR_DIRTY_CASCADES];
    uint all_mask = (1u << bricks.size.y) - 1u;
    if (bricks.refresh.y != 0 || full_dirty != all_mask)
        return;
    uint mark = (cascade * max_side + id.y) * max_side + id.x;
    uint2 apart = SHADOW_LINE_RAYS / sp;
    uint2 shadow = id.xy / apart;
    bool shadowed = all(id.xy % apart == 0) && all(shadow < bricks.lists.z / SHADOW_LINE_RAYS);
    uint mbits = traced_marks[mark];
    if (mbits == 0 && !shadowed)
        return;
    float3 away = -frame.sun_direction.xyz;
    float3 inv_away = safe_inverse(away);
    float3 line = sun_ray_point(cascade, float2(id.xy * sp));
    float3 c_low = bricks.corners[cascade].xyz;
    float3 c_high = c_low + brick_edge(cascade) * float3(bricks.extent.xyz);
    if (mbits == 0)
    {
        uint2 p_rows = uint2(brick_rows[2 * (cascade + 1)], brick_rows[2 * (cascade + 1) + 1]);
        if (p_rows.x >= p_rows.y)
            return;
        float2 band = cloud_band();
        float3 b_low = float3(c_low.x, max(c_low.y, band.x), c_low.z);
        float3 b_high = float3(c_high.x, min(c_high.y, band.y), c_high.z);
        if (b_low.y >= b_high.y || box_entry(line, away, inv_away, b_low, b_high) == FLOAT_MAX)
            return;
    }
    else if (box_entry(line, away, inv_away, c_low, c_high) == FLOAT_MAX)
    {
        return;
    }
    uint2 sp_p = trace_spacing2(cascade + 1);
    uint2 side_p = bricks.lists.z / sp_p;
    float2 pf = clamp(sun_ray(cascade + 1, line) / float2(sp_p), 0.0, float2(side_p - 1));
    int2 p0 = int2(floor(pf));
    int2 p1 = min(p0 + 1, int2(side_p - 1));
    uint base = (cascade + 1) * max_side;
    uint m00 = (base + uint(p0.y)) * max_side + uint(p0.x);
    uint m10 = (base + uint(p0.y)) * max_side + uint(p1.x);
    uint m01 = (base + uint(p1.y)) * max_side + uint(p0.x);
    uint m11 = (base + uint(p1.y)) * max_side + uint(p1.x);
    if ((traced_marks[m00] & 2u) == 0) InterlockedOr(traced_marks[m00], 2u);
    if ((traced_marks[m10] & 2u) == 0) InterlockedOr(traced_marks[m10], 2u);
    if ((traced_marks[m01] & 2u) == 0) InterlockedOr(traced_marks[m01], 2u);
    if ((traced_marks[m11] & 2u) == 0) InterlockedOr(traced_marks[m11], 2u);
}

// Integrates optical depth across `walk`'s brick at `TRACE_DEPTHS` even planes along the sun
// using one midpoint density sample per non-empty interval, switching to mean density once
// optical depth exceeds `TRACE_DEPTH_MAX`.
float trace_brick(BrickWalk walk, float3 origin, float3 dir, uint2 line, float depth, float extinction)
{
    uint slot = (walk.word >> BRICK_SLOT_SHIFT) - 1;
    uint2 lines_n = trace_lines2(walk.cascade);
    int2 local = int2(line) - traced_first(walk.cascade, walk.corner());
    if (any(local < 0 || local >= int2(lines_n)))
        return walk.optical_depth(FLOAT_MAX, extinction, depth, 0.5);
    uint3 place = slot_place(slot);
    uint3 first = uint3(TRACE_LINES * place.xy + uint2(local), TRACE_DEPTH_STRIDE * place.z);
    float edge = brick_edge(walk.cascade);
    float nearest = -sun_plane(origin, -dir, walk.corner(), edge);
    float spacing = edge * dot(abs(dir), 1.0) / float(TRACE_DEPTHS - 1);
    // A filtered read spans two voxels. Lines and planes farther apart than that read
    // their whole spacing, or the voxels between them alias as the lattice turns with
    // the sun.
    float voxel = walk.voxel();
    float2 aside = 0.5 * max(float2(trace_spacing2(walk.cascade)) - 2.0, 0.0) * voxel;
    float3 across_x = aside.x * bricks.sun_across[0].xyz;
    float3 across_y = aside.y * bricks.sun_across[1].xyz;
    uint2 taps = select(aside > 0.0, uint2(2, 2), uint2(1, 1));
    bool is_solid = walk.solid();
    float sum = depth;
    brick_traced_target[first] = min(sum, DEPTH_HALF_MAX);
    float from = walk.start;
    for (uint k = 1; k < TRACE_DEPTHS; k++)
    {
        float to = clamp(nearest + float(k) * spacing, walk.start, walk.stop);
        float gap = to - from;
        if (gap > 0.0)
        {
            if (sum > TRACE_DEPTH_MAX || is_solid)
                sum += extinction * walk.mean() * gap;
            else
            {
                uint along = uint(ceil(gap / (2.0 * voxel)));
                float read = 0.0;
                for (uint a = 0; a < along; a++)
                {
                    float3 at = origin + (from + (float(a) + 0.5) / float(along) * gap) * dir;
                    for (uint x = 0; x < taps.x; x++)
                        for (uint y = 0; y < taps.y; y++)
                            read += walk.density(at + (x == 0 ? -1.0 : 1.0) * across_x + (y == 0 ? -1.0 : 1.0) * across_y);
                }
                sum += extinction * gap * read / float(along * taps.x * taps.y);
            }
            from = to;
        }
        brick_traced_target[first + uint3(0, 0, k)] = min(sum, DEPTH_HALF_MAX);
    }
    uint bit = uint(local.x) + lines_n.x * uint(local.y);
    InterlockedOr(traced_written[slot * TRACE_WRITTEN_WORDS + bit / 32], 1u << (bit % 32));
    return sum - depth;
}

// Copies a shifting cascade's `traced_lines` layer into `traced_lines_kept` before shifting.
[shader("compute")]
[numthreads(8, 8, 1)]
void keep_traced_lines(uint3 id: SV_DispatchThreadID)
{
    uint cascade = bricks.lists.w;
    uint2 side = bricks.lists.z / trace_spacing2(cascade);
    if (any(id.xy >= side))
        return;
    traced_lines_kept[id.xy] = traced_lines_target[uint3(id.xy, cascade)];
}

// Shifts a cascade's `traced_lines` layer by the snapped integer line delta stored in
// `bricks.sun_corners[cascade].zw`, marking any newly exposed border lines for tracing.
[shader("compute")]
[numthreads(8, 8, 1)]
void shift_traced_lines(uint3 id: SV_DispatchThreadID)
{
    uint cascade = bricks.lists.w;
    uint2 sp = trace_spacing2(cascade);
    uint2 side = bricks.lists.z / sp;
    uint max_side = bricks.lists.z / TRACE_SPACING;
    if (any(id.xy >= side))
        return;
    int2 delta = int2(round(bricks.sun_corners[cascade].zw * (float(TRACE_SPACING) / float2(sp))));
    int2 old_id = int2(id.xy) + delta;
    if (all(old_id >= 0 && old_id < int2(side)))
        traced_lines_target[uint3(id.xy, cascade)] = traced_lines_kept[uint2(old_id)];
    else
    {
        traced_lines_target[uint3(id.xy, cascade)] = 0.0;
        traced_marks[(cascade * max_side + id.y) * max_side + id.x] = 1;
    }
}

// Walks each marked or shadow line along the sun from coarse to fine cascade via
// `traced_handoff` on full sun updates (falling back to a full walk on partial shifts or
// `.every_brick`), writing `brick_traced`, `sun_shadows`, and `traced_lines`.
[shader("compute")]
[numthreads(8, 8, 1)]
void trace_lines(uint3 id: SV_DispatchThreadID)
{
    uint cascade = bricks.lists.w;
    uint2 sp = trace_spacing2(cascade);
    uint2 side = bricks.lists.z / sp;
    uint max_side = bricks.lists.z / TRACE_SPACING;
    if (any(id.xy >= side) || cascade >= bricks.size.y)
        return;
    uint full_dirty = brick_cursor[CURSOR_DIRTY_CASCADES];
    uint shift_dirty = brick_cursor[CURSOR_SHIFT_CASCADES];
    uint review_dirty = brick_cursor[CURSOR_REVIEW_CASCADES];
    bool is_full = ((full_dirty >> cascade) & 1u) != 0;
    bool is_shift = !is_full && (((shift_dirty >> cascade) & 1u) != 0);
    bool is_review = !is_full && !is_shift && (((review_dirty >> cascade) & 1u) != 0);
    if (!is_full && !is_shift && !is_review)
        return;
    uint mark = (cascade * max_side + id.y) * max_side + id.x;
    uint mark_bits = traced_marks[mark];
    bool brick_marked = (mark_bits & 1u) != 0;
    bool handoff_marked = (mark_bits & 2u) != 0;
    if (mark_bits != 0)
        traced_marks[mark] = 0;
    uint2 apart = SHADOW_LINE_RAYS / sp;
    uint2 shadow = id.xy / apart;
    bool shadowed = (is_full || is_shift || brick_marked) && all(id.xy % apart == 0) && all(shadow < bricks.lists.z / SHADOW_LINE_RAYS);
    if (!brick_marked && !handoff_marked && !shadowed)
        return;
    uint last = bricks.size.y - 1;
    bool last_dirty = (((full_dirty | shift_dirty) >> last) & 1u) != 0;
    float2 band = last_dirty ? cloud_band() : float2(sun_shadow_band_target[0], sun_shadow_band_target[1]);
    if ((is_full || is_shift) && cascade == last && all(id.xy == 0))
    {
        sun_shadow_band_target[0] = band.x;
        sun_shadow_band_target[1] = band.y;
    }
    bool cascaded = bricks.refresh.y == 0 && full_dirty == ((1u << bricks.size.y) - 1u);
    float3 sun = frame.sun_direction.xyz;
    float3 away = -sun;
    float3 inv_away = safe_inverse(away);
    float3 line = sun_ray_point(cascade, float2(id.xy * sp));
    float3 origin = line;
    bool hits_box = false;
    bool hits_rows = false;
    float c_span = FLOAT_MAX;
    float depth = 0.0;
    float depth_out = 0.0;
    float air_occ = 0.0;
    float clear_m = 0.0;
    uint start_c = last;
    uint min_c = bricks.refresh.y == 0 ? cascade : 0;
    if (cascaded)
    {
        float3 c_low = bricks.corners[cascade].xyz;
        float edge = brick_edge(cascade);
        float3 c_high = c_low + edge * float3(bricks.extent.xyz);
        float c_in, c_out;
        hits_box = box_interval(line, away, inv_away, c_low, c_high, c_in, c_out);
        if (hits_box)
        {
            origin = line + c_in * away;
            c_span = max(c_out - c_in, 0.0);
            uint2 rows = uint2(brick_rows[2 * cascade], brick_rows[2 * cascade + 1]);
            if (rows.x < rows.y)
            {
                float3 r_low = float3(c_low.x, c_low.y + edge * float(rows.x), c_low.z);
                float3 r_high = float3(c_high.x, c_low.y + edge * float(rows.y), c_high.z);
                hits_rows = box_entry(line, away, inv_away, r_low, r_high) != FLOAT_MAX;
            }
            if (cascade < last)
            {
                uint2 sp_p = trace_spacing2(cascade + 1);
                uint2 side_p = bricks.lists.z / sp_p;
                float2 pf = clamp(sun_ray(cascade + 1, line) / float2(sp_p), 0.0, float2(side_p - 1));
                int2 p0 = int2(floor(pf));
                int2 p1 = min(p0 + 1, int2(side_p - 1));
                float2 f = pf - float2(p0);
                float4 h00 = traced_handoff_target[uint3(p0.x, p0.y, cascade)];
                float4 h10 = traced_handoff_target[uint3(p1.x, p0.y, cascade)];
                float4 h01 = traced_handoff_target[uint3(p0.x, p1.y, cascade)];
                float4 h11 = traced_handoff_target[uint3(p1.x, p1.y, cascade)];
                float4 h = lerp(lerp(h00, h10, f.x), lerp(h01, h11, f.x), f.y);
                depth = h.x;
                depth_out = h.y;
                air_occ = h.z;
                clear_m = h.w * 1000.0;
            }
        }
        else
        {
            c_span = 0.0;
        }
        start_c = cascade;
        min_c = cascade;
    }
    else
    {
        float3 outer = bricks.corners[last].xyz;
        float entry = box_entry(line, away, inv_away, outer, outer + brick_edge(last) * float3(bricks.extent.xyz));
        hits_box = entry != FLOAT_MAX;
        hits_rows = hits_box;
        if (hits_box)
            origin = line + entry * away;
    }
    float2 box;
    float2 stretch;
    shadow_line(cascade, line, band, box, stretch);
    bool crossed = stretch.x < stretch.y;
    float along = dot(origin - bricks.corners[cascade].xyz, sun);
    float slice_first = along - (crossed ? stretch.y : box.y);
    float slice_spacing = crossed ? (stretch.y - stretch.x) / float(SHADOW_SLICES - 1) : 0.0;
    uint3 slices = uint3(shadow, cascade * SHADOW_SLICES);
    float share = 1.0 - cloud_phase_mean_cosine(true);
    float extinction = bench.medium.x * bench.origin.w;
    float walk_end = 0.0;
    uint slice = 0;

    float t_child_in = 0.0;
    float t_child_out = 0.0;
    if (cascaded && cascade > 0 && hits_box)
    {
        float3 ch_low = bricks.corners[cascade - 1].xyz;
        float3 ch_high = ch_low + brick_edge(cascade - 1) * float3(bricks.extent.xyz);
        float ch_near, ch_far;
        if (box_interval(origin, away, inv_away, ch_low, ch_high, ch_near, ch_far))
        {
            t_child_in = max(ch_near, 0.0);
            t_child_out = max(ch_far, t_child_in);
        }
        else
        {
            float t_mid = clamp(0.5 * (ch_near + ch_far), 0.0, c_span);
            t_child_in = t_mid;
            t_child_out = t_mid;
        }
    }
    bool got_child_in = t_child_in <= 0.0;
    bool got_child_out = t_child_out <= 0.0;
    float child_in_depth = depth;
    float child_in_air_occ = air_occ;
    float child_in_clear_m = clear_m;
    float child_out_depth = depth;

    if (hits_rows)
    {
        // A group of the cascade still waiting to be filled is walked through the next
        // cascade's bricks, which stand in for it: the line goes on to the end of its
        // cascade's box all the same, or what lies past the group would be left unshadowed.
        for (BrickWalk walk = BrickWalk(origin, away, 0.0, start_c, min_c); walk.active() && (!cascaded || walk.start < c_span); walk.advance())
        {
            float before = depth;
            float occ_before = air_occ;
            float clear_before = clear_m;
            float span_m = max(walk.stop - walk.start, 0.0) * bench.origin.w;
            if (!walk.air())
            {
                if (brick_marked && walk.cascade == cascade && (walk.word >> BRICK_SLOT_SHIFT) != 0)
                    depth += trace_brick(walk, origin, away, id.xy, depth, extinction);
                else if (!brick_marked || depth > TRACE_DEPTH_MAX)
                    depth += extinction * walk.mean() * (walk.stop - walk.start);
                else
                    depth += walk.optical_depth(FLOAT_MAX, extinction, depth, 0.5);
            }
            float d_tau = share * (depth - before);
            if (d_tau > 0.0)
            {
                float old_eff = air_occ * air_shadow_fade(clear_m);
                float t_step = exp(-d_tau);
                float s_fresh = 1.0 - t_step;
                float s_old = old_eff * t_step;
                float s_tot = s_fresh + s_old;
                clear_m = s_tot > 1e-6 ? (s_old / s_tot) * clear_m : 0.0;
                air_occ = min(s_tot / max(air_shadow_fade(clear_m), 1e-4), 1.0);
            }
            else
            {
                clear_m += span_m;
            }
            if (cascaded && cascade > 0)
            {
                if (!got_child_in && t_child_in <= walk.stop)
                {
                    float at_in = saturate((t_child_in - walk.start) / max(walk.stop - walk.start, 1e-6));
                    child_in_depth = lerp(before, depth, at_in);
                    if (d_tau > 0.0)
                    {
                        child_in_air_occ = lerp(occ_before, air_occ, at_in);
                        child_in_clear_m = lerp(clear_before, clear_m, at_in);
                    }
                    else
                    {
                        child_in_air_occ = occ_before;
                        child_in_clear_m = clear_before + max(t_child_in - walk.start, 0.0) * bench.origin.w;
                    }
                    got_child_in = true;
                }
                if (!got_child_out && t_child_out <= walk.stop)
                {
                    float at_out = saturate((t_child_out - walk.start) / max(walk.stop - walk.start, 1e-6));
                    child_out_depth = lerp(before, depth, at_out);
                    got_child_out = true;
                }
            }
            if (shadowed && slice < SHADOW_SLICES && slice_first + float(slice) * slice_spacing <= walk.stop)
            {
                float air_before = 1.0 - occ_before * air_shadow_fade(clear_before);
                float air_after = 1.0 - air_occ * air_shadow_fade(clear_m);
                for (; slice < SHADOW_SLICES && slice_first + float(slice) * slice_spacing <= walk.stop; slice++)
                {
                    float t_slice = slice_first + float(slice) * slice_spacing;
                    float at = saturate((t_slice - walk.start) / max(walk.stop - walk.start, 1e-6));
                    float exact_t = exp(-share * lerp(before, depth, at));
                    float air_t = d_tau > 0.0
                        ? lerp(air_before, air_after, at)
                        : 1.0 - occ_before * air_shadow_fade(clear_before + max(t_slice - walk.start, 0.0) * bench.origin.w);
                    sun_shadows_target[slices + uint3(0, 0, slice)] = float2(exact_t, air_t);
                }
            }
            walk_end = walk.stop;
        }
    }
    if (cascaded && cascade > 0)
    {
        if (hits_box)
        {
            if (!got_child_in)
            {
                child_in_depth = depth;
                child_in_air_occ = air_occ;
                child_in_clear_m = clear_m + max(t_child_in - walk_end, 0.0) * bench.origin.w;
            }
            if (!got_child_out)
                child_out_depth = depth;
            float child_depth_out = max(depth + depth_out - child_out_depth, 0.0);
            traced_handoff_target[uint3(id.xy, cascade - 1)] = float4(
                min(child_in_depth, DEPTH_HALF_MAX),
                min(child_depth_out, DEPTH_HALF_MAX),
                child_in_air_occ,
                min(child_in_clear_m * 1e-3, 1000.0));
        }
        else
        {
            traced_handoff_target[uint3(id.xy, cascade - 1)] = float4(
                min(depth, DEPTH_HALF_MAX),
                min(depth_out, DEPTH_HALF_MAX),
                air_occ,
                min(clear_m * 1e-3, 1000.0));
        }
    }
    for (; shadowed && slice < SHADOW_SLICES; slice++)
    {
        float t_slice = slice_first + float(slice) * slice_spacing;
        float extra_m = max(t_slice - walk_end, 0.0) * bench.origin.w;
        float air_t = hits_box || (cascaded && cascade < last) ? 1.0 - air_occ * air_shadow_fade(clear_m + extra_m) : 1.0;
        sun_shadows_target[slices + uint3(0, 0, slice)] = float2(exp(-share * depth), air_t);
    }
    traced_lines_target[uint3(id.xy, cascade)] = min(depth + depth_out, DEPTH_HALF_MAX);
}

static groupshared uint traced_written_lines[TRACE_WRITTEN_WORDS];
static groupshared float s_crossed_depths[TRACE_LINES * TRACE_LINES * TRACE_DEPTHS];

bool line_is_crossed(int2 p, uint2 lines_n)
{
    if (any(p < 0 || p >= int2(lines_n)))
        return false;
    uint idx = uint(p.x) + lines_n.x * uint(p.y);
    return (traced_written_lines[idx / 32] & (1u << (idx % 32))) != 0;
}

// Pulls each missed 1-ring border line's depths directly from whichever occupied neighbor
// brick the ray crosses at that depth (immutable crossed lines written by `trace_lines`),
// falling back to the nearest crossing line of this brick in air.
void fill_one_line(SlotBrick brick, uint2 lines_n, uint3 place, uint index)
{
    if ((traced_written_lines[index / 32] & (1u << (index % 32))) != 0)
        return;
    uint lx = index % lines_n.x;
    uint ly = index / lines_n.x;
    int2 lp = int2(lx, ly);
    uint nearest = TRACE_LINES * TRACE_LINES;
    static const int2 nbrs[8] = {
        int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
        int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
    };
    [unroll]
    for (uint n = 0; n < 8; n++)
    {
        int2 q = lp + nbrs[n];
        if (nearest == TRACE_LINES * TRACE_LINES && line_is_crossed(q, lines_n))
            nearest = uint(q.x) + lines_n.x * uint(q.y);
    }
    uint3 to = uint3(TRACE_LINES * place.xy + uint2(lx, ly), TRACE_DEPTH_STRIDE * place.z);
    if (nearest == TRACE_LINES * TRACE_LINES)
    {
        if ((traced_written_lines[0] | traced_written_lines[1] | traced_written_lines[2]) != 0)
            return;
        for (uint k = 0; k < TRACE_DEPTHS; k++)
            brick_traced_target[to + uint3(0, 0, k)] = 0.0;
        return;
    }
    uint c = brick.cascade;
    uint2 sp = trace_spacing2(c);
    float edge = brick.edge;
    float inv_edge = 1.0 / edge;
    float3 c_corner = bricks.corners[c].xyz;
    int3 ext = int3(bricks.extent.xyz);
    float3 sun = frame.sun_direction.xyz;
    float3 away = -sun;
    float span_sun = edge * dot(abs(sun), 1.0);
    float inv_span = 1.0 / max(span_sun, 1e-6);
    float spacing = span_sun / float(TRACE_DEPTHS - 1);
    int2 world_line = traced_first(c, brick.low) + lp;
    float3 ray = sun_ray_point(c, float2(world_line * int2(sp)));
    float nearest_t = -sun_plane(ray, sun, brick.low, edge);
    int3 prev_nb = int3(-1, -1, -1);
    uint prev_slot = 0;
    uint3 prev_first = uint3(0, 0, 0);
    float prev_nearest = 0.0;
    for (uint k = 0; k < TRACE_DEPTHS; k++)
    {
        float t = nearest_t + float(k) * spacing;
        float3 p = ray + t * away;
        int3 nb = int3(floor((p - c_corner) * inv_edge));
        if (any(nb != prev_nb))
        {
            prev_nb = nb;
            prev_slot = 0;
            if (all(nb >= 0 && nb < ext))
            {
                if ((brick_occ[brick_occ_word(c, uint3(nb))] & (1u << brick_occ_bit(uint3(nb)))) != 0)
                {
                    uint s = brick_table[brick_index(c, uint3(nb))] >> BRICK_SLOT_SHIFT;
                    if (s != 0)
                    {
                        float3 nb_low = c_corner + float3(nb) * edge;
                        int2 n_local = world_line - traced_first(c, nb_low);
                        if (all(n_local >= 0 && n_local < int2(lines_n)))
                        {
                            uint n_bit = uint(n_local.x) + lines_n.x * uint(n_local.y);
                            if ((traced_written[(s - 1) * TRACE_WRITTEN_WORDS + n_bit / 32] & (1u << (n_bit % 32))) != 0)
                            {
                                prev_slot = s;
                                uint3 np = slot_place(s - 1);
                                prev_first = uint3(TRACE_LINES * np.xy + uint2(n_local), TRACE_DEPTH_STRIDE * np.z);
                                prev_nearest = -sun_plane(ray, sun, nb_low, edge);
                            }
                        }
                    }
                }
            }
        }
        float val;
        if (prev_slot != 0)
        {
            float u = saturate((t - prev_nearest) * inv_span) * float(TRACE_DEPTHS - 1);
            uint kr = min(uint(round(u)), TRACE_DEPTHS - 1);
            val = brick_traced_target[prev_first + uint3(0, 0, kr)];
        }
        else
        {
            val = s_crossed_depths[nearest * TRACE_DEPTHS + k];
        }
        brick_traced_target[to + uint3(0, 0, k)] = val;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void fill_traced(uint3 group: SV_GroupID, uint tid: SV_GroupIndex)
{
    SlotBrick brick;
    if (!brick.find_sun(group))
        return;
    uint2 lines_n = trace_lines2(brick.cascade);
    uint total = lines_n.x * lines_n.y;
    if (tid < TRACE_WRITTEN_WORDS)
        traced_written_lines[tid] = traced_written[brick.slot * TRACE_WRITTEN_WORDS + tid];
    GroupMemoryBarrierWithGroupSync();
    uint3 place = slot_place(brick.slot);
    for (uint idx = tid; idx < total; idx += 64u)
    {
        if ((traced_written_lines[idx / 32] & (1u << (idx % 32))) != 0)
        {
            uint3 to = uint3(TRACE_LINES * place.xy + uint2(idx % lines_n.x, idx / lines_n.x), TRACE_DEPTH_STRIDE * place.z);
            for (uint k = 0; k < TRACE_DEPTHS; k++)
                s_crossed_depths[idx * TRACE_DEPTHS + k] = brick_traced_target[to + uint3(0, 0, k)];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint idx = tid; idx < total; idx += 64u)
        fill_one_line(brick, lines_n, place, idx);
}
