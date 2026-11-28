// Where a march along a segment of air takes its steps: crowded into dense air
// wherever it lies, by an estimate of the segment's optical depth, and more of them
// the longer the segment.

module step_placement;

// Steps per segment grow linearly with its length up to SEGMENT_FULL_LENGTH, as in
// IntegrateScatteredLuminance of Hillaire 2020 (sebh/UnrealEngineSkyAtmosphere);
// optical-depth placement lets a long segment take far fewer than uniform steps would.
static const uint SEGMENT_STEP_COUNT_MIN = 12;
static const uint SEGMENT_STEP_COUNT_MAX = 32;
static const float SEGMENT_FULL_LENGTH = 1000e3;

// Equal cells of the optical-depth estimate that places the steps.
static const uint DEPTH_CELL_COUNT = 16;
// Share of the steps spread uniformly over the segment, so that thin air still gets
// steps where it carries the light (twilight above a shadowed ground).
static const float UNIFORM_STEP_SHARE = 0.25;

// The steps of a segment `length` metres long.
public uint segment_step_count(float length)
{
    float length_fraction = saturate(length / SEGMENT_FULL_LENGTH);
    return uint(round(lerp(float(SEGMENT_STEP_COUNT_MIN), float(SEGMENT_STEP_COUNT_MAX), length_fraction)));
}

// What the placement reads of the air: its extinction at a point, summed over
// whatever it carries.
public interface IAirExtinction
{
    float extinction(float3 position);
}

// Step boundaries uniform in the cumulative share of each cell's optical depth (at its
// centre), mixed with UNIFORM_STEP_SHARE. Steps crowd into dense air wherever it lies:
// Hillaire's t^2 spacing serves the near end only, not a limb ray's tangent point or
// the ground end of a ray from orbit.
public struct StepPlacement
{
    float cell_share[DEPTH_CELL_COUNT];
    float t_start;
    float cell_length;
    // The cell of the last `t` and the share of the cells before it.
    uint cell;
    float share_before;

    // The distance along the ray at cumulative share `u`, which must not decrease
    // from one call to the next.
    [mutating]
    public float t(float u)
    {
        while (cell + 1 < DEPTH_CELL_COUNT && share_before + cell_share[cell] <= u)
        {
            share_before += cell_share[cell];
            cell++;
        }
        return t_start + (float(cell) + saturate((u - share_before) / cell_share[cell])) * cell_length;
    }
};

// The placement over [t_start, t_end) of the ray from `origin` along `dir` through
// `air`.
public StepPlacement place_steps<A : IAirExtinction>(A air, float3 origin, float3 dir, float t_start, float t_end)
{
    StepPlacement placement;
    placement.t_start = t_start;
    placement.cell_length = (t_end - t_start) / float(DEPTH_CELL_COUNT);
    placement.cell = 0;
    placement.share_before = 0.0;
    float depth = 0.0;
    for (uint i = 0; i < DEPTH_CELL_COUNT; i++)
    {
        float3 position = origin + (t_start + (float(i) + 0.5) * placement.cell_length) * dir;
        placement.cell_share[i] = air.extinction(position) * placement.cell_length;
        depth += placement.cell_share[i];
    }
    float uniform_share = 1.0 / float(DEPTH_CELL_COUNT);
    for (uint i = 0; i < DEPTH_CELL_COUNT; i++)
        placement.cell_share[i] = depth > 0.0 ? lerp(placement.cell_share[i] / depth, uniform_share, UNIFORM_STEP_SHARE) : uniform_share;
    return placement;
}
