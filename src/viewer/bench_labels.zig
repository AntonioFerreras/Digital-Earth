//! What the viewer calls the cloud bench's settings, in the panel and in the line that
//! announces a change: a setting's field name tells the code what it feeds, and a
//! person at the panel needs what it does.

const std = @import("std");

/// The settings whose field names say too little once their prefix is gone.
const named = [_][2][]const u8{
    .{ "cirrus", "formation" },
    .{ "cirrus_coverage", "coverage" },
    .{ "cirrus_density", "density" },
    .{ "cirrus_altitude_m", "altitude (m)" },
    .{ "cirrus_direction_degrees", "trail direction (deg)" },
    .{ "cirrus_stretch", "trail length" },
    .{ "cirrus_scale", "formation size" },
    .{ "cirrus_seed", "formation seed" },
    .{ "sky_side", "clouds per side" },
    .{ "sky_wind_m_s", "wind speed (m/s)" },
    .{ "sky_wind_direction_degrees", "wind direction (deg)" },
    .{ "sky_shear_m_s_km", "wind shear (m/s per km)" },
    .{ "sky_shear_direction_degrees", "shear direction from wind (deg)" },
    .{ "sky_streets", "cloud streets" },
    .{ "sky_seed", "layout seed" },
    .{ "sky_coverage", "coverage" },
    .{ "sky_patchiness", "clumping strength" },
    .{ "sky_patch_m", "clump size (m)" },
    .{ "sky_size_min", "smallest cloud size" },
    .{ "sky_size_max", "largest cloud size" },
    .{ "sky_size_power", "small cloud bias" },
    .{ "sky_shapes", "cloud type" },
    .{ "cumulus_shaping", "cumulus shaping" },
    .{ "sky_cumulus_tile_m", "cloud spacing (m)" },
    .{ "sky_clusters", "gather into clusters" },
    .{ "sky_cold_pools", "cold pool clearings and arcs" },
    .{ "sky_near_m", "full detail within (m)" },
    .{ "sky_far_m", "least detail beyond (m)" },
    .{ "sky_far_spheres", "spheres per distant cloud" },
    .{ "sky_smoothing", "sphere blending" },
    .{ "growth_capped", "cap sphere growth" },
    .{ "sky_billow_cells", "billow rounded cells share" },
    .{ "sky_billow_falloff", "finer billow strength" },
    .{ "sky_billow_depth", "billow depth" },
    .{ "sky_billow_depth_size_m", "billow depth reference size (m)" },
    .{ "sky_billow_depth_falloff", "billow depth falloff with size" },
    .{ "sky_billow_detail", "billow fine detail strength" },
    .{ "sky_billow_variety", "billow size variety" },
    .{ "sky_billow_valleys", "clean billow creases" },
    .{ "sky_billow_underside", "billow underside fade" },
    .{ "sky_billow_fractal", "fractal noise" },
    .{ "sky_billow_distortion", "fractal distortion" },
    .{ "sky_billow_roughness", "fractal roughness" },
    .{ "sky_billow_lean", "billow outward lean" },
    .{ "cumulus_billow_size", "body billow size" },
    .{ "cumulus_wisp_depth_m", "wisp push distance (m)" },
    .{ "cumulus_layer_depth_m", "cloud layer depth, base to inversion (m)" },
    .{ "cumulus_sphere_size", "cumulus sphere size (smaller = more spheres)" },
    .{ "cumulus_wisp_height", "wisp height up the cloud" },
    .{ "cumulus_wisp_falloff", "wisp falloff with height" },
    .{ "cumulus_wisp_period_m", "wisp noise size (m)" },
    .{ "cumulus_wisp_fine_period_m", "wisp fine noise size (m)" },
    .{ "cumulus_wisp_fine", "wisp fine noise share" },
    .{ "cumulus_wisp_underside_power", "wisp underside smoothness" },
    .{ "cumulus_wisped_spheres", "share of tower spheres wisped" },
    .{ "cumulus_wisped_spheres_max_amount", "tower wisp strength max" },
    .{ "cumulus_erosion", "erosion strength" },
    .{ "cumulus_erosion_period_m", "erosion noise size (m)" },
    .{ "cumulus_erosion_fine_period_m", "erosion fine noise size (m)" },
    .{ "cumulus_erosion_fine", "erosion fine noise share" },
    .{ "cumulus_fractus_wisps", "fractus wisp size" },
    .{ "cumulus_fractus_warp_m", "fractus wisp warp strength (m)" },
    .{ "cumulus_fractus_warp_period_m", "fractus wisp warp size (m)" },
    .{ "cumulus_profile_drop_m", "density starts below base (m)" },
    .{ "cumulus_dilution_radii", "tower dilution length (radii)" },
};

/// A suffix of a field's name and what a person reads in its place.
const suffixes = [_][2][]const u8{
    .{ "_m_s", " (m/s)" },
    .{ "_m", " (m)" },
    .{ "_least", " min" },
    .{ "_most", " max" },
};

/// The label of the bench's setting `field`: its entry in `named`, else its name less
/// the `sky_` or `cumulus_` its section already says, its suffix spelled out.
pub fn of(comptime field: []const u8) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        for (named) |entry| {
            if (std.mem.eql(u8, entry[0], field)) return entry[1] ++ "";
        }
        var stem = field;
        for ([_][]const u8{ "sky_", "cumulus_" }) |prefix| {
            if (std.mem.startsWith(u8, stem, prefix)) stem = stem[prefix.len..];
        }
        var tail: []const u8 = "";
        for (suffixes) |suffix| {
            if (std.mem.endsWith(u8, stem, suffix[0])) {
                stem = stem[0 .. stem.len - suffix[0].len];
                tail = suffix[1];
                break;
            }
        }
        var spaced: [stem.len]u8 = undefined;
        for (&spaced, stem) |*to, from| to.* = if (from == '_') ' ' else from;
        const final = spaced;
        return final ++ tail ++ "";
    }
}
