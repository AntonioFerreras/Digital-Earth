//! Scene presets: the flags and constants that let one path-tracer kernel render both
//! original scenes. The presets differ in scene content only; the atmosphere and the
//! light transport are the same in both. Values are those of the Taichi branches
//! named below.

const std = @import("std");
const uniforms = @import("uniforms.zig");

pub const Preset = enum {
    /// `main`: heightfield land with the NASA maps, clouds, and stars. Night lights are
    /// off until their look is reworked.
    textured,
    /// `data_prep`: a smooth grey sphere seen through uvwz-canonicalized rays, the
    /// scene the MLP learns and `datagen` samples.
    symmetric,

    pub fn sceneUniforms(preset: Preset) uniforms.SceneUniforms {
        return switch (preset) {
            .textured => build(.{
                .flags = .{ .terrain = true, .clouds = true, .stars = true, .earth_maps = true },
                .cloud_extinction = 0.1,
                .cloud_density = 0.029,
                .albedo_srgb = 0.3,
                .land_height_scale_m = 7800,
                .night_light_scale = 1e-4,
                .star_scale = 1e-7,
            }),
            .symmetric => build(.{
                .flags = .{ .canonicalize = true },
                .cloud_extinction = 0,
                .cloud_density = 0,
                .albedo_srgb = 0.3,
                // No terrain: the scale only lifts surface points for shadow rays.
                .land_height_scale_m = 7800,
                .night_light_scale = 0,
                .star_scale = 0,
            }),
        };
    }
};

/// `scene_uniforms` with light that scatters once only: one bounce in every mode, and
/// the `raymarch` mode leaves out its multiple-scattering table.
pub fn singleScattering(scene_uniforms: uniforms.SceneUniforms) uniforms.SceneUniforms {
    var flags: uniforms.SceneFlags = @bitCast(scene_uniforms.config[0]);
    flags.single_scattering = true;
    var result = scene_uniforms;
    result.config[0] = @bitCast(flags);
    return withBounceLimit(result, 1);
}

/// `scene_uniforms` with at most `limit` bounces.
pub fn withBounceLimit(scene_uniforms: uniforms.SceneUniforms, limit: u32) uniforms.SceneUniforms {
    var result = scene_uniforms;
    result.config[1] = @min(result.config[1], limit);
    return result;
}

/// `scene_uniforms` with the surface from the cube-face tiles.
pub fn withTiles(scene_uniforms: uniforms.SceneUniforms) uniforms.SceneUniforms {
    var flags: uniforms.SceneFlags = @bitCast(scene_uniforms.config[0]);
    flags.tiles = true;
    var result = scene_uniforms;
    result.config[0] = @bitCast(flags);
    return result;
}

/// The water model's parts, each switchable for now to compare it with the previous
/// look (shared/uniforms.slang).
pub const Water = struct {
    glint: bool = true,
    body: bool = true,
    clear_deep_water: bool = true,
    calm_lakes: bool = true,
    wind_map: bool = true,
    roughness_texture: bool = true,
    /// The sea's, in m/s at 10 m, where the wind map is off or holds none.
    wind_speed: f64 = 0.25,
    /// Factors on the roughness texture's default strength and size.
    texture_strength: f64 = 0.02,
    texture_size: f64 = 0.62,
    /// How far the wind map's speed replaces `wind_speed`, 0 to 1.
    wind_map_influence: f64 = 0.4,
    /// The weight of the sea's slope tail, 0 to 1.
    glint_tail: f64 = 1.0,
    /// The roughness texture's streaks, in wavelengths along the wind.
    streak_length: f64 = 4.4,
    /// How far the roughness texture's coordinates bend, in its coarsest wavelengths.
    texture_warp: f64 = 1.4,
    /// The factor on the slope variance the wind adds over a calm sea's.
    wind_roughness: f64 = 1.0,
};

/// The clouds' multiple scattering, after Nubis Cubed (clouds/multiple_scattering.slang).
/// Depths are optical depths at full density. Nubis's published rates apply to its own
/// density sums, so the defaults are a starting point to tune from: Nubis's ratio of
/// its deep to surface rate, and a surface rate of 1 - g of the droplets' phase, the
/// rate at which scattering forgets the light's direction, with the strength that
/// brings the cloud bench's default view to the reference's mean.
pub const CloudScattering = struct {
    strength: f64 = 13.0,
    /// Attenuation rates per optical depth towards the sun: for views away from the sun,
    /// and for views towards it at a cloud's surface and `relaxed_depth` inside it.
    rate_away: f64 = 0.15,
    rate_surface: f64 = 0.15,
    rate_deep: f64 = 0.03,
    relaxed_depth: f64 = 10.0,
    /// The secondary scattering phase's Henyey-Greenstein g, which Nubis does not publish.
    phase_g: f64 = 0.6,
    /// How far the dimensional profile, 0 at a cloud's edge and 1 deep inside, dims the
    /// multiply scattered light towards its edge and the sky's light towards its core,
    /// 0 to 1; and the depth over which it rises.
    profile_strength: f64 = 1.0,
    profile_depth: f64 = 1.0,
};

/// The cloud bench (src/render/CloudBench.zig): clouds in the atmosphere, lit by the
/// sun and the sky above a black planet, path traced next to an approximation of
/// them.
pub const CloudBench = struct {
    view: View = .split,
    /// The approximation's pixels along each axis per pixel of the image: it marches
    /// at the image's size times this and is stretched to it bilinearly. The reference
    /// keeps the image's size.
    render_scale: f64 = 1,
    /// Whether DLSS Super Resolution upscales the approximation, in the viewer alone,
    /// and how. Upscaled, the approximation marches at the size DLSS's quality asks,
    /// jitters, and lets DLSS's history accumulate it.
    upscaling: Upscaling = .{},
    /// The cloud coverage of a pixel from which its motion is the cloud's rather than
    /// the sky's: at 0 any cloud, so that DLSS carries no thin fringe with the sky.
    motion_cloud_coverage: f64 = 0,
    /// Whether the approximation changes every frame, as an upscaler needs: each frame's
    /// rays pass through their pixels' centres shifted by the next Halton (2, 3) point,
    /// and its noise is keyed by the frame rather than by the samples accumulated, which
    /// a moving camera or the wind restarts every frame.
    jitter: bool = false,
    /// Per metre at unit density; the default is a real cumulus's, whose droplets
    /// leave a mean free path of about ten metres.
    extinction: f64 = 0.1,
    /// Each off leaves the other as the only light.
    sun: bool = true,
    sky: bool = true,
    /// These three controls affect the approximation only. With sky enabled the
    /// reference always traces air, clouds, their shadows and the ground together.
    /// Whether the air between the camera and the clouds lights and dims them, or the
    /// clouds lie over the sky behind them.
    aerial_perspective: bool = true,
    /// Whether the clouds' shadows dim the air's light: the sun's beam by the shadows
    /// themselves, and the light of the air's many scatterings by the same blurred
    /// over a far cascade's lines.
    air_cloud_shadows: bool = true,
    /// Whether the clouds' sky and ground lighting varies spatially via cascaded probes
    /// (clouds/sky_probes.slang), including cloud shadows cast onto the ground and air.
    spatial_sky_light: bool = true,
    /// Scattering in the dense core goes on for thousands of bounces.
    bounce_limit: u32 = 4096,
    /// A sky of clouds in place of the config's: a square of `sky_side` tiles a side
    /// about the camera, `sky_tile_m` each, a cloud of its own seed somewhere in every
    /// tile, placed anew each frame, as high, as large and as billowy as the first of
    /// the config's clouds. None with a side of zero.
    sky_side: u32 = 0,
    /// The widest sky the renderer has room for, read when it starts: the sphere
    /// pool has a block for each of its clouds, which sizes what the GPU holds of
    /// them. A `sky_side` past it is held to it.
    sky_side_room: u32 = sky_side_max,
    sky_tile_m: f64 = 3000,
    /// A cumulus sky's tiles in place of `sky_tile_m`: as wide as the widest
    /// mediocris, so that clouds cover a fair-weather sky's share of it and the
    /// largest neighbours touch. A sky that draws congestus, 5 km wide, wants wider.
    sky_cumulus_tile_m: f64 = 2000,
    /// The wind at the clouds' bases, which carries the sky's clouds: its speed, the
    /// way it blows, counter-clockwise from +x seen from above, and how long it has
    /// blown. The layer under the bases is mixed, so its wind is the same at every
    /// height of it.
    sky_wind_m_s: f64 = 10,
    sky_wind_direction_degrees: f64 = 0,
    sky_time_s: f64 = 0,

    /// Upper ice layer. Independent of the cumulus bricks and advected by the sky wind.
    cirrus: Cirrus = .off,
    cirrus_coverage: f64 = 0.48,
    cirrus_density: f64 = 1,
    cirrus_altitude_m: f64 = 10500,
    cirrus_direction_degrees: f64 = 15,
    cirrus_stretch: f64 = 1,
    cirrus_scale: f64 = 1,
    cirrus_seed: u32 = 42,

    /// How the wind changes with height above a cumulus sky's bases, the same over the
    /// whole sky: `sky_shear_m_s_km` more of it per kilometre of rise, toward
    /// `sky_shear_direction_degrees` from the way the wind blows, so that none is a
    /// wind that strengthens with height, a half turn one that weakens, and a
    /// quarter turn one that turns. A thermal rises through it and a spent one lies
    /// in it, so that a cloud leans that way, the more the higher and the older.
    /// Fair-weather cumulus stands in about 2; large-eddy studies reach 9
    /// (`Cumulus.shear_dilution`).
    sky_shear_m_s_km: f64 = 0,
    sky_shear_direction_degrees: f64 = 0,
    /// How far a cumulus sky's clouds gather into streets along the wind, as the
    /// rolls of a windy boundary layer line them up: none for none, 1 for rows with
    /// clear lanes between them.
    sky_streets: f64 = 0,
    /// Which sky: another seed lays its clouds out anew.
    sky_seed: u32 = 0,
    /// The seed of the cumulus the `bubbles` view draws.
    bubble_seed: u32 = 0,
    /// Where the sky's clouds lie: `sky_coverage` of its tiles hold one. Patches
    /// `sky_patch_m` across, which the wind carries with the clouds, swing that share
    /// by `sky_patchiness` at the most between their middles and the gaps between
    /// them, so that clouds gather in places and leave others clear; with none a
    /// tile is as likely to hold a cloud as the next.
    sky_coverage: f64 = 0.6,
    sky_patchiness: f64 = 1.5,
    sky_patch_m: f64 = 8000,
    /// Neyman-Scott convective parent clusters (true Poisson hubs spawning chains of
    /// daughter cumulus); off falls back to a smooth turbulent moisture field unless
    /// `sky_cold_pools` is on.
    sky_clusters: bool = true,
    /// Sparse random-radius cold pools whose interiors clear out clouds and whose
    /// colliding gust-front rims lift curved cumulus arcs (Haerter et al. 2019).
    sky_cold_pools: bool = true,
    /// The sky's clouds' sizes, as multiples of the first of the config's clouds':
    /// between the two, and as many fewer of a size as that size to the power, which
    /// Neggers, Jonker and Siebesma 2003 found 1.7 for the cumulus of a large-eddy
    /// simulation. A cloud's far distances are as many times farther as it is large.
    sky_size_min: f64 = 0.5,
    sky_size_max: f64 = 4,
    sky_size_power: f64 = 1.35,
    /// Whether the sky's clouds are all the recipe's own two rows and one tower, or
    /// each by its seed has its own rows and towers, taller the larger it is; or
    /// whether each is a cumulus of a base and up to two towers (`Cumulus`), whose
    /// density grows from its base as a rising parcel's liquid water does.
    sky_shapes: SkyShapes = .varied,
    /// Cumulus shaping generator when `sky_shapes == .cumulus`: `mounds` uses the
    /// overhauled terraced convective mound engine; `canopy` uses the previous
    /// multi-headed terraced canopy and meandering column method.
    cumulus_shaping: CumulusShaping = .mounds,
    /// Extend the mound grid with low-detail thermal lobes in the outer cascades.
    distant_mounds: bool = false,
    /// A cumulus's spheres blend as metaballs over this share of its base spheres'
    /// mean radius, and its towers' billows bulge out by this share of their reach
    /// more than they cut in.
    sky_smoothing: f64 = 0,
    sky_billow_lean: f64 = 0.5,
    /// What the billows' noise is: this share of it rounded cells, a ball's profile
    /// about each of a lattice's points with a crease where two meet, and the rest
    /// gradient noise folded about zero, whose creases wander across them; and each
    /// finer scale moving the surface this share as far as the one before, a half
    /// where the bumps on a bump are its own shape, as their sizes halve.
    sky_billow_cells: f64 = 1,
    sky_billow_falloff: f64 = 0.5,
    /// How far the coarsest scale moves the surface at most, inward or outward, in
    /// its billows' units, its billows 1.3 of them in size: the less, the less steep
    /// every scale's billows are. That on a sphere whose billows' unit is
    /// `sky_billow_depth_size_m`; on another, less the larger it is, as its size's
    /// power of minus `sky_billow_depth_falloff`, none for alike on all. Both from
    /// the user's picks: 0.45 on the median sphere of the sky's clouds over 1.5 km
    /// wide, 50 m in radius, its unit 0.9 of that; 0.2 on a sphere of 1890 m
    /// (docs/research/20261127-light-network.md).
    sky_billow_depth: f64 = 0.45,
    sky_billow_depth_size_m: f64 = 95,
    sky_billow_depth_falloff: f64 = 0.22,
    /// The finest scale's finer bumps: cells half and a quarter as large as its own,
    /// read with them, each this share as deep as the one before; none for its own
    /// alone. A voxel too large for an octave leaves it out.
    sky_billow_detail: f64 = 0.5,
    /// How varied the two coarser scales' bumps are: the largest this much larger
    /// than the smallest, in height and width alike, and as many of each size as a
    /// surface of `Cumulus.surface_dimension` has parts of it, so that a few stand
    /// out past the many small as nubs; none for bumps all alike.
    sky_billow_variety: f64 = 1,
    /// How far a finer scale's bumps follow the coarser's height: whole on a coarser
    /// bump's crest and none in the crease beside it, so that the creases stay
    /// clean; none for bumps of every scale everywhere.
    sky_billow_valleys: f64 = 0,
    /// How far the billows fade on a sphere's underside: whole down to its sides,
    /// then less the further down its surface faces, to none straight down; none
    /// for billows all around.
    sky_billow_underside: f64 = 0,
    /// Whether the noise that is not rounded cells (`sky_billow_cells`) is a fractal
    /// of gradient noise, each octave read uphill of the ones before by
    /// `sky_billow_distortion` of their slopes, in their own cells, as Houdini's
    /// cloud noise is: rounded patches of every shape with creases between them,
    /// and with rounded cells mixed in what that noise has as its Worley details.
    /// Folded gradient noise where not. A reading first folds over itself at a
    /// distortion of 0.076, on the noise's sharpest crests, and past a half the
    /// patches break into ripples (docs/research/20261127-light-network.md).
    sky_billow_fractal: bool = false,
    sky_billow_distortion: f64 = 0.12,
    /// How strong each of that fractal's three octaves is, of the one before, half
    /// its size: the more, the finer the billows it makes.
    sky_billow_roughness: f64 = 0.6,
    /// How a cumulus is built: its base's rows of spheres as high as this share of the
    /// recipe's reach, of smaller spheres, more of them; its body's dome over the base
    /// as deep as the cloud with no turrets, and with them this share of what its depth
    /// less its first turret's protrusion leaves, the first
    /// turret rising from it by its class's protrusion and on toward the cloud's depth
    /// by a draw raised to `cumulus_turret_reach_power`, so that few reach near it;
    /// its body's columns from this least
    /// share of their widest wide; its turrets but the first this share of their class's
    /// widths wide.
    cumulus_base_height: f64 = 0.5,
    cumulus_body_height: f64 = 0.5,
    cumulus_column_width_least: f64 = 0.4,
    cumulus_turret_width: f64 = 0.5,
    cumulus_turret_reach_power: f64 = 2,
    /// How much a cumulus's turret widens in radius per length it rises, on the whole:
    /// a rising plume spreads as it draws in the air about it. Each turret draws from
    /// none to twice this.
    cumulus_turret_widening: f64 = 0.05,
    /// How many of its widths a cumulus's first turret rises at most, so that only a
    /// short one is narrow.
    cumulus_turret_height_most: f64 = 1.8,
    /// How far a cumulus's first turret lies from its largest thermal's middle: a
    /// Gaussian's spread as a share of that thermal's half extents, cut at twice it.
    cumulus_turret_spread: f64 = 0.25,
    /// The size of a cumulus's spheres, of what they are when it is built of its 448:
    /// smaller ones stand closer and there are as many more as fill the same cloud,
    /// down to `cumulus_sphere_size_least`.
    cumulus_sphere_size: f64 = 1,
    /// How a pulse's column is built. A thermal's radius is a share of how far it has
    /// risen (Scorer 1957 found a quarter for a laboratory thermal), so a column is
    /// `cumulus_pulse_girth` of its height wide to either side at its foot, whatever
    /// its thermal's width, and no wider than that. The height counts from the cloud's
    /// base, not from the ground where the thermal set out, so the share is wider than
    /// Scorer's, by eye: at a quarter a mediocris's body broke into lumps with sky
    /// between them, and at a half all its tops ran together. `cumulus_pulse_balls` of the
    /// columns draw from that on toward a half, where one ball fills a column whole.
    /// A pulse still rising is widest at its head: `cumulus_pulse_heads` of them, each
    /// up to `cumulus_pulse_head` wider at its top than at its foot. The rest have
    /// settled into domes, each up to `cumulus_pulse_taper` narrower at its top. A
    /// column is a pile of spheres and not a stack: each lies `cumulus_pulse_wander`
    /// of its radius off the column's axis, a golden turn about it from the one
    /// below, and is as much smaller as keeps the column's width; its middle lies
    /// `cumulus_pulse_rise` of its radius above the one below's, less than the
    /// recipe's tower's 1.06 so that spheres set off the axis still close on one
    /// another: at 0.65 a sphere overlaps the next but one as far as the next.
    cumulus_pulse_girth: f64 = 0.37,
    cumulus_pulse_balls: f64 = 0.1,
    cumulus_pulse_heads: f64 = 0.25,
    cumulus_pulse_head: f64 = 0.4,
    cumulus_pulse_taper: f64 = 0.5,
    cumulus_pulse_wander: f64 = 0.6,
    cumulus_pulse_rise: f64 = 0.65,
    cumulus_lobe_size: f64 = 0.5,
    /// The shares of a cumulus's spheres its base takes at most and its lobes are left
    /// at least; its pulses' columns take the rest, the first pulses first.
    cumulus_base_spheres: f64 = 0.3,
    cumulus_lobe_spheres: f64 = 0.15,
    /// How deep a cumulus grows, of the depth its class draws for its width.
    cumulus_depth: f64 = 0.95,
    /// How far over the cumulus's bases the inversion lies that stops them: one that
    /// would grow deeper stands this deep and what its updraft overshoots by, so the
    /// widest clouds of a sky top out near one level.
    cumulus_layer_depth_m: f64 = 1600,
    /// What keeps the cumulus of a sky from one shape. Their proportions: a base's
    /// length is up to this many of its widths, and a class's shallowest clouds are
    /// this share shallower than its depth per width and least depth have them. And
    /// what keeps one from being a single dome: the thermals its footprint has at
    /// most, and half as many at least; how far a thermal's middle lies past the rim of
    /// the one it merges with, in its own radii, so that at 1 the two only touch, each
    /// cloud drawing its own between a least and a most, by eye: past 0.6 the domes
    /// stand apart with clefts down to the base, and short of 0.3 they make one round
    /// mass; how far short of the rise its narrowness allows an updraft may
    /// have stalled, each drawing its own, the tallest reaching the cloud's depth; and
    /// how far from a thermal's middle its dome's top may lie, of its half extents,
    /// its flank steep on that side and long on the other.
    /// What keeps a footprint from an ellipse: the chance that a thermal merges with
    /// the one drawn before it and not with any earlier one, so that they lie in a
    /// chain that bends; and how far the thermals are drawn out along the footprint to
    /// reach the length it draws, none where it is only as long as they lie and each
    /// stays round; and how even the thermals' areas are, none where every split of
    /// the footprint's area is as likely, so that one thermal often holds most of it,
    /// and 1 where they are equal.
    cumulus_thermal_chaining: f64 = 0.7,
    cumulus_thermal_stretch: f64 = 0.5,
    cumulus_thermal_evenness: f64 = 0,
    cumulus_length_most: f64 = 3,
    cumulus_depth_spread: f64 = 0.3,
    cumulus_thermals_most: f64 = 5,
    cumulus_thermal_spacing_least: f64 = 0.3,
    cumulus_thermal_spacing_most: f64 = 0.6,
    cumulus_updraft_unevenness: f64 = 0.8,
    cumulus_dome_skew: f64 = 0.6,
    /// How peaked an updraft's dome is: its height is this power of one less the
    /// squared way out to its thermal's rim. A half is a half ellipsoid; toward none
    /// its pulses rise as high at the rim as at the core, a flat top over steep
    /// flanks; one is a paraboloid.
    cumulus_dome_peak: f64 = 0.64,
    /// Chance of a separate fractus patch in a moist, unoccupied mound tile.
    /// Zero leaves just the shreds attached to or shed by existing clouds.
    cumulus_fractus_patch_chance: f64 = 0,
    /// A cumulus's fractus, the scraps of cloud about and between cumulus: the widest
    /// cloud of the sky has up to `cumulus_fractus_most` shreds and a narrower one as
    /// many fewer, each a few small spheres at the level where the air condenses,
    /// which the base's wisps tear ragged; a shred lies up to `cumulus_fractus_reach`
    /// of a tile's edge past its cloud, a half being midway to the next tile's; its
    /// largest sphere's radius is from a half of `cumulus_fractus_radius_m` to all of
    /// it. A shred has long mixed with the dry air about it: its water falls to half
    /// the undiluted cloud's `cumulus_fractus_mixing_m` over the base, whatever its
    /// radius, so that a shorter length leaves it thinner; as long as a shred is wide,
    /// a shred near the base keeps about the half of the little water there that the
    /// extinction of real fractus, 0.01 to 0.05 per metre, asks. They take their
    /// spheres from the cloud's own.
    cumulus_fractus_most: f64 = 12,
    cumulus_fractus_reach: f64 = 0.5,
    cumulus_fractus_radius_m: f64 = 130,
    cumulus_fractus_mixing_m: f64 = 120,
    /// What keeps a shred from an even grey: it is a middle with a tail to either
    /// side, the tails mixing over `cumulus_fractus_mixing_m` and the middle over as
    /// many times that as a draw up to `cumulus_fractus_core`, so that some shreds
    /// have a dense middle and some are thin throughout; its spheres' middles lie
    /// `cumulus_fractus_stretch` of where they would touch apart, the wisps bridging
    /// what a longer one leaves open; and it lies up to `cumulus_fractus_lift` of its
    /// cloud's depth over where the air condenses, a shred higher up having no flat
    /// underside.
    cumulus_fractus_core: f64 = 64,
    cumulus_fractus_stretch: f64 = 1.4,
    cumulus_fractus_lift: f64 = 0.3,
    /// How large a shred's sphere reads its wisps beside it, of what a row's sphere of
    /// the recipe does: larger tears it further from a ball. Past twice, wisps that
    /// large on spheres that small reach bricks the spheres' bands do not, which cuts
    /// them along the bricks' faces.
    cumulus_fractus_wisps: f64 = 1.5,
    /// A shred's wisps' noise is read where a flow carries the place, which bends its
    /// strands: curl noise, which neither gathers nor spreads, its eddies
    /// `cumulus_fractus_warp_period_m` across, a flow of unit strength carrying the
    /// place `cumulus_fractus_warp_m`; none for wisps read in place.
    cumulus_fractus_warp_m: f64 = 15,
    cumulus_fractus_warp_period_m: f64 = 200,
    /// How large a cumulus's body's billows are on each of its spheres, of a varied
    /// tower's on a tower of that radius.
    cumulus_billow_size: f64 = 0.75,
    /// The length over which a cumulus's tower mixes in the dry air about it, in the
    /// tower's radii: its water falls to half the undiluted cloud's that far over
    /// its base, so that a longer one leaves its top denser.
    cumulus_dilution_radii: f64 = 4,
    /// How many side turrets a turret taller than wide grows per width of its height
    /// past its first, out of its top half, and how wide they are, of the turret
    /// where they grow, on the whole.
    cumulus_side_turrets: f64 = 1,
    cumulus_side_turret_width: f64 = 0.4,
    cumulus_side_turret_reach: f64 = 0.4,
    /// How far below a cumulus's base its density starts to grow, none for a base
    /// cut flat: the base's spheres hang below it, and its wisps push out past them.
    /// Each base sphere starts it up to `cumulus_base_spread_m` higher or lower, as
    /// each updraft condenses at its own height, and the starts blend over
    /// `cumulus_base_blend` of the spheres' radii across.
    cumulus_profile_drop_m: f64 = 0,
    cumulus_base_spread_m: f64 = 93.751,
    cumulus_base_blend: f64 = 0.5298,
    /// How far the condensation levels of the rising parcels about a point spread, as
    /// a logistic distribution's scale, none for a base as sharp as the adiabatic
    /// profile's: a cloud's density is their mean extinction, so that its base rises
    /// from nothing over about this. Moisture and temperature spreads of a few
    /// tenths of a g/kg and of a kelvin under a warm base spread the levels some 40
    /// to 65 m, at 125 m per kelvin of dew point depression, whose logistic scale is
    /// √3/π of that; the least of it reads best.
    cumulus_base_softness_m: f64 = 14.708,
    /// How a cumulus's density fades about its billowed surface, over the fade's
    /// width, a base sphere's its fringe and a tower's a voxel: `centred` from its
    /// profile's half a fade in to none half a fade out, so that every trough thins
    /// the cloud that far in; `whole_inside` the same outside the surface and its
    /// profile's within a voxel inside it; `outside` its profile's at the surface and
    /// none half a fade out. The cloud ends where it did whichever.
    cumulus_density_fade: CumulusDensityFade = .outside,
    /// How wide a cumulus's base sphere's fringe is, the fade about its billowed
    /// surface: its own coarsest billows' trough to crest, narrower on a smaller sphere
    /// as its billows are; or that of a cloud of the recipe's size, alike on every one,
    /// which leaves a small cloud mostly fringe.
    cumulus_fringe: CumulusFringe = .sphere,
    /// How far in from a cumulus's edge its density thins, none for no thinning: as
    /// mixing in dry air thins a cloud's margin, little deep in and fast near the
    /// edge. A base thins whole. `cumulus_tower_growing_share` of the towers are still
    /// growing and have no age; the rest draw one up to `cumulus_tower_age_max`, spent,
    /// and thin from their foot up to a height that rises with it, less the higher, so
    /// that a young tower's top stays crisp and an old one's whole height fades.
    cumulus_edge_thinning_m: f64 = 156.25,
    cumulus_tower_age_max: f64 = 1,
    cumulus_tower_growing_share: f64 = 0.5,
    /// How far a cumulus's wisps push its edge in and out all told, none for no wisps:
    /// by their noise about its mean, which spans one, so that the cloud keeps its size. They are whole
    /// at the cloud's base and fall off to none `cumulus_wisp_height` of its depth over
    /// it, as one less the share of that height raised to `cumulus_wisp_falloff`; their noise
    /// repeats every `cumulus_wisp_period_m`. They fade where the cloud's edge faces
    /// down, by how far it does raised to `cumulus_wisp_underside_power`, so that the
    /// underside stays smooth and the flanks fray.
    cumulus_wisp_depth_m: f64 = 489.583,
    cumulus_wisp_height: f64 = 1,
    cumulus_wisp_falloff: f64 = 1.014,
    cumulus_wisp_period_m: f64 = 1488,
    /// `cumulus_wisp_fine` of the wisps' noise is its high frequency read again at
    /// `cumulus_wisp_fine_period_m`, so that the edge frays finer than the period's
    /// noise goes while its large shapes stay; none leaves the period's noise alone.
    cumulus_wisp_fine_period_m: f64 = 250,
    cumulus_wisp_fine: f64 = 0.08,
    cumulus_wisp_underside_power: f64 = 1,
    /// The share of a cumulus's tower spheres, which billow, whose billowed surface the
    /// wisps also push; each draws how much of their whole push it takes, up to
    /// `cumulus_wisped_spheres_max_amount`, and the rest take none.
    cumulus_wisped_spheres: f64 = 0.25,
    cumulus_wisped_spheres_max_amount: f64 = 1,
    /// Where a cloud thins toward its edge, the wisps' noise takes up to
    /// `cumulus_erosion` of what the thinning leaves, and the rest is stretched back
    /// to the whole: the thin of a cloud, and a shred of fractus, which is all thin,
    /// has holes and strands and a denser middle where it was an even veil. The
    /// noise is read at two periods of its own, an eighth of which its largest cells
    /// span: `cumulus_erosion_fine` of it at `cumulus_erosion_fine_period_m` and the
    /// rest at `cumulus_erosion_period_m`. No erosion leaves the thinning smooth.
    cumulus_erosion: f64 = 1,
    cumulus_erosion_period_m: f64 = 750,
    cumulus_erosion_fine_period_m: f64 = 350,
    cumulus_erosion_fine: f64 = 0.5,
    /// With `cumulus_advection` on, a cloud's margin is carried along a flow before
    /// its shape is read, as moving air draws cloud out, in place of the wisps' push
    /// and of the erosion, which are then off: Houdini's Cloud Wispy Noise's way. The
    /// flow is curl noise, which neither gathers nor spreads:
    /// `cumulus_advection_octaves` octaves of eddies, three at most, the coarsest
    /// `cumulus_advection_eddy_size_m` across and each octave's
    /// `cumulus_advection_roughness` times as strong as the one twice its size,
    /// each `cumulus_advection_stretch` times as long along the wind as
    /// across it, which draws the cloud into streaks that bend less the longer;
    /// followed back in `cumulus_advection_steps` steps for as far as a flow of unit
    /// strength carries `cumulus_advection_m`. It reaches `cumulus_advection_depth_m`
    /// under a sphere's surface, less the deeper, and a tower's as far as its age
    /// thins it, so a young tower's top stays crisp. A wind along x carries the cloud
    /// `cumulus_advection_wind_m` more where it lies
    /// `cumulus_advection_wind_distance_m` past a surface, less the nearer, which
    /// trails it downwind. The extinction stays that of the height the cloud is seen
    /// at, so a base stays level.
    cumulus_advection: bool = false,
    cumulus_advection_m: f64 = 150,
    cumulus_advection_eddy_size_m: f64 = 200,
    cumulus_advection_octaves: f64 = 2,
    cumulus_advection_roughness: f64 = 0.79,
    cumulus_advection_stretch: f64 = 1.5,
    cumulus_advection_steps: f64 = 4,
    cumulus_advection_depth_m: f64 = 150,
    cumulus_advection_wind_m: f64 = 0,
    cumulus_advection_wind_distance_m: f64 = 200,
    /// Whether a step of a cloud's growth stops after a run of failed draws, or only
    /// after the recipe's many: a cloud with no room left for a step's spheres would
    /// hold every frame up as long as the rest of the growth together.
    growth_capped: bool = true,
    /// A cloud of the sky farther than `sky_far_m` from the camera grows the first
    /// `sky_far_spheres` of its spheres alone, which are its largest: every part of a
    /// frame that runs a sphere at a time costs by how many there are, and most of a
    /// sky's lie far off. One nearer than `sky_near_m` grows them all, and between the
    /// two the count falls evenly with the distance, its last sphere shrunk by what
    /// part of a sphere the count leaves over, so that none comes or goes at once. With
    /// `sky_far_spheres` at its most every cloud grows them all.
    sky_near_m: f64 = 5000,
    sky_far_m: f64 = 15000,
    sky_far_spheres: u32 = 256,
    /// Disables all cloud noise (billows, wisps, erosion, advection, and base height noise)
    /// without clearing individual sliders.
    disable_noise: bool = false,
    /// Draws the step phase from a blue noise tile over the screen, so that a frame's
    /// noise carries no low frequencies, instead of the hash.
    blue_noise: bool = true,
    /// What lights the approximation: Wrenninge, Kulla and Lundqvist 2013's octaves
    /// (shaders/modes/cloud_bench.slang's `Octaves`), which bake and solve nothing;
    /// the sphere light (shaders/clouds/sphere_graph.slang), its cells made and
    /// solved each frame; or a network fitted to path-traced skies of these clouds
    /// (shaders/clouds/light_network.slang), which reads the cloud about each of the
    /// bricks' nodes and writes the light the sphere light's march reads there; or a
    /// network that reads a stencil of the cloud about a few points along each pixel's
    /// view (shaders/clouds/view_network.slang) and gives the light they scatter
    /// towards the camera, the sun's single scatter marched exactly.
    light: Light = .view_network,
    /// The points along a pixel's view the view network lights in a frame: where the
    /// view's opacity crosses each of as many even shares of it, each drawn anew.
    view_network_points: u32 = 2,
    /// What the view network's narrow taps, narrower than their cascade's bricks, read:
    /// the cloud itself, as it was fitted, or the pyramid's finest level, their bricks'
    /// means, so that no tap's read changes in kind where its cascade does.
    view_network_narrow_taps: NarrowTaps = .cloud,
    /// Whether the view network's light is averaged over the frames at points drawn within a
    /// mean free path of the march's.
    view_network_average: bool = true,
    /// Caps the view-network averaging ball's radius at a brick of the point's cascade, so
    /// that a thin cloud's points stay near it. Off by default: the points then land in
    /// cloud more often than the uncapped ball's, which fall back to the march's point.
    view_network_average_cap: bool = false,
    /// Where the network takes the cloud's depth along each of its directions: from
    /// the ways, rays a brick apart made once a frame, or by a walk from every node,
    /// which is what it was first fitted to and many times slower. With `paths` it reads
    /// nothing: the nodes' light is what paths traced from them find, more of them
    /// each frame, which is what the network is fitted to and far slower still.
    light_network_reads: LightNetworkReads = .ways,
    /// The first cascade whose bricks the network lights at every node rather than at
    /// their corners alone, the light between corners then the network's own and not
    /// their mean; as many as the cascades or more for none. Each brick so lit costs
    /// nineteen more of the network's evaluations.
    light_network_every_node_from: u32 = 7,
    /// Where those nodes that are not corners take the ways' reads: as the mean of
    /// their brick's corners', or by a walk along each way to the side of their brick,
    /// or of the bricks about it, and the mean of the corners there from there on.
    light_network_node_reads: LightNetworkNodeReads = .corner_mean,
    /// Where those walks take the sun's depth at each quarter of a transport mean free
    /// path: by its own walk to its brick's sun plane, by such walks at two points of
    /// every brick crossed and a line through them, or by the brick's mean density to
    /// its sun plane as the ways take it; past the plane, by the sun's rays in each.
    light_network_walk_sun: LightNetworkWalkSun = .each_part,
    /// How the march reads the network's scattered sun between nodes: as their mean, or
    /// as their mean carried from the nodes' depth towards the sun to its step's own at
    /// the rate the network falls with that depth at the nodes.
    light_network_falloff: LightNetworkFalloff = .none,
    /// The sweeps of its solve, from nothing each frame, and the radius their weights
    /// take the sweep's eigenvalues to lie within.
    sphere_light_sweeps: u32 = 16,
    sphere_light_radius: f64 = 0.95,
    /// Where the approximation's march reads it: from the bricks, which hold it at a
    /// few points each, or from the spheres at every step, which is slower and exact.
    sphere_light_read: SphereLightRead = .bricks,
    /// Where the cascades of bricks lie (clouds/BrickMap.zig): each centred on the
    /// camera, or each over what the camera sees, which holds the view about twice
    /// as far in the same bricks and leaves what lies behind the camera coarser.
    cascades_about: CascadesAbout = .camera,
    /// Whether a frame fills every brick, or keeps the bricks of earlier frames and
    /// fills those a cascade's box moved onto, those that came into view, and a slab
    /// of each cascade, one of `bricks_slabs`, in turn: the clouds' bricks then lag
    /// them by up to as many frames as there are slabs, at a fraction of the fill's
    /// cost.
    bricks_fill: BricksFill = .slabs,
    bricks_slabs: Rounds = .@"8",
    /// Maximum bricks filled per incremental frame when `bricks_fill == .slabs` (0 = unlimited).
    /// Deferred brick groups fall back seamlessly to the next coarser cascade until filled.
    bricks_budget: u32 = 8192,
    /// A sky's clouds that grow their spheres anew each frame: one of `spheres_rounds`
    /// in turn, and any whose place, size or seed changed; the rest keep theirs, which
    /// then lag a change of the clouds' settings by up to as many frames.
    spheres_rounds: Rounds = .@"8",
    /// Whether a sphere more than `sphere_light_cell_depth` transport mean free paths
    /// in radius has one cell, as every sphere of the first sphere light had, or is
    /// cut into the cells of 7, 15 or 27 sites inside it: one field over a sphere
    /// thicker than about 3 loses the sun's light under its lit surface, and at 5.2
    /// clouds 2 and 4 times the recipe's size at 0.2 per metre are lit as well as one
    /// of its size (docs/outlines/20261126-sphere-light-cut-cells.md).
    sphere_light_cells: SphereLightCells = .cut,
    sphere_light_cell_depth: f64 = 5.2,
    /// The sweeps of the cut cells and the whole ones about them, unweighted, on from
    /// the solve of every sphere's whole cell.
    sphere_light_cut_sweeps: u32 = 4,
    /// Whether the sun's table leaves a cut sphere's light as its cells solve it: the
    /// table was fitted to the errors of whole cells, which cut ones do not make.
    sphere_light_cut_skips_table: bool = true,
    /// Whether a whole sphere's light is read no lower within a transport mean free
    /// path of its surface than the diffusion allows there, a floor its one field
    /// falls through below a free surface it lights from inside.
    sphere_light_surface_floor: bool = false,
    /// How far a ray from a cell's exposed surface is followed to the cell it takes
    /// light from; past it the ray sees the sky.
    sphere_light_reach_m: f64 = 1000,
    /// The sweeps of the whole cells on from the light of the clouds past that reach,
    /// which the cells' light after the sweeps before gives off, through a field of
    /// voxels as wide as the reach (shaders/modes/cloud_far.slang); none to leave that
    /// light out, the rays seeing the clear sky past the reach.
    sphere_light_far_sweeps: u32 = 2,
    /// The approximation's steps along the view, as a multiple of those its march would
    /// take at MARCH_STEP_VOXELS (modes/cloud_bench.slang): fewer leave the converged
    /// image as it is, the march being jittered, and add a little noise, which the
    /// blue noise keeps fine.
    view_steps: f64 = 0.25,
    /// Whether those steps lengthen with the depth the march has attenuated by: its
    /// light falls as exp(-depth), so that deep in a cloud a step may be as many
    /// times longer as it is one more than that depth, where without it every step of
    /// a cloud that fills the first cascade is as short as at its surface.
    view_steps_lengthen: bool = true,
    /// The optical depths past which the approximation stops marching: along the view,
    /// where what lies behind is dimmed by exp(-depth), and towards the sun, where the
    /// beam is, deeper by the log of the phase over the isotropic one.
    view_depth_max: f64 = 3 * std.math.ln10,
    sun_depth_max: f64 = 6,
    /// Where each of the config's `cloud_volumes` lies, by its place in that list.
    volumes: [volume_count]Placement = @splat(.{}),

    /// `preview` draws the clouds' density alone, white over the sky, for placing
    /// them; `cascades` colours them by the cascade the view reads them from, the
    /// colours' swatches from the first cascade on in the image's bottom left corner:
    /// neither accumulation runs for these two. `bubbles` draws the top of one cumulus,
    /// of seed `bubble_seed`, from above: its footprint, its thermals and its bubbles.
    pub const View = enum { reference, approximation, split, @"error", coverage, preview, cascades, classes, parts, depth, motion, reprojection, bubbles };

    pub const Upscaling = struct {
        upscaler: Upscaler = .dlss,
        dlss_quality: DlssQuality = .balanced,
        dlss_preset: DlssPreset = .m,
    };
    pub const Upscaler = enum { off, dlss };
    /// As `gpu.Device.DlssQuality` and `gpu.DlssFeature.Preset`.
    pub const DlssQuality = enum { dlaa, quality, balanced, performance, ultra_performance };
    pub const DlssPreset = enum { default, k, l, m };

    /// The clouds the config names at most, and its name for a slot that holds one.
    pub const volume_count = 4;
    pub const cloud_name = "procedural";
    pub const Light = enum { octaves, sphere_light, light_network, view_network };
    pub const view_network_points_max = 4;
    pub const NarrowTaps = enum(u8) { cloud, pyramid };
    pub const SphereLightRead = enum(u8) { bricks, spheres };
    pub const LightNetworkReads = enum(u8) { ways, walks, paths };
    pub const LightNetworkFalloff = enum(u8) { none, sun_depth };
    pub const LightNetworkNodeReads = enum(u8) { corner_mean, marched, marched_past };
    pub const LightNetworkWalkSun = enum(u8) { each_part, twice_a_brick, brick_mean };
    pub const SphereLightCells = enum(u8) { whole, cut };
    pub const CascadesAbout = enum(u8) { camera, view };
    pub const BricksFill = enum(u8) { every_brick, slabs };
    /// How many frames take turns at a job, a power of two.
    pub const Rounds = enum(u3) { @"1", @"2", @"4", @"8", @"16" };
    pub const SkyShapes = enum(u8) { recipe, varied, cumulus };
    /// Matches the formation indices in shaders/clouds/cirrus.slang.
    pub const Cirrus = enum(u8) { off, mixed, fibratus, uncinus, spissatus, floccus, castellanus, radiatus, vertebratus, intortus, duplicatus };

    pub const CumulusShaping = enum(u8) { mounds, canopy };
    pub const CumulusDensityFade = enum(u8) { centred, whole_inside, outside };
    pub const CumulusFringe = enum(u8) { recipe, sphere };

    /// What a cumulus of the sky draws its shape and water from, each between the two
    /// of a range: its class's shape (`classes`), its base's length per width; the share
    /// of the adiabatic liquid water at its base, the droplets per cubic metre,
    /// maritime to polluted, drawn evenly in their logarithm, and the liquid water a
    /// metre of rise condenses, kg/m^3/m, cold base to warm.
    pub const Cumulus = struct {
        /// A class of cumulus: its width and its depth from base to top, metres; its
        /// depth per width; its turrets; their width, metres; how far a turret sticks
        /// out above the cloud's surface about it, per its width.
        pub const Class = struct {
            width_m: [2]f64,
            depth_m: [2]f64,
            depth_per_width: [2]f64,
            turrets: [2]f64,
            turret_width_m: [2]f64,
            protrusion_per_width: [2]f64,
        };
        /// Humilis, one dome wider than deep; mediocris, about as deep as wide, its
        /// columns its whole height; congestus, deeper than wide, with turrets
        /// over its upper half that stand on columns. "About as deep" is taken within
        /// a quarter either way.
        pub const classes = [3]Class{
            .{ .width_m = .{ 180, 1400 }, .depth_m = .{ 130, 520 }, .depth_per_width = .{ 0.22, 0.52 }, .turrets = .{ 0, 0 }, .turret_width_m = .{ 0, 0 }, .protrusion_per_width = .{ 0, 0 } },
            .{ .width_m = .{ 600, 3200 }, .depth_m = .{ 400, 1950 }, .depth_per_width = .{ 0.36, 1.05 }, .turrets = .{ 0, 0 }, .turret_width_m = .{ 0, 0 }, .protrusion_per_width = .{ 0, 0 } },
            .{ .width_m = .{ 1000, 5000 }, .depth_m = .{ 2000, 6000 }, .depth_per_width = .{ 1, 3 }, .turrets = .{ 3, 10 }, .turret_width_m = .{ 300, 1500 }, .protrusion_per_width = .{ 1, 2.5 } },
        };
        pub const canopy_classes = [3]Class{
            .{ .width_m = .{ 150, 1500 }, .depth_m = .{ 50, 700 }, .depth_per_width = .{ 0, 1 }, .turrets = .{ 0, 0 }, .turret_width_m = .{ 0, 0 }, .protrusion_per_width = .{ 0, 0 } },
            .{ .width_m = .{ 500, 4000 }, .depth_m = .{ 450, 2000 }, .depth_per_width = .{ 0.45, 1.15 }, .turrets = .{ 0, 0 }, .turret_width_m = .{ 0, 0 }, .protrusion_per_width = .{ 0, 0 } },
            .{ .width_m = .{ 1000, 5000 }, .depth_m = .{ 2000, 6000 }, .depth_per_width = .{ 1, 3 }, .turrets = .{ 3, 10 }, .turret_width_m = .{ 300, 1500 }, .protrusion_per_width = .{ 1, 2.5 } },
        };
        /// A sky draws its clouds from the first this many of `classes`.
        pub const classes_drawn = 2;
        comptime {
            std.debug.assert(classes_drawn >= 1 and classes_drawn <= classes.len);
        }
        /// A cumulus's base is no shorter than it is wide.
        pub const length_least = 1.0;
        /// A cumulus's surface's fractal dimension: a part of it has this power of
        /// one over a size as many parts of that size. Lovejoy 1982 measured 1.35 for
        /// the perimeters of clouds' areas, one less; Kolmogorov's scaling gives a
        /// turbulent interface 7/3 (Hentschel and Procaccia 1984); Siebesma and Jonker
        /// 2000 found 2.36 for the surfaces of a large-eddy simulation's cumulus.
        pub const surface_dimension = 7.0 / 3.0;
        pub const adiabatic_share = [2]f64{ 0.7, 0.95 };
        pub const droplets = [2]f64{ 5e7, 1e9 };
        pub const water_per_rise = [2]f64{ 1.5e-6, 2.5e-6 };
        /// A thermal of radius r and buoyancy B rises at this times sqrt(g B r)
        /// (Scorer 1957's laboratory thermals).
        pub const thermal_froude = 1.2;
        /// A cumulus's core's buoyancy: half a kelvin of virtual temperature over the
        /// air about it, of 300.
        pub const core_buoyancy = 0.5 / 300.0;
        /// How much faster a cumulus's core mixes in dry air per unit of shear, 1/s:
        /// Drueke, Kirshbaum and Kollias 2021 found 40 to 50% more at 9 m/s per km.
        pub const shear_dilution = 0.45 / 9e-3;
        /// The inversion's buoyancy frequency, 1/s: an updraft rising at w overshoots
        /// it by w over this.
        pub const inversion_stability = 0.02;
        /// How far apart a boundary layer's rolls lie, in its depths: 2 to 6 are
        /// seen.
        pub const street_spacing_depths = 3.0;
        /// The widest updraft of a cumulus: the widest congestus's body.
        const updraft_radius_max_m = 0.5 * classes[classes.len - 1].width_m[1];
        const water_density = 1000.0;

        /// The extinction per metre `dz` metres above the base of a tower that mixes in
        /// the dry air about it over `dilution` metres: the adiabatic droplets'
        /// extinction, 2 pi cbrt(N) (3 / (4 pi rho_w))^(2/3) times the liquid water to
        /// the 2/3, diluted by f0 / (1 + dz / L). The shaders' `cumulus_extinction` is
        /// the same of a softened height, which leaves the most it reaches alone.
        pub fn extinction(dz: f64, dilution: f64, f0: f64, n: f64, gamma: f64) f64 {
            const k = 2 * std.math.pi * std.math.cbrt(n) * std.math.pow(f64, 3.0 / (4.0 * std.math.pi * water_density), 2.0 / 3.0);
            return k * std.math.pow(f64, gamma * dz, 2.0 / 3.0) * f0 / (1 + dz / dilution);
        }

        /// The most of `extinction` over the ranges, for towers that mix over
        /// `dilution_radii` of their radii: at the widest updraft's peak, twice its
        /// dilution length up, with the most water and droplets.
        pub fn extinctionMax(dilution_radii: f64) f64 {
            const dilution = dilution_radii * updraft_radius_max_m;
            return extinction(2 * dilution, dilution, adiabatic_share[1], droplets[1], water_per_rise[1]);
        }
    };
    /// FRACTUS_SPHERES in shaders/modes/cloud_spheres.slang.
    const shred_spheres = 5;
    /// A float of the uniforms holds it whole.
    pub const sky_seed_max = 9999;
    /// `sky_side` at most: a square of 3 km tiles reaches past the second-last
    /// cascade's box on every side of the camera, so that the last holds clouds too;
    /// the square's clouds fill the sphere pool's blocks (clouds/Spheres.zig's
    /// `clouds_max`).
    pub const sky_side_max = 96;
    /// The clouds the sphere pool needs blocks for: the widest sky's, and the
    /// config's own.
    pub fn cloudsRoom(bench: CloudBench) u32 {
        const side: u32 = @min(bench.sky_side_room, sky_side_max);
        return @max(side * side, volume_count);
    }

    /// `sky_far_spheres` at most: all a cloud grows (clouds/Spheres.zig's
    /// `cloud_spheres_max`).
    pub const sky_far_spheres_max = 1024;
    /// The least `cumulus_sphere_size`: its spheres fill a cumulus's block, the 448 at
    /// size 1 of the block less its 64 coarse spheres (CUMULUS_SPHERES and
    /// COARSE_SPHERE_BASE in the shaders).
    pub const cumulus_sphere_size_least = @exp(@log(448.0 / @as(comptime_float, sky_far_spheres_max - 64)) / 3.0);
    /// The most sweeps the panel offers of the sphere light's solve.
    pub const sphere_light_sweeps_max = 64;
    /// The panel's `sky_wind_m_s` at most, a gale's.
    pub const sky_wind_max_m_s = 30;
    /// The panel's `sky_shear_m_s_km` at most: the strongest the large-eddy studies ran.
    pub const sky_shear_max_m_s_km = 10;
    const gravity_m_s2 = 9.81;

    /// A cloud's box with its base at `base_altitude_m`, its own frame moved `x_m` and
    /// `z_m` along the planet-centred frame's, scaled by `scale` and turned by
    /// `yaw_degrees` about the centre of its base. The default base is a cumulus's
    /// over the southern Great Plains on a summer afternoon, where the surface air
    /// condenses 2 km up.
    pub const Placement = struct {
        base_altitude_m: f64 = 2000,
        x_m: f64 = 0,
        z_m: f64 = 0,
        /// Counter-clockwise seen from above.
        yaw_degrees: f64 = 0,
        /// The density per metre stays, so that a larger cloud is also thicker.
        scale: f64 = 1,

        pub fn yaw(placement: Placement) f64 {
            return std.math.degreesToRadians(placement.yaw_degrees);
        }

        /// Where the pivot of `box` lies, in the bench frame.
        pub fn pivotAt(placement: Placement, box: Box) [3]f64 {
            const pivot = box.pivot();
            return .{ pivot[0] + placement.x_m / metres_per_unit, placement.base_altitude_m / metres_per_unit, pivot[2] + placement.z_m / metres_per_unit };
        }

        /// Where the point `q` of `box`'s own frame lies, in the bench frame.
        pub fn place(placement: Placement, box: Box, q: [3]f64) [3]f64 {
            const pivot = box.pivot();
            const at = placement.pivotAt(box);
            const xz = turn(.{ placement.scale * (q[0] - pivot[0]), placement.scale * (q[2] - pivot[2]) }, placement.yaw());
            return .{ at[0] + xz[0], at[1] + placement.scale * (q[1] - pivot[1]), at[2] + xz[1] };
        }
    };

    /// A box in a cloud's own frame, bench units, whose origin is its recipe's.
    pub const Box = struct {
        min_corner: [3]f32,
        extent: [3]f64,

        /// The centre of its base, which a placement scales and turns it about.
        pub fn pivot(box: Box) [3]f64 {
            return .{ box.min_corner[0] + 0.5 * box.extent[0], box.min_corner[1], box.min_corner[2] + 0.5 * box.extent[2] };
        }
    };

    /// Bench units per recipe unit of a cloud placed at scale one: a hundred metres.
    pub const recipe_unit = 10;
    /// The box a placement moves a cloud by: it holds the recipe's clouds of the seeds
    /// 1, 7 and 42, billows and all.
    pub const cloud_box: Box = .{ .min_corner = .{ -58, -11.5, -41 }, .extent = .{ 116, 75, 82 } };

    /// `xz` turned by `angle` radians about the vertical, counter-clockwise seen from
    /// above: +x towards -z.
    pub fn turn(xz: [2]f64, angle: f64) [2]f64 {
        const c = @cos(angle);
        const s = @sin(angle);
        return .{ c * xz[0] + s * xz[1], c * xz[1] - s * xz[0] };
    }

    /// The edge of the sky's tiles, metres.
    /// How many tiles of the sky a cloud's spheres may lie from its own: a cumulus's
    /// by half its widest class's longest base, its fractus's reach and a shred's
    /// length past it.
    pub fn cumulusClasses(bench: CloudBench) [3]Cumulus.Class {
        return if (bench.cumulus_shaping == .canopy) Cumulus.canopy_classes else Cumulus.classes;
    }

    pub fn skyReachTiles(bench: CloudBench) f64 {
        if (bench.sky_shapes != .cumulus) return 1;
        const classes = bench.cumulusClasses();
        const widest = classes[Cumulus.classes_drawn - 1].width_m[1];
        const shred = 2 * shred_spheres * bench.cumulus_fractus_radius_m * @max(bench.cumulus_fractus_stretch, 1);
        // Shear leans a cloud no farther than it is deep.
        const leaned = if (bench.sky_shear_m_s_km != 0) bench.cumulus_depth * classes[Cumulus.classes_drawn - 1].depth_m[1] else 0;
        return @ceil((0.5 * widest * @max(bench.cumulus_length_most, Cumulus.length_least) + shred + leaned) / bench.skyTileM() + bench.cumulus_fractus_reach + 0.6);
    }

    pub fn skyTileM(bench: CloudBench) f64 {
        return if (bench.sky_shapes == .cumulus) bench.sky_cumulus_tile_m else bench.sky_tile_m;
    }

    /// Size the cheap horizon grid in world units. The full-detail grid
    /// keeps its fixed sphere budget and hands off sooner at tighter spacing.
    pub const DistantGrid = struct {
        pub const radius = 240_000 / metres_per_unit;
        // Bound custom presets at the viewer's minimum spacing (1 km).
        pub const max_side = 480;
        side: u32 = 0,
        near_radius: f32 = 0,

        pub fn init(tile: f32, near_side: u32) DistantGrid {
            // A multiple of eight gives whole 64-thread placement groups.
            const width: u32 = @intFromFloat(@ceil(@min(max_side, 2 * radius / tile)));
            return .{
                .side = std.mem.alignForward(u32, width, 8),
                // Finish the handoff before the outer fade even for sparse skies.
                .near_radius = @min(0.5 * @as(f32, @floatFromInt(near_side)) * tile, 0.8 * radius),
            };
        }
    };

    /// Metres per bench unit.
    pub const metres_per_unit = 10;
    /// PLANET_RADIUS in common/constants.slang.
    const planet_radius_m = 6371e3;

    /// Where the bench frame's origin lies, the planet's surface on its +Y axis, in
    /// metres, and its metres per unit.
    pub const origin = [4]f32{ 0, planet_radius_m, 0, metres_per_unit };

    /// Everything but where the light is taken and the sample counts, which the mode
    /// sets.
    pub fn benchUniforms(bench: CloudBench, single_scattering: bool, image: [2]u32) uniforms.CloudBenchUniforms {
        const distant = bench.distant_mounds and bench.sky_side > 0 and bench.sky_shapes == .cumulus and bench.cumulus_shaping == .mounds;
        const flags: uniforms.CloudBenchFlags = .{ .distant_mounds = distant, .sun = bench.sun, .sky = bench.sky, .blue_noise = bench.blue_noise, .sphere_light = bench.light == .sphere_light or bench.light == .light_network, .sphere_light_direct = bench.light == .sphere_light and bench.sphere_light_read == .spheres, .view_cascades = bench.cascades_about == .view, .bricks_kept = bench.bricks_fill == .slabs, .bricks_slabs_log2 = @backingInt(bench.bricks_slabs), .spheres_rounds_log2 = @backingInt(bench.spheres_rounds), .sphere_light_cut_skips_table = bench.sphere_light_cells == .cut and bench.sphere_light_cut_skips_table, .sphere_light_surface_floor = bench.sphere_light_surface_floor, .light_network = bench.light == .light_network, .deep_steps = bench.view_steps_lengthen, .growth_cap = bench.growth_capped, .aerial_perspective = bench.aerial_perspective, .air_shadows = bench.air_cloud_shadows, .view_network = bench.light == .view_network, .narrow_pyramid = bench.view_network_narrow_taps == .pyramid, .view_average = bench.view_network_average, .view_average_cap = bench.view_network_average_cap, .cumulus_canopy = bench.cumulus_shaping == .canopy, .jitter = bench.jitter, .sky_clusters = bench.sky_clusters, .sky_cold_pools = bench.sky_cold_pools, .spatial_sky = bench.spatial_sky_light };
        const wind_turn = std.math.degreesToRadians(bench.sky_wind_direction_degrees);
        const wind_way = [2]f64{ @cos(wind_turn), @sin(wind_turn) };
        const drift = bench.sky_wind_m_s * bench.sky_time_s / metres_per_unit;
        const shear_turn = wind_turn + std.math.degreesToRadians(bench.sky_shear_direction_degrees);
        const cirrus_turn = std.math.degreesToRadians(bench.cirrus_direction_degrees);
        const cirrus_scale = @max(bench.cirrus_scale, 0.25);
        const shear_per_unit = bench.sky_shear_m_s_km * 1e-3 * metres_per_unit;
        return .{
            .medium = .{ @floatCast(if (bench.sky_side > 0 and bench.sky_shapes == .cumulus) Cumulus.extinctionMax(bench.cumulus_dilution_radii) else bench.extinction), if (bench.sphere_light_cells == .cut) @floatCast(bench.sphere_light_cell_depth) else 0, @floatCast(@exp(-bench.view_depth_max)), @floatCast(bench.sun_depth_max) },
            .origin = origin,
            .centre = @splat(0),
            .march = .{ @floatCast(bench.view_steps), @floatCast(bench.sphere_light_reach_m / metres_per_unit), @floatFromInt(bench.sphere_light_sweeps), @floatCast(bench.sphere_light_radius) },
            .options = .{ @backingInt(bench.view), if (single_scattering) 1 else bench.bounce_limit, @bitCast(flags), bench.sphere_light_cut_sweeps },
            .samples = .{ 0, 0, bench.bubble_seed, 0 },
            .sky = .{
                @floatFromInt(@min(bench.sky_side, bench.sky_side_room)),
                @floatCast(bench.skyTileM() / metres_per_unit),
                @floatCast(drift * wind_way[0]),
                @floatCast(drift * wind_way[1]),
            },
            .sky_far = .{ @floatCast(bench.sky_near_m / metres_per_unit), @floatCast(bench.sky_far_m / metres_per_unit), @floatFromInt(bench.sky_far_spheres), @floatCast(bench.skyReachTiles()) },
            .sky_cover = .{ @floatCast(bench.sky_coverage), @floatCast(bench.sky_patchiness), @floatCast(bench.sky_patch_m / bench.skyTileM()), @floatFromInt(@backingInt(bench.sky_shapes)) },
            .sky_sizes = .{ @floatCast(bench.sky_size_min), @floatCast(@max(bench.sky_size_min, bench.sky_size_max)), @floatCast(bench.sky_size_power), @floatFromInt(bench.sky_seed) },
            .far_light = .{ bench.sphere_light_far_sweeps, @backingInt(bench.light_network_reads), bench.light_network_every_node_from, if (bench.light == .light_network and bench.light_network_reads != .paths) @backingInt(bench.light_network_falloff) else 0 },
            // Bricks out of the camera's view are filled with every scale of billows, as those in it.
            .detail = .{ uniforms.billow_scales, @backingInt(bench.light_network_node_reads), @backingInt(bench.light_network_walk_sun), @min(bench.view_network_points, view_network_points_max) },
            .sky_shape = .{ @floatCast(bench.sky_smoothing), @floatCast(bench.sky_billow_lean), @floatCast(bench.cumulus_billow_size), @floatCast(bench.cumulus_dilution_radii) },
            .wisps = .{ @floatCast(if (bench.disable_noise or bench.cumulus_advection) 0 else bench.cumulus_wisp_depth_m / metres_per_unit), @floatCast(bench.cumulus_wisp_period_m / metres_per_unit), @floatCast(bench.cumulus_wisp_height), @floatCast(bench.cumulus_wisp_falloff) },
            .wisps_fine = .{ @floatCast(bench.cumulus_wisp_fine_period_m / metres_per_unit), @floatCast(bench.cumulus_wisp_fine), @floatCast(bench.cumulus_fractus_warp_m / metres_per_unit), @floatCast(bench.cumulus_fractus_warp_period_m / metres_per_unit) },
            .bases = .{ @floatCast(bench.cumulus_profile_drop_m / metres_per_unit), @floatCast(if (bench.disable_noise) 0 else bench.cumulus_base_spread_m / metres_per_unit), @floatCast(bench.cumulus_base_blend), @floatCast(bench.cumulus_base_softness_m / metres_per_unit) },
            .edges = .{ @floatCast(bench.cumulus_edge_thinning_m / metres_per_unit), @floatCast(bench.cumulus_tower_age_max), @floatCast(bench.cumulus_tower_growing_share), @floatCast(bench.cumulus_wisp_underside_power) },
            .cumulus_shape = .{ @floatCast(bench.cumulus_base_height), @floatCast(bench.cumulus_body_height), @floatCast(bench.cumulus_column_width_least), @floatCast(bench.cumulus_turret_width) },
            .cumulus_turrets = .{ @floatCast(bench.cumulus_turret_reach_power), @floatCast(bench.cumulus_turret_widening), @floatCast(bench.cumulus_turret_height_most), @floatCast(bench.cumulus_turret_spread) },
            .cumulus_columns = .{ @floatCast(bench.cumulus_sphere_size), @floatCast(bench.cumulus_lobe_size), @floatCast(bench.cumulus_base_spheres), @floatCast(bench.cumulus_lobe_spheres) },
            .cumulus_sides = .{ @floatCast(bench.cumulus_side_turrets), @floatCast(bench.cumulus_side_turret_width), @floatCast(bench.cumulus_side_turret_reach), @floatCast(bench.cumulus_layer_depth_m / metres_per_unit) },
            .sky_billows = .{ @floatCast(bench.sky_billow_cells), @floatCast(bench.sky_billow_falloff), @floatCast(bench.sky_billow_detail), @floatCast(bench.sky_billow_variety) },
            .cumulus_updrafts = .{ @floatCast(bench.cumulus_thermals_most), @floatCast(bench.cumulus_thermal_spacing_most), @floatCast(bench.cumulus_updraft_unevenness), @floatCast(bench.cumulus_length_most) },
            .cumulus_footprints = .{ @floatCast(bench.cumulus_thermal_chaining), @floatCast(bench.cumulus_thermal_stretch), @floatCast(bench.cumulus_thermal_evenness), @floatCast(bench.cumulus_thermal_spacing_least) },
            .cumulus_domes = .{ @floatCast(bench.cumulus_dome_skew), @floatCast(bench.cumulus_dome_peak), @floatCast(bench.cumulus_depth_spread), @floatCast(bench.cumulus_pulse_head) },
            .cumulus_fractus = .{ @floatCast(bench.cumulus_fractus_most), @floatCast(bench.cumulus_fractus_reach * bench.skyTileM() / metres_per_unit), @floatCast(bench.cumulus_fractus_radius_m / metres_per_unit), @floatCast(bench.cumulus_fractus_mixing_m / metres_per_unit) },
            .advection = .{ @floatCast(if (!bench.disable_noise and bench.cumulus_advection) bench.cumulus_advection_m / metres_per_unit else 0), @floatCast(bench.cumulus_advection_eddy_size_m / metres_per_unit), @floatCast(bench.cumulus_advection_roughness), @floatCast(@round(bench.cumulus_advection_steps)) },
            .advection_edges = .{ @floatCast(bench.cumulus_advection_depth_m / metres_per_unit), @floatCast(if (bench.disable_noise) 0 else bench.cumulus_advection_wind_m / metres_per_unit), @floatCast(bench.cumulus_advection_wind_distance_m / metres_per_unit), @floatCast(@round(bench.cumulus_advection_octaves)) },
            .advection_shape = .{ @floatCast(bench.cumulus_advection_stretch), @floatCast(bench.cumulus_fractus_patch_chance), 0, 0 },
            .billow_depth = .{ @floatCast(if (bench.disable_noise) 0 else bench.sky_billow_depth), @floatCast(bench.sky_billow_roughness), @floatCast(bench.sky_billow_depth_size_m / metres_per_unit), @floatCast(bench.sky_billow_depth_falloff) },
            .billow_shape = .{ @floatCast(bench.sky_billow_valleys), @floatCast(bench.sky_billow_underside), @floatFromInt(@intFromBool(bench.sky_billow_fractal)), @floatCast(bench.sky_billow_distortion) },
            .erosion = .{ @floatCast(if (bench.disable_noise or bench.cumulus_advection) 0 else bench.cumulus_erosion), @floatCast(bench.cumulus_erosion_period_m / metres_per_unit), @floatCast(bench.cumulus_erosion_fine_period_m / metres_per_unit), @floatCast(bench.cumulus_erosion_fine) },
            .cumulus_pulses = .{ @floatCast(bench.cumulus_pulse_heads), @floatCast(bench.cumulus_pulse_taper), @floatCast(bench.cumulus_pulse_wander), 1.0 / (Cumulus.inversion_stability * metres_per_unit) },
            .cumulus_girths = .{ @floatCast(bench.cumulus_pulse_girth), @floatCast(bench.cumulus_pulse_balls), @floatCast(bench.cumulus_pulse_rise), @floatCast(bench.cumulus_depth) },
            .cumulus_density = .{ @floatFromInt(@backingInt(bench.cumulus_density_fade)), @floatFromInt(@intFromBool(bench.cumulus_fringe == .sphere)), @floatCast(if (bench.disable_noise) 0 else bench.cumulus_wisped_spheres), @floatCast(bench.cumulus_wisped_spheres_max_amount) },
            .cumulus_shreds = .{ @floatCast(bench.cumulus_fractus_lift), @floatCast(bench.cumulus_fractus_core), @floatCast(bench.cumulus_fractus_stretch), @floatCast(bench.cumulus_fractus_wisps) },
            .wind = .{ @floatCast(wind_way[0]), @floatCast(wind_way[1]), @floatCast(bench.sky_streets), @floatCast(Cumulus.street_spacing_depths * bench.volumes[0].base_altitude_m / bench.skyTileM()) },
            .shear = .{
                @floatCast(shear_per_unit * @cos(shear_turn)),
                @floatCast(shear_per_unit * @sin(shear_turn)),
                @floatCast(Cumulus.thermal_froude * @sqrt(gravity_m_s2 * Cumulus.core_buoyancy * metres_per_unit)),
                @floatCast(1 + Cumulus.shear_dilution * @abs(bench.sky_shear_m_s_km) * 1e-3),
            },
            .render = bench.renderSize(image) ++ [2]u32{ 0, 0 },
            .jitter = @splat(0),
            .previous_forward = @splat(0),
            .previous_right = @splat(0),
            .previous_up = @splat(0),
            .motion = .{ 0, 0, 0, @floatCast(bench.motion_cloud_coverage) },
            .exposure = @splat(0),
            .cirrus = .{
                @floatFromInt(@backingInt(bench.cirrus)),
                @floatCast(bench.cirrus_coverage),
                @floatCast(bench.cirrus_density),
                @floatCast(bench.cirrus_altitude_m),
            },
            .cirrus_flow = .{
                @floatCast(@cos(cirrus_turn) / cirrus_scale),
                @floatCast(@sin(cirrus_turn) / cirrus_scale),
                @floatCast(@max(bench.cirrus_stretch, 0.25)),
                @floatFromInt(bench.cirrus_seed),
            },
        };
    }

    /// The approximation's size for an image of `image` pixels, a pixel at least.
    pub fn renderSize(bench: CloudBench, image: [2]u32) [2]u32 {
        var size: [2]u32 = undefined;
        for (&size, image) |*axis, whole| axis.* = @max(1, @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(whole)) * bench.render_scale))));
        return size;
    }
};

/// `scene_uniforms` with `cloud_scattering`.
pub fn withCloudScattering(scene_uniforms: uniforms.SceneUniforms, cloud_scattering: CloudScattering) uniforms.SceneUniforms {
    const s = cloud_scattering;
    var result = scene_uniforms;
    result.cloud_scattering = .{ @floatCast(s.strength), @floatCast(s.rate_away), @floatCast(s.rate_surface), @floatCast(s.rate_deep) };
    result.cloud_profile = .{ @floatCast(s.profile_strength), @floatCast(s.profile_depth), @floatCast(s.relaxed_depth), @floatCast(s.phase_g) };
    return result;
}

/// `scene_uniforms` with `water`.
pub fn withWater(scene_uniforms: uniforms.SceneUniforms, water: Water) uniforms.SceneUniforms {
    var flags: uniforms.SceneFlags = @bitCast(scene_uniforms.config[0]);
    flags.water_glint = water.glint;
    flags.water_body = water.body;
    flags.clear_deep_water = water.clear_deep_water;
    flags.calm_lakes = water.calm_lakes;
    flags.wind_map = water.wind_map;
    flags.roughness_texture = water.roughness_texture;
    var result = scene_uniforms;
    result.config[0] = @bitCast(flags);
    result.water = .{ @floatCast(water.wind_speed), @floatCast(water.texture_strength), @floatCast(water.texture_size), @floatCast(water.wind_map_influence) };
    result.glint = .{ @floatCast(water.glint_tail), @floatCast(water.streak_length), @floatCast(water.texture_warp), @floatCast(water.wind_roughness) };
    return result;
}

/// `scene_uniforms` with a greyscale Lambertian ground albedo in [0, 1].
pub fn withGroundAlbedo(scene_uniforms: uniforms.SceneUniforms, albedo: f64) uniforms.SceneUniforms {
    var result = scene_uniforms;
    result.surface[0] = @floatCast(std.math.clamp(albedo, 0.0, 1.0));
    return result;
}

/// `scene_uniforms` with a multiplier on baseline Mie aerosol scattering/extinction
/// (`1.0` = default turbidity 1.03, `0.0` = pure Rayleigh sky).
pub fn withMieScattering(scene_uniforms: uniforms.SceneUniforms, mie_scattering: f64) uniforms.SceneUniforms {
    var result = scene_uniforms;
    const scale: f32 = @floatCast(@max(mie_scattering, 0.0));
    result.config[3] = @bitCast(scale);
    return result;
}

/// `scene_uniforms` with the clouds alone: no air, a black surface, and no night lights.
pub fn cloudsOnly(scene_uniforms: uniforms.SceneUniforms) uniforms.SceneUniforms {
    var flags: uniforms.SceneFlags = @bitCast(scene_uniforms.config[0]);
    flags.clouds_only = true;
    flags.night_lights = false;
    var result = scene_uniforms;
    result.config[0] = @bitCast(flags);
    return result;
}

/// `scene_uniforms` with every cloud shadow marched, the ray marcher's shadow map unused.
pub fn marchedCloudShadows(scene_uniforms: uniforms.SceneUniforms) uniforms.SceneUniforms {
    var flags: uniforms.SceneFlags = @bitCast(scene_uniforms.config[0]);
    flags.march_cloud_shadows = true;
    var result = scene_uniforms;
    result.config[0] = @bitCast(flags);
    return result;
}

/// `scene_uniforms` without the cloud shell.
pub fn withoutClouds(scene_uniforms: uniforms.SceneUniforms) uniforms.SceneUniforms {
    var flags: uniforms.SceneFlags = @bitCast(scene_uniforms.config[0]);
    flags.clouds = false;
    var result = scene_uniforms;
    result.config[0] = @bitCast(flags);
    return result;
}

/// Scene uniforms holding only what every preset shares, for tables baked from the
/// atmosphere alone.
pub fn atmosphereUniforms() uniforms.SceneUniforms {
    return build(.{
        .flags = .{},
        .cloud_extinction = 0,
        .cloud_density = 0,
        .albedo_srgb = 0,
        .land_height_scale_m = 0,
        .night_light_scale = 0,
        .star_scale = 0,
    });
}

/// What every preset shares: the atmosphere and the light transport. The values are
/// `data_prep`'s, the newer branch; `main` had turbidity 1.06, the Rayleigh fit
/// normalized by 1.225 instead of by its own sea-level value, Klein-Nishina aerosol
/// phase on every scatter, and the same 25 bounces.
pub const atmosphere = struct {
    pub const bounce_count_max = 25;
    /// Both originals start Russian roulette once `scatter_count > 3`.
    const russian_roulette_first_bounce = 4;
    const turbidity = 1.03;
    /// The Rayleigh fit's value at sea level, so its normalized density is 1 there.
    const rayleigh_sea_level_density = 1.220554684;
};

/// Scene content: what the presets differ in.
const Constants = struct {
    flags: uniforms.SceneFlags,
    cloud_extinction: f32,
    cloud_density: f32,
    /// Ground albedo where `earth_maps` is off.
    albedo_srgb: f32,
    land_height_scale_m: f32,
    night_light_scale: f32,
    star_scale: f32,
};

fn build(constants: Constants) uniforms.SceneUniforms {
    const default_mie_scale: f32 = 1.0;
    return .{
        .config = .{ @bitCast(constants.flags), atmosphere.bounce_count_max, atmosphere.russian_roulette_first_bounce, @bitCast(default_mie_scale) },
        .media = .{
            atmosphere.turbidity,
            constants.cloud_extinction,
            constants.cloud_density,
            atmosphere.rayleigh_sea_level_density,
        },
        .surface = .{
            constants.albedo_srgb,
            constants.land_height_scale_m,
            constants.night_light_scale,
            constants.star_scale,
        },
        .water = @splat(0),
        .glint = @splat(0),
        .cloud_scattering = @splat(0),
        .cloud_profile = @splat(0),
    };
}

const testing = std.testing;

test "single scattering allows one bounce and keeps the rest of the preset" {
    for (std.enums.values(Preset)) |preset| {
        const full = preset.sceneUniforms();
        const single = singleScattering(full);
        const full_flags: uniforms.SceneFlags = @bitCast(full.config[0]);
        const single_flags: uniforms.SceneFlags = @bitCast(single.config[0]);
        try testing.expect(!full_flags.single_scattering);
        try testing.expect(single_flags.single_scattering);
        try testing.expectEqual(@as(u32, 1), single.config[1]);
        try testing.expect(full.config[1] > 1);

        var restored = single;
        restored.config[0] = full.config[0];
        restored.config[1] = full.config[1];
        try testing.expectEqualDeep(full, restored);
    }
}

test "distant mounds only extend opted-in mound skies without growing the sphere pool" {
    const Case = struct { sky: CloudBench, enabled: bool = false };
    for ([_]Case{
        .{ .sky = .{ .sky_side = 96, .sky_shapes = .cumulus } },
        .{ .sky = .{ .sky_side = 96, .sky_shapes = .cumulus, .distant_mounds = true }, .enabled = true },
        .{ .sky = .{ .sky_side = 96, .sky_shapes = .cumulus, .distant_mounds = true, .cumulus_shaping = .canopy } },
        .{ .sky = .{ .sky_side = 96, .sky_shapes = .varied, .distant_mounds = true } },
        .{ .sky = .{ .sky_side = 0, .sky_shapes = .cumulus, .distant_mounds = true } },
    }) |case| {
        const u = case.sky.benchUniforms(false, .{ 1280, 720 });
        const flags: uniforms.CloudBenchFlags = @bitCast(u.options[2]);
        try testing.expectEqual(case.enabled, flags.distant_mounds);
        try testing.expectEqual(96 * 96, case.sky.cloudsRoom());
    }
}

test "distant mounds cover the same radius across the spacing slider" {
    const Grid = CloudBench.DistantGrid;
    for (1000..8001) |spacing| {
        const tile = @as(f32, @floatFromInt(spacing)) / CloudBench.metres_per_unit;
        const grid = Grid.init(tile, 96);
        try testing.expect(grid.side <= Grid.max_side and grid.side % 8 == 0);
        try testing.expect(@as(f32, @floatFromInt(grid.side)) * tile >= 2 * Grid.radius);
        try testing.expect(grid.near_radius <= @min(48 * tile, 0.8 * Grid.radius));
    }
    try testing.expectEqual(480, Grid.init(100, 96).side);
    try testing.expectEqual(240, Grid.init(200, 96).side);
}

test "cirrus is opt-in and transforms only the upper layer" {
    var bench: CloudBench = .{ .sky_side = 96, .sky_shapes = .cumulus, .distant_mounds = true };
    const original = bench.benchUniforms(false, .{ 1280, 720 });
    try testing.expectEqual(0, original.cirrus[0]);
    bench.cirrus = .uncinus;
    bench.cirrus_scale = 2;
    bench.cirrus_direction_degrees = 90;
    bench.cirrus_seed = 413;
    var changed = bench.benchUniforms(false, .{ 1280, 720 });
    try testing.expectEqual(3, changed.cirrus[0]);
    try testing.expectApproxEqAbs(0, changed.cirrus_flow[0], 1e-6);
    try testing.expectApproxEqAbs(0.5, changed.cirrus_flow[1], 1e-6);
    try testing.expectEqual(413, changed.cirrus_flow[3]);
    changed.cirrus = original.cirrus;
    changed.cirrus_flow = original.cirrus_flow;
    try testing.expectEqualDeep(original, changed);
}
