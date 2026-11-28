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
    /// Per metre at unit density; the default is a real cumulus's, whose droplets
    /// leave a mean free path of about ten metres.
    extinction: f64 = 0.1,
    /// Each off leaves the other as the only light.
    sun: bool = true,
    sky: bool = true,
    /// Whether the air between the camera and the clouds lights and dims them, or the
    /// clouds lie over the sky behind them.
    aerial_perspective: bool = true,
    /// Whether the clouds' shadows dim the air's light: the sun's beam by the shadows
    /// themselves, and the light of the air's many scatterings by the same blurred
    /// over a far cascade's lines.
    air_cloud_shadows: bool = true,
    /// Scattering in the dense core goes on for thousands of bounces.
    bounce_limit: u32 = 4096,
    /// A sky of clouds in place of the config's: a square of `sky_side` tiles a side
    /// about the camera, `sky_tile_m` each, a cloud of its own seed somewhere in every
    /// tile, placed anew each frame, as high, as large and as billowy as the first of
    /// the config's clouds. None with a side of zero.
    sky_side: u32 = 0,
    sky_tile_m: f64 = 3000,
    /// The wind along x that carries the sky's clouds, and how long it has blown.
    sky_wind_m_s: f64 = 10,
    sky_time_s: f64 = 0,
    /// Which sky: another seed lays its clouds out anew.
    sky_seed: u32 = 0,
    /// Where the sky's clouds lie: `sky_coverage` of its tiles hold one. Patches
    /// `sky_patch_m` across, which the wind carries with the clouds, swing that share
    /// by `sky_patchiness` at the most between their middles and the gaps between
    /// them, so that clouds gather in places and leave others clear; with none a
    /// tile is as likely to hold a cloud as the next.
    sky_coverage: f64 = 0.6,
    sky_patchiness: f64 = 1.5,
    sky_patch_m: f64 = 24000,
    /// The sky's clouds' sizes, as multiples of the first of the config's clouds':
    /// between the two, and as many fewer of a size as that size to the power, which
    /// Neggers, Jonker and Siebesma 2003 found 1.7 for the cumulus of a large-eddy
    /// simulation. A cloud's far distances are as many times farther as it is large.
    sky_size_min: f64 = 0.5,
    sky_size_max: f64 = 4,
    sky_size_power: f64 = 1.7,
    /// Whether the sky's clouds are all the recipe's own two rows and one tower, or
    /// each by its seed has its own rows and towers, taller the larger it is.
    sky_shapes: SkyShapes = .varied,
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
    sky_far_spheres: u32 = sky_far_spheres_max,
    /// The scales of billows the bricks out of the camera's view are filled with, of
    /// the clouds' own: no ray from the camera crosses them, and the light they hold
    /// back or give barely sees the finer scales, which are most of the fill's work.
    /// The coarsest alone keeps the shadows they cast within a few of 255.
    off_screen_billows: u32 = 1,
    /// Draws the step phase from a blue noise tile over the screen, so that a frame's
    /// noise carries no low frequencies, instead of the hash.
    blue_noise: bool = true,
    /// What lights the approximation: Wrenninge, Kulla and Lundqvist 2013's octaves
    /// (shaders/modes/cloud_bench.slang's `Octaves`), which bake and solve nothing;
    /// the sphere light (shaders/clouds/sphere_graph.slang), its cells made and
    /// solved each frame; or a network fitted to path-traced skies of these clouds
    /// (shaders/clouds/light_network.slang), which reads the cloud about each of the
    /// bricks' nodes and writes the light the sphere light's march reads there.
    light: Light = .sphere_light,
    /// Where the network takes the cloud's depth along each of its directions: from
    /// the ways, rays a brick apart made once a frame, or by a walk from every node,
    /// which is what it was first fitted to and many times slower. With `paths` it reads
    /// nothing: the nodes' light is what paths traced from them find, more of them
    /// each frame, which is what the network is fitted to and far slower still.
    light_network_reads: LightNetworkReads = .ways,
    /// The sweeps of its solve, from nothing each frame, and the radius their weights
    /// take the sweep's eigenvalues to lie within.
    sphere_light_sweeps: u32 = 16,
    sphere_light_radius: f64 = 0.95,
    /// Where the approximation's march reads it: from the bricks, which hold it at a
    /// few points each, or from the spheres at every step, which is slower and exact.
    sphere_light_read: SphereLightRead = .bricks,
    /// How its march finds the optical depth towards the sun at each of its steps: by
    /// a walk through the bricks from the step, or from the bricks' sun depths, which
    /// rays a voxel apart make once a frame (shaders/modes/cloud_sun.slang).
    sun_depth_read: SunDepthRead = .rays,
    /// Where the cascades of bricks lie (clouds/BrickMap.zig): each centred on the
    /// camera, or each over what the camera sees, which holds the view about twice
    /// as far in the same bricks and leaves what lies behind the camera coarser.
    cascades_about: CascadesAbout = .view,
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
    /// them: neither accumulation runs.
    pub const View = enum { reference, approximation, split, @"error", coverage, preview };

    /// The clouds the config names at most, and its name for a slot that holds one.
    pub const volume_count = 4;
    pub const cloud_name = "procedural";
    /// `sky_side` at most: the square's clouds fill the sphere pool's blocks
    /// (clouds/Spheres.zig's `clouds_max`).
    pub const Light = enum { octaves, sphere_light, light_network };
    pub const SphereLightRead = enum(u8) { bricks, spheres };
    pub const LightNetworkReads = enum(u8) { ways, walks, paths };
    pub const SunDepthRead = enum(u8) { walk, rays };
    pub const SphereLightCells = enum(u8) { whole, cut };
    pub const CascadesAbout = enum(u8) { camera, view };
    pub const SkyShapes = enum(u8) { recipe, varied };
    /// A float of the uniforms holds it whole.
    pub const sky_seed_max = 9999;
    pub const sky_side_max = 45;
    /// `sky_far_spheres` at most: all a cloud grows (clouds/Spheres.zig's
    /// `cloud_spheres_max`).
    pub const sky_far_spheres_max = 128;
    /// The most sweeps the panel offers of the sphere light's solve.
    pub const sphere_light_sweeps_max = 64;
    /// The panel's `sky_wind_m_s` at most, a gale's.
    pub const sky_wind_max_m_s = 30;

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

    /// Metres per bench unit.
    const metres_per_unit = 10;
    /// PLANET_RADIUS in common/constants.slang.
    const planet_radius_m = 6371e3;

    /// Where the bench frame's origin lies, the planet's surface on its +Y axis, in
    /// metres, and its metres per unit.
    pub const origin = [4]f32{ 0, planet_radius_m, 0, metres_per_unit };

    /// Everything but where the light is taken and the sample counts, which the mode
    /// sets.
    pub fn benchUniforms(bench: CloudBench, single_scattering: bool) uniforms.CloudBenchUniforms {
        const flags: uniforms.CloudBenchFlags = .{ .sun = bench.sun, .sky = bench.sky, .blue_noise = bench.blue_noise, .sphere_light = bench.light != .octaves, .sphere_light_direct = bench.light == .sphere_light and bench.sphere_light_read == .spheres, .sun_rays = bench.sun_depth_read == .rays, .view_cascades = bench.cascades_about == .view, .sphere_light_cut_skips_table = bench.sphere_light_cells == .cut and bench.sphere_light_cut_skips_table, .sphere_light_surface_floor = bench.sphere_light_surface_floor, .light_network = bench.light == .light_network, .deep_steps = bench.view_steps_lengthen, .growth_cap = bench.growth_capped, .aerial_perspective = bench.aerial_perspective, .air_shadows = bench.air_cloud_shadows };
        return .{
            .medium = .{ @floatCast(bench.extinction), if (bench.sphere_light_cells == .cut) @floatCast(bench.sphere_light_cell_depth) else 0, @floatCast(@exp(-bench.view_depth_max)), @floatCast(bench.sun_depth_max) },
            .origin = origin,
            .centre = @splat(0),
            .march = .{ @floatCast(bench.view_steps), @floatCast(bench.sphere_light_reach_m / metres_per_unit), @floatFromInt(bench.sphere_light_sweeps), @floatCast(bench.sphere_light_radius) },
            .options = .{ @backingInt(bench.view), if (single_scattering) 1 else bench.bounce_limit, @bitCast(flags), bench.sphere_light_cut_sweeps },
            .samples = @splat(0),
            .sky = .{
                @floatFromInt(bench.sky_side),
                @floatCast(bench.sky_tile_m / metres_per_unit),
                @floatCast(bench.sky_wind_m_s * bench.sky_time_s / metres_per_unit),
                0,
            },
            .sky_far = .{ @floatCast(bench.sky_near_m / metres_per_unit), @floatCast(bench.sky_far_m / metres_per_unit), @floatFromInt(bench.sky_far_spheres), 0 },
            .sky_cover = .{ @floatCast(bench.sky_coverage), @floatCast(bench.sky_patchiness), @floatCast(bench.sky_patch_m / bench.sky_tile_m), @floatFromInt(@backingInt(bench.sky_shapes)) },
            .sky_sizes = .{ @floatCast(bench.sky_size_min), @floatCast(@max(bench.sky_size_min, bench.sky_size_max)), @floatCast(bench.sky_size_power), @floatFromInt(bench.sky_seed) },
            .far_light = .{ bench.sphere_light_far_sweeps, @backingInt(bench.light_network_reads), 0, 0 },
            .detail = .{ bench.off_screen_billows, 0, 0, 0 },
        };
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
    return .{
        .config = .{ @bitCast(constants.flags), atmosphere.bounce_count_max, atmosphere.russian_roulette_first_bounce, 0 },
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
