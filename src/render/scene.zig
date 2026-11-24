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

/// The cloud bench (src/render/CloudBench.zig): cloud volumes in the atmosphere, lit by
/// the sun and the sky above a black planet, path traced next to an approximation of
/// them.
pub const CloudBench = struct {
    view: View = .split,
    /// Per metre at unit density; the default is a real cumulus's, whose droplets
    /// leave a mean free path of about ten metres.
    extinction: f64 = 0.1,
    /// Each off leaves the other as the only light.
    sun: bool = true,
    sky: bool = true,
    /// Scattering in the dense core goes on for thousands of bounces.
    bounce_limit: u32 = 4096,
    /// What the approximation reads the clouds from. `voxels`: the volumes the
    /// reference reads. `spheres`: the union of the clouds' spheres, which every frame
    /// grows from the clouds' seeds, lists in the cells of the view and marches, with
    /// no volume and nothing kept from the frame before; a cloud made with billows has
    /// its spheres' surfaces displaced by them as the march reads it, and the light is
    /// `octaves`'.
    density: Density = .voxels,
    /// With `density = .spheres`, whether a cloud's billows shade it. The sun's depth
    /// at a step is the smooth spheres': with this the sun's light leaves the step
    /// through a sphere as large as the billow there makes it, by the distance to the
    /// displaced surface the step has read anyway. One billow does not shade the
    /// next.
    billow_shade: bool = true,
    /// With `density = .spheres`, a sky of clouds in place of the config's: a square of
    /// `sky_side` tiles a side about the camera, `sky_tile_m` each, a cloud of its own
    /// seed somewhere in every tile, placed anew each frame, as high and as large as
    /// the first volume's placement says. None with a side of zero.
    sky_side: u32 = 0,
    sky_tile_m: f64 = 3000,
    /// The wind along x that carries the sky's clouds, and how long it has blown.
    sky_wind_m_s: f64 = 10,
    sky_time_s: f64 = 0,
    /// Where the approximation takes its light past the sun's single scattering.
    /// `sphere_graph` takes all its light, the sun's beam too, from a diffusion solve
    /// over the spheres of the clouds, swept on each frame
    /// (shaders/clouds/sphere_graph.slang). `octaves` takes it from Wrenninge, Kulla
    /// and Lundqvist 2013's octaves ("Oz: The Great and Volumetric"), which bake and
    /// solve nothing.
    diffuse_light: DiffuseLight = .sphere_graph,
    /// With `diffuse_light = .octaves`: at each step of the view each light is
    /// scattered `octaves` times over, the i-th with its optical depth times the
    /// attenuation to the i, its share the contribution to the i, and a
    /// Henyey-Greenstein lobe whose eccentricity is the phase's mean cosine times the
    /// eccentricity attenuation to the i, so that light scattered many times arrives
    /// from about its source, spread wider and attenuated less the more it has
    /// scattered. The sky's light is taken to reach a point along one ray, outwards
    /// from the centre of its cloud. The paper's defaults: 8 octaves, each parameter
    /// one half.
    octaves: u32 = 8,
    octave_attenuation: f64 = 0.5,
    octave_contribution: f64 = 0.5,
    octave_eccentricity: f64 = 0.5,
    /// The sphere-graph light's sweeps a frame, from where the frame before left its
    /// unknowns (docs/research/20261121-sphere-graph-light.md).
    graph_sweeps: u32 = 32,
    /// The lines towards the sun over a sphere's disc that its deposit is summed along:
    /// 64 are about as accurate as the 512 points a sphere they replace
    /// (docs/research/20261124-sphere-light-scaling.md).
    graph_lines: u32 = 64,
    /// Whether its solve cuts the deep spheres into cells; off, each sphere is one cell.
    graph_cells_cut: bool = false,
    /// With `graph_cells_cut`, the transport mean free paths a cell is across at most:
    /// a sphere deeper than that is cut into 7, 15 or 27 cells
    /// (shaders/modes/cloud_cells.slang).
    graph_cell_depth: f64 = 4,
    /// How the sphere-graph light's fluence reaches the view. `rescaled`, the method's
    /// authors' way: scattered isotropically in the medium rescaled to the transport
    /// extinction, through which the view then sees a transport mean free path deep.
    /// `closure`: scattered by the droplets' phase through the cloud's whole extinction,
    /// the solve's flux giving the light its direction by `graph_closure`, and
    /// `graph_forward_peak` saying whether the phase's forward peak counts as straight
    /// on.
    graph_view: GraphView = .rescaled,
    /// How the `closure` view turns the solve's fluence and flux into the radiance it
    /// scatters: P1, which goes negative where the light is strongly directional, or a
    /// von Mises-Fisher lobe with the same moments.
    graph_closure: Closure = .von_mises_fisher,
    graph_forward_peak: bool = true,
    /// The sky the cloud scatters forward, which the `rescaled` view takes to pass
    /// straight through its medium. `scattered`: the sky about the view as the
    /// droplets' scatters blur it, as many as the cloud's depth along the view gives,
    /// so that a thin edge takes after what lies behind it. `smoothed`, the method's
    /// authors' way: the sky as its harmonics smooth it, the same behind the whole
    /// cloud.
    graph_forward_sky: GraphForwardSky = .scattered,
    /// Which spheres' fields make the sphere-graph light's fluence at a point.
    /// `across`: every sphere within a transport mean free path of the deepest
    /// there, so that where two spheres' surfaces meet one's field passes into the
    /// other's over that length. `holding`, the method's authors' way: those that
    /// hold it, each fading towards its own surface, and outside them all the
    /// nearest's; there the fluence steps from one field to the other, which shows
    /// as arcs, the more the denser the cloud.
    graph_blend: GraphBlend = .across,
    /// What a sphere's surface takes from the spheres it faces, along the rays of its
    /// points' fans. `through`: a ray goes on through the spheres, each giving as
    /// much as its transport depth along the ray emits, and the sky the rest, so that
    /// a sphere thinner than a transport mean free path hides little. `walls`, the
    /// method's authors' way: the light leaving the first sphere a ray meets.
    graph_exchange: GraphExchange = .through,
    /// Draws the step phase from a blue noise tile over the screen, so that a frame's
    /// noise carries no low frequencies, instead of the hash.
    blue_noise: bool = true,
    /// The approximation's steps along the view, as a multiple of those its march would
    /// take at MARCH_STEP_VOXELS (modes/cloud_bench.slang): fewer leave the converged
    /// image as it is, the march being jittered, and add a little noise.
    view_steps: f64 = 0.4,
    /// The longest step of the approximation's march along the view, in voxels: the
    /// majorant alone would let one step cross a thin cell, past the wisps in it. Past
    /// a majorant cell's 8 the cap is off.
    view_step_max_voxels: f64 = 64,
    /// The optical depths past which the approximation stops marching: along the view,
    /// where what lies behind is dimmed by exp(-depth), and towards the sun, where the
    /// beam is, deeper by the log of the phase over the isotropic one.
    view_depth_max: f64 = 3 * std.math.ln10,
    sun_depth_max: f64 = 6,
    /// The majorant cells that the approximation's march walks along the view and
    /// towards the sun, as multiples of the volume's per axis: larger cells take fewer
    /// steps between them and skip less empty space.
    view_march_cells: MarchCells = .@"1",
    sun_march_cells: MarchCells = .@"4",
    /// Where each of the config's `cloud_volumes` lies, by its place in that list.
    volumes: [volume_count]Placement = @splat(.{}),

    /// `preview` draws the volumes' density alone, white over the sky, for placing
    /// them: neither accumulation runs.
    pub const View = enum { reference, approximation, split, @"error", coverage, preview };
    pub const Closure = enum { p1, von_mises_fisher };
    pub const GraphView = enum { rescaled, closure };
    pub const GraphForwardSky = enum { scattered, smoothed };
    pub const GraphBlend = enum { across, holding };
    pub const GraphExchange = enum { through, walls };
    pub const DiffuseLight = enum { sphere_graph, octaves };
    pub const Density = enum { voxels, spheres };
    /// Tagged by its walk level.
    pub const MarchCells = enum(u32) { @"1", @"2", @"4" };

    pub const volume_count = uniforms.cloud_bench_volumes;
    /// `graph_lines` at most.
    pub const graph_lines_max = 256;
    /// `sky_side` at most: the square's clouds fill the sphere pool's blocks
    /// (clouds/Spheres.zig's `clouds_max`).
    pub const sky_side_max = 45;
    /// The panel's `sky_wind_m_s` at most, a gale's.
    pub const sky_wind_max_m_s = 30;

    /// A volume's grid with its base at `base_altitude_m`, its own frame moved `x_m`
    /// and `z_m` along the planet-centred frame's, scaled by `scale` and turned by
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
        /// The most density it holds, past which its own is clipped: deep cores many
        /// times denser than the rest add little to the look, but the marches pace their
        /// steps by them.
        density_max: f64 = 1,

        pub fn yaw(placement: Placement) f64 {
            return std.math.degreesToRadians(placement.yaw_degrees);
        }

        /// Where the pivot of `grid` lies, in the bench frame before it turns with the
        /// first volume.
        pub fn pivotAt(placement: Placement, grid: Grid) [3]f64 {
            const pivot = grid.pivot();
            return .{ pivot[0] + placement.x_m / metres_per_unit, placement.base_altitude_m / metres_per_unit, pivot[2] + placement.z_m / metres_per_unit };
        }

        /// Where the point `q` of `grid`'s own frame lies, in the bench frame before it
        /// turns with the first volume.
        pub fn place(placement: Placement, grid: Grid, q: [3]f64) [3]f64 {
            const pivot = grid.pivot();
            const at = placement.pivotAt(grid);
            const xz = turn(.{ placement.scale * (q[0] - pivot[0]), placement.scale * (q[2] - pivot[2]) }, placement.yaw());
            return .{ at[0] + xz[0], at[1] + placement.scale * (q[1] - pivot[1]), at[2] + xz[1] };
        }
    };

    /// A volume's grid in its own frame, cloud units.
    pub const Grid = struct {
        min_corner: [3]f32,
        voxel: f32,
        size: [3]u32,

        pub fn extent(grid: Grid) [3]f64 {
            var result: [3]f64 = undefined;
            for (&result, grid.size) |*e, voxels| e.* = @as(f64, @floatFromInt(voxels)) * grid.voxel;
            return result;
        }

        /// The centre of its base, which a placement scales and turns it about.
        pub fn pivot(grid: Grid) [3]f64 {
            const e = grid.extent();
            return .{ grid.min_corner[0] + 0.5 * e[0], grid.min_corner[1], grid.min_corner[2] + 0.5 * e[2] };
        }
    };

    /// `xz` turned by `angle` radians about the vertical, counter-clockwise seen from
    /// above: +x towards -z.
    pub fn turn(xz: [2]f64, angle: f64) [2]f64 {
        const c = @cos(angle);
        const s = @sin(angle);
        return .{ c * xz[0] + s * xz[1], c * xz[1] - s * xz[0] };
    }

    /// Metres per volume unit.
    const metres_per_unit = 10;
    /// PLANET_RADIUS in common/constants.slang.
    const planet_radius_m = 6371e3;

    /// Where the bench frame's origin lies, the planet's surface on its +Y axis, in
    /// metres, and its metres per unit, the volumes' own.
    pub const origin = [4]f32{ 0, planet_radius_m, 0, metres_per_unit };

    /// Everything but the volumes, which their clouds and placements set, and the
    /// sample counts.
    pub fn benchUniforms(bench: CloudBench, single_scattering: bool) uniforms.CloudBenchUniforms {
        const flags: uniforms.CloudBenchFlags = .{
            .sun = bench.sun,
            .sky = bench.sky,
            .forward_peak = bench.graph_forward_peak,
            .p1_closure = bench.graph_closure == .p1,
            .blue_noise = bench.blue_noise,
            .sphere_graph = bench.diffuse_light == .sphere_graph,
            .graph_closure = bench.graph_view == .closure,
            .octaves = bench.diffuse_light == .octaves,
            .graph_sky_scatters = bench.graph_forward_sky == .scattered,
            .graph_blend_across = bench.graph_blend == .across,
            .graph_exchange_through = bench.graph_exchange == .through,
            .sphere_density = bench.density == .spheres,
            .billow_shade = bench.billow_shade,
        };
        return .{
            .medium = .{ @floatCast(bench.extinction), 0, @floatCast(@exp(-bench.view_depth_max)), @floatCast(bench.sun_depth_max) },
            .origin = origin,
            .turn = .{ 1, 0, 0, 0 },
            .centre = @splat(0),
            .march = .{ @floatCast(bench.view_steps), @floatFromInt(@backingInt(bench.view_march_cells)), @floatFromInt(@backingInt(bench.sun_march_cells)), @floatCast(bench.view_step_max_voxels) },
            .options = .{ @backingInt(bench.view), if (single_scattering) 1 else bench.bounce_limit, @bitCast(flags), 0 },
            .samples = @splat(0),
            .volume_count = @splat(0),
            .graph = .{ bench.graph_sweeps, bench.graph_lines, @bitCast(@as(f32, if (bench.graph_cells_cut) @floatCast(bench.graph_cell_depth) else std.math.inf(f32))), 0 },
            .octaves = .{ @floatFromInt(bench.octaves), @floatCast(bench.octave_attenuation), @floatCast(bench.octave_contribution), @floatCast(bench.octave_eccentricity) },
            .atlas_texel = @splat(0),
            .sky = .{
                @floatFromInt(bench.sky_side),
                @floatCast(bench.sky_tile_m / metres_per_unit),
                @floatCast(bench.sky_wind_m_s * bench.sky_time_s / metres_per_unit),
                0,
            },
            .volumes = @splat(std.mem.zeroes(uniforms.CloudBenchVolumeUniforms)),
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
