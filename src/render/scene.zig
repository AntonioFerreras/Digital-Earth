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

/// The cloud bench (src/render/CloudBench.zig): one cloud volume in the atmosphere,
/// lit by the sun and the sky above a black planet, path traced next to the ray
/// marcher's model of it.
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
    /// Where the approximation takes the diffuse light, all but the sun's beam, that its
    /// view scatters: the transfer probes, baked for the cloud, or `mrpnn`, after Hu et
    /// al. 2023, networks that read a stencil of the density about the point at each of
    /// the density's levels, the sun's with the sun's optical depth there, and bake
    /// nothing for any cloud (shaders/clouds/mrpnn.slang). The networks are read once a
    /// view, at one step drawn in proportion to the light it scatters. `sphere_graph`
    /// takes all its light, the sun's beam too, from a diffusion solve over the spheres
    /// of the procedural clouds, swept on each frame
    /// (shaders/clouds/sphere_graph.slang); with any other volume the probes stand in.
    /// `octaves` takes it from Wrenninge, Kulla and Lundqvist 2013's octaves ("Oz: The
    /// Great and Volumetric"), which bake and solve nothing.
    diffuse_light: DiffuseLight = .probes,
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
    /// Whether its solve cuts the deep spheres into cells; off, each sphere is one cell.
    graph_cells_cut: bool = false,
    /// With `graph_cells_cut`, the transport mean free paths a cell is across at most:
    /// a sphere deeper than that is cut into 7, 15 or 27 cells
    /// (src/render/SphereCells.zig).
    graph_cell_depth: f64 = 4,
    /// What its view's march reads the clouds' density from. `voxels`: the volumes, as
    /// every other light does. `spheres`: the clouds' spheres and billows alone
    /// (shaders/clouds/sphere_density.slang), where every cloud is made with a
    /// `cloud_noise` that is a function of them, `remeasured` or `eroded`; else the
    /// voxels stand in.
    graph_density: GraphDensity = .voxels,
    /// Where its view's march takes the sun's optical depths at a step, towards the sun
    /// and on past the step. `march`: from two marches through the density, by
    /// `sun_march_cells`. `map`: from a map of them baked each frame, two fetches.
    graph_sun_depths: GraphSunDepths = .march,
    /// With `map`, the map's texels per axis, over the ball about the clouds: the sun's
    /// shadows are as sharp as its texels.
    graph_sun_texels: SunTexels = .@"256",
    /// How the sphere-graph light's fluence reaches the view. `rescaled`, the method's
    /// authors' way: scattered isotropically in the medium rescaled to the transport
    /// extinction, through which the view then sees a transport mean free path deep.
    /// `closure`: scattered by the droplets' phase through the cloud's whole extinction,
    /// as the probes' light is, the solve's flux giving the light its direction by
    /// `probe_closure`, and `first_scatter` saying whether the phase's forward peak
    /// counts as straight on.
    graph_view: GraphView = .rescaled,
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
    /// How the approximation takes the light its view's scatter receives from the
    /// probes; with `mrpnn` only whether the forward peak is carried along the view.
    first_scatter: FirstScatter = .forward_peak,
    /// How the approximation turns the probes' fluence and flux into the radiance it
    /// scatters: P1, which goes negative where the light is strongly directional, or a
    /// von Mises-Fisher lobe with the same moments.
    probe_closure: Closure = .von_mises_fisher,
    /// Reads the probes at a point jittered by a tent of half a finest spacing per
    /// axis: a trilinear read whose mean is a smoother reconstruction, at some noise.
    probe_jitter: bool = true,
    /// Draws the step phase and the probe read jitters from a blue noise tile over the
    /// screen, so that a frame's noise carries no low frequencies, instead of the hash.
    blue_noise: bool = true,
    /// How the probes' walks estimate the sun's transmittance at each collision.
    probe_sun_estimate: SunEstimate = .march,
    probe_bake: ProbeBake = .photons,
    /// How the photons add their paths to the probes.
    photon_deposit: PhotonDeposit = .points,
    /// The spherical harmonic order of the probes' fit of the sun's log fluence, which
    /// the baked bins carry whichever is chosen.
    probe_sun_order: SunOrder = .@"5",
    /// Whether the fit is of the fluence's log, which spans the shadow's orders of
    /// magnitude, or of the fluence itself, which rings below zero there.
    probe_sun_fit: SunFit = .log,
    /// The spherical harmonic order of the sky's radiance the probes are lit by, of the
    /// 3 their transfer holds.
    probe_sky_order: SkyOrder = .@"3",
    /// The probes' bake stops after this many walks per probe.
    probe_walks: u32 = 2048,
    /// Walks per probe, or rounds of photons, each frame while the probes bake.
    probe_rounds_per_frame: u32 = 8,
    /// Where the probes lie (src/render/ProbeLayout.zig).
    probe_layout: ProbeLayout = .adaptive,
    /// The adaptive layout's most probes, and the most its spacing may reach as a
    /// multiple of the depth inside the cloud.
    probe_budget: u32 = 1 << 18,
    probe_depth_ratio: f64 = 2.5,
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
    /// them: neither accumulation runs and the probes do not bake.
    pub const View = enum { reference, approximation, split, @"error", coverage, preview };
    pub const SunEstimate = enum { march, ratio_tracking };
    /// `walks` follows the light backwards from each probe; `photons` traces it forward
    /// from outside, each path feeding every probe it passes.
    pub const ProbeBake = enum { walks, photons };
    /// `points` adds a point every finest cell along the path, `leaf_lengths` the exact
    /// length of the path in each leaf.
    pub const PhotonDeposit = enum { points, leaf_lengths };
    pub const SunOrder = enum { @"3", @"5" };
    pub const SkyOrder = enum { @"2", @"3" };
    pub const SunFit = enum { log, linear };
    /// `probes` reads them where the view scatters; `gather` follows one scatter there
    /// at full resolution and reads them only past it; `forward_peak` carries the
    /// phase's forward peak along the view at full resolution and reads the probes for
    /// the rest; `forward_peak_gather` gathers that rest.
    pub const FirstScatter = enum { probes, gather, forward_peak, forward_peak_gather };
    pub const Closure = enum { p1, von_mises_fisher };
    pub const GraphView = enum { rescaled, closure };
    pub const GraphForwardSky = enum { scattered, smoothed };
    pub const GraphBlend = enum { across, holding };
    pub const GraphExchange = enum { through, walls };
    pub const GraphSunDepths = enum { march, map };
    pub const GraphDensity = enum(u32) { voxels, spheres };
    pub const DiffuseLight = enum { probes, mrpnn, sphere_graph, octaves };
    /// Tagged by its multiple of 128 less one.
    pub const SunTexels = enum(u32) {
        @"128",
        @"256",
        @"384",
        @"512",

        pub fn texels(tag: SunTexels) u32 {
            return 128 * (@backingInt(tag) + 1);
        }
    };
    pub const ProbeLayout = enum { dense, adaptive };
    /// Tagged by its walk level.
    pub const MarchCells = enum(u32) { @"1", @"2", @"4" };

    pub const volume_count = uniforms.cloud_bench_volumes;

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
        /// steps by them. The WDAS cloud's reaches 1.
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

    /// Metres per volume unit, so that the data set's cloud is a cumulus a few
    /// kilometres across.
    const metres_per_unit = 10;
    /// PLANET_RADIUS in common/constants.slang.
    const planet_radius_m = 6371e3;

    /// Where the bench frame's origin lies, the planet's surface on its +Y axis, in
    /// metres, and its metres per unit, the volumes' own.
    pub const origin = [4]f32{ 0, planet_radius_m, 0, metres_per_unit };

    /// Everything but the volumes, which their files and placements set, and the
    /// sample counts.
    pub fn benchUniforms(bench: CloudBench, single_scattering: bool) uniforms.CloudBenchUniforms {
        const flags: uniforms.CloudBenchFlags = .{
            .sun = bench.sun,
            .sky = bench.sky,
            .probe_gather = bench.first_scatter == .gather or bench.first_scatter == .forward_peak_gather,
            .forward_peak = bench.first_scatter == .forward_peak or bench.first_scatter == .forward_peak_gather,
            .p1_closure = bench.probe_closure == .p1,
            .ratio_tracking = bench.probe_sun_estimate == .ratio_tracking,
            .adaptive_probes = bench.probe_layout == .adaptive,
            .photons = bench.probe_bake == .photons,
            .leaf_lengths = bench.photon_deposit == .leaf_lengths,
            .sun_order3 = bench.probe_sun_order == .@"3",
            .sky_order2 = bench.probe_sky_order == .@"2",
            .sun_linear = bench.probe_sun_fit == .linear,
            .probe_jitter = bench.probe_jitter,
            .blue_noise = bench.blue_noise,
            .mrpnn = bench.diffuse_light == .mrpnn,
            .sphere_graph = bench.diffuse_light == .sphere_graph,
            .graph_closure = bench.graph_view == .closure,
            .octaves = bench.diffuse_light == .octaves,
            .graph_sky_scatters = bench.graph_forward_sky == .scattered,
            .graph_blend_across = bench.graph_blend == .across,
            .graph_sun_map = bench.graph_sun_depths == .map,
            .graph_exchange_through = bench.graph_exchange == .through,
        };
        return .{
            .medium = .{ @floatCast(bench.extinction), @floatCast(bench.probe_depth_ratio), @floatCast(@exp(-bench.view_depth_max)), @floatCast(bench.sun_depth_max) },
            .origin = origin,
            .turn = .{ 1, 0, 0, 0 },
            .centre = @splat(0),
            .march = .{ @floatCast(bench.view_steps), @floatFromInt(@backingInt(bench.view_march_cells)), @floatFromInt(@backingInt(bench.sun_march_cells)), @floatCast(bench.view_step_max_voxels) },
            .options = .{ @backingInt(bench.view), if (single_scattering) 1 else bench.bounce_limit, @bitCast(flags), bench.probe_walks },
            .samples = @splat(0),
            .probes = .{ bench.probe_budget, bench.probe_rounds_per_frame, 0, 0 },
            .volume_count = @splat(0),
            .graph = .{ bench.graph_sweeps, bench.graph_sun_texels.texels(), @bitCast(@as(f32, if (bench.graph_cells_cut) @floatCast(bench.graph_cell_depth) else std.math.inf(f32))), @backingInt(bench.graph_density) },
            .octaves = .{ @floatFromInt(bench.octaves), @floatCast(bench.octave_attenuation), @floatCast(bench.octave_contribution), @floatCast(bench.octave_eccentricity) },
            .atlas_texel = @splat(0),
            .probe_origin = @splat(0),
            .probe_spacing = @splat(0),
            .probe_cells = @splat(0),
            .probe_counts = @splat(0),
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
