//! Host mirrors of shaders/shared/uniforms.slang. Field order, names, and
//! types must match the Slang declarations; gpu.Kernel checks offsets.

pub const FrameUniforms = extern struct {
    camera_position: [4]f32,
    camera_forward: [4]f32,
    camera_right: [4]f32,
    camera_up: [4]f32,
    sun_direction: [4]f32,
    frame: [4]u32,
};

pub const SceneFlags = packed struct(u32) {
    terrain: bool = false,
    clouds: bool = false,
    night_lights: bool = false,
    stars: bool = false,
    earth_maps: bool = false,
    canonicalize: bool = false,
    single_scattering: bool = false,
    /// Surface albedo and water from the cube-face tiles instead of the Earth maps.
    tiles: bool = false,
    water_glint: bool = false,
    water_body: bool = false,
    clear_deep_water: bool = false,
    calm_lakes: bool = false,
    wind_map: bool = false,
    roughness_texture: bool = false,
    clouds_only: bool = false,
    march_cloud_shadows: bool = false,
    _: u16 = 0,
};

pub const SceneUniforms = extern struct {
    config: [4]u32,
    media: [4]f32,
    surface: [4]f32,
    water: [4]f32,
    glint: [4]f32,
    cloud_scattering: [4]f32,
    cloud_profile: [4]f32,
};

pub const CloudBenchFlags = packed struct(u32) {
    sky: bool = false,
    sun: bool = false,
    blue_noise: bool = false,
    sphere_light: bool = false,
    sphere_light_direct: bool = false,
    distant_mounds: bool = false,
    /// Read by the host alone: clouds/BrickMap.zig's cascades lie over the view.
    view_cascades: bool = false,
    sphere_light_cut_skips_table: bool = false,
    sphere_light_surface_floor: bool = false,
    light_network: bool = false,
    deep_steps: bool = false,
    growth_cap: bool = false,
    aerial_perspective: bool = false,
    air_shadows: bool = false,
    /// Read by the host alone: a frame keeps clouds/BrickMap.zig's bricks of earlier
    /// frames, and makes a slab of each cascade's anew of every `1 << bricks_slabs_log2`.
    bricks_kept: bool = false,
    bricks_slabs_log2: u3 = 0,
    view_network: bool = false,
    _pad19: u2 = 0,
    narrow_pyramid: bool = false,
    view_average: bool = false,
    view_average_cap: bool = false,
    /// Previous multi-headed terraced canopy & meandering column shaping (`CumulusShaping.canopy`).
    cumulus_canopy: bool = false,
    /// Read by the host alone: the approximation's rays and noise change every frame.
    jitter: bool = false,
    /// Read by the host alone: a sky's clouds grow their spheres in
    /// `1 << spheres_rounds_log2` rounds (clouds/Spheres.zig).
    spheres_rounds_log2: u3 = 0,
    /// Neyman-Scott convective parent clusters in cumulus placement.
    sky_clusters: bool = false,
    /// Sparse random-radius cold pools and gust-front collision arcs in cumulus placement.
    sky_cold_pools: bool = false,
    /// Spatially varying sky and ground lighting via cascaded probes (clouds/sky_probes.slang).
    spatial_sky: bool = false,
};

pub const CloudBenchUniforms = extern struct {
    medium: [4]f32,
    origin: [4]f32,
    centre: [4]f32,
    march: [4]f32,
    options: [4]u32,
    samples: [4]u32,
    sky: [4]f32,
    sky_far: [4]f32,
    sky_cover: [4]f32,
    sky_sizes: [4]f32,
    far_light: [4]u32,
    detail: [4]u32,
    sky_shape: [4]f32,
    wisps: [4]f32,
    wisps_fine: [4]f32,
    bases: [4]f32,
    edges: [4]f32,
    cumulus_shape: [4]f32,
    cumulus_turrets: [4]f32,
    cumulus_columns: [4]f32,
    cumulus_sides: [4]f32,
    sky_billows: [4]f32,
    cumulus_updrafts: [4]f32,
    cumulus_domes: [4]f32,
    cumulus_footprints: [4]f32,
    cumulus_fractus: [4]f32,
    cumulus_shreds: [4]f32,
    erosion: [4]f32,
    advection: [4]f32,
    advection_edges: [4]f32,
    advection_shape: [4]f32,
    billow_shape: [4]f32,
    billow_depth: [4]f32,
    cumulus_pulses: [4]f32,
    cumulus_girths: [4]f32,
    cumulus_density: [4]f32,
    wind: [4]f32,
    shear: [4]f32,
    render: [4]u32,
    jitter: [4]f32,
    previous_forward: [4]f32,
    previous_right: [4]f32,
    previous_up: [4]f32,
    motion: [4]f32,
    exposure: [4]f32,
    cirrus: [4]f32,
    cirrus_flow: [4]f32,
};

pub const SpherePoolUniforms = extern struct {
    counts: [4]u32,
    sky: [4]f32,
    drift: [4]f32,
    far: [4]f32,
    cover: [4]f32,
    sizes: [4]f32,
    footprint: [4]f32,
    classes: [9][4]f32,
    water: [4]f32,
    droplets: [4]f32,
    grow: [4]u32,
};

/// BILLOW_SCALES.
pub const billow_scales = 3;

pub const BillowUniforms = extern struct {
    stretch: [4]f32,
    seed_steps: [4]u32,
    scales: [billow_scales][4]f32,
    wisps: [4]f32,
    noise: [4]f32,
    detail: [4]f32,
    detail_means: [4]f32,
    reads: [4]f32,
};

/// BRICK_CASCADES_MAX.
pub const brick_cascades_max = 8;

pub const SphereGraphUniforms = extern struct {
    capacities: [4]u32,
    reach: [4]f32,
};

pub const LightNetworkUniforms = extern struct {
    counts: [4]u32,
    grid: [4]u32,
};

pub const BrickMapUniforms = extern struct {
    size: [4]u32,
    extent: [4]u32,
    lists: [4]u32,
    refresh: [4]u32,
    edge: [4]f32,
    texel: [4]f32,
    corners: [brick_cascades_max][4]f32,
    sun_across: [2][4]f32,
    sun_corners: [brick_cascades_max][4]f32,
    shifts: [brick_cascades_max][4]i32,
    /// Per cascade, xyz: toroidal wrap origin in bricks (multiple of GROUP_BRICKS); w: unused.
    origins: [brick_cascades_max][4]u32,
};

/// Field names are those of `assets.EarthMaps.Role`.
pub const EarthMapUniforms = extern struct {
    albedo: [4]u32,
    topography: [4]u32,
    ocean_mask: [4]u32,
    clouds: [4]u32,
    bathymetry: [4]u32,
    night_lights: [4]u32,
    stars: [4]u32,
    /// The bound map's (width, height, 0, 0).
    bounds: [4]u32,
};

/// Per `TileSet.Layer`: the last level, and the first indirection entry of its face 0.
pub const TileUniforms = extern struct {
    height: [4]u32,
    surface: [4]u32,
};

pub const DatagenFlags = packed struct(u32) {
    exclude_sun_disk: bool = false,
    _: u31 = 0,
};

pub const DatagenUniforms = extern struct {
    batch: [4]u32,
    dispatch: [4]u32,
};

pub const PostUniforms = extern struct {
    tone: [4]f32,
    state: [4]u32,
    options: [4]u32,
};
