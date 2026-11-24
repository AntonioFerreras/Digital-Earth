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
    forward_peak: bool = false,
    p1_closure: bool = false,
    blue_noise: bool = false,
    sphere_graph: bool = false,
    graph_closure: bool = false,
    octaves: bool = false,
    graph_sky_scatters: bool = false,
    graph_blend_across: bool = false,
    graph_exchange_through: bool = false,
    brick_density: bool = false,
    _: u20 = 0,
};

/// CLOUD_BENCH_VOLUMES.
pub const cloud_bench_volumes = 4;

pub const CloudBenchVolumeUniforms = extern struct {
    shift: [4]f32,
    turn: [4]f32,
    grid_min: [4]f32,
    grid_size: [4]u32,
    density: [4]f32,
    firsts: [4]u32,
};

pub const CloudBenchUniforms = extern struct {
    medium: [4]f32,
    origin: [4]f32,
    turn: [4]f32,
    centre: [4]f32,
    march: [4]f32,
    options: [4]u32,
    samples: [4]u32,
    volume_count: [4]u32,
    graph: [4]u32,
    octaves: [4]f32,
    atlas_texel: [4]f32,
    sky: [4]f32,
    volumes: [cloud_bench_volumes]CloudBenchVolumeUniforms,
};

pub const SpherePoolUniforms = extern struct {
    counts: [4]u32,
    sky: [4]f32,
    drift: [4]f32,
};

/// BILLOW_SCALES.
pub const billow_scales = 3;

pub const BillowUniforms = extern struct {
    stretch: [4]f32,
    seed_steps: [4]u32,
    scales: [billow_scales][4]f32,
};

/// BRICK_CASCADES_MAX.
pub const brick_cascades_max = 8;

pub const BrickMapUniforms = extern struct {
    size: [4]u32,
    edge: [4]f32,
    texel: [4]f32,
    corners: [brick_cascades_max][4]f32,
};

pub const SphereGraphUniforms = extern struct {
    counts: [4]u32,
    capacities: [4]u32,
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
