// Host-shared parameter blocks, mirrored field for field by src/render/uniforms.zig.
// Only 4-byte scalars and 4-vectors so std140, scalar, and C layouts coincide;
// gpu.Kernel verifies every offset against reflection at creation.

module uniforms;

public struct FrameUniforms {
    // xyz: camera position, metres, planet-centred. w: unused.
    public float4 camera_position;
    // xyz: unit view direction. w: image-plane half height at unit distance.
    public float4 camera_forward;
    // xyz: unit right vector. w: half width / half height (aspect * aspect scale).
    public float4 camera_right;
    // xyz: unit up vector orthogonal to forward and right. w: unused.
    public float4 camera_up;
    // xyz: unit direction towards the sun (its centre). w: unused.
    public float4 sun_direction;
    // x: frame index since the last reset, y: image width, z: image height,
    // w: seed, added to x in the random-number key.
    public uint4 frame;
};

public static const uint SCENE_TERRAIN = 1u << 0;
public static const uint SCENE_CLOUDS = 1u << 1;
public static const uint SCENE_NIGHT_LIGHTS = 1u << 2;
public static const uint SCENE_STARS = 1u << 3;
public static const uint SCENE_EARTH_MAPS = 1u << 4;
// Round-trip every camera ray through the uvwz parameterization (symmetric scene).
public static const uint SCENE_CANONICALIZE = 1u << 5;
// Light scatters once only (with `config.y` = 1): the ray marcher drops its
// multiple-scattering table. For accuracy studies of the modes against each other.
public static const uint SCENE_SINGLE_SCATTERING = 1u << 6;
// With SCENE_EARTH_MAPS: albedo and water from the cube-face tiles (earth/tiles.slang).
public static const uint SCENE_TILES = 1u << 7;
// Temporary switches from the previous water to the physical model's parts: the
// Cox-Munk glint, the light scattered up out of the water, clear water in place of
// the albedo map's deep-ocean fill, and lakes calmer than the sea.
public static const uint SCENE_WATER_GLINT = 1u << 8;
public static const uint SCENE_WATER_BODY = 1u << 9;
public static const uint SCENE_CLEAR_DEEP_WATER = 1u << 10;
public static const uint SCENE_CALM_LAKES = 1u << 11;
// Temporary switches: the sea's wind from the wind map where it has one, and the
// procedural roughness texture over it.
public static const uint SCENE_WIND_MAP = 1u << 12;
public static const uint SCENE_ROUGHNESS_TEXTURE = 1u << 13;
// The clouds alone: no air and a black surface, to study the clouds' light.
public static const uint SCENE_CLOUDS_ONLY = 1u << 14;
// Temporary switch: the ray marcher marches every cloud shadow instead of reading
// distant ones from its shadow map.
public static const uint SCENE_MARCH_CLOUD_SHADOWS = 1u << 15;

public struct SceneUniforms {
    // x: SCENE_* flags, y: max bounces, z: first bounce with Russian roulette, w: unused.
    public uint4 config;
    // x: Mie turbidity, y: cloud extinction, z: cloud density, w: Rayleigh sea-level density.
    public float4 media;
    // x: constant sRGB albedo when SCENE_EARTH_MAPS is off, y: land height scale (m),
    // z: night-light radiance scale, w: star radiance scale.
    public float4 surface;
    // x: the sea's wind speed in m/s at 10 m where the wind map is off or holds none;
    // temporary, y: the roughness texture's strength and z its size, both factors on
    // their defaults; w: how far the wind map's speed replaces x, 0 to 1.
    public float4 water;
    // Temporary, x: the weight of the sea's slope tail, 0 to 1; y: the roughness
    // texture's streak length in wavelengths; z: its warp in coarsest wavelengths per
    // unit of noise; w: the factor on the slope variance the wind adds.
    public float4 glint;
    // The clouds' multiple scattering, after Nubis Cubed (clouds/multiple_scattering.slang):
    // x its strength; its attenuation rates per optical depth towards the sun, y for views
    // away from the sun and, for views towards it, z at a cloud's surface and w at
    // `cloud_profile.z` inside it.
    public float4 cloud_scattering;
    // x: how far the dimensional profile dims the multiply scattered light towards a
    // cloud's edge and the sky's light towards its core, 0 to 1; y and z: the depths
    // inside a cloud, as optical depths at full density, over which the profile rises
    // from 0 to 1 and the attenuation towards the sun relaxes; w: the secondary
    // scattering phase's HG g.
    public float4 cloud_profile;
};

// The cloud bench's sky shines; without it only the sun lights the cloud.
public static const uint CLOUD_BENCH_SKY = 1u << 0;
// The cloud bench's sun shines; without it only the sky lights the cloud.
public static const uint CLOUD_BENCH_SUN = 1u << 1;
// The approximation's step phase comes from a blue noise tile over the screen instead
// of the per-pixel hash (modes/cloud_bench.slang).
public static const uint CLOUD_BENCH_BLUE_NOISE = 1u << 2;
// The sphere light, made each frame, lights the approximation in place of the octaves.
public static const uint CLOUD_BENCH_SPHERE_LIGHT = 1u << 3;
// The approximation reads the sphere light from the spheres at each of its steps, not
// from the bricks.
public static const uint CLOUD_BENCH_SPHERE_LIGHT_DIRECT = 1u << 4;
// The sphere light's march reads the optical depth towards the sun from the bricks'
// sun depths (modes/cloud_sun.slang), not by a walk from each of its steps.
public static const uint CLOUD_BENCH_SUN_RAYS = 1u << 5;
// The sun's table corrects the sphere light of whole spheres alone, not of cut ones.
public static const uint CLOUD_BENCH_CUT_SKIPS_TABLE = 1u << 7;
// A whole sphere's light is read no lower near its surface than the diffusion allows
// there (clouds/sphere_light.slang's `surface_floor`).
public static const uint CLOUD_BENCH_SURFACE_FLOOR = 1u << 8;
// The bricks' light is the light network's (clouds/light_network.slang), no cell of
// the sphere light made or solved.
public static const uint CLOUD_BENCH_LIGHT_NETWORK = 1u << 9;
// The approximation's steps along the view lengthen with the depth it has marched
// (modes/cloud_bench.slang's `march_bricks`).
public static const uint CLOUD_BENCH_DEEP_STEPS = 1u << 10;
// A step of a cloud's growth stops once a run of its draws fail
// (modes/cloud_spheres.slang's FAILED_IN_A_ROW_MAX).
public static const uint CLOUD_BENCH_GROWTH_CAP = 1u << 11;
// The air between the camera and the clouds lights and dims them (clouds/air.slang).
public static const uint CLOUD_BENCH_AERIAL_PERSPECTIVE = 1u << 12;
// The clouds' shadows dim the air's light (clouds/brick_map.slang's `sun_shadow`).
public static const uint CLOUD_BENCH_AIR_SHADOWS = 1u << 13;

// The sphere light's cells (clouds/sphere_graph.slang).
public struct SphereGraphUniforms {
    // x: the neighbours the pool of them has room for; y: the cut spheres' cells the
    // cells' pool has room for past the spheres' own; z: the first of those cells, the
    // sphere pool's places; w: unused.
    public uint4 capacities;
    // x: how far a ray from a cell's exposed point is followed, bench units, past
    // which it counts as seeing the sky; y: the weight of the sweep being run with the
    // one before it; z: the radius in transport mean free paths past which a sphere
    // is cut into cells, zero for none cut; w: not zero for a sweep of the cut cells,
    // zero for one of every sphere's whole cell.
    public float4 reach;
};

// The light network's samples (modes/cloud_network.slang).
public struct LightNetworkUniforms {
    // x: the samples; y: which of the paths' dispatches this is; z: the paths a sample
    // traces in one; w: the seed its draws are keyed by.
    public uint4 counts;
};

// The cloud bench (modes/cloud_bench.slang).
public struct CloudBenchUniforms {
    // x: extinction per metre at unit density; y: the sphere light's
    // `SphereGraphUniforms.reach.z`, which the host hands on; z: the transmittance along
    // the view below which the approximation's march stops; w: the optical depth
    // towards the sun past which it takes the sun's beam as spent where the phase is
    // isotropic's.
    public float4 medium;
    // xyz: where the bench frame's origin lies, planet-centred metres; w: metres per
    // bench unit.
    public float4 origin;
    // xyz: where the sky and the sun are taken for the clouds, planet-centred metres;
    // w: unused.
    public float4 centre;
    // x: the approximation's view steps, as a multiple of those at MARCH_STEP_VOXELS;
    // y: how far the sphere light follows a ray from a cell's exposed point, bench
    // units; z: the sweeps of its solve; w: the radius their weights take.
    public float4 march;
    // x: the view (CLOUD_BENCH_VIEW_*), y: bounces per path, z: CLOUD_BENCH_* flags;
    // w: the sphere light's sweeps of its cut cells.
    public uint4 options;
    // x: the reference's samples before this frame, y: the approximation's; zw: unused.
    public uint4 samples;
    // The sky of clouds in place of the config's (clouds/sphere_pool.slang). x: its
    // clouds along a side, zero for none; y: the edge of a cloud's tile, bench units;
    // zw: how far the wind has carried it along x and z.
    public float4 sky;
    // The sky's far clouds (SpherePoolUniforms' `far`).
    public float4 sky_far;
    // Where the sky's clouds lie and how large they are (SpherePoolUniforms' `cover`
    // and `sizes`), and in the sizes' w the sky's seed.
    public float4 sky_cover;
    public float4 sky_sizes;
    // x: the sphere light's sweeps on from the light of the clouds past its rays'
    // reach (modes/cloud_far.slang), none to leave that light out; y: where the
    // light network takes its nodes' light, scene.zig's `LightNetworkReads`; zw: unused.
    public uint4 far_light;
    // x: the scales of billows a brick out of the camera's frustum is filled with;
    // yzw: unused.
    public uint4 detail;
};

// The clouds' spheres as they are made each frame (clouds/sphere_pool.slang).
public struct SpherePoolUniforms {
    // x: the clouds; y: the sky's seed, which its clouds' places, sizes and seeds are
    // drawn by; z: the clouds along a side of the sky's square about the camera, or zero
    // where the host placed the clouds; w: the scales of billows a cloud of the sky has.
    public uint4 counts;
    // The sky's clouds, in bench units. x: the edge of the tiles of sky that hold one
    // each; y: the height of their recipes' origins; z: lengths per recipe unit;
    // w: unused.
    public float4 sky;
    // xy: how far the wind has carried the sky along x and z; zw: unused.
    public float4 drift;
    // A cloud of the sky nearer the camera than x, bench units, grows all its spheres,
    // one farther than y grows z at most, and one between a count that falls evenly
    // with its distance; w: unused.
    public float4 far;
    // Where the sky's clouds lie. x: the share of its tiles that hold a cloud; y: how
    // far that share swings between the middles of the cover's patches and the gaps
    // between them, none at zero; z: a patch's width, in tiles; w: not zero where the
    // clouds' shapes vary from the recipe's own.
    public float4 cover;
    // The sky's clouds' sizes, as multiples of `sky.z`. x: the least; y: the most;
    // z: the power of a size that the count of clouds of that size falls as; w: unused.
    public float4 sizes;
};

// The billows that displace the clouds' surfaces (clouds/sphere_billows.slang).
public static const uint BILLOW_SCALES = 3;
public struct BillowUniforms {
    // The noise's values that stretch to 0 and 1, in x and y, and the stretched noise's
    // mean, in z; w: unused.
    public float4 stretch;
    // Each scale's seed past its cloud's; w: unused.
    public uint4 seed_steps;
    // Per scale, coarsest first, in recipe units: x how far it moves the surface at
    // most, y its billows' size; zw: unused.
    public float4 scales[BILLOW_SCALES];
};

// The cascades of bricks the clouds' density lies in (clouds/brick_map.slang).
public static const uint BRICK_CASCADES_MAX = 8;

public struct BrickMapUniforms {
    // x: the bricks along an axis of a cascade; y: the cascades; z: the bricks the pool
    // has room for; w: the pool's bricks along its x and its y.
    public uint4 size;
    // x: the words the spheres' lists have room for; y: the cells that may list any;
    // z: the sun's rays along each axis of a cascade's lattice of them; w: the cascade
    // whose lines of shadows a dispatch of modes/cloud_sun.slang's `trace_shadow_lines`
    // traces.
    public uint4 lists;
    // x: the edge of the first cascade's bricks, bench units, each further cascade's
    // twice the one before's; yzw: unused.
    public float4 edge;
    // xyz: one over the pool's texels per axis; w: unused.
    public float4 texel;
    // Per cascade, xyz: its lowest corner in the bench frame; w: unused.
    public float4 corners[BRICK_CASCADES_MAX];
    // xyz: the two unit directions across the sun's that the lattices of its rays lie
    // along; w: unused.
    public float4 sun_across[2];
    // Per cascade, xy: where its lowest corner lies in its lattice of the sun's rays,
    // in rays from the lattice's first; zw: unused.
    public float4 sun_corners[BRICK_CASCADES_MAX];
};

public static const uint CLOUD_BENCH_VIEW_REFERENCE = 0;
public static const uint CLOUD_BENCH_VIEW_APPROXIMATION = 1;
// The reference left of the image's centre, the approximation right of it.
public static const uint CLOUD_BENCH_VIEW_SPLIT = 2;
// The reference tinted by the approximation's error: red where it is brighter, blue
// where darker, fully at a factor of two.
public static const uint CLOUD_BENCH_VIEW_ERROR = 3;
// The approximation's cloud opacity along the view, grey; python/clouds/score.py
// takes it to find the cloud.
public static const uint CLOUD_BENCH_VIEW_COVERAGE = 4;

// Tile layout of each Earth map (src/assets/TilePlan.zig), one field per
// assets.EarthMaps.Role: x map width, y map height, z tile width, w apron.
public struct EarthMapUniforms {
    public uint4 albedo;
    public uint4 topography;
    public uint4 ocean_mask;
    public uint4 clouds;
    public uint4 bathymetry;
    public uint4 night_lights;
    public uint4 stars;
    // The bound map's (width, height, 0, 0).
    public uint4 bounds;
};

// The cube-face tile quadtrees (earth/tiles.slang): per layer, x the last level and
// y the first indirection entry of its face 0; height layer first, then surface.
public struct TileUniforms {
    public uint4 height;
    public uint4 surface;
};

// Leave the sun disk out of the escaping rays' radiance (modes/datagen.slang).
public static const uint DATAGEN_EXCLUDE_SUN_DISK = 1u << 0;

public struct DatagenUniforms {
    // x: global index of the batch's first point, y: paths per point,
    // z: paths per chunk, w: chunks per point.
    public uint4 batch;
    // x: first `accum` row of this dispatch, y: groups in the batch (points x chunks),
    // z: DATAGEN_* flags, w: unused.
    public uint4 dispatch;
};

public struct PostUniforms {
    // x: exposure (stops), y: gamma, z: OpenDRT saturation, w: OpenDRT contrast.
    public float4 tone;
    // x: samples accumulated, y: CRF index, z: CRF count, w: OpenDRT tonescale preset.
    public uint4 state;
    // x: 1 to tone map with OpenDRT, 0 to clip the exposed linear colour; yzw: unused.
    public uint4 options;
};
