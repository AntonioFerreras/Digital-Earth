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
// With CLOUD_BENCH_GRAPH_CLOSURE the sphere-graph light's view takes the forward peak
// of its scatter of the fluence as straight on (modes/cloud_bench.slang).
public static const uint CLOUD_BENCH_FORWARD_PEAK = 1u << 2;
// With CLOUD_BENCH_GRAPH_CLOSURE the sphere-graph light's view scatters the fluence by
// P1 instead of a von Mises-Fisher closure (modes/cloud_bench.slang).
public static const uint CLOUD_BENCH_P1_CLOSURE = 1u << 3;
// The approximation's step phase comes from a blue noise tile over the screen instead
// of the per-pixel hash (modes/cloud_bench.slang).
public static const uint CLOUD_BENCH_BLUE_NOISE = 1u << 4;
// The approximation takes all its light from the sphere-graph solve
// (clouds/sphere_graph.slang); read by src/render/CloudBench.zig alone.
public static const uint CLOUD_BENCH_SPHERE_GRAPH = 1u << 5;
// The sphere-graph light's fluence reaches the view through the cloud's whole
// extinction, scattered by the droplets' phase with its flux, instead of isotropically
// through the rescaled medium (modes/cloud_bench.slang).
public static const uint CLOUD_BENCH_GRAPH_CLOSURE = 1u << 6;
// The approximation takes the light of the sun's and the sky's every scatter from
// Wrenninge, Kulla and Lundqvist 2013's octaves (modes/cloud_bench.slang).
public static const uint CLOUD_BENCH_OCTAVES = 1u << 7;
// The sphere-graph light's rescaled view takes the sky its cloud scatters forward as
// the droplets' scatters blur it (modes/cloud_bench.slang's `sky_forward`) instead of
// as the sky's harmonics smooth it.
public static const uint CLOUD_BENCH_GRAPH_SKY_SCATTERS = 1u << 8;
// The sphere-graph light's fluence at a point blends the fields of every sphere within
// a transport mean free path of the deepest there, instead of those that hold it
// (clouds/sphere_light.slang's `graph_fluence`).
public static const uint CLOUD_BENCH_GRAPH_BLEND_ACROSS = 1u << 9;
// Set where a ray of a cell's fan goes on through the spheres it meets, each giving
// what the medium along the ray inside it emits; clear where it ends on the first, as
// on a wall (modes/cloud_cells.slang).
public static const uint CLOUD_BENCH_GRAPH_EXCHANGE_THROUGH = 1u << 10;
// The approximation reads the clouds from their spheres, grown, listed and lit anew
// each frame, in place of the volumes.
public static const uint CLOUD_BENCH_SPHERE_DENSITY = 1u << 11;
// With the sphere density, the billows shade: the sun's light leaves a step through a
// sphere as large as the billow there makes it.
public static const uint CLOUD_BENCH_BILLOW_SHADE = 1u << 12;

// The cloud bench's volumes at most (src/render/CloudBench.zig), each a density grid
// in its own frame, "cloud units", turned about the vertical and shifted into the
// bench frame, where the bench traces. The bench frame turns with the first volume,
// whose own frame it holds unturned.
public static const uint CLOUD_BENCH_VOLUMES = 4;

// A volume's grid and where its data starts in the shared textures. A position q of
// the volume's frame lies at R (q - p) + p + shift in the bench frame, R turning by
// `turn` about the vertical through its pivot p.
public struct CloudBenchVolumeUniforms {
    // xyz: the shift; w: the most density it holds, past which its own is clipped.
    public float4 shift;
    // x, y: the cosine and sine of the angle R turns by, counter-clockwise seen from
    // above; z, w: the pivot's x and z.
    public float4 turn;
    // xyz: the grid's minimum corner, cloud units, scaled about the pivot as placed;
    // w: the voxel edge, scaled.
    public float4 grid_min;
    // xyz: voxels per axis; w: voxels per majorant cell edge.
    public uint4 grid_size;
    // xyz: its first texel in the density's atlas; w: unused.
    public float4 density;
    // xyz: its first slice in the majorants, of walk levels 0, 1 and 2; w: unused.
    public uint4 firsts;
};

// The cloud bench (modes/cloud_bench.slang).
public struct CloudBenchUniforms {
    // x: extinction per metre at unit density; y: unused; z: the transmittance along
    // the view below which the approximation's march stops; w: the optical depth
    // towards the sun past which it takes the sun's beam as spent where the phase is
    // isotropic's.
    public float4 medium;
    // xyz: where the bench frame's origin lies, planet-centred metres; w: metres per
    // bench unit.
    public float4 origin;
    // The bench frame's turn with the first volume: a position u of the planet-centred
    // frame, moved to the origin and scaled to bench units, lies at R u + k. x, y: the
    // cosine and sine of the angle R turns by, counter-clockwise seen from above; z, w:
    // k's x and z.
    public float4 turn;
    // xyz: the centre of the volumes' boxes, planet-centred metres, where the
    // sky and the sun are taken; w: unused.
    public float4 centre;
    // x: the approximation's view steps, as a multiple of those at MARCH_STEP_VOXELS;
    // y, z: the walk levels of its march along the view and towards the sun; w: the
    // longest step along the view, in voxels.
    public float4 march;
    // x: the view (CLOUD_BENCH_VIEW_*), y: bounces per path, z: CLOUD_BENCH_* flags;
    // w: unused.
    public uint4 options;
    // x: the reference's samples before this frame, y: the approximation's; zw: unused.
    public uint4 samples;
    // x: the volumes, the first of `volumes`; y: the scatter a dispatch of the sky's
    // scatters' bake works on; zw: unused.
    public uint4 volume_count;
    // The sphere-graph light (clouds/sphere_graph.slang). x: its sweeps a frame; y: the
    // lines over a sphere's disc that the sun's deposit is summed along; z: the bits of
    // the float its cells are at most across, in transport mean free paths, infinity
    // where no sphere is cut (modes/cloud_cells.slang); w: unused.
    public uint4 graph;
    // The octaves (modes/cloud_bench.slang's `Octaves`). x: their count; y, z, w: the
    // attenuation, contribution and eccentricity attenuation each octave multiplies in.
    public float4 octaves;
    // xyz: one over the density's atlas's texels per axis; w: unused.
    public float4 atlas_texel;
    // The sky of clouds the sphere density takes in place of the volumes'
    // (clouds/sphere_pool.slang). x: its clouds along a side, zero for none; y: the edge
    // of a cloud's tile, bench units; zw: how far the wind has carried it along x and z.
    public float4 sky;
    public CloudBenchVolumeUniforms volumes[CLOUD_BENCH_VOLUMES];
};

// What the sphere-graph light's kernels share (clouds/sphere_graph.slang), each frame.
public struct SphereGraphUniforms {
    // x: the spheres; y: the cells their buffers have room for.
    public uint4 counts;
    // The room of the lists the cells' kernels fill: x the neighbours', y the faces', z
    // the exchanges'.
    public uint4 capacities;
};

// The clouds' spheres as they are made each frame (clouds/sphere_pool.slang).
public struct SpherePoolUniforms {
    // x: the clouds; y: the sun's lines along a side of a sphere's table; z: the clouds
    // along a side of the sky's square about the camera, or zero where the host placed
    // the clouds; w: the scales of billows a cloud of the sky has.
    public uint4 counts;
    // The sky's clouds, in bench units. x: the edge of the tiles of sky that hold one
    // each; y: the height of their recipes' origins; z: lengths per recipe unit;
    // w: unused.
    public float4 sky;
    // xy: how far the wind has carried the sky along x and z; zw: unused.
    public float4 drift;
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

// The cells of the view that list the spheres a ray may meet (clouds/view_cells.slang).
public struct ViewCellsUniforms {
    // x, y: the tiles across and up the frame; z: the slices along a ray; w: the pixels
    // along a tile's side.
    public uint4 size;
    // x: where the first slice ends along a ray, bench units; y: the log of how many
    // times farther each later slice ends than it starts; zw: unused.
    public float4 slices;
    // x: the spheres the lists have room for; yzw: unused.
    public uint4 room;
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
