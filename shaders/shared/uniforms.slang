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
    // x: SCENE_* flags, y: max bounces, z: first bounce with Russian roulette,
    // w: float bits of Mie scattering multiplier (1.0 = default turbidity 1.03, 0.0 = pure Rayleigh).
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
public static const uint CLOUD_BENCH_DISTANT_MOUNDS = 1u << 5;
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
// The view network (clouds/view_network.slang) lights the approximation per pixel past
// the sun's single scatter, read from the density pyramid.
public static const uint CLOUD_BENCH_VIEW_NETWORK = 1u << 18;
// The view network's narrow taps read the pyramid's finest level, their bricks' means,
// as the wide ones do, in place of the cloud itself.
public static const uint CLOUD_BENCH_NARROW_PYRAMID = 1u << 21;
// The view network's light is averaged over the frames at points drawn about the march's
// (modes/cloud_bench.slang's `averaged_point`).
public static const uint CLOUD_BENCH_VIEW_AVERAGE = 1u << 22;
// Caps `averaged_point`'s sampling ball radius to one cascade brick so thin clouds do not
// jump across air into neighbouring dense clouds.
public static const uint CLOUD_BENCH_VIEW_AVERAGE_CAP = 1u << 23;
// Cumulus shaping mode: 0 = overhauled terraced convective mounds (default),
// 1 = previous multi-headed terraced canopy & meandering columns.
public static const uint CLOUD_BENCH_CUMULUS_CANOPY = 1u << 24;
// Cumulus sky mesoscale organization modes (modes/cloud_spheres.slang's `place_clouds`):
// Neyman-Scott convective parent clusters, sparse random-radius cold pools, or both.
public static const uint CLOUD_BENCH_SKY_CLUSTERS = 1u << 29;
public static const uint CLOUD_BENCH_SKY_COLD_POOLS = 1u << 30;
// Spatially varying sky and ground lighting via cascaded probes (clouds/sky_probes.slang),
// incorporating cloud shadows on the ground and air.
public static const uint CLOUD_BENCH_SPATIAL_SKY = 1u << 31;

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
    // xy: the pixels across and down of a grid the samples are drawn on, one to a
    // pixel in rows, each where its view first collides with the cloud; none for
    // samples drawn anywhere in the frame. z: bit 0 where those drawn anywhere are
    // where their view first collides, not where it first scatters in the rescaled
    // medium; bit 1 where MRPNN's stencil is left at nothing.
    // w: the first sample of the batch a dispatch of `network_points` draws.
    public uint4 grid;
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
    // x: the reference's samples before this frame, y: the approximation's; z: the
    // seed of the cloud the bubbles view draws; w: unused.
    public uint4 samples;
    // The sky of clouds in place of the config's (clouds/sphere_pool.slang). x: its
    // clouds along a side, zero for none; y: the edge of a cloud's tile, bench units;
    // zw: how far the wind has carried it along x and z.
    public float4 sky;
    // The sky's far clouds (SpherePoolUniforms' `far`), and in w how many tiles a
    // cloud's spheres may lie from its own.
    public float4 sky_far;
    // Where the sky's clouds lie and how large they are (SpherePoolUniforms' `cover`
    // and `sizes`), and in the sizes' w the sky's seed.
    public float4 sky_cover;
    public float4 sky_sizes;
    // x: the sphere light's sweeps on from the light of the clouds past its rays'
    // reach (modes/cloud_far.slang), none to leave that light out; y: where the
    // light network takes its nodes' light, scene.zig's `LightNetworkReads`; z: the
    // first cascade whose bricks it lights at every node; w: how the march reads its
    // scattered sun between nodes, scene.zig's `LightNetworkFalloff`.
    public uint4 far_light;
    // x: the scales of billows a brick out of the camera's frustum is filled with;
    // y: where the light network's nodes other than corners read the ways from,
    // scene.zig's `LightNetworkNodeReads`; z: where their walks take the sun's depth,
    // scene.zig's `LightNetworkWalkSun`; w: the points along a pixel's view the view
    // network lights.
    public uint4 detail;
    // A cumulus sky's clouds (SpherePoolUniforms' `droplets.z`, BillowUniforms'
    // `stretch.w`): x how far its spheres blend, y how far its towers' billows lean
    // out; z how large a cumulus's body's billows are on a sphere, of a varied
    // tower's on a tower of that radius; w the length over which a cumulus's tower
    // mixes in dry air, in its radii, which the clouds read from `SpherePoolUniforms`'
    // `droplets`.
    public float4 sky_shape;
    // A cumulus sky's wisps (modes/cloud_bricks.slang): x how far they push a cloud's
    // edge at most and y their noise's period, bench units; z the height over a
    // cloud's base where they end, of the cloud's depth; w the power by which they
    // fall off to it.
    public float4 wisps;
    // The wisps' finer noise (modes/cloud_bricks.slang's `wisps_noise`): x its period,
    // bench units; y the share of the wisps' noise read at it. A fractus shred's wisps
    // are read where a flow carries the place: z how far a flow of unit strength
    // carries it and w its eddies' size, bench units.
    public float4 wisps_fine;
    // Where a cumulus sky's clouds' density starts (modes/cloud_bricks.slang): x how
    // far below a cloud's base on the whole, y how far from that each base sphere's
    // start lies at most either way, both in bench units; z how far apart the base
    // spheres' starts blend, in their radii; w how far the condensation levels of
    // the parcels about a point spread, a logistic distribution's scale, bench units.
    public float4 bases;
    // How a cumulus sky's clouds thin toward their edges (modes/cloud_bricks.slang): x
    // the depth in from the edge at which they are whole, bench units; y the age of the
    // oldest towers, 0 to 1; z the share of towers still growing, of no age; w the
    // power of how far down a cloud's edge faces by which its wisps fade there.
    public float4 edges;
    // How a cumulus sky's clouds are built (modes/cloud_spheres.slang's `cumulus`): x
    // how high their bases reach, of the recipe's rows; y how high their bodies' domes
    // rise over the base, of what their depths leave them; z their body's columns'
    // least width, of the widest; w their turrets' widths but the first's, of the
    // class's.
    public float4 cumulus_shape;
    // x: the power a cumulus's first turret's draw is raised to for how far it rises
    // from its protrusion toward the cloud's depth; y: how much a turret widens per
    // length it rises, on the whole; z: how many of its widths the first rises at
    // most; w: how far the first lies from its largest thermal's middle, a Gaussian's
    // spread as a share of that thermal's half extents.
    public float4 cumulus_turrets;
    // x: the size of a cumulus's spheres, of what its 448 would be; y: a lobe's
    // radius, of the sphere it grows on, on the whole; z: the share of its spheres its
    // base takes at most; w: the share its lobes are left at least.
    public float4 cumulus_columns;
    // x: a cumulus's turret's side turrets per width of its height past its first;
    // y: their width, of the turret's where they grow, on the whole; z: how far they
    // stand out past its flank, in their radii; w: how far over the cumulus's bases the
    // inversion lies, bench units.
    public float4 cumulus_sides;
    // What the billows' noise is made as, which the clouds read from `BillowUniforms`'
    // `noise` and `detail`: x the share of it that is rounded cells, y a scale's
    // amplitude, of the one before's, z the depth of each finer octave folded into the
    // finest scale, of the one before's; w how much larger than the smallest a
    // coarser scale's largest bump is.
    public float4 sky_billows;
    // x: the thermals a cumulus's footprint has at most, half as many at least; y: how far a thermal's
    // middle lies past the rim of the one it merges with, in its own radii, 1 where
    // the two only touch, at the most a cloud draws; z: how far short of its narrowness's rise an updraft may
    // stall, 1 where some barely leave the base; w: its base's length per width at
    // the most.
    public float4 cumulus_updrafts;
    // x: how far a thermal's dome's top may lie from its middle, of its half extents;
    // y: the power of one less the squared way out to the rim that the dome's height
    // is, a half for a half ellipsoid; z: how much shallower a class's shallowest
    // clouds are than its depth per width and its least depth have them; w: how much
    // wider than its foot a pulse's head is at the most.
    public float4 cumulus_domes;
    // x: the chance that a thermal of a cumulus's footprint merges with the one drawn
    // before it, not with any earlier one as likely, so that they lie in a chain;
    // y: how far its thermals are drawn out along it to reach the length it draws,
    // none where it is only as long as they lie; z: how even its thermals' areas are,
    // none for every split as likely and 1 for equal ones; w: the least
    // thermal spacing a cloud draws.
    public float4 cumulus_footprints;
    // A cumulus's fractus (modes/cloud_spheres.slang's `fractus`): x the shreds the
    // widest cloud has at most; y how far past the cloud a shred may lie, bench units;
    // z a shred's largest sphere's radius at the most, bench units; w the length a
    // shred mixes in the dry air about it over, bench units.
    public float4 cumulus_fractus;
    // A shred of a cumulus's fractus: x how high over the base's plane it may lie, of
    // the cloud's depth; y how many times its tails' mixing length its middle's is at
    // the most; z how far apart its spheres' middles are, of where they would touch;
    // w how large a sphere of it reads its wisps, of a recipe's row's sphere's beside it.
    public float4 cumulus_shreds;
    // How the wisps' noise erodes a cumulus sky's clouds where they thin toward their
    // edges (modes/cloud_bricks.slang's `eroded`): x the share of the thinned density
    // it takes at the most; y its period and z its finer period, bench units; w the
    // share of it read at the finer.
    public float4 erosion;
    // The flow that carries a cumulus sky's clouds' margins (modes/cloud_bricks.slang's
    // `advected`): x how far a flow of unit strength carries them, bench units; y its
    // coarsest eddies' cells' size, bench units; z an octave's eddies' strength, of
    // those twice as large; w the steps it is followed in.
    public float4 advection;
    // x how deep under a sphere's surface the flow reaches, bench units; y how far
    // the wind carries the cloud that lies z or more past a surface, both bench
    // units; w the flow's octaves.
    public float4 advection_edges;
    // x how many times as long along the wind as across it the flow's eddies are;
    // y: independent fractus patch chance in mound skies. zw: unused.
    public float4 advection_shape;
    // x: how far a billow scale's shift follows the height of the coarser scales'
    // there; y: how far the billows fade on a sphere's underside. `BillowUniforms`'
    // `noise` hands both to the clouds. z: 1 where the noise that is not rounded
    // cells is the distorted fractal; w: how far uphill its octaves are read.
    public float4 billow_shape;
    // x: how far the coarsest billows move a surface at most, in or out, in their
    // units, on billows of z's size, which `BillowUniforms`' `scales` hands the
    // clouds; y: how strong each of the distorted fractal's octaves is, of the one
    // before; z: that size, bench units; w: the power of minus which of another
    // size in z's a sphere's depth is multiplied by. `BillowUniforms`' `reads`
    // hands y, z and w to the clouds.
    public float4 billow_depth;
    // A cumulus's body's pulses' columns (modes/cloud_spheres.slang's `cumulus`): x the
    // share of them widest at the head, the rest domes; y how much narrower than its
    // foot a dome's top is at the most; z how far a sphere of one lies off its
    // axis, in its radii; w how far past the inversion a cumulus's top overshoots per
    // metre per second its updraft rises at, bench units.
    public float4 cumulus_pulses;
    // x: half a pulse's column's width at its foot, of how high it stands over the
    // base's plane; y: the share of columns that draw from that on toward a half;
    // z: how far a column's sphere's middle lies above the one below's, in its radii;
    // w: how deep a cumulus grows, of the depth its class draws for its width.
    public float4 cumulus_girths;
    // x: how a cumulus's density fades about its billowed surface, scene.zig's
    // `CumulusDensityFade`; y: 1 where a base sphere's fringe is its own coarsest
    // billows' trough to crest, not a cloud of the recipe's size's; z: the share of
    // tower spheres the wisps push; w: the most of their push such a sphere takes.
    public float4 cumulus_density;
    // The wind that carries a cumulus sky's clouds: xy the way it blows, a unit vector
    // along x and z; z how far the clouds gather into streets along it, 0 to 1; w how
    // far apart the streets lie, in the sky's tiles.
    public float4 wind;
    // How the wind changes with height above a cumulus sky's clouds' bases
    // (modes/cloud_spheres.slang's `cumulus`): xy the change along x and z per bench
    // unit of rise, metres per second; z how fast a thermal rises per square root of
    // its radius, metres per second per root bench unit; w how many times as fast a
    // cloud's core mixes in dry air for it.
    public float4 shear;
    // xy: the approximation's size in pixels, the image's (`FrameUniforms.frame.yz`)
    // times the render scale; z: what keys its noise, the frame while it jitters, else
    // its samples before this frame; w: nonzero where DLSS upscales it into
    // `bench_upscaled`.
    public uint4 render;
    // xy: the offset of the approximation's rays from their pixels' centres, its
    // pixels; zw: unused.
    public float4 jitter;
    // The previous frame's camera, as `FrameUniforms`' camera_forward, camera_right and
    // camera_up are this frame's.
    public float4 previous_forward;
    public float4 previous_right;
    public float4 previous_up;
    // xyz: how far the camera moved against the clouds since the previous frame, bench
    // units; w: the cloud coverage of a pixel from which it moves with the cloud rather
    // than with the sky.
    public float4 motion;
    // x: Post's exposure stops (`PostUniforms.tone.x`); yzw: camera position in bench
    // units computed on host in f64 (avoids 0.5m f32 quantization at 6,371 km radius).
    public float4 exposure;
    // Upper ice layer: formation, coverage, optical depth multiplier, altitude (metres).
    public float4 cirrus;
    // xy: trail direction divided by scale; z: stretch; w: seed.
    public float4 cirrus_flow;
};

// The clouds' spheres as they are made each frame (clouds/sphere_pool.slang).
public struct SpherePoolUniforms {
    // x: the clouds; y: the sky's seed, which its clouds' places, sizes and seeds are
    // drawn by; z: the clouds along a side of the sky's square about the camera, or zero
    // where the host placed the clouds; w: the scales of billows a cloud of the sky has.
    public uint4 counts;
    // The sky's clouds, in bench units. x: the edge of the tiles of sky that hold one
    // each; y: the height of their recipes' origins; z: lengths per recipe unit;
    // w: how many tiles a cloud's spheres may lie from its own.
    public float4 sky;
    // xy: wind drift, z: evolution time in seconds, w: distant grid side (0 disables).
    public float4 drift;
    // A cloud of the sky nearer the camera than x, bench units, grows all its spheres,
    // one farther than y grows z at most, and one between a count that falls evenly
    // with its distance; w: distant mound fade radius in bench units.
    public float4 far;
    // Where the sky's clouds lie. x: the share of its tiles that hold a cloud; y: how
    // far that share swings between the middles of the cover's patches and the gaps
    // between them, none at zero; z: a patch's width, in tiles; w: not zero where the
    // clouds' shapes vary from the recipe's own.
    public float4 cover;
    // The sky's clouds' sizes, as multiples of `sky.z`. x: the least; y: the most;
    // z: the power of a size that the count of clouds of that size falls as; w: unused.
    public float4 sizes;
    // A cumulus sky's clouds, each drawn between the two of a range
    // (scene.zig's `CloudBench.Cumulus`). x: its base's length per width at the least;
    // y: near grid radius in bench units; z: how many of `classes`, the first, it is drawn from; w: its
    // surface's fractal dimension.
    public float4 footprint;
    // Per class, three: widths and depths, bench units; depth per width and turrets;
    // turret widths, bench units, and protrusion per turret width.
    public float4 classes[9];
    // xy: the share of the adiabatic liquid water at the base; zw: the liquid water a
    // metre of rise condenses, kg/m^3/m.
    public float4 water;
    // xy: the droplets per cubic metre, drawn evenly in their logarithm; z: the share
    // of its base spheres' mean radius its spheres blend over; w: the length over which
    // an updraft mixes in dry air, in its radii.
    public float4 droplets;
    // A sky's clouds that grow anew this frame (modes/cloud_spheres.slang's
    // `place_clouds`): x, the frame's round; y, the rounds, a power of two (0 when no
    // periodic shape sweep is needed); z, max `!same` clouds allowed to regrow this
    // frame (0 = unlimited); w: unused.
    public uint4 grow;
};

// The billows that displace the clouds' surfaces (clouds/sphere_billows.slang).
public static const uint BILLOW_SCALES = 3;
public struct BillowUniforms {
    // The noise's values that stretch to 0 and 1, in x and y, and the stretched noise's
    // mean, in z; w: the share of a scale's amplitude its shift is moved out by.
    public float4 stretch;
    // Each scale's seed past its cloud's; w: 1 where the noise that is not rounded
    // cells is the distorted fractal, 0 where it is folded gradient noise.
    public uint4 seed_steps;
    // Per scale, coarsest first, in recipe units: x how far it moves the surface at
    // most, y its billows' size; zw: unused.
    public float4 scales[BILLOW_SCALES];
    // The wisps' noise as the GPU reads it: x its lowest value, y its highest; zw:
    // unused.
    public float4 wisps;
    // x: the share of the noise that is rounded cells, the rest folded gradient
    // noise; y: a scale's amplitude, of the one before's; z: how far a scale's shift
    // follows the height of the coarser scales' there, none for every scale whole;
    // w: how far the billows fade on a sphere's underside, to none straight down.
    public float4 noise;
    // The finest scale's noise with its finer octaves folded in: xyz as `stretch`'s;
    // w each octave's depth, of the one before's, none for the scale's cells alone.
    public float4 detail;
    // Each of the detail table's octaves' mean; w: unused.
    public float4 detail_means;
    // How the noise is read. x: how far uphill of the octaves before each of the
    // distorted fractal's is read, of their slopes in their own cells; y: how strong
    // each of its octaves is, of the one before; z: the size of billows, in bench
    // units, whose depth is the scales' amplitudes, and w the power of minus which
    // of another size in z's a sphere's are multiplied by
    // (clouds/sphere_billows.slang's `billow_deepening`).
    public float4 reads;
};

// The cascades of bricks the clouds' density lies in (clouds/brick_map.slang).
public static const uint BRICK_CASCADES_MAX = 8;

public struct BrickMapUniforms {
    // x: the bricks along x and z of a cascade; y: the cascades; z: the bricks the pool
    // has room for; w: the pool's bricks along its x and its y.
    public uint4 size;
    // xyz: bricks per cascade along each axis (x == z == size.x, y <= size.x);
    // w: per-frame brick fill budget (0 = unlimited).
    public uint4 extent;
    // x: the words the spheres' lists have room for; y: the cells that may list any;
    // z: the sun's rays along each axis of a cascade's lattice of them; w: the part a
    // dispatch of a kernel that works on one works on: the cascade whose lines of
    // shadows modes/cloud_sun.slang's `trace_shadow_lines` traces, whose bricks
    // modes/cloud_bricks.slang's `keep_bricks` and `shift_bricks` move, or whose
    // pyramid `cover_pyramid` covers; or the level of it `halve_pyramid` makes.
    public uint4 lists;
    // x: 1 where the frame keeps bricks of earlier frames; y: 1 where a cascade leaves
    // out the bricks the one before covers, as only where it keeps none it may; z, w:
    // the frame's round of slabs and the first cascade's slabs, a power of two
    // (modes/cloud_bricks.slang's `cascade_slab`).
    public uint4 refresh;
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
    // Per cascade, xyz: how many of its bricks its box moved by this frame; w: 1 where
    // the frame makes all its bricks anew.
    public int4 shifts[BRICK_CASCADES_MAX];
    // Per cascade, xyz: toroidal wrap origin in bricks (multiple of GROUP_BRICKS); w: unused.
    public uint4 origins[BRICK_CASCADES_MAX];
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
// A cumulus sky's clouds coloured by their class, and by their parts, flat
// (modes/cloud_bench.slang's `parts_main`).
public static const uint CLOUD_BENCH_VIEW_CLASSES = 7;
public static const uint CLOUD_BENCH_VIEW_PARTS = 8;
// The approximation's hit distance, 1 at the camera and 1/2 a kilometre away, black on
// the sky; its motion since the previous frame, render pixels mapped by m / (1 + |m|)
// from 0 to 1 in red (x) and green (y), blue where it moves with the cloud; both shown
// as at no exposure. And how far the previous frame, carried by that motion, differs
// from this one.
public static const uint CLOUD_BENCH_VIEW_DEPTH = 9;
public static const uint CLOUD_BENCH_VIEW_MOTION = 10;
public static const uint CLOUD_BENCH_VIEW_REPROJECTION = 11;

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
