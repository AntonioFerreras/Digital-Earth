# The sphere-graph light

A method for the light in clouds built of overlapping spheres, prototyped in NumPy
outside this repository and handed over on 2026-11-20 as `cloudlight_handoff.zip`: a
reference implementation, its Monte Carlo ground truth, and two documents,
`ALGORITHM.md` and `EXPERIMENTS.md`, which remain the method's full description and
its record of what was tried. This note covers what the cloud bench took from it on
2026-11-21, where the port departs from the reference and why, and what was measured.

In the bench it is the third choice of `cloud_bench.diffuse_light`, `sphere_graph`,
next to the probes and MRPNN. It needs clouds made of spheres, so it runs where every
volume is a procedural cloud; with any other volume the probes stand in.

## The method

Light that has scattered often diffuses. In a medium rescaled so that a forward
scatter counts as none, of the transport extinction sigma' = (1 - g) sigma, each
sphere owns the cell of the cloud nearer to it than to any other by the power
distance, and carries there a fluence that is a polynomial in position: of the
second order for the sun's light, of the first for the sky's. A cell's equations,
the diffusion's weak form tested by each of the polynomial's monomials, couple the
spheres through the planes where they overlap. At its exposed surface a sphere leaks half the fluence there and takes
in twice the light arriving, which a fan of 16 rays from each of 48 surface points
finds: the sky's where a ray escapes, and where it hits another sphere that sphere's
mean leaving light. The sun enters as the reduced beam's scattering through the
volume, the sky at the surface as its radiance to order 2 in spherical harmonics.

Two corrections turn the solve's fluence into an image. A table of four dimensionless
inputs, fitted once to path traced fluence, adds what diffusion misses of the sun's
light near lit surfaces: the transport depths towards the sun and on past the point,
the solve's value there, and its slope along the sun's light. And since fluence holds
no direction, the light that reaches the view by a chain of near-forward scatters
comes from a closed-form series over the chain's length, on top of the fluence's
isotropic share.

The lighting never sees the noise that displaces the cloud's surface: it is solved on
the smooth spheres, and only the optical depths are read from the displaced density.

## Procedural clouds

`src/assets/ProceduralCloud.zig` makes the method's clouds on the CPU, from a seed
(default 42): the reference's 124-sphere cluster, two rows of large spheres with
lobes, a tower, and small and tiny spheres over the surface, then its three passes
of billowy displacement, at the amplitude its tests call billowy (0.3 of a recipe
unit). Each pass measures the signed distance to the surface as it then stands
(Felzenszwalb and Huttenlocher's transform) and moves the surface along its normal
by the noise read at the nearest surface point. The result is a `CloudVolume` like a
file's, so every part of the bench works on it, the reference and the probes too.
`cloud_noise` chooses how the billows displace the surface. `passes`, the default,
is the above. The others make the cloud a function of a point and the spheres
alone, for a march without voxels, and are voxelised as the passes' cloud is, to be
seen beside it; all have its silhouette, none its look yet.

- **`surface`** and **`point`**: the distance to the spheres' union, their own
  distances under a smooth minimum that fills a right-angled crease as far as the
  passes' rounding does, less all three scales' displacements, read at the union's
  point nearest or at the point itself. Every scale then acts along the sphere's
  radius: on the flank of a coarse billow a finer one slides the flank where the
  passes raise a billow on it, so both are blobbier and less detailed. `surface`
  also has flat cuts where the nearest sphere changes and its nearest point jumps;
  `point` has ledges, overhangs and a few specks off the surface. 8.6 s to make,
  for the passes' 2.9.
- **`remeasured`**: the passes as a point can follow them, a sphere at a time, the
  cloud the union of the spheres so displaced. A scale reads its noise at the point
  nearest on the surface the scale before left and pushes along the line from that
  point to the point asked about, which is that surface's normal. The scale's slope
  across the surface says where the pushed surface comes nearest, were it a plane of
  that slope, one more reading of the noise there gives a point the surface does
  hold, and the distance is to that point or to the one straight under, whichever is
  nearer. A distance to a point the surface holds is never short of the surface's
  own, so no scale reaches past its amplitude of the surface before. Dividing the
  distance by the slope's tilt instead, the plain first order, takes a flank for a
  plane without end and leaves spikes, needles or slivers standing off the surface,
  by how the noise is read; that was tried three ways and dropped.

  Read so, the distance is longer than the true one near the surface, by 15% within
  the second scale's amplitude and 22% within the third's, and the finer scales
  reach less far than the passes': with the noise computed, the second adds 91% of
  the surface area the passes' second adds, the third 54%. So `remeasured`
  multiplies the finer scales' amplitudes by what makes each add what the passes'
  does, counted in voxel faces between inside and outside. With the noise from the
  tables and its slope in closed form those are 1.17 and 1.55: 995,122 and
  1,155,250 faces for the passes' 996,874 and 1,155,874 on seed 42. On seed 7 the
  first scale's own draw of the noise leaves less surface and the end is 2.7%
  under the passes', 1,117,594 for 1,148,976. Side by side the billows are as the
  passes', flanks included, with nothing off the surface; they are other billows,
  the tables' noise being another draw. 16 s to make on the CPU.
- **`spheres_1`, `spheres_2`, `spheres_3`**: `remeasured` with its coarsest one, two
  or three scales as spheres and not as noise. A scale covers the surface of the
  spheres so far with puffs as wide as its billows and no more than half their
  parent across, each centred 0.95 of its parent's radius out as the cluster's own
  are, placed at random until no more fit a width apart on average. A parent too
  small for a scale's puff is left to the next scale. Seed 42 goes from 124 spheres
  to 216, 774 and 3,613.

  The puffs only add, where the noise moves the surface in as far as out, so the
  cloud is fatter and the tower's neck fills. With one scale as spheres and two of
  noise the look is nearest the passes'; with all three the puffs are of few sizes
  and read as a pile of balls. A first rule, caps that rise a scale's amplitude out
  of the surface with the noise's crest over its crease, gave caps too low to see
  and a cloud of smooth balloons; it was dropped.

  The march through the spheres tests every sphere of a cloud for each stretch of
  a ray, and with 774 spheres takes 12.2 ms a frame at 0.1 /m for the 6.2 ms of
  `remeasured`, at 1920x1080. Walked through the cloud's grid of sphere lists
  instead, one stretch through the grid's box with the jumps the lists allow, the
  same frame is 4.6 ms, and 3.7 ms at 0.4 /m, for the voxels' 3.2 and 3.3; that
  walk is a shader variant measured and not in the tree. `spheres_3` is past the
  1,024 spheres a march holds, so only its voxels are right.

  The light solved the 63 cluster spheres of radius 25 m or more until 2026-11-23,
  the rest being density alone; that solve cost 0.6 to 1.2 ms a frame whatever the
  shape, by the difference to a build that runs it on the first frame alone. It now
  solves every sphere, a cell each at 0.1 /m, at most 1,024 over all clouds. At
  1920x1080 with the voxels' march and the sun's depths marched, against the path
  traced reference over the frame, into the sun's side and from behind:

  | shape | spheres | frame, 63 solved | frame, all solved | mean difference, 63 solved | all solved |
  | --- | --- | --- | --- | --- | --- |
  | `remeasured` | 123 | 11.5, 10.3 ms | 11.4, 11.2 ms | -0.3, -0.1% | -0.4, -0.2% |
  | `spheres_1` | 216 | 11.5, 10.0 ms | 13.8, 11.7 ms | -0.8, -3.7% | +1.7, +5.0% |
  | `spheres_2` | 774 | 11.8, 11.1 ms | 18.2, 17.9 ms | -1.5, -6.7% | +3.4, +9.5% |

  The mean absolute difference moves less, 3.7 to 7.7% before and 3.7 to 9.8%
  after. With the puffs solved the cloud is too bright where it was too dark, most
  from behind, and the puffs' creases wash out; why is not known. The cells of 774
  spheres take about a second more to build.

  The frame's two parts apart, lit side: the light's passes, which follow the
  sphere count, as the tree's build less one that runs them on the first frame
  alone, at 480x270 where the march is small; and the rest, the march in the main,
  which follows the pixels and the steps, as that build's frame at 1920x1080. The
  rest is good to a millisecond between runs.

  | shape | light, 63 solved | light, all solved | march, 63 solved | march, all solved |
  | --- | --- | --- | --- | --- |
  | `remeasured` | 0.5 ms of 63 | 0.8 ms of 123 | 9.5 ms | 9.9 ms |
  | `spheres_1` | 0.7 ms of 63 | 1.2 ms of 216 | 9.8 ms | 10.6 ms |
  | `spheres_2` | 0.5 ms of 63 | 4.2 ms of 774 | 11.0 ms | 13.9 ms |

  The light's passes grow faster than the spheres, as the sun's rates and the grid
  of light lists each loop over every sphere each frame. The march grows too: a
  step reads the light of the spheres its cell lists, and more are listed.

  Why the puffs come out too bright at 0.1 /m: the solve's own fluence, not the
  view. The sun's fluence traced through the union of `spheres_2`'s 774 spheres
  (`sphere_graph_table.py`'s tracer) against the NumPy solve, as the ratio of
  their sums over the cloud:

  | cloud, extinction | solve over | solve alone | with the sun's table |
  | --- | --- | --- | --- |
  | the cluster alone, 0.1 /m | its 63 large | 0.99 | 1.02 |
  | | all 123 | 0.99 | 1.02 |
  | with the puffs, 0.1 /m | the 63 large | 0.82 | 0.82 |
  | | all 774 | 1.16 | 1.22 |
  | with the puffs, 0.4 /m | the 63 large | 0.82 | 0.78 |
  | | all 774 | 1.09 | 1.04 |

  The excess is in the light the spheres' exposed points take from the spheres
  their fans' rays end on: 47% of the rays end on a sphere with the puffs, 33% in
  the cluster alone, and with nothing arriving along them the solve over all falls
  from 1.16 to 0.50. A ray's end gives the mean light leaving that sphere's cell,
  as a wall would; a puff at 0.1 /m is 0.6 to 1.2 transport mean free paths in
  radius, and light crosses it. At 0.4 /m, the puffs four times as deep, the
  excess is 4% with the table, and in the bench the frame's mean difference from
  the reference goes from -13.6% with 63 solved to +2.8% with all from behind,
  14.7% to 5.7% absolute, and from 4.8% to 4.0% on the lit side. Two lesser
  parts at 0.1 /m: the exchange hands out 4.6% more than is sent, a cell's mean
  being more than what its side towards a neighbour sends; and the table, fitted
  to solves over the large spheres alone, adds 6.5% where it added nothing.

  `graph_exchange = .through`, the default since, takes the wall away (`walls`
  keeps it): a fan's ray
  goes on through the spheres it meets, each stretch in the sphere nearest by the
  power distance giving its cell's leaving light by what a medium of the transport
  extinction emits along it, and the sky taking what passes them all
  (`SphereCells.zig`'s `walk`). The frame's mean difference from the reference,
  lit side and from behind, with the mean absolute one:

  | cloud | 63 solved | all, `walls` | all, `through` |
  | --- | --- | --- | --- |
  | `remeasured`, 0.1 /m | -0.3, -0.1% (4.5, 3.8%) | -0.4, -0.2% (4.5, 3.7%) | -1.5, -2.2% (4.6, 4.2%) |
  | `spheres_1`, 0.1 /m | -0.8, -3.7% (4.3, 5.5%) | +1.7, +5.0% (4.4, 5.8%) | -0.3, +0.7% (4.1, 3.8%) |
  | `spheres_2`, 0.1 /m | -1.5, -6.7% (4.9, 7.7%) | +3.4, +9.5% (5.5, 9.8%) | -0.1, +1.3% (4.6, 4.2%) |
  | `spheres_2`, 0.4 /m | -1.2, -13.6% (4.8, 14.7%) | +1.6, +2.8% (4.0, 5.7%) | +1.0, +1.1% (3.9, 5.2%) |

  A cell then takes light from seven times as many cells, 141,958 exchanges for
  19,141 with 774 spheres, and the light's passes go from 0.8, 1.2 and 4.2 ms to
  1.0, 1.4 and 4.6 ms for the three shapes; the march and the host's second for
  774 spheres' cells do not move.

- **`eroded`**: the billows as games' clouds take them, an experiment of
  2026-11-23. Every scale's shift is summed ahead of time into two tables that
  tile (`src/assets/ErosionTables.zig`): the coarsest scale's, 128 texels over 4 of
  its billows, 520 m, and the two finer ones' together, 128 texels over 260 m. A
  point reads both where it is and takes their sum from its distance to the
  spheres' plain union; the detail is read only where it can still bring the
  surface. The noise is the billows' own on lattices that repeat with a table, the
  rounded cells 5 to 4 billows where the recipe has 5.2, and each scale is
  stretched and centred over its whole table, so the tables are every cloud's and a
  cloud only reads them from a place of its own. Seed 42, 1920x1080, 0.1 /m:

  | | `passes` | `remeasured` | `point` | `eroded` |
  | --- | --- | --- | --- | --- |
  | the generator's bake | 3.1 s | 16.5 s | 18.0 s | 0.57 s |
  | surface area, recipe units squared (179.6 with no billows) | 336.1 | 341.3 | 311.1 | 290.9 |
  | the light against the reference, lit side and behind | +0.7, +0.1% | -0.4, -0.6% | +0.1, -0.5% | -0.4, -0.6% |

  The frame's march alone, lit side, by the build that runs the light's passes on
  the first frame only; the light's passes are 0.9 ms for either, 123 spheres:

  | march | `remeasured` | `eroded` |
  | --- | --- | --- |
  | voxels, sun's depths from the map | 2.5 ms | 2.6 ms |
  | no voxels, sun's depths from the map | 5.8 ms | 3.6 ms |
  | voxels, sun's depths marched | 10.1 ms | 9.2 ms |
  | no voxels, sun's depths marched | 133 ms | 29.3 ms |

  The march with no voxels draws the voxels' cloud, 0.8 and 0.2% apart over the
  frame, the difference a rim where the voxels' filter softens the edge. The
  tables take under a second to make on the machine's threads, at start.

  It reads as billows, smoother than the passes': 71% of the area they add, where
  `point`, the same reading of the noise computed, adds 84%. With the two finer
  scales' amplitudes times 1.17 and 1.55 the area is 315.7, with 1.35 and 2.1
  345.8, past the passes'; the cloud is then as rough but not the passes' cloud:
  the large spheres still show as balls, and specks stand off the surface. A
  finer scale here moves the surface along the spheres' normal, not along the
  normal the scale before left, which is what the passes and `remeasured` do.

Inside a sphere these take the depth in that sphere, not the depth below the
union's surface, so where spheres overlap by less than the noise's 44 m the noise
can pinch the neck between them further than the passes do.
The viewer's volume pickers list it as `procedural`, with a seed field under the
picker and a `billowy noise` checkbox (the config's `cloud_billows`) that, off,
leaves the surface as the spheres' union with its creases rounded, in the same
place; the probe cache keys a field by each procedural volume's seed, its billows
and the recipe's version.

| | |
| --- | --- |
| recipe unit | 100 m, which at the bench's default extinction is 1.8 transport depths, inside the 0.5 to 4 the method was measured over |
| voxel | 2 m, the reference's 0.02 units |
| seed 42 | 123 spheres; 547 x 364 x 344 voxels |
| time | 15 s in a Debug build, 2.8 s in ReleaseFast |

Departures from the reference:

- The random numbers are Zig's, so a seed's cluster is not the reference's cluster
  of that seed; the recipe is.
- The last pass writes each voxel's coverage, a ramp of one voxel about the surface,
  where the reference thresholds: the trilinear filter then has an edge to filter.
- y is up.

## The density from the spheres

`graph_density = .spheres` has the sphere graph's march read the cloud from its
spheres and billows, with no volume (`shaders/clouds/sphere_density.slang`), where
every cloud is made with `cloud_noise = .remeasured`; the default, `.voxels`, and any
other cloud read the volumes. The shader holds the generator's noise and its
`remeasured` reading of it, with the noise's slope in closed form where the
generator takes differences, and the host hands it each cloud's spheres in the
cloud's recipe frame and the scales the bake calibrated. The reference still reads
the volume the generator bakes from the same function, so the two are one cloud: on
the default cloud at 0.1 /m the march's image is the volumes' to 0.15% over the
cloud's bins, 3% in the worst, and to 0.25% with the sun's depths marched too.

What a step reads is settled as early as the spheres allow, exactly:

- A grid over each cloud's recipe frame, cells the size of its smallest sphere,
  lists per cell the spheres whose surfaces may come near it, deepest first, or says
  that one sphere holds the cell past all its billows can take: 112,832 cells and
  203,399 listed spheres for the default cloud.
- Each sphere has a band its surface keeps to: the least and the most the coarsest
  scale moves it, sampled over the sphere and then held to, with the finer scales'
  amplitudes either side. A small sphere sees little of the coarsest scale's noise,
  so its band is narrow. A point a sphere holds past its band is cloud, and one past
  every sphere's band is not, with no billow read. Either way the density is the
  same out to the distance by which the point clears the band, which the march of
  the sun's depths takes in one step.
- After each scale, a point farther from the surface than the amplitudes left to
  come is settled: no scale moves the surface past its amplitude.

The march's own time is the volumes': with the billows left out the frame at
1920 x 1080 is 2.9 ms for the volumes' 3.1. The noise is the cost, and how it is
read decides it.

- **Computed**, three octaves of gradient noise and a search of the cells about the
  point: 17 ms with the sun's depths from the map, 10 of them the coarsest scale's,
  and 1.1 s with the depths marched, for the volumes' 9.8 ms. A step within the
  billows' reach of a sphere's surface reads the noise twice a scale and sphere.
- **From two tables that tile** (`src/assets/BillowTables.zig`), as it is now: one
  octave of gradient noise with its slope, and the way to the nearest of the cells'
  feature points, 129 texels a side each, 16 lattice cells to a period. A reading is
  four fetches, three octaves' and the cells'; the octaves' sum, the fold that makes
  the creases and the cells' profile are worked after the fetch, so the creases stay
  sharp, and every octave of every scale reads at its own size and, by its seed,
  from its own place, so nothing repeats within a cloud: the coarsest octave of the
  coarsest scale has a period of 2 km. The generator bakes from the same tables,
  read the same way.

With the tables, at 1920 x 1080 on the default cloud:

| | volumes | spheres |
| --- | --- | --- |
| 0.1 /m, the sun's depths from the map | 2.8 ms | 6.2 ms |
| 0.4 /m, the same | 2.7 ms | 8.4 ms |
| 0.1 /m, the sun's depths marched | 9.8 ms | 162 ms |

The map of the sun's depths is baked from the spheres too where the march reads
them, taking in one step each stretch the spheres settle, and it is now baked only
when the sun, the clouds or the extinction change: a bake from the spheres is
4.6 ms, a frame's worth of the view's march. Before the spheres had bands of
their own, one whole reach for all, the frames were 6.6 and 9.3 ms, and of the
6.6, 2.7 were the march without its billows, 2.0 the coarsest scale and 1.6 the
two finer; a step read the noise for two spheres on average, the second costing
as much as the first. The marches
towards the sun stay out of reach, two for every step of the view's; reading each
cloud once for a ray did not help, as a cloud kept across a march's steps goes
through local memory. The images agree with the volumes' to 0.26% from two sides
and 1.3% into the sun, where the two maps differ.

## The solve on the host and the GPU

The cells are the cloud's alone, so the host measures them, whenever the spheres
move or the cloud's extinction changes (`src/render/SphereCells.zig`): each sphere's
part of the power diagram, cut again into 7, 15 or 27 cells about sites inside it
where `graph_cells_cut` is on and the sphere is more than `graph_cell_depth`
transport mean free paths across (off by default: on the billowy cloud the cut
costs its time and shows nothing, see Open);
the faces between cells, 61 points each; the exposed surface points and what each
of their 16 rays ends on; and each cell's equations, solved for its own unknowns, so
that what is left per face, per cell a point sees and per harmonic of the sky is
what it gives each of those unknowns. What depends on the sun or the sky runs
each frame (`shaders/modes/cloud_bench_spheres.slang`), and the unknowns stay from
frame to frame, so that a frame's sweeps go on from the last frame's.

| kernel | threads | what it does |
| --- | --- | --- |
| `measure_rates` | a deposit point | the sun's deposit there, the chord towards the sun through the union of the spheres |
| `gather_deposits` | a cell | the deposit times each monomial, summed over the cell's points, and the sky's light on its exposed points from the sky's harmonics: what the frame alone gives the cell's unknowns |
| `sweep` | a row of a cell's unknowns | one block-Jacobi sweep, over the cell's lists of faces and of the cells its points see; a dispatch a sweep |
| `list_spheres` | a grid cell | the lists of the spheres the march blends at a point |
| `bake_sun_depths` | a column | the optical depth along the sun's light through the density, a 3D map over the ball about the clouds |

A frame whose unknowns start from nothing, the cells just built, takes 256 sweeps.
`python/clouds/sphere_graph_solve.py` is the same solve in NumPy, and the two agree
to float precision, 1e-6 to 4e-6, on the default cloud at 0.1 and at 0.4 /m, 63
cells, and to 2e-5 with the cells cut to 2 transport mean free paths, 877; with
every sphere solved, 123 cells, to 1e-6 under either `graph_exchange`
(`--exchange`).

A sweep's time is its longest thread's, and a thread's is the buffer reads it makes
one after another, however few threads there are. A second-order field has 10
unknowns where the first-order one has 4, so a face couples 100 numbers, not 16:
with a thread a cell that reads them all and then applies the cell's inverse, 32
sweeps took 1.1 ms where the first-order solve's took 0.14. Hence the equations
solved on the host: no row of a cell's unknowns then needs another row's, each gets
a thread, and the 32 sweeps take 0.4 ms. Half of that is the faces of the cell that
has the most; the cells' exchange and the dispatches share the rest.

The view's march (`sphere_graph_main` in `shaders/modes/cloud_bench.slang`) then
reads, per step: the spheres' blend from the cell's list, two fetches of the sun's
depths, two of the table, one of the series.

Departures from the reference, each checked against it:

- **A second-order field for the sun.** The reference's field is linear, plus a
  bowl fixed by the sun's mean deposit in the cell, its equations the balance of the
  light's energy and of its first moment with a face's flux taken at the face's
  centre. That is this weak form at the first order with one point a face. The
  sun's light falls off within a transport mean free path of the lit surface, and
  the bowl spreads it evenly through a sphere many of them across, into its
  shadowed side (Open, denser clouds). So the sun's field carries all six
  second-order terms as unknowns and no bowl. The sky's light has no such deposit
  and stays at the first order; its faces take the same 61 points, which moves its
  images by 0.1%.
- **Cells by points in the ball.** The reference integrates on a voxel grid; the
  port takes 512 points spread through each sphere's ball. On the reference's
  124-sphere cloud the fluence error against its Monte Carlo is 19.5% for the solve
  alone and 11.9% with the table, the reference's 19.5% and 12.0%; 128 points give
  20.5% and 11.8%, 2048 give 19.4% and 11.9%.
- **Plain sweeps.** The reference mixes its sweeps (Anderson, depth 2), which needs
  sums over all unknowns between sweeps. Plain block-Jacobi needs none. From
  nothing, with a cell a sphere, the unknowns are within 2% of converged after 22
  to 26 plain sweeps against 10 to 14 mixed, and within 0.6% after 32.
- **Four right-hand sides, not ten.** The reference solves the sun and each of the
  sky's nine harmonics, to combine them per colour later. With everything solved
  each frame the port solves the combination directly: the sun and the sky's red,
  green and blue, each ray that escapes reading the sky's radiance from its
  harmonics. The system is linear, so the two are the same.
- **The bench's phase, not Henyey-Greenstein.** The reference is built on g = 0.85.
  The bench's droplets scatter by a fitted Mie phase, sharper on the scatter nearest
  the view than on the rest, of mean cosines 0.858 and 0.819. The port takes the
  transport extinction from the second, and generalises the series: a chain's phase
  is the convolution of its scatters', whose Legendre moments are their products
  (g^l for Henyey-Greenstein, which gives the reference's closed form back). Its
  first term, single scattering, is the phase itself, evaluated per pixel; the rest
  is a table baked on the GPU from 256 moments. The sun's correction table is
  refitted to this phase (below).
- **The sun's depths from a map.** One 3D map per frame, 256 texels per axis by
  default over the ball about the clouds, gives the depth towards the sun and, with
  the column's last texel, the depth on past the point. Its texels are 5.8 m for
  the default cloud, under 3 of the cloud's voxels: the sun's shadows are that soft.
  512 texels are within reach (`graph_sun_texels`). Since 2026-11-22 the map is
  `graph_sun_depths = .map` and the default is `.march`: two marches through the
  density at every step of the view's, towards the sun and on past the step, by
  `sun_march_cells`, to the volumes' ends, as the table reads either depth however
  deep. At 1920 x 1080 on the default cloud the frame is 9.5 ms for the map's 2.9
  at 0.1 /m and 11.2 for 2.7 at 0.4 /m, half of it each march; stopping both at
  `sun_depth_max` in transport depths saves nothing at 0.1 /m and 1.5 ms at 0.4.
  The images differ by 0.2 and 0.7% over the cloud. Of six views without the
  noise, five score the same against the reference either way; into the sun at
  0.4 /m the lit bins are 1.14 times the reference's by march, 1.10 by a
  512-texel map and 1.04 by the 256-texel one, and a fixed quadrature a voxel
  fine gives the march's 1.14: with the depths exact the forward series draws the
  rims too bright, which the map's softness had hidden.
- **The background.** The reference fades what lies behind the cloud through the
  transport extinction, as if the cloud scattered it straight on. Against the
  bench's sky, which has a horizon and an aureole, that showed the sky through the
  cloud, and the skylit cloud came out 11% too bright, 42% under a low sun. The port
  uses the reference's other rule, the one it gives for comparing with a path
  tracer: the background fades through the whole extinction, and the difference
  between the two transmittances takes the sky about the view's direction, as its
  harmonics to order 3 smooth it.

`python/clouds/sphere_graph_solve.py` checks the kernels: it rebuilds the solve
in NumPy from the spheres alone and compares what `earth render --out-graph` dumps.
For the default cloud the cells agree to 3e-5 and, at 32 sweeps, the sun's unknowns
to 0.2% in value and 0.5% in slope, the sweeps' distance from converged.

## The sun's table, refitted

`python/clouds/sphere_graph_table.py` fits the table to the bench's phase and to the
port's own solve, on the GPU, in three minutes:

- **The clouds.** 48 clusters of the procedural clouds' recipe, each under an
  extinction drawn from the viewer's range (0.05 to 0.4 /m) and a sun drawn evenly
  over the sky: 32 to fit, 8 held out to choose the fit's smoothness, 8 to test.
- **The truth.** Photons traced in Taichi through the exact union of the spheres,
  scattering by the droplets' phase past the first scatter up to the reference's
  bounce limit, tallied on the reference's 0.1-unit grid at every tentative
  collision. With Henyey-Greenstein g = 0.85 on three of the reference's test clouds
  it gives the reference's own fluence to 0.1 to 0.3% in each band of depth, in a
  fifth to half a second a cloud where the reference's tracer takes 45 s on a core.
  The fit's clouds, traced with four times those photons, take 3 s each.
- **The solve's inputs.** `sphere_graph_solve.py`'s rebuild of the kernels, at a
  cold frame's 256 sweeps.
- **The fit.** The reference fits boosted trees and samples them at the table's
  nodes. This fits the nodes themselves, by conjugate gradients on the least-squares
  problem of the table's quadrilinear read, with a penalty on the differences between
  neighbouring nodes that carries the samples' values flat into the nodes no sample
  reaches, four fifths of them on the reference's samples. On the reference's own samples it leaves 12.5% on
  its test clouds where its table leaves 12.1%.

Fluence error on the 8 test clouds, as the reference measures it:

| | error |
| --- | --- |
| the solve alone | 19.6% |
| with the reference's table, fitted for g = 0.85 | 11.1% |
| with the refitted table | 11.0% |

The refit changes nothing that shows: the reference's table already carried over,
its inputs being in transport depths. The images below move by 2% at most in mean
and 0.2 points in error. What the four inputs cannot tell apart is what is left.

The table is fitted to the solve it corrects, so it was fitted again for the sun's
second-order field, at a cold frame's 256 sweeps: on the 8 test clouds the solve
alone is 17.5% off and 9.8% with its table, where the first-order solve, its cells
uncut, was 19.6% and 10.8% with its own. The first-order solve's table read by the
second-order solve leaves 10.3%.

Refitted again on 2026-11-23, a table per exchange
(`src/render/sphere_graph_sun_table_walls.f16` and `..._through.f16`, the bench
taking the one of its `graph_exchange`): the solve now over every sphere, and a
third of the set's clouds with one scale of the billows as spheres and a third with
two, 124, about 210 and about 810 spheres. The traces are the two fits' own, 8,000
counts in a cell of unit fluence where the fit before took 32,000. The fluence's
error over the eight test clouds:

| exchange | the solve alone | the table before | the table fitted |
| --- | --- | --- | --- |
| `through` | 16.6% | 12.3% | 9.5% |
| `walls` | 17.2% | 13.4% | 9.7% |

Both fits take the smoothness 10, the least of the held-out clouds' errors within
a sweep widened to 1e3. In the bench, the frame's mean difference from the
reference, lit side and from behind, with the mean absolute one:

| cloud | `walls`, table before | `walls`, fitted | `through`, table before | `through`, fitted |
| --- | --- | --- | --- | --- |
| `remeasured`, 0.1 /m | -0.4, -0.2% (4.5, 3.7%) | -1.4, -2.6% (4.6, 4.3%) | -1.5, -2.2% (4.6, 4.2%) | -0.4, -0.6% (4.5, 3.8%) |
| `spheres_1`, 0.1 /m | +1.7, +5.0% (4.4, 5.8%) | +0.5, +0.8% (4.1, 3.9%) | -0.3, +0.7% (4.1, 3.8%) | +1.0, +1.9% (4.2, 4.1%) |
| `spheres_2`, 0.1 /m | +3.4, +9.5% (5.5, 9.8%) | +2.0, +3.8% (4.8, 5.3%) | -0.1, +1.3% (4.6, 4.2%) | +1.3, +2.3% (4.7, 4.5%) |
| `spheres_2`, 0.4 /m | +1.6, +2.8% (4.0, 5.7%) | +1.1, -2.1% (3.7, 5.4%) | +1.0, +1.1% (3.9, 5.2%) | +1.9, -0.1% (3.9, 5.2%) |

Under `through` the fitted table gives the bare cloud back what the exchange took
and leaves the clouds with puffs a point brighter; under `walls` it takes most of
the puffs' excess and darkens the bare cloud.

## The view: rescaled or by the flux

`graph_view` chooses how the solve's fluence reaches the view. The sun's beam terms,
its isotropic scatter in the rescaled medium and the forward series, are the same
in both.

- **`rescaled`**, the reference's and the default: the fluence scatters
  isotropically in the rescaled medium and fades through it. The solve's flux does
  not enter: an isotropic scatterer's source is the fluence alone, and the march's
  integral along the view recovers what the flux would say.
- **`closure`**: the fluence scatters by the droplets' phase through the cloud's
  whole extinction, as the probes' light does, the diffusion's flux -D grad phi
  giving it a direction by `probe_closure` (P1 or the von Mises-Fisher lobe), and
  `first_scatter` saying whether the phase's forward peak counts as straight on.
  The view then sees a mean free path deep instead of a transport mean free path,
  5.5 times less, and what lies behind the cloud fades as that light does.

## The forward sky

The rescaled medium lets through exp(-(1 - g) tau) of what lies behind a depth tau,
the cloud itself exp(-tau). The difference is sky the cloud scattered forward, and
`graph_forward_sky` says what it looks like in the `rescaled` view.

- **`smoothed`**, the reference's: the sky's harmonics to order 3
  about the view. They are nearly the same in every direction, so every rim takes a
  mid-sky brightness whatever lies behind it. Split into its terms on the sky-lit
  default cloud, this term, not the solve's fluence, is most of a rim's light, and
  it leaves rims over the dark ground 16 to 48% too bright and rims over bright sky
  10 to 14% too dark.
- **`scattered`**, the default: the sky about the view as the droplets' scatters blur it. Along
  a depth tau the scatters are Poisson with mean tau, and n of them multiply band l
  of the sky by the phase's moment n times over, the whole peak's the first time as
  the bench's reference scatters. `bake_sky_scatters` holds the sky after 1 to 5
  scatters, each slice the one before spread by the phase; past them only the
  harmonics' bands are left, the next at a hundredth, and their sum over the
  remaining counts is closed. The mean sky then loses what the rescaled
  medium scatters, so that a uniform sky still comes out uniform.

A scatter's spread is summed per lobe of the phase, over 32 strata of its cosine
and 8 directions evenly about the axis. A first version drew 64 directions of one
fixed low-discrepancy pattern, which spread further up and down than sideways: the
sky's vertical band 1 was down to 0.11 after five scatters where the moments say
0.39, so the ground took the sky's brightness. The slices' bands 0 to 3 now follow
the moments within 3%, measured on a dump of the table.

The light that scatters forward is taken along the view's own depth from every
direction. At a base's rim the bright sky above lies behind the cloud's body, which
that misses: seen from the side those rims stay 8 to 38% too bright, where over
bright or like sky they are within 5%. The table is about 1 ms when the sky changes
and nothing a frame.

| view, sky alone | `smoothed` ratio | difference | `scattered` ratio | difference |
| --- | --- | --- | --- | --- |
| sun 50 degrees high, from the lit side | 1.010 | 6.7% | 1.002 | 5.4% |
| the same, from the far side | 0.996 | 5.7% | 0.982 | 4.8% |
| sun 11.5 degrees high, into the sun | 0.995 | 10.9% | 0.981 | 6.9% |

From 53 degrees above and from 51 degrees below, the whole cloud's difference stays
at 8 and 9% either way; its rims, where the opacity is 0.1 to 0.8, go from 9.1 to
6.9% seen from above and from 9.3 to 4.0% from below.

With the sun on, the differences move by 0.3 points at most, the sun's own
dominating them.

Looking down on the sky-lit cloud, bands a little inside the outline still come out
up to a tenth too bright. There the solve's fluence alone is 9% over what the
reference shows, and 14% under where the reference is brightest: the solve spreads
the sky's light more evenly over the cloud than the reference does. `scattered`
adds 0.1 to it where `smoothed` added 0.03, of 2.5. Letting the solve's rays read
the sky's table instead of its harmonics to order 2 did not help: the cloud came
out 7 to 10% too bright from above, and it was not kept.

## The blend between spheres

`graph_blend` chooses whose fields make the fluence at a point. Like
`graph_forward_sky` it is a config's field alone, off the panel.

- **`holding`**, the reference's: the spheres that hold the point,
  each by (1 - rho^2 / r^2)^2, and outside them all the nearest one's at its
  surface. Every sphere's weight is zero at its own surface, so along the circle
  where two surfaces meet, and outwards from it through the displaced density, the
  fluence steps from one sphere's field to the other's. Each field is a quadratic
  fitted to its own cell, and the two do not agree there. Split into its terms, the
  image has its hard arcs in the solve's fluence alone: the sun's beam, its series
  and its correction have none. The denser the cloud the steeper each field and the
  shallower the view, so the larger the step: `presets/sphere-artifact-reproduce.zon`,
  at 0.4 /m, shows the spheres as discs.
- **`across`**, the default: every sphere whose surface lies within a transport mean free path
  of the deepest one's there, by the square of what is left of that path, each
  field read at the point or, outside its sphere, at its surface. The deepest
  sphere's field has weight one, and the step is spread over that path, 14 m at
  0.4 /m and 55 m at 0.1 /m. The lists of spheres reach as much farther.

On that preset the arcs are gone and the cloud's difference from the reference
stays where it was, 17.9% against 18.0% at 0.4 /m, 8.7% against 8.8% at 0.1 /m and
8.8% against 8.5% at 0.05 /m. On the table's views below the differences move by
0.3 points at most, and the sun's light is 0 to 3% brighter. A frame at
1920 x 1080 is 0.1 ms longer at 0.4 /m, 0.3 ms at 0.1 /m and 0.5 ms at 0.05 /m, as
more spheres count the thinner the cloud. The fields still differ from sphere to
sphere, and each is smooth: the cloud reads as soft lobes where the reference has
finer relief. The sun's correction table was fitted with `holding`'s values.

## Against the bench's reference

Measured with the first-order field; what the second-order one changes is under
Open, denser clouds.

The default cloud, seed 42, at 960 x 540: mean luminance over the cloud's pixels,
sphere graph over the 256-sample reference, and the mean absolute difference over
the reference's mean, both on 4 x 4 pixel bins. The reference's own noise at 256
samples is part of the difference. `closure` is with the von Mises-Fisher lobe and
the forward peak straight on; P1 is within a point of it everywhere, and without
the peak it is worse in every row.

| view | light | `rescaled` ratio | difference | `closure` ratio | difference |
| --- | --- | --- | --- | --- | --- |
| sun 50 degrees high, from the lit side | sun and sky | 1.019 | 10.9% | 1.154 | 18.6% |
| | sun | 1.021 | 13.5% | 1.198 | 23.7% |
| | sky | 1.010 | 6.7% | 0.985 | 5.0% |
| the same, from the far side | sun and sky | 1.020 | 9.5% | 1.109 | 14.3% |
| | sun | 1.025 | 11.4% | 1.139 | 17.6% |
| | sky | 0.996 | 5.7% | 0.948 | 6.7% |
| sun 11.5 degrees high, into the sun | sun and sky | 1.019 | 8.7% | 1.055 | 10.0% |
| | sun | 1.023 | 9.9% | 1.070 | 11.7% |
| | sky | 0.995 | 10.9% | 0.954 | 8.4% |

The reference's authors report 7 to 11% for images under their own phase. Seen side
by side, `rescaled`: the silver lining and the lit lobes match; the shadowed base
against a low sun is brighter and shows its spheres, the artifact the handoff names;
the creases are softer than the reference's.

`closure` draws the lobes and creases more sharply, but the sun's light comes out
7 to 20% too bright, and the shadowed base shows its spheres as discs with edges,
hard ones under the von Mises-Fisher lobe, where `rescaled` shows soft patches. The
flux is one slope a sphere, discontinuous from cell to cell, and the view now reads
it directly. The brightness is likely the closure's extrapolation: it takes the
fluence to go on rising inwards as it does at the surface, where under a sunlit
surface it peaks within a transport mean free path; this was not isolated. The
sky's light, which has no such peak, comes out about as close either way.

## What it costs

Frame times in the `approximation` view at 1920 x 1080, an RTX 4090, ReleaseFast,
the default cloud of 63 solved spheres, 32 sweeps a frame, 256 texels, with the
sun's field of the first order, as it was, and of the second:

| extinction | cells | first order | second |
| --- | --- | --- | --- |
| 0.1 /m | 63 | 2.4 ms | 2.7 ms |
| 0.4 /m, cells uncut, the default | 63 | 2.2 ms | 2.5 ms |
| 0.4 /m, cells at most 4 transport mean free paths across | 251 | 2.6 ms | 2.9 ms |
| 0.4 /m, at most 2 | 877 | 4.1 ms | 4.6 ms |

The second order's 0.25 ms is the sweeps': with one sweep a frame the two are 0.05
ms apart, the march reading as many elements a cell as before. Before the cells
moved to the host, when every kernel ran each frame over every pair of spheres, the
frames took 2.8 ms at 0.1 /m and 3.0 ms at 0.4 /m. A first version, with a thread a
sphere for the cells and a dispatch a sweep whose threads scanned every sphere, took
27 ms: a thread that loops long is slow however idle the GPU is.

## Open

- **The base's bright rim.** `presets/rim-reproduce.zon`, sky alone: the cloud's
  base against the dark sea is 3 to 15% too bright with `scattered`, 8 to 26% with
  `smoothed`, and reads as an outline. Along it the forward sky is 0.07 to 0.36 over
  what the reference leaves for it at every depth, of 0.2 to 1.5, while the
  fluence is under the reference's whole; over bright sky the rims are 2 to 4%
  dark. The forward sky is blurred about the view as if the sky were open all
  round, where at the base the directions just above the view cross the cloud's own
  body; this is argued from the terms, not shown. A fix would fade the sky from
  each direction by the cloud it crosses on its way to the view's ray, for instance
  by one march a pixel a frame from a point drawn along the view in a direction
  drawn from the phase, and must keep a uniform sky uniform: the mean sky the
  rescaled medium scatters would have to be faded the same way. Not built.
- **The flux between cells.** `closure` shows each sphere's slope as its own; a
  flux blended or solved across the cuts would be the next thing to try.
- **The solved radius.** Spheres under 25 m are left out of the solve by a fixed
  length, as the reference does; it notes that an optical radius would be the
  better rule, untested.
- **Clouds lighting each other.** Several procedural clouds solve as one cluster,
  so they shadow and light each other in the solve; the reference never tested more
  than one.
- **Denser clouds.** The sun's light loses accuracy with extinction, the sky's
  does not. On `presets/sphere-artifact-reproduce.zon`, 16-pixel bins, the
  reference's noise under 2%: the sun's difference is 9.7, 8.9, 12.7 and 18.8% at
  0.05, 0.1, 0.2 and 0.4 /m, the sky's 5.8, 5.5, 5.3 and 5.9%. More sweeps, a
  512-texel map and half the view's steps change none of it at 0.4 /m. The solve's
  own fluence shows the same against the photons traced through sphere unions for
  the table's fit, 48 clouds: with the table 9.6% of the diffuse fluence under 1.5
  transport depths a recipe unit, 10.7% to 3, 13.5% to 5 and 16.3% above, where
  0.1 /m is 1.8 and 0.4 /m is 7.2. Alone, the solve is 21 to 31% too dim within a
  transport depth of the lit surface and 26 to 50% too bright past four, at every
  thickness: one linear field and bowl a sphere spreads the lit skin's light
  inwards. The table sets each depth's mean right, but what is left about it is 9
  to 13% near the surface and 18 to 21% past four depths, and a thick cloud holds
  half its light there where a thin one holds 3%. The cells would have to follow
  the transport mean free path: more than one a sphere, a field with a skin term,
  or a table that also knows how deep its sphere is.

  Two of these were tried in NumPy against traced photons, 40 clouds to fit and 6
  each at 0.05, 0.1, 0.2 and 0.4 /m to test, the blend `across`. The diffuse
  fluence's difference, as it stands: 10.7, 10.3, 13.6 and 21.0% with the table,
  20.2, 19.3, 25.9 and 45.5% without. A fifth input to the table, the transport
  depth below the nearest surface or the deepest sphere's optical radius, leaves
  that where it is: 10.8, 10.5, 13.4, 21.2% and 11.3, 10.7, 13.5, 23.2%. A skin
  term, the fluence as a smooth field less 3 mu^2 exp(-tau) with mu the cosine at
  which the sun's ray entered, which a half-space's diffusion gives exactly and
  which turns the sun into a source at the exposed points, is 56.4, 31.8, 25.5 and
  26.8% without a table and 25.4, 18.9, 16.3 and 18.6% with one: better only at
  0.4 /m, and there by 2 points once the table is on. In a thin sphere the skin
  term and the smooth field are two numbers near 3 whose difference is the small
  fluence. Neither is ported.

  A skin term that fades in thin spheres was tried the same way: a sphere of
  transport radius T gives the share T^2 / (T^2 + k) of the sun's deposit to the
  skin term and the rest to the bowl. With the table, at 0.05, 0.1, 0.2 and
  0.4 /m: k = 4, where the skin term's sideways curvature over the sphere equals
  the deposit, 15.5, 13.6, 14.0 and 17.5%; k = 16, 11.6, 10.6, 12.5 and 16.4%;
  k = 64, 10.7, 9.9, 12.6 and 17.5%; k = 256, 10.6, 10.0, 13.0 and 19.5%; against
  10.5, 10.1, 13.4 and 20.9% as it stands. So between k = 16 and 64 the dense end
  gains 3 to 4 points of 21 and the thin end loses a point or none, and the k that
  does it is measured, not the derived one. Not ported: the view would need the
  cosine at which the sun's ray entered, for instance beside the map's depths.

  More cells a sphere was tried the same way: each sphere's cell cut again by the
  planes between K sites inside it, the pattern's axis towards the sun, each piece
  with its own value, slope and bowl, the fans' rays linked to the piece they hit,
  and the view blending pieces over a transport mean free path as it blends
  spheres. With one site it gives the solve as it stands back to rounding. With
  the table, at 0.05, 0.1, 0.2 and 0.4 /m: 7 sites, 9.5, 7.2, 8.6 and 16.6%; 15
  sites, 9.0, 6.5, 6.4 and 10.8%; against 10.5, 10.1, 13.4 and 20.9%. Without the
  table 15 sites give 17.4, 13.5, 14.2 and 20.8% against 20.2, 19.3, 25.9 and
  45.5%. So the cells' size is the limit, at every extinction, and 15 a sphere
  halve the dense end's difference. The cost is the open part: 860 cells for 63,
  where the sweeps, the cuts and the exchange scan every pair, and 192 plain
  sweeps from nothing still moved the values by up to 2.8% in their last 32.

  What the cells would cost, studied the same way. With the pattern's axis fixed
  instead of the sun's the 15 sites give 9.0, 6.4, 6.3 and 10.7%: the cells need
  not follow the sun, so their geometry is the cloud's alone. With each sphere cut
  into the fewest of 1, 7, 15 and 27 cells that are at most d transport mean free
  paths across, a cell taken as the radius over the count's cube root: d = 4 gives
  10.6, 9.9, 11.5 and 12.8% with 63, 63, 94 and 246 cells; d = 2, 10.6, 8.7, 7.4
  and 10.6% with 63, 94, 246 and 838; d = 1, 10.1, 6.8, 6.0 and 10.9% with 94, 246,
  838 and 1454. Plain sweeps from nothing reach 1% of the converged values in 32
  with one cell a sphere, in about 128 with 7 and in 128 to 256 with 15. From the
  solution for a sun 1 degree away the values start 0.4 to 1.0% off and are within
  0.4% after 8 sweeps; from 5 degrees away, 2 to 5% off and within 1.1% after 16;
  from 20 degrees away, 8 to 21% off and 1 to 3% after 32.

  The cells are ported (above), and the sun's table refitted to them: on its 8 test
  clouds 10.4% where the table before gave these cells 11.1%. Against the bench's
  reference, though, `presets/sphere-artifact-reproduce.zon`'s sun at 0.4 /m is at
  19.3% with 251 cells where it was 18.8% with 63, and 8.7% for 8.9% at 0.1 /m. The
  traced clouds are sphere unions; the bench's cloud has billows 30 to 44 m deep
  over them, 2 to 3 transport mean free paths at 0.4 /m, which no cell follows.
  With the billows off, the same view is at 14.2% with the cells uncut and 12.0%
  cut, and 7.7% at 0.1 /m: the billows are 5 to 7 points of the dense cloud's
  difference, and the cut is worth 2 once they are gone. Near the surface, where
  the view reads it, the traced fluence's difference at 0.4 /m is 20.7% uncut and
  15.3% cut. Two things did not help on the billowy cloud: solving the spheres
  under 25 m as well, 18.8%, and taking the sun's deposit from the density's map
  of depths instead of the spheres' union, 34.5% with the table as fitted.

  So the cut is off by default (`graph_cells_cut`), and the table is fitted to the
  uncut solve: 10.8% on its test clouds, where the cut cells' table gave the uncut
  solve 11.1%. With it the billowy view is at 9.0, 8.7, 12.8 and 19.0% at 0.05,
  0.1, 0.2 and 0.4 /m, and with the billows off (`cloud_billows`) at 7.6% at
  0.1 /m and 13.2% at 0.4 /m.

  What is left with the billows off was split, six views about the cloud, the sun
  behind the view to ahead of it, from above and from below. A path-traced image
  whose first scatter along the view is isotropic in the rescaled medium, and the
  rest the reference's, is the true fluence shown the port's way; with the forward
  series added it is 4 to 6% from the reference in every view, at 0.1 and at
  0.4 /m, two references being 1 to 2% apart: thin bright rims, the body a few
  percent dark. So the view's direction is not it. The port's image against that
  one is the fluence's error: 3 to 6% at 0.1 /m, 9 to 16% at 0.4 /m, where the lit
  parts are right in the mean and the shadowed ones 1.15 to 1.46 times too bright.
  Without the table the shadows are 1.2 to 2.0 times too bright, and with the
  cells cut to a transport mean free path still 1.1 to 1.45.

  One sphere, 7.2 transport mean free paths in radius, shows why. The diffusion
  equation solved finely there (Legendre modes, radial finite volumes) is 7% from
  the traced fluence, 17% too bright in the shadowed skin. The port's cell is 92%
  off: twice too bright deep inside and 3.4 times in the shadowed skin, and 27
  cells are still 36% off, 1.7 times in the shadowed skin. Harmonic polynomials to
  order 6 beside the bowl change nothing, so it is the bowl: the deposit spread
  evenly through the cell puts a hump of fluence inside that the true one, a skin
  under the lit surface over a harmonic field, does not have. With the skin term
  -3 mu^2 exp(-tau) in the bowl's place the same sphere is 32% off with the
  value and slope, 8% with the five harmonics of order 2 beside them, 7% to order
  3. At 3.6 mean free paths: 44% as it stands, 18% with the skin term to order 2,
  11% solved finely; at 1.8 and 0.9 the skin term is worse than the bowl, 42 and
  98% for 25 and 19%, and the fine solve itself is 14 and 17%. Giving the skin
  term the share T^2 / (T^2 + 4) of the deposit, to order 2: 10.5, 15.7, 23.6
  and 27.4% at 7.2, 3.6, 1.8 and 0.9, for 91.9, 44.0, 24.7 and 19.3% as it
  stands.

  On whole clouds, offline, the second-order field is most of it and the skin term
  little. The solve was rebuilt in NumPy with one cell a sphere and, about its
  centre, all ten monomials to degree 2 as unknowns: the squares take the bowl's
  place, weighed by the equations and not fixed by the mean deposit. Each
  equation is the diffusion's, tested by one monomial over the cell, with the
  present jump and mean slope across the faces and the present boundary points;
  the faces keep their 61 points apart, as a quadratic over a face is not its
  value at the centre. The skin term rides beside it with a share of its own. Each
  variant got its own table, fitted as the tool fits it. Four clusters of the
  recipe under each extinction, the fluence off as a share of the traced one's
  sum, then what the surface layer's dark part (a transport mean free path deep,
  under a quarter of the layer's 99th percentile, the image measure's shadows)
  holds against the traced:

  | per metre | 0.05 | 0.1 | 0.2 | 0.4 | dark layer at 0.4 |
  | --- | --- | --- | --- | --- | --- |
  | as it stands, no table | 18.9% | 18.2% | 23.9% | 41.3% | 1.54 |
  | degree 2, no table | 17.7% | 16.9% | 20.0% | 24.6% | 1.25 |
  | as it stands, its table | 10.4% | 9.8% | 13.4% | 19.9% | 1.17 |
  | degree 2, its table | 9.7% | 8.4% | 10.9% | 15.5% | 1.03 |
  | degree 2 and the skin's share T^2 / (T^2 + 64), its table | 9.7% | 8.2% | 10.3% | 13.6% | 1.02 |
  | degree 2 and the whole skin term, its table | 19.5% | 13.9% | 13.7% | 16.0% | 1.04 |

  The 1.17 is the image's 1.15 to 1.46. The interior at 0.4 /m goes from 19.7 to
  14.8% off. The whole skin term is the best without a table at 0.4 /m, 18.5%,
  and the worst at 0.05, 27.8%; a share the equations choose themselves, the term
  as an eleventh unknown, comes out on one sphere 0.9, 0.6, 0.05 and 0 at 7.2, 3.6,
  1.8 and 0.9 transport mean free paths of radius. With 512 points in a sphere where the
  above has 2048 the table's row is 9.8, 8.5, 10.9 and 15.5%. Sweeps from nothing
  converge as now, within 1% after 32.

  Ported on 2026-11-22 for the sun's light, without the skin term, the table
  fitted again (above). Noise off, six views of the default cloud, the image's
  fluence part against the true fluence shown the same way: at 0.4 /m the
  difference goes from 12.6 to 10.9% in the mean (9.1, 11.1, 11.9, 15.8, 14.3 and
  13.3% to 8.8, 11.9, 11.7, 13.2, 10.1 and 9.9%) and the shadowed bins from 1.15
  to 1.46 times the true light to 1.03 to 1.16. The lit bins, 0.99 to 1.04 before,
  are 0.93 to 1.00: four views show the lit side 5 to 7% too dark. Offline at 0.4
  /m the table leaves the interior at 0.96 of the traced light where the
  first-order solve's left 0.99, and the bright surface layer at 0.89 either way:
  the second-order solve has the interior right by itself, 1.01, and the table
  takes 4% off it for the dark layer's sake, as its inputs do not tell the two
  apart. The skin's share T^2 / (T^2 + 64) lifts the bright layer to 0.92 and
  leaves the interior at 0.96, so it would not mend this. At 0.1 /m nothing moves,
  4.8 to 4.9% in the mean. The cost is under What it costs: on this cloud without
  its noise 2.2 for 2.0 ms at 0.4 /m and 2.4 for 2.2 at 0.1 /m, what a mock had
  said before the port, the first-order shaders with a second order's reads and
  products added and scaled to nothing. The sky's light at the second order has
  not been tried.
- **Generation time.** A seed takes 15 s in a Debug build and 2.8 s in ReleaseFast, on
  the CPU.

### Why the marched sun is slow through sphere density

At `presets/procedural-cloud.zon` (sun's zenith cosine 0.13, 0.2 /m, 1920x1080, seed 42's 123
spheres, `eroded`), the march alone: 76.9 ms with the density from the spheres against 14.8 ms from
the voxels, with the sun's depths marched; 5.2 ms against 3.7 ms with them from the map. Sphere
lighting is 0.9 ms either way (480x270 difference of builds).

- The view's march is not the cost: sphere density for the view with the voxels' sun march takes
  11.7 ms.
- Nor is the number of reads: a view step's two sun marches read the density 61 times through the
  spheres and 81 times through the voxels (24 walk cells).
- A read is: a voxel read is one filtered fetch; a sphere read loads its cell, then walks the
  cell's list twice, 8.6 list entries a read (4.4 spheres a list), each an index and two rows of
  the spheres' buffer, then one or two erosion fetches (0.95 a read). 41 of the 61 reads are within
  a sphere's band, where the march goes a step at a time; 18 are clear of every band and 2 are held
  deep in a sphere, which cover the long ways.
- Walking the list once (a holder settles the point as it is met; the same result for an eroded
  cloud): 60.3 ms. Without the erosion's fetches: 72.5 ms. Both, and no band row: 50.4 ms, so the
  list's walk itself is most of a read.
- The sun's depth map is rebuilt only when the sun or a cloud changes, so a still frame pays
  nothing for it.

### Two bodies with air between them

`cloud_gap` (ProceduralCloud.Cluster) parts a seed's cluster: the spheres across the middle go, each
side keeps its largest body, and the two slide until the least air between them is the gap. Seed 42
keeps 68 of 123 spheres. No billows, 0.2 /m, 960 x 540 from the side at 1,500 m, the sphere graph at
64 spp against the reference at 2,048; gaps of 5, 10, 20, 40, 100 and 400 m under five suns.

How a body's mean light changes from its own at 400 m is the other body's doing. The reference's
change and the sphere graph's, at the 5 m gap:

| Sun | left body | right body |
|---|---|---|
| A, behind the cloud, zenith cosine 0.44 | +5.3% / +5.1% | -2.0% / -2.0% |
| B, along the gap's axis, 0.44 | +5.7% / +5.8% | -9.9% / -12.4% |
| C, behind the cloud, 0.13 | +9.8% / +12.2% | +1.6% / +1.6% |
| D, along the gap's axis, 0.13 | +6.1% / +5.8% | -16.6% / -17.2% |
| E, behind the camera, 0.44 | +5.9% / +6.4% | +4.8% / +4.6% |

The two agree within 2.5 points at every gap, and nothing sets in below the blend's reach: 5 m reads
as 40 m does. `graph_blend` across or holding changes a body's error by 0.1 points. With billows, sun
D, 100 m: left -7.5% / -7.0%, right -17.6% / -16.3%.

The error that does not depend on the gap is larger. The unparted cloud in this view: sun A +8.6%
(13.6% absolute), B -0.5% (11.7%), C +26.7% (32.4%), D +1.8% (11.6%), E -2.3% (10.7%). With the sun
behind the cloud the excess is a rim along the silhouette; billows halve it (A +3.9%, C +12.3%).
With the sun from the side the sunlit faces are too dark and the shaded ones too bright.
