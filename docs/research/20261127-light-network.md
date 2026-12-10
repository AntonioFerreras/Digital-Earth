# A network for the clouds' light

Asked: MRPNN served the sun well and the sky badly on the VDB clouds, and reading the
density symmetrically about the point never held on dense or large clouds. Try it
again on the spheres' clouds with their billows, since the sphere light's cost grows
with the spheres; keep the sun's rays' depths; then see what the cloud's own making
could hand a network. `presets/sky-clouds.zon`, 1920x1080, against the path traced
reference; branch `cloud-network`.

## What was built

- **Samples from the bench itself.** `earth render --out-samples`
  (shaders/modes/cloud_network.slang) draws points of a frame's clouds where a view
  from the camera first scatters in the rescaled medium, which is how the sphere
  light's march weighs its light, half of them moved to one of the eight nodes about
  them that the bricks hold their light at. From each it traces paths as the
  reference's, a direction drawn evenly and every scatter with the phase's reduced
  peak: the sun's fluence past its first scatter, the sky's fluence in each colour,
  and what the sphere light holds there. A scene of 8,192 points and 2,048 paths
  takes 6 s. At 1,024 paths the sun's fluence at a point is known to 24% at the
  median, a shaded point's worse; the sky's paths all end in the sky and are far
  quieter.
- **The network.** One of three layers of 64, 12,538 weights, from 59 inputs to the
  log of the sun's whole fluence and of the sky's in each colour over the bare sky's
  (python/clouds/light_network/train.py). The loss is the squared error over the
  network's own value squared, whose minimum is the paths' mean whatever their
  noise.
- **In the bench** (`light = .light_network` in the config, the panel's cloud light) it
  writes the bricks' nodes in place of the sphere light: no cell is made or solved,
  and the view's march is the sphere light's own. Nothing is drawn per pixel, so it
  adds no noise.

## What it reads

Every read is in transport mean free paths, so a cloud twice the size at half the
extinction reads the same. A point's own: the transport depths towards the sun and on
past the point, from the sun's rays as the sphere light's table takes them; the
density; the sun's direction; its cascade's voxel. Then, along the 26 directions
towards a cube's neighbours:

- the transport depth to the cascades' end, and
- the sun's light that arrives from there after one scatter in the rescaled medium.

The first fits, on 40 scenes and scored at the points of 8 others, every read by a
walk from the point in a frame turned to the sun; absolute error over the truth's
sum, with what the paths' noise alone leaves at 0.07:

| reads beside the point's own | inputs | sun | sky |
| --- | --- | --- | --- |
| the sphere light, for scale | | 0.254 | 0.130 |
| none | 5 | 0.253 | 0.208 |
| the spheres': how far outside the nearest, its radius and direction, its cloud | 22 | 0.220 | 0.101 |
| depths along 14 directions | 19 | 0.165 | 0.072 |
| depths along 26 | 31 | 0.154 | 0.061 |
| those and the spheres' | 48 | 0.154 | 0.061 |
| the density at 26 directions by 6 radii, MRPNN's symmetric stencil | 161 | 0.147 | 0.095 |
| that stencil with the sun's depth at 14 by 6 of its points | 245 | 0.126 | 0.077 |
| depths along 26 and the sun's once scattered light along 14 | 45 | 0.131 | |

- The depths along 26 directions serve the sky better than the stencil's 156 taps do,
  at a fifth of the inputs, and the sun as well.
- What the sun gains from the stencil's sun depths, a ray's once scattered light
  gives in one number a direction.
- What the spheres tell adds nothing once the depths are read. Fitted again with all
  663 scenes beside the ways' reads and beside the walks', it moves the sun from 0.173
  to 0.177 and from 0.145 to 0.149, the sky from 0.074 to 0.071 and 0.063 to 0.062.

## Depths along a direction are the sun's rays again

A direction's depth at every node is what `sun: rays` makes for the sun. The ways
(shaders/modes/cloud_ways.slang) are that pass for the 26 directions with rays a
brick apart, 16 to a brick and way, each carrying the once scattered sun with its
depth: a ray from the far end of the cascades adds what of the sun's beam each
stretch scatters, by the bricks' sun depths, and fades what came from behind it. The
directions are the bench frame's own axes and diagonals, with the sun's direction an
input, so that a symmetry of the grid makes every sample eight.

Against a walk from the point the ways are coarse: their depths correlate 0.97 in the
second cascade and 0.92 in the fourth, their once scattered sun 0.87 and 0.69 at
0.1 /m and 0.77 and 0.56 at 0.2 /m. A brick of the second cascade is 0.9 transport
mean free paths at 0.1 /m and 1.8 at 0.2 /m, and the light a view sees lies within
about one of the surface. The loss is across the rays and not along them: with the
sun's beam walked to each stretch's own point and taken four times a stretch for
twice, the once scattered sun's correlation at 0.2 /m moves from 0.71 to 0.78 and the
depths' not at all. `light_network_reads = .walks` reads the same inputs by a
walk from every node along every direction, every quarter of a transport mean free
path of it lit by the sun's depths at its own middle: exact, and a frame takes
seconds.

## What the nodes can hold

`light_network_reads = .paths` lights the nodes by paths traced from them, what the
network is fitted to, and the view's march reads them as it reads any light: the
least error a light held at the bricks' nodes leaves. 64 frames of 16 paths a node:

| | 0.1 /m | 0.2 /m |
| --- | --- | --- |
| the sphere light | 9.0 | 10.0 |
| paths at the nodes | 4.9 | 4.7 |

Half the sphere light's error is its light, and the rest the march's own.

## Scenes matter more than reads

The preset looks 14 degrees off a sun 7 degrees up: every cloud it sees is seen from
its shaded side. Scenes with a camera and a sun drawn apart rarely are, and a
network fitted to 45 of them came out a fifth too dark at the preset's points
(log2 -0.38) though unbiased at their own. With 663 scenes, half of them looking
within 40 degrees of the sun's bearing and half with a sun under 17 degrees, it is
-0.10 and -0.02 there. 8,192 points a scene serve as well as 32,768: a scene is one
sun, one sky and one extinction, and the fit was short of those. Past about 300
scenes nothing moves: not more scenes, 60,000 steps for 14,000, a width of 128 for
64, nor a decay of the weights. A width of 32 loses a point of the sun's 17.

## Results

Of 255, mean over 8 pixel blocks on cloud, against 256 samples of the reference;
the approximation 32 samples, 8 with the walks:

| | sphere light | network, ways | network, walks | paths at the nodes |
| --- | --- | --- | --- | --- |
| 0.1 /m | 9.0 | 7.6 | 6.8 | 4.9 |
| the preset, 0.2 /m | 10.0 | 7.6 | 6.9 | 4.7 |
| sun alone | 12.3 | 8.5 | 7.9 | |
| sky alone | 6.2 | 3.6 | 3.1 | |
| no billows | 7.4 | 7.4 | 6.9 | |

A network 32 wide on the ways: 8.2, 7.9, 8.9, 3.9, 8.1.

At the samples' points, absolute error over the truth's sum, the sun's then the
sky's; the paths' noise leaves 0.05 of the sun's:

| | sphere light | network, ways | network, walks |
| --- | --- | --- | --- |
| 6 scenes held out | 0.243, 0.179 | 0.171, 0.063 | 0.148, 0.057 |
| the preset at 0.1 /m | 0.218, 0.119 | 0.182, 0.050 | 0.161, 0.041 |
| the preset at 0.2 /m | 0.298, 0.119 | 0.207, 0.056 | 0.179, 0.044 |

The sphere light's patches a sphere wide, lit or dark against their neighbours, are
gone: the network's error is smooth, a cloud's whole shaded body a little bright or
dark (screenshots/light-network/sheet_final_ways.png). With the sun alone the
darkest tenth of the blocks still reads 1.2 to 1.35 times the reference.

Under a sun moved half a degree a step, five steps, patches of 24 pixels at 0.1 /m:
the reference changes 1.17 of 255 a step, the sphere light 0.91, the network 0.79;
0.9% of the patches jump by more than 12 in each, and the network's changes follow
the reference's, correlation 0.91, the sphere light's 0.89.

## Cost

1920x1080, the preset, 56,160 bricks, GPU ms a frame:

| | sphere light, 0.1 /m | 0.2 /m | network, ways, either |
| --- | --- | --- | --- |
| cells, 12 kernels | 10.5 | 14.5 | |
| sweeps, far light, cut sweeps | 9.6 | 12.2 | |
| sun: mark, rays, planes | 1.8 | 1.8 | 1.8 |
| ways: mark, rays, planes | | | 0.6, 1.2, 6.4 |
| light: bricks, or network: bricks | 0.4 | 0.4 | 4.7 |
| the light in all | 22.1 | 28.9 | 14.7 |

The sphere light's cost follows the spheres and their optical size, the network's the
bricks that hold cloud and nothing else. `ways: planes` is the largest part: per
brick, way and ray a walk from the brick's plane to the next brick the ray wrote at,
23 million of them. Of `network: bricks` the network is the lesser part: 32 wide
it is 3.4 ms, so reading the 26 ways at 1.5 million nodes is about 3.

## Only what the view reads

Both the ways and the network cost by the bricks that hold cloud, and close to a large
cloud the first cascade fills with them: 3 km on along the preset's view, 176,521
bricks for its 56,801. Two cuts, far clouds growing all 128 of their spheres as they
now do by default, GPU ms a frame of the light in all:

| | the preset's view | 3 km on |
| --- | --- | --- |
| every brick, each its 27 nodes | 15.1 | 66.7 |
| the bricks whose ball reaches the view's frustum | 9.9 | 21.5 |
| and a node shared by bricks lit once | 8.0 | 18.7 |
| the sphere light | 34.0 | 34.4 |

- **The frustum.** A brick the view's march cannot reach takes no ray of the ways and
  no light; the image is the same to 1 of 255.
- **Shared nodes.** A node on a brick's face is its neighbour's too, 27 a brick for
  about 8 of their own. The lit bricks list the nodes each lights, the network runs
  over that list, and the others copy: `network: nodes` 1.0 ms and 1.3 ms for 5.0
  and 13.5. Two bricks read a node they share a little apart, each by its own
  rays, which showed as seams along the bricks' faces in a cloud's shade; lit once
  they are gone, and the error at 0.1 /m is 7.8 for 7.7.
- **What is left** is `ways: planes`, 3.6 ms and 11.2 ms.
- **Not cut: bricks too deep to see.** The march runs to 6.9 transport depths of the
  view, 490 m of cloud at 0.1 /m, which few clouds are deeper than.

## Rays through the bricks' corners

What was left was `ways: planes`, which a ray a brick from a node needs and a ray
through it does not. The ways' offsets take a brick's corner to the next, so the
lines along them through the corners are a lattice of their own, 257 a side for the
228 before. Now a ray down every such line that a lit brick's corner lies on writes
what it holds at each corner it meets, where the brick that lights the corner keeps
it; the network runs at the corners alone, and a brick's other nodes take the mean of
its corners between them. The planes, the bricks' sixteen rays a way and the walk
to them are gone, and the ways' pools are 230 MB for 870.

- **Two nodes an axis for three.** With the light at a brick's corners alone and the
  rest between them, the lattice's reads as they were: 7.8 for 7.8 at 0.1 /m, 8.0
  for 7.8 at 0.2 /m.
- **The reads are the walks' again.** At a corner the depths are a walk's own and the
  once scattered sun correlates 0.81 with it for the 0.56 to 0.87 of the lattice. The
  network fitted to walks, unfitted to these, serves them better than the one fitted
  to the lattice: 7.1 at 0.1 /m and 7.6 at 0.2 /m, for 8.6 and 8.8, and for the 7.8
  and 7.8 of the lattice with its own network. It is the one built in now.
- **Cost**, with another program on the GPU throughout, each pair taken back to back
  and about 1.7 times a free GPU's: the light in all 6.9 ms for 14.7 at the preset's
  view, 8.9 for 31.4 at 3 km on; `ways: rays` 2.4 and 2.3, `network: nodes` 0.6,
  `network: share` 0.2.
- **Not done.** No network is fitted to these reads: the samples' points still fall
  on three nodes an axis, an eighth of them corners, and between corners their reads
  are the corners' mean.

## The view's march

The march runs until the rescaled medium has let 0.001 through, 39 optical depths:
390 m of cloud at 0.1 /m. Its step was half a voxel over `view_steps` whatever the
depth, 5 m in the first cascade, the depth's lengthening of a step capped by it: a
pixel of a cloud that fills the first cascade took 76 steps, the last 44 of them for
a twentieth of the light. With `view_steps_lengthen` the half voxel lengthens with
the depth marched as the allowed depth of a step does. Steps a pixel on cloud, the
converged error at 0.1 /m, one sample against 64 of its own on the close cloud, of
255, and the march's GPU ms:

| | steps, close cloud | steps, preset | error | one sample | march, close cloud | preset |
| --- | --- | --- | --- | --- | --- | --- |
| as it was, `view_steps` 0.4 | 76 | 37 | 7.1 | 0.22 | 8.3 | 3.8 |
| lengthened, 0.4 | 33 | 24 | 7.1 | 0.51 | 3.5 | 3.0 |
| lengthened, 0.25 | 25 | 17 | 7.1 | 0.81 | 3.0 | 3.0 |
| lengthened, 0.15 | 20 | 12 | 7.2 | 1.35 | 2.2 | |

- 0.25 is the default now and the preset's. Below it the steps fall little: a step
  ends where its brick does, and 390 m crosses some twenty bricks of the first
  cascade.
- **Steps that span bricks, tried and left out.** A step ending where its length does,
  read in whichever brick its point falls: 16 steps a pixel of the close cloud for 25
  at `view_steps` 0.25, the error and one sample's noise as they were (7.1, 0.93 for
  0.81), and the march 3.1 to 4.0 ms for 2.8 in three forms of the loop. With a step
  held to its brick the rays of a group of pixels cross each brick's end in the same
  turn of the loop; with phases a pixel apart and steps that span, each crosses where
  its own point falls, and the group waits on every one. The same loop with steps
  held to their bricks is 5.1 ms for 4.35 with no lengthening.
- The walk towards the sun from each step takes its phase from the blue noise tile's
  second channel, moved from step to step by the golden ratio's fraction, in place of
  the hash: one sample's noise 0.21 for 0.22.

## The bricks' fill, measured and not sped up

`bricks: fill` is 6.6 ms at the preset's view and 14.8 ms 3 km on, far clouds at 128
spheres. A slot's 729 samples each test 4.5 to 7 spheres and read the billows 1.0 to
1.35 times; the billows are 65 to 80% of the time (5 and 10 ms), the spheres'
distances under 0.6 and 2.7 ms, the lists and the writes 1.2 and 1.9 ms.

- **What is filled for nothing.** Of the bricks filled, 29% and 35% come out all
  air, 8% and 22% all cloud. Of the samples, 37% and 16% lie outside every band, 3%
  are settled deep in a sphere, 30% and 41% read the billows to find air, 23% and
  36% to find cloud, and 6% and 3.5% fall in the voxel the surface fades over.
- **The band is wide.** It is a sphere's least to its most shift of the coarsest
  scale over its whole surface, and the finer scales' reach past both: wider than a
  brick for 87% and 97% of the samples that read billows, than four for 38% and 84%.
- **The scales read.** 55% of the reads stop at the coarsest scale, 28% at the
  second and 17% read all three; the coarsest is 62% of the scales read.
- **The coarsest scale between a brick's corners, tried and left out.** It is not
  smooth across a brick: it holds three octaves, the finest a quarter of its size,
  and creases. On the largest clouds, a brick a quarter of that finest octave, the
  distance between the corners' is more than a voxel from the sample's own for 24% of
  the samples, more than two for 10%.
- **A brick settled by 27 of its samples, tried and left out.** The samples every
  four voxels read as far as it takes to tell whether each lies more than 4.8 voxels
  to either side, half a voxel and 1.25 times the way from a cell's corner to its
  middle: all on one side, the brick is all air or all cloud. That settles 15% of
  the filled bricks at the preset's view and 43% 3 km on, with 1 and 23 samples of 41
  and 130 million told wrong, and the image is the same to 1 of 255. In the fill's
  own kernel it is slower, 11.8 ms for 6.6 and 22.5 for 14.6: while one group of 27
  threads reads, the other 700 of the brick's wait. In a kernel of its own, a group
  to a brick, it would cost about a fifth of the fill again and save 0.87 of what it
  settles: a sixth less close to a large cloud and a little more at the preset's
  view. With the samples' bounds alone, no scale read past where a sample's own
  density is settled, 8 to 20% of the billows' reads are saved.
- **The 27 samples in a kernel of their own, measured and not kept.** A group of 32
  threads to a brick, before the fill, which then skips what it settled. It settles
  what the count said, 8,261 of 56,310 bricks at the preset's view and 76,505 of
  178,703 3 km on, nearly all of the latter in the first cascade, and the image is the
  same. The bricks it settles are the fill's cheap ones, far from the surface, their
  samples stopping at the coarsest scale: with 43% of the bricks gone the fill is a
  fifth shorter, 11.9 ms for 14.9, and the settling costs 2.2 ms, so 5% less in all
  3 km on; at the preset's view 8.2 ms for 6.8. For the first cascade's bricks alone
  it is 13.1 ms for 15.0 3 km on, an eighth less, and the preset's view as it was.
  The patch is cache/light_network/settle_pass.patch.
- **One reading of a scale where it is decisive, tried and left out.** A scale is
  read twice, under the point and where a plane of the scale's slope comes nearest.
  Taking the point as settled after the first reading where that plane lies more than
  K times the scales' reach left from it, and filling every sample both ways:

  | K | readings saved, preset's view, 3 km on | samples told otherwise, of 41 and 130 million | of them from air to cloud or back |
  | --- | --- | --- | --- |
  | 1 | 26%, 28% | 40,484, 79,637 | 494, 8,139 |
  | 1.25 | 20%, 22% | 1,938, 3,293 | 23, 401 |
  | 1.5 | 14%, 17% | 330, 683 | 2, 20 |
  | 2 | 7%, 10% | 21, 121 | 0, 0 |
  | 3 | 2%, 4% | 0, 15 | 0, 0 |

  The fill's time moves far less than its readings: with K 1.5 none at the preset's
  view and 6% less 3 km on, with K 2 none and 2.5%, medians of eight runs each beside
  the fill as it is, another program on the GPU throughout. A thread that stops
  after one reading waits on those of its group that read twice.
- **The kernel's loops, tried and left as they are.** A sample's loop over the
  spheres holds the loop over a sphere's scales, so a thread waits on whichever of
  its group reads more. With one loop, a turn of it one scale of one sphere for every
  thread still reading, the voxels are the same and the fill 9% slower 3 km on and
  some 14% at the preset's view.
- **Not the tables' fetches.** With no fetch, a value made of the place read in its
  stead, the fill is as long: 13.8 to 14.4 ms 3 km on for 14.6. The time is the
  arithmetic of the billows and of the distance about them, by how much of it is
  done.
- **Fewer billows out of view.** `off_screen_billows`: a brick whose ball does not
  reach the camera's frustum is filled with the clouds' first scales of billows
  alone, none with 0. No ray from the camera crosses it, so what the view shows of
  the cloud itself is unchanged; its shadows and light are what change. 0.1 /m, the
  fill's GPU ms, the error against the full detail's reference at the preset's view,
  and the image's change from full detail, mean over every pixel and most, of 255:

  | scales out of view | fill, preset's view | fill, 3 km on | error | change, preset's view | 3 km on |
  | --- | --- | --- | --- | --- | --- |
  | 3, all | 7.0 | 15.3 | 7.1 | | |
  | 2 | 6.4 | 13.9 | 7.1 | 0.05, 5 | 0.08, 3 |
  | 1 | 5.9 | 12.9 | 7.2 | 0.10, 7 | 0.19, 8 |
  | 0 | 4.8 | 10.2 | 7.3 | 0.21, 11 | 0.40, 19 |

  With none out of view the plain spheres shade more: a cloud's top under one out of
  view comes out up to 19 of 255 darker (screenshots/light-network/off_screen_billows.png).
  A brick that comes into view as the camera turns takes its billows back at once,
  and the light about it moves by as much.
  1 is the default.
- **Left.** The bricks the view does not see, some 40% and 70% of them, are filled
  as finely as those it does, though the light reads little but their means.

## The spheres' growth

`spheres: grow` is a group of 96 threads to a cloud, a draw tried a turn, each step
drawing until its spheres grow or TRIES_MAX, 20,000, draws are spent. A flat cloud
whose towers lie buried in its rows finds no room for its towers' last lobes and spends
them all: 18.8 ms of a frame while it is in the sky's square, for 1.2 ms without it, the
whole frame waiting on its one group.

Over 40 skies, 22,534 clouds and 2,112,237 spheres: 223 draws a cloud; the longest run
of failed draws before one grew 9, 10,511, 20 and 42 in the four steps; 3 steps never
done; 39 spheres grew after more than 500 failed draws in a row, 25 after more than
1,000.

- **Several draws a turn, tried and left out.** The leader draws the next few, all are
  tried at once against the cloud as it is, the first that passes kept and its random
  state restored, so that every cloud is the same, as a hash of every sphere over the
  40 skies shows. In the 96 threads, nothing: the time is the probes' arithmetic. With
  96 threads a draw, 4 draws a turn take the buried cloud from 19.8 ms to 11.7, and 8
  or 10 make every other sky 2 to 3 times slower: the leader's draws are left.
- **Lobes only on the towers' spheres with some top bare, tried and left out.** It
  changes 2,941 of the clouds and leaves a run of 12,673 and 2 steps never done: a lobe
  must have two fifths of itself out, which a bare top seldom leaves room for.
- **A step stops after 500 failed draws in a row**, `growth_capped`, the default. 41 of
  the 2,112,237 spheres do not grow, and their clouds' later spheres are drawn otherwise;
  the buried cloud's growth is 1.3 to 1.9 ms for 19.6 to 20.1, other skies' as they were.
- Two faults of the growth on the way, mended with every sphere as it was: a tower
  counted the spheres a full cloud no longer had room for, and the leader, on to the
  next step, could set whether to draw again before every thread had read it.

## Soft sun shadows, tried and removed

A setting, since removed, blurred the sun depths the view's march reads as a disc of
`shadow_disc_degrees` in angular radius blurs a shadow, by default the sun's own
(0.27°), which the panel's slider widens: over a radius of the distance to where the shadow
forms times the disc's radius. `plane_sun_depths` stores per ray, beside its depth,
the mean distance from the brick's sun plane of the first ln 2 / share of that depth,
where the beam the shadow dims is half gone, so thick cloud farther on does not
stretch it. It then averages the brick's 16 x 16 rays down to one, as the light they
let through (a tile of `brick_sun_levels`), filling a texel that holds no ray read
from the level after it, and keeps per brick the shadow distance weighted by how dark
each ray is (`brick_shadow_distance`). A march step reads the level whose texels are
as wide as the blur, blending two. The original depths are untouched, so the light
network and the other readers see what they saw.

The effect is all but invisible. The rays lie a voxel apart, so the depths are already
blurred over a voxel, 4 m in the first cascade and twice that in each after; the
disc's blur passes that only where the shadow forms more than 860 m away in the first
cascade, and twice as far in each after. At a sunset with clouds shadowing clouds
(cos zenith 0.05), 0.04% of pixels change by more than 3 of 255. A cone 30 times the
disc softens the shadows clouds cast on each other visibly, with no seams, which
shows the levels read right.

Cost at that sunset, the fastest of six runs each: off, the same as before (sun
planes 0.89 vs 0.86 ms, march 2.53 vs 2.53 ms); on, sun planes 1.13 ms and march
2.79 ms. Laps on this GPU vary up to twice from run to run, so only the fastest runs
are compared.

## Shadows lost at a grazing sun

With the sun two degrees up, a cloud's shadow on another came and went as the camera
turned. The light network's sun depths come from the sun's rays, which are walked in
from the far face of the last cascade, kilometres above the clouds at such a sun. The
walk skips the air above the cascade's rows of cloud and lands on the top face of the
highest row; it then moves its point past that face along the ray, by a few units in
the last place of the walk's coordinates. Along a ray two degrees from level that
moves the point down by less than its height is rounded by (at about 5e4 units), so
the point stayed on the face, counted as above the rows again, and the walk skipped
the whole cascade. Where the cascades lie over the view, turning the camera moved the
shadowing cloud, 15 km towards the sun, from the cascade before into the last one.
The walk now also moves its point past the face along each axis it heads along, by
as many units in the last place of the point's own coordinates. Afterwards the sun
rays and a walk from the shadowed point agree to within 0.1 of the beam on all but
0.5% of the clouds' pixels in both views, and the sky preset is unchanged.

That move was still too small where the cascade's corner lies farther from the bench
origin than the point: the brick's row is found from the point less the corner, and
the subtraction rounds at the corner's size. With the sun 1.7 degrees up and the view
turned from it, the last cascade's corner lies some 130 km off, the walk again took
the row's top face for air above the rows, and the sun rays lost every cloud of that
cascade: whole clouds lit that the reference shades (grazing_rows_fix.png, before,
after, reference). A brute march of 40 m steps over the same stretch agreed with the
walk from the point and not with the walk from the sun's end. The point is now moved
by units in the last place of the largest a corner of any cascade may lie at. The
two walks then differ only by their sampling, and the march and the sun rays cost
the same within the laps' noise. The clouds' shadows on the air, walked the same
way, darken too, and the reference's with them.

## Dark patches where a corner falls short of the beam

The light network's corners hold the sun's light less the beam there, and the view's
march adds its own beam per point. Where the network's light at a lit corner comes
out below the beam, by its own error, the difference is negative, and a shadowed
point between that corner and others takes it: its beam is none, the sum below
none, and clamped there it is black. Which corners are lit and which points are
shadowed within a brick moves with the sun, so the patches came and went with its
angle (dark_splotch_fix.png, before, after, reference). Exact walks for the corner's
sun depths, for the depth past it, or for every direction left them; path-traced
corners, which hold the truth less the beam, darkened the same place only mildly.
The corners now hold the scattered light no less than none.

## A sky that reaches the last cascade

A sky of 32 tiles of 3 km a side ends inside the fifth cascade's box, so the network
never lit a cloud of the last two cascades, and of its training points 0.5% lie in
the sixth and none in the seventh (`view = .cascades` colours the clouds by the
cascade the view reads them from). `sky_side` now goes to 96, the sphere pool holds
96 by 96 clouds, and `presets/dark-splotch.zon` uses all of it.

Growing a far cloud's 16 largest spheres in place of its 128 would have paid for
it, but it moves the silhouette, at 64 already: 6% of a telephoto view's pixels
change by more than 32 of 255 (far_spheres_128_64_32_16_telephoto.png). The spheres'
own passes were made faster instead, each growing the very same clouds, hashed
sphere by sphere and band by band over three presets. GPU ms, the fastest of five
runs: the GPU drives the display, which stretches a lap up to four times.

| | 32 a side, before | after | 96 a side, before | after |
| --- | --- | --- | --- | --- |
| `spheres: grow` | 1.26 | 0.59 | 3.88 | 1.49 |
| `spheres: bands` | 0.51 | 0.29 | 2.89 | 1.83 |

- **Grow.** A draw's 96 probes each tested every sphere so far, 63 of them on
  average, and doubling that loop doubled most of the pass. A point of the tried
  sphere's surface lies only in a sphere that overlaps it, so the group first lists
  those and the probes test them alone. The barriers and the probes' atomic count
  cost little. 1.15 million draws a frame at 96 a side, 1,119 in the longest cloud.
- **Bands.** A thread walked a sphere's 32 probes, four table reads each, and the time
  was the reads' wait, not the texture units: it fell in proportion to the probes.
  A group to a sphere and a thread to a probe has neighbouring threads read
  neighbouring points of the tables.

With these, 96 a side adds about 4.6 ms to 32 a side's frame, `bricks: fill` 2 ms of it.

## Cubes where the pool of bricks runs out

Beside a cloud of the largest size (`presets/cubey-bug.zon`) the view showed lit
cubes of a brick's size inside the cloud's shade (cubey_pool_full.png, above). The
frame wanted 357,302 bricks and the pool held 262,144, and which bricks went without
is the order the spheres happened to claim them in. A brick wholly inside a sphere
and without a slot is cloud but has no light and no sun depth past its sun plane,
so it shows sunlit; one on a surface and without a slot is air, and lets the sun in
behind it.

The first cascade alone claimed 271,703 surface bricks and 23,008 whole ones: a
billow band some bricks deep makes a large cloud's surface a thick shell of 32 m
bricks. The sky's extent hardly enters, 332,167 bricks at 16 tiles a side. The pool
now holds 524,288 bricks, 2.8 KB each across voxels, light, sun depths and the
network's corners, so 745 MB more, which leaves this view 47% to spare (below).
A camera nearer a larger cloud can still fill it.

In the same view `bricks: fill` takes 26 ms at best, against 5 ms over the sky
preset, and the billows are most of it. Of the 334,000 bricks it fills, 307,000 are
in view and read every scale of billows; their samples read a sphere's billows 1.3
times on average, 322 million reads a frame, and 3% are settled with none. Cutting
the kernel short at each stage, the fastest of nine runs each:

| the kernel up to | ms |
| --- | --- |
| listing the spheres that reach each brick | 3.2 |
| and each sample's deepest sphere | 4.2 |
| and the near spheres' undisplaced surfaces | 6.1 |
| and their billows, all but the voxels' write | 25.0 |
| the whole | 25.9 |

So the billows take about 19 ms, three quarters, and writing the voxels about 1 ms.

## Growing a cloud's spheres a round at a time

Tried and removed. A cloud grows one draw after another: its group's first thread draws a sphere on a
parent, the group's 96 threads each test a point of its surface against the spheres
that overlap it, and it is kept where enough of it sticks out; the next draw sees
it. The rounds drew a round at once instead, a thread to each draw and
as many as the step still wants, each tested against the cluster as the round found
it and then against the round's draws before it that stuck out; the first thread
keeps them in the round's order, counting draws and failures as the serial growth
does. Each draw has a random stream of its own, so the clouds differ draw by draw
from the serial ones but are grown by the same rules (growth_levels_ab_*.png, A the
serial growth and B the rounds).

It is ten times slower. `spheres: grow` in ms, the fastest of five runs at 960 by 540:

| preset | serial | rounds |
| --- | --- | --- |
| sky-clouds | 0.59 | 6.38 |
| dark-splotch | 5.65 | 43.6 |
| cubey-bug | 1.53 | 22.5 |

The serial growth already spreads a draw's probes over the group's threads, every
lane busy; a round gives a thread a whole draw, its 96 probes one after another, and
the rounds late in a step have a few draws for 96 threads. The probes are as many
either way, so the rounds only waste lanes: what would make growth cheaper is fewer
or cheaper probes, not more draws at once.

## Exposure by caps in place of probes

Tried and removed. Each sphere that overlaps a tried one holds a cap of its surface, its share
(1 - cos θ) / 2 where cos θ = (R² + d² - r²) / (2Rd), R the tried sphere's radius, r
the other's and d between their centres. One cap is exact; the union of several
that overlap one another has no short form. The caps kept a
sphere by the caps alone, two ways tried, over 173,908 draws of sky-clouds against
the probes' own verdicts:

| the caps' union taken as | draws judged otherwise | mean gap in the share exposed |
| --- | --- | --- |
| their sum | 15.8% | 0.128 |
| their product, each leaving its share of the others' | 8.1% | 0.046 |

Both hold more of the surface than the probes find, nearly every verdict that
differs a sphere the probes keep; 96 probes alone stray by 0.05 at the shares the
steps keep at. The product was the one tried further. It costs a cloud more draws, for a step keeps
drawing until it has its spheres: 237,229 to the probes' 173,908, most of them on
the towers, whose spheres overlap one another and so their caps on a lobe; the
longest cloud draws 1,914 times to the probes' 696. Growth is no faster for it:
`spheres: grow` in ms, the fastest of seven runs at 960 by 540,

| preset | probes | caps |
| --- | --- | --- |
| sky-clouds | 0.60 | 1.23 |
| dark-splotch | 2.01 | 1.88 |
| cubey-bug | 2.67 | 3.52 |

With few clouds the frame waits on its longest: sky-clouds' time follows its
longest cloud's draws. exposure_caps_ab_*.png set the two side by side, A the probes
and B the caps.

## What a cloud's sphere count costs the bricks

Every cloud grown with its first 16 to 128 spheres (`sky_far_spheres`, with
`sky_near_m` and `sky_far_m` at 0), `bricks: fill` in ms the fastest of five to
fourteen runs, and from a counting build the bricks, the spheres that reach a
brick, and the billow reads per sample:

| preset, spheres | 16 | 32 | 64 | 96 | 128 |
| --- | --- | --- | --- | --- | --- |
| sky-clouds, ms | 2.82 | 3.33 | 4.17 | 4.99 | 5.43 |
| bricks | 43,449 | 46,442 | 50,486 | 55,087 | 56,801 |
| spheres reaching a brick | 2.8 | 3.8 | 5.3 | 6.4 | 7.2 |
| billow reads a sample | 0.72 | 0.79 | 0.89 | 0.98 | 1.04 |
| dark-splotch, ms | 2.13 | 2.69 | 3.96 | 4.42 | 5.11 |
| spheres reaching a brick | 5.5 | 8.8 | 14.3 | 18.3 | 21.0 |
| cubey-bug, billow reads | 160M | 223M | 253M | 287M | 322M |

Eight times the spheres is about twice the fill: the small and tiny spheres add a
third more bricks of surface, and the overlap of more spheres at a sample brings a
third more billow reads to each, which is what the time follows. cubey-bug's times
stay too noisy to read; its billow reads double as the others' times do.

Not from buried spheres: a sphere is kept only where enough of it sticks out, and
few are buried after. Against the rest of its cloud, by 96 points of its surface,
942 of sky-clouds' 74,457 spheres lie wholly inside others and 4,298 show less than
a tenth; their billows are 0.3% of the reads, 0.4% at most at any count. What grows
is the reads past a sample's first, where more spheres come near it:

| | sky-clouds, 16 | 128 | cubey-bug, 16 | 128 |
| --- | --- | --- | --- | --- |
| samples | 31M | 41M | 165M | 243M |
| first reads | 18M | 24M | 128M | 197M |
| reads past the first | 5M | 18M | 32M | 125M |

Of the reads past the first, 88% and 86% bring no surface nearer, and 98% leave the
sample's density as it was: about two in five of all the reads change nothing. A
sphere is read wherever its surface, moved out by the most its band allows anywhere
on it, could come within the fade, and its billows seldom reach that far where the
sample is.

Buried spheres still cost the bricks, though growth makes few. Every cloud grown
with 64 spheres and given 64 more, each inside one of them about its centre, at
half its radius or at nine tenths, leaves the image as it was (0.01% and 0.08% of
pixels move by more than 8 of 255, none by 32) and the bricks as many, but
`bricks: fill` over sky-clouds, the fastest of seven runs, goes from 4.12 ms to 4.92
at half the radius and 6.13 at nine tenths; 64 more spheres grown take it to 5.43.
A buried sphere is listed and read wherever its radius and band reach the surface's
fade, the more so the nearer the surface it lies.

## The air around the clouds

The bench's sky is no longer spectral. `bake_air` (modes/cloud_bench_sky.slang) turns
the spectral atmosphere into linear Rec.709 once per sun or atmosphere: the sun's
irradiance above the air, the Rayleigh, Mie and ozone extinction at unit density, and
the multiple-scattering table, each channel's value the sunlit colour of the spectral
one over that of the sunlight alone, which is exact for thin air. Against the
spectral quarter-resolution background the RGB sky is within 1-2% in green and blue
and 5% darker in red (mean difference 1-2 of 255).

Every pixel now marches the air itself (clouds/air.slang's `AirMarch`, the earth
renderer's step placement, atmosphere/step_placement.slang, shared with it): once
along the whole view, split where the clouds lie, their steps' distances weighted by
how much of the view each covers. The air in front lights and dims the clouds, and the
air behind is the sky, of which the clouds let through what the rescaled medium does.
The reference composes its paths the same way at the first collision.

The clouds' shadows on the air come from a sun-aligned table per cascade
(`trace_shadow_lines`, modes/cloud_sun.slang): lines a brick apart along the sun's
direction, each holding the sun's beam through the rescaled medium at 16 places over
its stretch through the cascade's box within the clouds' heights. A cascade's lines are
walked only through its own box, from the next cascade's beam where they leave it, so
the cost does not grow with the sky. The air's step reads the finest cascade's table
for the beam, and the last cascade's, blurred over its 2 km lines, for the light of
many scatterings: a cheap stand-in for the clouds' cover dimming the sky's multiple
scattering. Sampling the lines at half a brick matches walking every voxel (mean
difference 0.15 of 255); a brick's mean density instead darkens the shadows (5 of 255).

Cost at the sky preset, fastest of four or five runs: the march 2.35 ms before (plus
0.77 ms of background bake whenever the camera moved), 2.91 ms with the sky per pixel,
3.0 ms with aerial perspective, 3.3 ms with the shadows, and the table 1.1 ms (1.3 ms
at a sunset). The earth renderer is unchanged and stays spectral.

## Not done

- The viewer was not opened: the panel's choice and a moving camera are unseen.
  The ways' rays are fixed in the bench frame and the cascades snap as before, so a
  camera's move should change nothing between snaps.
- Clouds cut in two, the config's `cloud_gap`, and the config's own clouds outside a
  sky were in no scene.
- The sky's light is fitted for the bench's own atmosphere, the sun's direction its
  only handle on it. A sky to order 3 in harmonics was tallied and reads 12% off the
  true sky's fluence, and by 24 parts of the sphere 5%, so a network for any sky
  wants the parts or finer.

## Next

1. **A network fitted to the corners' reads.** Samples drawn at corners, their reads
   the rays' own, in place of the network fitted to walks.
2. **From 6.8 to 4.9.** Neither scenes nor weights: a read the walks lack, of which
   the likeliest is the light scattered twice, the first read's own sum along each
   ray.

## Cumulus of a base and towers

`sky_shapes = .cumulus` grows each cloud of a sky as one of three classes, after a table
from the profile's designer (scene.zig's `Cumulus.classes`):

| | humilis | mediocris | congestus |
|---|---|---|---|
| depth | 100-700 m | 0.5-2 km | 2-6 km |
| width | 0.3-1.5 km | 0.5-2 km | 1-5 km |
| depth / width | < 1 | about 1 (0.8-1.25 here) | 1-3 |
| turrets | none, one dome | none, columns only | 3-10, over the upper half |
| turret width | | | 300-1500 m |
| protrusion / turret width | | | 1-2.5 (column and cap) |

- **Class:** a cloud's width falls as the sky's size power (Neggers et al.'s 1.7) over
  its drawn classes' widths, and the class is one of those whose widths hold it, each
  as likely. A sky draws from the first `Cumulus.classes_drawn` classes; it is 2,
  humilis and mediocris over 0.3 to 2 km, while congestus's turrets are reworked.
- **Congestus depth / width:** from 1, where a cumulus grows taller than wide (the
  visual definition of congestus, Holle's thunderstorm identification guide), up
  to 3. Hozumi, Harimaya and Magono (1982, JMSJ 60, 691) measured maritime cumulus
  cells spaced 0.27 times their depth plus 0.88 km apart, so cells 3-5 km deep sit
  1.7-2.2 km apart and the clouds in them are narrower still. Zuidema et al.'s
  (2004) MISR height-to-width of 0.3-0.7 is a mean over whole scenes, not single
  clouds, and does not bear on it. The floor was 1.5 and every congestus looked
  much taller than wide.
- **Unit:** the cloud's recipe unit makes it as wide as the recipe's rows, so base,
  body, billows and lobes keep a varied cloud's proportions.
- **Base:** the recipe's two rows over a footprint 1 to 1.6 times as long as wide,
  as deep as the recipe's (half as deep was tried; the bases came out too short).
- **Body:** the updrafts that made the base, one over each thermal of the
  footprint, each a succession of pulses: bubbles that rose from the base and left a
  column of spheres under them (below, "Updrafts as pulses and lobes"). A cloud with
  no turrets, humilis or mediocris, has its largest thermal's updraft reach its
  whole depth. Mediocris had 1-3 turrets 200-800 m wide sticking out 0.3-0.6 of
  their width; they read as caps that did not belong, and a mediocris is now its
  pulses alone.
- **Turrets:** columns standing on the highest sphere under their foot. The first
  stands over the middle.
  Turrets are narrower toward the dome's rim and stand upright: wind shear shapes
  the whole cloud, not its turrets alone, and is left for later. A
  turret's billows and lobes are scaled to its own width.
- **Lobes:** every sphere of the body and turrets grows lobes over its cap, the
  lobes grow lobes, and so on while spheres are left; the base grows none.
- **Blending:** the base's spheres blend as metaballs (`sky_smoothing`), and their
  edge is pushed in and out by wisps (`cumulus_wisp_depth_m`, below). Towers join as a plain union,
  and their billows lean out (`sky_billow_lean`).
- **Mixing radius** (the designer's rule): the body's half width through the base and
  body, a turret's own radius in it, blended over the narrower sphere's radius
  wherever two parts meet.

A cumulus grows up to 256 spheres; the recipe's clouds keep 128. Congestus up to 5 km
wide need tiles wider than 3 km: at 3 km they merged into walls and asked for 890,000
bricks of the pool's 524,288, so a cumulus sky has its own tile, `sky_cumulus_tile_m`,
6 km by default. Sky preset at 6 km tiles
(`screenshots/light-network/cumulus_ab.png`): about 71,000 bricks, grow 0.7 ms,
fill 5.6 to 14 ms over the four views (single frames), the varied shapes 4 to 6.

Density is the shape times the adiabatic droplets' extinction diluted by entrainment:
k (Γ dz)^(2/3) f0 / (1 + dz / 0.75 R), with dz the height above the base and R the radius
of the updraft the point belongs to (a base's half width, a tower's radius). Between a
base and a tower, the dilution length blends as the spheres do. Per cloud, f0, N and Γ
are drawn from the docstring's ranges. The march's extinction is the profile's maximum
for a 1 km updraft (where congestus starts), 0.185 /m, and the bricks store density as
a share of it. All of a cumulus's bricks have voxels, since density varies inside its
spheres.

What was tried on the way:
- **Tower radius capped at the base's half width, zero to two towers:** about 20% of
  clouds got a tower, rising about 180 m.
- **Absolute 250 to 750 m towers:** fat, not billowy, and they filled the tiles.
- **Metaball blend on tower spheres:** it melted the lobes.
- **A body of one sphere as wide as the cloud:** balloons, its lumps far smaller
  than it.
- **Turrets set on the dome's curve:** they floated over columns that stop short of
  it toward the rim.
- **Columns capped at 10 spheres:** tall bodies had a gap below their top sphere.

What still softens the towers is the profile's updraft radius, not the clouds' size.
Measured from the growth code's draws (sky defaults: sizes 0.5 to 4, power 1.7, 100 m
recipe unit), with size as Neggers, Jonker and Siebesma 2003 define it, the square root
of the projected area:
- **Size:** 250 / 444 / 1186 m at the 10th / 50th / 90th percentile (223 to 1782 m), and
  1100 m area-weighted. Neggers et al.'s LES puts the size that dominates cover and mass
  flux (the scale break, their Table 2) at 700 m for BOMEX, 1050 m for SCMS and 400 to
  1250 m over the ARM day, with the -1.7 power law over a decade below it.
- **Depth:** 194 / 401 / 1088 m. The WMO atlas gives humilis tens to hundreds of metres
  and mediocris a few hundred metres to about 2 km.
- **Updraft radius:** the clouds' equivalent radius is 141 / 250 / 669 m, which matches
  the profile's 250 to 500 m for small cumulus. The towers' own radius is only
  49 / 87 / 233 m.

So the clouds are the size of real fair-weather cumulus. The profile was handed a
tower's radius where it means the radius of the updraft feeding the cloud. With 87 m,
the dilution length is about 65 m, and 300 m up the extinction is about 0.015 /m. A
throwaway variant holding the radius at 250 m or more gave crisp, billowy towers close
to the varied clouds' (`screenshots/light-network/cumulus_close.png`: tower radius, held
at 250 m, varied). Fill is 5 to 6 ms, as for the varied shapes.

## Doubled bricks for cumulus

With the cumulus classes a camera beside a congestus wanted 906,699 bricks of the
pool's 524,288. The first cascade's bricks went from 32 m to 64 m (voxels 4 m to
8 m), the brick and pool counts as they were. The cascades double, so this drops the
finest one and adds a coarser one past the last: beyond the old first cascade every
point reads the voxels it did, and only clouds within the nearest few kilometres
read voxels twice as large. A voxel still spans 2.4 pixels at most where a cascade
hands the view on. Fastest of 5 runs:

| | bricks, 32 m | bricks, 64 m | fill, 32 m | fill, 64 m |
|---|---|---|---|---|
| sky preset view | 57,889 | 56,502 | 7.4 ms | 7.1 ms |
| from below | 92,031 | 90,644 | 11.4 ms | 10.6 ms |
| beside a congestus | 906,699 | 287,924 | 38.9 ms | 22.9 ms |

Doubling the pool instead would have cost about 1.5 GB more on the GPU.

## Wisps on the bases

A base's edge was a soft fade over 60 m with no strands. Wisps now push a cloud's
lower edge in and out as its bricks are filled, by noise after Nubis³ (Schneider,
"Nubis Cubed", SIGGRAPH 2023 Advances, slides 92-113), which erodes at every density
read instead: `cumulus_wisp_depth_m` (default 360; 0 is the plain edge),
`cumulus_wisp_height` (a share of the cloud's depth, default 1; first metres over the
base, default 500), `cumulus_wisp_falloff` (default 1) and
`cumulus_wisp_period_m` (500 to 2,000, default 1,000). A strength from 0 to 1 beside
the depth was merged into it: the two multiplied, and the depth alone sets how far
the bricks reach. Not yet looked at; the screenshots (`cumulus_wisps_edge.png`,
`cumulus_wisps_below.png`) show the erosion before it.

- **Noise:** a 128³ table that tiles (`src/assets/WispTable.zig`), of "Curly-Alligator"
  noise at two frequencies, 4 and 8 cells a period, as Nubis³'s table holds. Alligator
  noise is Houdini's (SideFX's HDK example `alligator.C`, described here and written
  anew): a jittered point a lattice cell raises a smooth bump a cell in radius, of a
  random height, and the noise is the tallest bump less the next tallest. Curly is
  three octaves of it turned inside out, read where two octaves of curl noise carry
  the place a quarter of a cell: holes where the tall bumps were, dragged into curled
  streaks. Inversion and carry were matched by eye to the slide's images of its
  table. Built on every core at start-up, about half a second.
- **Push:** the cumulus fill moves a cloud's edge out by the noise taken about its
  mean, `edge -= depth · share · noise`, before the edge's fade. The noise
  moves the edge out as much as in, so the cloud keeps its size and every slider
  scales the wisps smoothly. The low frequency lies outside the edge and the high
  within, as Nubis³ mixes its noise by its dimensional profile. The noise drifts with
  the clouds.
- **Height:** `share` is whole at a cloud's base and falls to none
  `cumulus_wisp_height` of the cloud's depth over it, as
  `(1 - h / height)^cumulus_wisp_falloff`, on bases and towers alike. The height was
  in metres until the bodies were made shallower (`cumulus_depth`): tops 700 m up
  then sat well inside 1,300 m of wisps and frayed.
- **Underside:** a real cumulus's underside is smooth, flat where the air condenses,
  and its flanks fray. The wisps fade by `1 - down^cumulus_wisp_underside_power`,
  `down` being how far the edge faces down: the nearest two spheres' downward share
  of their outward direction, blended as their surfaces are. Halving the depth instead
  thinned the flanks' wisps with the underside's. Power 1, the default, left the
  smoothest underside with the flanks still wispy; 2 to 8 came back toward no fade.
- **Reach:** the table, taken about its mean, spans −0.66 to +0.34, recorded as
  the GPU reads it (`BillowUniforms.wisps`), so the wisps push an edge out by at most
  0.34 · depth · share and in by 0.66. A sphere's bricks and lists reach out by that
  at the lowest its edge may lie (`wisped_band`), none above the wisps' height; the
  fill's culling and settled test allow it at the point itself. The stored band stays as the
  billows left it: it also holds a tower's coarsest billows and shapes the sphere
  light, and widening it there made the tops blocky and change with the depth
  (`presets/wisp=blocky-top.zon`).
- **Profile drop:** a cumulus's extinction grows from its base as `dz^(2/3)` and is
  none below it, which cut the base flat: the base's spheres hang 0.5 to 0.66 recipe
  units below it, and wisps pushed down past it held no density.
  `cumulus_profile_drop_m` (0 to 1,000, default 0, the flat base) starts the profile
  that far below the base. Its peak is unchanged, so the extinction's most still
  holds. The h^(2/3) rise is the adiabatic model's and is sharp in life too (optical
  depth 1 some 60-100 m up); a base looks ragged because each updraft condenses at
  its own height. So each base sphere draws its own start, up to
  `cumulus_base_spread_m` (0 to 500, default 0) either way, and the starts blend by
  a Gaussian of horizontal distance over `cumulus_base_blend` (0.25 to 4, default
  1) of each sphere's radius. A base has two rows of a few spheres, some 300 to
  500 m apart on a 1,250 m mediocris, so the starts vary on that scale. Below
  that scale the parcels about a point condense at levels spread too; the density
  is their mean extinction, each parcel's `max(dz - δ, 0)^(2/3)` (cloud or clear,
  so extinction, not water, averages), over a logistic `δ` of scale
  `cumulus_base_softness_m` (0 to 200, default 22). The softplus of 2/3 that scale,
  to the 2/3, keeps the mean's powers at both ends and lies within 15% of it
  between. The default takes a few tenths of a g/kg and of a kelvin of spread under
  a warm base, 40 to 65 m of condensation level at 125 m per kelvin of dew point
  depression, whose logistic scale is √3/π of that: a typical spread assumed, not
  measured here. 30 m, the middle of it, read too soft; 22 m is its least. At 30 m
  the extinction 30 m below the start is 0.005 /m, and the
  profile is the adiabatic one from about 100 m up. The most extinction is the
  same. Costs about
  1.5 ms of `bricks: fill` at the blocky-top view with the spread at 200 m; the
  viewer ran 40 s with it without losing the device. Not yet looked at.
- **Shallow bases:** a base's two rows reach 0.44 to 0.50 of the cloud's width
  (4,000 drawn), and the body is no lower, so no humilis was flatter than half as
  deep as wide, against its class's 0 to 1. A cloud drawn shallower than the rows
  reach (`ROW_TOP`) has rows of spheres `flat = depth / ROW_TOP` as large, and
  about one over `flat` as many rows of one over `flat` as many each, but no
  smaller than its spheres can fill. Deeper clouds' rows are drawn as before.
  Every mediocris's and congestus's base then stood at the same share of its width,
  so their bases looked alike; each cloud now draws its base's height uniformly
  from 0 to `cumulus_base_height`, floored by what its spheres can fill.
- **Merged thermals:** every base was an ellipse, where a real one is ragged and
  often two or three blobs, the thermals that merged into it. A footprint is now
  one to three thermals (`THERMALS_MAX`), each split of their area as likely, the
  first in the middle and each other centred on the rim of one before it, so that
  the two merge; their longer spread is laid along x and stretched to fill the
  drawn footprint, so the cloud's width and length per width are unchanged. Rows
  run over the thermals' union, the body's dome is the highest of the thermals'
  domes, the first turret stands about the largest thermal's middle and the rest
  over thermals drawn by their areas. One thermal is the old ellipse.
- **Turrets beside turrets:** a turret stood on the highest sphere under its foot,
  so a narrower one landing over the first rose from its top as a thin spike. A
  turret now stands clear of every earlier turret's spheres, on the body, drawn
  again up to `COLUMN_TRIES` times and left out where none is clear. Drawn from
  the class ranges, a congestus has room beside its first turret on a median 62%
  of its base and none on 5%; a mediocris on 31% and none on 14%, so crowded
  mediocris keep only their first. A turret's protrusion counted from the sphere under it, but the
  base's and body's billows, as large as the cloud's, rise about as far (some 240
  m on a 2 km congestus, against 300 to 750 m for a 300 m turret): it now counts
  from the highest those billows reach.
- **Shape of the body:** every mediocris and congestus read as a tall dome with a
  few turrets: the base's rows reached half the width, the body's dome rose to the
  depth less the first turret's protrusion, its columns were 0.75 to 1 of their
  widest wide, and the other turrets drew up to the class's widest. Four settings,
  defaults chosen by eye: `cumulus_base_height` (0.5) builds the rows of smaller
  spheres, as the shallow bases are, and a column stands only on a base sphere no
  column stands over yet, so the columns stay as many; `cumulus_body_height` (0.5)
  lowers the dome to that share of the height it had over the base, and the first
  turret rises from it by its protrusion and on toward the cloud's depth by a draw
  to the power `cumulus_turret_reach_power` (2: a tenth reach past 80% of the
  way; at its first, every one rose all the way, chimneys on every congestus); `cumulus_column_width_least` (0.4)
  widens the columns' range down; `cumulus_turret_width` (0.5) narrows every turret
  but the first. A brick of the half-height bases was reached by 552 spheres, past
  the fill's 512, so `REACHING_MAX` is 1,024. Half-height bases cost about a third
  more `bricks: fill` than whole ones in alternated runs on a shared GPU.
- **Columns, turrets and side turrets:** the body had 7 to 25 columns (median 14),
  every one overlapping its nearest, their tops on one dome: a single mass. Then
  one to five columns each stood on a base sphere drawn at random, so that they
  left gaps and might bunch to a side, and each rose its own share, from 0.3, of
  the way to the dome; pulses replaced them (below). The
  cumulus turrets' taper, the recipe tower's 0.78 to 0.92 a sphere, is gone: a
  rising plume spreads, so a turret widens by up to twice
  `cumulus_turret_widening` (0.05) of its rise. The first turret lies off the
  middle by a Gaussian of spread `cumulus_turret_spread` (0.25 of the half extent),
  cut at twice it, and rises no more than `cumulus_turret_height_most` (1.8) of its
  widths, so that only short turrets are narrow. A turret taller than wide grows
  `cumulus_side_turrets` (1) side turrets per width of its height past its first,
  each a nub of one sphere on its flank in its top half,
  `cumulus_side_turret_width` (0.4) of its width there and standing out past the
  flank by `cumulus_side_turret_reach` (0.4) of its own radius, as rising bubbles break out
  of a tall turret's flanks (`TOWER_SIDE_TURRET`, pink in the parts view). Grown as
  leaning columns they read as turrets of their own.
- **Updrafts as pulses and lobes:** the body's one to five columns on random base
  spheres read as chimneys apart from the base, their spheres showed as spheres, a
  quarter of the cloud's width each, and the lobes were sparse: two to a column's
  sphere. A column near the rim was hidden yet counted, and a low base took every
  sphere, so some mediocris were a base alone. The body is now grown as the cloud
  forms:
  - *One updraft per thermal.* The base is where the updraft crosses the
    condensation level, so the body stands on all of it. A thermal's updraft
    rises as far as the thermal is wide beside the largest, which reaches the
    cloud's depth: an updraft mixes with dry air over a length that is its
    radius's (`Cumulus.dilution_per_radius`).
  - *Pulses.* An updraft arrives as a succession of bubbles (Scorer and Ludlam
    1953; Damiani et al. 2006; Heus et al. 2009). Each is a column from the
    base's plane to its top. The first is the widest, `cumulus_pulse_size`
    (0.35) of the thermal's half width, at the core, at the updraft's full
    height. The others draw `cumulus_column_width_least` (0.4) to 1 of that
    width, lie anywhere within the thermal's rim, and rise as far as they are
    wide of the way to a quarter-ellipse dome over the thermal: the narrow ones
    stall low and make the shoulders. A pulse's age for the edge thinning is one
    less its height's share of the body's, so the top is crisp and the
    shoulders are spent. Thermals take turns placing pulses, so each has its
    core before the spheres run out.
  - *Lobes.* A turbulent interface has fractal dimension 7/3 by Kolmogorov's
    scaling (Hentschel and Procaccia 1984); Lovejoy 1982 measured 1.35 for cloud
    perimeters and Siebesma and Jonker 2000 2.36 for simulated cumulus
    surfaces (`Cumulus.surface_dimension`). A sphere's cap gets the lobes that
    cover it, more by that dimension than a smooth surface would need, scaled by
    how much of the cap the 96 probes find outside the other spheres. A lobe's
    radius is `cumulus_lobe_size` (0.5) of its parent's at most, drawn evenly
    in its logarithm down to that share squared, where the next step's lobes
    begin. The steps run coarsest first, each thinned alike when spheres run
    short. Pulses are as many to a thermal by the same dimension.
  - *One placement rule.* A pulse's axis lies in no other pulse, and a lobe's
    centre in no sphere but its parent. The recipe's rule, 40% of a new
    sphere's surface outside the cluster, turned away most lobes half the
    parent's size or less, which show 46% at best.
  - *Billows per sphere.* Every body sphere reads its billows in a unit of its
    own radius, as turrets did, so a lobe carries billows of its own size.
  - *Spheres.* Of 256: the base takes `cumulus_base_spheres` (0.3) at most,
    found by counting its rows (the old estimate ran a third over), and no
    pulse starts in the lobes' `cumulus_lobe_spheres` (0.4). A sky of 572
    clouds averaged 61 base, 67 pulse and 100 lobe spheres; 86% of clouds used
    all 256 and 14% had no body, the shallow humilis. A failed lobe draw costs
    its parent a quarter of a lobe, so crowded spheres stop drawing: `spheres:
    grow` took 4 to 10 ms against 13 to 15 before, where a first version that
    drew until 500 failures in a row took 40 to 80.
  - *Depth:* with the whole base filled to the class's depth, mediocris (0.8 to
    1.25 of the base's short width deep) read as bells taller than wide. Berg et
    al. 2006 (ARM, five summers of fair-weather cumulus) found thickness per chord
    length mostly between 0.25 and 2 with no single relation, so the measurement
    does not pin the ratio. `cumulus_depth` (0.6, by eye from renders at 1, 0.75,
    0.6 and 0.5) scales every class's drawn depth.
  - *Billows on the body:* tops read wispy, not billowy. Three causes were
    separated on one cloud's top (wisps off; noise off; noise of other makes):
    the wisps' height in metres reached the shallower clouds' tops (now a share
    of the cloud's depth, drawn when the cloud is placed and kept in its
    record); a sphere's coarsest billow was one and a half of its radii across,
    so the noise reshaped a lobe instead of putting bumps on it
    (`cumulus_billow_size`, 0.5 by eye from 1, 0.5 and 0.33, scales the body's
    billows on each sphere); and the finer scales, near a voxel across, show as
    fuzz. Rounded cells alone gave the cleanest outline with few small bumps,
    folded noise alone more bumps and a rougher edge, the half-and-half mix
    between them: small differences, the mix kept. Finer scales 0.63 as deep as
    the one before, as a 7/3 surface has them, gave a hairy edge. The path-traced
    reference is as soft as the light network, so the relief is missing from the
    shape, not the light.
  - *Billow noise as rounded cells:* the noise was gradient noise folded about
    zero over three octaves, half blended with rounded cells. In slices the folds'
    creases wander across the cells' bumps like veins, and on a hard-surface proxy
    (a Python port whose calibration matches the bench's, 0.2391, 0.8723, 0.5659)
    the finer scales read as a crinkled skin, not smaller bumps. The cells alone,
    each finer scale moving the surface half as far as the one before as its bumps
    are half as wide, gave bumps on bumps on the proxy. A cap over each cell that
    falls to nothing at every neighbour (one less the nearest feature's squared
    distance over the second nearest's, rooted) gave petals, and was dropped.
    `sky_billow_cells` (1; 0.5 is the old mix) and `sky_billow_falloff` (0.5; the
    old 0.35) make the noise, recalibrated when they change from the two parts'
    readings kept at 65,536 points; with the old values the image is the old one
    to a grey level. `cumulus_billow_size` went to 0.75, by eye from 0.5, 0.75
    and 1: a pulse's coarsest bump is then 0.86 of its radius across, about its
    larger lobes' width. In the bench the outlines are scalloped with round
    bumps; the lit face's relief stays soft, as in the path-traced reference. A
    cloud in the first cascade has 8 m voxels, so a 130 m pulse's bumps of 110,
    55 and 28 m are 14, 7 and 3 voxels across, and a small lobe's finer scales
    are not shown.
  - *Soft lit face:* the billows are in the shape but hardly show on the sunlit
    face. Measured on one cloud: the edge's own fade is a voxel, 8 m; tone mapping
    off made the cloud brighter, not more contoured; edge thinning off changed
    little; three times the extinction (a test in the fill, not kept) drew every
    billow with grey creases. The clouds are thin at their billows' scale: by
    `Cumulus.extinction` at the median droplet count a 700 m cloud's top has about
    0.05 /m, a free path of 20 m or more, against creases about 30 m deep between
    bumps 110 m across, so the sun passes through a crease instead of leaving it
    in shadow. The top holds about a third of its undiluted water, as a tower
    mixed over 0.75 of the body's half width. `cumulus_dilution_radii` (0.75, as
    before, to 8) is that length: 4 and 8 show the relief, in the path-traced
    reference as in the light network, which is a little flatter than the
    reference at either. A band-passed luminance rms over the lit face read 0.051
    to 0.056 for every one of these and did not tell them apart; the renders do.
  - *Dilution default:* `cumulus_dilution_radii` is 4. Warner 1955 (by Albrecht
    et al. 1990) has the water a fifth of the undiluted near the tops of clouds
    3,000 m deep, which the formula fits at 0.4 to 1 of a radius: 0.75 was the
    cloud's mean, and 4 is nearer an updraft's own mass mixing in (0.2 per
    radius) and its undiluted cores. A tower diluting by its age is left for
    later.
  - *Finer bumps folded into the finest scale:* a third table holds the cells'
    profile at three sizes, a channel each (a period of 8 cells at 16 texels to
    one, so the finest octave has 4), and the finest scale reads it in place of
    the features table: its own bumps and those half and a quarter as large in
    one fetch, each `sky_billow_detail` (1, by eye; 0 is the scale's cells alone,
    the image then the old one to a grey level) as deep as the one before. The
    scale reaches as much further as leaves its own bumps their depth. The
    octaves come with no slope, so the scale is read straight under, which
    drops its second fetch. A first test, the finest scale's bumps halved, had
    shown that bumps half as wide show where they keep their depth and not
    where they are half as deep. Letting a voxel hold an octave from one voxel
    to a cell, as the wisps do, gave a feathered edge at 1 and hair at 1.5; a
    bump and its crease held from two voxels and whole from four gave neither.
    On a typical cloud the gain is small, a finer scallop along the outline:
    8 m voxels hold little under 30 m. The table adds about 1.2 s to the
    start (setup 3.2 to 4.3 s) and 17 MB on the GPU.
  - *Tried and dropped:* pulses half the thermal's half width gave a few
    quarter-width balls with small bumps; each pulse rising its own random
    share gave thin needles that took the whole budget; pulses resting half
    under the base's plane showed as bellies under it.
- **Billowed bases:** a base was smooth all over, its wisps' gradient noise alone,
  and read as a smooth band under a mediocris's or a congestus's body. Its bottom is
  where the air condenses and is smooth; its flanks above are the body's and
  billow. A base sphere's distance now blends from the wisps' at its bottom to the
  towers' billows at its top, linearly in height across it, and its band holds
  both. Billowed all over, every base looked alike, and its top was level within the
  cloud. Each base sphere now draws how far toward billows its top goes, 0 to 1,
  blended over the base as its starts are (`base_draws`, the same Gaussian of
  `cumulus_base_blend` of a radius), so a base is billowed in places and wispy in
  others. Each also rises by a blended draw of the most that keeps its bottom under
  the base's plane, `1 - ROW_HEIGHT` of its radius, so its top undulates while its
  bottom stays where the air condenses.
- **Edge thinning:** aircraft passes through cumulus find liquid water, droplet
  count and size falling from core to edge, slowly at first and fast near the edge,
  as dry air mixed in thins the margin; the density was whole up to the fade and
  the rims read sharp. `cumulus_edge_thinning_m` (0 to 1,000, default 0, none)
  thins it in from where the fade ends as `1 - s (1 - d / depth)^2`. A base thins
  whole, `s = 1`. A cumulus grows in pulses: a rising turret is crisp and one that
  stops fades from the outside in, top included, its lower flanks first. So each
  column draws a number when it is grown (hashed from the cloud's seed, leaving its
  shape alone): those under `cumulus_tower_growing_share` (default 0.5) are still
  growing and have no age, the rest spread over ages `a` up to
  `cumulus_tower_age_max`, carried with its foot and top on
  each of its spheres (`sphere_towers`), and gives `s = a f(t)` at a share `t` of
  its height: `f` the quadratic through 1 at the foot, `0.25 + 0.5a` halfway and
  `max(0.5a - 0.25, 0)` at the top, the shares asked for (an old tower 75% and 25%,
  a half-aged one 50% and none); `2a - t` at first fell too gently. The two
  nearest spheres' `s` blend as the mixing length does, so towers of different
  ages meet without a made-up tower between them. A tower's billows also lean out
  by `sky_billow_lean` times `1 - s`, as a spent turret loses its cauliflower, a
  base's by all of it; a tower's band reaches in by the whole lean's shift more,
  since an unleaned surface lies that much further in.
  Points settle as cloud only past the thinning's depth. About 2-3 ms more fill at
  200 m on the blocky-top view, measured with the GPU shared; the viewer ran 40 s
  without losing the device. Not yet looked at.
- **Voxels:** a voxel holds a high-frequency cell's noise from half its size, and
  the push fades out as it grows to the whole: at 1,000 m, about whole in the first
  four cascades and gone from the fifth. Taken about its mean, the fade loses detail
  but not size.

What did not work:
- **Erosion by base share and height, with the base's fade widened to the wisps'
  depth:** half of a widened fade lies outside the surface, so the bases grew by up
  to half the depth; and where the two nearest spheres switched between a base and a
  tower the fade jumped between the depth and a voxel, so the bases stepped as the
  sliders moved.
- **Erosion at every density read,** as Nubis³ does, with each sample's shape kept
  beside its density: the same look, but noise at read time is ruled out; all noise
  goes into the fill.
- **Curl flow in the fill:** the base's shape read where a point traced back along
  curl noise, as Houdini's Cloud Wispy Noise advects a cloud. The strands could be no
  finer than the 8 m voxels the fill writes, and read as torn blobs.
- **Erosion in the fill, after Schneider 2015:** pitted fuzz, for the same reason.
- **Fixed 33 m strands, ridges of one gradient noise:** fuzz a few pixels deep.
- **Lines where two noises' ridges cross:** a scratchy texture.

Cost, at `presets/wisp=blocky-top.zon`'s view with the depth at 0 and at 500 m,
`bricks: fill` over three alternated runs each:

| reach | depth | bricks | of them all air | `bricks: fill` ms |
|---|---|---|---|---|
| any | 0 | 72,054 | 27,251 | 8.9-9.6 |
| the whole depth out | 500 | 147,798 | 101,313 | 17.3-18.6 |
| the table's span | 500 | 90,574 | | 12.2-13.1 |

Reaching out by the whole depth marked 76k more bricks, nearly all air: bricks that
hold cloud went from 44.8k to 46.5k. With the bricks held at 72k the push itself
costs 2-3 ms of fill. The table's span changes 35 pixels of the image by up to 9/255,
in rows 609-674, and as many with the span widened a little, so no density is lost
there; why is not known, perhaps the light reads an all-air brick unlike none.

## The fill that lost the device

The viewer lost the GPU (`VK_ERROR_DEVICE_LOST`, kernel log Xid 13, a shader
exception in a compute kernel) about 8 to 17 s after it started, on any sky, light
or view. Headless renders never did, even 2,000 frames at the window's size.

- **Cause:** `fill_bricks` runs a group to a brick and a thread to each of its 9³
  samples, 729 threads. One group must fit an SM's 65,536 registers, so a thread gets
  about 88. The cumulus density with its wisps, inlined beside the union's, needs
  more, and the kernel spilled.
- **Evidence:** the crash came with the cumulus code inside `fill_bricks` even where
  it never ran (gated on a value that is always zero). With it compiled out, the
  viewer ran clean. A never-run block of unrelated arithmetic that needs many
  registers, added to the union-only fill, brought the crash back. Making the union
  fill three times slower did not.
- **Not the cause:** the doubled bricks, 256 spheres a cloud, the pool's depth, the
  walk's nudge, the exposure test's list of near spheres, the bands' group reduction,
  wind, the GUI. Committed HEAD ran 60 s clean.
- **Why only the viewer:** a likely driver fault when the display preempts a spilling
  kernel. With a second program loading the GPU alongside, the viewer survived 70 s.

**Fix:** two fills. `fill_bricks` keeps a thread to a sample and reads the union
alone. `fill_cumulus_bricks` gives a thread a run of three samples along z, so 243
threads a group, each with room for the cumulus's registers. The host picks by the
sky's shapes. Images match the old fill's to 1/255. Both skies ran 60 s in the viewer.

Fastest fill of all runs (the display made later runs noisy):

| | old, one kernel | union, a sample a thread | union, runs of 3 | cumulus, a sample a thread | cumulus, runs of 3 |
|---|---|---|---|---|---|
| varied sky | 5.2 ms | 5.2 ms | 13.7 ms | | |
| cumulus sky | 5.9 ms | | | 18.1 ms | 4.0 ms |

Each layout wins for one density only. Register counts were not measured (the
Vulkan driver does not report them here). Likely, freed from the cap, the union
takes so many registers that one group of 243 fills an SM, a third of the threads
the 729-thread group keeps busy, while the cumulus at 729 threads spills heavily.

## A brick's own majorant for the paths

The paths' trackers took one majorant for every brick: the cumulus's densest
possible point, the widest congestus's peak (`Cumulus.extinctionMax`). No cloud of a
sky comes near it, and at 4 dilution radii it is three times what it was at 0.75.

Cloud f, 1280 by 720, per pixel and sample, one majorant:

| | dilution 0.75 | dilution 4 |
|---|---|---|
| lookups along the path | 175 | 526 |
| real collisions | 16 | 25 |
| lookups on the rays to the sun | 289 | 916 |
| reference, ms a sample | 81 | 240 |

- **Null collisions:** 95% of the path's lookups at dilution 4. The time follows the
  lookups: both tripled.
- **Largest stored density in view:** 0.23 of the majorant on cloud f, 0.09 to 0.21
  on clouds g, h and the sky view. Half the paths meet no more than 0.04 to 0.10.

**Fix:** `bound_bricks` finds each slot's largest sample, which no read in the brick
exceeds, a read between samples being a mean of their roots, squared. A brick's
majorant is the extinction at that bound. The pass runs only in the frames whose
kernels track collisions: the reference's views, the network's samples and its
nodes' paths.

| ms a sample | one majorant | 0.3 of it, everywhere | a brick's own |
|---|---|---|---|
| cloud f | 229 | 83 | 48.8 |
| cloud h | 183 | 65 | 20.7 |
| cloud g | 103 | | 18.1 |
| sky view | 103 | | 24.8 |

The pass itself takes 0.05 to 0.8 ms. At 64 samples the image's mean is within 0.1%
of the old tracker's on clouds f and h, and 16 pixel blocks differ from it by 2.4%
rms, the same as the old tracker's own noise: its run with 0.3 of the majorant
differs from it by 2.4% too.

## Cumulus of more than one shape

Every mediocris of a sky read as one round blob, from the side and from above
(final_side.png, final_sky.png: before and after).

**Why they were one shape:**

- **Proportions.** A base's length was 1 to 1.6 of its width, and a mediocris's depth
  0.8 to 1.25 of its width times `cumulus_depth`: every cloud about as long, wide
  and deep as the next.
- **One dome.** Up to three thermals, each centred on another's rim, so they overlap
  into one mass. The first pulse stands at the largest thermal's middle and alone
  reaches the top; every other is lower by its size and by a dome over the thermal.
- **Squeezed footprints.** The thermals were stretched along both axes to fill the
  drawn length and width, whatever shape they lay in.

**What moves the look**, in the order of how much:

1. `cumulus_length_most` (3) and `cumulus_depth_spread` (0.55): the ranges of the
   proportions. These give the long flat clouds and the shallow ones; alone they
   already part a cloud into two humps with a saddle.
2. `cumulus_thermals_most` (5) with `cumulus_thermal_spacing` (0.85), and
   `cumulus_updraft_unevenness` (0.8): separate updrafts of unlike heights, a tower
   beside a low shelf.
3. `cumulus_dome_skew` (0.6) and `cumulus_dome_peak` (0.2): where a dome's top lies
   and how steep its flanks are. Small on their own: lobes, billows and the blend
   of the spheres round off what they change.

All these defaults are by eye. With the old values (1.6, 0, 3, 0, 0, 0, 0.5) the
image was the old one to 1/255 before the fit below changed.

**A footprint keeps its thermals' shape.** It is as long as its thermals lie, or as
the drawn length where that is longer, so thermals are drawn out along the cloud and
pressed together along it only past `cumulus_length_most`.

**The hang this exposed.** Five spaced thermals pressed into a short footprint were
narrower than the base's spheres. No row crossed any thermal, so the fit of the
spheres' size to the base's share counted none and fell back to the wanted height,
which a small draw makes tiny: one cloud then looped over millions of row places
and the device was lost (Xid 109, sky seed 11). The fit now starts from, and stays
under, half the largest thermal's lesser half extent, where a row always crosses
it, and a row stops once the cloud is out of places. Forty sky seeds ran clean;
`spheres: grow` stayed at 3 to 6 ms.

### Footprints that are no ellipse

From above the clouds were still circles and long ellipses (final_top.png, before
and after). The thermals' layout itself was irregular; three things rounded it off:

- **One thermal held most of the area.** With every split of the area as likely, the
  others were narrower than the base's spheres, got no row of the base, and showed
  only as low bumps on the largest one's disc.
- **Thermals merged with any earlier one**, so they gathered about the first.
- **The stretch to the drawn length** turned every thermal into an ellipse along the
  cloud, and a footprint of one thermal into a plain ellipse.

What changed, each a slider with a default by eye:

- `cumulus_thermal_evenness` (0.7): the thermals' areas, from every split as likely
  to equal. This is what lets each thermal hold its own base, and does the most.
- `cumulus_thermal_chaining` (0.7): the chance a thermal merges with the one before
  it, so that they lie in a chain that bends: crescents, L shapes, bays.
- `cumulus_thermal_stretch` (0.5): how far the thermals are drawn out to the drawn
  length; none keeps each round.
- A footprint has half of `cumulus_thermals_most` at the least, at every size, so
  none is one circle; the most a cloud's code holds is 8.

A count that grew with the cloud's width was tried and dropped: it left every small
cloud a single disc. Forty sky seeds ran with no device lost. `spheres: grow` read
3 to 5 ms as before; the readings swing to 10 ms while another program loads the
GPU.

## A sky as full as a fair-weather one, with fractus

The sky held one cloud to a 6 km tile, in six tiles of ten: about 2% of it covered,
seen from above, where a fair-weather sky has a tenth to a third. Two changes:

- **Tiles of 2 km** (`sky_cumulus_tile_m`, now a slider): 17% covered in the one
  view measured from above (8% at 2.5 km). The widest mediocris is as wide as a
  tile, so the largest neighbours touch. A sky that draws congestus wants wider.
- **Fractus**, the scraps about and between cumulus: each cloud scatters shreds
  about it, up to `cumulus_fractus_most` (12) for the widest cloud and as many
  fewer for a narrower one. A shred is three small base spheres in a line at the
  level where the air condenses, up to `cumulus_fractus_reach` (0.5) of a tile
  past the cloud, so midway to the next tile's.

A shred needs nothing of the fill: it is a base's sphere, so the base's wisps tear
it, and its part's numbers make it a scrap and not a small cumulus.

- **Its mixing length is short**, `cumulus_fractus_mixing_m` (30), whatever its
  radius: its water falls to half that far over the base, which leaves it
  translucent. With the cloud's own length it was opaque white.
- **A middle and two tails.** The first shreds, three spheres in a row of one mixing
  length, came out an even grey. A shred is now five: a middle, and a tail of two
  to either side whose spheres shrink and wander off the line. The tails keep the
  short mixing length; the middle's is up to `cumulus_fractus_core` (8) times it,
  drawn evenly in its logarithm, so some shreds have a dense knot and some are
  thin throughout.
- **Stretch.** The spheres' middles lie `cumulus_fractus_stretch` (1.4) of where
  they would touch apart, and the wisps bridge the gaps. At 2 a shred falls into
  separate puffs.
- **Lift.** A shred lies up to `cumulus_fractus_lift` (0.3) of its cloud's depth
  over the base's plane. The base's wisps fade with height, so a shred lifted far
  is smoother: at 1 they are plain blobs.
- **Wisp size.** Each sphere reads its wisps `cumulus_fractus_wisps` (1.5) times as
  large beside it as a recipe's row's sphere does. The first shreds read them at
  the cloud's scale, which tore them well but cut them along bricks' faces:
  somewhere a sphere that small with wisps that large puts cloud past its band.
  The cuts show from about 3 and not at 2, where the slider ends. Which bound it
  is was not found; a widest wisp push on every sphere did not remove them.

The shreds' spheres come out of the cloud's 256, kept back before it grows: 60 for
the widest. They lie outside the cloud's box, which the light network's inputs and
the octaves' sky light read. `cloud_outwards` now searches as many tiles as a cloud
may reach from its own, not the nine about it, since a cloud is now longer than a
tile.

Costs, ground view, 1280x560. The fill's time swings by a third between runs of
one config, so the bricks are the steadier number.

| Sky | Bricks | `spheres: grow` | `bricks: fill` |
|---|---|---|---|
| 6 km tiles, 32 a side | 22k | 5 to 9 ms | 25 to 34 ms |
| 2 km tiles, 32 a side | 206k | 5 ms | 74 to 96 ms |
| the same with fractus | 273k | 5 to 9 ms | 74 to 81 ms |
| 2 km tiles, 96 a side, fractus | 302k | 25 ms | 61 to 97 ms |
| the same, far clouds of 64 spheres | 301k | 7 ms | 97 ms |

At 96 a side a far brick is reached by some 2,000 spheres and reads 1,024 of them,
and the lists hold 3.6M of their 4.2M words; with the far clouds at 64 spheres
neither limit is near. Sixteen sky seeds ran with no device lost. Against the
path-traced reference the shreds are lit alike, as far as 96 samples show. All four
fractus defaults are by eye.

### The thin of a cloud eroded

`presets/thin-uniform-bad.zon` showed the shreds, and every cloud's thin edge, as an
even white veil, in the reference as in the approximation: so the density, not the
light. Where a cloud thins toward its edge its density was the extinction at that
height times a smooth ramp of the distance in from the edge, and the wisps' noise
only moved the edge. A shred, all of it within that ramp and mixing over 30 m, which
leaves its extinction near level with height, had nothing in it that varied.

The fill now erodes what the thinning leaves (`eroded` in modes/cloud_bricks.slang):
the wisps' high frequency, read again at two periods of its own, takes up to
`cumulus_erosion` (1) of that share and the rest is stretched back to the whole,
as Nubis's remap does. Whole cloud stays whole; the thin has holes, strands and
denser knots. Half the noise is read at `cumulus_erosion_period_m` (750) and
`cumulus_erosion_fine` (0.5) of it at `cumulus_erosion_fine_period_m` (350), a
period's largest cells an eighth of it. All four are sliders at the values the
user asked for; no erosion is the look before.

- **Where it acts:** wherever the thinning does, so a base's flanks and an aged
  tower's too, not only fractus. A growing tower, which has no thinning, is
  untouched.
- **Cost:** two more reads of the wisps' table for a sample in the thinned zone. The
  fill's time swung between 35 and 75 ms on one config, with and without it, so
  the cost is not measured.
- **The viewer:** runs of 40 s on `cumulus-test` and `thin-uniform-bad` lost no
  device, with one read and again with two.

## Pulses that are no cylinders

A pulse's column was spheres of one radius stacked straight up: a cylinder with a
round top. The tallest pulse of a thermal stood out of the base alone, three to five
times as tall as wide, since the cloud's 256 spheres leave a thermal one or two
pulses more; and the lobes, which grow on what shows of a sphere's cap, gathered on
the top sphere and made it a mushroom's.

What a cumulus tower is: a heap of thermals that rose through one another's remains,
so widest where it joins the cloud, narrowing upward with a convex flank to a domed
top. A thermal still rising spreads as it rises (Scorer 1957 found a laboratory
thermal's radius a quarter of its rise), so an active turret may be somewhat wider
at its head than at its neck. Shear leans both.

`column` now changes its spheres' radii with the way up, and moves its middle. Each
slider's default is by eye:

- `cumulus_pulse_taper` (0.75): a dome's top is a draw up to this narrower than its
  foot. The top keeps the pulse's radius, so the foot widens, up to four times.
  This does the most: the columns of a thermal merge into a heap.
- `cumulus_pulse_girth` (0.3): a column's largest sphere's radius, of how high the
  column stands. It was a half, at which one ball may fill a column whole, and with
  the feet flared the user saw clouds that read as that ball. At 0.22 the columns
  are lumpy pillars again.
- `cumulus_pulse_heads` (0.25) of the pulses are heads, each a draw up to
  `cumulus_pulse_head` (0.4) wider at its top than at its foot, evenly with height.
- `cumulus_pulse_wander` (0.25): a sphere lies up to this of its radius off the one
  below.
- `cumulus_pulse_lean` (0.15): a column leans downwind, along x, by a draw up to
  this across per length it rises.

Taper, wander and lean at none gave the old cloud to within 1 of 255 in the one
view compared, before the head had its own setting. A first try narrowed the dome's top and the head's foot from the
pulse's radius, which made the pillars thinner. With a head as much wider as a
dome is narrower (0.8), one head grew into a blob five times its foot.
Twelve sky seeds ran with no device lost; `spheres: grow` read 6 to 7 ms against
5.5 before on the views compared.

### Columns as piles, sized by their height

Two presets, with billows, wisps and erosion off, showed what the sliders above left:
`spheres-too-big` a few spheres as large as the cloud, and `skinny-sphere-towers`
single spheres stacked into thin towers. Both come of one thing: a column was one
sphere wide, so a wide column was a large ball and a column of small spheres was
thin. And a pulse's radius was a share of its thermal's width while its height was
a share of the cloud's depth, so a deep cloud over narrow thermals grew pillars.

- **Width by height.** A column is `cumulus_pulse_girth` (0.25, Scorer's quarter)
  of its height wide to either side at its foot, and no wider than its thermal.
  `cumulus_pulse_size` now only spaces the pulses.
- **Large balls are rare.** `cumulus_pulse_balls` (0.1) of the columns draw their
  girth from that on toward a half.
- **A pile, not a stack.** Each sphere lies `cumulus_pulse_wander` (0.6) of its
  radius off the axis, a golden turn about it from the one below, and is 1/1.6 as
  large, which keeps the column's width. Every sphere still holds the axis, so the
  pile has no hole. This replaces the wander that walked the axis itself.
- **Domes narrow upward** from that foot by up to `cumulus_pulse_taper` (0.5); the
  flared foot is gone, the girth being what makes the foot wide. Heads are as
  before.

A column of full height takes 4 or 5 spheres where the stack took 6 to 15, so a
thermal has spheres for more pulses about its tallest. Rendered on both presets
and two side views, with the spheres alone and with their billows: heaps of lumps
of several sizes, no ball as large as its cloud in those views; a tower may still
read as three balls, a snowman, where it drew few spheres. Twelve sky seeds lost
no device. `spheres: grow` read 7 ms at 48 a side, as the turn before, and 27 to
37 ms at 96 a side against some 25 before the columns changed, a reading that
swings by half between runs.

The piles first rose the recipe's tower's 1.06 of a sphere's radius a sphere, as the
stacks did, and with the spheres set off the axis that left gaps: a sphere did not
reach the next but one. `cumulus_pulse_rise` (0.65) is that rise, at which it
overlaps the next but one as far as the next; a column of full height then takes
about 8 spheres. At 0.5 the towers are denser and fewer. The two repro presets now
hold the new girth, taper and wander.

## Shreds torn into strands: three tries, all removed

Photographs of fractus show cloud drawn into thin fibres that curve and hook, with
clear air between them. Ours read as clumps of dots: a shred is all thin, so the
erosion shapes all of it, and the erosion's noise is the wisp table's round
alligator cells. Three ways of reading the wisps' noise (the push of the edge and
the erosion both) were tried on the shreds, judged by eye against the photographs,
and none kept; the code holds none of them, and a shred is again a base's sphere
whose noise is read in place.

1. **A warp by curl noise.** The noise read where a flow of curl noise, the cross
   of two of the billows' gradient noises' slopes, carried each place: 0.4 of its
   400 m cells. Strands and hooks, but swirled every way alike, the look of any
   warped noise and not of wind. Measured on a CPU copy of the flow: strength 1.0
   on the whole (rms 1.2), its gradient's largest singular value 6.6 a cell
   (median 6.3, 95th percentile 11.4), so the read place moves `sqrt(1 + (6.6
   carry)^2)` times as fast as the point and strands are as much thinner than the
   noise's cells. A cloud's own noise torn so combs a large cumulus's flanks into
   hair at a carry of 0.15 to 0.4.
2. **A warp by a wind.** A shear with height, rolls across the wind that all turn
   one way, and a little of the curl noise. Strands leant and curled the wind's
   way, but it was still a warp, and looked it: a warp takes whatever lines the
   noise has, lying any way, and bends them, where the wind makes its lines, which
   lie along it from the start.
3. **The wind's stream coordinates.** A flow whose velocity is the cross of two
   fields' slopes runs along the lines where both are level, so noise read by the
   two fields' values is the same all along a line of the flow. The fields were
   height and the way across the wind, each plus gradient noise of 400 m cells,
   with a share of the point itself to end a strand and a factor that thinned the
   strands under the noise's cells. Strands lay along the flow and bent together,
   but many shreds came out as a smooth oval or a smear, and with eddies of 200 m
   and strands 4 times thinner it looked no better.

A limit all three share, whatever else was wrong with them: the finer erosion period's cells are 44 m and the first
cascade's voxels 8 m, which hold a strand of about 16 m at the thinnest, so a
shred a few tens of metres thick holds few strands near the camera and none
further off, where the fill fades what a voxel cannot hold to the noise's mean.

## The margin carried along a flow (prototype)

Houdini's Cloud Wispy Noise makes no wisp pattern: it moves the density along a
velocity field of curl noise with a wind added, in several iterations, masked by
the distance from the cloud's surface
(https://www.sidefx.com/docs/houdini/nodes/sop/cloudwispynoise.html). The three
tries above all changed where a noise was read and left the cloud's own shape
where it was; this moves the shape.

The fill reads a cumulus's density where the flow carried the cloud from
(`advected` in `shaders/modes/cloud_bricks.slang`): from the sample back through
curl noise (`curl_flow`, the cross of two of the billows' gradient noises' slopes)
of three octaves, in steps. Where `cumulus_advection_m` is more than none the
wisps' push and the erosion are off (`scene.zig` hands the fill none of either), so
the one slider sets the old look against the new.

- The flow's share at a sample is one outside the nearest sphere and falls to none
  `cumulus_advection_depth_m` under its surface, times the edge thinning the two
  nearest spheres' parts give: a base and a shred whole, a tower by its age. What a
  sphere holds deeper is not moved, so the bricks marked solid stay so.
- The extinction is read at the sample's own height, not the carried one, or a
  base's level bottom would wave.
- The whole way a point is carried is held to `CARRY_MOST`, 1.2 times the carry
  (below), and the spheres' bands for the bricks and lists (`wisped_band`) are
  wider by that and the wind.
- An octave whose cells a voxel does not hold carries nothing: whole from two
  voxels a cell, none from one.

Defaults, by eye on four views except the roughness: carry 150 m in two octaves
(first 100 m in three; the user picked 200 m in three, then asked for less of the
high frequency), coarsest eddies 200 m, 4 steps (first 8), depth 150 m, roughness
0.79 (a Kolmogorov cascade's velocity falls
by 2^(-1/3) an octave), wind none. Eddies of 400 m at roughness 0.5 in 4 steps bent
a shred into smooth sheets with no fibres; 200 m at 0.8 draws curling filaments.
A carry of 200 m draws more and longer filaments. 4 steps look much as 8 do. A wind
of 300 m over 200 m smears whole clouds downwind, dense edges too, and reads as a
stretched copy.

What changes besides the shreds: with the erosion off a cloud's thinned margin is
a whole veil again, so clouds read larger and softer, and a flank loses the
erosion's grain for smooth swirls.

### Its cost, and what cut it

As first written the fill cost 44 to 81 ms a frame before and about 400 ms at a
carry of 200 m in 8 steps (`bricks: fill` at 1600x900; a run varies by a third,
and by twice when something else has the GPU, so only runs taken in turn compare).
Steps of 1, 2, 4 and 8 at that carry cost 200 to 217, 214 to 217, 270 to 278 and
391 to 430 ms, and a carry of 1 m in one step 46: about 150 ms was the wider
bands, more bricks to fill and more spheres to a brick, and 25 ms a step the
reads.

- **The reach.** Each step's flow was held to one octave's 99th percentile, 2.9
  times the flow's strength on the whole, so the bands were 580 m wider. Followed
  on a CPU copy of the flow (`carry_stats.py`, 200 000 points), a point is carried
  far less: the octaves do not add up and the eddies turn the way. At a carry of
  one coarsest cell, as 200 m is, the way over the carry is 0.45 on the whole,
  0.69 at the 90th percentile, 0.91 at the 99th, 1.10 at the 99.9th and 1.36 at
  the most; at half a cell 0.51, 0.81, 1.12, 1.37 and 1.87; 4 steps and 8 agree to
  0.02. The whole way is now held to 1.1 times the carry, which shortens one way
  in a thousand at the default and one in a hundred at half a cell's carry, and
  the bands are 220 m wider: 252 ms at 8 steps, 143 at 4.
- **Samples no cloud can reach.** A sample farther from every sphere's band than
  its share of the reach reads none and follows no flow: the picture is the same
  to a grey level in 256, 195 to 212 ms at 8 steps and 120 at 4.
- **One read an octave.** The curl noise is a table of its own
  (`BillowTables.flow`, 17 MB) where it was the cross of two reads of the gradient
  table: 120 to 163 ms at 8 steps, 94 to 134 at 4. Its lattices have their own
  seeds, so the eddies lie elsewhere than in the first pictures.

Taken in turn with another load on the GPU, three runs each: the old fill 134 to
160 ms, a carry of 200 m in 4 steps 197 to 255, a carry of 100 m 118 to 152. So
the default costs about half as much again as the fill it replaces, where it cost
six times, and a carry of 100 m about what the push and the erosion did. What is
left over the old fill is mostly the wider bands. The viewer ran 40 s with no
device lost.

### Two octaves

Three octaves at a carry of 200 m read a little too fine, so the flow's octaves
are a setting (`cumulus_advection_octaves`, three at most) and two the default:
eddies of 200 and 100 m, without the 50 m ones. The octaves' strengths are shared
out of their sum, so with one fewer the two left are each stronger, and a carry of
150 m, 200 by (1 + 0.79) / (1 + 0.79 + 0.62), leaves them as strong as they were:
on the CPU copy a point is carried 87 m on the whole, where three octaves at
200 m carried it 90. The way over the carry is then 0.58 on the whole, 0.90 at the
90th percentile, 1.21 at the 99th and 1.47 at the 99.9th, so `CARRY_MOST` is 1.2
and the bands are 180 m wider, where they were 220.

`bricks: fill` taken in turn on an idle GPU, three runs each: the old fill 65 to
67 ms; three octaves at 200 m 117 to 154; two octaves at 150 m 78 to 92, a third
more than the old fill. Three steps for four showed no gain past the noise (79 to
105). Coarsest eddies of 250 m cost the same (79 to 94) and draw wide smooth
ribbons, more than a little less fine. The viewer ran 40 s with no device lost.

### Eddies stretched along the wind

The user found the wisps too curvy: round eddies carry cloud around them into
hooks and loops. `cumulus_advection_stretch` makes the eddies that many times as
long along x, the wind's way, as across it. The noise is read at a place with its
x divided by the stretch, and the flow across x divided by it too: for a flow that
is the cross of two fields' slopes, reading both fields at `S x` gives
`det(S) S^-T` times the flow there, which for `S = diag(1/s, 1, 1)` is the flow
along x unchanged and that across it over `s`, and still neither gathers nor
spreads. No point is carried farther than before, so the bands are as they were.

By eye on the preset and a view across the wind: 1.5 (the default) draws shreds
into streaks with gentle bends and few loops; 2 is straighter and begins to comb a
large cloud's flank into level teeth; 3 reads as speed lines on the flanks. What
did not help: a roughness of 0.5 and coarsest eddies of 300 m curl as much; 2
steps for 4 curl as much and 1 step breaks the wisps into blobs; a carry of 100 m
with eddies of 300 m curls less but leaves blobs with little wisp. The cost is
unchanged. The viewer ran 40 s with no device lost.

### Behind a toggle

The user went back to the wisps' push and the erosion and kept this as an option:
`cumulus_advection` (a checkbox, off) turns the flow on and those two off; the
carry and the rest keep their values. Off renders as before the prototype, to two
grey levels in 256.

## Bodies of more, smaller spheres: what the 256 allow

The user's reading of the bodies: vertical cylinders with sphere caps, where they
should be many much smaller spheres, densely. With billows, wisps and erosion off
a body shows about fifteen large spheres in a few stacked columns, each column's
top a ball.

- **More spheres a cloud.** `CLOUD_SPHERES_MAX` 512 renders, at 22.4 GB of the
  card's 24.5 where 256 takes about 12, and `spheres: grow` 50 ms where it was 16
  on the preset; 1024 fails to create its buffers. About 4 kB a sphere place more:
  the pool's own buffers are 64 bytes a place, so the rest is what else is sized
  by `clouds_max * cloud_spheres_max`, the sphere graph's cells, exchanges and
  solutions foremost (`SphereGraph.zig`'s `places`). And at 512 the growth as it
  stands makes more columns of the same build, not a finer body.
- **The 256 shared out otherwise**, by the settings as they are: a base of 0.15
  and lobes of 0.65 of the spheres, lobes 0.4 of their parents', leave the base a
  few fat spheres; with columns thinner and cheaper too (girth 0.18, pulse size
  0.25, rise 1) the body is thin fingers. Neither is kept.
- **Why.** Halving a sphere's radius takes four times as many to cover the same
  surface and eight to fill the same volume. A body's 170 or so spheres over four
  thermals cover each dome once with spheres about 0.3 of its half width, and the
  columns' are 0.23 already: the budget is spent. Smaller spheres all over need
  the places, or a build that spends them on what shows: a few hidden cores under
  a shell.

### Why a body reads as columns: its pulses are starved

At 256 a closer look at the preset's sky as bare spheres (billows, wisps, erosion
and fractus off) sorts the clouds: the ones that read as cylinders with sphere caps
are a wide level base with a few pulses standing apart on it, one or two to a
thermal, each a pile with its top sphere bare; the ones that read as clouds are
those whose pulses stand close enough to touch and make one heap.

The growth asks for far more pulses than it gets. A thermal is to have as many as
a surface of dimension 7/3 has parts of a pulse's mean size, 0.245 of its half
width: 0.245^(-7/3), about 27. A pulse's column is about ten spheres whatever its
size, as its spheres are a fixed share of its height. Of a cloud's 256 the base
took up to 0.3 and the lobes were kept 0.4, which left the pulses about 77: eight
columns over three to five thermals.

Tested by the shares alone: with the lobes' share none the same sky's bare
spheres are filled heaps, the pillars on a plate gone, with the base's share as it
was; halving the base's too adds little and fattens the base's spheres. With the
billows on the bodies are fuller domes with more relief. So `cumulus_lobe_spheres`
is 0.15 where it was 0.4 (by eye between 0 and 0.15, which look alike; some lobes
are kept for the caps): pulses have up to 0.55 of the spheres, about fourteen
columns.

`spheres: grow` and `bricks: fill` are unchanged past their noise (three runs
taken in turn: grow 39 to 47 ms before, 39 to 41 after; fill 60 to 82 both). A
frame's first growth is 115 to 190 ms either way. Twelve sky seeds rendered and
the viewer ran 40 s with no device lost. `presets/nice-cumulus-shotp.zon` pins the
old shares.

What is left to be smarter with: in a heap a column's lower spheres are buried in
its neighbours and the base, and still cost places.


## Bumps of varied size: nubs from the billows alone

The domes read as too regular because every bump of a scale is the same ball: the
features table held one ball per lattice cell, all one size. `sky_billow_variety`
gives each cell's ball its own size, in height and width alike, from a cell's own
size up to `1 + variety` times it. As many are of a size or more as a surface of
`Cumulus.surface_dimension` has parts of it (that size's power of minus 7/3), so a
few stand out past the many small as nubs. The table stores the bump that stands
highest at each texel (a power diagram of the feature points), scaled so that the
largest ball is as high as one; the shader reads it as before, at no cost a frame.
A change of the slider fills the table anew and uploads it.

What was tried first: balls only smaller than a cell's own. A small ball leaves the
gaps between cells open (24% of the field at zero for variety 0.6), and its rim
there is a cliff, down which the finer scales are extruded as streaks. Balls only
larger always meet their neighbours at a crease; their slopes are gentler than the
table's of balls all alike (99th percentile 1.8 against 3.6 at variety 0.5, in
shift per size).

Two faults this showed, both there before it:

- **The finest scale's depth** was taken from the coarse cells' range, which stood in
  for its own cells' when the two tables' bumps were alike. Varied bumps narrow that
  range (0.85 to 0.53), which deepened the finest scale 1.6 times, into spikes. It
  is now taken from the detail table's first octave.
- **`billow_reach`** took a scale to move the surface as far in as out, its amplitude
  either way about the lean. A shift is the stretched noise about its mean over
  twice the amplitude, and the mean is not a half (0.73 for bumps all alike, 0.47
  at variety 1), so the surface reached past the band its bricks hold and was cut
  along their faces: flat slabs on near clouds, plain with the wisps off. The reach
  is now `2 mean - lean` in and `2 (1 - mean) + lean` out, each scale by its own
  mean.

Ruled out on the way: the 32 band probes (128 render the same), and the stretch's
clip of the highest 2%.

Left open: with the wisps on, a near cloud still shows a few flat facets at
variety 0.25 to 0.5; none seen at 1 and 1.5. The default, 1, is by eye. Cost: the
fill is within its run-to-run spread (54 to 64 ms across variety 0 to 1.5, two
interleaved runs).

`presets/billow-ball.zon` shows the billows on lone spheres: the `recipe` shapes
with `sky_far_spheres` 1 and `sky_far_m` 0, so that each cloud grows its first
sphere alone.

## Against Houdini's Cloud Billowy Noise and photographs

Houdini's node displaces the cloud's surface along its normal in iterations, each
of smaller elements and a third or so of the amplitude before it, with a fractal
noise that may be distorted or mixed with Worley cells; it can scale an iteration by
the noise accumulated before it (Deepen Valleys) and fade the displacement by the
normal's angle to an up vector. Ours is the same iteration, read as distances and
not on voxels, with rounded cells for the noise.

What made ours read as fur, on a lone sphere seen from 1.5 km: `sky_billow_detail`
at 1 gave the finest scale's half and quarter size bumps the depth of its own, two
and four times as steep. At 0.5, where a bump half the size is half as deep, the
sphere is a cauliflower; that is the default now. A sphere seen from 10 km shows
none of this, its voxels being too coarse, which misled the first comparisons.

Two sliders taken from the node, both left at none:

- `sky_billow_valleys`: a scale keeps of its shift what the coarser scales' height
  there is, whole on a crest and none in a trough. On the sphere it smooths more
  than it sharpens.
- `sky_billow_underside`: the billows fade the further down the sphere's surface
  faces, to none straight down, which leaves a smooth underside as photographs
  of mediocris have. It changes little on a cumulus, whose base is its own part.

`sky_billow_falloff` at Houdini's 0.35 leaves large smooth lobes with little on
them; 0.5 stays.

## The sphere pool sized by the sky

The pool's buffers and the sphere light's cells were sized for 96 by 96 clouds
whatever the sky: 12.3 GB on the GPU for the lone spheres as for the whole sky.
`sky_side_room` is the widest sky the renderer has room for, read when it starts;
the pool holds that many clouds squared. With 4 a side a render and the viewer hold
4.3 GB, with 24 a side 4.8 GB; what is left is not broken down. `sky_side` past the
room is held to it.

## Houdini's cloud noise in the folds' place

Houdini's Cloud Noise is "a custom noise fractal that distorts the noise with each
fractal iteration", with rounded Worley cells mixed in at will. Its code is not
public. What its pages show: a slice at a distortion of one is broad bright patches
between thin dark creases, and a cloud displaced by it (the cloud modelling guide's
pictures) is covered in round puffs of mixed sizes with sharp creases, on a shape
that is itself hundreds of small spheres.

`sky_billow_fractal` reads such a fractal where the noise is not rounded cells
(`sky_billow_cells`), in place of the folded gradient noise: three octaves of
gradient noise, each read uphill of the octaves before by `sky_billow_distortion`
of their slopes, in their own cells, at their gain. The high ground spreads and the
low is squeezed to creases.

The distortion's unit is ours, not Houdini's. A reading first folds over itself
where the move times the noise's curvature passes one: the sharpest crest of
improved gradient noise curves by 13.1 a cell squared, one point in a thousand by
10.5, so from a distortion of 0.076. At 0.25 to 0.4 a slice looks as Houdini's
picture of one does; at 1 it is ripples. The default, 0.3, is by eye.

Two tries failed before it looked like billows:

- **Baked into a table** (129 texels a side, 16 to the coarsest cell), the creases,
  thinner than a texel, were blurred away: smooth lobes with no puffs. It is worked
  in the shader now, three reads of the gradient table a scale, as the folds take.
- **Read off the surface** (`sky_billow_rest`, Houdini's Rest Position Bias, since
  removed). Read between the sample and the surface, the fractal gave the round
  puffs of Houdini's pictures, and pieces that parted from the cloud, which its page
  warns of: a surface that overhangs can pinch off, and no one sample can tell.

Off by default; `presets/billow-ball-houdini.zon` shows it on the lone spheres.

## The surface as a height over the sphere

Loose pieces hung beside the clouds with our own noise too, at depth 0.5. A scale
sought each sample's nearest point on the surface before it by one step along that
surface's slope, and took whichever of that and the point straight under was
nearer; neighbouring samples then stood on different points, and a bump's tip could
be cut from its foot. Three steps toward the nearest point left the same piece.

`displaced_distance` now makes the surface a height over the sphere, one for each
way out of its centre: a sample is inside where it is lower than the surface over
its foot on the sphere, so that all of a cloud hangs together whatever the
settings. A scale still pushes along the normal the scales before left, which
leans downhill of them: over a foot stands what was pushed from uphill of it, by
the push times the slope, as high as the push along that leaning normal. No
overhangs, and five reads a sample where there were six.

What it shows on a sphere five times as large (2 km across its unit, so that the
finest billows are twenty voxels wide): at depth 0.3 our cells are cauliflower and
the fractal sharp-crested puffs; at depth 0.5 both stand out as fins and spikes, a
height that deep being taller than its billows are wide. No loose piece in any of
ten renders, the cumulus sky's among them.

On one such sphere alone (`presets/billow-ball.zon`: a sky of one tile, all of it
covered), across depths: our cells are fins at 0.5, a little spiky at 0.3, clean
cauliflower at 0.2 and gentle at 0.15; the fractal is spiky at 0.3, sharp-crested
at 0.2 and round folded lobes at 0.15. The default depth is 0.2, and
`presets/billow-ball-houdini.zon` pins 0.15, both by eye.

At a distortion of 0.3 the fractal's lobes are crossed by lines, the creases its
readings leave where they fold over themselves. They thin as the distortion
falls: fewer at 0.2, none through the lobes at 0.12, where creases still part one
lobe from the next, and smooth lumps at 0.076 and below. The default is 0.12, by
eye.

Its billows were coarser than our cells': its coarsest octave's cells were 1.3
times the rounded cells' size, and each octave 0.45 of the one before. The
coarsest's cells are now the rounded cells' size, and `sky_billow_roughness` is
each octave's strength of the one before: 0.6 comes nearest our cells' fineness,
0.75 and up go pointed. Smaller billows are steeper at a depth, so the preset's
depth is 0.115, the 0.15 that was best less by that 1.3. Both by eye.

## The billows' depth

The coarsest scale moved the surface 0.3 recipe units either way at most, a fixed
number: 0.6 from trough to crest on billows 1.3 across, and every finer scale as
steep or steeper. `sky_billow_depth` is that number now, 0.15 by eye: on the lone
sphere 0.2 is still cauliflower, 0.14 gentle swells and 0.1 nearly the ball.

What follows the depth besides the steepness: a cumulus's towers lean their
billows out by a share of it and its base's fringe is twice it, so at half the
depth and the same lean a cloud is thinner and gaps open between its towers.
`sky_billow_lean` at 1 gives the towers back the bulk they had at 0.5 of twice the
depth. The fill has less to fill: 44 and 47 ms against 80 and 76 ms, two
interleaved runs on a sky 24 clouds a side.

The user then tried depth 0.3 with lean 1, and settled on depth 0.5 with lean 0.5
as the defaults; the billow sliders show for every sky shape, the lone spheres'
too. At depth 0.3 and lean 1 a tower's spheres
stand out by about 0.7 of their unit on the whole, and a near cumulus's towers
merge into fat blocks with flat sides. That is their shape and no cut: bands half
a unit wider either way render the same but for 2% of the pixels.

## A base's billows sized to its spheres

A cumulus's tower, turret, lobe and shred spheres read billows sized to their own
radius; its base's read them sized to the cloud's recipe unit, though a base's rows
are of spheres `flat` as large, smaller in a narrow footprint. There a deep billow
stood as tall as the base spheres themselves: in `presets/billow-blowup.zon`, from a
depth of about 0.3 the base swelled over the body and its edges went to flat walls
and straight creases, which other clouds, of rows nearer the recipe's size, did not
show. A base's billows and wisps are now `flat` times the recipe unit, as large
beside its spheres as the recipe's beside its rows. At 0.45 and 0.6 that cloud keeps
its shape; at the default 0.2 the bases of cumulus-test are a little leaner, being
of smaller billows.

With the base's billows smaller, the user judged 0.45 the depth that suits the
mediocris, where on the lone sphere five times the recipe's they had judged 0.2.

## Billow depth falls with a sphere's size

Billows were as deep beside every sphere's own size: a large sphere's as steep as a
small one's. The user's two picks say they should not be. The spheres of the sky's
clouds over 1.5 km wide have a median radius of 50 m (cumulus-test, 48 a side: 10th
to 90th percentile of all spheres 11 to 84 m, the largest 346 m), their billows'
unit 0.9 of that; the lone sphere's radius is 1890 m and its unit 2000 m. 0.45 at a
unit of 45 m and 0.2 at one of 2000 m make the depth, of the unit, fall as the
unit's power of minus ln(0.45 / 0.2) / ln(2000 / 45) = 0.22: the depth itself grows
as the size's 0.78th power.

`sky_billow_depth` is now the depth at billows of `sky_billow_depth_size_m`, 45 m,
and a sphere's is `(unit / 45 m)^-sky_billow_depth_falloff` times that
(`billow_deepening` in clouds/sphere_billows.slang). Over the sky's spheres that
ranges from 1.4 times at 10 m to 0.65 times at 300 m. The lone sphere five times
the recipe's renders as it did at a depth of 0.2, and cumulus-test about as it did
at 0.45. For comparison, a surface of fractal dimension 7/3, the cumulus surface's
(`Cumulus.surface_dimension`), has bumps as deep as their size's power of 3 - 7/3 =
2/3, a falloff of 1/3; the user's picks give 0.22.

The lone-sphere preset no longer pins a depth: at the recipe's size it reads 0.28.
The Houdini-style preset's 0.115, picked on the large sphere, is 0.26 now.

## One cascade of bricks filled a frame

The fill was 65 of the 100 ms of a cumulus-test frame (48 a side, 1920x1080, 4090).
With `bricks_fill = .one_cascade`, the default, a frame makes one cascade's bricks
in turn, and the others keep their bricks, their slots of the pool and their
boxes. A slot is now its brick's while the brick's table word names it; a frame
gives up the slots of the cascade it makes, and those of bricks that came out all
air, onto a stack that its claims take from first.

A cascade made alone may not leave out the bricks the cascade before covers: that
cascade may move off them before this one is made again, and a point there would
read air. So it fills them too, and lists the spheres there. On cumulus-test that
takes 261,341 claims where leaving them out took 216,390, and the lists 5.9 M words
where they took 3.2 M; the lists' room went from 4,194,304 words to 8,388,608.

The claims fall very unevenly over the cascades, so the frames do too:

| cascade | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| bricks claimed | 123,445 | 55,072 | 31,902 | 26,486 | 15,589 | 6,027 | 2,820 |

A frame that makes cascade 0 claims 57% of the bricks a frame that made every
cascade claimed; the mean over seven frames is 17%. A still camera renders as every cascade
filled does (48 pixels of 1920x1080 differ by more than 8 of 255). Flying 4.8 km
over 9 frames, 600 m a frame, the last frame shows no holes and matches every
cascade filled at the same camera; the kept cascades lag the clouds and camera by up
to seven frames.

A brick out of view is filled with `detail.x` scales of billows; a kept cascade's
bricks that came into view stayed so until their cascade's turn, and the view lagged
behind in detail. Now `review_bricks` gives those bricks back to the fill in the same
frame: each slot records the scales its brick was filled with, and a brick of a kept
cascade that is now to be read with more is filled again. A brick under the cascade
before counts as out of view, as no ray reads it. Turning the camera 30 degrees a
frame with the cascades about the camera, it refills 1,600 to 2,400 bricks a frame,
and the fourth frame matches every cascade filled (mean difference 0.005 of 255,
against 0.17 without it).

With the cascades about the view, the same turn leaves the kept cascades' boxes over
where the camera looked, and the new view reads the coarse cascades only: far
blurrier than any billows left out.

So a frame now first makes every cascade whose box is wanted elsewhere than it lies,
the boxes all placed where they are wanted, each inside the next one's wanted box;
only where none moved does it make one cascade in turn. The cascades made are a bit
mask (`refresh.x`). The 120-degree turn over four frames then fills 224,024,
127,415, 124,194 and 160,052 bricks and its last frame matches every cascade filled
(mean difference 0.004 of 255). Turning 3 degrees a frame for 20 frames fills 8,248
to 173,812 bricks a frame, 64,850 on average, where filling every cascade at the
last view fills 105,201 (that fill leaves out the bricks under the cascade before);
the last frame matches it (0.002 of 255).

## Filling fewer bricks, and filling them faster

The fill is all density: with the density left at zero it takes 1 to 3 ms of 50.
Timed one process, many identical jobs, the fastest of each part left out in turn
(cumulus-test, every brick, 216,390 bricks): the base's draws 20 ms, the billows 15
ms (the read uphill of the coarser scales 4 of them), the base's wisps 10 ms; the
erosion, the wisps' push and the extinction under 1 ms each; all of those out, 15 ms.

The base's draws loop over every base sphere of the cloud at every sample, and
depend on the sample's x and z alone. A thread now runs its samples along y and
reads the draws once for them: 47.9 to 37.1 ms, the image the same (2 of 255 at
most). With that, the billows are 13 ms and the base's wisps 5.

Clouds move slowly, so the bricks are now kept from frame to frame (`bricks_fill =
.slabs`). A frame fills only:

- the bricks a cascade's box moved onto: the box keeps the bricks it still covers,
  its table moved with it (`keep_bricks`, `shift_bricks`);
- those that came into view (`review_bricks`);
- a slab of each cascade, the bricks whose place along z in the bench frame falls in
  one of `bricks_slabs` (8) shares of the cascade's side, so that every brick is made
  anew every 8 frames.

With the camera still, a frame fills 24,065 bricks where every brick is 261,341:
the fill 7.3 ms, the mark 1.8 and the claim 1.5, where every brick took 37 ms to
fill. Flying 600 m a frame it fills 22,000 to 56,000 bricks a frame; turning 30
degrees a frame, 39,000 to 84,000; turning 3, 15,000 to 45,000, 30,000 on average.
The last frames match every brick filled (mean differences 0.003 to 0.032 of 255).
The flight's are largest: the sky gives a cloud fewer spheres the farther it lies
(`sky_near_m`, `sky_far_m`), and a kept brick holds a cloud as it was where the
camera was when the brick was filled, until its slab comes round.

## The network fitted to cumulus, and its light in coarse bricks

The built-in weights were fitted to the skies of spheres alone. On cumulus their sun
came out dark and their sky bright and less blue, so the clouds read darker and greyer
the further they lay. They are now fitted again with the walks' reads, to 400 cumulus
scenes (`scenes.py` on nice-cumulus-shot with the cumulus settings at their defaults,
half low sun and half backlit, 8,192 points and 2,048 paths each) and the 300 skies of
spheres of `train_l`, and scored on 16 cumulus scenes and on the skies of spheres held
out. Errors as `train.py` prints them, absolute over the truth's sum, with the log2
mean of the ratio:

| weights | cumulus sun | cumulus sky | spheres' sun | spheres' sky |
| --- | --- | --- | --- | --- |
| noise of the paths alone | 0.070 | | 0.043 | |
| before, spheres alone | 0.165 (-0.13) | 0.067 (+0.08) | 0.144 (+0.02) | 0.061 (+0.05) |
| cumulus alone | 0.111 (+0.01) | 0.045 (+0.00) | 0.469 (-1.26) | 0.175 (-0.18) |
| cumulus and spheres, built in | 0.115 (+0.01) | 0.047 (+0.00) | 0.149 (+0.00) | 0.063 (+0.06) |

Weights fitted to cumulus alone fail on the skies of spheres, whose densities lie
about 0.3 to 1 of the medium's where a cumulus's lie about 0.035. At the
nice-cumulus-shot view, the brightness of each cascade's clouds over the
reference's, and their blue over red over the reference's:

| cascade | before | built in |
| --- | --- | --- |
| 0 | 0.93, 1.05 | 1.01, 1.00 |
| 1 | 0.88, 1.10 | 0.97, 1.03 |
| 2 | 1.02, 1.03 | 1.09, 0.97 |
| 3 | 0.94, 1.09 | 0.98, 1.04 |

What remains is the light's own loss in coarse bricks. With the first cascade's bricks
made 2 to 16 times wider, the same view of billow-ball reads its cloud from ever
coarser bricks:

| brick edge | network, ways | network, walks | paths at the 27 nodes |
| --- | --- | --- | --- |
| x1 | 0.87 | 0.91 | 0.98 |
| x2 | 0.79 | 0.87 | 0.96 |
| x4 | 0.78 | 0.84 | 0.91 |
| x8 | 0.62 | 0.67 | 0.87 |
| x16 | 0.43 | 0.47 | 0.68 |

The density coarsens with the bricks, so even the paths' column falls. At points
drawn in those coarse bricks the network, given walks, is within 0.93 to 0.98 of the
paths at every width: its fault is not its value at a point but that it runs only at
the bricks' corners, eight voxels apart, with the light between them interpolated,
where the paths light all 27 nodes. The sun's light falls off within a transport mean
free path of a lit surface, faster than the sky's, so as the corners fall further
from it the cloud darkens and the sky's colour takes over. Ways in place of walks
cost 4 to 5% more.

## Two fixes for the coarse-brick light loss, prototyped

Two settings, both off by default:

- `light_network_every_node_from`: the first cascade whose bricks the network lights at
  all 27 nodes instead of only the 8 corners.
- `light_network_falloff = .sun_depth`: each node also stores its transport sun depth
  and how fast the network says its scattered sun falls with that depth. The rate is
  carried through the MLP as a forward-mode derivative of output 0 with respect to
  input 0. The march carries each of the 8 surrounding nodes' light to its own step's
  depth. Uncapped, the carry made white hot spots, so the result is now capped at the
  brightest of the 8 nodes.

Brightness against the reference, then blue/red against the reference's:

| View | Corners | Every node | Falloff | Both |
| --- | --- | --- | --- | --- |
| nice-cumulus ×1, c1 | 0.968 / 1.029 | 1.031 / 0.993 | 0.967 / 1.030 | 1.014 / 1.002 |
| nice-cumulus ×1, c3 | 0.978 / 1.039 | 1.034 / 0.975 | 0.985 / 1.032 | 1.014 / 0.996 |
| nice-cumulus ×4, c0 | 0.919 / 1.002 | 1.001 / 0.956 | 0.912 / 1.006 | 0.975 / 0.970 |
| billow-ball ×4 | 0.747 / 1.087 | 0.855 / 1.040 | 0.781 / 1.071 | 0.797 / 1.064 |
| billow-ball ×16 | 0.503 / 1.339 | 0.476 / 1.372 | 0.432 / 1.472 | 0.442 / 1.436 |

At ×8 and ×16 the billow-ball's density itself blurs, and neither fix helps.

Cost on nice-cumulus at 1920×1080, from single runs:

| Setting | `network: share` |
| --- | --- |
| Corners only | 0.2 ms |
| Every node from cascade 3 | 7.6 ms |
| Every node from cascade 1 | 13 ms |
| Every node in every cascade | 18 ms |

The extra nodes run inside `share_nodes`, in groups of 27 threads that leave a warp
partly idle. Listing them in the node list would be cheaper. The falloff's march cost
was not measurable.

### Marched reads for the nodes that are not corners

`light_network_node_reads` sets what a non-corner node reads along each of the 26
directions:
- `.marched`: an exact walk to its own brick's side, then the ways blended between that
  side's corners.
- `.marched_past`: an exact walk to the far side of the 3×3×3 block of bricks around its
  own, then the ways of the brick it leaves.

Billow-ball brightness against the reference, with every node lit:

| Brick edge | Averaged | Marched | Marched past | Exact walks | Path-traced floor |
| --- | --- | --- | --- | --- | --- |
| ×4 | 0.855 | 0.862 | 0.846 | 0.859 | 0.908 |
| ×8 | 0.642 | 0.757 | 0.842 | 0.839 | 0.864 |
| ×16 | 0.476 | 0.550 | 0.711 | 0.709 | 0.698 |

Marched past matches full walks. `.marched` falls short because 18 of the 19 nodes lie on
a face or an edge, so in the outward directions they march nothing.

On nice-cumulus, exact reads at every node come out 2–8% bright and warm: blue/red
0.89–0.95, against corners-only 1.00–1.04. Every node with the falloff stays closest
there (0.98–1.02).

Cost of `network: share` at 1920×1080 on nice-cumulus:

| Setting | ms |
| --- | --- |
| Marched, every cascade | 23 |
| Marched past, every cascade | 49 |
| Marched past, from cascade 3 | 27 |

Each quarter-mean-free-path part of a walk marches towards the sun for its own sun
depth, and that dominates the cost.

### Cheaper marched reads

Two changes:

- **The 19 nodes between corners run from the node list.** `list_nodes` lists them after
  the corners in a cascade lit at every node, and `network_light_nodes` lights both in
  one dispatch instead of inside `share_nodes`. Same image (billow-ball ×4, marched past:
  equal means, largest pixel difference 0.2% of the mean).
- **`light_network_walk_sun`** sets how a walk takes the sun's depth at each part:
  - `.each_part`: its own march to the brick's sun plane, as before.
  - `.twice_a_brick`: marches at a brick stretch's quarters, a line through them for
    the parts.
  - `.brick_mean`: the brick's mean density to its sun plane, as the ways take it.
  
  Past the plane, all three read the cached sun rays.

`network: nodes` at 1920×1080 on nice-cumulus, every cascade lit at every node
(corners only: 0.7 ms):

| Reads | Sun at each part | Twice a brick | Brick mean |
| --- | --- | --- | --- |
| Marched | 18.1 | | 8.7 |
| Marched past | 34.5 | 22.3 | 11.8 |
| Marched past, from cascade 3 | | 11.3 | 6.8 |

The node list alone took marched from 23 to 18 ms, and marched past from 49 to 35.

Billow-ball brightness against the reference, marched past:

| Brick edge | Corners only | Sun at each part | Twice a brick | Brick mean |
| --- | --- | --- | --- | --- |
| ×1 | 0.868 | 0.930 | 0.929 | 0.895 |
| ×4 | 0.747 | 0.846 | 0.834 | 0.748 |
| ×8 | 0.680 | 0.842 | 0.806 | 0.689 |
| ×16 | 0.503 | 0.711 | 0.677 | 0.771 |

- **Twice a brick** keeps nearly all of the gain, and looks the same as the sun at each
  part on both scenes.
- **The brick mean** gives most of the gain back at ×4 and ×8, and comes out grayer. Its
  ×16 figure is high, but it is no closer to the reference to look at.
- On nice-cumulus all three stay bright and warm, as marched past was before (cascade 1:
  1.04, 1.04 and 1.00).

With the sun's cost gone, most of what is left is the walk along the 26 directions itself.

## Cheaper reads than 26 directions, fitted offline

Asked: 26 directions cost too much to read at every node; find reads that are much
cheaper and as good. The samples already store raw reads about each point (the depth
along 26 directions to six radii and to the end, the density at those taps, the sun's
depth at 14 by 6 of them), so candidate sets were emulated from those and fitted without
new renders. One network for sun and sky, 3×64 unless noted, 300 `cu3` scenes, scored on
the 32 held out; error over the truth's sum, the paths' noise alone leaving 0.070 of the
sun's.

| Reads beside the point's own | Inputs | Sun | Sky |
| --- | --- | --- | --- |
| none | 7 | 0.199 | 0.105 |
| 26 directions, the ways (what the bench runs) | 59 | 0.133 | 0.054 |
| 26 directions, exact walks | 59 | 0.115 | 0.046 |
| 14 directions, exact walks | 35 | 0.117 | 0.050 |
| 6 axis directions, exact walks | 19 | 0.149 | 0.058 |
| 6 cones through blurred density, to 16 mean free paths | 19 | 0.144 | 0.058 |
| density at 26 × 6 taps with the sun's depth at 14 × 6 | 247 | 0.137 | 0.069 |
| shell means, to 16 mean free paths | 79 | 0.141 | 0.073 |
| shell means, with the whole depths' mean | 29 | 0.131 | 0.059 |
| shell means and gradients, with the whole depths' | 83 | 0.123 | 0.055 |
| shell means, the whole depths' mean, 6 axis walks | 41 | 0.122 | 0.050 |
| shell means and gradients, the whole depths', 6 axis walks | 95 | 0.119 | 0.049 |

A shell mean is, per radius, the mean over directions of the density, of the sun's
transmittance and of their product in the shell out to that radius: what a blurred copy
of each field at that scale would give in one read. A gradient is the same fields' first
moment over directions.

- 14 exact directions lose almost nothing to 26.
- Reads within 16 mean free paths lose the sky. The whole depths' mean over directions
  wins it back, and with gradients the shell means beat the ways.
- Shell means with 6 axis walks come within 0.007 of 26 exact walks, in 41 inputs.
- A 2×32 network costs a quarter of 3×64 a point and loses 0.004 to 0.008 on each set
  (26 exact walks: 0.123 and 0.049).

What the emulation leaves open: shells are means over 26 lines, not the box means a
pyramid of blurred fields holds; and the whole depths' mean was taken from the 26 walks,
where a pyramid would give it from scales past 16 mean free paths. Samples with the
pyramid's own reads would settle both. The script is not in the tree.

## MRPNN-style reads, and light towards the view

Asked: try MRPNN's way of reading the cloud for the sun, with the network giving the
view-dependent light itself, and check it holds on much larger clouds.

**New samples** (`cu4`: 200 training and 24 held-out scenes as before; `cu4L`: 159 and 16
with clouds drawn three times larger, `scenes.py --sizes 3`). Beside the old reads, each
point now holds:

- **The stencil.** 10 levels, each's taps twice as far out as the last's from 0.5
  transport mean free paths. At each level, 14 taps along the axes and the cube's
  diagonals of a frame turned with the sun as y and the view's part across it as x.
  Per tap, the mean density and the mean sun transmittance through the rescaled medium
  over a box as wide as the tap lies far: what a mip pyramid would give in one read.
- **The view's light.** Paths on from the point as the reference's go on from a view's
  first collision: the sun past the point's single scatter, and the sky.

`network: points` takes about 150 ms a scene of 32,768 points.

Errors on the held-out scenes, over the truth's sum (paths' noise alone leaves 0.072 of
the sun towards the view and 0.074 of its fluence); 3×64 unless noted, one network a
target:

| Reads beside the point's own | Inputs | Sun to view, normal | large | Sky to view, normal | large |
| --- | --- | --- | --- | --- | --- |
| the view's angle only | 9 | 0.327 | 0.325 | 0.190 | 0.162 |
| 26 walked directions | 61 | 0.232 | 0.225 | 0.119 | 0.113 |
| 14 walked directions | 37 | 0.232 | 0.231 | 0.120 | 0.116 |
| the stencil | 289 | 0.162 | 0.164 | 0.088 | 0.081 |
| the stencil, its density only | 153 | 0.190 | 0.194 | | |
| the stencil, its sun transmittance only | 153 | 0.174 | 0.177 | | |
| the stencil and per direction its phase | 303 | 0.150 | 0.137 | | |
| those and the whole depths' mean | 307 | 0.146 | 0.136 | | |
| the same without the three finest levels | 223 | 0.147 | 0.139 | | |
| the same without the three coarsest levels | 223 | 0.167 | 0.157 | | |
| the stencil, phase and whole depths, 2×32 | 307 | 0.164 | 0.156 | | |
| the stencil, phase and whole depths, 3×128 | 307 | 0.142 | 0.128 | | |

The sun's fluence, the nodes' light today: none 0.197 and 0.205, 26 walked directions
0.114 and 0.111, the stencil 0.094 and 0.091.

- **The stencil beats 26 walked directions on every target, and holds on clouds three
  times larger.** The walks and the ways are fluence reads in the bench's frame; the
  stencil turns with the sun and the view.
- **Both fields count.** Density alone or transmittance alone loses half the gain.
- **The coarse levels matter and the fine ones barely.** 7 levels from the fourth on
  lose 0.001 to 0.003.
- **The phase per direction**, a function of the view's angle alone with one phase,
  helps most on large clouds.

Not yet known: whether reads a real pyramid gives (aligned boxes, trilinear between
them) serve as well as these boxes about each tap; what the stencil costs per pixel; and
what the per-pixel network's light looks like in the bench.

**Sampling on other hosts.** `EARTH_GPU` (native/src/gpu.cpp) picks a host's GPU by its
index in the Vulkan driver's list. A build with `-Dtarget=x86_64-linux-gnu.2.28
-Dcpu=x86_64_v3 --prefix DIR`, the environment's SDL3, libstdc++, libgcc_s, libiconv and
Vulkan loader copied into DIR/lib, and the worktree's `LUT`, `textures` and `presets`
renders samples on a host without pixi. Of three processes started at once on one host,
one first scene's samples came out empty, likely the shared shader cache being written
by all three.

## The view network in the bench

`light = .view_network` (docs/outlines/20261204-view-network.md). The march takes the sun's
single scatter exactly at every step, its depth towards the sun from the bricks' sun
depths. The network gives the rest of the light at `view_network_points` points along
the view, where its opacity crosses even shares of it, one draw a pixel and frame.

**The stencil from a pyramid.** Each frame, per cascade, a grid of its bricks' mean
density and mean sun's beam: each slot's beam is taken at its eighths' middles, walked
to its sun plane, and a brick without a slot takes the shadows on the air's. The cells a
finer cascade covers are taken from it, and each grid is halved down to one cell, all
in one rg16f atlas (`bricks: pyramid`, 0.7 ms). A box narrower than a brick of its tap's
cascade reads the tap itself, its beam walked to the sun. On a held-out scene these
reads correlate with the boxes' means at 0.95–1.00 for density and 0.95–1.00 for the beam
at levels 0–8 (0.89 at the coarsest).

The shadows on the air alone, 16 places along the sun a line, cost the fit 0.03 of the
sun's error (0.196 against 0.168 with the boxes' beams on the same points).

**The fit.** 359 scenes drawn where the view first collides (`--samples-collide`,
`cu6`: 200 of cumulus as before, 159 three times larger), one network 3×64 from 303 reads
to the sun past the single scatter and the sky over the bare sky's mean
(`train_view.py`; built in as `src/render/clouds/view_network.f32`). Held out:

| | Sun | Noise | Sky |
| --- | --- | --- | --- |
| cumulus, 24 scenes | 0.160 | 0.069 | 0.089 |
| three times larger, 16 | 0.145 | 0.065 | 0.081 |

**In the bench**, 960×540 at 32 frames against the path-traced reference at 512, the
error of the clouds' luminance over its sum:

| Scene | Light network | View network |
| --- | --- | --- |
| cu4_held_005 | 0.032 (+0.002) | 0.027 (−0.003) |
| cu4_held_002 | 0.042 (+0.027) | 0.031 (−0.002) |
| cu4L_held_002 | 0.101 (−0.036) | 0.100 (+0.008) |
| cu4L_held_005 | 0.027 (−0.005) | 0.027 (−0.001) |

The light network here is its default: the ways, corners only. Most of what is left is
the reference's own noise. The view network keeps the billows' shading sharper, and
does not brighten the far bank of cloud as the light network does.

**Cost**, 1920×1080 on cu4_held_005: the march is 11.3 ms with one point, 18.5 with two
and 33.6 with four, against the light network's 3 ms march and its passes (about 5 ms).
About 4 ms of it is the single scatter, and 7.5 ms each point.

## How dense the cumulus come out

Measured along view rays from 20 held-out skies by a diagnostic sampler (not kept),
each ray tagged by the cloud type of the nearest sphere where it enters cloud; the
model's own extinction (`cumulus_extinction` at the point for its nearest sphere) beside
what the bricks hold.

Extinction at the points where views first hit: median 0.017 /m (mean free path 60 m).
Past entry, median along the view (the densest tenth in brackets):

| Depth | 20 m | 50 m | 100 m | 200 m | 300 m |
| --- | --- | --- | --- | --- | --- |
| mediocris | 0.006 (0.09) | 0.021 (0.12) | 0.036 (0.13) | 0.043 (0.13) | 0.044 (0.13) |
| humilis | 0.002 (0.02) | 0.005 (0.04) | 0.010 (0.05) | 0.017 (0.06) | 0.017 (0.05) |
| fractus shreds | 0 | 0.001 | 0.002 | 0.003 | 0.002 |

Real cumulus hold 0.03–0.3 /m, typically 0.05–0.1; fractus 0.01–0.05.

What the bricks hold over the model's own value at the same point, inside cloud
(median), with the wisps (`cumulus_wisp_depth_m = 0`) and the billows
(`sky_billow_depth = 0`) taken out in turn, ten skies:

| Depth | | 20 m | 50 m | 100 m | 150 m | 200 m |
| --- | --- | --- | --- | --- | --- | --- |
| humilis | as made | 0.15 | 0.31 | 0.46 | 0.57 | 0.61 |
| | no wisps | 0.15 | 0.35 | 0.47 | 0.56 | 0.70 |
| | no billows | 0.41 | 0.91 | 0.97 | 0.96 | 0.94 |
| mediocris | as made | 0.13 | 0.42 | 0.73 | 0.90 | 0.97 |
| | no billows | 0.26 | 0.82 | 0.98 | 0.99 | 0.99 |
| fractus | as made | 0.03 | 0.11 | 0.23 | 0.27 | 0.27 |
| | neither | 0.10 | 0.50 | 0.33 | 0.12 | 0.12 |

- The billows take most of it: a cloud's density follows its distance to the billowed
  surface, so their troughs thin it 100–200 m in, half of a humilis's whole depth.
  The wisps take a tenth at most.
- The first 20–30 m are the surface's fade either way.
- A fractus shred is thin three ways: its 30 m mixing length leaves the model itself
  at about 0.01 /m, the billows halve that, and a shred of 45–90 m is mostly fade.

### Denser small clouds

Three settings, now the defaults: `cumulus_fringe = .sphere` (a base sphere's fade is
its own coarsest billows' trough to crest, not a recipe-sized cloud's), `cumulus_density_fade
= .outside` (the profile's density at the billowed surface, none half a fade out, where
`.centred` took it from half a fade in), `cumulus_fractus_mixing_m = 120` (was 30, about
a shred's width). The old behaviour is `.recipe`, `.centred` and 30.

Inside cloud, median extinction and its share of the model at the point, ten skies:

| | 50 m | 100 m | 200 m | 300 m |
| --- | --- | --- | --- | --- |
| humilis, before | 0.002 (0.31) | 0.007 (0.46) | 0.015 (0.61) | 0.020 (0.64) |
| humilis, fringe alone | 0.003 (0.38) | 0.009 (0.66) | 0.018 (0.74) | 0.022 (0.74) |
| humilis, fade alone | 0.001 (0.36) | 0.007 (0.78) | 0.021 (0.96) | 0.027 (0.97) |
| humilis, all three | 0.002 (0.56) | 0.009 (0.94) | 0.022 (0.98) | 0.031 (0.99) |
| mediocris, before | 0.017 (0.42) | 0.033 (0.73) | 0.045 (0.97) | 0.046 (0.98) |
| mediocris, all three | 0.025 (0.67) | 0.042 (0.97) | 0.052 (0.99) | 0.052 (0.99) |
| fractus, before | 0.001 (0.11) | 0.002 (0.23) | 0.002 (0.27) | 0.002 (0.21) |
| fractus, all three | 0.007 (0.42) | 0.011 (0.68) | 0.008 (0.50) | 0.006 (0.36) |

Path traced, the small clouds read crisper and denser and lose some of their outer
halo, where a narrower fringe ends sooner; the images' luminance moves by −3 to +3%.
The light network's and the view network's weights were fitted to the clouds before.

The view network fitted again to the denser clouds (`cu7`, the same 359 scenes and
split; built in): held out, sun 0.153 and 0.140, sky 0.088 and 0.078 (cumulus, three
times larger). In the bench against references of the new clouds, the cloud's
luminance error, light network (weights of the old clouds) against view network:
cu4_held_005 0.033 / 0.028, cu4_held_002 0.042 (+0.023) / 0.032 (−0.003),
cu4L_held_002 0.106 (−0.037) / 0.102 (+0.008), cu4L_held_005 0.031 / 0.030.

## The view network's cost per pixel

Measured on `presets/cumulus-test.zon` at 1920x1080, two points a pixel, the `march`
lap averaged over 32 frames on the RTX 4090. Frame-to-frame noise is about ±1 ms.
The error is the clouds' luminance error at 960x540 and 32 spp against a 1024 spp
reference.

| | ms | error |
| --- | --- | --- |
| as first built (fp32, the inputs held in an array, normalized per weight) | 47.3 | 0.0408 |
| inputs' scales folded into the first layer, each input spent as it is read | 25.7 | 0.0408 (identical) |
| tensor cores (`VK_NV_cooperative_vector`), half-float weights, stencil read whole first | 14.5–15.5 | 0.0408 |

Of the fp32 version's 25.7 ms, the walks and the network each cost 11–15 ms in the
other's presence and far less alone. Without the narrow taps' walks it took 10.3 ms;
without the first layer's weight loads, 14.9. Halving the first layer's registers
(half sums) saved only 1.5 ms. The weight loads, about 4,800 vector loads a point
through the same path as the walks' density reads, were what cost.

The tensor cores take half floats and give half floats only: on the 4090 the float
path's one combination is fp16 input, matrix, bias and result. So the first layer's
eleven chunks (the point's own and the view's 23 inputs, then a level's 28) are summed
in float, and each input is scaled in float before it is cast. Against the fp32
network a frame differs by 1.1% a pixel with no bias, and the error against the
reference is the same.

The tensor cores run a wave's threads together. Inside the stencil's loop, with the
14 directions unrolled around their walks, the same network took 46–61 ms. With the
stencil read whole into an array by a plain loop and the network after it, it takes
14.8.

What is left, of about 15 ms: the single scatter's march 4.2, the network about 3, the
pyramid reads and the rest about 2, and the narrow taps' walks to the sun about 9.5
(6.2 ms without them). About 28 of a point's 140 taps walk, at its first four
levels. Their cost is the walk itself, not its steps: walking at two voxels a step
saves nothing.

Narrow taps' beams tried without refitting:

| beam of a narrow tap | ms (fp32 network) | error |
| --- | --- | --- |
| walked (as fitted) | 25.7 | 0.041 |
| the pyramid's | 13.5 | 0.087 (+0.059) |
| the brick's mean density to its sun plane | 14.7 | 0.087 (−0.033) |
| interpolated from 4³ walked points a brick | — | 0.045 (−0.002) |
| interpolated from 2³ walked points a brick | — | 0.057 (−0.003) |

The nearest levels, fitted without (`train_view.py --first-level`, the same `cu7`
samples, sun and sky held out; seeds 0–2 where given):

| network reads from level | inputs | sun, cumulus | sun, 3x larger | sky |
| --- | --- | --- | --- | --- |
| 0 (0.5 transport mean free paths) | 303 | 0.153–0.154 | 0.140–0.141 | 0.088 / 0.079 |
| 1 | 275 | 0.157 | 0.142 | 0.087 / 0.077 |
| 2 | 247 | 0.152–0.156 | 0.140 | 0.089 / 0.078 |
| 3 (4 transport mean free paths) | 219 | 0.154–0.158 | 0.141–0.146 | 0.087 / 0.077 |
| 4 | 191 | 0.161 | 0.157 | 0.086 / 0.077 |
| 5 | 163 | 0.174 | 0.162 | 0.088 / 0.080 |

Up to level 3 the nearest taps add nothing the point's own reads and the farther
levels do not hold. In the bench (cumulus-test, 1080p, against the reference):

| | ms | error | one frame's error |
| --- | --- | --- | --- |
| all levels, two points a pixel | 14.5–15.5 | 0.0408 | |
| from level 3, two points | 11.5 | 0.0404 | 0.066 |
| from level 4, two points | 9.4 | 0.0423 | |
| from level 3, one point | 7.5 | 0.0417 | 0.083 |

From level 3 the walks still cost about 6 ms (5.5 ms with none): in this scene's
coarser cascades a brick spans more than 4 transport mean free paths. The view network
reads from level 3 (`VIEW_FIRST_LEVEL`); the samples keep every level.

The sun's lattice per brick (`sun_lattice`): each frame, every slot's brick walks 5³
points, its corners among them, to its sun plane, half floats in `brick_sun_lattice`
(about 250 MB over the whole pool). A point reads the walked part trilinearly between
the eight about it and the brick's sun depths past the plane. The network is the one
fitted to walked beams (from level 3), not fitted again. Building the lattice takes 0.7
ms (0.4 ms at 4³).

| narrow taps' depth | single scatter's depth | march ms | error | bias |
| --- | --- | --- | --- | --- |
| walked | walked | 10.4–11.5 | 0.0404 | +0.003 |
| lattice, 4³ at cell middles | walked | 6.8 | 0.0437 | +0.001 |
| lattice, 5³ with corners | walked | 6.9 | 0.0432 | −0.005 |
| walked | lattice, 5³ | 8.9 | 0.0434 | −0.008 |
| lattice, 5³ | lattice, 5³ | 5.5 | 0.0466 | −0.016 |

Points at the cells' middles read past the outer ones near a brick's faces; points at
its corners do not, and fit hardly better, so what the lattice loses is the beam's
detail finer than a quarter of a brick. At 2x on the near clouds the four look alike;
the lattice darkens them by up to 1.6%. The network fitted to lattice beams might win
back the narrow taps' part; the single scatter's is not the network's to win back.

Fitted again to the lattice's beams. The samples' points come back the same at one
frame of their seeds, so the stencil alone was read again (`cache/light_network/
samples/lattice/run.sh`, about 40 minutes here) and set in place of theirs
(`train_view.py --stencils`); the 0.6% of points one frame did not find again
(floating-point order) are left out. Held out the fit is a little worse than the
walked one's on walked beams: sun 0.162 and 0.148 against 0.156 and 0.146. In the
bench, both depths from the lattice, against the references:

| scene | walked, walked fit | lattice, walked fit | lattice, lattice fit |
| --- | --- | --- | --- |
| cumulus-test | 0.0404 (+0.003) | 0.0466 (−0.016) | 0.0446 (−0.007) |
| cu4_held_002 | 0.0312 (−0.004) | 0.0353 (−0.013) | 0.0341 (−0.011) |
| cu4L_held_002 | 0.1020 (+0.003) | 0.1064 (−0.022) | 0.1107 (+0.014) |

The fit wins back a little on the cumulus and loses a little on the large clouds:
on average neither. The lattice's cost is the beam's detail within a quarter of a
brick, which no fit recovers.

## The view network's march, profiled

`cumulus-test` at 1920x1080, both sun depths from the lattice, every frame timed
(`--time-every-frame`), interleaved runs and their medians. The driver's statistics are
`VK_KHR_pipeline_executable_properties`'. Headless, Nsight Graphics exports only the
whole trace's totals, so the parts are found by ablation, each behind a branch the
compiler cannot fold.

As one kernel the march took 5.3 ms at 168 registers a thread, so a quarter of the SM's
warps at once, with the stencil's 280 floats in local memory:

| part | ms |
| --- | --- |
| the view's march, the single scatter, the air | 2.85 |
| its sun depths from the lattice | 0.22 |
| the stencil's taps | 1.76 (narrow 0.87, far reads 0.21, the rest the taps' own work) |
| the network | 0.45 alone, overlapped with the taps |

Without the network's code the same march compiles to 80 registers and takes 2.30 ms:
the network's registers cost the march its occupancy. So the march is now three
kernels:

- `view_network_main` marches (72 registers) and lists its points. A wave sums its
  points (`WaveActiveSum`), one lane reserves their room with one atomic, and each lane
  writes its own from the wave's prefix sum (`WavePrefixSum`). A wave's points lie
  together, and no pixel of sky is listed.
- `view_network_points` lights one listed point a thread (128 registers), over groups
  `view_network_point_groups` counts. Its waves run the tensor cores full.
- `view_network_gather` sums each pixel's points by their shares and takes the pixel
  through the air.

The taps also search for their cascade once, from the last tap's, rather than again in
the pyramid's read. A narrow tap finds its brick by `BrickWalk(at, cascade)`, a lookup,
not a walk's start.

| | ms | error, against the reference |
| --- | --- | --- |
| one kernel | 5.62 | 0.0446 |
| three kernels | 4.61 (march 1.69, points 2.09, gather 0.81) | |
| and the cheaper taps | 4.42 | 0.0446 (bias −0.0068 against −0.0066) |

Against one kernel a frame differs by 9e-6 a pixel, which is the floor two runs of the
same build show. Over the session the GPU also ran about 1.5 times slower throughout
(one kernel 9.05 ms, three 6.73): the ratio held.

Tried and dropped:

| | points ms, against 2.65–2.74 |
| --- | --- |
| the stencil read a level at a time, each level's chunk to the tensor cores as it is read | 3.51 (168 registers) |
| the same, its directions unrolled | 4.56 (890 KB of code) |
| the first layer in dense chunks of 32 inputs (7, not 8) | 2.95 (168 registers) |
| dense chunks of 64 | 3.71 (255 registers) |
| the air marched in the march, the gather only summing | no change in the total |

The inputs' normalisation (two uniform loads an input) and the point's own walk to the
sun cost nothing measurable. Without the taps the network alone takes 1.45 ms, without
the network the taps 2.26: they hide each other's latency. Building the first chunk
before the stencil's taps, as the network does, keeps the registers lowest.

## The spheres' growth, profiled

`spheres: grow` on `cumulus-test` at 1080p, 9,216 clouds a frame, a group to a cloud.
It took 15–17 ms. Each cloud's time was read with the shader clock (SM cycles) and
kept per frame as the most and the sum over clouds. The lap is the slowest cloud's own
time: the mean cloud takes a twenty-fifth of it, and the slowest runs alone on its SM
for most of the lap. So what counts is the serial chain of the largest clouds.

The slowest cloud's chain was the body's pulses (about 1,000 column draws, 95% of
which fail), the lobes (about 900 draws) and, less, the base's undulation, which
weighs every pair of base spheres. Two things made them slow: the group's leader
drew and checked alone while 95 threads waited, and every lobe draw cost the group
two or three barriers.

Now a cloud grows in one wave of 32 threads (`GROW_THREADS`). Every lane draws alike
and keeps the cloud alike; the loops over its spheres or a sphere's 96 probes are
shared out among the lanes and joined by the wave's operations: `WaveActiveAllTrue`
for a column's clearance, `WaveActiveAnyTrue` for a lobe's middle,
`WavePrefixCountBits` to list the overlapping spheres, `WaveActiveSum` for the probes
outside. The base's undulation takes a sphere a lane. What a lane reads back from
shared memory it writes only after every lane has read it
(`GroupMemoryBarrierWithWaveSync`). `part`, which moves spheres in place, is the
first lane's alone. The scans stop at the first run of 32 spheres that settles them.

| | grow ms |
| --- | --- |
| a group of 96, the leader drawing alone | 14.8–16.6 |
| the body's clearance and undulation shared over the leader's wave | 9.9–11.9 |
| the whole growth in one wave | 6.7–7.1 |
| scans stopping at the run that settles them | 6.4 |

Every image matches the old growth's to the floor two runs of one build show
(cumulus-test, the recipe sky of `billow-ball`, the varied sky of `cubey-bug`, whose
growth went from 5.8 to 4.8 ms).

Tried and dropped, the lap unchanged within its noise:

- The lobe's parent found by a wave's prefix sums of the quotas, not a walk over
  them. The draw's cycles fell by a fifth; the parent could differ from the walk's
  by the sums' rounding.
- The parent's part and tower read as the lobe is drawn, so that the reads wait
  while the spheres are looked through.
- `part`'s two arrays of 256, the kernel's only local memory (2.9 KB a thread), left
  out.

A spatial table of the spheres, so that a scan reads only those near the tried point,
was weighed and not built. Every scan run twice over (the same answers, so the same
clouds) lengthens the lap by what the scans cost: the lobes' 0.43 ms, the columns'
clearance 0.29 ms, against a lap of 6.2 ms and noise of about Â±0.6 ms. A table that
made the scans free would save under 0.7 ms, and it would cost each cloud shared
memory (fewer clouds on an SM at once) and an insertion for every sphere grown. What
is left is the chain's length itself: the draws, a few hundred cycles each of
dependent arithmetic, one after another. Shortening it means growing the largest
clouds' thermals apart, which changes the draws' order and so the clouds.

## Marking and claiming the bricks, the bands and the sun's planes, profiled

`cumulus-test` at 1080p, medians of interleaved runs. The pool has 2,359,296 places of
spheres (9,216 clouds of 256), of which 1,045,979 grew; a frame's mark visits 471,342
pairs of a sphere and a brick it makes, fewer than one a sphere.

**Mark and claim** each ran a group of 64 threads to every place, every thread
working out the sphere's box in each cascade alike, and claim walked the boxes again
to give the marked bricks their slots. Now:

- `mark_bricks` runs a thread to a sphere (`SphereBox`). A sphere whose box holds more
  than 32 bricks (`BOX_SHARED`) has them marked by the whole wave, its box read from its
  lane (`WaveReadLaneAt`), so that a lone large sphere does not hold the wave: before
  that, `billow-ball`'s one sphere took 1.08 ms where it had taken 0.03. Each cascade's
  rows are the wave's together, one lane's atomics widening them.
- The frame clears the groups of bricks it makes, so the first sphere to mark a group
  lists it (`brick_marked_groups`). `claim_bricks` then runs a group to each listed
  group and a thread to each of its 512 bricks: a marked brick is claimed once, with
  no atomic on its word, where before every sphere that reached it read it and raced
  for it. A wave takes its slots in a run (`take_slots`): the fill reads its bricks in
  the order they were claimed, and slots taken one lane at a time made it 0.3 ms
  slower again.

| | mark | claim | fill |
| --- | --- | --- | --- |
| a group to a place | 2.42 | 2.07 | 8.76 |
| now | 1.02 | 0.03 | 9.24 |

The fill is still about 0.5 ms slower than with the bricks claimed in the spheres'
order. Other skies: `cubey-bug` (varied, sphere light) mark and claim 2.66 → 0.91 ms,
`billow-ball` 0.13 → 0.12, `sky-clouds` (large recipe spheres) 0.57 → 0.69. Every one
makes the same bricks and its image matches the old to the floor two runs of one build
show.

**The bands** (2.2 ms) are 32 readings of the coarsest billows on each grown sphere.
Their least and most are now the wave's (`WaveActiveMin`, `WaveActiveMax`), not a
shared reduction over six barriers: no faster, but simpler. A group to a cloud looping
over its spheres, so that no group runs for an empty place, was slower (2.47 against
2.28): the clouds of 256 spheres run on alone. What costs is the 33 million billow
readings; fewer probes, or bands kept from a frame where the spheres did not change,
would cut them, and both are choices about the bands themselves.

**The sun's planes** (2.35 ms): 13.8 million rays a frame walk from their brick's sun
plane towards the sun. Without the voxel steps they take 1.88 ms, without the walk
0.40. 7.9 million rays meet a brick that a sun ray recorded within 1.2 steps; the other
5.9 million meet none and step through about 18 empty bricks each, out to the edge of
the cascade, to add nothing to the depth past it. The sun rays are walked whole, so
each now also keeps how far along it first meets cloud within its cascade's box
(`sun_ray_clouds`); a plane nearer the sun than that is the depth past the cascade,
`beyond`, with no walk. The depths are the walk's own: 2.30 → 1.61 ms, the image the
same to the floor (`cubey-bug` 2.77 → 2.13, `sky-clouds` and `billow-ball` unchanged).

Tried and dropped: a ray through its brick taking the depth where the sun ray entered
the brick, less a march from the plane down to there. Only 6.2 million rays pass
through their brick; the 7.6 million beside it walked as before, and the planes took
2.64 ms. It also placed the steps elsewhere, so it changed the depths.

## The view network's sky

The view network gave the sky's light as a share of the bare sky's mean radiance, one
number per colour. Nothing of the sky's shape reached it, so it learned, per sun height,
how the skies it was trained under fall between base and top. At a level sun that
shape changes fastest, and over a camera looking up at large cumulus the network lit
the bases up to 0.8 stops too bright and the tops too dark, while its sun light there
was 3% of the sky's. The inputs the bench feeds it matched the training's at the
samples' points (the sun's depth equal, the depth past the cloud within 3%), and on a
held-out sunset scene the render's error matched the samples'. The sky's form below
did not mend those bases; the network's frame did ("Which way is up").

**The sky at nodes.** The network now gives, per node of the sky, the light a unit
radiance there sends towards the view, and the bench sums those against the sky's
radiance at the nodes. The sky is taken as linear between nodes in a direction's height
and in its turn about the vertical from under the sun, plus four nodes in the angle from
the sun, linear between 0°, 3°, 8° and 20° and gone by 40° (`clouds/bench_frame.slang`,
`sky_node_weights`); the nodes' radiances are the least-squares fit of the sky's table
(`bake_sky_nodes`, about 20 ms more of the sky's bake when the sun moves). Any sky, an
atmosphere's or an environment map, lights the clouds through the same network.

Which split of the sky, scored on fifteen scenes whose view paths were tallied on a 64×32
grid of where they left: the absolute error of the view's sky light over its sum, medians
over the nine with the sun from −1° to +4.2° and the six others (−3.1°, −2.3°, and 6.8°
to 49.7°).

| Split | Values | Low sun (worst) | Others |
| --- | --- | --- | --- |
| harmonics to order 3 | 16 | 0.357 (0.459) | 0.160 |
| 24 parts, 6 bands by 4 quarters | 24 | 0.164 (0.355) | 0.071 |
| linear, 8 heights by 6 turns | 38 | 0.089 (0.294) | 0.015 |
| the same, 12 turns | 74 | 0.064 (0.285) | 0.013 |
| the same, 8 turns closing on the sun's | 50 | 0.037 (0.207) | 0.012 |
| 10 heights by 10 turns closing on the sun's | 82 | 0.025 (0.107) | 0.010 |
| 8 by 6, and 4 nodes in the angle from the sun | 42 | 0.032 (0.082) | 0.013 |

The grid itself gives the traced sky to 0.004–0.069, worst by a low sun, whose glow is
narrower than its 5.6° cells. Parts carry a bias of +0.07 log2: paths leave the clouds
least often just above the horizon, where a low sun's glow is brightest, so a band's
mean overstates what they meet. Linear nodes follow that slope, and with the sun above
the horizon its glow needs nodes of its own. Of the heights, −1, −0.25, −0.05, 0, 0.1,
0.3, 0.6 and 1 are kept; a ninth at 0.03 adds nothing. A least-squares fit of the nodes
halves the error of taking each node's weighted mean, and dips below zero beside a bright
horizon, which the bench's sum is clamped against.

**The fit.** Weighing every node's error alike (its squared error over the square of the
nodes' sum) left the sky's error under the scenes' own skies at 0.167 (cumulus), 0.158
(three times larger), 0.240 and 0.209 (their sunsets), against 0.104, 0.088, 0.154 and
0.124 for the old form trained on the same samples: a few nodes, the horizon's glow and
the zenith, carry most of a real sky's light. Each colour's error under the scene's own
sky, as the old fit, brings it to 0.115, 0.103, 0.20 and 0.157; adding the error under a
sky drawn afresh per point, every node uniform in [0, 1), costs nothing there (0.119,
0.104, 0.193, 0.156) and keeps every node fitted. Those were measured with the 38 nodes
before the sun's; most of what is left is the split's own error, 0.024, 0.030, 0.099 and
0.078 then.

**Which way is up.** The stencil's frame is the sun's: y the sun, x the view's part across
it, z their cross. The sun's height and the view's give the vertical's components along
y and x, and the size of the one along z but not its sign, so a scene and its mirror
through the plane of sun and view read alike while their skies lie on opposite sides.
With the sun overhead the vertical is y and nothing is lost; with it level the vertical
is almost all z, and the network, unable to tell cloud above a point from cloud below,
lit the bases too bright and the tops too dark. On samples drawn from the level-sun view
(`--samples-collide`, 8192 a sun), the sky's error and log2 bias, and the dimmest
quarter's light over the truth:

| Sun's cos | As before | The vertical in the frame as inputs |
| --- | --- | --- |
| 0.9 | 0.116 (+0.05, 1.14) | 0.107 (+0.04, 1.09) |
| 0.3 | 0.163 (+0.12, 1.29) | 0.112 (+0.02, 1.06) |
| 0.03 | 0.215 (+0.16, 1.41) | 0.138 (+0.01, 1.11) |
| 0 | 0.254 (+0.19, 1.57) | 0.155 (+0.06, 1.18) |

The cloud settings at their defaults (+0.21) and the sun's azimuth inputs (+0.18 to
+0.21 whatever they are) had no part in it. The network now reads the vertical along the
stencil's x and z (`view_light`'s last two inputs); held out, the sky's error is 0.107,
0.095, 0.156 and 0.125 (cumulus, three times larger, their sunsets), against 0.104,
0.088, 0.154 and 0.124 for the old form, which knew only the skies it was trained under.

**In the bench**, the network trained on `cu10` (the `cu7` and sunset scenes made anew, 575
in all) against the old one built in, over the clouds of the level-sun view (`horizon`
scratch, 960×540 at 16 frames, the reference at 512): the mean |log2| of the ratio to the
reference, 9-pixel blurred, and its bias.

| Sun | Old | Nodes | Nodes and the vertical |
| --- | --- | --- | --- |
| level | 0.176 (+0.060) | 0.192 (+0.124) | 0.111 (+0.067) |
| 1.7° | 0.093 (+0.030) | 0.145 (+0.074) | 0.091 (+0.024) |
| 30° | 0.068 (+0.032) | 0.068 (+0.043) | 0.061 (+0.025) |

**The sun's shadow kept out of the sky.** With one network for both, the sky's light alone
showed the edges of the sun's shadows across a cloud, sharp where the reference's are
soft: the sky is brightest about the sun, so cloud along the sun's line does dim it, but
over the width of the sun's glow, not of its disc. The point's own optical depths to the
sun and past it are what drew them; the sky's error barely needs them (0.107, 0.095,
0.156 and 0.125 with them, 0.109, 0.095, 0.157 and 0.127 without), while depths along the
world's axes in place of every input of the sun's shadow do not make up for those
(0.123, 0.112, 0.203, 0.166). The network is now a trunk without those two depths, whose
last layer gives the sky's nodes, and a head of 64 for the sun from the trunk's last layer
and the two depths. Held out: sun 0.167, 0.160, 0.255, 0.220 and sky 0.107, 0.096, 0.162,
0.131. In the bench, the level-sun view at a level sun, 1.7° and 30°: 0.092 (+0.042),
0.081 (+0.007) and 0.060 (+0.015), against 0.111, 0.091 and 0.061 from one network.

**The hidden layers' activation.** The split network with each activation in turn, two
seeds, the held-out errors' mean over the four sets: ReLU sun 0.201 and sky 0.123, leaky
ReLU 0.198 and 0.122, ELU 0.198 and 0.119, SiLU 0.197 and 0.119, GELU (tanh) 0.195 and
0.119, softplus 0.209 and 0.125, tanh 0.202 and 0.122. SiLU costs 0.17 ms more of the
network's 5 ms at 1920×1080 (8 runs each, interleaved), and in the bench the level-sun
view does not show its gain: 0.107 and 0.099 (two seeds) at a level sun against ReLU's
0.092 and 0.096, 0.094 and 0.087 at 1.7° against 0.081 and 0.087, 0.057 and 0.060 at 30°
against 0.060 and 0.059. SiLU is built in, with the stencil's nearest levels.

**The stencil's beams kept out of the sky.** Without the two depths the trunk still read
the stencil's density times the beam, and a far cloud's shadow dims those taps all
together. Sky alone, `cumulus-test` from sun cosines 0.01 to 0.03, 0.05 and 0.08: the
reference's light changes smoothly from one to the next, the network's in blotches of up
to half a stop over the turrets, coming and going with the shadows. A trunk without the
beams changes as the reference does. Keeping only the beams of taps above the point
(y > 0 in the stencil's frame) leaves the blotches, as the taps beside and below share
the far shadow; keeping the coarsest two, three or four levels' beams brings them back
in step with what they win. The trunk now reads no beam, and the sun's head reads the
whole stencil, a 64-by-32 chunk per level as the first layer's (its beams alone fit the
same). The sky's light, 9-pixel blurred, over the clouds against the reference:

| sun cosine | with the beams | without |
| --- | --- | --- |
| 0.01 | 0.084 (+0.013) | 0.094 (+0.059) |
| 0.03 | 0.049 (+0.001) | 0.055 (+0.034) |
| 0.05 | 0.060 (+0.003) | 0.069 (+0.041) |
| 0.08 | 0.049 (+0.006) | 0.055 (+0.033) |

The beams told the sky something true: a cloud in a far cloud's shadow at a low sun
sees less of the bright sky about the sun, and without them the light there is a few
hundredths of a stop too bright. Held out: sun 0.171, 0.164, 0.256, 0.227 and sky 0.114,
0.100, 0.181, 0.147, against 0.167, 0.160, 0.255, 0.220 and 0.107, 0.096, 0.162, 0.131.
With the sun, the level-sun view at a level sun, 1.7° and 30° (the same measure): 0.119
(+0.091), 0.095 (+0.052) and 0.067 (+0.025), against 0.104 (+0.058), 0.082 (+0.014) and
0.063 (+0.012). The network's pass at 1920×1080 (interleaved, medians): 4.82 ms before,
5.81 ms with the head's stencil summed as floats, 5.42 ms as half floats, which render
the same (0.0001 of a stop).

**The stencil's nearest levels brought back.** The sky's light from the trunk looked
two-toned across a cloud: broad flat patches, blue where the sky above weighs most and
warm where the sun's side does, with little shading between. The network now reads the
stencil from level 0 (half a transport mean free path) again, 305 inputs, the narrow
taps' beams from their bricks' sun lattice as the samples took them. Held out the same
within the seeds' spread (sun 0.171, 0.162, 0.257, 0.227 and sky 0.115, 0.100, 0.178,
0.150 against level 3's 0.171, 0.164, 0.256, 0.227 and 0.114, 0.100, 0.181, 0.147), but
in the bench the sky's light gains its shading inside the clouds: darker clefts, the
patches graded, most at a low sun. Sky alone against the reference, 9-pixel blurred: at
a sun cosine of 0.447, 0.037 (+0.017) against 0.041 (+0.024); at 0.03, 0.062 (+0.040)
against 0.065 (+0.042). The network's pass at 1920×1080 (6 interleaved runs, medians):
8.4 ms against 5.6.

**Edge highlights in a backlit view.** `presets/edge-highlight.zon` looks within 10° of a
sun 9° high. The network lit the billows' edges inside the cloud's silhouette, in the
sun's light and the sky's alike, where the reference is dark but for its outer rim.

- The march's single scatter matches the reference but for its outer rim, a little dim.
  The highlights are the network's.
- Samples on a grid of the view (`earth render --samples-grid 480`, path-traced truth)
  show the same errors where their own inputs feed the network: the bench feeds it as
  the samples do, and the network's map of those inputs is what is wrong.
- The sky: the trunk saw nothing of how much cloud lies towards the sun, where the
  brightest sky, the glow about the sun, comes from, so it let that glow through thick
  cloud. On the view's samples the centre cloud's sky erred 0.268 (+0.164); the trunk
  given the point's own sun depths again, 0.153 (+0.025); given each level's beams'
  mean weighed by density (in each level's chunk, 315 inputs, now built in), 0.166.
  In the bench the centre cloud's sky erred 0.283 (+0.263), now 0.173 (+0.143), and
  the sunset views' sky 0.089, 0.075, 0.067 and 0.068 (+0.04 to +0.05), now 0.077,
  0.047, 0.058 and 0.060 (+0.01 to +0.02). But as the sun moves the sky's light
  shifts again in patches over the turrets: any input from the sun's beam changes as
  sharply as a shadow's edge, while the glow a cloud hides is many degrees wide and
  the reference's light changes smoothly. The beams of levels 6 to 9 only shift in
  broader, fainter patches and keep less of the gain (sunset 0.084, 0.052, 0.062,
  0.055; centre cloud 0.210). A cone traced towards the sun through the stencil's own
  densities adds nothing (sunset held out 0.177 and 0.147, as without): what the beams
  carry that the stencil does not is the cloud beyond its reach along the sun's line,
  which at sunset may be far enough to hide the sun and little of its glow.
- The sun: across the centre cloud the light past the single scatter errs by regions,
  over half a stop too bright in its thick left part and too dark in its middle, with
  the highlights along their boundaries. The second reference differs from the first
  by 0.007 of the light there; the network by 0.076, the march's single scatter by
  0.088 (its rim). Fitted with half the view's own samples, twelve in a hundred of
  every batch, the network errs on the other half 0.216 against 0.221, the paths'
  noise 0.071: its inputs do not set this light. The samples' optical depths to the
  sun from points about each (14 directions, 0.5 to 16 transport mean free paths) do
  in part: held out sun 0.155, 0.147, 0.224, 0.201 against 0.166, 0.154, 0.246, 0.216,
  and on the view 0.207; their mean transmittance per radius, six inputs, 0.161, 0.151,
  0.230, 0.205 and 0.207. The stencil cannot give that: its pyramid holds density times
  beam, so a tap in air reads no shadow, and the shadow in the gaps beside a thick
  cloud is where its light comes through. Even so the view errs 0.19 with them and its
  own samples: some of what sets this light is still missing. Without the point's own
  density the view's samples err the same (0.216 against 0.217); without the head's own
  depths the bench's sun errs more over the centre cloud (0.385 against 0.323).

The scripts, the sheets and the build before the beams' mean are in
`cache/light_network/edge_highlight`.

**What the highlights are not, and what is left.** The same view's samples and the
held-out sets, the sun's light past its single scatter, as the absolute error over the
truth's sum (the paths' noise alone would leave 0.068, 0.066, 0.074 and 0.079 held out,
and 0.082 on the view's 1024 paths a point, 0.093 measured against a second tracing of
the same points). As built: 0.166, 0.154, 0.246 and 0.216 held out, 0.217 on the view.

- Not the loss: squared error of the logs gives 0.167, 0.154, 0.244, 0.211 and the view
  0.216; over the sum of both squares it is biased dark by a tenth of a stop.
- Not the head's depth or the network's size: the sun from a network of its own, 3 of
  64, 0.158, 0.150, 0.242, 0.211 and the view 0.214; 4 of 256, 0.150, 0.137, 0.223,
  0.202 and 0.203; 6 of 512, 0.148, 0.133, 0.217, 0.195 and 0.205.
- Not too few scenes: the error on the points it was fitted to is 0.162, as held out.
  A quarter of the scenes gives 0.176, 0.179, 0.263, 0.223, half 0.171, 0.161, 0.251,
  0.222.
- Not one network for every view: fitted only to views whose cosine to the sun is over
  0.8, it errs 0.191 on views over 0.98 against 0.208; over 0.95 only, 0.188.
- Not the pyramid's reads: the exact boxes' means give 0.156, 0.150, 0.228, 0.200 and
  the view 0.212; with 4 of 256, 0.145, 0.134, 0.210, 0.186 and 0.200.
- Not a read the samples hold: every walked depth, tap and nearby sun depth given to 4
  of 256 leaves 0.146, 0.135, 0.215, 0.194. The stencil's farthest level adds nothing
  (0.162, 0.156, 0.243, 0.210 without it), the two after it do (0.179, 0.171, 0.259,
  0.229 without 7 to 9). The sun's light for the cloud mirrored through the plane of
  the sun and the view, fitted too: 0.163, 0.152, 0.238, 0.209.
- Not the own depth's sharpness: the sun depth blurred about the point (the mean over
  14 directions at 4, 8 or 16 transport mean free paths) read in its place errs more,
  and given beside it gains nothing on the view.

What the samples do show:

- Views towards the sun are fitted twice as badly as the rest once the noise is taken
  out: 0.208 (noise 0.045) where the cosine is over 0.98 against 0.145 (0.083) under
  0.5.
- In those views the lit edge overshoots. Where the point's true depth to the sun is
  under 0.05 the network's light is 0.43 of a stop too bright in the sum (median 0.54,
  a tenth of the points over 1.8 stops), under 0.1, 0.24; in views over 60° from the
  sun's line, none. The head reads log(1 + share depth), which hardly moves under a
  depth of 1, while towards the sun the light past the single scatter falls to nothing
  there. Given exp(-depth), log(depth + 0.02) and exp(-depth / 4) as well, the bias is
  0.07 and held out 0.160, 0.149, 0.234, 0.209; the scatter stays (0.49 against 0.65).
  Those points hold 2% of the view's light.
- Neighbours on the view's grid, 4 pixels apart, differ in true light by 0.62 rms in
  the log beyond the noise; the network follows them at a correlation of 0.86 and
  leaves 0.31. Deep in the cloud (depth to the sun over 10) they differ by 0.33 and
  it leaves 0.26.
- The view's inputs do not carry what is left from one part of the cloud to the next.
  With half the view in blocks of 32 grid points given in every batch, 4 of 256 fits
  the given blocks to 0.024 over cells of 8 (noise 0.014, against a second tracing)
  and errs 0.091 on the others, as without them (0.083).
- Reads along the view's own line past the point (the transport depth, the density and
  the sun's beam out to 11 distances, and the lit cloud seen through the rescaled
  medium; `sample_lines.patch`) are the only ones that carry over: what the network
  leaves, fitted on the given blocks from them alone, takes the others from 0.209 to
  0.188 a point; the same reads along the stencil's z take them to 0.255.

In the render, inside the centre cloud (the bands are differences of Gaussian blurs of
the log image):

- The sky before the beams' mean had twice the reference's contrast from 2 to 16
  pixels (0.037 against 0.016 at 4, 0.051 against 0.026 at 8) and bright lines on 0.158
  of the inside where the reference has them on 0.089: the highlights. As built, 0.021
  and 0.029, and lines on 0.095. But only 0.41 of its lines are the reference's.
- The sun's contrast matches the reference's in every band from 4 pixels; its detail
  correlates 0.79 to 0.84 from 8 to 32 pixels.
- The light network on the same view draws half the reference's lines in the sky (0.048),
  0.06 of them the reference's: it shows no highlights because it shows no detail.

Hu et al. 2023 and Kallweit et al. 2017 report no such highlights; both err most in
back-lit views (MRPNN's RMSE 2.3 times its side-lit one). Three of their choices bear
on it. Kallweit et al. trace every bounce past the first with the phase function's
peak chopped off and the density reduced, so their network never fits the peak's
multiple scattering; here the truth keeps the whole phase function, and the sphere
light's march, which adds that light by `forward_series` along the view, is not the
view network's. MRPNN marches each level's transmittance anew through that level's
blurred density with the extinction divided by 1.73 a level, so a deep cloud's shadow
stays graded at every level; here every level holds exp(-share depth) of the exact
depth. And they read 192 taps (32 of them along the light's ray, the rest in a frame
on the view) and 225 a level against 14. MRPNN names one failure of blurred levels:
broken cloud reads as whole, thinner cloud and comes out too bright; they propose the
density's variance as a further read.

**The sun's arrivals in its head.** The head now also reads the sun's beam at the point,
exp(-depth), and the beam times the depth: the chances that the sun's light arrives
after no scatter and after one, which need no constant and tell small depths apart.
Fitted with the whole network over two seeds they take the lit edge's bias in held-out
views towards the sun (true depth under 0.05) from 0.43 and 0.37 of a stop to 0.10 and
0.18; exp(-depth), log(depth + 0.02) and exp(-depth / 4) reach 0.07 and 0.09, a third
and a fourth arrival no better (0.05 and 0.20, 0.15 and 0.19). A whole refit moves the
sky too, by its seed alone (the centre cloud's sky in the bench 0.167 against 0.138), so
the built weights keep the trunk and the sky of the weights before and refit only the
head (`refit_sun_head.py`): the sky renders the same, held out the sun errs 0.162,
0.149, 0.240, 0.208 against 0.166, 0.154, 0.246, 0.216, and the lit edge's bias is 0.25
(0.09 from 0.05 to 0.1, from 0.24), on the view 0.32 from 0.53. In the bench the centre
cloud's inside hardly changes (its detail from 8 to 32 pixels correlates 0.80, 0.83 and
0.86 with the reference's against 0.79, 0.81 and 0.84), and its lit rim stays 0.16 of a
stop too dark over all, as the march's single scatter leaves it. The head's weights from
the arrivals are floats beside the depths', the arrivals unscaled.

**The sun's true transmittance at the taps (not built).** A tap's beam is through the
rescaled medium, exp(-share depth), as flat under a depth of 1 as the point's own depth
input was. A narrow tap reads its own density and beam, so its true transmittance is the
stored beam to the power 1 / share, and the samples serve as they are; 5 of the 10
levels are narrow for over half the points, up to 9. The head given density times the
true transmittance per tap beside what it reads, three seeds (`e15.py`), held out:

| the head also reads | sun, the four sets | views towards the sun | lit edge's bias there |
| --- | --- | --- | --- |
| nothing more (as built) | 0.163, 0.152, 0.242, 0.210 | 0.187 | 0.24, 0.13, 0.13 |
| narrow taps | 0.158, 0.147, 0.235, 0.206 | 0.180 | 0.15, 0.25, 0.10 |
| narrow taps, without the density | 0.157, 0.145, 0.234, 0.206 | 0.177 | 0.16, 0.16, 0.16 |
| narrow taps, and times the depth | 0.159, 0.146, 0.234, 0.210 | 0.180 | 0.30, 0.03, 0.16 |
| every tap | 0.156, 0.144, 0.234, 0.202 | 0.176 | 0.25, 0.21, 0.06 |
| wide taps only | 0.160, 0.149, 0.241, 0.209 | 0.185 | 0.25, 0.24, 0.09 |

The sun's error falls 3 to 4%, 6% in views towards the sun, nearly all of it from the
narrow taps; the lit edge's bias and the edge-highlight view's samples (0.090 over 8-pixel
cells as built, 0.084 to 0.087 with the taps') stay within the seeds' spread. The taps'
rescaled beam is not what lights the billows' edges. A wide tap's value here is the same
power of its box's mean beam, not the mean of the true transmittance over the box, which
the pyramid does not hold: that would take a third value in the pyramid and new samples.

**A stock MRPNN on the same samples (sun only).** To see whether the highlights are this
network's own, MRPNN (Hu et al. 2023) was fitted to the same points and traced light:
`python/clouds/light_network/mrpnn.py`, its stencil read by `shaders/clouds/mrpnn.slang`
into the samples (388 more values a sample). Its repository holds no training code, only
the inference kernel and weights, so the network is the kernel's (three streams of
density, scaled transmittance and phase through squeeze-and-excitation layers, 49,673
weights, the same count) and the fit the paper's: MSE of log(1 + light), Adabound from
0.001 to 0.1, batches of 64, 250k steps, no weight decay (the paper names none). What had
to be chosen:

- Its unit, a voxel of its 256³ volume, is a voxel of the first cascade's bricks (8 m)
  wherever the point lies: 192 taps out to 115 voxels about the point in a frame of the
  view with a random roll, and to 116 along the line to the sun.
- A tap's density mip is a box's mean, from the pyramid where a brick is no wider than
  the box and over the cascade's voxels below that.
- Its transmittance volumes, marched through each mip of the density at an extinction
  1.73 times less per mip, are here exp(-depth / 1.73^mip), the depth a mean of 8 walks
  through the bricks over the mip's cell. Taps in air keep their shadow, as the kernel's.
- Its phase table is of the droplets' phase past the first scatter; g and the albedo are
  constants.
- Its target is ours already: the light past the point's single scatter towards the view.

The cu10 scenes' points were read again, one frame each (0.9997 found at the same place),
and joined to their traced light. Held out, the sun errs 0.173, 0.168, 0.263 and 0.234
against the view network's 0.162, 0.149, 0.240 and 0.208.

On the edge-highlight view, 8 traced passes of a grid 960 across, the networks at the
same points (`cache/light_network/edge_highlight/mrpnn`: `stills.py`, `judge.py`,
`stills960`): per point both err 0.200. Over the centre cloud's inside:

| | view network | MRPNN |
| --- | --- | --- |
| error (log2 bias) | 0.279 (+0.01) | 0.426 (-0.17) |
| detail at 4, 8, 16 pixels: contrast over the traced's | 1.09, 1.03, 0.94 | 1.64, 1.46, 1.17 |
| the same detail's correlation with the traced's | 0.67, 0.80, 0.86 | 0.50, 0.61, 0.67 |
| bright lines over 0.1 in log (the traced: 0.122 of the inside) | 0.138, half in the traced's places | 0.267, a third |

MRPNN draws the billows' edges inside the cloud too, brighter and in more places, with
streaks along the cloud besides. A different stencil, network and loss, fitted to the same
light, end at nearly the same error and the same kind of fault: it is not this network's
form that lights the edges. The stills are of the light past the single scatter at the
view's first collision, not the bench's frames; MRPNN does not run in the bench.

**Which light draws the false highlights, and whether its inputs could tell them.** A
highlight here is a bright line: a pixel whose log light, blurred over 1.5 pixels of a
frame 1920 across, stands over its blur over 6 by more than a threshold (0.1 unless
said). In the bench's frames of the view (`e18.py`; the centre cloud's inside, where the
sky's light is 0.43 of the whole and the sun's single scatter none), the built network
against the reference, beside a second reference:

| | sun | sky | sun and sky |
| --- | --- | --- | --- |
| the second reference's error, the network's | 0.240, 0.223 | 0.034, 0.138 | 0.137, 0.146 |
| contrast's correlation with the reference's: second, network | 0.69, 0.65 | 0.98, 0.54 | 0.82, 0.68 |
| lines: reference, network (share of the inside) | 0.120, 0.111 | 0.015, 0.023 | 0.027, 0.039 |
| of the lines the reference shares: second's, network's | 0.54, 0.50 | 0.88, 0.08 | 0.63, 0.32 |
| network over reference at its false lines (stops) | +0.13 | +0.58 | +0.35 |
| lines over 0.2: reference, network | 0.020, 0.026 | none, 0.006 | 0.002, 0.009 |

The sun's lines are placed as well as a second tracing of the frame places them; what it
gets wrong is their strength, the reference's lines it misses being 0.56 of a stop too
dark. The false highlights are the sky's: lines the reference does not have at all, over
half a stop too bright. The stills (`e17.py`, every cloud's inside, a tracing's two
halves of 4 passes against each other) say the same: the sun's contrast correlates 0.79
with a half's against 0.82 between the halves, and shares 0.58 of its lines as a half
does; the sky's 0.62 against 0.88, 0.39 against 0.66, 0.36 of a stop too bright at its
false lines.

Whether the reads could tell a real line from a false one, on the view's samples with
their view lines (`e16.py`, `e19.py`; a linear sorter fitted on half the view's blocks,
its AUC on the others): the sun's from the network's inputs 0.68 to 0.72, where the
traced light at the point itself sorts them 0.69; the sky's from the trunk's inputs 0.69
to 0.71, and no more with the own sun depths and every tap's beam (0.68 to 0.71), the
whole depths along 26 directions (0.70 to 0.74) or the view's line onward (0.70 to 0.71). A real
sky line's point has less cloud towards the sun than a false one's (own depth 20 against
40, the mean beam of level 8 0.22 against 0.12), but no read sorts them better than 0.71.

Twins (`e21.py`): for each point on a false sky line, its 16 nearest among 2 million
training points in the trunk's scaled inputs, every light taken under the view's sky.
The twins lie as near as a held-out point's own (0.39 against 0.34 rms an input), the
network is right on them (-0.03 of a stop), and their traced light is 0.31 of a stop
over the view's points', which the network overshoots by 0.34. That read as a quantity
the trunk lacks. It is not one (`twinlab.py`, `e22.py` to `e32.py`):

- Two thirds of it is the sun's height, which the trunk reads and a nearest-neighbour
  search over 173 inputs does not hold to: the twins' suns stand at 0.06 (median, -0.03
  to 0.22) against the view's 0.158, and the twins' excess is all from the horizon under
  the sun and the rings about it (0.53 of the points' light there against 0.76; none
  away from the sun). Twins drawn only from suns 0.12 to 0.2 high are 0.10 over the
  points; twins by the trunk's last layer among those, 0.21 (the sun's side 0.40).
- No read the samples hold closes the rest. Those last twins matched besides on the own
  depth to the sun (0.24), the depth past (0.21), nearby points' depths to the sun (mean
  0.22, least 0.23, true transmittance 0.19), the whole depths along 26 directions
  (0.36), or the stencil's density per level (0.24) stay as far; on the logs of the
  levels' mean beams, 0.14.
- No setting of the scene does. The view's clouds differ from every training scene's in
  edge thinning (156 m against none), billow detail (0.5 against 1), the wisps' depth,
  falloff and period, the bases' spread, blend and softness, the air's shadows, aerial
  perspective and the sky's side. Traced again on a grid 480 across with each put as the
  training's, and all the clouds' at once (`e31.py`): the network over the paths at its
  own sky lines +0.30 to +0.34 against +0.31, the sky's error 0.098 to 0.130 against
  0.104.
- The view is an ordinary scene to the network. Per point over its inside, log traced
  against log network under the view's sky: slope 0.88 to 0.95, correlation 0.90 to
  0.95, 0.17 to 0.23 of a stop left; 56 held-out scenes, slope 0.83 to 1.12, 0.09 to
  0.32 left (`e32.py`). The training scenes' own offsets on the sun's side, over points
  the last layer takes for alike with the view's, deviate 0.11 (-0.33 to +0.18); the
  view's is -0.40 (`e30.py`).

What the twins measured is then mostly the choice of the points: pixels where the
network's light peaks against its surroundings are, by the scatter any scene leaves,
pixels it overshoots (the traced's own lines the network misses stand the other way,
-0.08). What is the view's own is at the billows' scale: on the grid the network's
sky contrast is 0.097 against the traced's 0.081 and correlates 0.72, so a pixel's
contrast in the network is worth 0.6 of itself in the paths, while point by point over
the whole view the same slope is 0.9. Whether held-out scenes show that too needs
grids of them; the training samples are scattered points.

**The cloud behind the point.** Droplets scatter forwards, so the sky's light a thin billow
edge sends towards the camera is mostly the sky straight behind it, passed on. Nothing the
network read told an edge before open sky from one before more cloud: the stencil's taps
are boxes about the point, and the line behind it is a sliver of each. The network now also
reads the optical depth d of the cloud behind the point along the view as exp(-d) and
d exp(-d), the chances that light from behind arrives after no scatter and after one (317
inputs). The samples walk it from the point (`ONWARD`, as deep as the view's limit and
past it as a walk overshoots); the bench's march keeps the view's transmittance at each
point it lists and marches on behind the last until the transmittance has fallen by the
view's limit again, so the depth costs no walk of its own. The cu10 scenes' points were
read again for it (`samples/onward`, 0.99 or more found per scene).

Held out, two seeds, against the same fit with the two inputs at nothing:

| | sun, the four sets | sky, the four sets |
| --- | --- | --- |
| without | 0.164, 0.152, 0.236, 0.210; 0.162, 0.150, 0.238, 0.208 | 0.106, 0.091, 0.144, 0.122; 0.105, 0.091, 0.144, 0.127 |
| with the cloud behind | 0.146, 0.128, 0.224, 0.189; 0.145, 0.126, 0.222, 0.191 | 0.082, 0.075, 0.117, 0.095; 0.083, 0.074, 0.125, 0.094 |

On the edge-highlight view's grid (`e33.py`), every cloud's inside, the sky as built against
the two seeds: error 0.104 (+0.062) against 0.089 (+0.035) and 0.090 (+0.016); contrast 0.097
against 0.085 and 0.082 (the traced 0.081), its correlation 0.72 against 0.75 and 0.76; at
the network's own bright lines it was 0.31 of a stop over the paths, now 0.14. Over the rims
the sky errs 0.157 against 0.091 and 0.092, the sun 0.195 against 0.160 and 0.152. In the
bench (`e34.py`, the centre cloud's inside), the sky's contrast correlates 0.68 and 0.67 with
the reference's against 0.55, a fifth of its bright lines are the reference's against a
twelfth, and it overshoots at its false ones by 0.25 and 0.34 of a stop against 0.56; its
error 0.098 and 0.133 against 0.130, still a tenth of a stop bright where the grid's points
are nearly unbiased. The sun's light there changes within the references' own spread. Seed 0
is built (`onward_centre.png`: the sky alone and with the sun, reference, before, after).
The march, the network and the gather take 0.18 ms more at 1920x1080 (6 interleaved runs,
medians: 11.13 against 11.31 ms). Not checked: that the march's depth behind a point matches
the walk's the samples took, beyond the bench's error falling as the samples' does.

**Sharp reads dropped, to compare by eye.** The network's shading looks finer than the
reference's, in shadow most. Three of its reads are one point's or one line's, as sharp as
the cloud's own detail: the point's density, and in the sun's head the logs of the depths
to the sun and past it (the head keeps the arrivals, which fade in shadow of themselves).
A fit without them (an option since replaced by `--blur`, below), a dropped input's scale
left at nothing so that the weights themselves keep it out. Held out (seed 0), sun and sky over the four sets:

| fitted without | sun | sky |
| --- | --- | --- |
| nothing (built) | 0.146, 0.128, 0.224, 0.189 | 0.082, 0.075, 0.117, 0.095 |
| the density | 0.145, 0.126, 0.221, 0.192 | 0.081, 0.074, 0.116, 0.095 |
| the depth to the sun | 0.150, 0.130, 0.228, 0.199 | 0.080, 0.073, 0.118, 0.094 |
| both depths | 0.150, 0.130, 0.223, 0.198 | 0.079, 0.074, 0.119, 0.098 |
| the density and both depths | 0.150, 0.126, 0.222, 0.192 | 0.081, 0.074, 0.117, 0.098 |

None costs more than the seeds differ by. Nor does any show in the measures: on the view's
grid the sky's contrast is 0.079 to 0.085 against the traced 0.081 whichever is dropped,
and in the bench the centre cloud's sun contrast is 0.111 to 0.130 against the reference's
0.103 (`e37.log`, `e38.log`), the sky's moving though no drop of a depth touches what the
sky reads: a refit's own spread.

**The same reads blurred, built in to compare by eye.** In place of dropping them, the
network may read the point's density and its depth to the sun blurred over a transport mean
free path, the length over which light that has scattered often is smooth: the mean density
over the point and the 14 taps of the stencil's level 1, and the depth, as its input, of the
mean over them, weighed by density, of the beam through the rescaled medium
(`view_blurred`, from the stencil the network reads anyway; the sampler writes them as
`BLURRED`, and the cu10 points were read again, 0.97 or more found a scene). Both blurs are
inputs of every fit (319), the depth's the head's alone; `train_view.py --blur` leaves the
scale of whichever of a read and its blur the fit goes without at nothing, so that the
weights alone say which is read. The depth past the point has no blur and goes with the
depth to the sun; the arrivals stay the point's own. Held out (seed 0):

| blurred | sun | sky |
| --- | --- | --- |
| nothing, refitted | 0.145, 0.127, 0.218, 0.193 | 0.080, 0.072, 0.116, 0.103 |
| the density | 0.144, 0.127, 0.221, 0.194 | 0.083, 0.073, 0.121, 0.097 |
| the depth to the sun | 0.147, 0.128, 0.223, 0.195 | 0.081, 0.075, 0.121, 0.101 |
| both | 0.148, 0.128, 0.225, 0.193 | 0.081, 0.074, 0.121, 0.098 |

Again within the seeds' spread, and again nothing in the measures: on the view's grid the
sky's contrast is 0.075 to 0.086 against the traced 0.081 and the sun's 0.247 to 0.255; in
the bench the centre cloud's sun contrast is 0.111 built and 0.114 to 0.121 blurred, the
reference's 0.103 (`e39.log`, `e40.log`). The three fits are built in beside the default
(its weights widened, the blurs at nothing), picked by `view_network_blurred_density` and
`view_network_blurred_sun_depth`. The network's pass takes 0.14 ms more at 1920x1080 for
the blurs and the stencil read before the first layer (6 interleaved runs, medians: 8.44
against 8.58 ms).

**How far a "transport mean free path" is.** The stencil's unit is the transport mean free
path at the medium's whole extinction, a density of 1, and the cloud's density is about
0.03: the path light really travels between turns is some 30 times the unit. A voxel of
the first cascade is 1.5 units, so the stencil's levels lie 0.33, 0.67, 1.3, 2.7 and 5.3
voxels out (the narrow ones there) and then 11 and on, and light that has scattered often
is smooth over about 20 voxels. The blur above, over level 1, is over two thirds of a
voxel: next to none, which is why it showed nothing. It is not a test of blurring over the
length the light is smooth over.

**Narrow taps over their boxes (`view_network_box_taps`).** A narrow tap wider than a voxel
reads the mean of the cloud over its box at the middle of each of 2 cells an axis, 8 reads
of the density and of the lattice's beam, in place of one at the tap (`stencil_reads_of`;
a box within a voxel keeps the one read, a voxel's mean already). The cu10 points were read
again so (`samples/box`: the stencil, the depth behind and the blurs). Held out (seed 0):
sun 0.138, 0.122, 0.213, 0.181 against 0.145, 0.127, 0.218, 0.193 for the same fit on the
taps' own reads, sky 0.079, 0.071, 0.120, 0.095 against 0.080, 0.072, 0.116, 0.103: the
sun's error 2 to 6% lower, the first of these changes of input to move it. On the view the
measures stay where they were (`e41.log`, `e42.log`: on the grid the sky's contrast 0.081
against the traced 0.081, the sun's inside error 0.229 against 0.241; in the bench the
centre cloud's sun contrast 0.112 against 0.111 built and the reference's 0.103). The fit
is built in and picked by the setting; the network's pass takes 24.95 ms against 8.69 at
1920x1080 (6 interleaved runs, medians), the taps' reads eightfold. Its kernel is its own
(`view_network_points_boxed`): with both ways of reading in one kernel the tap's own read
ran 2 ms slower even compiled apart, and now runs as before (8.69 against 8.47 ms, the
0.2 the blurs').

The blur and box settings are gone from the bench; their fits are kept in
`cache/light_network/edge_highlight/old_checkboxes`.

**Which reads carry the fine detail.** On a grid of the edge-highlight view 480 points across,
traced at 256 paths a frame (2048 a point after the frame's 64 each), each group of the
default network's inputs blurred over the grid alone, the network run again on the blurred
inputs, and its fine detail measured: the rms of the log light less its Gaussian blur over
the covered grid, in stops, with the paths' noise taken out of the traced light's and of the
network's error through the same high pass (`cache/light_network/mips/fine/fine.py` measures
it for whole networks; the per-group probe was the same with the groups blurred). Over a blur
of 1 grid pixel (4 of 1920) the network's sun holds 0.438 of fine detail against the traced
0.381, 0.326 against 0.264 in the shadowed half; its sky 0.143 against 0.129. Blurring the
point's depth to the sun takes the sun's to 0.31, but that detail is the light's own: the
fine error rises from 0.209 to 0.336. The reads whose blur lowers the fine error are the
narrow stencil levels' density taps, level 4 most (0.209 to 0.200; 0.181 to 0.165 in the
shadowed half), then 3 and 2, and for the sky levels 0, 2 and 4; the wide levels' beams carry
real detail (blurring level 7's raises the error to 0.264). Blurring levels 3 and 4 together
brings the sun's fine detail to 0.391, near the traced. Those are the taps that read one
voxel for boxes 2.7 and 5.3 voxels wide; levels 5 on read the pyramid, filtered to their box.

**Narrow taps from the bricks' mips (`view_network_mip_taps`).** Each slot keeps its brick's
mips: the mean of the density and of the density times the lattice's beam over cubes of 2 and
4 voxels (`brick_mips`, 72 words a slot, 302 MB for the pool; `mip_bricks`, 0.72 ms a frame on
the view). A narrow tap wider than a voxel reads between the two levels about its box's width
of the cloud at the tap, the mips and the pyramid's first level, whose cells are 1, 2, 4 and
8 voxels wide (`box_reads_in`), as wide taps read the pyramid; a brick without a slot gives
its cell of the pyramid. On the cu10 points read again (`samples/mips`, 0.97 or more found a
scene) levels 0 and 1 are unchanged, levels 2 to 4 vary 10 to 35% less and track the 8-read
box means (correlation 0.97 to 0.98) within 5% of their mean. Held out, seeds 0 and 1:

| narrow taps | sun | sky |
| --- | --- | --- |
| at the tap | 0.147, 0.127, 0.222, 0.191 / 0.145, 0.127, 0.224, 0.190 | 0.079, 0.074, 0.118, 0.097 / 0.080, 0.073, 0.118, 0.098 |
| from the mips | 0.141, 0.124, 0.216, 0.183 / 0.139, 0.123, 0.215, 0.185 | 0.079, 0.072, 0.122, 0.093 / 0.077, 0.071, 0.121, 0.094 |

The sun's error is 3 to 4% lower in every set and seed, the sky's the same. On the view's
grid (`fine.log`) the sun errs 0.148 against 0.161 and its fine error is 7 to 8% lower at
every scale and in both halves (0.194 against 0.209; 0.167 against 0.181 in the shadowed
half), the sky's 4%, the fine detail matching the traced better (correlation 0.89 against
0.88). The amount of fine detail is not less: 0.433 against 0.438, the traced 0.381. Refitted
on filtered taps, the network draws its detail more nearly where the light has it, from the
reads that do carry it, chiefly the point's depth to the sun. Seed 0 is built in. The
network's pass takes 13.35 ms against 8.60 at 1920x1080 (6 interleaved runs, medians), in its
own kernel (`view_network_points_mips`); the default pass runs as at the last commit (8.79
against 8.97, interleaved). `cache/light_network/mips/view/sheet.png`: reference, default
and mip taps.

**The stencil from level 2.** Levels 0 and 1 lie within a voxel of the point, a third and
two thirds of one out in the first cascade, and read the cloud there: next to copies of the
point's own density. The network now reads the stencil from level 2 (`VIEW_FIRST_LEVEL`, 259
inputs), every built-in fit refitted (`cache/light_network/mips/level2`; the one blind to the
cloud behind by `train_view.py --without-behind`, those inputs' scales at nothing). Held out,
seeds 0 and 1, all within the seeds' spread of level 0's: taps at the point sun 0.146, 0.128,
0.230, 0.192 / 0.144, 0.127, 0.217, 0.190, sky 0.080, 0.073, 0.119, 0.096 / 0.080, 0.073,
0.123, 0.098; from the mips sun 0.141, 0.122, 0.214, 0.185 / 0.141, 0.121, 0.217, 0.184, sky
0.079, 0.071, 0.118, 0.095 / 0.077, 0.071, 0.120, 0.097. On the view's grid (`fine_level2.log`,
seed 0 each) the fine detail is as much as before, 0.439 and 0.438 against 0.442 and 0.433
(traced 0.381); the fine error moves by less than a hundredth, the taps at the point's sun
0.211 to 0.204 and the mips' 0.194 to 0.196, both skies a little lower. In the bench the
centre cloud's inside comes out a little brighter, as without the near levels before
(`view/sheet_levels.png`). The network's pass takes 6.51 ms against 8.42, and 11.25 against
13.10 with the mips (6 interleaved runs, medians, the level-0 build kept in
`cache/light_network/mips/level0_build`).

**Boxes four times as wide (`view_network_wide_boxes`).** With the mips, every tap's box
four times as wide as the tap lies far (`STENCIL_WIDE_BOXES`), the pyramid's taps' too, so
that a box never narrows outwards: in the first cascade level 2's box is 5.3 voxels and the
rest read the pyramid. The cu10 points read again (`samples/wide`, its job list rebuilt from
`samples/gen10/all.txt`, 0.97 or more found a scene) vary 25 to 95% less than at one width,
the far levels' means falling as their boxes take in the clear air about the clouds. Held out
(seeds 0 and 1) the sun errs 0.162, 0.140, 0.244, 0.210 / 0.159, 0.138, 0.237, 0.205 against
one width's 0.141, 0.122, 0.214, 0.185, the sky 0.087, 0.081, 0.138, 0.108 / 0.088, 0.080,
0.135, 0.108 against 0.079, 0.071, 0.118, 0.095: some 14% and 12% worse. On the view's grid
(`fine_wide.log`) the fine detail is no less, the sun's 0.448 against 0.438 (traced 0.381), and
its fine error is higher, 0.222 against 0.196; the sky's 0.089 against 0.075. However wide the
stencil's boxes, the network keeps as much fine detail: it takes it from the point's own reads,
the depth to the sun first, not from the stencil. In the bench the centre cloud's inside comes
out brighter (`view/sheet_wide.png`). The network's pass takes 8.9 ms against 14.5 at one width
and 8.35 with the taps at the tap (6 interleaved runs, medians; this session's machine runs
some 2 ms slower than the last's, the level-0 build 10.66 against 8.38).

**The depth to the sun filtered (`view_network_filtered_sun_depth`).** With the mips, the
point's own depth to the sun replaced by one filtered over a transport mean free path at the
cloud's density about it (`filtered_sun_depth`): the mean beam through the rescaled medium
over a box `1 / (graph_transport() * density)` wide, the density the pyramid's first level at
the point, read from the mips or the pyramid as a tap's box is; the depth past the point what
is left of the whole ray's, and the head's arrivals from the filtered depth. The box is some 20
voxels in thin cloud and 2 in dense; in the first held-out scene the filtered depth's middle
80% spans 3.1 to 8.1 against the point's 0.45 to 14.8, the logs correlating 0.35. The sampler
writes it (`FILTERED`), and the cu10 points were read again (`samples/filtered`, the stencil
there the mips' own). Held out (seeds 0 and 1) the sun errs 0.149, 0.129, 0.241, 0.211 /
0.150, 0.130, 0.242, 0.205 against the point's own depth's 0.141, 0.122, 0.214, 0.185, the sky
0.078, 0.071, 0.119, 0.093 / 0.077, 0.072, 0.128, 0.094: the sun 6 to 14% worse, the sky the
same. On the view's grid (`fine_filtered.log`) the sun's fine detail is 0.429 against 0.438
(traced 0.381) and its fine error 0.201 against 0.196. Neither the stencil's boxes nor the
depth's filter take the fine detail down: its energy is the traced light's and the network's
fine error's together (0.438² = 0.192 against 0.381² + 0.196² = 0.183), the network's error
changing from point to point and no input of it carrying the excess. In the bench the centre
cloud's top comes out brighter and softer (`view/sheet_filtered.png`). The network's pass
takes 11.95 ms against 11.22 with the point's own depth (6 interleaved runs, medians).

**The network's light averaged over a mean free path (`view_network_average`).** Since the
excess is the network's own error changing from point to point, the light itself is
filtered: each frame the network reads a point drawn evenly within a ball one mean free path
across about the march's point, at the cloud's mean density there (the pyramid's first
level), and the frames' light is the average (`averaged_point`; the march's point where the
drawn one is air). The light past the single scatter is smooth over a mean free path: the
second scatter's light at a point is gathered over its first. In thin cloud the ball is some 3
voxels across; no refit, any built-in network. Measured on the image itself
(`cache/light_network/mips/average`, `image_fine.py`: two renders of each, seeded 1000 frames
apart, so that the products of their high passes cancel the paths' and the march's noise; the
reference at 256 frames each, the networks at 64), the rms of the log luminance less its blur,
in stops, over the centre cloud's inside:

| blur | reference | default | averaged | mip taps | mip taps, averaged |
| --- | --- | --- | --- | --- | --- |
| 2 px | 0.038 | 0.043 (error 0.041) | 0.035 (0.036) | 0.037 (0.036) | 0.032 (0.035) |
| 4 px | 0.069 | 0.087 (0.062) | 0.075 (0.054) | 0.078 (0.054) | 0.071 (0.051) |
| 8 px | 0.130 | 0.151 (0.092) | 0.139 (0.085) | 0.142 (0.084) | 0.134 (0.080) |
| 16 px | 0.224 | 0.231 (0.128) | 0.222 (0.122) | 0.226 (0.118) | 0.220 (0.114) |

Inside the backlit centre cloud, where the shading looked too fine, the averaged light has
about the reference's fine detail and less fine error, mip taps and the average together the
least. Over every cloud of the view, which their lit edges weigh most, the network's fine detail
was already the reference's (0.104 against 0.105 at 2 px) and the average takes some real
detail off the edges (0.097; the error 0.040 to 0.043). In the image the centre cloud's sunward
top glows a little more (`sheet_average.png`). The network's pass takes 8.24 ms against 8.04
(6 interleaved runs, medians); off, its branch costs nothing (7.55 against 7.55 with it cut
from the shader).

The mip taps, the wider boxes, the filtered depth to the sun and the network that reads
nothing behind the point are gone from the bench, with the bricks' mips; their fits are kept
in `cache/light_network/mips/level2` and the code in `cache/light_network/mips/before_cleanup.diff`.
The network reads the cloud behind the point and its light is averaged over a mean free path
by default.

**Where the network's pass goes.** Copies of the build, each with one piece cut from its
shaders (`cache/light_network/cost/make.py`; their light is wrong, only their time is read), at
1920x1080 on the edge-highlight view, the medians of the first 3 of 5 interleaved rounds (the
last two ran some 1.5 ms slower throughout):

| cut | ms | saved |
| --- | --- | --- |
| nothing | 8.00 | |
| the average | 7.51 | 0.5 |
| SiLU, for ReLU | 7.69 | 0.3 |
| the narrow taps (levels 2 to 4 in the first cascade: a brick walk, a lattice and a density read each) | 4.22 | 3.8 |
| the pyramid's taps | 6.95 | 1.0 |
| every tap | 2.85 | 5.1 |
| the sun head's matrices from the stencil | 6.64 | 1.4 |
| the sun head's depths and arrivals, summed as floats | 7.88 | 0.1 |
| the inputs' means and scales | 7.79 | 0.2 |
| the sky nodes' radiance loads | 7.73 to 8.13 | none |
| the sky's light | 9.31 to 9.71 | none (slower) |

The taps are two thirds of the pass, the narrow ones half of it: 42 taps each walking into its
brick, apart from the wave's others. The trunk and heads on the tensor cores take under 3 ms.
Over the network's history the pass grew most where the nearest levels came back (5.6 to 8.4
ms), less where the sun's head took the whole stencil (4.82 to 5.42), the sky's split with SiLU
(0.17), the cloud behind (0.18) and the average; the stencil from level 2 took back 1.9 ms.

**The narrow taps' cost, split.** The same cut copies (`cost/split.py`, 4 interleaved rounds, a
session whose whole pass ran 9.5 ms): without the narrow taps 5.1 ms; with their brick's lookup
alone 6.1; without their lattice 7.1, of which the walks to the sun from solid bricks, which
have no lattice, are 0.4; without their density read about 8.2. Of their 4.4 ms the lattice
takes about 2.4, the density 1.2 and the lookup 1.0. Holding the last narrow tap's brick and its
table word for the next tap in the same brick saves nothing (9.53 against 9.48 ms; the image
differs from the build before only as two renders of one build do, 1.9% of the light on half the
pixels, the march's lists' order being free).

**The stencil from level 3.** Level 2's 14 narrow taps dropped (230 inputs, refitted on the same
samples, `cache/light_network/mips/level3`). Held out within the seeds' spread: sun 0.147,
0.127, 0.227, 0.196 and 0.148, 0.127, 0.225, 0.191 against level 2's 0.146, 0.128, 0.230, 0.192
and 0.144, 0.127, 0.217, 0.190; sky 0.081, 0.075, 0.122, 0.097 and 0.079, 0.072, 0.122, 0.094
against 0.080, 0.073, 0.119, 0.096 and 0.080, 0.073, 0.123, 0.098. Seed 1, as good or better in 7
of the 8, is built in. On the edge-highlight view, averaged, both seeds of each (two renders of
64 frames each against the reference's two, 9-pixel blurred, over the covered pixels): level 2
0.157 (-0.009) and 0.163 (+0.020), level 3 0.177 (-0.003) and 0.157 (-0.016); the two levels
differ in patches of up to 0.3 stops inside the large clouds as refits do. The centre cloud's
fine detail at a 4-pixel blur is 0.070 against the reference's 0.069 and level 2's 0.075
(`image_fine_level3.log`, `sheet_level3.png`). The network's pass takes 7.96 ms against 9.64
(6 interleaved runs, medians).

**Narrow taps from the bricks' mips, a texture (`view_network_mip_taps`).** The narrow taps'
lattice and density reads made one filtered sample. Per slot, at the brick's lattice points (5
along an edge, 2 voxels apart, its corners among them), the mean density over the cube of 2
voxels about each and that times the sun's beam at the point, an rg16f texture laid out as the
voxels' pool (`brick_mips`, 500 MB at the pool's million slots). The lattice's kernel makes them
beside its depths: the brick's 729 samples into shared memory, a [1,2,1] tent over the 27 about
each point (the 2-voxel cube's mean of its voxels' middles, read between the samples), cut at the
brick's faces, past which the neighbours' samples lie, so that two bricks may part slightly at
the face they share. A narrow tap (`mip_reads_in`) finds its brick and takes one sample between
the points, blended for boxes wider than 2 voxels towards the pyramid's first level by the log of
the width; a brick without a slot reads that level alone; a box narrower than 2 voxels reads the
2-voxel cubes, the cloud at the tap no longer. A brick lookup per voxel in a kernel of its own
cost 1.0 ms a frame against the network's 1.3 saved; with the lookups skipped in the slot's own
brick, 1.27. Folded into the lattice, the lattice's kernel takes 1.47 ms against 1.01 and the
network's pass 9.15 against 10.8 (6 interleaved runs, medians, a slow session): 1.2 ms saved a
frame. The cu10 points re-read (`samples/mips3`), refitted from level 3: held out sun 0.144,
0.125, 0.219, 0.188 and 0.147, 0.126, 0.228, 0.194, sky 0.081, 0.072, 0.127, 0.096 and 0.078,
0.073, 0.120, 0.102, the seeds' spread of level 3's; seed 0 built in. On the edge-highlight view
(two renders each, 9-pixel blurred, against the reference): over the covered pixels 0.161
(-0.008) and 0.163 (-0.016), within the others' 0.157 to 0.177; inside the centre cloud 0.202
(+0.050) and 0.180 (+0.034) against level 3's 0.152 (+0.017) and 0.173 (-0.014), its sunward
top brighter and softer (`sheet_mips3.png`, `image_fine_mips3.log`).

**The sky at the viewer's lowest sun.** At a sun cosine of -0.07, the viewer's least, the sun is
under the horizon and the clouds are lit by the sky alone. On the edge-highlight view
(`cache/light_network/lowsun`, two renders each against the reference's two, 9-pixel blurred,
over the covered pixels) the network errs 0.246 (+0.036) looking towards the sun and 0.222
(-0.158) with it behind the camera, against 0.157 at the preset's sun. Towards the sun the
reference's undersides are red from the horizon's glow, the network's not, and bluish patches
stand inside the large cloud; away from it the network's near clouds are darker and pinker, lit
and shadowed in other places (`sheet.png`). On grids of the view (`split.py`, 3-pixel blurred,
relative mean difference): the sky by its nodes against the real sky 0.021 and 0.008, the network
against the nodes 0.096 and 0.156 (0.055 at the preset's sun), red 4 to 5% too much. Held out, the
sky's error rises as the sun sets: 0.069 above a cosine of 0.3, 0.080 to 0.1, 0.095 to 0.03, 0.12
to 0.15 below (`held_by_sun.log`; 10 scenes below 0.03). Two nodes, the horizon and the height
above it under the sun, give 56% of the light towards the sun and 32% away from it; away from it
the network passes 0.60 and 0.78 of what they give (`by_node.log`). The glow of a set sun lights
the clouds as a second sun at the horizon, and the sky's trunk has none of what places the sun's
light and shadow, the point's own depth towards it. At this sun the nodes' fit also takes light
away through negative nodes (7 to 9% of a point's at the median, to 31%), which magnifies the
network's errors 1.15 to 1.6 times (`cancel.log`); at the preset's sun 1.01.

**What the sky's network lacks with a set sun behind the camera.** On the lowest sun's grid with the
sun behind the camera (`lowsun/edges_front.log`), the network's sky at the clouds' edges (2 grid
pixels) is 1.26 times the traced and inside them (6 in) 0.88: the glow's nodes give the edges 1.5
to 1.7 times their light and the insides 0.4 to 0.6, the pattern of light from behind the cloud;
towards the sun 1.01 and 1.01. Refits from level 3, two seeds each, offline (`lowsun/phases`,
`grid_eval*.log`), edges and insides with the sun behind: none 1.14/0.88 and 1.26/0.88; the
droplets' phase from each grid node's direction towards the camera as 38 inputs (`--node-phases
point`) 1.26/0.96 and 1.24/0.84; that phase averaged over each node's share of the sky, 42 inputs
(`mean`) 1.27/0.90 and 1.14/0.82; the trunk reading the point's own depths to the sun
(`--sky-sun-depths`) 1.16/0.84 and 1.31/0.81; the 12 training scenes whose sun lies below a cosine
of 0.03 and whose camera looks away from it weighed five times, 1.22/0.94 and 1.17/0.88. Held out
all within the seeds' spread. The views' angles to the nodes were not what it lacked. Of the 103
scenes below 0.03, 74 look towards the sun and 14 away (the sets were drawn backlit); the network
fits those 12 training scenes as well as the backlit (0.084 against 0.115 a point, the paths' noise
in it; held out 0.101 for the 2), split by how much cloud lies behind each point at 1.00, while this
view's thin points (exp(-d) > 0.5) are lit 1.66 times, middling 1.41, thick 0.91. The inputs that
should not matter do not: the sun's world azimuth and its height from -0.07 to 0.1 move nothing.
Two other skies under the same camera and sun err alike (edges 1.24 and 1.28, insides 0.84 and 0.88,
`other_skies.log`): a set sun behind the camera is lit wrongly in general, from too few scenes
like it.

`cache/light_network/edge_highlight/lab` holds the scripts (`lab.py`, `twinlab.py` and `e1.py` to
`e36.py`, `img.py`, `ridge.py`), their logs, the view's samples and
`sky_and_sun_centre.png` (`e20.py`: the bench's sky and sun apart, reference over network).

The 24 parts the samples tally for the point's own paths turn their quarters about the
world's x axis in the shader (`sky_part`, its `ReadFrame` the world's) but about the sun
in `samples.py`'s `sky_parts`; only `samples.py`'s report reads them.

### Low-sun scenes with the camera's bearing even all around

176 more sunset scenes (`scenes.py cu2_base.zon ... --cos-zenith -0.07 0.105`, no `--backlit`;
`cu11e` 120 + 12 held, `cu11eL` 40 + 4 held at three times the clouds' size): within 40° of the
sun's bearing 21% and 27%, across 36% and 41%, away 30% and 25%, against 65/14/17% for the
backlit sunsets. Refits from level 3 offline, two seeds each (`cache/light_network/skyin`,
`experiment.py`, `results.log`); held out pooled by sun (low below a cosine of 0.03, middling to
0.3) and by the view's bearing from the sun's (towards under 60°, across to 120°, away past it);
the grids are the edge-highlight view at the viewer's lowest sun, the sun ahead and behind.
Means of the two seeds:

| Sky error | cu10 | cu10s | cu11e | low towards | low across | low away | middling | high | grid ahead | grid behind (edges, insides) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the sets before | 0.081 | 0.121 | 0.086 | 0.143 | 0.096 | 0.090 | 0.072–0.089 | 0.072 | 0.099 | 0.145 (1.20, 0.87) |
| with the even bearings | 0.081 | 0.119 | 0.083 | 0.144 | 0.085 | 0.080 | 0.073–0.087 | 0.072 | 0.095 | 0.089 (1.10, 0.98) |
| and the depths to all 42 nodes | 0.075 | 0.104 | 0.077 | 0.122 | 0.079 | 0.076 | 0.067–0.079 | 0.069 | 0.085 | 0.082 (1.09, 1.03) |
| and to the glow's three (12, 18, 24) | 0.079 | 0.115 | 0.081 | 0.134 | 0.087 | 0.084 | 0.071–0.085 | 0.072 | 0.089 | 0.106 (1.09, 1.06) |
| the sky's nodes as inputs, 42 transfers | 0.081 | 0.122 | 0.085 | 0.145 | 0.093 | 0.082 | 0.073–0.088 | 0.073 | 0.126 | 0.100 (1.11, 0.99) |
| the same, one light per colour | 0.081 | 0.121 | 0.085 | 0.148 | 0.089 | 0.088 | 0.073–0.088 | 0.073 | 0.132 | 0.118 (1.18, 1.03) |

The even bearings mend the set sun behind the camera, the seeds' spread with it (0.126 and
0.164 before, 0.087 and 0.092 after), and cost nothing elsewhere. A depth along the horizon
under the sun says nothing: on the grid behind, 99% of the points lie past an optical depth of
8 that way, the ray running kilometres through the layer, while 29% and 36% see the nodes 6° and
17° up past less than 1. The depths towards every node (a walk each, `dome/dome.diff`'s build
writing them over the MRPNN taps) lower every set's error by 6–13%, the largest a gain of any
input since the stencil's frame, but cost 42 walks a point. The sky's nodes as inputs, over the
sum of their luminances' magnitudes (a low sun's fit dips below zero beside the glow), help
nothing held out and darken the grid ahead (0.915 at the edges); the single light per colour
loses the sky's linearity as well and errs most. Harmonics to order 3 would miss the glow before
the network saw it (0.357 for a low sun, above).

The bench's view network is now refitted with the even-bearing sets (`train_view.py`, level 3,
seed 0, `skyin/weights/new_s0.f32`; the mips variant is not yet refitted). Rendered at the
viewer's lowest sun against the path-traced reference (`lowsun/measure.py`, the 9-pixel blurred
mean |log2| ratio over the clouds): the sun behind 0.222 (−0.158) before, 0.151 (−0.002) after;
the sun ahead 0.246 and 0.243. `lowsun/before_after.png` shows both: behind, the pink cast and
dark rims are gone; ahead, the bluish patches inside the large cloud are gone, but the glow's
red undersides are still missing.

**Is the view network undertrained?** Refitted on the sets with the even bearings, seed 0, the
error on every eighth training point against the held out's (`skyin/experiment.py --steps
--width`, `results.log`, `cap_*`):

| steps, width | train sun | train sky | held sun | held sky | grid behind |
| --- | --- | --- | --- | --- | --- |
| 12k, 32 | 0.163 | 0.088 | 0.168 | 0.093 | 0.113 (−0.06) |
| 12k, 64 (built in) | 0.150 | 0.076 | 0.158 | 0.081 | 0.087 (−0.01) |
| 24k, 64 | 0.143 | 0.071 | 0.150 | 0.077 | 0.079 (+0.05) |
| 48k, 64 | 0.139 | 0.067 | 0.145 | 0.073 | 0.100 (+0.12) |
| 96k, 64 | 0.136 | 0.066 | 0.144 | 0.073 | 0.099 (+0.11) |
| 12k, 128 | 0.139 | 0.068 | 0.146 | 0.075 | 0.072 (+0.06) |
| 48k, 128 | 0.128 | 0.061 | 0.141 | 0.070 | 0.124 (+0.15) |

Up to 48k each doubling of the steps takes 5% off the held-out errors, and the train and
held-out errors stay 0.006 apart: the fit is short of what its data and size allow, not
overfitted. From 48k to 96k the held-out errors stay put: at width 64 the size, not the steps,
now limits it. Width helps
as much, but at 128 for 48k steps the gap grows to 0.01: there the scenes start to run out. The
sun's error stays twice its paths' noise (0.07). One view's grid, behind, brightens the longer
the fit (single seed; seeds there have spread 0.126 to 0.164).

**Learning rate and batch at 48k steps** (width 64; `skyin/sweep_lr_batch*.sh`, `results.log`,
`opt_*`; the one cycle's peak, `experiment.py --lr`):

| batch | peak | held sun | held sky | grid behind |
| --- | --- | --- | --- | --- |
| 16384 | 1e-3 | 0.151 | 0.078 | 0.085 (+0.06) |
| 16384 | 2e-3 | 0.148 | 0.076 | 0.074 (+0.02) |
| 16384 | 4e-3 (built in), seeds 0, 1 | 0.145, 0.146 | 0.073, 0.074 | 0.100, 0.080 (+0.12, +0.07) |
| 16384 | 6e-3 | 0.146 | 0.074 | 0.094 (+0.09) |
| 16384 | 8e-3 | 0.145 | 0.076 | 0.083 (+0.05) |
| 16384 | 1.6e-2 | 0.154 | 0.083 | 0.093 (+0.06) |
| 4096 | 4e-3 | 0.147 | 0.075 | 0.091 (+0.07) |
| 8192 | 4e-3 | 0.146 | 0.075 | 0.089 (+0.09) |
| 32768 | 4e-3 | 0.146 | 0.073 | 0.105 (+0.12) |
| 65536 | 4e-3 | 0.144 | 0.073 | 0.095 (+0.11) |
| 65536 | 8e-3 | 0.144 | 0.074 | 0.070 (+0.05) |

Two seeds of the built-in settings differ by 0.001: 4e-3 at 16384 sits at the optimum, a peak from
4e-3 to 6e-3 or a batch above 16384 changes nothing beyond that, and 65536 takes three times as
long. The grid behind swings 0.070 to 0.105 between runs of the same held-out error, so its
brightening at 48k is the fit's spread, not the length.

Refitted for 48k steps instead of 12k (`skyin/weights/s48k_s{0,1}.f32`, `train48k.log`), the
held-out sets' errors drop about 5% (cu10 sun 0.146 to 0.139, sky 0.080 to 0.073). On the lowest
sun's grids seed 0 beats the 12k fit on both views (ahead 0.095 to 0.086, behind 0.094 to 0.082),
seed 1 brightens the view behind by +0.15; seed 0 is now built in. The images (`lowsun/measure.py`,
before in `lowsun/before_48k/`): the sun ahead 0.243 to 0.214, the sun behind 0.151 (−0.002) to
0.137 (+0.060). Ahead, the large cloud's bright patches are smoother; behind, its interior takes a
warm yellow cast the reference does not have (`lowsun/before_after_behind_zoom.png`), where the
12k fit's was pink throughout; the red undersides ahead are still missing.

**Sun maps per brick in place of the lattice (`view_network_narrow_sun`: `beer`, `depths`).**
Per slot, 8×8 rays along the sun spanning the brick's shadow on its sun plane corner to corner,
each from the plane as far as the brick's farthest corner, read by the midpoint rule at 14 steps
(`sun_maps` in modes/cloud_sun.slang): a Beer shadow map (`brick_sun_beer`, rgba16f, 512 MB at
the pool's million slots: where the depth passes 1% and 99% of the whole, and the whole, the depth
linear between), or the depth at 8 even points along each ray (`brick_sun_depths`, r16f, 1 GB),
both read with one filtered sample; the depth past the plane is the brick's sun rays' as before.
The held-out sets' points read anew at one frame with each (52 scenes, cu10, cu10s, cu11e,
cu11eL, `sunmaps/`), the narrow taps' beams against the walked ones over every tap with cloud
(`sunmaps/compare.py`; mean |log2| ratio, its mean, and the summed absolute error of density times
beam over its sum):

| level | lattice | Beer | depths |
| --- | --- | --- | --- |
| 3 | 0.214 (−0.116), 0.083 | 0.131 (+0.027), 0.082 | 0.084 (+0.004), 0.047 |
| 4 | 0.229 (−0.127), 0.091 | 0.136 (+0.026), 0.086 | 0.087 (+0.002), 0.050 |
| 5 | 0.353 (−0.183), 0.148 | 0.217 (+0.042), 0.148 | 0.144 (+0.002), 0.096 |

The same order in each set. The network's pass at 1920×1080 on the lowest sun's view (4 interleaved
rounds, means): lattice 8.63 ms, depths 8.99, Beer 10.68, walked 18.81; the maps take 1.03 ms a frame
to build against the lattice's 1.05. One filtered sample is no cheaper than the lattice's eight loads:
those share a slot's two cache lines, and the tap's cost is the chain of dependent reads (the brick,
its slot, its sun rays' first, their texture), not their count.

**The narrow taps' reads, split and shortened.** Copies of the build with one part of the narrow
taps' sun read cut (`cost/mapcut/`, 4 interleaved rounds, medians of the network's pass at
1920×1080 on the lowest sun's view): with the lattice, 8.89 ms whole, 7.77 without the depth past
the sun plane (`brick_sun_first`, then `brick_sun`), 8.41 without the lattice's loads, 7.36 without
either; with the depth map 9.13, 8.72, 8.59 and 7.22. Two ways to shorten the chain of reads that
wait on each other (`cost/chain/`, 5 interleaved rounds, medians): the brick's first sun ray
computed from its corner rather than loaded (the image differs from the build's as two renders of
it do) 7.28 ms against 7.33; the group's and table's words loaded together rather than the table's
after the group's 7.07; both 7.00, 0.33 ms (4.5%) saved; the march and the sun's planes unchanged.
The past-plane read's 1.1 ms is not its wait on `brick_sun_first` but the sample's own misses: a
narrow tap touches six places in memory (the group, the table, and the slot's lattice, first ray,
sun rays and voxels), each in a brick apart from its wave's others.

**One trace of the sun per cascade (`sun_traced`, the default).** Every optical depth to the sun
and the shadows on the air from one walk of each line, in place of the sun's rays, planes, lattice
and the air's own trace (modes/cloud_sun.slang's `mark_traced`, `trace_lines`, `fill_traced`).
Per cascade, lines along the sun two rays of its lattice apart; each slot's brick marks the 9×9 of
them its shadow lies among, and the line of every fourth along each axis is the air's. A thread
walks a marked line once, from the sun's end of the cascades to their far end, and where it crosses
a brick of its cascade with a slot writes the optical depth to the sun at 8 even points from where
it enters the brick to where it leaves, read between at two midpoints each (`brick_traced`, r16f,
9×9×8 a slot, 1.36 GB at the pool's million slots); at the air's places the beam through the
rescaled medium (`sun_shadows`, as before); and its whole depth (`traced_lines`, the network's
depth past the point). A line that misses its brick takes the nearest written line's depths. A
point reads its brick's block with one filtered sample, between its four nearest lines at its share
of the way through the brick along its own line, its corner computed rather than loaded; a brick
without a slot walks to its plane as before. A walk that starts on a brick's face finds the brick a
nudge past it, so the read takes the point into the brick: without that, the network's points on
faces read outside their brick's block and lit in dotted lines a brick apart.

The sun's work a frame at 1920×1080 (4 interleaved rounds, medians), the sunlit edge-highlight
view and the lowest sun's: 8.67 and 9.83 ms (mark 0.41, rays 1.48, planes 4.60, the air's 1.49,
lattice 0.69) against 2.51 and 2.69 (mark 0.22, trace 1.68, fill 0.61); the network's pass 7.34
against 7.08, the march 2.54 against 2.39; the frame's GPU parts 49.4 against 43.4 and 48.5 against
41.8. The single scatter's beam against a full walk to the sun differs only on a few silhouettes;
the network, fitted to the lattice's beams, reads the traced ones a little darker (against the
walked build, mean |log2| 0.040, −0.023, the lattice 0.015, −0.014) until it is fitted to them.

The narrow taps' beams read with the traced sun at the held-out sets' points (751 scenes re-read at
one frame on ai-h100-02, `traced/`, `traced/compare.py`), against the walked ones over the taps
whose walked beam is past 0.001 of the density (deeper the walk stops at its depth cap and the beam
is gone either way): level 3 lattice 0.181 (−0.093), depth map 0.077 (−0.001), traced 0.246
(−0.023). The traced lines two voxels apart blur the shadows of clouds far towards the sun, most at
a low sun; a voxel apart (15×15 lines a slot, 3.8 GB) they read as the depth map does (five scenes,
0.012 to 0.097 against 0.008 to 0.071) but the trace and fill take 10.3 ms on an H100 against the
old path's 11.0. Two voxels apart is kept: a far shadow a little soft is a soft shadow.

**The network refitted on the traced sun's inputs.** The 751 scenes' points re-read with the
traced sun (`traced/aligned/`) put in place of the compact samples' stencils and own depths
(`traced/compact_traced.py`), then fitted as the built-in network was, 48k steps, two seeds
(`traced/refit/`, run on ai-h100-02). The inputs move little (stencil 0.6%, depth to the sun
1.7%, depth past the brick 17%), yet the held-out sun error rises on every set: cu10 0.139 to
0.147, cu10L 0.120 to 0.126, cu10s 0.197 to 0.232, cu10sL 0.179 to 0.205, cu11e 0.168 to 0.190,
cu11eL 0.274 to 0.301; the sky's is unchanged. The traced depths carry less of what the sun's
head reads than the walked ones, so the refit is not built in.

At the viewer's preset turned to the horizon with the sun at cos zenith 0.05 ahead
(`traced/sunset/horizon_sheet.png`, `ahead_zoom.png`), the traced sun lights small spots of the
distant clouds' shadowed sides up to 12 times the old sun's; on the bench's low-sun view, one
near cloud, the two match (0.214 against the reference both). Not the cause: bricks the trace
wrote no line of (forced black, unchanged), nor points past the brick's 9 lines (likewise).

The cause: each line held its 8 depths at even points of its own way through the brick, and a
line that missed the brick took its nearest written line's, read at the same share of the way
through. Beside a brick's corner that nearest line only grazes the brick, so its 8 depths all lie
about its entry and leave out the brick's cloud, and a point on the brick's shadowed side read
between them nearly the depth before the brick; in the far cascades one brick holds most of a
cloud. Bisected on ai-h100-02 by shader edits alone (`traced/sunset/edit_*.py`): the depth walked
to the sun in place of the traced removes the spots, filled lines forced black remove them, the
filled lines that cross the brick forced black leave them. Now every line's 8 depths lie at
even distances along the sun from the brick's corner nearest it to its farthest, the line's
depth where it enters before it does and where it leaves after; the reader takes a point's share
of that extent. Pixels of the horizon view more than 4 times the old sun's: ahead 273 to 204
(against the walked depth 146 to 78), across 196 to 50, behind 115 to 26, the bright spots gone
but for faint remnants (`traced/sunset/zoom_K.png`); the sunlit view against the reference
0.1654 to 0.1640. `sun: trace` unchanged in interleaved rounds (2.80 old, 2.75 fixed, at this
view on an H100); a branch skipping empty gaps cost 0.2 ms, so the first depth is written apart.

The fix left faint spots in the same places. Bisected by which reader takes the traced depth
(`traced/sunset/edit_caller.py`, `edit_qr.py`): the stencil's narrow taps, the network's own
depths, the bricks' mean beams and the network point's depth each walked change almost nothing;
the bench march's single scattering walked takes the pixels more than 4 times the old sun's from
204 to 32 (every reader walked, 25). Single scattering dims the sun by exp(-depth) at the full
extinction, where the network's inputs take exp(-0.14 depth), so the depth between lines two
voxels apart, a few optical depths short inside a dense far brick, shows there alone, most
looking towards a low sun, whose phase scatters forward. The old sun walked each point to its
brick's sun plane. Walked within the brick to where its line leaves it towards the sun, the
traced depth from there on (`edit_y.py`): 16 such pixels, as the walk alone. Its cost, on a
shared H100 under load, `march` 5.5–6.3 to 6.8–7.6 ms in interleaved rounds, about a fifth more;
not applied.

On the viewer's preset as it stands (`traced/preset/`), the traced sun puts single bright pixels
on the clouds at the horizon (15 pixels over 3 times their 9-pixel median in rows 800–1000, none
with the old sun). Here single scattering is not the cause (12 with it walked); the stencil's
narrow taps are (2 with them walked, 0 with every traced depth walked). The taps whose traced
depth is more than 1 short of the walked cause all of them (`edit_t.py` T1, 0); where the tap
lies in its brick does not matter (sun side, edge of the lines). It is the traced depth's
resolution: the nearest line instead of the four about the tap gives 133, the nearest of the 8
depths 114, four density reads a gap instead of two 16. Walking the narrow taps costs
`march: network` 14.5 to 186 ms; within the brick and traced beyond, 23 ms and 9 pixels. The
network refitted on the traced re-read (`traced/refit/traced_s0.f32`, fitted to the chord
version's depths) leaves 1 (`horizon_refit.png`): the built-in network, fitted to the lattice's
taps, meets an exact density under a blurred shadow it never saw.

**The network refitted on the traced sun, built in.** The 751 scenes re-read with the current
trace (`traced2/` on ai-h100-02, the build of the depths at even distances along the sun), matched
to the original points (98% or more a scene) and fitted as the built-in network, 48k steps, two
seeds (`traced/refit2/`): held-out sun cu10 0.146, cu10L 0.124, cu10s 0.233, cu10sL 0.205,
cu11e 0.188, cu11eL 0.297 for seed 0, a little ahead of seed 1 on every set. Seed 0 is built in
as `view_network_traced_sun.f32`, which the bench takes with `sun_traced` on
(`LightNetwork.ViewFit`); with it off the walked sun's network as before, its renders the same
to the run's noise. Against the previous build: the preset's horizon 15 bright pixels to 0
(`traced/preset/horizon_new_build.png`); the sunlit view against the reference 0.1640 to 0.1533
(the walked sun 0.1546, the lattice 0.1549); at the lowest sun's horizon, pixels over 4 times
the old sun's ahead 204 to 185, across 54 to 17, behind 32 to 0. The held-out error is above the
walked sun's network's (cu10 0.146 against 0.139), but in the images the traced sun with its own
network is now as close to the reference as the old sun.

**What the walked sun's network overreads in the traced inputs.** The 72 held-out scenes read
both ways, the same points (`traced/analysis/probe.py`): the built-in network's sun light on the
traced inputs is over 4 times its light on the walked at 615 of 549,524 points, 415 of them above
their scene's 90th percentile of the true light; there it gives 7.6 times the truth (median),
the walked inputs 0.99, the traced sun's own network 1.69. Integrated gradients from the walked
inputs to the traced (`attribute.py`, summing to the jump within 0.001 log2) put 77% of the jump
on the point's own depth to the sun, 40% on the level 3–6 taps' beams, -16% on the level 3
blurred beam. At those points (`describe.py`) the traced depth to the sun is 1.15 where the walk
gives 9.94 (medians; 8.3 short, 3.9 to 22.5 between the tenths), the point's beam 0.81 against
0.17, and the level 3 taps' mean beam 0.63 against 0.13: no odd mix, but the point and its
taps alike read as lit in a shadow some 10 deep. They lie at the lowest suns (cos zenith
-0.045 to 0.091, median 0.007), 214 of the 415 in cu10s's held scenes. A traced depth 2 or more
short holds at 11% of the other points.

**Why the traced depth runs short at the lowest suns.** cu10s_held_010 (sun at cos zenith
-0.045) rendered with each network point writing depth parts instead of light
(`traced/lowsun_debug/`, `traced/sunset/edit_dd.py`): 0.94% of the pixels hold a traced depth
under 4 where the walk gives 4 or more beyond it (medians 1.29 against 8.09), nearly all in
cascade 3, in the rows by the horizon. Both parts run short: where the point's line enters its
brick 1.05 against 5.37 walked from that face, within the brick 0.20 against 1.81, and at a tenth
of them the depth within the brick falls below the entry's, which no line's depths do. The
trace itself adds right: its 8 depths an exact walk each (`edit_x1.py`) leave the short pixels
as they were (2,861 to 2,882); the lines through the brick that the trace left unwritten, given
exact walks (`edit_x5.py`), 2,788; blending only the lines it wrote (`edit_qr.py r`), 2,865.
The lines beside the brick, given exact walks of their own instead of their nearest written
line's depths (`edit_x2.py`), leave 489. With the sun along the horizon the lines run level, and
a cloud's flat base or top lies between lines two voxels apart in height: a point by a brick's
face reads the lines past the face, beside the brick, which hold the depths of a line through
the brick, under or over the cloud. The 489 left are the two voxels' own blur.

**Lines beside a brick written by the trace.** A line that passes beside a brick whose window
holds it now writes that brick's depths itself, where they fall along the sun within a stretch
of its own cascade whose brick neighbours it, even across the stretch (`trace_beside` in
modes/cloud_sun.slang); the fill copies the nearest crossing line's depths only to the depths
still unwritten, which `mark_traced` marks. On cu10s_held_010 the pixels with a traced depth
under 4 and the walk 4 or more beyond it go 2,861 to 517 (exact depths for those lines: 489).
`sun: trace` on an H100 at 1920x1080, interleaved, 2.16 to 4.33 ms at that low sun and 2.15 to
5.04 ms on the viewer's preset (mark 0.23 to 0.29, fill unchanged): the sun's passes 2.9 to 5.8
ms against the walked sun's 8.7. The table read first: the geometry first, so that fewer
neighbours read the table, was slower (6.7 ms on the preset).

| | preset horizon pixels over 3x / 10x | sunlit clouds vs reference | lowest sun, pixels over 4x the walked sun's, ahead / across / behind |
|---|---|---|---|
| walked sun | 0 / 0 | 0.1546 | - |
| traced, copies, walked sun's network | 15 / 5 | 0.1640 | 204 / 54 / 32 |
| traced, copies, traced sun's network | 0 / 0 | 0.1533 | 185 / 17 / 0 |
| traced, lines beside written, walked sun's network | 11 / 2 | 0.1622 | 0 / 0 / 0 |
| traced, lines beside written, traced sun's network | 0 / 0 | 0.1521 | 0 / 0 / 0 |

The traced sun's network, though fitted to the copies, stays: the walked sun's still lights the
horizon's narrow taps. The traced sun's network has not been refitted to the lines written beside.
