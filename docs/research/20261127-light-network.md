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
