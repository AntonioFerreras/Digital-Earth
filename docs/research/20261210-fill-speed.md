# The brick fill's cost, and what lowers it

Every brick filled every frame on an H100: 94.9 ms → 54.8 ms of fill and 1.2 ms of
faces (1.69×). cumulus-test as it ships (bricks kept, a slab a frame): 19.2 ms → 11.6 ms
and 0.26 ms (1.63×). The images match within the noise of two runs of the same build.

Every brick of every cascade filled every frame (`bricks_fill = .every_brick`),
cumulus-test, 1920×1080: 256,983 bricks a frame, 187M samples. Timed on an H100,
one process a variant, interleaved, 24 frames each; runs agree within 0.2 ms. Images
are compared against the base's own second run, which differs from its first by a
mean of 0.4% a pixel and 0.03% blurred over 16 pixels (the floor any change is held
to).

## Where the time goes

At the start, `bricks: fill` took 94.9 ms.

What one frame does, counted in the kernel:

- 27 spheres reach a brick on average; 9% of bricks have more than 64, 4% more than
  128.
- 73% of the bricks filled come out all air and give their slot back (188,400 of
  256,983); none comes out all cloud.
- 60% of the samples read no sphere's billows at all; the rest read about three
  spheres' displaced surfaces each (224M calls a frame), 37% of them in the bricks
  that come out air.
- When a sample reads a sphere's billows, 14 of a warp's 32 lanes do on average.

Doubling one piece at a time (its result kept, its cost added), ms added to 94.9:

| piece | +ms |
| --- | --- |
| every noise texture read | 7.0 |
| a sample's pass over its spheres for their wisps (`spheres_wisp`) | 15.6 |
| a sphere's displaced surface (`displaced`) | 12.4 |
| its march through the scales alone (`displaced_distance`) | 5.6 |
| the billows' noise (`billows`) | 3.7 |
| a base's wisps (`wisp_shift`) | 5.4 |
| a column's base draws | 4.8 |
| the erosion; the extinction | 0.9; 0.7 |
| a pass over the spheres for the nearest two | 5.6 |

Left out instead: the billows 41 ms, the base's wisps and erosion 14, the base draws
14; the density left at zero, 1.7.

Clock in the kernel (`clockARB`, summed over each warp's first lane) after the
changes below: the gather and table 5%, the columns' base draws 11%, a sample's
density 77% (before its billow loop 26%, the loop 47%, past it 5%), the voxel store
next to nothing. The bricks that come out air take 41% of the time.

The fill waits on memory more than it computes: the billow loop is a chain of up to
six dependent texture reads per sphere. Shared memory past about 24 KB a group costs
1.75× (79 → 139 ms) and stays there up to 41 KB: past that size the driver splits
the SM's memory with less L1. Every change below keeps the group under it.

## Kept

| change | fill ms |
| --- | --- |
| as committed (7f1d789) | 94.9 |
| the spheres that reach a brick kept in shared memory (256 of them), with their bands, their reach past the band and their own wisps' share: no sample reads the pool or hashes a sphere again | 80.6 |
| what `displaced` reads of a sphere (its place in its cloud's recipe in billow units, the deepening, the band in those units) kept for the first 64 | 79.1 |
| the spheres that take wisps of their own listed apart, so that a sample's pass for the wisps reads only those | 75.5 |
| the extinction worked out past the billow loop, and none where no surface was read | 74.1 |
| a cumulus brick fills its own 8³ samples, a thread to two along y (8×8×4 threads, no idle lanes), and reads its far faces, edges and corner off the next bricks the frame fills with as many scales of billows (`fill_faces`, 1.2 ms), working out only the rest; its mean, and whether it is all air or all cloud, decided there | 60.5 + 1.2 |
| a base's wisps' shift read once a sample and cloud: every base sphere of the cloud reads the same | 59.8 + 1.2 |
| the cloud's base spheres kept for its columns' draws (128 of them: place, Gaussian width, draws hashed once a brick), and the billow table above dropped for the room, which it is worth no more than | 56.5 + 1.2 |
| what the end of a sample needs past the billow loop worked out before it or read again after, so that less is held through it | 55.7 + 1.2 |
| a wave to a block of 4×4×4 samples, not a slab of 8×4×2 | 55.2 + 1.2 |

Each image matches the base within the floor.

A brick's samples come from the spheres that reach its own box, so the two bricks
either side of a face could work out its samples a little apart before; a face read
off the next brick takes that brick's. With the faces read, 68,512 bricks keep their
slots against 68,583 (the rest had densities under a step of the mean's).

Cumulus-test as it ships, 48 frames, interleaved: the fill 19.2 ms against 11.6 ms
and the faces 0.26 ms; 87,442 bricks kept against 87,524; blurred over 16 pixels the
mean difference 5.2e-4 against the base's own 4.4e-4, one cell past the base's own
largest.

A frame's slab, as it ships, fills 9% to 15% of the bricks, whose cost follows the
clouds in it: over the 8 frames of a round 14.1, 13.9, 11.1, 7.2, 5.9, 6.8, 6.0 and
11.8 ms (the first frame fills every brick, 71 ms, and lifts a 48-frame mean by
1.3 ms). A slab of every 8th row of groups along z instead, two rows of 8 bricks 64
apart: 10.5, 10.1, 10.8, 10.9, 10.1, 7.7, 8.5 and 10.9 ms, the worst frame 11.2 ms
against 14.2 and the round's mean 9.9 ms against 9.6; the image within the floor.
A group of bricks is made whole, so no slab spreads finer.

The cascades past the first refreshed half as often, every 16 frames (a row of groups
each, their most): the fill 6.3 ms a frame against 9.9, from 4.2 to 9.0 ms over a
round against 7.2 to 11.3; the image within the floor, the clouds standing still. The
cascades past the first take about seven tenths of a kept frame's fill.

## The spheres grown in rounds

A sky's cloud keeps its block of the pool (its tile modulo the square's side) and its
spheres between growths; a frame grows an eighth of the clouds in turn and any whose
record changed (`spheres_rounds`), and the wave that grows a cloud measures its
spheres' bands after. Cumulus-test as it ships, 48 frames, interleaved three times:
the spheres 2.82 ms a frame against 7.74 for grow and 1.62 for bands, the image within
the floor (blurred 2.15e-4 against the base's own 2.19e-4). Bands as a pass of their
own, a wave to every sphere of the pool: grow 2.37 and bands 1.54.

A cloud grows in one wave, a sphere at a time, and the frame's next pass waits on the
dispatch's slowest wave: a round's clouds all run at once, so a round costs about the
growth of its largest near cloud. Every cloud each frame, 10.8 ms (the bands then add
to the work every wave queues behind); an eighth, 2.82; a sixteenth, 2.67.

Slang's `%` on a negative int gave colliding blocks on the H100 (a side of 96): the
block is taken from remainders of unsigned values alone.

## Tried and dropped

- A sample far past every sphere's reach as air before its density (a bound from
  the brick's widest fade, blend and push): it catches 26% of the runs and saves
  nothing, as the warps wait on their lanes near a surface.
- The second-nearest sphere read second: 77.4 ms against 74.1.
- The billow table at 128 spheres or the sphere table at 512: shared memory past
  24 KB, 139 ms.
- Less shared memory (13 KB) for more L1: 77.9 ms; the driver's split does not move.
- The columns' draws as a Gaussian along x times one along z, a brick's base spheres
  weighed a few at a time: 75.5 ms against 74.1, the barriers costing more than the
  exponentials saved.
- Each sphere's part and billows' deepening kept in the sphere table (192 of them):
  55.9 ms against 54.7.
- Each wave's 4×4×4 block of samples reading its own list of the spheres that reach
  the block, not the brick's: the lists are 55% as long, yet 60.7 ms against 54.7
  (building them alone 57.4). The passes' distance tests are cheap; what a sample
  waits on is the billows of the spheres past the reach test, which the block lists
  leave as they were, and the list adds a dependent read before every sphere's.
  Walking a bitmask of the block's spheres instead: 65.3 ms.
- A wave's threads reading their surfaces together, each first passing over the
  spheres it need not read to the next it does (the same reads in the same order):
  76.3 ms against 54.7. Threads that read at the same step of the loop read the same
  sphere, whose billows lie in one place in the noise tables; read together, a wave's
  threads read as many spheres' billows at once, each from its own place in the
  tables. The idle threads are the cost of reading the tables coherently.
- A sphere's band a brick rather than a sphere: its coarsest scale held to the most
  its table's texels under the brick give (the least squared distance to a feature
  point among them), the finer scales' reach as before. Where the texels under a
  brick are few enough to read (35% of the tests; the rest span more than 6 a side),
  it takes 70% off the band; yet 2.5% fewer spheres reach a brick, 3% of bricks are
  left with none, and the fill takes 70 ms against 55. A sphere that reaches a brick
  reaches it by, on average, 0.58 bench units of radius, 2.2 of band (billows and
  blend) and 4.3 of the wisps' push: the wisps hold the air about a cloud, not the
  billows.
- The wisps' push a brick rather than a sphere (a point's push takes its nearest
  sphere's cloud's share at its height, so a brick's is the most of its listed
  spheres' clouds' at its bottom): 51.8 ms against 55.0, the image within the noise
  but for two spots of a few pixels at clouds' edges (blurred, 1.35e-2 against the
  base's own 5.0e-3). Each sphere's own cloud's share at the brick's bottom instead:
  50.3 ms, and a spot a brick wide where two clouds meet. The push held as well to
  as much of the wisps' noise as the cascade's voxels hold (none in the far
  cascades): 50.3 ms, but the whole image moves three times its noise. A sample's
  blend takes the second-nearest sphere the brick keeps however far it lies (its
  blend width widens the sample's `width`), so a brick that keeps fewer spheres
  blends some samples with another: the spots, and the far cascades' drift.
- A wisps' bound the texels of their noise under a brick give: no faster (56.0 ms).
- A sphere's finer scales read together at the coarsest's foot, so that their reads
  wait on its alone (a setting, since removed): leaned by its slope 55.1 ms, not leaned
  53.0, against 51.4 one after another; and the image moves (blurred, up to 0.26 and
  0.33 in places against the noise's 5e-3). Other warps already cover the chain's
  wait; read together, both finer scales are read where the march one after another
  stops after the first, and the kernel holds 128 registers against 120.
- A sphere's billowed surface baked over the directions from its centre, which is all
  the march depends on but a tower's lean (by the sample's height) and the cascade's
  fade: not built. Of 126M reads of a sphere's surface a frame, 53% read no noise
  (every scale thinner than the fade) and the rest 1.46 noises each, 87M in all; a
  map read once a surface saves at most 27M of them, before its own making, and maps
  fine enough for the detail octaves are hundreds of KB a sphere.
- The spheres past the nearest read in order of how near their surfaces may come, the
  least bound found anew before each: 102.7 ms against 51.5, for 1% fewer surfaces read
  (157.2M against 158.8M a frame); the nearest read first already settles the rest.
- On top of the wisps' bound a brick, a sphere's march through its scales stopped once
  the scales left cannot bring its surface, at the slope so far, within the distance
  past which a surface changes nothing (the second nearest, or the nearest's blend, or
  the fade and the push): 49.7 ms against 51.6, cumulus-test as it ships 10.65 against
  10.98, both images within the floor, 81.5M billow noises a frame against 86.9M.
  Dropped as not worth a bound threaded through three functions. On the height alone
  the bound moves the image in spots up to 4.5% blurred: a steep slope brings the
  plane the distance is taken to nearer than the height.
- At most two spheres' billows read a sample: 49.3 ms against 54.7, but the image
  moves ten times its noise (up to a fifth in places): a look change.

## What holds the rest

- Registers: the CUDA compile of the same kernel takes 118 to 124 registers without
  spilling; holding 16 more floats through the billow loop costs 2.2 ms (4%), so the
  kernel is not at a register cliff.
- The billow loop is about two fifths of the fill: a chain of up to six dependent
  texture reads a sphere, three spheres a sample near a surface, 14 of 32 lanes busy.
  A read of a sphere's billows marches 0.6 scales on average in the nearest cascade
  (of 1.9 its brick allows), 0.5 in the third, none past the fifth: a scale shorter
  than a voxel is not read, and the march stops once the scales left cannot carry the
  surface past the sample. The first two cascades take 92% of the scales marched
  (counted per cascade, one frame of every brick).
- A wisps' bound a brick rather than a sphere (the wisps' share at the brick's bottom
  over the clouds that reach it) leaves 38,759 bricks (15%) with no sphere and the
  rest with 24.8 spheres against 26.6: about 5% at most, and it changes which spheres
  a brick reads.

## Next

- Read the spheres past the nearest in order of how near their surfaces may come
  (their coarsest scale first, as a bound on the rest), so that fewer than three
  are read through: at most a third of the billow loop, more likely a sixth.
- The wisps' bound a brick above: about 5%.
- What takes more than the noise of two runs to see, as settings to judge: fewer
  spheres' billows a sample, or a brick tested for air on a coarser lattice of its
  samples first.
