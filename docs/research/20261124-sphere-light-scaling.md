# The sphere light at sky scale: four experiments

What the sphere-graph light (`docs/research/20261121-sphere-graph-light.md`) costs per
cell, and whether the schemes of `docs/outlines/20261124-device-sky-clouds.md` that cut
it keep its accuracy. All four ran in NumPy on the archive branch's solve
(`python/clouds/sphere_graph_solve.py`), on dumps of the bench's default cloud, seed 42,
123 spheres, no billows, 0.2 /m, and of the same cloud parted in two (68 spheres) at
gaps of 5 to 400 m. Suns: B at cos zenith 0.44 and D at 0.13, both across the gap, and
C at 0.13 behind the cloud. The fluence is compared at 4,000 points spread evenly
through the spheres' union.

## 1. The sun's deposit along lines

Today a sphere's deposit is summed over 512 stored points, each with a chord through
every sphere. Along a line towards the sun inside a sphere the chord is the distance to
the sphere's far side plus the chord past it, so the deposit is an exponential along
the line; a cell is the ball cut by planes, an interval of the line. A sphere then
takes lines over its disc as the sun sees it, each with one chord past the sphere, and
stores nothing. Errors against 8,192 lines a sphere, as the sum of absolute
differences over the sum:

| a sphere's deposit by | deposit, sun D | fluence, D | fluence, B | fluence, C | worst point, D |
| --- | --- | --- | --- | --- | --- |
| 512 points, as now | 2.3% | 1.9% | 1.7% | 2.4% | 18% |
| 16 lines | 6.6% | 4.7% | 6.7% | 4.7% | 38% |
| 32 lines | 3.0% | 2.2% | 4.0% | 3.0% | 23% |
| 64 lines | 1.7% | 1.2% | 2.2% | 1.7% | 13% |
| 128 lines | 1.1% | 0.8% | 0.7% | 0.6% | 7% |
| 256 lines | 0.6% | 0.4% | 0.6% | 0.4% | 3% |

- **64 lines are about as accurate as today's 512 points** (1.2 to 2.2% against 1.7
  to 2.4%), with an eighth of the chords and none of the stored points. The error falls as the lines' count to about the power 0.7: across
  the disc the deposit steps at the shadows' outlines, which no line integrates.
- 2,048 lines lie within 0.1% of 8,192, so the reference is converged.

## 2. Exchanges

A cell's exposed points take light from the cells their rays end on: 6,183 exchanges
for the cloud's 123 cells, 112 B each.

- **How they spread:** a cell's light comes from 51 cells on average, 88 at most. 12 of
  them carry 90% of it and 23 carry 99%.
- **Packed:** an exchange is 16 numbers and a cell's index, 36 B as halves.
- **Far cells read as a mean.** The cells whose spheres' centres lie farther than a
  multiple of the two radii's sum are read as the area-weighted mean light leaving
  their whole body:

| read as the body's mean | exchanges a cell | fluence | a body's mean | worst point |
| --- | --- | --- | --- | --- |
| nothing, as now | 51 | | | |
| past 4 times the radii's sum | 34 | 0.13% | -0.08% | 6% |
| past 2 times | 15 | 1.1% | -0.8% | 15% |
| every sphere not touching | 5 | 5.6% | -3.0% | 46% |
| parted 5 m, sun D: the other body whole | 21 | 2.9% | +10.5% | 54% |
| parted 5 m: past 4 times | 23 | 0.02% | -0.02% | 1% |
| parted 5 m: past 2 times | 13 | 0.3% | +0.2% | 5% |
| parted 400 m: the other body whole | 21 | 0.3% | +0.5% | 4% |

- A neighbouring body cannot be read as one mean while it is near: at 5 m the far
  body comes out 10% too bright, at 40 m 7%, at 100 m 5%, at 400 m 0.5%. Which side
  of it is lit matters.
- With the near cells kept, the mean costs 0.1% at 4 times the radii's sum and 1% at
  2 times. The count of exchanges falls by a third to two thirds, not to a fixed few;
  the bytes fall mostly by the packing.

## 3. Reading tree nodes in place of spheres

Each grown sphere's parent is the sphere it was attached to. Spheres under a radius
were merged into their nearest ancestor at or over it, each node's field fitted to its
members' fields about the node's centre, weighted by their volumes, and the fluence
read from the nodes with the read's own blend. The solve is every sphere's, unchanged.

| merged under | nodes of 123 | fluence, D | rms, D | mean ratio, D | rms, B | rms, C |
| --- | --- | --- | --- | --- | --- | --- |
| 25 m | 62 | 0.4% | 2.2% | 1.002 | 1.9% | 1.9% |
| 55 m | 23 | 5.0% | 13% | 1.013 | 10% | 8% |
| 80 m | 17 | 8.8% | 19% | 1.021 | 15% | 13% |
| 100 m | 13 | 14% | 26% | 1.006 | 19% | 18% |

- The cloud's mean light holds within 2% at every level. The light and shade between
  puffs do not: 2% rms with the 60 smallest merged, 8 to 13% with the 34 middle ones
  merged too.
- This is a proxy: points through the volume, not an image at the distance a level
  would be read from. It says the first level is safe and the coarser ones need to be
  looked at before they are used.

## 4. Sweeps after the sun moves

The solve keeps its unknowns between frames. Sweeps until the cells' values lie within
a bound of the converged ones, sun D (B within a sweep of it):

| start | 1% | 0.1% |
| --- | --- | --- |
| nothing | 20 | 34 |
| the solution for a sun 0.1 degrees away | 0 | 2 |
| 0.5 degrees | 0 | 7 |
| 2 degrees | 4 | 11 |
| 10 degrees | 8 | 16 |

The bench's 32 sweeps a frame are 5 to 10 times what a moving sun needs.

## What follows

- **The deposit goes to lines**, 64 a sphere as the default and a setting.
- **Exchanges are packed**, and linked to means only with the tree, at 4 times the
  radii's sum; the near-body case rules out anything coarser while bodies are close.
- **Tree nodes for far reads** are safe at the first level; the rest wait for renders
  at distance.
- **Sweeps** follow what changed: a few after a small move of the sun, 20 to 34 from
  nothing.

## The light on the device, by sphere count

With the cells measured on the GPU (`shaders/modes/cloud_cells.slang`) and every
search through the cascades' bricks, the default cloud was repeated on a grid 3 km
apart: 1, 16, 144, 576 and 1,024 clouds. A throwaway build per count; 480 x 270,
sun D, no cuts, each part by GPU timestamps, RTX 4090. The cells' parts and the lists
ran once; the sun's chords, the deposits and the sweeps every frame.

| part, ms | 123 spheres | 1,968 | 17,712 | 70,848 | 125,952 |
| --- | --- | --- | --- | --- | --- |
| sphere lists, every cascade, built twice | 11 | 59 | 129 | 165 | 181 |
| cells: sites | 0.03 | 0.3 | 3.1 | 12 | 21 |
| cells: neighbours | 2.0 | 2.0 | 1.9 | 2.2 | 2.3 |
| cells: volumes | 0.8 | 0.8 | 0.8 | 1.4 | 2.1 |
| cells: faces | 9.4 | 9.4 | 15 | 175 | 338 |
| cells: fans | 52 | 68 | 78 | 165 | 264 |
| cells: inverses | 0.08 | 0.08 | 0.3 | 1.6 | 3.9 |
| cells: fold faces | 0.2 | 0.2 | 0.5 | 5.8 | 12 |
| cells: fold exchanges | 0.2 | 0.2 | 1.0 | 3.1 | 12 |
| the cells, all parts | 64 | 80 | 101 | 366 | 656 |
| sun chords, 64 lines a sphere | 0.11 | 0.19 | 1.1 | 7.7 | 29 |
| deposits | 0.12 | 0.12 | 0.14 | 0.27 | 0.47 |
| one sweep | 0.017 | 0.019 | 0.24 | 0.93 | 1.7 |

- **The cells' build is flat to about 18,000 spheres**, where the GPU still runs
  every thread at once, and linear past it, about 5 microseconds a sphere: 0.66 s for
  126,000. The host took 31 ms for one cloud and grew with the square.
- **A sweep is linear**, 13 microseconds per thousand cells: 1.7 ms for 126,000, and
  the bench's 32 a frame 53 ms. Sweeps have to follow what changed.
- **The sun's chords grow faster than the spheres** past 18,000: a far cascade's
  brick holds whole clouds, so its list is long, and the walk passes over it once per
  sphere the ray hits there.
- **The sites run in one thread**, which the spheres' own growth on the device will
  replace.
- For one cloud the bricks cost more than testing every sphere did: the fans 52 ms
  against 33, the chords 0.11 ms against 0.07.

## A sweep a thread to a cell: slower

Tried with the exchanges packed to 17 floats (68 B for 112): one thread sweeps all
seven rows of a cell and reads each exchange and face once, where a thread to a row
reads them seven times over. It read the same solution and was slower at every size,
so it is not in the tree:

| one sweep, ms | 123 cells | 17,712 | 125,952 |
| --- | --- | --- | --- |
| a thread to a row, exchanges of 7 float4 | 0.017 | 0.24 | 1.7 |
| a thread to a cell, exchanges of 17 floats | 0.074 | 0.39 | 3.6 |

Seven short threads that each load whole float4s beat one long thread that loads
single floats. Packing that keeps a row to one float4 a load is the form left to try.

