# A sky of clouds rebuilt every frame: first measurements

The first form of `docs/outlines/20261124_2-per-frame-sky-clouds.md`'s frame, as the
bench's `density = .spheres`: each frame places a square of clouds about the camera,
grows every cloud's spheres from its seed, fills each sphere's table of the cloud
between it and the sun, lists the spheres in the cells of the view, and marches the
union of the spheres. Nothing is kept from the frame before.

All times are GPU timestamps on an RTX 4090 at 1920 x 1080, one sample a frame,
0.2 /m, the sun at a zenith cosine of 0.13, the `octaves` light, no billows; each
cloud is the recipe's, 110 to 128 spheres, a cloud to a tile of 3 km.

## Against the reference

One cloud, seed 42, single scattering, 960 x 540: the spheres' march shows the cloud
the volumes' march and the path-traced reference show, the same silhouette sphere for
sphere. The view is against the sun, so it checks the growth and the density, not the
sun tables.

## Each step by the sky's size

From beside the first cloud, 2.4 km up, looking along the sky:

| step, ms | 1 cloud | 144 | 1,024 | 2,025 |
| --- | --- | --- | --- | --- |
| place | - | - | 0.007 | 0.007 |
| grow | 0.66 | 0.96 | 1.28 | 1.98 |
| sun tables | 0.07 | 0.65 | 4.56 | 8.95 |
| view cells | 0.40 | 0.27 | 0.09 | 0.09 |
| march | 1.06 | 1.25 | 1.18 | 1.07 |
| all | 2.2 | 3.1 | 7.1 | 12.1 |

From 8 km up, 30 km back, looking down across the whole square, 2,025 clouds: place
0.007, grow 1.93, sun tables 8.58, view cells 0.05, march 1.59; 12.2 ms. With 2,048
clouds on a regular grid in the same view the march took 4.1 ms.

- **1,024 clouds, 126,000 spheres, cost 7.1 ms a frame**, every step run anew.
- **The sun tables are the largest step and grow with the clouds**, 4.4 microseconds
  a cloud: a thread to each of a sphere's 64 lines merges the stretches the line
  spends in each of its own cloud's spheres. They hold no other cloud's shadow yet.
- **The view's cells and the march do not grow with the sky**: far clouds are small
  on screen.
- **A near cloud costs more than the sky behind it.** With one cloud filling most of
  the frame and 1,023 behind it (`presets/sky-clouds.zon`): grow 1.57, sun tables
  5.20, view cells 2.24, march 2.28; 11.3 ms. A near sphere covers thousands of
  cells, and its thread counts itself into each in turn.

## Growing a cloud: one thread against a group

The growth draws a sphere, probes 96 points of its surface against every sphere so
far, and keeps it where enough stick out. As one thread to a cloud it took 49.7 ms
for one cloud and 68 ms for 1,024: the GPU ran every cloud at once, each as slowly as
one long thread runs. As a group of 96 threads to a cloud, the first drawing and
deciding and each probing one point, the same cloud to the last bit of the image:

| grow, ms | 1 cloud | 144 | 1,024 | 2,048 |
| --- | --- | --- | --- | --- |
| a thread to a cloud | 49.7 | 66.9 | 67.9 | 73.5 |
| a group of 96 to a cloud | 0.66 | 0.96 | 1.20 | 1.97 |

## Billows

The march reads each sphere's surface as the cloud's three scales of billows displace
it (`shaders/clouds/sphere_billows.slang`, the archive's `remeasured`), from the two
noise tables every cloud shares and one stretch measured over the noise itself:
nothing is baked per cloud. A kernel measures, each frame, the least and the most the
coarsest scale moves every sphere's surface, and the sphere is listed and read only
within that band. The march's steps follow `view_steps`, as the volumes' do.

Same views, 1920 x 1080, billows on every cloud:

| step, ms | 1 cloud | 1,024, from beside | 1,024, one filling the frame | 2,025, from above |
| --- | --- | --- | --- | --- |
| grow | 0.68 | 1.15 | 1.14 | 1.82 |
| bands | 0.03 | 0.75 | 0.76 | 1.54 |
| sun tables | 0.07 | 4.05 | 3.92 | 7.58 |
| view cells | 0.56 | 0.13 | 4.87 | 0.06 |
| march | 4.69 | 6.47 | 11.28 | 3.49 |
| all | 6.1 | 12.6 | 22.0 | 14.5 |

What it took to get there, on the one cloud's march unless said:

- **As first ported, 31 ms** against 1.3 without billows: every sphere within the
  billows' whole reach of a step, 48 m either side of its surface, read all its scales.
- **The deepest sphere first, and no read while the ray is known to be inside:** 18.6 ms.
  Of that the coarsest scale cost 3.9 ms, the second 4.2 and the finest 6.8, on 3.8 for
  the bands' bookkeeping.
- **Steps by `view_steps`:** 7.8 ms.
- **A band to each sphere:** 4.9 ms. A sphere small beside the coarsest billows sees
  little of them, and stops reaching 48 m.
- **Holding 64 of a ray's spheres at a time, for 16:** the view from above fell from
  41 ms to 3.8. A ray through a far cloud meets more than 16 spheres at once, and
  each halving of its stretch walked the cell's whole list again. Before the stretches
  were bounded at all, such a ray walked the list without end and the device was lost.
- **Tried and taken out:** stepping through the air inside a band by what a point reads
  as its distance to the surface, less the measured slack. It drew rings on the puffs
  and slivers in the creases: the read distance is no bound on the true one.

Not looked into: fine slivers that remain in some creases at close range; the view's
cells cost 4.9 ms where a cloud fills the frame, a thread to a near sphere counting
itself into thousands of cells.

## The billows' shade

The sun's depth at a step comes from the smooth spheres' tables, so a cloud's billows
showed in its outline alone, and worse: a step in a billow that bulges past its
sphere, or in a dent below it, read the smooth sphere's depth, which lit the cloud in
blotches. With `billow_shade` the sun's light leaves a step through a sphere as large
as the billow there makes its sphere, by the distance to the displaced surface the
step has read for its density: no further reading of the noise. A step no smooth
sphere holds takes the cloud ahead of it from the table of the sphere whose disc its
line crosses nearest the middle.

- **Against the volumes' march, the sun alone:** the lit and the shaded sides and the
  puffs' relief agree by eye from three sun directions; without it the sphere march
  is blotched.
- **Cost:** 0.1 to 0.4 ms of the march in the four views above.
- **Tried first and dropped:** reading the billows where the sun's line leaves the
  smooth sphere, and lifting the sphere by that. The tables are of lines through the
  smooth sphere's disc, and a billow 30 m high on a sphere of 13 m lies mostly
  outside it.
- **What it does not do:** one billow shades nothing but itself, and with the sky's
  light on the image is still flat, the sky's term being a stand-in.

## Not there yet

- The sphere-graph light: the light is the sun's depth from the tables and `octaves`.
- A cloud's shadow on another.
- Clouds past the square: 45 tiles a side reach 68 km. Farther needs clouds grown
  with fewer spheres.
- The shape does not change with time: the wind carries each cloud whole.
- Aerial perspective between the camera and a far cloud.
- A ray that meets more than 16 spheres within a slice after six halvings drops the
  rest.
