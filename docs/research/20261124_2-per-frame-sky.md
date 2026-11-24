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

## Not there yet

- Billows: the surface is the smooth union's.
- The sphere-graph light: the light is the sun's depth from the tables and `octaves`.
- A cloud's shadow on another.
- Clouds past the square: 45 tiles a side reach 68 km. Farther needs clouds grown
  with fewer spheres.
- The shape does not change with time: the wind carries each cloud whole.
- Aerial perspective between the camera and a far cloud.
- A ray that meets more than 16 spheres within a slice after six halvings drops the
  rest.
