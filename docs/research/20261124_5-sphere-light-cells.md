# The sphere light's cells on the device: first measurements

The cells of `docs/outlines/20261124_4-per-frame-sphere-light.md`, built each frame by
`shaders/modes/cloud_cells.slang` with the counts
`docs/research/20261124_4-sphere-light-experiments.md` chose: 128 points a volume, 7
samples a face, 48 surface points by 4 rays, the sun's deposit along 64 lines of 4
nodes. On with the bench's `sphere_light`; nothing reads them yet. Every number: RTX
4090, 1920 x 1080, extinction 0.2 per metre, billows on, rays followed 2 km, each
part's fastest of three runs of 200 frames by GPU timestamps.

## A frame's cells, by their parts

| ms | 1 cloud filling the frame | 1,024 clouds from the side | 2,025 from 8 km up |
| --- | --- | --- | --- |
| neighbours | 0.17 | 0.47 | 0.60 |
| volumes | 0.19 | 0.88 | 1.52 |
| faces | 0.12 | 0.63 | 0.99 |
| exposed points and their rays | 0.22 | 23.8 | 48.5 |
| each cell's equations solved | 0.06 | 1.28 | 2.44 |
| the sun's deposit and the sky's | 0.07 | 2.10 | 4.10 |
| all | 0.8 | 29.1 | 58.1 |
| spheres | 123 | 126,443 | 250,036 |
| neighbours | 566 | 640,614 | 1,265,930 |

- **The rays are four fifths of it**, and their cost is the lists' far off: a ray
  asks the spheres of each list cell it crosses, 110 spheres a search on the 1,024
  clouds, where a brick far from the camera lists a whole cloud. The walk through the
  bricks itself is 8 ms of the 24.
- **With far clouds grown from fewer spheres** (128 within 4 km of the camera, then
  64, 30, 24, 21 and 11 a cloud by distance; a throwaway change to the placement, not
  in the tree) the same two skies hold 22,000 and 35,000 spheres and the cells take
  5.0 and 7.6 ms, the rays 3.2 and 5.1; the voxels' fill falls from 4.2 to 3.3 ms and
  from 2.9 to 1.6.
- **The reach of a ray matters little:** 20.7 ms at 500 m, 23.8 at 2 km, 33.6 at 8 km,
  on the 1,024 clouds.
- **Memory:** 790 MB for 262,144 places, made when the light is first asked for: 403
  of the exchanges' slots, 168 of the cells, 105 and 59 of what the kernels pass each
  other, 29 of what the frame gives, 25 of the neighbours.

## Against the model

`python/clouds/sphere_graph_solve.py` rebuilds a dump's cells from its spheres alone,
in float64 (`earth render --out-graph`), billows off.

| | 1 cloud 2 km off | 4 clouds, two grown into each other, at 2, 7 and 32 km |
| --- | --- | --- |
| spheres, cells | 123, 122 | 494, 477 |
| neighbours' lists that agree | all | all |
| faces of the same samples and jump | 414 of 414 | 1,738 of 1,738 |
| volumes | 5e-8 | 5e-8 |
| inverses, median and worst | 7e-6, 2e-5 | 9e-6, 1e-4 |
| exposed points | 2,574 of 2,574 | 9,737 of 9,737 |
| the light they take from cells | 8e-6 | 2e-4 |
| converged, the model's deposit: cells' values, light leaving | 0.03%, 0.01% | 0.07%, 0.10% |
| cells past their 32 slots of exchanges | 19 | 153 |

- **The sun's deposit is higher than the model's by what the voxels lack:** 3.6% for
  the clouds at 2 km, in voxels of 8 m; 9% at 7 km; 20% at 32 km, in voxels of 128 m.
  The model walks the smooth spheres, the device the frame's voxels, whose filtered
  root squared holds less cloud across a surface than the spheres do. It is the same
  cloud the view's own walk towards the sun passes.
- **32 slots of exchanges are few but harmless here:** a cell takes light from 23
  cells in the mean and 48 at most; what finds no slot counts as leaving the cell the
  light comes from most, and the converged solve moves by less than 0.1%. On the
  1,024 clouds 45,000 cells run out, which is not measured against anything.

## What the kernels' shape cost

- **A thread that carries a cell's whole state through a loop over memory is slow.**
  The rays first ran a thread a cell: 182 ms for the 1,024 clouds, though they test
  only 1.7 billion spheres a frame. Switching parts off showed neither the walk, the
  exchanges' writes nor the cell's local arrays to be the cost alone. A thread a ray
  that keeps only the ray, with the cell's sums each a thread's afterwards, takes 24
  ms; one cloud went from 23 ms to 0.2.
- **The same held for the inverse:** two copies of the block in a thread, 3.7 ms; one
  inverted in place, 1.3.
- **The sun's deposit walked from where a line leaves its sphere was biased by the
  voxels' fade,** low by 1%, 9% and 23% at the three distances; started below the
  surface instead it was high by 3%, 10% and 48%. Each node now walks the voxels to
  the next, a thread a line, and no depth is assumed.

## Not covered

- The sky's part of the cells, which no model checks.
- A large body near the camera.
- What 45,000 cells out of slots do to a sky's solve.
- The correction's table, fitted to the model's older counts.
