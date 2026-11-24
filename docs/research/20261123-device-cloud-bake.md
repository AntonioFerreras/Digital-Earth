# Cloud shape and light builds on the device

Moving the host-side work of the procedural clouds (the voxel bake) and of the sphere-graph light
(the cell build) onto the GPU. Every part is timed on its own: host parts through `src/Laps.zig`,
one log line a job; a device part by the host's clock around its submit and a wait for the queue,
warm (a second bake in the same process: the first of a process is ten times slower, a fresh set of
kernels and textures after it is not).

All numbers: RTX 4090, seed 42, `passes`, 547 x 364 x 344 voxels (68.5 M), 123 spheres.

## Host baseline

| Shape bake part | ms |
|---|---|
| spheres (cluster growth) | 1.3 |
| rasterize | 75 |
| presmooth | 160 |
| distance (three transforms) | 800-850 |
| measure | 360 |
| calibrate (a sort of the band's noise, one thread) | 1040 |
| displace | 38 |
| majorants (one thread) | 290 |
| coarse distance (the probes' occupancy) | 200 |
| encode | 400 |
| density levels | 160 |
| majorant levels | 5 |
| layout depths | 18 |

The probes' layout is built too, 130 ms, though the sphere graph lights the cloud.

Cell build, 123 cells: volumes 8.6, deposit points 7.8, faces 2.5, fans 11, ranges, inverses and
fold 1; 31 ms. `noneNearer` asks every sphere of every point, so it grows with the spheres' square.

## Device shape bake (`src/render/CloudShape.zig`, `shaders/modes/cloud_shape.slang`)

A kernel to each host step, over the whole grid; bricks of 8 voxels farther from every sphere's
surface than the passes can move the cloud's are written as all inside or all outside without work.
The distance transform is the host's, cut off at the taps a pass needs (18, 8 and 5 voxels): exact
wherever a pass reads it. The noise's percentiles come from a histogram of 2^18 bins, with no
readback: the stretch and the mean stay in a buffer the displacement reads.

| Part | host ms | device ms |
|---|---|---|
| classify bricks | - | 0.2 |
| rasterize | 75 | 0.6 |
| presmooth | 160 | 2.7 |
| distance | 830 | 7.4 |
| measure | 360 | 2.8 |
| calibrate | 1040 | 1.2 |
| displace (the last writes the encoded density) | 38 + 400 | 2.1 |
| total | 2900 | 17 |

Against the host's encoded density: without billows every voxel is the same. With them 9,423 of
68.5 M differ (1.4% of those that hold the surface), 51 by more than 2 of 255: the stretch and mean
agree to a millionth, and a voxel whose side of the surface turns on that moves its neighbours'
distances in the next pass. Seed 7: 10,862 of 59.8 M, 52 by more than 2.

## The bench on the device's voxels

`passes` clouds and clouds without billows no longer touch the host's bake: the bench sizes the grid
from the spheres and `CloudShape.bake` writes the encoded density straight into the atlas, the
majorants and the density's levels into their textures, and the occupancy's distances into
LayoutDepths' texture. Three more parts, same clock:

| Part | host ms | device ms |
|---|---|---|
| majorants, three walk levels | 290 + 5 | 1.1 |
| density levels, five | 160 | 0.6 |
| occupancy distances (a whole-line transform at half resolution) | 200 | 1.0 |
| whole bake | 3,500 | 21 |

A process's only bake reads 21 ms to 97 ms by how busy the GPU was just before; 21 ms is the warm
figure. Set-up as a whole falls from 7.1 s to 3.7 s.

Against the host-voxel build, 960 x 540, 64 spp: the sphere-graph view differs by 0.002% of the
light, the path-traced reference by 0.04% (its walks part on the 9,423 voxels), the probes by 0.02%
(their layout has 195,153 leaves for 195,154) and the neural light, which reads the density's
levels, by 0.004%.

Still on the host: the spheres' growth (1.3 ms), the bakes of the other noise shapes, the noise
tables, the probes' layout search, and the light's cell build (31 ms, next). The host's `passes`
branch of `ProceduralCloud.generate` is no longer reached.
