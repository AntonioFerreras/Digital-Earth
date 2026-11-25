# The sphere light rebuilt every frame: outline

Proposed 2026-11-24, not yet approved. The light of
`docs/research/20261121-sphere-graph-light.md`, which the branch `cloud-dense` holds
as it last ran, made again on the frame's spheres and bricks
(`20261124_3-brick-sky-clouds.md`) in place of `octaves`.

## What the light is

Unchanged. Per sphere a cell, the part of its ball no overlapping sphere holds more
of. Per cell the fluence in the rescaled medium as a polynomial about the sphere's
centre: 10 coefficients for the sun, 4 for each of the sky's red, green and blue,
and per source the light leaving its exposed surface; 28 numbers. Diffusion, tested
by each monomial: the cell's own volume, the faces it shares with its neighbours,
its exposed surface, which leaks and takes in what the spheres it sees leave and
the sky. The sun's light is deposited along lines through each sphere. A march
reads the fluence at a point from the fields of the spheres about it, adds a
correction for what diffusion misses near a lit surface, the sun's single
scattering and the forward series.

Against the path-traced reference it was 4 to 5% off in the mean at 1080p, 9 to 19%
by extinction from 0.05 to 0.4 per metre, and 27% too bright on a backlit rim.

## Why it cannot be carried over

For 126,000 spheres, from nothing, as it was built (RTX 4090,
`docs/research/20261124-sphere-light-scaling.md`):

| part | ms | what makes it slow |
| --- | --- | --- |
| sphere lists in nested cascades | 90 | every sphere in every cascade, sorted |
| faces | 338 | 61 samples a face, each asked of every neighbour, twice |
| fans | 264 | 768 rays a cell walked through bricks and sphere lists |
| the cells' other parts | 54 | one serial thread places the sites |
| sun's chords, 64 lines a sphere | 29 | a walk a line through the lists |
| sweeps, 20 to 34 from nothing | 34 to 58 | 1.7 ms each |
| the march's read | per step | a list of spheres a brick, and two marches for the correction |

About 800 ms, for a budget of about 7.

## Proposal

1. **A cloud is solved by itself.** A group of threads to a cloud holds its spheres
   in shared memory, as the growth and the bricks' fill do: neighbours, volumes,
   faces, exposed points and their rays are all asked of at most 128 spheres, with
   no list, brick or cascade. Cells of two clouds exchange no light; clouds still
   shade each other, through the bricks. Measured before: two bodies 5 m apart light
   each other by 5 to 17%, and reading the other as one mean is 10% off at 5 m, 5%
   at 100 m, 0.5% at 400 m. A mean a cloud, exchanged between clouds whose boxes
   are near, can come later.
2. **Fewer spheres carry light far away.** A cloud's light is solved on the first
   spheres of its growth, the largest: all of them near, fewer by distance. Measured
   before on points through the cloud, the solve unchanged and only the read
   coarser: 62 of 123 spheres 2% rms, 23 spheres 8 to 13%, 13 spheres 18 to 26%. With
   all within 2 km, 62 to 8 km, 23 to 32 km and 13 past it, a sky of 1,024 clouds
   has about 18,000 cells for 126,000.
3. **The sun's chords are walked through the bricks**, not through the smooth
   spheres: a line's light then passes the billows and the other clouds as they are.
   64 lines a sphere that carries light.
4. **The solve starts from nothing every frame.** Sweeps inside the cloud's group,
   each cell reading the others' newest values, and first on the cloud's largest
   spheres alone, whose solution starts the rest. How many sweeps that needs for 1%
   is the second experiment below; block-Jacobi needed 20.
5. **The fluence is written into the bricks.** After the solve a kernel a brick
   writes the blended fluence, the sun's with its correction and the sky's three,
   at a few points an axis of the brick, into a second pool. The march then reads
   one filtered fetch a step, with no sphere list, and walks to the sun once a step
   for the single scattering and the forward series, where `octaves` walks twice.
   The fluence varies over a transport mean free path, 28 m at 0.2 per metre; a
   brick is 32 m.
6. **Fewer samples where the result does not move.** 512 points a volume were shown
   to be more than needed (128 gave the same error). Rays a cell (768) and samples a
   face (61) were never varied: the first experiment.

## The frame, as targets

| step | runs over | target, ms |
| --- | --- | --- |
| cells: neighbours, volumes, faces, exposed points, rays, inverses | a group a cloud | 3 |
| sun's chords through the bricks, deposits | a thread a line | 1 |
| solve from nothing | a group a cloud | 2 |
| fluence into the bricks | a group a brick | 1 |
| march | a pixel | less than now: one walk a step for two |

Targets, not measurements. The cells follow the bricks' fill, as the chords need
the density.

## Before any kernel, in NumPy

`python/clouds/sphere_graph_solve.py` holds the model. On the default cloud, three
suns, the fluence at 4,000 points against the full build:

1. **Rays and face samples.** 768 rays a cell down to 96, 61 samples a face down
   to 7.
2. **Sweeps from nothing.** Block-Jacobi against sweeps that read the newest
   values, with and without the start from the largest spheres, to 1% and 0.1%.
3. **Fluence on a lattice.** Read from points 8, 16 and 32 m apart, filtered,
   against read exactly, at 0.1, 0.2 and 0.4 per metre.
4. **The correction's two depths** from the bricks' mean densities in place of the
   full march.

Fewer spheres far off (2) is judged in renders at the distance each count would be
read from, once the kernels run.

## Decisions asked

1. Clouds solved one by one, no light exchanged between them for now.
2. Fewer spheres carrying light with distance, at the counts above to start.
3. The fluence in the bricks, read by one fetch, in place of a read from spheres.
4. The solve from nothing each frame, its sweeps set by experiment 2.

## Risks

- **The rays' cost.** They carry the accuracy: dropping the light along a sphere's
  rays moved a ratio from 1.16 to 0.50. If 768 a cell cannot come down, the cells
  will not fit 3 ms near the camera.
- **The fluence under the surface.** A brick that is all cloud has no voxels; it
  needs a slot of fluence where the view can reach it, as with the camera inside a
  cloud.
- **Shapes that change.** Every number of a cell follows its spheres, so a cloud
  that changes shape costs what a still one does: nothing here is cheaper for a
  still cloud.
- **The backlit rim** is the method's, and stays.
