# The sphere light rebuilt every frame: outline

Proposed 2026-11-24. The spheres' lists (1 and 2 below) were approved that day and
are built; the light itself is not yet approved. The light of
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

## The rule

Decided 2026-11-24: clouds exist only where shapes are generated. What generation
leaves is one collection of spheres, and everything after it, the bricks' fill and
the light, asks only of spheres near a place. A cumulus of a hundred spheres, a
cumulonimbus of thousands and a deck that runs to the horizon are then the same
case.

A sphere carries what the steps after need of it: its centre and radius, the sphere
it grew on, and the frame its billows are read in (their seed, scale and turn),
which is all that is left of its cloud.

## Proposal

1. **One structure lists the spheres, on the cascades' own cells.** Each cascade
   gets cells at four levels, a brick, 2, 4 and 8 bricks an axis, the last a group. A
   sphere is listed in every cascade it reaches, at one level there: the finest whose
   cells are as wide as twice its reach, so in eight cells at most, or the coarsest
   where it is larger still. A list's length then follows how the spheres overlap
   and not how large they are beside the bricks: near the camera a sphere spans
   thousands of bricks and is listed in eight cells of groups; far off a brick spans
   whole clouds and lists what lies in it. A cell's word points into one pool where
   its list sits, its count and then its spheres. Built by a count a sphere, a place
   a cell and a fill a sphere, with atomic adds and nothing sorted.
2. **How it is asked.**
   - **A brick** (the voxels' fill, and later the fluence written into it): the four
     cells that hold it, one a level; a sphere is in one of them at most. The four
     clouds a brick held at most, and the clouds' ids on its slot, go.
   - **A point** (what a ray met, a point outside a sphere's own ball): the finest
     cascade that holds it, then the same four cells.
   - **A sphere's neighbours** (once a sphere, for its cell and faces): in each
     cascade it reaches, the cells it touches at its own level and the coarser ones,
     eight a level at most, so the smaller of a pair finds the larger and tells it. A
     pair listed together in several cells counts in the one that holds the middle
     of its overlap. Every other point a cell asks about lies in its own ball, and is
     asked of its neighbours alone.
   - **A ray** walks the bricks' voxels to what it meets, then asks as a point.
3. **Fewer spheres carry light far away, sphere by sphere.** A sphere carries light
   where it is large enough on screen; one that does not gives its volume to the
   sphere it grew on. Measured before on one cloud, the solve unchanged and only
   the read coarser: 62 of 123 spheres 2% rms, 23 spheres 8 to 13%, 13 spheres 18 to
   26%. A deck near and far at once is then fine near and coarse far.
4. **The sun's chords are walked through the bricks**, not through the smooth
   spheres: a line's light then passes the billows and every other sphere's as they
   are. 64 lines a sphere that carries light.
5. **The solve starts from nothing every frame, coarsest spheres first.** Light
   moves a cell a sweep, so a body many cells across cannot be swept from nothing in
   a few sweeps at its finest. The radius classes are the levels: the largest
   spheres are solved first, each finer class starts from the class above. How many
   sweeps a level that needs is the second experiment below, on a small cloud and
   on a large body.
6. **The fluence is written into the bricks.** After the solve a kernel a brick
   writes the blended fluence, the sun's with its correction and the sky's three,
   at a few points an axis of the brick, into a second pool, off the brick's own
   list of spheres. The march then reads one filtered fetch a step and walks to the
   sun once a step for the single scattering and the forward series, where
   `octaves` walks twice. The fluence varies over a transport mean free path, 28 m
   at 0.2 per metre; a brick near the camera is 32 m.
7. **Fewer samples where the result does not move.** 512 points a volume were shown
   to be more than needed (128 gave the same error). Rays a cell (768) and samples a
   face (61) were never varied: the first experiment.

What this takes back from the first proposal: a cloud's spheres held in a group's
shared memory would have made every question a loop over 128 spheres with no
structure at all. The lists are the price of having no clouds. What they cost is in
`docs/research/20261124_3-brick-sky.md`.

Far off the lists are short only where far clouds are grown with fewer spheres, as
the view can show; until growth does that a far brick lists every sphere in it, as
its four clouds' did.

## The frame, as targets

| step | runs over | target, ms |
| --- | --- | --- |
| spheres into the cells' lists | a thread a sphere, a thread a cell | 0.5 |
| cells: neighbours, volumes, faces, exposed points, rays, inverses | a thread a cell, through the lists | 3 |
| sun's chords through the bricks, deposits | a thread a line | 1 |
| solve from nothing, level by level | a thread a cell | 2 |
| fluence into the bricks | a group a brick | 1 |
| march | a pixel | less than now: one walk a step for two |

Targets, not measurements. The cells follow the bricks' fill, as the chords need
the density.

## Before any kernel, in NumPy

`python/clouds/sphere_graph_solve.py` holds the model. The fluence at points through
the spheres against the full build, three suns, on the default cloud and on a large
body made of many of the recipe's clouds grown into each other:

1. **Rays and face samples.** 768 rays a cell down to 96, 61 samples a face down
   to 7.
2. **Sweeps from nothing.** Block-Jacobi at the finest alone, against level by
   level, and against sweeps mixed every few (alternating Anderson-Jacobi, Pratapa,
   Suryanarayana and Pask 2016; the reference mixes every sweep at depth 2 and takes
   10 to 14 sweeps where plain ones take 22 to 26), to 1% and 0.1%, on both bodies.
   A mix needs sums over a body's unknowns, so it is tried over the whole and over
   regions of it.
3. **Fluence on a lattice.** Read from points 8, 16 and 32 m apart, filtered,
   against read exactly, at 0.1, 0.2 and 0.4 per metre.
4. **The correction's two depths** from the bricks' mean densities in place of the
   full march.

Then, on the device, before the light's kernels: a sphere's neighbours and a point's
spheres asked of the lists, timed on the sky and on the large body.

## Decisions asked

1. One collection of spheres after generation; the bricks' fill and the light know
   no cloud. (Decided.)
2. A sphere's billows read in a frame it carries, in place of its cloud's record.
3. Fewer spheres carrying light with distance, sphere by sphere.
4. The fluence in the bricks, read by one fetch.
5. The solve from nothing each frame, coarsest first, its sweeps set by experiment.

## Risks

- **The rays' cost.** They carry the accuracy: dropping the light along a sphere's
  rays moved a ratio from 1.16 to 0.50. They are asked through a structure again,
  which is what took 264 ms before; if 768 a cell cannot come down, or a ray's walk
  and the point asked at its end are slow, the cells will not fit 3 ms.
- **Large bodies from nothing.** If level by level does not settle a body
  kilometres across in a few sweeps, the solve must keep the frame before's
  answer, which is the saving put off till later.
- **The fluence under the surface.** A brick that is all cloud has no voxels; it
  needs a slot of fluence where the view can reach it, as with the camera inside a
  cloud.
- **The backlit rim** is the method's, and stays.
