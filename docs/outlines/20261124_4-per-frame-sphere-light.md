# The sphere light rebuilt every frame: outline

Proposed 2026-11-24 and approved that day, the lists first and then, after the
experiments, the light. The lists and the cells are built; "Where it stands" below
says what is not. The light of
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
5. **The solve starts from nothing every frame, each sweep weighted with the one
   before it** (Chebyshev's semi-iteration, by one radius the sweep's eigenvalues are
   taken to lie within): 15 to 26 sweeps bring every body tried within 1%, where
   plain sweeps take 14 to 112. It keeps one more copy of the unknowns and sums
   nothing. Solving the coarsest spheres first, as first proposed here, did not
   help, and mixing sweeps by least squares helped less and needs sums.
6. **The fluence is written into the bricks.** After the solve a kernel a brick
   writes the blended fluence, the sun's and the sky's three, at three points an axis
   of the brick, into a second pool, off the brick's own list of spheres: 1 to 2% off
   a read at the point. The sun's correction is either baked there, its two depths
   walked through the bricks' mean densities (2% more), or taken at the march's
   point from the walk towards the sun the march makes anyway and a walk past
   through the means (0.5% more), the lattice then holding the slope too. The march
   reads one filtered fetch a step where `octaves` walks twice.
7. **Fewer samples where the result does not move.** A cell takes 48 points on its
   sphere's surface with 4 rays each (96 points where they fit: the points carry the
   accuracy, not the rays), 7 samples a face, 128 points a volume, and the sun's
   deposit along 64 lines of 4 nodes. Against the traced fluence that is 13.8% off
   where the model as built is 12.6%, and with 96 points 11.9%.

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

Done 2026-11-24: `docs/research/20261124_4-sphere-light-experiments.md`. Points 5 to 7
above are as the experiments left them. A sphere's neighbours and a point's spheres
asked of the lists are timed in `docs/research/20261124_3-brick-sky.md`.

## Decisions asked

1. One collection of spheres after generation; the bricks' fill and the light know
   no cloud. (Decided.)
2. A sphere's billows read in a frame it carries, in place of its cloud's record.
3. Fewer spheres carrying light with distance, sphere by sphere.
4. The fluence in the bricks, read by one fetch.
5. The solve from nothing each frame, by weighted sweeps.

## Risks

- **The rays' cost.** They carry the accuracy: dropping the light along a sphere's
  rays moved a ratio from 1.16 to 0.50. They are asked through a structure again,
  which is what took 264 ms before; if 768 a cell cannot come down, or a ray's walk
  and the point asked at its end are slow, the cells will not fit 3 ms.
- **The sweep's cost.** 16 sweeps at the 1.7 ms a sweep took for 126,000 cells are
  27 ms. A sweep must get ten times cheaper, by shorter lists of exchanges and by
  fewer spheres carrying light, before the solve fits 2 ms.
- **The radius the weights take.** 0.95 served every body tried, the thickest 1.3 km;
  a thicker one converges slower, not wrongly.
- **The fluence under the surface.** A brick that is all cloud has no voxels; it
  needs a slot of fluence where the view can reach it, as with the camera inside a
  cloud.
- **The backlit rim** is the method's, and stays.

## Where it stands

- **Built and checked against the model:** the lists; the cells: neighbours, volumes,
  faces, exposed points and their rays, each cell's equations solved, and what the
  frame's sun and sky give them (`docs/research/20261124_5-sphere-light-cells.md`);
  the solve by weighted sweeps; and a march that reads it, with the sun's correction
  and the forward series (`docs/research/20261125-sphere-light-on-screen.md`). The
  bench's `sphere_light` puts it in place of the octaves.
- **Differs from the proposal:**
  - A face is kept as the samples its two cells share and the weight of the jump, 12
    bytes, for a sweep to sum again, not as a matrix of 400.
  - A cell's exchanges lie in 32 slots; what finds none counts as leaving the cell the
    light comes from most.
  - A ray is followed as far as a setting, 2 km, and sees the sky past it.
  - The sun's deposit walks the voxels from node to node of a line, assuming no cloud
    between.
  - The march reads the fluence at each step from the spheres its brick's cells list,
    and walks the voxels both ways along the sun for the correction: point 6, the
    fluence in the bricks, is not built, and the march costs twice the octaves'.
- **Not built:** fewer far spheres (point 3), without which the rays take 25 ms and
  the sweeps 12 on 1,024 clouds; the fluence in the bricks (6).
