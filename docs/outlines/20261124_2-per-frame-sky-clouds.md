# A sky of clouds rebuilt every frame: outline

Superseded by `20261124_3-brick-sky-clouds.md`: the march through the spheres went,
the growth and the placement stayed.

Supersedes `20261124-device-sky-clouds.md`, whose code is kept on the branch
`cloud-cascades`. Approved 2026-11-24.

## The requirement

Cloud shape, lighting and rendering are all rebuilt every frame, on the device, for a
whole sky of animated clouds, at a playable frame rate. Spreading work over frames is
a later saving, not something the design may lean on.

**Target:** 126,000 spheres on screen, 1920 x 1080, an RTX 4090, 60 frames a second.

## Why the cascades' design could not meet it

- **Voxels.** One cloud's density bakes in 17 ms on the device
  (`docs/research/20261123-device-cloud-bake.md`).
- **Bricks about the camera.** What they cost follows how much sky there is, not what
  is on screen: 90 ms to list 126,000 spheres once.
- **The light's cells.** 768 rays a cell through the bricks and sampled faces: 656 ms
  for 126,000 spheres (`docs/research/20261124-sphere-light-scaling.md`), spent on a
  precision of 0.1% where the model itself is 10 to 30% from the reference in places.

## Principles

1. **Nothing is kept between frames** but settings and the tables every cloud shares.
2. **The cost follows the screen.** A far cloud is grown with fewer spheres, so the
   spheres' count is bounded by what the view can show.
3. **The sky's own hierarchy is the spatial structure.** A sky tile holds clouds, a
   cloud holds a run of spheres. A build kernel is a thread to a sphere doing
   closed-form work over its own cloud's run and the clouds beside it.
4. **Rays only where a view orders them.** Spheres are sorted into the tiles of a
   view, the camera's or the sun's, and a ray of that view walks its tile's list.
5. **The frame's time is the gate.** Every step is first built in its simplest form
   on a whole sky, timed per step; quality is then raised inside the budget.

## The frame

| step | what runs | target, ms |
| --- | --- | --- |
| place and grow | a thread to a sky tile places its clouds; a thread to a cloud grows its spheres from the seed and the time, as many as its size on screen asks | 1 |
| light geometry | a thread to a sphere: its cell among its cloud's spheres, the faces it shares, what its exposed surface sees | 3 |
| sun tiles and deposits | spheres sorted into tiles as the sun sees them; a sphere's sun lines each walk one list for the chord ahead | 2 |
| sweeps | the cells' fields solved from nothing | 2 |
| screen tiles | spheres sorted into screen tiles, front to back | 1.5 |
| march | a pixel walks its tile's list and marches inside the spheres it hits; the density is the spheres' and the tiled noise's at each sample, the light the spheres' fields | 6 |
| | | 15.5 |

The targets are budgets, not measurements.

## What is kept, replaced and deleted

- **Kept:** the sphere-graph light's model (cells, a polynomial a cell, sweeps, the
  two corrections), the sun's deposit along lines, the GPU's lap timers, the growth
  kernel's draft, `octaves`.
- **Brought back from `cloud-probes`:** the march that reads the density from the
  spheres, and the noise's tiling tables.
- **Replaced:** the cascades' sphere lists and the cells' build by rays and samples.
  The bricks stay only where the reference view needs a ray in any direction.
- **Deleted:** the voxel bake and everything that reads voxels.

## Order of work

1. **Playable first.** A sky of animated clouds regenerated every frame with each
   step in its simplest form, the light being the sun's deposit and `octaves` alone,
   and each step's milliseconds in the panel.
2. **The sphere light inside its 7 ms.** Rays, samples and sweeps chosen by
   experiment against the reference.
3. **The look.** How clouds animate, and how a far cloud's fewer spheres read, are
   judged in the viewer.

## Risks

- **Sweeps from nothing.** About 20 are needed and one costs 1.7 ms for 126,000 cells
  today: a sweep must get about ten times cheaper, or the solve go from coarse
  spheres to fine.
- **Long lists.** A screen tile on the horizon and a sun tile under a low sun hold
  many spheres; walks must end where the light is spent.
- **Far clouds with fewer spheres** change their look, and may pop as they near.
- **The reference** must read the same density function as the march, or the two are
  not one cloud.

## Where it stands

First measurements: `docs/research/20261124_2-per-frame-sky.md`.

- **Done, in its simplest form:** place, grow, sun tables, view cells and march, as
  the bench's `density = .spheres` with a sky of up to 45 by 45 clouds
  (`presets/sky-clouds.zon`). 1,024 clouds, 126,000 spheres, cost 7 to 11 ms a frame
  at 1920 x 1080 by the view.
- **Differs from the frame above:** the view's cells are tiles and slices by
  distance, unsorted, in place of sorted tiles; the sun's depths are tables a sphere,
  filled from its own cloud's spheres alone, in place of tiles as the sun sees them.
- **Billows are in** (`remeasured`, read at the march's samples within a band a
  sphere): 12.6 to 22 ms a frame for 1,024 clouds by the view.
- **Not started:** the sphere-graph light, one cloud's shadow on another,
  clouds grown with fewer spheres far off, shapes that change with time, aerial
  perspective, and the reference reading the spheres.
