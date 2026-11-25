# A sky of clouds in bricks of voxels, rebuilt every frame: outline

Supersedes `20261124_2-per-frame-sky-clouds.md`, whose march through the spheres
themselves is dropped: its sun shading did not match the voxels'. Decided 2026-11-24.

## The requirement

Unchanged: cloud shape, lighting and rendering are all rebuilt every frame, on the
device, for a whole sky of animated clouds, at a playable frame rate.

**Target:** 126,000 spheres, 1920 x 1080, an RTX 4090, 60 frames a second.

## The design

- **Density is voxels in a brickmap.** A brick is 8 voxels an axis.
- **Cascades that do not overlap.** Cubes of bricks about the camera, each with
  bricks twice the edge of the one before's and as many an axis; a point belongs to
  the finest cascade that holds it and is stored in no other.
- **Sparse by construction.** Where clouds lie is known before any voxel is made: a
  lattice of tiles now, a coverage noise later, says where a cloud is; a cloud's
  spheres, each grown by the most its billows can displace it, say which bricks its
  surface may cross. Only those bricks get voxels. A brick wholly inside one sphere
  is a flag, and so is air.
- **Spheres, not clouds, past the growth.** What fills the bricks asks only which
  spheres lie near a place, of lists of the spheres on the cascades' own cells
  (`20261124_4-per-frame-sphere-light.md`, the proposal's first two points).
- **A voxel is a function of its point.** `remeasured`: the union of the spheres
  that reach its brick, as their billows displace them, read at the point with no
  neighbouring voxel. `passes`, which smooths and remeasures over neighbours, is left for later.
- **Nothing is kept between frames** but settings and the noise's tables.

## The frame

| step | method | state |
| --- | --- | --- |
| place clouds | a thread to a tile of the lattice about the camera | done; coverage noise not started |
| grow spheres | a group of 96 threads to a cloud | done |
| bounding spheres | a thread to a sphere measures its billows' band | done |
| list spheres | a thread to a sphere counts it into the cells that list it, a thread to a cell places its list, a thread to a sphere writes itself there | done |
| allocate bricks | a group of 64 threads to a sphere marks its bricks and claims slots | done |
| fill voxels | a group to a brick, a thread to a sample: `remeasured` off the spheres the brick's four cells list | done |
| skip air | the bricks' table, a flag per 8 bricks an axis, the rows of a cascade that hold cloud | done |
| sun's light | a march towards the sun through the bricks at every step of the view, by the bricks' mean densities once deep | done, slow near a cloud |
| high order scattering | `octaves`, its depths marched through the bricks | done |
| render | a pixel walks the bricks from cascade to cascade | done |
| reference | path tracing through the same bricks, by delta and ratio tracking | done |

Measurements: `docs/research/20261124_3-brick-sky.md`.

## Sizes, to start

- 7 cascades of 128 bricks an axis; the first's bricks are 32 m and its voxels 4 m,
  so it reaches 2 km from the camera and the seventh 131 km. Bricks of 16 m made the
  light's walk near the camera three times as long.
- A pool of 262,144 bricks, 9 samples an axis each so that a filtered read stays in
  its brick: 191 MB.
- Lists of 4,194,304 words, a word a listing: 16 MB; a word to each of the 16.8
  million cells for where its list is, 67 MB; and the cells that list any, 8 MB.
- 512 spheres a brick's voxels are read from at most.

## Known to be weak

- **The light near a cloud.** Every step of the view marches to the sun through the
  bricks; a cloud that fills the frame marches in 15 to 21 ms, the volumes' in 9.
  The light wants to be made once a frame in the bricks, not once a step of the
  view.
- **Voxels on screen.** They are 4 m out to 2 km, and past that 1/512 to 1/256 of
  their distance: 2 to 4 pixels at a 60 degree field of view, 4 to 8 at 31 degrees.
  A cloud near the camera is softer than its 2 m volume was.
- **Bricks off screen** are filled like those in view: about five in six from the
  side.
- **Seams between cascades** are not blended.
- **The filter** is trilinear; the volumes' march reads tricubic.
- **The light is `octaves`**, which the reference shows to be too hard in the
  creases. The sphere light comes next, built on the frame's spheres.
- **Past the last cascade** there is no cloud.

## What went

The dense volume a cloud, its bake by `passes`, the growth on the host, the march
through the volumes, and the sphere-graph light as it was wired to them (spheres
from the host, lists in nested cascades, cells built on change) are out of the tree.
The branch `cloud-dense` holds them as they last ran; `cloud-cascades` and
`cloud-probes` hold what went before. `python/clouds/sphere_graph_solve.py` stays as
the light's model in NumPy.
