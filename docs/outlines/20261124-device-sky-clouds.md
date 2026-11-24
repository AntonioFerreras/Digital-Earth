# Clouds on the device at sky scale: outline and plan

Superseded by `20261124_2-per-frame-sky-clouds.md`: this design rebuilds on change, not every
frame. Its code is on the branch `cloud-cascades`.

Everything a cloud needs, from its seed to its pixels, as GPU kernels, over one
structure that holds every cloud of the sky: nested cascades of bricks about the
camera, each brick with the spheres that reach it and, where the cloud's surface
crosses it, its voxels. The host keeps settings, the camera and the schedule of
dispatches; it reads nothing back that decides what runs.

## What is true now

Measured on the bench's default cloud, seed 42: 123 spheres, 547 x 364 x 344 voxels
of 2 m (`docs/research/20261123-device-cloud-bake.md`,
`docs/research/20261121-sphere-graph-light.md`).

| step | where | cost | scales as |
| --- | --- | --- | --- |
| sphere growth | host | 1.3 ms a cloud | spheres squared, a cloud at a time |
| shape, `passes` | device | 21 ms warm (3.5 s on the host before) | voxels of a dense box per cloud |
| shape, the other `Noise` kinds | host | seconds | the same |
| noise tables (`BillowTables`, `ErosionTables`) | host | at start | fixed |
| per-cloud sphere lists (`CloudGrid`) | host | per placement | cells x spheres |
| cell build (`SphereCells.build`) | host | 31 ms a cloud | spheres squared |
| the light's sphere grid (`list_spheres`) | device | every frame | cells x every sphere |
| sun deposit (`measure_rates`) | device | every frame | points x every sphere |
| sweeps, deposits | device | every frame | cells |
| sun depth map | device | on change | one 256 cubed box over all clouds |
| probe layout search | host | 130 ms | the probe estimator's only |
| march, reference | device | per pixel | dense boxes, four at most |

What does not survive a sky of thousands of clouds:

- **Dense boxes per cloud** in one atlas, four volumes at most.
- **Loops over every sphere**: the sphere grid's build, the sun deposit's chords, the
  cell build's ownership tests, face search and rays.
- **Caps**: 1,024 spheres, 4,096 cells, 16 spheres a list, 96 grid cells an axis.
- **Work every frame that nothing changed**: the sphere grid and the deposit are
  rebuilt each frame with the sun and the clouds still.
- **The light's memory**: a cloud's cells, faces, exchanges and deposit points take
  1.7 MB (123 cells, 456 faces, 6,183 exchanges, 36,996 points). Five thousand
  clouds at that detail are 8 GB and 185 million sun marches a relight.
- **The GPU layer**: `en_cmd_dispatch` takes its thread count from the host, so a
  kernel over a list the device built must run over the list's capacity; there are
  no timestamp queries, so a pass is timed by waiting for the device to go idle.

## The structure

### Cascades

- **Nested cubes about the camera.** Cascade c is a grid of bricks whose edge is
  twice that of cascade c - 1; every cascade has the same count of bricks an axis,
  clipped along the vertical to the altitudes that can hold cloud. A point belongs
  to the finest cascade that holds it.
- **Sizes, to start:** a brick of 8 voxels, cascade 0's voxel the bench's 2 m, 128
  bricks an axis. Cascade 0 is then 2 km across, cascade 7 262 km with voxels of
  256 m: eight cascades reach the horizon. A voxel is 2 to 4 pixels at 1080p
  and a 60 degree field of view wherever its cascade is the finest; 256 bricks an axis halves that. Both are
  settings, and you judge the look.
- **One table per cascade,** an entry per brick: where its sphere list starts and
  how long it is, its voxels' slot in the pool or that it is all air or all cloud,
  and its majorant. The table is the majorant grid the walks step through, and its
  coarser walk levels are its own reductions.
- **Addressed toroidally,** so that a step of the camera rebuilds the bricks that
  entered and leaves the rest where they are.
- **A read that finds nothing falls through** to the next cascade out: a brick not
  yet made, or one the pool had no room for, shows as its coarser self. It is the
  only overflow path; the host never learns of it except as a count in the panel.

### Spheres

- **Cloud records**, one per cloud: seed, place, scale, and where its spheres start.
- **One pool of spheres** for the sky, grown by a kernel, a thread to a cloud, in
  the order the host grows them now: large first, each with its parent. A cloud's
  spheres at a coarser level are a prefix of that order with the rest merged into
  their ancestors, so a far cloud costs a few.
- **Sphere lists in the cascades' bricks**, of any length, built in three kernels:
  count per brick, claim a range by an atomic add, fill. Linear in the entries, no
  sort, no cap. A cascade's lists are rebuilt whole when it steps or its spheres
  change; that is cheap enough not to need the toroidal bookkeeping.

### Density

- **Voxels only where the surface is.** A brick wholly inside or outside the cloud
  is a flag in the table. The others hold 8 cubed voxels of 8 bits in a pool
  shared by the cascades, each stored with its high side's apron so that one
  filtered fetch reads what the dense texture would have.
- **Baked through a window.** `cloud_shape.slang`'s kernels keep working on a dense
  scratch box. The box is laid over a part of a cascade, with a halo as wide as the
  kernels reach (the Gaussian's taps and the three distance passes', about 6 bricks
  at cascade 0 and half that each cascade out), and its inner bricks are copied to
  the pool. A window that no sphere reaches is not run.
- **Each cascade is baked from the spheres at its own voxel**, not reduced from a
  finer one, which covers only its middle. A pass of the billows whose elements are
  smaller than the cascade's voxels can show is left out there, as is the crease
  rounding.
- **The coarser cascades are the density levels.** A sun march reads further
  cascades as it gets further from its start, where it reads `levels` now.
- **One calibration for every cloud** (a change of look, decided for now). Today a
  pass stretches its noise by that cloud's own percentiles and takes that cloud's
  own mean. A window cannot do that without the result depending on where the
  window lies, and a cloud that crosses two windows would get a seam. The noise's
  percentiles and mean are measured once at start, over the noise itself, and
  serve every pass of every cloud.

### Light

- **The cells, built on the device from neighbours alone.** Pairs of overlapping
  spheres are found brick by brick from the lists, each pair by the brick that
  holds a fixed point of its overlap, so once. Ownership tests, faces and the
  inverse then see a sphere's neighbours only, and the fans' rays walk the bricks.
  Variable lists (faces, exchanges, points) take the count, claim, fill form.
- **The sun's deposit by marching the cascades**, in place of the chords through
  every sphere and of the sun depth map, which both go.
- **Nothing runs while nothing changes.** Cells are built for the spheres that
  entered a cascade and their neighbours. Deposits and sweeps run when the sun or
  the spheres change, for every cell they touch, in that frame; the unknowns are
  already kept between frames.
- **Solved at full detail, read coarser with distance** (proposed, see The light at
  sky scale below).

### Rendering

- **The march** walks the tables' majorants from cascade to cascade, reads density
  with one table load and one filtered fetch, the light from the brick's list, and
  the sun by marching, as you chose for now. Its step follows the cascade's voxel.
- **The reference** tracks through the same medium, so that the two are compared
  over one field.
- **Later, not planned here:** the sun's transmittance kept in the cascades, were
  marching it at every step to cost too much.

## The light at sky scale

A cell today, from the default cloud's 123 cells, 456 faces, 6,183 exchanges and
36,996 deposit points, and what each part would take:

| per cell | now | proposed |
| --- | --- | --- |
| cell record, ranges | 0.8 kB | 0.8 kB |
| faces, 3.7 of 624 B | 2.3 kB | 2.3 kB |
| exchanges, 50 of 112 B | 5.6 kB | 1.8 kB packed, less once far ones link to ancestors |
| deposit points and rates, 300 of 20 B | 6.0 kB | none |
| unknowns and the frame's deposits | 0.3 kB | 0.3 kB |
| all | 15 kB | 4 to 5 kB |
| 300,000 cells | 4.5 GB | 1.2 to 1.6 GB |
| sun evaluations a relight | 300, each over every sphere | a few dozen, each a walk through bricks |
| read per sweep | about 16 kB | about 4 to 5 kB |

- **Deposit by columns, no stored points.** The sun's deposit at a point is
  sigma' exp(-sigma' chord), the chord being the union's length towards the sun. Along
  a line towards the sun inside a sphere the chord is the distance to the sphere's
  far side plus one number, the chord past it, so the deposit along the line is an
  exponential and its integral against each monomial is closed. A cell is its
  ball cut by the planes of its neighbours and of its sphere's other sites, which
  cut a line into intervals exactly. A sphere then takes lines over its disc as the
  sun sees it, each with one chord past the sphere, found by walking the bricks'
  lists. The lines are made in the kernel from the sun's direction; nothing is
  stored. The count of lines is the one that reproduces today's deposits.
- **Exchanges packed and linked by distance.** An exchange is 16 numbers and a cell
  index in 112 B; halves and no padding make it 36 B. A fan's ray that ends on a
  far sphere is recorded against that sphere's ancestor, whose leaving light is the
  mean of its descendants', gathered once a sweep, so that a cell's exchanges stay
  a bounded few however many clouds it sees.
- **A sweep a thread to a cell**, not to a row, so that each exchange's and face's
  values are read once and not seven times.
- **Solve fine, read coarse.** Every sphere keeps its cell, wherever it is: the
  solve is not coarsened, which is what cost accuracy before (0.82 over the 63
  large spheres). What coarsens is the read. Each cloud's spheres form a tree: the
  growth's parents, and above the first row merged spheres up to one for the
  cloud. A node's field is its descendants' fields re-expanded about its own centre
  and averaged by volume, a fixed linear map applied after the sweeps. A cascade's
  lists hold the nodes whose size suits its bricks, so a list is as short at the
  horizon as at the camera.
- **Dirty only.** Cells are built when their spheres come into the outermost
  cascade and then stand. Deposits and sweeps run for the cells the sun's move or
  a cloud's change touched, all of them in that frame. With nothing changing the
  light costs the march's reads and no more. Spreading a change over frames is
  left until a measurement asks for it.
- **Storage that streams.** Faces and exchanges live in pages of a fixed size
  claimed from a stack of free pages, so that clouds come and go without the
  buffers fragmenting.

What is not known, each a short experiment on today's build before the cell build
is ported, since they decide what it writes:

1. How many lines a sphere needs for the deposits to match the points', and the
   renders with them.
2. How a cell's exchanges spread: how few carry nearly all the weight, and the
   error from linking the far ones to ancestors.
3. The error of reading a node in place of its descendants, per level, at the
   distance that level would be read from.
4. How many sweeps a small move of the sun needs from the last solution. At 32 a
   frame, a relight of 300,000 cells reads about 40 GB, a tenth or two of a second
   of the device's time; this is an estimate until phase 0's timers measure it.

## Decisions

1. **One noise calibration for all clouds.** Yes, for now. Today a
   pass measures three numbers over one whole cloud: the noise's 2nd and 98th
   percentiles over the pass's reach, which it stretches to 0 and 1, and the
   stretched noise's mean over the surface, which it takes off so that the surface
   moves as far in as out. A window holds part of a cloud, or several, so the same
   numbers measured over a window would differ from the next window's and from
   the next cascade's, and the surface would step where they meet. The other way
   to keep it seamless is to measure each cloud's numbers once as it is made, by
   baking the whole cloud coarsely, and to store them with it; that keeps today's
   look, costs a bake per cloud, and each voxel must then know which cloud it is
   of, which two clouds that touch do not settle.
2. **The analytic shapes:** `spheres_1..3`, `eroded`, `surface`, `point`, the
   erosion tables and the march through sphere density go. `remeasured` stays, with
   the billow tables it reads, built on the device: it is a function of a point,
   its spheres and the calibration alone, so it fills a brick with no window and
   no halo, and phase 4 times it against the passes.
3. **The probe and MRPNN estimators, the probe layout and cache, and the `.ecld`
   volumes** stay on the old dense path while the port runs and go at its end.
   `octaves` stays and is ported: it reads only what the march reads.
4. **Where a sky's clouds come from.** Unanswered; the plan assumes a kernel that
   fills cloud records per tile of ground from a hash, with clouds per square
   kilometre and a size range as settings.
5. **The host's growth, bake and cell build** are deleted once the device's match
   them.
6. **The light with distance.** Open until the experiments above; the proposal is
   to solve every sphere and coarsen only the read.
7. **The backlit rim** is the method's and not the port's: the port keeps it as it
   is, and it is looked into apart.

## Plan

Every phase ends with a table of its parts' times, each from a GPU timestamp, with
the resolution, the sphere and cloud counts beside it, and with renders for you to
look at. Scaling is shown on fields of 1, 100, 1,000 and 5,000 clouds from phase 2
on.

0. **The GPU layer.** Indirect dispatch and timestamp queries in the native shim and
   its Zig wrappers; a counter and claim helper for lists built on the device; a
   delayed, non-blocking read of counters for the panel alone. Done when today's
   passes are each timed by a query and a kernel runs over a count the device wrote.
1. **Spheres on the device.** Cloud records, the growth kernel, the one pool with
   parents and levels; the caps of 1,024 spheres go. Done when seed 42 grows the
   cloud the host grows, or one you accept as the same where the device's sines
   differ, and 5,000 clouds grow in a time reported per part.
2. **Cascades and sphere lists.** The cascades' tables, the lists' three kernels,
   the march's light read through them; `list_spheres`, the dense sphere grid and
   `CloudGrid` go. Done when the bench's renders match today's and the lists' build
   is linear over the four fields.
3. **The cell build on the device.** Kernels for sites, neighbour pairs, volumes,
   deposit points, faces, fans, inverses and the fold, each timed. The inverse in
   32 bits with the basis scaled to the cell if that holds the solution, else in
   64. Done when the unknowns match the host's within the solve's own tolerance,
   the renders match, and the build is linear in spheres.
4. **Density in the cascades.** The pool and its claim, the window bake with the
   shared calibration, the fall-through read; the march, the reference, the sun's
   march and the deposit all through the cascades; the atlas, majorant and level
   textures, `measure_rates`' chords and the sun depth map go. Done when one cloud
   in cascade 0 matches the dense bake voxel for voxel apart from the calibration,
   a sheet shows the same cloud in each cascade, and the pool's sizes are set from
   measured brick counts.
5. **A sky.** The tile kernel that places clouds; toroidal stepping; what is dirty;
   the light's tree nodes for the far cascades' reads. Done when a flight
   through 5,000 clouds holds the targets below.
6. **In the viewer's sky.** The cascades' frame following the planet's curve, the
   atmosphere over and through the clouds, the mode in the viewer.
7. **Removals**, by the decisions above.

Phases 0 to 2 change nothing you see. The light's experiments come before phase 3,
whose kernels they shape. Phase 4 needs decision 1.

## Where it stands

As of 2026-11-25, on `zig-slang`, every step a commit:

- **Removed:** the probes, MRPNN, the `.ecld` volumes, the analytic shapes, the march
  through sphere density, the sun depth map and the host's voxel bake. All of it is
  on the branch `cloud-probes`. `remeasured` is among what went and comes back in
  phase 4 as a way to fill bricks.
- **Phase 0, done:** indirect dispatch and timestamp timers in the shim;
  `src/render/GpuLaps.zig` times each part of a frame on the GPU, in the offline
  render's last line and in the panel.
- **Phase 2, done:** `src/render/clouds/Cascades.zig` and
  `shaders/modes/cloud_cascades.slang`: seven cascades of 128 bricks an axis, 32 m
  the first's, each brick a list of any length, sorted so that a read stops early. A
  list holds every sphere that reaches its brick, flagged where it has no cell.
- **The sun's deposit along lines, done:** 64 lines a sphere, the setting
  `graph_lines`; no deposit points are stored.
- **Phase 3, done:** `shaders/modes/cloud_cells.slang` measures the cells on the GPU,
  a thread to a cell; neighbours, the fans' rays and the sun's chords go through the
  bricks; the host's cell build is gone. Deposits and sweeps run only once the light
  or the cells change.
- **Measured** to 126,000 spheres
  (`docs/research/20261124-sphere-light-scaling.md`).

Changed from the plan above:

- **The spheres' growth on the device comes after phase 4**, not first: while a cloud's
  voxels are a dense box, the host must know the box's size, so it must know the
  spheres. The kernel is written and compiles, and is not yet in the tree's build.
- **The sphere lists' bricks are 32 m, not the density's 16 m:** a list as fine as the
  voxels' bricks costs eight times the entries for a read no faster.
- **A sweep stays a thread to a row.** A thread to a cell over packed exchanges was
  measured twice as slow (`docs/research/20261124-sphere-light-scaling.md`), so the
  exchanges keep their 112 B for now.

Known to be weak:

- **A far cascade's list holds whole clouds.** 19 km from a cloud the march is a
  quarter slower than before the cascades, and the sun's chords grow faster than the
  spheres past 18,000. This is what the tree's nodes are for, and their first
  experiment was not clean (8 to 26% rms at the coarse levels).
- **The sphere lists take 181 ms to build for 126,000 spheres**, every cascade at
  once; a step of the camera rebuilds only the cascades that moved, which is not
  timed yet.
- **`python/clouds/sphere_graph_solve.py` still sums the deposit over points**, so it
  no longer checks the device's deposits closely.

## Targets

Proposed, on the 4090 at 1080p, for you to change:

- **Still camera, still sun:** no shape or light kernel runs; the frame is the march.
- **Flying, or the sun turning:** each part's time per frame reported; no work is
  spread over frames until those times ask for it.
- **Memory:** cascades, pools and light within 4 GB for 5,000 clouds.
- **Start:** the first frame within a second, cascades filling from the coarsest in.

## Risks

- **The light at scale** (above): memory and relight time per level are estimates
  until phase 5 measures them.
- **Seams between cascades:** a cloud's fine billows end where the next cascade
  begins. A blend over a band of bricks is the first answer; you judge it.
- **The window's waste when stepping:** a step one brick deep bakes a slab a brick
  and two halos thick. Stepping several bricks at once bounds it; phase 5 measures it.
- **The curve of the planet:** past cascade 4 the ground falls away by more than a
  voxel, so the far cascades' frame must follow altitude, and a straight ray bends
  in it. Phase 6 works out the walk.
- **Thread imbalance:** a kernel a thread to a sphere or a cloud does unequal work.
  Where a timing shows it, the kernel is cut by brick instead.
- **Device differences:** 64-bit integers for the growth's generator and 64-bit
  floats for the inverse are used only if the shim reports them; the plan's
  defaults avoid needing either.
