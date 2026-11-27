# The sphere light's cells cut on the device: outline

Proposed 2026-11-26 and built the same day behind `sphere_light_cells`, the default
since 2026-11-27. The sphere light is wrong on optically large spheres, and cutting a sphere's
cell into smaller ones mends it (`docs/research/20261126_2-sphere-light-large-clouds.md`,
which has what the built cut measures against the reference and what it costs); the
NumPy solve does so (`python/clouds/sphere_graph_solve.py`, `build`'s `limit`). This
is how the frame's cells on the device do, and what it was thought to cost.

Built otherwise than below: the cut cells lie past the sphere pool's places in the
cells' own buffers, counted out by `place_cuts`; a cell keeps 32 slots for faces,
each a cell past it and a bit a sample; no table of the faces inside a sphere, each
pair of sites is sampled every frame; a fan's stretch names the cut cell its light
leaves, in the whole cells' exchanges too, where the first stage reads that cell's
sphere; and in the bench 4 sweeps of the cut cells, 31 samples of a face between a
sphere's cells and 16 lines to the sun, to the cells' count to the two thirds, do
as well as the counts found in NumPy.

## What is cut

A sphere whose radius is more than a limit of transport mean free paths. The limit
is 5.2: at 0.2 per metre it takes clouds 2 and 4 times the recipe's size from 19%
and 24% off the traced light to 10%, where a cloud of the recipe's size is 11%.
Half the limit gains one to two points more for five times the cells.

At that limit a sphere of a cloud up to 4 times the size at 0.2 per metre keeps no
more than 27 cells once it has given up the sites other spheres hold, so a sphere is cut about the fixed sites the first sphere light
had: 1, 7, 15 or 27 of them, the fewest that bring a cell, taken as a ball of the
sphere's volume over the count, under the limit. Sites of fixed patterns, tried
against the lattice the research used for larger counts: 10.2 and 10.0% on the two
clouds of size 4, as the lattice.

How many cells, the recipe's cloud of 124 spheres at each size, and the mean over
the sky's sizes (0.5 to 4, as many fewer of a size as that size to the 1.7):

| extinction, per m | size 2 | size 3 | size 4 | the sky's mean |
| --- | --- | --- | --- | --- |
| 0.07 | 1.00 x | 1.00 x | 1.21 x | 1.01 x |
| 0.1 | 1.00 x | 1.25 x | 1.51 x | 1.04 x |
| 0.2 | 1.51 x | 2.61 x | 4.53 x | 1.35 x |

The work that goes by a cell's surface, the fans and the sun's lines, grows less:
1.17 x in the sky's mean at 0.2, 2.5 x for a cloud of size 4.

## How

**A cell is its site, its sphere and its planes.** Today a cell is the part of its
sphere's ball inside the planes it shares with the overlapping spheres, and every
kernel that measures it clips to those planes. A cut cell has, besides, the planes
midway between its site and its sphere's other sites, which the pattern and the
site's place in it give without a list. So the kernels stay as they are in kind, a
thread or a group to a cell, with more planes to clip to: `measure_volumes`'
points, `gather_deposits`' lines towards the sun, `measure_fans`' surface points.
A cut cell's points are drawn in the ball about its own site, not its sphere's, so
that a cell of a sphere cut in 27 does not test 27 times the points.

**Where cells live.** A sphere keeps its uncut cell at its place in the pool, as
now. A cut sphere takes a range of a second pool for its cut cells, counted and
placed as the neighbours' ranges are (`count_neighbours`, `place_neighbours`).

**Faces.** Between two cells of one sphere: a disc on the plane midway between
their sites. Between cells of two spheres: the disc the spheres share, as now, each
sample given to the pair of cells nearest it. A neighbour's record holds a bit a
sample of 7; a cut face needs more samples and a record a pair of cells.

**Exchanges.** A fan's stretch gives its light to the cut cell whose site is
nearest the mean place the stretch's light comes from, not to the sphere.

**The solve, in two stages.** The bench's sweeps, weighted and from nothing, grow
without bound on cut cells. So: the uncut cells swept as now, 16 times; their fields
spread to the cut cells, each a polynomial moved to its cell's site; then 8 plain
sweeps of the cut cells with the uncut cells of spheres that are not cut. On the
twelve clouds tried this ends within a point of the exact solve, and none grows.

**The read.** `graph_fluence` blends a cut sphere's cells within two transport mean
free paths of the nearest site, up to 27 sites a sphere. It runs at the bricks'
light nodes, not at the march's steps.

**The check.** `earth render --out-graph` dumps the cut cells too, and
`sphere_graph_solve.py` rebuilds them with its `limit`, as it checks the uncut
cells today.

## The samples a cut sphere takes

Found in NumPy (step 1 below), each kind lowered alone and then together, on four
clouds of size 2 and two of size 4 at 0.2 per metre. With the counts the research
cut with, the cut clouds are 10.1% off; with these, 10.9 and 11.0%, where uncut
they are 19.4 and 24.4%:

| kind | an uncut sphere | a sphere cut in k | lowered further |
| --- | --- | --- | --- |
| points that measure it | 128 | 64 k | 32 k: 11.8%, cells lost |
| lines towards the sun | 64 | 32 k^(2/3) | 8 k^(2/3): 11.9% |
| surface points, 4 rays each | 48 | 48 k^(2/3) | 24 k^(2/3): 12.1%; 12: 20.8% |
| samples of a face with another sphere | 7 | 7 k^(2/3) | 2 k^(2/3): 11.1% |
| samples of a face between two of its cells | | 61, on a disc about the sites' middle of their distance in radius | 31: 10.7%; 15: 11.8% |

The surface's points are what the cut is most sensitive to, and twice as many gain
0.4 of a point. Too few samples of the faces inside a sphere leave a cell with no
face at all, whose equations cannot be solved: 15 on the larger disc did, on both
clouds of size 4.

The faces inside a sphere are the largest count: its pairs of sites near one another
are 21, 98 and 170 for 7, 15 and 27 sites, 1,281, 5,978 and 10,370 samples, of which
180, 414 and 1,322 lie on a face. Which do is the pattern's alone, so a table every
cloud shares would hold each pattern's samples that lie on its faces, in the
sphere's radii, and a frame would ask of each only whether another sphere holds it.

## What it would cost

Estimated, not measured: today's parts on `presets/sky-clouds.zon` (0.2 per metre,
1920x1080, RTX 4090, 29 ms a frame) scaled by the counts above over the sky's
sizes, every sphere taken to keep all its pattern's sites. A cut sphere is measured
twice, uncut for the first stage and cut for the second, so the cut is added to
today's work.

| part | today, ms | added, ms | by |
| --- | --- | --- | --- |
| volumes | 1.3 | 0.4 | 0.30 x the measuring points |
| the cells' own solves | 0.9 | 0.5 | 0.59 x the cells |
| faces between spheres | 1.4 | 0.8 | 0.58 x the samples |
| faces inside spheres | | 0.8 | 0.54 x today's samples, with the table; 4.3 x, 6 ms, without |
| fans | 5.9 | 1.7 | 0.29 x the surface points |
| the sun's deposits | 1.6 | 0.3 | 0.15 x the lines, each cut by the sites |
| sweeps | 4.0 | 3.2 | 8 plain sweeps of 1.59 x the cells |
| all | 29 | about 8 | |

At 0.1 per metre the counts are a seventh of these, and the second stage's sweeps,
2 ms, are most of what is added unless a frame with nothing cut skips them. A cloud
of size 4 at the camera has 5.5 x its cells.

Memory: a cell's records are 3.1 kB and the pool holds 262,144, 0.8 GB. A second
pool of half as many is 0.4 GB.

## Not known

- **The billows.** Every test here is of plain spheres. The first sphere light's
  cut gained nothing in the bench at the recipe's size, 19.3% for 18.8%, because the
  billows, 30 to 44 m deep, were the larger error. Whether they still are on spheres
  two to four times larger is known only once the device's cells are cut and the
  bench's reference is read against them.
- **The sun's table** is fitted to uncut solves. Refitted to cut cells before, it
  gained 0.7 of a point.
- **The exchanges' 32 slots a cell.** 19 of the recipe cloud's 122 cells already see
  more cells than that.

## Order

1. In NumPy, the fewest samples of each kind that keep the cut clouds at 10%, and
   the two stages with them. Done: the counts above, which leave them at 11%; in two
   stages with 8 plain sweeps 11.3 and 10.9%, with 16, 11.0 and 10.7%, and none of
   the six grows.
2. The cut cells on the device with those counts, behind a setting, off by default;
   the dump checked against NumPy. Done.
3. The bench against its reference on skies of size 2 and 4 at 0.2 per metre, cut
   and uncut, and the frame's parts timed. Done for size 2 and the preset's sky,
   17.0 to 12.8 of 255 on the latter; the cut adds 9.5 ms to the cells and light
   where 8 was the estimate, timed on a busy GPU, and the second stage sweeps the
   cut cells alone. A sky all of size 4 has more cut cells than there is room for.
4. The table refitted if step 3 shows it matters. Not done: a sky of size 2 is
   still 2.5 of 255 above one of size 1.
