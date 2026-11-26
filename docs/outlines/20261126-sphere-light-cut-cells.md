# The sphere light's cells cut on the device: outline

Proposed 2026-11-26, not approved. The sphere light is wrong on optically large
spheres, and cutting a sphere's cell into smaller ones mends it
(`docs/research/20261126_2-sphere-light-large-clouds.md`); the NumPy solve does so
(`python/clouds/sphere_graph_solve.py`, `build`'s `limit`). This is how the frame's
cells on the device would, and what it would cost.

## What is cut

A sphere whose radius is more than a limit of transport mean free paths. The limit
is 5.2: at 0.2 per metre it takes clouds 2 and 4 times the recipe's size from 19%
and 24% off the traced light to 10%, where a cloud of the recipe's size is 11%.
Half the limit gains one to two points more for five times the cells.

At that limit no sphere of a cloud up to 4 times the size at 0.2 per metre needs
more than 27 cells, so a sphere is cut about the fixed sites the first sphere light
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

## What it would cost

Estimated, not measured: today's parts on `presets/sky-clouds.zon` (0.2 per metre,
1920x1080, RTX 4090, 29 ms a frame) scaled by the counts above. A cut sphere is
measured twice, uncut for the first stage and cut for the second, so the cut is
added to today's work.

| part | today, ms | added, ms | by |
| --- | --- | --- | --- |
| volumes and the cells' own solves | 2.1 | 0.9 | the cut spheres' cells, 0.41 a sphere |
| fans and the sun's deposits | 7.5 | 1.7 | their surface work, 0.23 a sphere |
| faces | 1.4 | 0.6 or more | the samples a cut face needs, not settled |
| sweeps | 4.0 | 2.7 | 8 plain sweeps of 1.35 x the cells |
| all | 29 | about 6 | |

At 0.1 per metre about 2.5 ms, nearly all the second stage; at 0.07 the same unless
a frame with nothing cut skips it. A cloud of size 4 at the camera has 4.5 x its
cells.

Memory: a cell's records are 3.1 kB and the pool holds 262,144, 0.8 GB. A second
pool of half as many is 0.4 GB.

## Not known

- **The samples a cut cell needs.** The NumPy solve cuts with many: 128 measuring
  points a cell, 61 samples a face times the count to the two thirds, 48 surface
  points and 64 lines likewise. The first sphere light's faces at 61 samples took
  338 ms for 126,000 spheres; today's take 7. How few keep the 10% is the first
  thing to find, in NumPy, before a kernel is written.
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
   the two stages with them.
2. The cut cells on the device with those counts, behind a setting, off by default;
   the dump checked against NumPy.
3. The bench against its reference on skies of size 2 and 4 at 0.2 per metre, cut
   and uncut, and the frame's parts timed. The estimate above and the billows'
   question are settled here.
4. The table refitted if step 3 shows it matters.
