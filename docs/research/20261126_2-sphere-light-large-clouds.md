# The sphere light on the varied sky's large clouds

Report: since the sky's clouds vary in size the light looks less accurate, and it
flickers as the sun moves. `presets/sky-clouds.zon`, 1920x1080, sun 7° up.

## The changes with a moving sun are the reference's too

Seven sun azimuths half a degree apart; the path traced reference at 128 samples, the
approximation at 16; the image in patches of 24 pixels, those on cloud, of 255:

| | change a step, mean | patches that jump by more than 12 between steps |
| --- | --- | --- |
| reference | 1.11 | 0.3% |
| sphere light | 1.00 | 0.4% |
| octaves | 0.39 | 0.0% |

The sphere light's changes follow the reference's, correlation 0.82. With the sun
this low the tall clouds' shadows lie kilometres long over the others, and a degree
of the sun moves them across whole clouds: one patch goes from 47 to 128 in the
reference over 1.4°, from 45 to 148 in the sphere light. The same frame rendered
twice differs by no pixel more than 2. The cascades' place, the sun's depth by rays
or by walk and the far clouds' sphere count change none of it.

## The error grows with the spheres' optical size

Sphere light against the reference, 128 samples, patches of 8 pixels on cloud:

| sky | mean error, of 255 | patches off by more than 24 |
| --- | --- | --- |
| the old sky | 8.6 | 4% |
| varied shapes, every cloud of size 0.5 | 8.6 | 3% |
| size 1 | 9.1 | 5% |
| size 2 | 14.5 | 18% |
| the varied sky, 0.5 to 4 | 18.2 | 27% |
| size 2, half the extinction | 10.3 | 7% |
| size 1, twice the extinction | 11.8 | 13% |

A cloud of a larger size has the same spheres, each larger. The error follows the
extinction times the size, so the spheres' optical size, and it is the sun's part:
with the sun alone 10.1 at size 1 and 16.7 at size 2, with the sky alone 6.6 and 8.2.
The picture has whole spheres too bright by the sun's colour on the side away from
it, and others too dark. Ruled out at size 2: more sweeps (64, 14.6), the fans' reach
(8 km, 14.9), the light read from the spheres (14.5), all the far spheres (14.5),
the cascades about the camera (14.5).

## One fault found, a small part of it

`gather_deposits` summed the sun's deposit along a line through a cell at four
Gauss-Legendre nodes spread over the line. The deposit falls off within a transport
mean free path, 12.5 m, of the cell's end towards the sun; through a sphere hundreds
of metres across the first node lies several of them deep. The nodes now lie in the
share of the light taken by a depth. Size 2: 14.5 to 14.1; the varied sky: 18.2 to
17.0, its mean signed error 4.2 to 1.8; size 1 and the old sky unchanged.
`python/clouds/sphere_graph_solve.py` has the same change; the sun's table was fitted
before it and is not refitted.

## One cloud, by its thickness, in the Python solve

`python/clouds/sphere_graph_table.py`'s clouds and photon trace, 24 clouds, each under
five extinctions; a table fitted on 14, its smoothness chosen on 4, the error on the
other 6. The error is the fluence's mean absolute difference over its sum.

| extinction, per m | as a size at 0.2 | solve alone | the table in use | refitted over all five | fitted at this one alone |
| --- | --- | --- | --- | --- | --- |
| 0.1 | 0.5 | 16.4% | 9.4% | 9.6% | 9.2% |
| 0.2 | 1 | 17.0% | 11.0% | 12.0% | 10.9% |
| 0.4 | 2 | 20.0% | 15.3% | 14.6% | 13.8% |
| 0.8 | 4 | 25.8% | 21.7% | 19.7% | 17.7% |
| 1.6 | 8 | 52.5% | 47.4% | 31.8% | 29.3% |

One cloud alone shows what the bench shows, so it is the solve, not the bricks or the
clouds about it. No table mends it: one fitted to a thickness alone leaves 17.7% at
size 4 where the table in use leaves 21.7%. At size 4, by the transport depth towards
the sun: at 1 to 4 the fluence is 2.2 to 2.4, the solve's 1.6 and flat; past 16, 61%
of the points, whole cells are off, the largest spheres by up to 38% of their mean.
A cell's one polynomial does not hold the light of a sphere tens of transport mean
free paths across.

The varied sky in the bench, by the one extinction all its clouds have: 17.0 of 255
at 0.2, 12.6 at 0.1, 10.7 at 0.07; the old sky at 0.2 is 8.6.

## A large cloud of small spheres

The same test at 0.2 per metre on a cloud's shape made 2 and 4 times larger: with its
own spheres as many times larger, and filled with spheres of 100 m, a small cloud's
large ones, on a body-centred lattice that leaves no gap. Four clouds at size 2, two
at size 4; a size-1 cloud measures 11.0%.

| size | spheres | count | solve alone | with the table |
| --- | --- | --- | --- | --- |
| 2 | scaled | 124 | 25.0% | 19.3% |
| 2 | 100 m | 190 | 18.0% | 11.1% |
| 4 | scaled | 124 | 28.7% | 24.3% |
| 4 | 100 m | 1,470 | 15.3% | 10.9% |

A cloud of any size at this extinction is as accurate as a small one while its cells
are as small as a small one's: it is the cell's optical size that counts, not the
cloud's. The lattice has no small spheres on its surface, so it tests the light and
not the look.

## Larger spheres on the same lattice

Whether a sphere may be larger than its cell: the size-2 shape at 0.2 per metre, the
lattice of the 100 m spheres, 181 sites, with larger spheres at them.

| spheres | a cell owns, of its 128 measuring points | with the table |
| --- | --- | --- |
| 100 m, four clouds | | 11.1% |
| 125 m, one cloud | 73 | 11.5% |
| 150 m | 52 | the solve stops: a singular matrix |
| 200 m | 30 | the same |
| 200 m at 25 to 30 sites, two clouds | 67 to 72 | 19.6% |

The solve has one cell to a sphere, the part of its ball nearer it than any other by
the power distance, so it cannot split a sphere: a small sphere inside one four times
its radius owns nothing nearer that one's centre than 97% of its radius. Spheres a
quarter larger than their cells are as good as spheres of the cells' size; those half
as large again or more break the solve as it is written, which tells nothing of
whether cells apart from the spheres would work.

## The error by a cell's radius in transport mean free paths

Whether the error is one function of a cell's radius times the transport extinction:
a cloud's shape three times the recipe's, filled with the lattice's spheres of five
radii, under four extinctions, two clouds each, the table in use. The product is the
radius times the extinction times 0.181, one less the phase's mean cosine.

| product | radius, m | extinction, per m | cells | with the table | solve alone |
| --- | --- | --- | --- | --- | --- |
| 0.68 | 75 | 0.05 | 1,470 | 11.8% | 14.5% |
| 0.91 | 100 | 0.05 | 630 | 9.4% | 12.4% |
| 1.36 | 75 | 0.1 | 1,470 | 9.1% | 9.5% |
| 1.36 | 150 | 0.05 | 185 | 7.3% | 13.3% |
| 1.81 | 100 | 0.1 | 630 | 8.1% | 10.9% |
| 1.81 | 200 | 0.05 | 76 | 8.5% | 15.9% |
| 2.72 | 75 | 0.2 | 1,470 | 9.0% | 12.3% |
| 2.72 | 150 | 0.1 | 185 | 9.4% | 16.6% |
| 2.72 | 300 | 0.05 | 23 | 11.9% | 21.3% |
| 3.62 | 100 | 0.2 | 630 | 10.2% | 15.2% |
| 3.62 | 200 | 0.1 | 76 | 13.1% | 20.8% |
| 5.43 | 75 | 0.4 | 1,470 | 19.4% | 25.0% |
| 5.43 | 150 | 0.2 | 185 | 15.8% | 22.2% |
| 5.43 | 300 | 0.1 | 23 | 19.7% | 28.0% |
| 7.24 | 100 | 0.4 | 630 | 23.0% | 28.9% |
| 7.24 | 200 | 0.2 | 76 | 20.3% | 26.6% |
| 10.86 | 150 | 0.4 | 185 | 29.0% | 34.8% |
| 10.86 | 300 | 0.2 | 23 | 27.6% | 33.7% |
| 14.49 | 200 | 0.4 | 76 | 33.3% | 39.1% |
| 21.73 | 300 | 0.4 | 23 | 39.2% | 45.0% |

With the table the error at one product agrees to 1 to 4 points between radii two
to four times apart, while it runs from 8% to 39% over the products: it is the
product that sets it, to that spread. It is level at 8 to 10% from a product of 1 to
3, 10 to 13% at 3.6, 16 to 20% at 5.4, and from 3 on about 9% + 15% ln(product / 3),
ten points for each doubling. The one case under 1 is 11.8%. The 24 recipe clouds
under each of five extinctions, their spheres' radius weighed by volume 80 m, lie
along the same line: 9.3, 11.1, 15.1, 21.8 and 48.3% at 1.4, 2.9, 5.8, 11.5 and 23.
The solve alone does not follow the product so closely: at 2.72 it is 12.3, 16.6 and
21.3% for 75, 150 and 300 m.

So a cell's radius at most 3 transport mean free paths: 16.5 m over the extinction
per metre, 83 m at 0.2 and 165 m at 0.1.

## Spheres cut into cells

The cut of the first sphere light (`20261121-sphere-graph-light.md`), which the port
to the device dropped, put back in `python/clouds/sphere_graph_solve.py` (`build`'s
`limit`): a sphere whose cell, taken as a ball of the sphere's volume over the
count, is more than the limit of transport mean free paths in radius is cut about
7, 15 or 27 sites, or past 27 about a body-centred lattice's; the faces between a
sphere's cells lie on the planes midway between sites; the lines of the sun's
deposit, the surface's points and the faces' samples grow with the count to the two
thirds. With no limit it is the solve as it was, to rounding, and the dump of a
frame's cells checks against it as before.

The clouds of the test above at 0.2 per metre, their spheres 2 and 4 times larger,
the equations solved exactly, the table in use:

| size | limit | cells | solve alone | with the table |
| --- | --- | --- | --- | --- |
| 2, four clouds | none | 124 | 25.0% | 19.3% |
| 2 | 5.2 | 190 | 15.3% | 10.5% |
| 2 | 2.6 | 540 | 10.9% | 7.8% |
| 2 | 1.8 | 1,030 | 9.8% | 7.5% |
| 4, two clouds | none | 124 | 28.7% | 24.3% |
| 4 | 5.2 | 530 | 14.7% | 10.2% |
| 4 | 2.6 | 2,640 | 13.1% | 9.0% |

A limit of 5.2 does what the lattice of small spheres did at 3: the recipe's spheres
overlap, so a sphere's own part of the cloud, and with it each of its cells, is
smaller than the ball the limit counts with.

### The sweeps

The bench's sweeps, weighted by Chebyshev's recurrence for eigenvalues within 0.95
of zero and started from nothing, grow without bound on cut cells: at a limit of 5.2
on one cloud of six, slowly, at 2.6 on three of six, at 1.8 on all four tried. The
equations are sound, the exact solve is the table above, and plain sweeps always
settle. A sweep's eigenvalues on the cloud that grew, cut to 532 cells: the largest
0.929, the farthest off the real line 0.30 + 0.56i, where the uncut cloud's are 0.880
and 0.19i; the recurrence shrinks only what lies near the real line. They come from
the faces, 0.57i with the faces alone and 0.09i with the light across the air alone,
whose flux term is not matched by its mirror image. Adding the mirror image is no
cure at this jump weight: the sweep's largest eigenvalue is then 39, and 0.97 with
the jump's weight at 6 on the faces inside spheres, with 0.75i off the line. The best
focus for the recurrence there, 0.71, shrinks an error by 0.896 a sweep against the
plain sweep's 0.929.

What works is two stages: the spheres uncut, 16 weighted sweeps as the bench runs
them, their fields spread over the cells (`spread`), then plain sweeps of the cut
cells (`swept`). The error with the table, the mean over the clouds, by the sweeps
of the cut cells:

| size, limit, cells | sweeps | weighted 0.95 from nothing | plain from nothing | plain from the uncut solve | exact |
| --- | --- | --- | --- | --- | --- |
| 2, 5.2, 190 | 8 | 16.3% | 23.7% | 11.0% | 10.5% |
| 2, 2.6, 540 | 8 | 15.5% | 39.5% | 8.7% | 7.8% |
| 2, 2.6, 540 | 16 | 8.4% | 19.7% | 8.1% | 7.8% |
| 4, 5.2, 530 | 8 | 19.8% | 32.9% | 10.3% | 10.2% |
| 4, 2.6, 2,640 | 8 | 21.2% | 52.9% | 9.8% | 9.0% |
| 4, 2.6, 2,640 | 16 | 11.0% | 32.7% | 8.3% | 9.0% |
| 4, 2.6, 2,640 | 64 | grown without bound | 8.9% | 8.9% | 9.0% |

None of the twelve grows. The second stage weighted at 0.7 is a point better at 8
sweeps on the largest and held on all twelve, though the eigenvalues put the cloud
above at the edge of what 0.8 holds.

### The counts a cut sphere needs

`docs/outlines/20261126-sphere-light-cut-cells.md` has them and how each was found.
`sphere_graph_solve.py` now cuts with those counts and about the fixed patterns
alone, 27 sites at most, the lattice gone: the limits of 2.6 and 1.8 above were run
with the lattice, at commit `96d53fb`. With the counts, a limit of 5.2 and two
stages of 16 weighted and 8 plain sweeps, the six clouds: size 2, 19.4% uncut and
11.3% cut; size 4, 24.4% and 10.9%.

## The cut on the device

The cut is in the bench behind `sphere_light_cells`, the default since 2026-11-27
(`shaders/modes/cloud_cells.slang`'s `place_cuts` and the kernels named `*_cut_*`,
`shaders/modes/cloud_light.slang`'s `spread_cells` and `sweep_cut`). A frame's dump
checks against `sphere_graph_solve.py` part by part, on one cloud of size 2 with the
billows off, 90 cut cells of 20 spheres: the same spheres cut and the same sites;
volumes to 6e-8; all 551 faces of the same samples and jump; the cells' own solves
to 8e-6 at the median; the same exposed points in all 90 cells; the light a cell
takes from each cell 0.6% off, the cells past the 32 slots a cell keeps; and the
numbers after both stages 0.08% off the same two stages run here on the dump's
deposits. With the setting off the preset's picture is as before, to 1 of 255.

Against the bench's reference at 0.2 per metre, 1920x1080, the mean over the cloud's
pixels of the largest channel's difference, of 255:

| sky | whole cells | cut at 5.2 | cut cells |
| --- | --- | --- | --- |
| every cloud of size 1 | 9.1 | 9.2 | none |
| every cloud of size 2 | 14.1 | 11.6 | 50,359 |
| the preset's, sizes 0.5 to 4 | 17.0 | 12.8 | 32,719 |
| every cloud of size 4 | 43.0 | 45.1 | 245,658 wanted of the 65,536 there is room for |

The round patches too bright or too dark on the large clouds go; a sky of size 2 is
still 2.5 above one of size 1, which the billows, as many times deeper, may be. A
sky all of size 4 runs out of cut cells and is far off cut or whole, which the
bricks' pool may be the cause of: not looked into.

In the bench the cut's counts could be lower than the six clouds in NumPy allowed,
on the skies of size 2 and the preset's:

| | size 2 | preset |
| --- | --- | --- |
| 8 sweeps of the cut cells, 61 samples a face between a sphere's cells, 32 lines to the sun | 11.6 | 12.9 |
| 2 sweeps | 12.0 | 13.0 |
| 4 sweeps | 11.6 | 12.6 |
| 16 sweeps | 11.7 | 13.2 |
| 4 sweeps, 31 samples | 11.5 | 12.6 |
| 4 sweeps, 15 samples | 11.7 | 12.8 |
| 4 sweeps, 16 lines | 11.6 | 12.7 |
| 4 sweeps, 24 points a sphere's surface | 13.1 | 13.4 |
| 4 sweeps, 4 samples a face between spheres | 11.6 | 12.6 |

So 4 sweeps, 31 samples and 16 lines, which are the defaults now: 11.6 and 12.8.

What the cut's kernels take on the preset's sky, RTX 4090, the least of seven runs,
while other programs held the GPU 40 to 98% busy and the frame with whole cells read
39 ms where it is 29 with the GPU free: cuts 0.12 ms, cut volumes 0.19, cut faces
4.0, cut fans 6.3, cut solve 0.4, cut deposits 0.6, cut sweeps 3.2; 14.8 together,
about 11 with the GPU free by the frame's ratio. The rays of the cut cells' fans are
4.6 of their 6.3, the faces between a sphere's cells most of the faces' 4.0.

Then made cheaper, each change checked against NumPy and the reference:

- A cut sphere's face samples, each pair of sites' and each neighbour's, shared out
  among its group's threads as one list taken in step, and only a face's own samples
  walked where its block is summed: cut faces 4.0 to 1.5 to 1.8.
- The second stage sweeps the cut cells alone, the whole cells keeping the numbers
  their own sweeps left, copied once into the second copy: 11.6 and 12.8 of 255 as
  before (11.7 and 12.7), cut sweeps 2.6 to 0.8.
- A cut sphere's whole cell, which only the first stage reads, takes one ray of each
  point's fan, a different one from point to point: 11.7 and 12.8, about 0.6 less.

Tried and dropped: a group to a cut sphere for its cells' fans, which holds the
spheres its rays may meet once (10 ms, the group's threads idle while one cell's few
rays are walked); the lists a cut cell's rays read held about its site or over it on
the surface (no change); two rays a point of a cut cell (14.6 and 15.7 of 255).

Whole and cut runs interleaved on the preset's sky, the least of seven each, the GPU
held 30 to 100% busy by other programs: the cells' and light's parts 20.9 ms whole,
30.4 cut, +9.5; the frame 37.5 and 47.8. Of the +9.5 the cut cells' fans are 5.4, of
which their set-up is about 1 and the rest their rays, which walk the bricks as far
as `sphere_light_reach_m`: at 1000 m rather than 2000 the fans of both kinds are
about a quarter cheaper, and the preset's sky 13.2 of 255 cut rather than 12.8, 17.2
whole rather than 17.0.

The reach is 1000 m now. On a quieter GPU, whole and cut interleaved, the least of
seven each:

| reach | fans, whole | cut fans | cells and light, whole | cut | frame, whole | cut |
| --- | --- | --- | --- | --- | --- | --- |
| 2000 m | 5.9 | 4.7 | 17.5 | 26.1 | 31.8 | 39.6 |
| 1000 m | 4.8 | 3.5 | 16.4 | 23.3 | 30.6 | 37.4 |

Against the reference at 1000 m: size 1, 9.0 whole and cut; size 2, 14.0 whole and
11.9 cut; the preset's sky, 17.2 whole and 13.2 cut.

## Open

How to keep a cell thin: a real cumulus's extinction, which grows with its depth and
is 0.03 to 0.13 per metre where the preset has 0.2; a large cloud of more spheres no
larger than a small one's; or a cell that holds the lit surface's layer apart from
its polynomial.
