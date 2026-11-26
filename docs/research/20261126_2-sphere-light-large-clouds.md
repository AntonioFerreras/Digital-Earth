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

## Open

How to keep a cell thin: a real cumulus's extinction, which grows with its depth and
is 0.03 to 0.13 per metre where the preset has 0.2; a large cloud of more spheres no
larger than a small one's; or a cell that holds the lit surface's layer apart from
its polynomial.
