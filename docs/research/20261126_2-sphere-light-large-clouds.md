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

## Open

What makes a thick sphere's light wrong is not found. A guess, not tested: a cell's
fluence is one polynomial of the second order over the sphere, and in a thick sphere
the sun's light stays within a few mean free paths of the lit surface, which that
polynomial spreads through the sphere; the sun's table was fitted on clouds of one
size.
