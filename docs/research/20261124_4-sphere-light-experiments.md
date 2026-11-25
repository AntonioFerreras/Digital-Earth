# The sphere light rebuilt every frame: the NumPy experiments

The four experiments `docs/outlines/20261124_4-per-frame-sphere-light.md` asked for
before any kernel, run on `python/clouds/sphere_graph_solve.py`, the light's model.
The sun's light only; the sky's four coefficients a cell were not run.

## Setup

- **Bodies**, of smooth spheres with no billows:
  - *small*: the default cloud, 123 spheres, 1.0 km wide, 0.6 km tall.
  - *deck*: 3 by 3 of it grown into each other in one layer, 1,107 spheres, 2.2 by
    1.4 km.
  - *lump*: 2 by 2 across and 3 high, 1,476 spheres, 1.6 by 1.1 km and 1.3 km tall.
- **Three suns**: 26, 60 and 83 degrees from the zenith.
- **The model as built**: a cell a sphere, 48 points on a sphere's surface with 16
  rays each, 61 samples a face, 512 points a volume, the sun's deposit over 512
  points.
- **The sweep as a matrix.** One block-Jacobi sweep is z -> T z + c over a cell's
  ten coefficients and the light leaving it; T agrees with the model's sweep to 1e-13
  and gives the converged solve directly.
- **Truth**: photons traced through the same spheres (`sphere_graph_table.py`'s
  tracer, 90 to 110 million a sun), the fluence past the beam through the rescaled
  medium, at 71,364 cells of 10 m.

## 1. Sweeps from nothing

Sweeps until the cells' values stay within 1% and within 0.1% of converged, over all
cells and over the darkest quarter of them, both summed by volume.

| body, extinction per metre | spectral radius of T | plain | weighted, true radius | weighted, radius taken as 0.95 | mixed every sweep, depth 2 | mixed every 4, depth 5 | the same, by regions of 800 m |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small, 0.4 | 0.814 | 14, 25 | 8, 12 | 17, 23 | 10, 15 | 10, 15 | 12, 16 |
| small, 0.2 | 0.854 | 17, 31 | 9, 13 | 17, 23 | 11, 17 | 12, 16 | 12, 18 |
| small, 0.05 | 0.915 | 41, 65 | 13, 18 | 17, 26 | 18, 25 | 20, 24 | 28, 34 |
| deck, 0.2 | 0.901 | 32, 53 | 11, 16 | 15, 26 | 14, 21 | 16, 20 | 24, 34 |
| lump, 0.2 | 0.942 | 70, 106 | 16, 23 | 17, 24 | 37, 39 | 28, 40 | 52, 84 |
| lump, 0.05 | 0.962 | 112, 170 | 17, 26 | 26, 40 | 56, 72 | 32, 48 | 96, 157 |

- **Weighted** is each sweep weighted with the one before it (Chebyshev's
  semi-iteration): z' = w (T z + c - z_before) + z_before, w from 1 by
  w' = 1 / (1 - rho^2 w / 4), rho the radius the eigenvalues of T are taken to lie
  within. It needs one more copy of the unknowns and no sum over them.
- **It wins on every body**, and a radius taken as 0.95 serves all six: 15 to 26
  sweeps to 1%. Taken as 0.98: 27 to 33. Taken too low it still converges, slower: 0.8
  on the lump, 39 sweeps.
- **T's eigenvalues are nearly real and nearly symmetric about zero** (small, 0.2:
  from -0.807 to 0.854, imaginary parts under 0.12), which is what the weighting
  assumes.
- **Mixing** (Anderson; every few sweeps as in Pratapa, Suryanarayana and Pask 2016)
  helps less the larger the body, and needs sums over all unknowns. Mixed region by
  region it is no better than plain sweeps on the lump.
- **Coarsest spheres first does not help.** With the spheres of 60 m and over solved
  exactly first (264 of the lump's 1,476) the start is 10% off, and plain sweeps of
  all the spheres still take 48 to 1% for 70 from nothing; weighted they take 19 for
  17 from nothing. The slow parts of the error are not what the coarse spheres fix.
- **In fluence at points**, the lump at 0.2: 16 weighted sweeps from nothing are 0.65%
  off the converged solve, 24 are 0.07%.

## 2. Rays, face samples, volume points and the deposit

Small, 0.2 per metre, three suns, the solve converged: the fluence at 6,000 points
through the cloud against a finely sampled build (384 points by 32 rays, 244 a face,
4,096 a volume and a deposit), differences summed over its sum.

| changed from the model as built | off the fine build, % |
| --- | --- |
| nothing | 5.2 |
| 96, 192, 384 surface points | 3.1, 2.3, 2.0 |
| 24, 12 surface points | 10.1, 27.7 |
| 32, 8, 4, 2, 1 rays a point | 5.1, 5.4, 6.2, 11.3, 12.4 |
| 244, 15, 7 samples a face | 5.2, 5.2, 5.3 |
| 4,096, 128, 64 points a volume | 5.2, 5.7, 6.0 |
| 4,096, 128 points a deposit | 4.7, 9.9 |
| deposit along 256, 64, 32, 16 lines of 8 nodes | 4.9, 5.0, 5.4, 7.1 |
| deposit along 64 lines of 4 nodes | 5.1 |

- **The surface's points carry the accuracy,** not the rays from each: they also
  measure what of the sphere is exposed and what leaks. Four rays a point are enough;
  two are not.
- **Faces and volumes are oversampled:** 7 samples a face and 128 points a volume
  move the fluence by 0.1 and 0.5%.
- **The deposit wants lines, not points.** 64 lines along the sun, each one walk past
  the sphere and a few nodes along its chord, are better than 512 points each with
  its own walk.

Against the traced fluence, with the sun's correction, three suns:

| build | rays a cell | off the traced, % |
| --- | --- | --- |
| finely sampled | 12,288 | 11.6 |
| as built | 768 | 12.6 |
| 96 x 4 rays, 7 a face, 128 a volume, 64 lines of 8 | 384 | 11.9 |
| 48 x 8 rays, 7 a face, 128 a volume, 64 lines of 8 | 384 | 13.3 |
| 48 x 4 rays, 7 a face, 128 a volume, 64 lines of 4 | 192 | 13.8 |
| the same, 16 weighted sweeps from nothing | 192 | 13.8 |
| the same, 12 weighted sweeps from nothing | 192 | 14.2 |
| 96 x 2 rays, 7 a face, 128 a volume, 64 lines of 8 | 192 | 14.5 |
| 96 x 1 rays, 7 a face, 128 a volume, 64 lines of 8 | 96 | 14.9 |
| 48 x 2 rays, 7 a face, 128 a volume, 64 lines of 8 | 96 | 17.2 |

On the lump, one sun, against the model as built: the 192-ray build is 6.8% off and
the 384-ray one of 96 points 5.6%, as on the small cloud.

## 3. The fluence read from a lattice

Small, three suns: the solve's value and its corrected value at the nodes of a
lattice, read with a trilinear filter, against both read at the point. Percent off,
at all points and at those within a transport mean free path of the surface.

| extinction per metre | lattice, m | the corrected value | value and slope from the lattice, corrected at the point |
| --- | --- | --- | --- |
| 0.1 | 8, 16, 32 | 0.5, 1.3, 3.1 and 0.5, 1.4, 3.4 | 0.2, 0.6, 2.1 and 0.2, 0.7, 2.2 |
| 0.2 | 8, 16, 32 | 0.6, 1.7, 4.1 and 1.0, 2.5, 5.9 | 0.3, 1.2, 3.4 and 0.5, 1.6, 4.3 |
| 0.4 | 8, 16, 32 | 0.9, 2.3, 5.6 and 2.1, 4.9, 10.2 | 0.6, 1.8, 5.1 and 1.1, 3.1, 7.6 |

- **16 m, three points an axis of a 32 m brick, is 1 to 2% off;** near the surface
  of the densest cloud 5%. 8 m halves that; one point a brick corner is 3 to 10%.
- The correction is 11 to 15% of the corrected value, and sharper than the solve:
  it is what a lattice loses first.

## 4. The correction's depths from coarse densities

The transport depths towards the sun and on past the point, walked through cubes
that hold only the cloud's share of them in 31 steps, as a brick's mean density is
kept, against the exact chords. The corrected value's percent off, all points and
those near the surface.

| extinction per metre | both depths from 32 m means | from 16 m means | the depth past from 32 m means, towards exact |
| --- | --- | --- | --- |
| 0.1 | 1.8, 2.0 | 0.9, 1.0 | 0.4, 0.5 |
| 0.2 | 1.8, 2.7 | 0.9, 1.4 | 0.4, 0.5 |
| 0.4 | 1.9, 4.0 | 1.0, 2.3 | 0.3, 0.5 |

- **The depth past the point can come from the bricks' means:** 0.5% at most.
- **Both from the means cost 2%,** 4% near the surface of the densest cloud, and that
  is then the larger part of a baked read's error: corrected on a 16 m lattice with
  both depths from 32 m means, 2.2 and 3.4% at 0.2 per metre.

## What it changes

- **The solve:** weighted sweeps from nothing with one fixed radius, 16 or so; no
  levels, no mixing, no sums.
- **The cells:** 48 surface points by 4 rays, or 96 by 4 where they fit; 7 samples a
  face; 128 points a volume; the deposit along 64 lines of 4 nodes. A quarter to a
  half of the rays, a ninth of the face samples and a quarter of the volume points
  of the model as built, for 1 point of error against the traced fluence or none.
- **The read:** three points an axis of a brick, the correction either baked with
  depths from the bricks' means or taken at the march's point from the walk towards
  the sun it makes anyway and a walk past through the means.
- **The sweep's own cost is now what must come down:** it took 1.7 ms for 126,000
  cells as built, and 16 of them are 27 ms. Fewer rays shorten a cell's list of
  exchanges, and fewer spheres carrying light far off cut the cells; neither is
  measured.

## Not covered

- The sky's light, billows on the spheres, the forward series and single scattering.
- The rays and samples at extinctions other than 0.2 per metre, and a large body
  against traced fluence.
- A body thicker than the lump, whose spectral radius would pass 0.96.
- How the radius is to be chosen for a body; 0.95 is a setting here.

The scripts are not in the tree.
