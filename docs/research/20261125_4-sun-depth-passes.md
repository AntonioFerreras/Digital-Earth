# The sun's depth per voxel, made in passes

The march walks towards the sun at every step that holds cloud, 28 of its 29.7 ms
(`20261125_3-march-sun-walk.md`). The question here: can the sun's optical depth be
made once a frame for every voxel, in passes that gather along the sun's direction,
the first a walk of one voxel?

## The idea, made exact

With `h` a voxel's edge and `w` the sun's direction:

- pass 0: `D0(x)` = the depth from `x` to `x + h w`;
- pass k: `Dk+1(x) = Dk(x) + Dk(x + 2^k h w)`, nothing added where the point lies
  outside the lattice.

After `k` passes a voxel holds the depth of `2^k` voxels, so a cascade of 1,024 voxels
an axis takes 11 passes. This is the parallel prefix sum of Hillis and Steele (1986),
run along slanted lines; radiance cascades merge ray intervals the same way, each
level twice as long as the one before.

The far point falls between voxels, so each pass filters. A voxel's depth is filtered
once for each pass, 11 times, where a sweep of one voxel a pass filters it once a
voxel, hundreds of times.

## A slice in two dimensions

512 voxels an axis, 26 soft discs, 0.8 of depth a voxel as the first cascade has it.
Reference: each voxel's own ray, in steps of a quarter voxel. The picture is
`exp(-0.1 depth)`; "over 24" counts cloud voxels, of 20,129, whose picture is off by
more than 24 of 255.

| sun | way | passes | mean error, of 255 | over 24 |
| --- | --- | --- | --- | --- |
| 7° up | doubling strides | 11 | 0.64 | 26 |
| 7° up | one voxel a pass | 729 | 3.82 | 823 |
| 7° up | running sum, lattice turned to the sun | 2 | 0.35 | 1 |
| 44° up | doubling strides | 11 | 0.81 | 37 |
| 44° up | one voxel a pass | 729 | 4.65 | 966 |
| 44° up | running sum, lattice turned to the sun | 2 | 0.34 | 0 |

To the eye the doubling strides match the rays; the sweep blurs every shadow's edge.

## What the bricks change

The doubling needs `Dk` wherever a stride lands. A stride lands in air, and the
depth there, the shadow of clouds further on, has edges as sharp as a voxel. The
bricks store nothing in air: 33,771 bricks of voxels of the cascades' 14.7 million.
Stored for all of them the depth is 7.5 thousand million voxels.

Two forms keep the store to the bricks that hold cloud:

1. **The lattice turned to the sun.** One axis of the bricks' lattice is the sun's
   direction. A ray then stays in one row of bricks, every stride lands on a sample,
   and the doubling is a running sum with no filtering. Two kernels: one runs along
   each row of bricks and gives each brick that holds cloud the depth beyond its far
   face, 9 by 9 values; one adds the brick's own voxels behind it. Air is crossed by
   the row's loop and stores nothing. Spheres fill a turned lattice as they fill
   this one. Voxelized shadow volumes (Wyman 2011) build their grid so that light
   runs along an axis and scan it for the same reason; Chen et al. 2011 rectify
   theirs to make scattering partial sums.
2. **This lattice, with a picture of the far depth per brick.** Each brick holds the
   depth beyond it on a plane across the sun, on one lattice of that plane for all
   bricks, so that a ray reads the same texel in every brick it meets. A first pass
   walks each texel's ray to the next brick with cloud; passes after it jump from
   brick to brick, doubling. About 6.6 million texels, eight or so passes, and the
   first still crosses air.

## Costs, estimated, not built

For 1: the pass over the voxels reads and writes the 24.6 million that `bricks:
fill` sets from spheres in 4.0 ms, so less than that; the rows' pass is smaller.
The march with one read in place of the walk measured 1.9 ms. Both of `light:
bricks`' walks become reads too.

What 1 changes: the lattice turns with the sun, so the voxels slide through the
clouds as the sun moves; the rows of bricks that hold cloud are no longer level, so
the walk's skip of the air above and below becomes a test against two tilted planes;
a sun at the zenith leaves the lattice's turn about it to be chosen.

## Sources

- Wyman, Voxelized Shadow Volumes, 2011.
- Chen, Baran, Durand, Jarosz, Real-Time Volumetric Shadows using 1D Min-Max Mipmaps, 2011.
- Osborne, Sannikov, Radiance Cascades, 2024; Freeman, Sannikov, Margel, Holographic
  Radiance Cascades, 2025.
- Hillis, Steele, Data Parallel Algorithms, 1986.
