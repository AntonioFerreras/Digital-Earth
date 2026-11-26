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

## Built: rays on this lattice

After the note above: a loop along a ray needs no lattice turned to the sun. A thread
to a ray walks it at whatever angle and carries the depth; what the angle costs is
that the rays miss the voxels, so a brick holds its depths per ray and a step walks a
short way to where they are held. It is `sun_depth_read = .rays`
(`shaders/modes/cloud_sun.slang`), off by default.

- Per cascade the rays lie a voxel apart on a plane across the sun, fixed in the
  bench frame. A brick holds 16 by 16 depths, the rays that cover it.
- `mark_sun_rays` marks the rays some brick reads; `trace_sun_rays` walks each from
  the sun's end of the cascades and writes the depth so far at every brick of its
  cascade it enters; `plane_sun_depths` moves each brick's depths to one plane.
- A step walks from itself to its brick's plane, 14 voxels at most, and reads the
  depth past it between four rays.

The first form held each ray's depth from where the ray leaves the brick. With a sun
7° up, two rays a voxel apart leave through a level face eight voxels apart, and the
read between them drew lines along the bricks' level faces. On one plane across the
sun the depths vary from ray to ray as a shadow does, and the lines are gone.

Preset with the sphere light on, 1920x1080, RTX 4090, GPU timestamps, 200 frames, the
one run of seven each that the desktop did not share the GPU with:

| part, ms | walk | rays |
| --- | --- | --- |
| sun: mark | | 0.10 |
| sun: rays | | 0.35 |
| sun: planes | | 0.49 |
| march | 32.6 | 6.6 |
| frame | 74.4 | 48.6 |

Against the walk at 64 frames, pixels of 2,073,600 off by more than 24 of 255: 12 in
the preset view, 99 at sky time 120 s, none with the sun 44° up. They lie on far
clouds' rims. The pools take 312 MB whether the setting is on or not.

Not done: `light_bricks` still walks towards the sun from its nodes.

## The walk to the plane, started in the step's brick

The numbers above were taken while the desktop shared the GPU. Alone on it the
march with rays is 4.6 ms, not 6.6. Starting the walk to the plane in the step's own
brick, with no search for its place, makes it 4.4; keeping it from brick to brick
across a group's edge as well changes nothing more, and is not in. The picture is the
same to 1 of 255. With no sun the march is 1.7, so what is left of the sun's part is
the voxels read on the way to the plane, 7 on average, and the read past it.

Same view, three runs of 200 frames, the fastest, ms; the ramp of the far clouds'
spheres is from all at 5 km down to the count at 15 km:

| | fans | sweeps | march | frame |
| --- | --- | --- | --- | --- |
| walk, all spheres | 17.9 | 11.9 | 31.9 | 74.5 |
| rays, all spheres | 18.2 | 11.7 | 4.4 | 47.9 |
| rays, down to 64 spheres | 8.1 | 5.9 | 4.4 | 28.9 |
| rays, down to 30 spheres | 3.6 | 2.1 | 4.5 | 19.0 |
