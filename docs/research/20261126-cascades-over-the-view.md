# The cascades' voxels, in pixels

With clouds of half the old size the far ones came out soft. The question: how many
pixels does a voxel span, and what sets it?

## Derivation

A view `lines` pixels high with half its vertical field's tangent `t` sees a length
`v` at depth `z` across `v lines / (2 t z)` pixels.

Cascade `j` has voxels `v_j = v_0 2^j` and a box of `N` bricks, `8 N` voxels, an
axis. Say the box holds all of the view out to the depth `Z_j`; past it the view is
cascade `j + 1`'s. `Z_j` is a fixed share of the box, so `Z_j / v_j = D` is one number
for all cascades: the voxels already grow with distance, and a voxel spans

    lines / (t D)     pixels just past a handover, its most,
    lines / (2 t D)   just before the next.

So the pixels a voxel spans are set by `D` alone, the depth in its own voxels that a
box holds the view to. The first cascade's brick edge does not enter; it only sets
how fine the voxels are near the camera.

- **Boxes about the camera.** The camera is within 8 bricks of the box's middle, as
  the box moves two groups at a time, so `D = 8 (N / 2 - 8)`: 448 voxels for 128
  bricks.
- **Boxes over the view.** The view's four corner rays reach, per unit of depth,
  some span along each axis, the camera's own place counted; `w` is the widest of
  the three. The box, less the 16 bricks the snapping may take, holds the view to
  `D = 8 (N - 16) / w`. `w` is 1 looking along an axis with a field no wider than
  53°; it is 1.13 in the preset's view.

For a wanted `p` pixels: `N = 16 + lines w / (8 p t)`.

## Built

`cascades_about = .view` (`src/render/clouds/BrickMap.zig`'s `follow`), the default.
Each box but the last lies over the view from the camera out to the greatest depth
it holds all of, the room left along an axis split to both sides, snapped down two
groups, then moved inside the cascade after it. The last stays about the camera, so
that the sky behind is held. What lies behind the camera is coarser than it was: it
is not seen, and casts its shadows from coarser voxels.

## Measured

`presets/sky-clouds.zon`, 1920x1080, vertical field 31°, RTX 4090 with nothing else
on it, GPU timestamps, 200 frames, three runs, ms:

| cascades about | a voxel, pixels at most | bricks of voxels | light: bricks | march | frame |
| --- | --- | --- | --- | --- | --- |
| the camera | 8.7 | 55,326 | 1.8 | 2.5 | 27.1 |
| the view | 4.9 | 56,160 | 3.4 | 3.1 | 29.3 |

More bricks an axis, tried in builds not kept, the same view with all the far
clouds' spheres, 64 frames:

| bricks an axis | a voxel, pixels at most | bricks of voxels | bricks: fill | light: bricks | frame |
| --- | --- | --- | --- | --- | --- |
| 128 | 4.9 | 56,801 | 6.6 | 3.5 | 39.6 |
| 192 | 3.1 | 255,213 | 21.8 | 10.2 | 66.6 |
| 256 | 2.3 | 318,419, the pool holds 262,144 | | | |

Half as many bricks again an axis took 4.5 times the bricks.
