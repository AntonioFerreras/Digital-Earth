# The sphere light solved and shown: first measurements

The solve and the read of `docs/outlines/20261124_4-per-frame-sphere-light.md` on the
cells of `20261124_5-sphere-light-cells.md`: `shaders/modes/cloud_light.slang`'s
weighted sweeps, from nothing each frame, and a march that reads the fluence at each
of its steps (`shaders/clouds/sphere_light.slang`). The bench's `sphere_light`, a
checkbox in the viewer's panel, puts it in place of the octaves. Every number: RTX
4090, 1920 x 1080, extinction 0.2 per metre, billows on, 16 sweeps of radius 0.95,
each part's fastest of three runs of 200 frames by GPU timestamps.

## A frame

| ms | 1 cloud 2 km off | 1 cloud filling the frame | 1,024 clouds from the side |
| --- | --- | --- | --- |
| cells | 0.9 | 0.9 | 30.5 |
| 16 sweeps | 0.40 | 0.39 | 12.0 |
| march, the sphere light | 15.5 | 39.2 | 17.0 |
| march, the octaves | 8.0 | 19.7 | 5.2 |

- **A sweep is 0.75 ms for 126,000 cells**, 1.7 before: a face summed again from 7
  samples in place of a matrix read, and no row threads.
- **The march costs twice the octaves'.** A step blends the fields of the spheres its
  brick's cells list, in two passes over them, and walks the voxels towards the sun
  and away from it; and the march runs through the rescaled medium, a fifth as dense,
  so deeper. The fluence written into the bricks, the outline's sixth point, is what
  takes this out of the march.

## The light in the bricks

The outline's sixth point, built after the above: `light_bricks` writes the corrected
fluence at 3 nodes an axis of every brick that holds cloud, a group to a brick, and
the march reads it with one filtered fetch and walks the voxels towards the sun alone.
A brick that is all cloud takes a slot for it while the light is on. The bench's
`sphere_light_read` chooses between this and the read from the spheres above.

| ms | 1 cloud 2 km off | 1 cloud filling the frame | 1,024 clouds from the side |
| --- | --- | --- | --- |
| the light written into the bricks | 0.17 | 0.16 | 1.04 |
| march, the light from the bricks | 7.3 | 19.5 | 5.7 |
| march, the light from the spheres | 15.5 | 39.2 | 17.0 |
| march, the octaves | 8.0 | 19.7 | 5.2 |

- **The march is the octaves' again,** and the light's own cost is the cells, the
  sweeps and a millisecond for the bricks.
- **The picture is the read from the spheres':** 0.15 to 0.26 of 255 apart in the
  mean over four views, 960 x 540.
- **Far clouds flatten a little.** A brick far off spans a whole cloud, and 3 nodes
  across it cannot hold its lit and shaded sides apart: on the 1,024 clouds 784
  pixels of 518,400 differ from the read from the spheres by more than 24 of 255, all
  on the smallest clouds at the horizon. With 5 nodes an axis they are 96, for 2.9 ms
  in place of 1.04 and 262 MB in place of 57.

## Against the model

One cloud, billows off: the frame's numbers after its 16 sweeps are 1.4e-5 from the
same 16 sweeps of the dumped cells in NumPy, and 0.54% from those cells' converged
values.

## Against the reference

One cloud 2 km off with its billows, 960 x 540, the path-traced reference at 768 and
1,536 samples; display values over the cloud's part of the frame.

| view | the sphere light's mean difference | the octaves' |
| --- | --- | --- |
| sun 53 degrees up, behind the camera's left | 4.6 of 255 | 18.8 |
| sun 7 degrees up, behind the cloud | 3.7 of 255 | 17.2 |

- **It reads as the reference does:** soft throughout, no dark creases between
  billows, the lit rim against the sun, the blue of the sky in the shaded base. The
  octaves' hard brown creases are gone.
- **It is smoother than the reference:** the billows' fine relief is fainter, as the
  fluence varies at the spheres' scale and not the billows'.

## What reading taught

- **A kernel declares every global of the modules it imports,** read or not, so the
  bench's kernels all carry the light's buffers; with the light off they are bound to
  placeholders of one element.
- **The spheres are listed a transport mean free path past their cloud while the
  light is on,** so that a point's blend finds every sphere within that of the
  nearest; without it the blend steps at the lists' cells.

## Not covered

- The sky's part, which no model checks.
- A sky of clouds lit by it on screen: 60 ms a frame as built, of which 25 the rays
  and 12 the sweeps, until far clouds carry fewer spheres.
- The correction's table, fitted to the model's older counts.
