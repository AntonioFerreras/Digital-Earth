# The march's cost is its walk towards the sun

Where the sphere light's march spends its time in a sky of clouds, and what a store of
the sun's depth at the bricks' light nodes does to it. Every number: RTX 4090,
1920 x 1080, `presets/sky-clouds.zon` with `sphere_light` on (1,024 clouds, 126,443
spheres, sun 7 degrees up, a cloud filling the frame), GPU timestamps; the timings the
fastest of two or three runs of 200 frames, the counts from one frame. The variants
are edits of an installed copy's shaders, none of them in the tree.

## Where the time goes

| the march | ms |
| --- | --- |
| as it is | 29.7 |
| the walk towards the sun stopped at depth 6 in place of 90 | 11.2 |
| no walk towards the sun | 1.7 |
| nor the fetch of the light | 1.5 |

- **The walk towards the sun is 28 of the 29.7 ms.** The view's own walk, its density
  reads and the fetch of the light are 1.7.
- **A frame takes 20.9 million walks**, one per view step that holds cloud: 13.5 steps
  for each of the 1.54 million pixels that see cloud.
- **A walk crosses the sky.** 99.2% leave the cascades with less than the series'
  depth of 90; 5.7% end with a depth below 1. On the way a walk makes 48.6 stretches
  of air, 11.8 of cloud (5.9 by a brick's mean), 17.7 voxel reads, and finds its place
  again 24.3 times.
- **The air is near the camera:** 31.8 of the 48.6 air stretches lie in the first
  cascade, 10.4 in the second, 6.3 beyond.
- **By the two timings and their counts,** a stretch costs about 0.014 ns of the
  frame and a voxel read 0.028: the air is some 14 ms, the voxel reads 10, the
  stretches of cloud 3.

## The sun's depth stored at the light's nodes

The light's kernel already walks towards the sun from each of a brick's 27 nodes. Two
variants keep what those walks find, as the transmittances exp(-depth) and
exp(-share depth), and the march reads them with the light's fetch.

| the sun's depth at a view step | march, the preset | sun 44 degrees up | the clouds 1.2 km on |
| --- | --- | --- | --- |
| walked to the sky's edge | 30 to 32 | 21 to 23 | 5 to 6 |
| walked to the brick's face, the rest read there | 3.2 | 2.9 | 1.3 |
| read at the step, no walk | 1.9 | 2.1 | 1.1 |

- **Both are wrong to the eye.** Three nodes across a brick, 16 m apart in the first
  cascade, hold a shadow's edge as a ramp from one node to the next: the walk to the
  face shows lines along the bricks' faces, where the walked depth on one side meets
  the read one on the other, and the read at the step shows lit and shaded blocks.
- **They differ from the walk by** 34,373 and 131,763 pixels of 2,073,600 by more
  than 24 of 255 in the preset's view.

## What is left to try

- **Exact:** fewer stretches of air. A group of bricks is the one level above a
  brick; levels of 2 and 4 bricks below it and of several groups above would cross
  the first cascade's air in a few stretches. By the costs above some 9 ms of the 14.
- **A finer store of the sun's depth,** which no walk per view step can match for
  cost, wants a design of its own: the nodes are too few, and a walk from every voxel
  is 24.6 million walks a frame, more than the march makes.
