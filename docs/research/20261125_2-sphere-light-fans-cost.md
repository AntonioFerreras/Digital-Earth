# The cost of the sphere light's fans

`cells: fans` (`measure_fans`, `shaders/modes/cloud_cells.slang`) finds each sphere's
exposed surface points and follows four rays from each. It was the largest step of
the sphere light on a full sky. This note says where its time went, what made it
cheaper without changing what it computes, what did not, and what is left. Growing
far clouds from fewer spheres is left out on purpose.

All times are the fastest of 3 runs of 200 frames on the RTX 4090 that also drives
the desktop, 1920x1080, one sample a frame, from the GPU's timestamps.

## Result

| scene | spheres | fans before, ms | fans after, ms |
| --- | --- | --- | --- |
| one cloud, 2 km away | 123 | 0.224 | 0.183 |
| one cloud, filling the frame | 123 | 0.229 | 0.188 |
| four clouds | 494 | 0.221 | 0.196 |
| 1,024 clouds | 126,443 | 24.65 | 17.66 |
| 2,025 clouds, from above | 250,036 | 50.25 | 36.02 |

No other step's time moved. Renders before and after differ by at most 2 of 255 on
any pixel (mean 0.002 to 0.006) on three scenes.

## Where the time went

Counted on the 1,024 clouds, a frame:

- 10.1 million rays leave exposed points (42% of the 192 a sphere may have).
- A ray looks for the next sphere it enters 1.42 times on average: 14.3 million
  searches.
- A search tested 122 spheres read from the lists, 1.74 billion tests in all: two
  lists of about 61, since a list's cell is two to four times as wide as a sphere's
  reach.
- 67% of the searches find nothing near and walk on to the rays' reach, 2 km.

By switching parts off, of 24.5 ms: the search 20, summing the rays into a cell's
numbers 5 (it and the search overlap in what the rest costs), everything else under
2.

## How the kernel's time behaves

Found by measurement, and what the changes below rest on:

- **A warp pays for each loop step, however few of its threads take it.** The 9% of
  list tests left after the change below cost as much as the other 91% had, because
  each was one ray's while the 31 beside it waited. Packing the exposed points' rays
  into the group's first threads changed nothing: exposed points already come in
  runs.
- **What a group keeps in shared memory beyond its need is not free.** 4 KB of
  unused shared memory slowed the old kernel by 15%.
- **A few more values alive across the walk cost a step.** Twelve more words a
  thread (the held cells' corners kept instead of recomputed) cost 4.4 ms; so did
  eight words of lists kept to read later. Fewer than now gained nothing.
- **Reading a list's spheres through their indices is not what costs.** Reading
  them in sequence instead changed the time by 2%.

## What was kept

1. **Sums added to as the rays go** (kernel). The kernel kept every stretch of every
   ray, 6 KB a group, and then 32 threads each went through all 768 to sum a slot.
   Now a ray adds its share straight to the slot's sums with atomic adds of whole
   steps, 2^31 / 96 to the unit, about 4.5e-8. A sum no longer depends on the order
   the threads run in. 24.6 to 22.0 ms.
2. **A group holds the spheres near its cell** (kernel and algorithm). The lists of
   the 2x2x2 cells nearest the sphere's centre, at each of the 4 levels, are read
   once a group into 256 places of shared memory, each sphere once, by its hash, those
   past the rays' reach left out. A ray tests these without touching the lists, and
   the walk skips a list the group holds. A list that did not fit is flagged and read
   as before. This alone did not pay: testing every held sphere cost what it saved.
3. **A mask of directions over the held spheres** (algorithm). Directions fall in 64
   bins of the octahedral map. Per bin a bit a held sphere says whether any ray of
   the cell in that bin can meet it: the cone the sphere, widened by the cell's own
   radius, subtends from the cell's centre against the cone that holds the bin. A
   search tests about 25 spheres in place of 122. With 2: 22.0 to 17.7 ms.

On the 1,024 clouds the tests fell from 1.74 billion read from the lists to 0.36
billion from shared memory and 0.16 billion still from the lists.

## Does it compute the same

- **One cloud, against the NumPy model:** exposed points 2,574 of 2,574; the light
  they take from cells off by 7.7e-6, as before; the 16 sweeps off the same sweeps in
  NumPy by 1.4e-5, as before.
- **1,024 clouds, new against old:** the cells' own equations to 1e-9; what the
  frame gives to 1e-6; a cell's shares, summed, to 4e-7 in the mean. The solution
  differs by 6.5e-4, where two runs of the old kernel differ by 2.4e-4: 45,000 cells
  see more than their 32 slots hold, and which sources keep a slot was and is left
  to which thread comes first.
- **113 of 126,443 cells differ by more than 1e-4 in summed share.** Each traced in
  float64 against every sphere (NumPy, outside the tree): the new kernel is the
  nearer in 52 and the old in 61; the new is off the trace by 4.8e-3 in the mean and
  by more than 1e-3 in 14, the old by 6.2e-3 and in 21. So the two differ by chance,
  neither for the worse. In the cells looked at one stretch went to another sphere
  0.4 to 1.3 km from the cell. A likely cause, not established: where a stretch ends
  is found from the difference of two numbers near the square of that distance, in
  single precision, and the two builds round it differently.
- **Both kernels, against that trace, on 400 cells drawn at random:** off by more
  than 1e-3 of summed share in 6 and by more than 1e-2 in 3, the same cells and
  amounts for both, the worst 0.39 of a cell's 10 or so. Not explained: either the
  trace or both kernels are wrong there. It is not from this change.

## Tried and dropped

| change | fans, ms | against |
| --- | --- | --- |
| the held spheres with no mask, 192 places | 23.7 | 21.8 without them |
| rays of exposed points packed into the first threads | 24.2 | 24.7 |
| lists outside the held cells kept and read together | 23.5 to 26.9 | 19.3 |
| the held cells' corners kept, not recomputed | 23.9 | 19.5 |
| 16 direction bins in place of 64 | 20.4 | 19.4 |
| 96 held places | 25.8 | 19.4 |
| 128 to 224 held places | 18.7 to 19.4 | 19.4 |
| 320 held places | 17.9 | 17.8 at 256 |

## What is left, of 17.7 ms

Roughly: 2.9 everything but the search; 4.5 loading, masking and testing the held
spheres; 3.3 walking bricks past them; 2.5 telling held lists from others and
reading the others' heads; 4.5 testing the spheres of lists outside the held cells.

- **Only the levels a cascade uses.** A walk asks all 4 levels at every brick, yet a
  cascade lists its spheres at one or two. A word a cascade, set as the lists are
  counted, would let the walk skip the rest, and let a ray start its walk where it
  leaves the held cells. Estimated 2 to 2.5 ms; not measured.
- **The exchange slots.** Not a cost but a loss: 36% of cells on the 1,024 clouds
  and 35% on the 2,025 see more sources than 32 slots hold. A slot's sums are now 44 bytes a group, so more slots
  cost shared memory no longer; the buffer a sweep reads is what grows.
- **Fewer far spheres** is the large one: both the rays and the lists shrink.
  Measured below.

## Fewer far spheres

A cloud's recipe grows its largest spheres first, so a cloud held to its first N is
the same cloud without its smallest. Three settings: a cloud of the sky nearer the
camera than `sky_near_m` grows all its spheres, one farther than `sky_far_m` grows
`sky_far_spheres`, and between the two the count falls evenly with the distance.
The count is not whole: its last sphere has the left-over part of its radius, and as
no sphere grew on the last one the rest are as they would be without it. So a cloud
that nears or recedes gains and loses no sphere at once. The defaults leave every
cloud whole.

`presets/sky-clouds.zon` with the sphere light on, 1,024 clouds, 1920x1080, the
fastest of three runs of 200 frames, ms. The view has a cloud filling the frame,
which is why the march is long.

| a cloud grows | spheres | fans | sweeps | other parts a sphere | bricks fill | march | frame |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | 126,443 | 17.8 | 11.7 | 8.2 | 3.8 | 29.2 | 71.4 |
| 64 past 15 km, all nearer | 70,292 | 8.4 | 6.1 | 5.7 | 3.6 | 31.0 | 54.4 |
| all to 5 km, down to 64 at 15 km | 67,903 | 7.8 | 5.8 | 5.6 | 3.6 | 29.3 | 53.5 |
| all to 5 km, down to 30 at 15 km | 34,356 | 3.6 | 2.2 | 4.2 | 3.3 | 30.3 | 43.7 |

The rays fall faster than the spheres do, a search having fewer to test as well as
there being fewer searches. At 64 a cloud keeps its rows, lobes, tower and small
spheres and loses its tiny ones; at 30 it loses the small ones too, and its outline
changes where it is seen large.

That nothing comes or goes at once: the 5 to 15 km ramp moved outwards by 2 m
changes no pixel of a 1920x1080 frame by more than 1 of 255, as two runs of one
setting differ; by 20 m, 141 pixels by more than 2 and 7 by more than 8; by 200 m,
761 and 157. A sphere part-way in lies inside its parent until its radius passes
a twentieth of the parent's, the cells of such spheres having no volume to solve,
and no cell's light came out other than finite.
