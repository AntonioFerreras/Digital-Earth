# The cumulus brick fill's cost

`fill_cumulus_bricks` (shaders/modes/cloud_bricks.slang) on `presets/cumulus-test.zon`
at 1920x1080, RTX 4090: 27,600 bricks filled a frame, timed over all 32 frames with
`earth render --time-every-frame` (without it only the first four frames are timed,
which run colder and vary by a millisecond or more). A/B runs interleave three of each
and compare medians.

## Where the time goes

Measured by returning early behind `bench.cumulus_density.z == 0.0`, true at run time
but opaque to the compiler, so that every variant keeps the whole kernel's registers.
Variants that really remove code measure what the compiler drops, not what runs.

| phase | ms |
| --- | --- |
| lists of reaching spheres, voxel writes | 0.5 |
| the nearest two spheres | 1.0 |
| setup: profile, base draws, extinction | 2.4, of it the base draws 1.6 |
| the spheres' loop, the billows' displaced surfaces | 5.8 |
| wisps' push and erosion | ~0 |

On average 17 spheres reach a brick (471,340 over 27,600), at most 350 here and 2000
in `nice-cumulus-shot`, which overflows REACHING_MAX (1024). Weighted by samples, the
loop visits 67 spheres a sample: 1.33 billion visits a frame, of which 16 million
(1.2%) read a displaced surface; the rest are culled after three loads and a distance.

The driver (VK_KHR_pipeline_executable_properties) gives the kernel 80 registers and
33 KB of shared memory a group, of which only 4 KB is declared: the rest grows with
the billows' code (removing their branches one by one takes it down to 12 KB), so it
is taken to be the driver's register spill. Without the billows the kernel has 40
registers and runs in 5.6 ms against 7.6 ms with their code present but skipped.

## Kept

- The base draws a column's three threads read are weighed by all three, a third of
  the base's spheres each, and their Gaussian sums combined: 9.5 to 8.8 ms.
- `displaced_distance` reads `billow_shift` from one call site, the slope's second
  read looping back to it, so the billows' code is inlined once a scale: 8.8 to 8.6 ms.

Both leave the images as they were to within what two runs of the same build differ
by (26% of pixels differ, mean relative difference 1.8e-5, from the order atomics
build the sphere lists in).

## Tried and dropped

| change | ms | against |
| --- | --- | --- |
| spheres' loads shared across the wave (`WaveReadLaneAt`) | 33.8 | 27.7 (first frames) |
| the brick's density summed per wave (`WaveActiveSum`) | no change | |
| spheres copied into shared memory for the nearest two | no change | |
| the nearest two visited first in the loop | no change | |
| one thread a column makes its base draws, the others wait | 9.44 | 8.67 |
| a column's base draws merged in turn into one slot (29.7 KB) | 8.78 | 8.85 |
| a whole column a thread (CUMULUS_RUN 9, 10 KB shared) | 10.9 | 8.8 |
| the extinction reckoned after the loop | registers unchanged | |
| twelve regions a brick, each listing the spheres that may matter to it | 10.27 | 8.61 |

The regions' lists keep a sphere unless its gap's bound lies past what the loop reads
at the brick's widest fade, blend and wisps; with fringes that scale with sphere size
that is wide, and the visits fell only to 1.22 billion. What culls in the loop is its
running nearest distances, which no bound known before it holds.

## The billows in a pass of their own, weighed

A pass without the billows cannot cull by the loop's running distances, which only the
billows give. Taken from bounds alone (a sphere's displaced distance lies between its
gap less its band's outward reach and its gap less its inward reach), the spheres that
may matter to a sample are 28.9 million a frame against the 16.3 million the loop reads
now, for 5.24 million samples (26%), 2.04 million of them with more than four.

Reckoned from the parts measured: the pass without billows 5.6 ms and 0.5 ms more for
the bounds; the samples left over, their state and spheres, about 280 MB a frame
written and read, 0.6 ms; the billows read again with the loop's running cull over
each sample's spheres, about the 1.5 ms they take now; the bricks' means and marks in a
pass after, 0.2 ms. About 8.4 ms against 8.6, for some 300 MB of scratch and a fill in
three passes: not built.
