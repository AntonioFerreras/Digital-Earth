# Sparse cloud medium: outline

The bench now holds a volume per layer of the sky (`docs/research/20261022-cloud-bench.md`,
Layers of cloud), each with its own probe octree. A layer's bake sees its own cloud
alone, so a higher layer's shadow, the light between layers and the dimming where
boxes overlap are all missing or patched: a march of the sun through the other layers
at relight, and an extinction-weighted mean of the layers' probes where boxes overlap.
This outline replaces both with one medium and one probe field over all the volumes,
and makes the density sparse, so that volumes far apart or mostly empty cost what
their cloud costs.

## What is true now

- **Density:** each `.ecld` is a dense box, one f16 per voxel, uploaded as one 3D
  texture per volume. Next to it lie a majorant per cell of 8 voxels with its 2x and
  4x coarsenings, and a distance texture at half resolution for the probe layout.
  The majorants are small: the WDAS half's are 3 MB against its 1.53 GiB of density.
- **Empty space costs memory, not time:** the walks step over cells whose majorant is
  zero, so the tracking already skips air inside a box.
- **Limits:** a volume file holds at most 4 GiB, and the converter downsampled the
  cumulonimbus field to fit; the full WDAS cloud, 12.3 GiB dense, does not.
- **Voxel sizes differ:** 0.42 units for the WDAS half and the simulated clouds,
  0.6 to 1.7 for the altocumulus fields, 3.4 for the cumulonimbus field. One grid at
  one resolution over every volume would mean resampling them.
- **The probe layout is dense in its finest cells:** `ProbeLayout.cell_leaves` holds
  a u32 per finest cell, and the builder's depths and level pyramid hold about 6
  bytes per finest cell on the host. Over the WDAS box at h0 = 3.56 that is 1.3 M
  cells; over the WDAS cloud and the cumulonimbus field together at the same h0 it
  would be 720 M, 2.9 GB of leaf table alone.

Bricks of each volume whose majorant is nonzero, by brick edge (the majorants are
dilated by a voxel, so these slightly overstate the cloud):

| volume | dense | 8³ | 16³ | 32³ |
| --- | --- | --- | --- | --- |
| wdas_cloud_half | 1.53 GiB | 26 % | 28 % | 31 % |
| hd_cloud_1 | 0.51 GiB | 33 % | 36 % | 42 % |
| hd_cloud_3 | 0.59 GiB | 25 % | 28 % | 33 % |
| altocumulus_7 | 0.43 GiB | 19 % | 22 % | 27 % |
| altocumulus_9 | 1.92 GiB | 17 % | 20 % | 24 % |
| cumulonimbus_field_8 | 1.53 GiB | 11 % | 14 % | 18 % |

## Density: bricks

- **Bricks of 16³ voxels** in a 3D atlas per volume, r16f, each stored
  as 17³ with an apron on its high side holding its neighbours' first voxels. 8³
  bricks fit the cloud more tightly but their aprons cost more than they save; 32³
  bricks hold too much air.
- **Per volume, an indirection buffer**, 16 bytes per brick: the offset from voxel
  coordinates to its slot's atlas coordinates, or to an empty slot 0 for air. The
  WDAS half has 63 x 43 x 77 bricks, 3.3 MB.
- **Majorants stay dense per volume,** as they are: they are already the coarse
  occupancy, and the walks read them as now.
- **A density read** finds its brick from the trilinear filter's lower voxel,
  floor(q - 0.5) in voxel coordinates, loads the indirection texel, and samples the
  atlas at that brick: the upper voxel lies in the brick or its apron, so the
  hardware filter reads the same eight voxels as the dense texture and returns the
  same value. An empty brick reads zero. The tricubic filter's eight trilinear taps
  each do their own lookup, as they may fall in different bricks.
- **Edges:** taps are clamped to the grid as the dense texture's clamp does, before
  the brick is found.
- **Which bricks exist:** those whose 17³ footprint holds density above zero, so
  that every value a filter reads is stored.
- **Bricked at load:** the loader bricks the dense `.ecld` slab by slab as it uploads,
  so every converted volume keeps working. A sparse file format, written by the
  converter, comes later and lifts the 4 GiB limit; it is not needed to start.

Atlas memory at 16³ bricks with the high-side apron, 1.20 times the bricks' voxels:

| volume | dense | bricked |
| --- | --- | --- |
| wdas_cloud_half | 1.53 GiB | 0.51 GiB |
| altocumulus_9 | 1.92 GiB | 0.47 GiB |
| cumulonimbus_field_8 | 1.53 GiB | 0.25 GiB |
| full WDAS cloud, once a sparse file exists | 12.3 GiB | about 4 GiB |
| cumulonimbus field at native resolution, likewise | 3.2 GiB | about 0.5 GiB |

## One medium over the volumes

The layers cost the single cloud as much as the bricks did: at 1440p the
approximation went from 13.2 to 19.3 ms per sample with them and the reference from
66 to 73, before any brick. Their loops ran over every slot with an index the
compiler could not resolve, so that the four walks of `LayerWalk`, its flags and the
weights lived in local memory and every density, majorant and probe read indexed an
array of textures; a march over one slot, unchanged otherwise, took the reference
back to 66 (`docs/research/20261022-cloud-bench.md`, The density in bricks). Volumes
a ray misses cost a box test; what must go is the per-slot state and the indexed
bindings.

- **Volumes, not layers:** the config lists up to four volume stems
  (`cloud_volumes`), and the bench settings place each (`volumes`): its grid's base
  at an altitude, its own frame moved along the bench frame's x and z. The layer
  kinds and their fixed altitudes go; the height scheme stays in the research doc
  as the defaults' guide.
- **Shared on the GPU:** one brick atlas, one buffer of brick offsets and one buffer
  of majorants at the three walk levels hold every volume, built when the mode
  starts, as it does on any change of volume. A volume's uniforms hold its box, its
  voxel and where its bricks and majorants start; the filled volumes come first, and
  their count bounds every loop.
- **One walk at a time:** a collision drawn in each volume before the nearest so far
  and the transmittance a product over the volumes, each volume walked in turn; the
  sun's optical depth a sum over the volumes. The approximation's march takes the
  ray in intervals between box boundaries: inside one box it walks that volume's
  majorant cells as the single-volume march did; where boxes overlap it steps
  evenly, summing the extinctions of the boxes that hold the point and weighting
  their probes by them.
- **Probes stay per volume** until the field over the union replaces them; their
  reads index the volume's buffers by the interval's volume.

## One probe field over the union

- **Spacing per volume:** a cloud's surface probes sit at c times its own voxel, with
  one c over all volumes found by the budget's bisection, where today h0 alone is
  bisected. A single volume gets the layout it gets today, h0 = c voxel. A coarse
  volume's leaves start at the level that matches its voxel, 3 levels above the
  finest for the cumulonimbus field against the WDAS cloud. Where boxes overlap the
  finer volume's floor wins.
- **One lattice:** finest cells of edge h0 = c times the finest voxel over the loaded
  volumes, origin at the union box's corner, in the bench frame.
- **Sparse leaf table:** a block table over the union, one u32 per block of 8³
  finest cells: empty, a leaf covering the whole block, or a page of 8³ leaf entries
  for a block holding finer leaves. The cumulonimbus field's blocks are almost all
  whole leaves. Lookup: one block load, and a page load where there is one.
- **Building per root:** the builder works root by root, 64³ finest cells each, over
  the roots that overlap a volume's box, so the host never holds the union's finest
  cells at once. Each volume's depths are measured on cells of its own floor level,
  so a coarse volume costs what it costs alone, and the depths of overlapping volumes
  combine by the deeper.
- **Photons over the union:** a photon picks a volume's box in proportion to that
  box's probe count, enters it from a uniform direction at a uniform point of its
  projected area, and counts only if this box is the first the line enters; its
  weight is the box's projected area over that box's photon count. Every line
  through the union is then sampled at the density its first box gives it and
  weighted by the inverse, which is unbiased, and each volume gets photons as it has
  probes. The photon then collides through every volume.
- **Walks, the sky's single scattering and the sun's reach** track through every
  volume with the layer functions that exist. The sun's reach textures stay per
  volume, measured through all of them.
- **Removed:** the per-layer probes, bakes and caches, the sun's occlusion march at
  relight, and the weighted mean of the layers' probes.
- **Cache key:** every loaded volume's grid and shift, in layer order. A single
  volume's key and layout stay as today, so the WDAS caches keep loading.
- **Budget:** one for the field. Volumes added to the WDAS cloud thin its probes
  unless it rises; the panel shows each volume's probe count and surface spacing.

## Plan

1. **Bricked density, one volume:** the atlas, the indirection, the bricking at load,
   the reads in `BenchVolume`, the layout depths reading through the bricks. Verify:
   the reference and the approximation of the WDAS preset at a fixed seed match the
   dense path to float precision, with the PFM difference printed; then the view's
   time against the dense path at equal samples. **Done**, measured in
   `docs/research/20261022-cloud-bench.md`, The density in bricks. Each layer brings
   its own atlas, so step 2's sharing is left until a reason for it appears; the dense
   path is gone, its build kept outside the repository for comparison.
2. **Volumes instead of layers,** the atlas, offsets and majorants shared, the walks
   one at a time. Verify: the WDAS preset matches step 1's images to float precision
   at 1440p, and its times return to near the single-volume march's; two volumes,
   apart and overlapping, render and bake. **Done**: the reference is bit for bit
   step 1's and the approximation matches to 1e-8; the majorants moved to one 3D
   texture, and the reference is compiled for the volume count
   (`docs/research/20261022-cloud-bench.md`, Volumes of cloud; their times, at the
   single-volume code's view, in What the volumes cost a single cloud). Overlapping volumes
   showed that the sun's occlusion march darkens a cloud under another far beyond
   the reference, which step 4 answers.
3. **Union layout on the CPU,** with `Occupancy` as the reference. Tests: two balls
   far apart and of different voxels lay out with each ball's floor level, the table
   memory grows with occupied blocks, not with the union's box; one ball lays out as
   today, cell for cell. **Done**; the last was checked against the old builder's
   output and not kept as a test.
4. **Union bake:** photons over the boxes, walks and sky transfer through every
   volume, the block table in `probe_radiance` and the bake. Verify: the WDAS cloud
   alone loads its existing cache and renders as before; two layers bake to the walk
   limit with the error view checked by eye. **Done**, in
   `docs/research/20261022-cloud-bench.md`, One probe field over the volumes: the
   field lies in the first volume's frame, so that the cache key holds the others'
   shifts from it, and a round's photons are shared among the boxes by index ranges.
   The single cloud's approximation came out slower, its cause open.
5. **Removal** of the per-layer probes and the occlusion march, and the docs.
   **Done** with step 4, as the field replaced them.
6. **Later, separately:** the sparse `.ecld` format in the converter and loader, then
   the full WDAS cloud and the cumulonimbus field at native resolution.

## Decisions

- **Decided, superseding the bricks:** the density stored dense as its square root in
  8 bits, every volume in one texture (`docs/research/20261022-cloud-bench.md`, The
  density's root in 8 bits). A read is one sample, at 0.77 GiB for the WDAS half
  against 0.51 GiB bricked; its times are in that document's What the volumes cost a
  single cloud. The volumes too large to hold dense, the full WDAS cloud and the cumulonimbus field at native
  resolution, wait for step 6, which may bring the bricks back for them alone.

- **Decided:** photons per box by probe count, not by projected area, which would
  give the WDAS cloud a few percent of the photons next to the storm field.
- **Decided:** the sparse file format later.
- **Decided:** spacing c times each volume's voxel, not one h0 for every volume,
  which at the WDAS cloud's spacing would put tens of millions of probes on the
  cumulonimbus field.
- **Decided:** brick edge 16³ with a one-voxel apron on the high side, and a
  lookup per trilinear tap. It serves both filters: the tricubic B-spline's eight
  taps are trilinear reads, each finding its own brick. An apron sized for the
  B-spline's support, one voxel below and two above (19³, 1.67 times the voxels
  against 1.20), would save seven lookups per cubic read; it is a change to the
  bricking alone, taken only if step 1's timing asks for it.
- **Decided, to revisit:** the bricks' cost is accepted for now: against the dense
  path the reference is 16 % slower, the approximation 6 % faster, the bake 3 %
  slower (`docs/research/20261022-cloud-bench.md`, The density in bricks). Neither
  the indirection's load nor the sparsity is the cost, and loading a cell's slot as
  the walk enters it, or keeping the last brick's along a ray, made the reference
  slower; so neither a 3D-texture indirection nor a low-side apron is likely to help.
  What would remove the read's work entirely is the hardware's sparse residency,
  whose unmapped tiles read zero, which slang-rhi does not expose.

## Risks

- **The indirection load** sits in front of every density read, and delta tracking
  reads density at every tentative collision; its cost is measured and accepted for
  now (Decisions).
- **Spacing by voxel** assumes a volume's light varies at the scale of its voxel; a
  coarse field of thin cloud may want finer probes than its voxel suggests.
- **First-box photons** waste the photons whose line entered another box first; with
  boxes stacked vertically and a high sun that may be a large share for the lower
  box.
- **The budget across volumes:** one budget for clouds of very different areas may
  leave the small hero cloud coarser than it is alone.
