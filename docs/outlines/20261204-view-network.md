# The view network: the clouds' light per pixel

The light network reads 26 directions at every brick node and lights the nodes, and the
march reads the nodes. Fitted offline, a network that reads an MRPNN-like stencil of the
cloud about a point, turned with the sun and the view, gives the light the point scatters
towards the camera at half the error of one reading the 26 directions, on clouds of every
size tried (docs/research/20261127-light-network.md, "MRPNN-style reads"). This puts it
in the bench: `light = .view_network`.

## The march

The view march takes the sun's single scatter exactly at every step, as the approximation
does with no octaves. Every other light comes from the network at a few points along the
view: those where the view's opacity crosses `(k + u) / K` for k below K, u one draw a
pixel and frame. Each such point stands for a K-th of the view's opacity, so the light it
adds is the network's times that share, and the points the view never reaches add none.
This is a stratified first collision of the real medium, the samples' own distribution,
and K evaluations a pixel at most. K is a setting; the bench's frames average the draws.

## The pyramid

The stencil reads, per tap, the density and the sun's beam through the rescaled medium,
blurred over a box as wide as the tap lies far.

- **Density.** Per slot, its voxels' mean as a float, written when the brick is filled.
  Per frame, per cascade a 128³ grid of its bricks' means, the cells a finer cascade
  covers taken from that cascade, and each grid halved down to one cell. All in one 3D
  texture, the levels side by side along x and the cascades along z. A box `size` wide
  reads the finest cascade holding the tap at the level whose cell is `size`, linearly
  between the two levels about it.
- **The sun's beam.** `sun_shadows` per cascade, the lines a brick apart, read at the
  cascade whose brick is `size`; the last cascade's for anything larger.

A box narrower than a brick of its tap's cascade reads the tap itself, its density and
its beam walked to the sun, as the pyramid and the shadows would blur it past its width.
On one held-out scene these reads correlate with the boxes' means at 0.95 to 1.00 for
density at every level, and at 0.90 to 1.00 for the beam but at the coarsest level
(0.70), where the eight walks a box's mean takes are themselves few.

## The fit

The sampler reads the stencil from the pyramid beside the boxes it reads now, and draws
its points where the view first collides in the real medium. One network, 3x64, reads the
point's own seven, the view's angle and height, the stencil's 280 and its 14 phases, and
gives the sun past the single scatter and the sky in each colour over the bare sky's mean.
`train_view.py` writes it for `src/render/clouds/view_network.f32`.

## Steps

1. Slot means, the pyramid's passes, its readers; the sampler's pyramid block. Check the
   pyramid's reads against the boxes on a scene.
2. New samples (here and on ai-h100-01), the fit, the export.
3. `.view_network` in the march; renders against the reference, and its cost.
