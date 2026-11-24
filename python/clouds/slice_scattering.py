"""Scattering in two dimensions over a slice of a cloud, for intuition: photons from a
sun in the slice's plane, at an angle a slider sets, are traced through the slice's
density as if it were a two-dimensional medium, and their fluence and flux are tallied
per cell and per band of scattering orders, the beam, the single scattering, then
bands doubling from 2 to 3 up to 64 to 127, and 128 or more, of which a range slider
picks the bands shown, or how far that flux runs down the fluence's gradient, or the
transmittance from each cell to the sun; the slice's own signed distance field, its
gradient and its curvature in inverse transport mean free paths, at the point at
the transport scale, at the point at the scale of its own depth, or at its nearest
surface point, are shown the same way, as is the curvature at the point's depth of
the sun's optical depth, the shape of the cloud as the sun sees it; a slider skews the
curvatures' rings along the sun, each ring point moved towards the sun by the skew
times its offset across the sun, so that the circle leans into an ellipse, and a switch
reads each ring at a few evenly spaced points instead of densely, as a shader could
afford; the sun's optical depth it reads is marched straight to the sun, or through a
cone of a slider's half-angle, reading the density's mip at the cone's width. The
slice's axis and offset are picked in the window, as is the phase's mean cosine, the
cloud phase's by default, and whether the density is taken as stored or filled from
its core like a bucket: the WDAS cloud's core is filled at a constant half of its
shell's peak, and the fill raises it to one, full until a slider's last fraction of
the way to the surface and falling to zero over that, with the stored density kept
wherever it is the denser. Each press of "trace" with the same settings adds its
photons to the tallies so far. A box dragged on the slice zooms in on it, a right
click shows the whole slice again. Up is +y of the cloud.

The photons fly through the whole slice at the file's own voxels, each voxel's optical
depth the bench's extinction over its length, whatever the view; what is shown is
averaged over square blocks of voxels so that the view's longer side has at most
--cells of them, so zooming in shows finer blocks of the same tallies, down to the
voxels themselves, with the photons so far kept. The phase in the plane is the wrapped Cauchy
distribution of mean cosine g, the two-dimensional Henyey-Greenstein. A photon flies
by cell-exact tracking (Amanatides and Woo), tallying its track length in each cell,
the track-length estimate of the fluence, and the track times its direction for the
flux, the direction the light travels; with no absorption it ends where it leaves the
slice. Each photon carries the sun's irradiance over its share of the slice's width
across the sun, so the fluence is per unit irradiance.

Run: pixi run -e py python python/clouds/slice_scattering.py cache/clouds/wdas_cloud_half.ecld \\
         --extinction 0.2 [--cells 256] [--photons 1000000] [--save slice.png]
"""

import argparse
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import taichi as ti
from matplotlib.colors import TwoSlopeNorm
from matplotlib.widgets import Button, RadioButtons, RangeSlider, RectangleSelector, Slider
from scipy.ndimage import distance_transform_edt, label
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "sun_network"))
from common import METRES_PER_UNIT  # noqa: E402
from features import view_phase  # noqa: E402
from probe_slice import AXES, FICK_LABEL, LOG_FLOOR, PLANE, draw_arrows, fick_agreement, read_cloud  # noqa: E402

# A photon that has flown this many cell crossings in one trace is dropped and counted:
# a guard against a slice thick enough to hold it for minutes.
STEPS_MAX = 1 << 24
# The bands of scattering orders tallied apart: the beam, the single scattering, then
# each doubling, the last open-ended.
ORDER_LOWS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
ORDERS = len(ORDER_LOWS)
ORDER_LABELS = tuple(f"{low}-{high - 1}" if high - low > 1 else str(low) for low, high in zip(ORDER_LOWS, ORDER_LOWS[1:])) + (f"{ORDER_LOWS[-1]}+",)
LAYERS = ("light", "flux vs gradient", "transmittance to sun", "density", "sdf", "sdf gradient", "sdf curvature", "sdf curvature at depth", "sdf curvature at surface", "sun-depth curvature at depth")
# Each ring read densely, or at as few evenly spaced points as a shader could afford.
RING_POINTS = ("dense", "64", "32", "16", "8", "4")
# The curvatures at which the smoothstep of a curvature layer is one and a half, picked
# by eye: concave enough reads fully, convex keeps half.
SMOOTHSTEP_ONE, SMOOTHSTEP_HALF = -2.0, 1.0
# As many as the probe slice viewer shows across WDAS.
ARROWS_ACROSS = 34


def phase_mean_cosine() -> float:
    """The cloud phase's mean cosine, atmosphere/phase.slang's `cloud_phase_mean_cosine`
    without the reduced peak, integrated from features.py's copy of the phase."""
    phase, _ = view_phase()
    mu = np.linspace(-1.0, 1.0, 200_001)
    p = np.array([phase(m) for m in mu])
    return float(np.trapz(p * mu, mu) * 2.0 * math.pi)


def slice_density(cloud: dict, axis: str, offset: int) -> np.ndarray:
    """The density's plane at `offset` along `axis` as (up, across), at the file's voxels."""
    index = [slice(None)] * 3
    index[2 - AXES.index(axis)] = offset
    plane = np.asarray(cloud["density"][tuple(index)], np.float32)
    across, up = (AXES.index(a) for a in PLANE[axis])
    return plane.T if up < across else plane


def blocks(array: np.ndarray, factor: int) -> np.ndarray:
    """`array` (rows, columns, ...) averaged over square blocks of `factor`, the last
    row and column of blocks padded with zeros, which lie outside the cloud's box."""
    rows, columns = (math.ceil(n / factor) * factor for n in array.shape[:2])
    padded = np.zeros((rows, columns) + array.shape[2:], array.dtype)
    padded[: array.shape[0], : array.shape[1]] = array
    return padded.reshape((rows // factor, factor, columns // factor, factor) + array.shape[2:]).mean((1, 3))


def signed_distance(density: np.ndarray) -> np.ndarray:
    """The slice's signed distance in voxels, positive inside, zero on the interface:
    each side's distance transform less half a voxel, with air past the slice's box.
    Within a voxel or so of the surface the
    transform's staircase overstates the distance by a fraction of a voxel."""
    inside = np.pad(density > 0.0, 1)
    return np.where(inside, distance_transform_edt(inside) - 0.5, 0.5 - distance_transform_edt(~inside))[1:-1, 1:-1]


def ring(radius: float, skew: np.ndarray, count: int | None) -> np.ndarray:
    """The circle of `radius` about the kernel's centre cell, each point moved by the
    2 x 2 `skew`, as each cell's share of its length in cells, the points spread
    bilinearly: `count` evenly spaced points, or with None enough to cover it. A linear
    map keeps the ring symmetric about the centre, so convolving with it, which turns
    it over, reads the same ring."""
    # The ring's farthest reach along an axis is the radius times the row's absolute sum.
    reach = int(math.ceil(radius * np.abs(skew).sum(1).max())) + 1
    if count is None:
        # Half a cell apart or closer, the most a map with that reach can stretch them.
        count = int(math.ceil(4.0 * math.pi * reach)) + 8
    angle = 2.0 * math.pi * (np.arange(count) + 0.5) / count
    x, y = skew @ np.stack((radius * np.cos(angle), radius * np.sin(angle))) + reach
    column, row = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    share_x, share_y = x - column, y - row
    kernel = np.zeros((2 * reach + 1, 2 * reach + 1))
    length = 2.0 * math.pi * radius / count
    for step_y, weight_y in ((0, 1.0 - share_y), (1, share_y)):
        for step_x, weight_x in ((0, 1.0 - share_x), (1, share_x)):
            np.add.at(kernel, (row + step_y, column + step_x), length * weight_y * weight_x)
    return kernel


def curvature_at_scale(sdf: np.ndarray, radius: float, skew: np.ndarray, count: int | None) -> np.ndarray:
    """The level set's curvature at scale `radius`, in units of its inverse, positive
    where the cloud is convex: the field's excess over its mean on the circle of that
    radius, four times over the radius, which the field's second order about the
    point gives since the field is a distance (a circle of radius R reads radius / R).
    A bump narrower than the radius reads as the small convex body it is to light that
    diffuses over the radius. Within a radius of the surface the distance transform's
    staircase takes a few hundredths off (a circle of radius 100 reads 0.02 instead of
    0.09 three voxels in at radius 8.5, 0.085 ten voxels in), less the wider the ring.
    The ring is moved by `skew` and read at `count` points."""
    kernel = ring(radius, skew, count)
    return 4.0 * (sdf - fftconvolve(sdf, kernel / kernel.sum(), mode="same")) / radius


def ring_mean(values: np.ndarray, weights: np.ndarray, radius: np.ndarray, floor: float, skew: np.ndarray, count: int | None) -> np.ndarray:
    """Each point's mean of `values`, by `weights`, on the circle of its own `radius`, no
    smaller than `floor`, moved by `skew` and read at `count` points: the means on rings at radii doubling from the
    floor, interpolated in the log of the radius."""
    radius = np.maximum(radius, floor)
    scales = max(int(math.ceil(math.log2(radius.max() / floor))), 1)
    means = []
    for ring_radius in floor * 2.0 ** np.arange(scales + 1):
        kernel = ring(ring_radius, skew, count)
        total = fftconvolve(values * weights, kernel, mode="same")
        weight = fftconvolve(weights, kernel, mode="same")
        # Under half a cell of weight the ring meets nothing: the transform's noise.
        means.append(np.where(weight >= 0.5, total / np.maximum(weight, 0.5), np.nan))
    octave = np.log2(radius / floor)
    below = np.minimum(octave.astype(np.intp), scales - 1)
    share = octave - below
    rows, columns = np.indices(values.shape)
    means = np.stack(means)
    lower, upper = means[below, rows, columns], means[below + 1, rows, columns]
    # A ring that meets nothing takes its neighbour's mean, on a body thinner than it.
    lower, upper = np.where(np.isnan(lower), upper, lower), np.where(np.isnan(upper), lower, upper)
    return np.nan_to_num((1.0 - share) * lower + share * upper, nan=0.0)


def curvature_at_depth(continued: Callable[[int], np.ndarray], sdf: np.ndarray, transport_path: float, skew: np.ndarray, count: int | None) -> np.ndarray:
    """A field's curvature at each point at the scale of the point's own depth, no
    finer than `transport_path`, in inverse transport mean free paths: the ring is the
    largest about the point inside the cloud, the body as the light diffusing from
    the point sees it, so that a point deep in a thick body reads flat where a ring
    of a fixed radius reads the signed distance's kink along the medial axis, 8 / pi
    however thick the body, and a crevice or a pinhole narrower than the point's depth
    is smoothed away. The rings are read on the field `continued(pad)` returns over the
    slice padded by `pad` cells of air each side, so that a wide ring reads the field
    there, not nothing. The rings are moved by `skew` and read at `count` points."""
    radius = np.maximum(np.maximum(sdf, 0.0), transport_path)
    # The widest ring is under twice the widest radius, so it reaches no farther than
    # half that ring's kernel.
    pad = ring(2.0 * radius.max(), skew, count).shape[0] // 2
    field = continued(pad)
    padded = np.pad(radius, pad, mode="edge")
    mean = ring_mean(field, np.ones_like(field), padded, transport_path, skew, count)[pad:-pad, pad:-pad]
    return 4.0 * (field[pad:-pad, pad:-pad] - mean) / radius * transport_path / radius


def core_level(density: np.ndarray, sdf: np.ndarray, fill: float, ramp: float) -> np.ndarray:
    """The level a fill poured from the core stands at: one over the core, the largest
    connected region at the file's fill value, and over everything nearer the core
    than the last `ramp` of the way to the surface, falling to zero over that last
    stretch, so that taking the greater of it and the stored density makes the
    interior solid while the edge keeps its wisps and holes. The way is measured as
    the share of the distance to the core in the distances to the core and to the
    surface together."""
    labels, regions = label(density == fill)
    if regions == 0:
        return np.zeros_like(density)
    core = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    depth = np.maximum(sdf, 0.0)
    to_core = distance_transform_edt(~core)
    with np.errstate(divide="ignore", invalid="ignore"):
        way = np.where(depth > 0.0, to_core / (depth + to_core), 1.0)
    return np.clip((1.0 - way) / ramp, 0.0, 1.0)


@ti.func
def scatter(ux: ti.f32, uy: ti.f32, g: ti.f32):
    # The wrapped Cauchy distribution of mean cosine g, inverted: theta = 2 atan(((1 - g)
    # / (1 + g)) tan(pi u)) for u in (-1/2, 1/2).
    theta = 2.0 * ti.atan2((1.0 - g) * ti.tan(math.pi * (ti.random() - 0.5)), 1.0 + g)
    c, s = ti.cos(theta), ti.sin(theta)
    return ux * c - uy * s, ux * s + uy * c


@ti.kernel
def optical_depth(sigma: ti.types.ndarray(dtype=ti.f32, ndim=2), depth: ti.types.ndarray(dtype=ti.f32, ndim=2), ux: ti.f32, uy: ti.f32):
    """The optical depth from each cell's centre along (ux, uy) out of the slice, by the
    photons' own cell-exact tracking, so that its transmittance is what the beam's tally
    converges to."""
    ny, nx = sigma.shape[0], sigma.shape[1]
    for iy0, ix0 in ti.ndrange(ny, nx):
        ix, iy = ix0, iy0
        step_x = 1 if ux > 0.0 else -1
        step_y = 1 if uy > 0.0 else -1
        delta_x = ti.abs(1.0 / ux) if ux != 0.0 else 1e30
        delta_y = ti.abs(1.0 / uy) if uy != 0.0 else 1e30
        # From the centre, each axis's first face is half a crossing away.
        next_x, next_y = 0.5 * delta_x, 0.5 * delta_y
        t = 0.0
        total = 0.0
        while ix >= 0 and ix < nx and iy >= 0 and iy < ny:
            t_next = ti.min(next_x, next_y)
            total += sigma[iy, ix] * (t_next - t)
            t = t_next
            if next_x < next_y:
                ix += step_x
                next_x += delta_x
            else:
                iy += step_y
                next_y += delta_y
        depth[iy0, ix0] = total


@ti.func
def mip_sample(mips: ti.template(), offset: ti.i32, width: ti.i32, height: ti.i32, x: ti.f32, y: ti.f32) -> ti.f32:
    """One mip's value at (x, y) in its own cells, bilinear, nothing outside it."""
    column, row = ti.floor(x, ti.i32), ti.floor(y, ti.i32)
    share_x, share_y = x - column, y - row
    value = 0.0
    for step_y, step_x in ti.static(ti.ndrange(2, 2)):
        cx, cy = column + step_x, row + step_y
        if 0 <= cx < width and 0 <= cy < height:
            weight = (share_x if step_x == 1 else 1.0 - share_x) * (share_y if step_y == 1 else 1.0 - share_y)
            value += weight * mips[offset + cy * width + cx]
    return value


@ti.kernel
def cone_depth(
    mips: ti.types.ndarray(dtype=ti.f32, ndim=1),
    offsets: ti.types.ndarray(dtype=ti.i32, ndim=1),
    widths: ti.types.ndarray(dtype=ti.i32, ndim=1),
    heights: ti.types.ndarray(dtype=ti.i32, ndim=1),
    levels: ti.i32,
    depth: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ux: ti.f32,
    uy: ti.f32,
    slope: ti.f32,
):
    """The optical depth from each cell's centre along (ux, uy) out of the slice through
    a cone whose width at distance t is 2 t `slope`, no narrower than a cell: each step
    half the width long, read at its middle from the mips at that width, trilinearly,
    so the steps lengthen with the distance and the march takes about (1 / slope) times
    the log of the slice's size of them."""
    ny, nx = depth.shape[0], depth.shape[1]
    for iy0, ix0 in ti.ndrange(ny, nx):
        # The last step ends at the slice's edge: a far step is hundreds of cells long,
        # and dropping or keeping it whole draws a line where its middle leaves.
        exit_x = ((nx - 0.5 - ix0) / ux if ux > 0.0 else (-0.5 - ix0) / ux) if ux != 0.0 else 1e30
        exit_y = ((ny - 0.5 - iy0) / uy if uy > 0.0 else (-0.5 - iy0) / uy) if uy != 0.0 else 1e30
        edge = ti.min(exit_x, exit_y)
        t = 0.0
        total = 0.0
        while t < edge:
            step = ti.min(0.5 * ti.max(1.0, 2.0 * t * slope), edge - t)
            middle = t + 0.5 * step
            x, y = ix0 + middle * ux, iy0 + middle * uy
            level = ti.min(ti.log(ti.max(1.0, 2.0 * middle * slope)) / ti.log(2.0), levels - 1.0)
            lower = ti.min(ti.cast(level, ti.i32), levels - 2)
            share = level - lower
            value = 0.0
            for above in ti.static(range(2)):
                mip = lower + above
                scale = 1.0 / (1 << mip)
                # A mip cell's centre is at the middle of the cells it averages.
                sample = mip_sample(mips, offsets[mip], widths[mip], heights[mip], (x + 0.5) * scale - 0.5, (y + 0.5) * scale - 0.5)
                value += (share if above == 1 else 1.0 - share) * sample
            total += value * step
            t += step
        depth[iy0, ix0] = total


def sun_depth(sigma: np.ndarray, towards: tuple[float, float], half_angle_degrees: float) -> np.ndarray:
    """The optical depth from each cell's centre along `towards` to the slice's edge:
    straight by the photons' own tracking, or with a half-angle through a cone that
    reads the density averaged over its width."""
    sigma = np.ascontiguousarray(sigma, np.float32)
    depth = np.zeros_like(sigma)
    if half_angle_degrees == 0.0:
        optical_depth(sigma, depth, towards[0], towards[1])
    else:
        # Down to a single cell, so that the widest cone reads the slice's mean.
        mips = [sigma]
        while max(mips[-1].shape) > 1:
            mips.append(blocks(mips[-1], 2).astype(np.float32))
        # Two levels at least, so that the trilinear read has an upper one.
        if len(mips) == 1:
            mips.append(mips[0])
        sizes = np.array([m.size for m in mips])
        offsets = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int32)
        widths = np.array([m.shape[1] for m in mips], np.int32)
        heights = np.array([m.shape[0] for m in mips], np.int32)
        flat = np.concatenate([m.ravel() for m in mips])
        cone_depth(flat, offsets, widths, heights, len(mips), depth, towards[0], towards[1], math.tan(math.radians(half_angle_degrees)))
    return depth


@ti.kernel
def trace(
    sigma: ti.types.ndarray(dtype=ti.f32, ndim=2),
    fluence: ti.types.ndarray(dtype=ti.f32, ndim=3),
    flux: ti.types.ndarray(dtype=ti.f32, ndim=4),
    dropped: ti.types.ndarray(dtype=ti.i32, ndim=1),
    photons: ti.i32,
    ux0: ti.f32,
    uy0: ti.f32,
    g: ti.f32,
    weight: ti.f32,
):
    ny, nx = sigma.shape[0], sigma.shape[1]
    cx, cy = 0.5 * nx, 0.5 * ny
    # Across the travel: the slice's extent along it, and a start well outside.
    span = ti.abs(uy0) * cx + ti.abs(ux0) * cy
    radius = ti.sqrt(cx * cx + cy * cy) + 1.0
    for p in range(photons):
        ux, uy = ux0, uy0
        s = (2.0 * ti.random() - 1.0) * span
        x = cx - uy * s - ux * radius
        y = cy + ux * s - uy * radius
        # Into the slice's box.
        t_enter, t_exit = 0.0, 2.0 * radius
        if ux != 0.0:
            t1, t2 = (0.0 - x) / ux, (nx - x) / ux
            t_enter, t_exit = ti.max(t_enter, ti.min(t1, t2)), ti.min(t_exit, ti.max(t1, t2))
        else:
            if x < 0.0 or x >= nx:
                t_enter = t_exit + 1.0
        if uy != 0.0:
            t1, t2 = (0.0 - y) / uy, (ny - y) / uy
            t_enter, t_exit = ti.max(t_enter, ti.min(t1, t2)), ti.min(t_exit, ti.max(t1, t2))
        else:
            if y < 0.0 or y >= ny:
                t_enter = t_exit + 1.0
        alive = t_enter < t_exit
        x += ux * (t_enter + 1e-4)
        y += uy * (t_enter + 1e-4)
        scattered = 0
        order = 0
        steps = 0
        while alive:
            # One free flight: the optical depth to the next collision, consumed cell
            # by cell along the ray, tallied to the band of the scatters so far.
            tau = -ti.log(1.0 - ti.random())
            ix, iy = ti.i32(ti.floor(x)), ti.i32(ti.floor(y))
            step_x = 1 if ux > 0.0 else -1
            step_y = 1 if uy > 0.0 else -1
            delta_x = ti.abs(1.0 / ux) if ux != 0.0 else 1e30
            delta_y = ti.abs(1.0 / uy) if uy != 0.0 else 1e30
            next_x = ((ix + 1 - x) / ux if ux > 0.0 else (ix - x) / ux) if ux != 0.0 else 1e30
            next_y = ((iy + 1 - y) / uy if uy > 0.0 else (iy - y) / uy) if uy != 0.0 else 1e30
            t = 0.0
            collided = False
            while alive and not collided:
                if ix < 0 or ix >= nx or iy < 0 or iy >= ny:
                    alive = False
                else:
                    t_next = ti.min(next_x, next_y)
                    segment = t_next - t
                    extinction = sigma[iy, ix]
                    # A draw of zero gives a zero target, which an empty cell must not meet.
                    if extinction > 0.0 and extinction * segment >= tau:
                        segment = tau / extinction
                        collided = True
                    else:
                        tau -= extinction * segment
                    fluence[iy, ix, order] += weight * segment
                    flux[iy, ix, order, 0] += weight * segment * ux
                    flux[iy, ix, order, 1] += weight * segment * uy
                    t += segment
                    if not collided:
                        if next_x < next_y:
                            ix += step_x
                            next_x += delta_x
                        else:
                            iy += step_y
                            next_y += delta_y
                    steps += 1
                    if steps >= STEPS_MAX:
                        alive = False
                        dropped[0] += 1
            if collided:
                x += ux * t
                y += uy * t
                ux, uy = scatter(ux, uy, g)
                scattered += 1
                # A power of two opens the next band.
                if scattered & (scattered - 1) == 0:
                    order = ti.min(order + 1, ORDERS - 1)


class Scattering:
    """The tallies over one slice under one sun: fluence (up, across, ORDERS) and flux
    (up, across, ORDERS, 2) per band of scattering orders, per unit irradiance, in
    voxels, averaged over every batch of photons traced so far, and the transmittance
    from each cell to the sun."""

    def __init__(self, sigma: np.ndarray, sun_degrees: float, g: float):
        angle = math.radians(sun_degrees)
        self.sigma = np.ascontiguousarray(sigma, np.float32)
        self.direction = (-math.cos(angle), -math.sin(angle))
        self.g = g
        ny, nx = sigma.shape
        self.span = abs(self.direction[1]) * 0.5 * nx + abs(self.direction[0]) * 0.5 * ny
        self.fluence = np.zeros((ny, nx, ORDERS), np.float32)
        self.flux = np.zeros((ny, nx, ORDERS, 2), np.float32)
        self.photons = 0
        self.seconds = 0.0
        self.dropped = 0
        # Towards the sun: against the photons' travel.
        self.towards_sun = (-self.direction[0], -self.direction[1])
        self.transmittance = np.exp(-sun_depth(self.sigma, self.towards_sun, 0.0))

    def accumulate(self, photons: int) -> None:
        """Traces `photons` more and averages them in by count, each batch an unbiased
        tally of the same field."""
        fluence = np.zeros_like(self.fluence)
        flux = np.zeros_like(self.flux)
        dropped = np.zeros(1, np.int32)
        start = time.perf_counter()
        trace(self.sigma, fluence, flux, dropped, photons, self.direction[0], self.direction[1], self.g, 2.0 * self.span / photons)
        ti.sync()
        self.seconds += time.perf_counter() - start
        self.dropped += int(dropped[0])
        # A running mean, in place so that the tallies stay float32 for the kernel.
        self.photons += photons
        share = photons / self.photons
        self.fluence += (fluence - self.fluence) * share
        self.flux += (flux - self.flux) * share

    def orders(self, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
        """The fluence and flux of the bands `first` to `last` together."""
        return self.fluence[..., first : last + 1].sum(-1), self.flux[..., first : last + 1, :].sum(-2)


class Viewer:
    def __init__(self, cloud: dict, extinction: float, cells: int, photons: int, g: float, title: str):
        self.cloud, self.extinction, self.cells, self.photons = cloud, extinction, cells, photons
        self.figure, self.axes = plt.subplots(figsize=(13, 8.5))
        self.figure.subplots_adjust(left=0.2, bottom=0.32, right=0.88, top=0.9)
        self.figure.suptitle(title)
        self.colorbar_axes = self.figure.add_axes([0.9, 0.32, 0.015, 0.58])
        self.density = None
        self.sdf = None
        # Each point's nearest surface point's indices.
        self.nearest = None
        self.scattering = None
        self.traced = None
        self.view = None
        self.selector = None
        self.controls(g)
        self.retrace()

    def controls(self, g: float):
        size = self.cloud["size"]
        self.axis = RadioButtons(self.figure.add_axes([0.02, 0.87, 0.12, 0.07]), AXES, active=2)
        self.layer = RadioButtons(self.figure.add_axes([0.02, 0.51, 0.15, 0.355]), LAYERS)
        self.scale = RadioButtons(self.figure.add_axes([0.02, 0.45, 0.12, 0.055]), ("log2", "linear"))
        self.intensity = RadioButtons(self.figure.add_axes([0.02, 0.39, 0.12, 0.055]), ("fluence", "|flux|"))
        self.fill = RadioButtons(self.figure.add_axes([0.02, 0.33, 0.12, 0.055]), ("as stored", "core to 1"))
        self.figure.text(0.25, 0.255, "bands: " + "  |  ".join(f"{i}: {label}" for i, label in enumerate(ORDER_LABELS)), fontsize=8)
        self.orders = RangeSlider(self.figure.add_axes([0.25, 0.228, 0.6, 0.018]), "order bands", 0, ORDERS - 1, valinit=(0, ORDERS - 1), valstep=1)
        self.offset = Slider(self.figure.add_axes([0.25, 0.204, 0.6, 0.018]), "offset (voxels)", 0, size.max() - 1, valinit=size[2] // 2, valstep=1)
        self.sun = Slider(self.figure.add_axes([0.25, 0.180, 0.6, 0.018]), "sun from +across (deg)", -180.0, 180.0, valinit=60.0)
        self.g = Slider(self.figure.add_axes([0.25, 0.156, 0.6, 0.018]), "phase mean cosine g", 0.0, 0.99, valinit=g)
        # Half: full wherever the core is nearer than the surface.
        self.ramp = Slider(self.figure.add_axes([0.25, 0.132, 0.6, 0.018]), "fill ramp (share of the way)", 0.05, 1.0, valinit=0.5)
        # A shear: one, a ring point one radius across the sun moves one radius towards it.
        self.skew = Slider(self.figure.add_axes([0.25, 0.108, 0.6, 0.018]), "ring skew to sun", -3.0, 3.0, valinit=0.3)
        # Zero is the straight march, the beam's own; the default is picked by eye.
        self.cone = Slider(self.figure.add_axes([0.25, 0.084, 0.6, 0.018]), "sun cone half-angle (deg)", 0.0, 45.0, valinit=13.0)
        # In stops of the rate: zero is the transport optical depth, (1 - g) times the
        # sun's, which still falls far faster than the traced light, flat to about
        # eight transport depths on WDAS; down to 1/256 of it, the default by eye.
        self.attenuation = Slider(self.figure.add_axes([0.25, 0.060, 0.6, 0.018]), "attenuation, log2 x transport", -8.0, 1.0, valinit=-4.5)
        # The transport sun depth past which a point near the surface darkens: the
        # traced light on WDAS is flat to about eight.
        self.far = Slider(self.figure.add_axes([0.25, 0.036, 0.6, 0.018]), "sdf darkening from (log2 transport)", -1.0, 6.0, valinit=3.0)
        # The point's depth, in transport paths, at which it keeps half its light.
        self.near = Slider(self.figure.add_axes([0.25, 0.012, 0.6, 0.018]), "sdf darkening depth (log2 transport)", -3.0, 4.0, valinit=0.0)
        self.run = Button(self.figure.add_axes([0.02, 0.28, 0.12, 0.045]), "trace")
        self.run.on_clicked(lambda _: self.retrace())
        self.ring_points = RadioButtons(self.figure.add_axes([0.9, 0.02, 0.09, 0.2]), RING_POINTS)
        self.curvature_shown = RadioButtons(self.figure.add_axes([0.9, 0.225, 0.09, 0.07]), ("raw", "smoothstep"))
        for control in (self.layer, self.scale, self.intensity, self.ring_points, self.curvature_shown):
            control.on_clicked(lambda _: self.draw())
        for control in (self.orders, self.skew, self.cone, self.attenuation, self.far, self.near):
            control.on_changed(lambda _: self.draw())
        self.figure.canvas.mpl_connect("button_press_event", self.unzoom)
        self.note = self.figure.text(0.01, 0.27, "", fontsize=7, va="top")

    def zoom(self, press, release) -> None:
        """Shows the box dragged on the slice, (x0, x1, y0, y1) in voxels."""
        self.view = (min(press.xdata, release.xdata), max(press.xdata, release.xdata), min(press.ydata, release.ydata), max(press.ydata, release.ydata))
        self.draw()

    def unzoom(self, event) -> None:
        if event.button == 3 and event.inaxes is self.axes and self.view is not None:
            self.view = None
            self.draw()

    def retrace(self):
        axis = self.axis.value_selected
        offset = min(int(self.offset.val), self.cloud["size"][AXES.index(axis)] - 1)
        fill = f"core to 1, ramp {self.ramp.val:.2f}" if self.fill.value_selected == "core to 1" else "as stored"
        settings = (axis, offset, self.sun.val, self.g.val, fill)
        # The same settings traced again add their photons to the tallies so far.
        if settings != self.traced:
            self.density = slice_density(self.cloud, axis, offset)
            self.sdf = signed_distance(self.density)
            # The most frequent density inside is the constant a core is filled with,
            # the WDAS cloud's half its shell's peak.
            values, counts = np.unique(self.density[self.density > 0.0], return_counts=True)
            self.core = float(values[counts.argmax()]) if values.size else 1.0
            if self.fill.value_selected == "core to 1":
                self.density = np.maximum(self.density, core_level(self.density, self.sdf, self.core, self.ramp.val))
            sigma = self.extinction * METRES_PER_UNIT * self.cloud["voxel"] * self.density
            self.scattering = Scattering(sigma, self.sun.val, self.g.val)
            _, self.nearest = distance_transform_edt(self.sdf > 0.0, return_indices=True)
            self.traced = settings
        self.scattering.accumulate(self.photons)
        self.draw()

    def show_light(self, shown: np.ndarray, label: str, extent: tuple) -> None:
        """Draws `shown`, a light quantity or one to set beside it, NaN outside the cloud,
        on the chosen scale, the log one floored at the shown quantity's own peak so that
        a faint band is not lost under the beam's scale."""
        if self.scale.value_selected == "log2":
            peak = np.nanmax(shown) if np.any(shown > 0.0) else 1.0
            shown, label = np.log2(np.maximum(shown, peak * LOG_FLOOR)), f"log2 {label}"
        image = self.axes.imshow(shown.astype(np.float64), origin="lower", extent=extent, cmap="magma", interpolation="nearest")
        self.figure.colorbar(image, cax=self.colorbar_axes, label=label)

    def draw(self):
        layer = self.layer.value_selected
        ny, nx = self.density.shape
        view = (0, nx, 0, ny) if self.view is None else self.view
        # Blocks of voxels so that the view's longer side has at most `cells` of them:
        # zooming in shows finer blocks of the same tallies, down to the voxels.
        factor = max(1, math.ceil(max(view[1] - view[0], view[3] - view[2]) / self.cells))
        sdf = blocks(self.sdf, factor)
        inside = sdf > 0.0
        extent = (0, sdf.shape[1] * factor, 0, sdf.shape[0] * factor)
        self.axes.clear()
        self.colorbar_axes.clear()
        axis, offset, sun, g, fill = self.traced
        arrows, subtitle, what = None, "", layer
        if layer in ("light", "flux vs gradient"):
            first, last = (int(round(v)) for v in self.orders.val)
            phi, f = (blocks(tally, factor) for tally in self.scattering.orders(first, last))
            what = f"orders {ORDER_LOWS[first]} and more" if last == ORDERS - 1 else f"orders {ORDER_LOWS[first]} to {ORDER_LOWS[last + 1] - 1}"
            # The floor is the shown orders' own, so that a faint high order is not lost
            # under the beam's scale.
            floor = np.nanmax(np.where(inside, phi, np.nan)) * LOG_FLOOR if np.any(inside & (phi > 0)) else 1.0
            # The flux over the fluence is a mean cosine, at most one; the tallies'
            # noise takes it past that where the fluence is slight.
            with np.errstate(divide="ignore", invalid="ignore"):
                arrows = np.where(phi[..., None] > floor, f / phi[..., None], np.nan)
            length = np.linalg.norm(arrows, axis=-1, keepdims=True)
            arrows = np.where(length > 1.0, arrows / length, arrows)
            subtitle = "arrows: flux direction (light's travel), fading as flux / fluence falls"
            if layer == "light":
                flux_magnitude = self.intensity.value_selected == "|flux|"
                self.show_light(np.where(inside, np.linalg.norm(f, axis=-1) if flux_magnitude else phi, np.nan), f"{'|flux|' if flux_magnitude else 'fluence'} per unit irradiance", extent)
            else:
                agreement, mean = fick_agreement(phi, f, np.stack(np.gradient(phi)[::-1], -1), inside & (phi > floor))
                image = self.axes.imshow(agreement, origin="lower", extent=extent, cmap="RdBu", norm=TwoSlopeNorm(0.0, -1.0, 1.0), interpolation="nearest")
                self.figure.colorbar(image, cax=self.colorbar_axes, label=FICK_LABEL)
                what = f"flux vs gradient, {what}, fluence-weighted mean cosine {mean:.2f}"
        elif layer == "transmittance to sun":
            shown = np.where(inside, blocks(self.scattering.transmittance, factor), np.nan).astype(np.float64)
            # An absolute quantity, so its range is fixed, one at a lit edge.
            label, low, high = "transmittance to the sun", 0.0, 1.0
            if self.scale.value_selected == "log2":
                shown, label, low, high = np.log2(np.maximum(shown, LOG_FLOOR)), "log2 transmittance to the sun", math.log2(LOG_FLOOR), 0.0
            image = self.axes.imshow(shown, origin="lower", extent=extent, cmap="magma", vmin=low, vmax=high, interpolation="nearest")
            self.figure.colorbar(image, cax=self.colorbar_axes, label=label)
        elif layer == "density":
            image = self.axes.imshow(blocks(self.density, factor), origin="lower", extent=extent, cmap="gray", vmin=0.0, interpolation="nearest")
            self.figure.colorbar(image, cax=self.colorbar_axes, label="density")
        elif layer == "sdf":
            shown, label = sdf, "signed distance (voxels), positive inside"
            if self.scale.value_selected == "log2":
                shown, label = np.sign(sdf) * np.log2(1.0 + np.abs(sdf)), "signed log2(1 + distance in voxels), positive inside"
            limit = max(np.abs(shown).max(), 1.0)
            image = self.axes.imshow(shown, origin="lower", extent=extent, cmap="RdBu", norm=TwoSlopeNorm(0.0, -limit, limit), interpolation="nearest")
            self.figure.colorbar(image, cax=self.colorbar_axes, label=label)
        elif layer == "sdf gradient":
            gradient = np.stack(np.gradient(sdf, factor)[::-1], -1)
            magnitude = np.linalg.norm(gradient, axis=-1)
            image = self.axes.imshow(np.where(inside, magnitude, np.nan), origin="lower", extent=extent, cmap="viridis", vmin=0.0, vmax=1.5, interpolation="nearest")
            self.figure.colorbar(image, cax=self.colorbar_axes, label="|gradient| of the slice's SDF (1 where exact)")
            # Drawn outward, the way of the surface's normal, as the SDF rises inward.
            arrows, subtitle = -gradient, "arrows: outward normal, minus the SDF's gradient"
        else:
            # The transport mean free path at full density, the finest scale the
            # diffuse light sees the surface at, as the bench reads the field. At the
            # point at that scale, the field's kink along the medial axis reads convex
            # however thick the body; at the scale of the point's depth, deep in a
            # thick body reads flat and only a body thinner than a path reads convex.
            # At the nearest surface point, the surface's own curvature, but the
            # nearest-point map hands most of the body to its concave points: inward
            # normals from a bump meet at its medial axis within a radius, those from
            # a crevice or a pinhole diverge and claim a wedge. The sun's optical depth,
            # in lengths of cloud at full density, is a distance to the surface too,
            # taken along the sun alone and weighed by the density, so that a wisp
            # counts by its density, not its extent: its curvature is the cloud's
            # shape as the sun sees it, zero across any flat face of even density
            # whatever its tilt, a bump towards the sun convex and a hollow open to it
            # concave, read along the sun's lines from where the beam enters, and
            # shadowed by any cloud sunwards.
            transport_path = 1.0 / ((1.0 - g) * self.extinction * METRES_PER_UNIT * self.cloud["voxel"])
            towards_sun = np.array(self.scattering.towards_sun)
            across_sun = np.array((-towards_sun[1], towards_sun[0]))
            skew = np.eye(2) + self.skew.val * np.outer(towards_sun, across_sun)
            points = self.ring_points.value_selected
            count = None if points == "dense" else int(points)
            if layer == "sdf curvature at depth":
                curvature = curvature_at_depth(lambda pad: signed_distance(np.pad(self.density, pad)), self.sdf, transport_path, skew, count)
                subtitle = "scale: the point's depth, no finer than a transport mean free path"
            elif layer == "sun-depth curvature at depth":
                per_voxel = self.extinction * METRES_PER_UNIT * self.cloud["voxel"]
                curvature = curvature_at_depth(lambda pad: sun_depth(np.pad(self.scattering.sigma, pad), self.scattering.towards_sun, self.cone.val) / per_voxel, self.sdf, transport_path, skew, count)
                subtitle = f"of the sun's optical depth in lengths at full density through a {self.cone.val:.0f} deg cone; scale: depth, at least a transport path"
            else:
                curvature = curvature_at_scale(self.sdf, transport_path, skew, count)
                subtitle = "scale: a transport mean free path"
                if layer == "sdf curvature at surface":
                    curvature = curvature[self.nearest[0], self.nearest[1]]
            if self.curvature_shown.value_selected == "smoothstep":
                # On the fluence's own scale and colours, to set beside it, attenuated by
                # the sun's depth through the cone, in transport optical depths: the
                # beam's own transmittance takes the whole depth, too harsh for light
                # that has scattered.
                share = np.clip((curvature - SMOOTHSTEP_HALF) / (SMOOTHSTEP_ONE - SMOOTHSTEP_HALF), 0.0, 1.0)
                smoothstep = 0.5 + 0.5 * share * share * (3.0 - 2.0 * share)
                rate = 2.0**self.attenuation.val
                transport_depth = (1.0 - g) * sun_depth(self.scattering.sigma, self.scattering.towards_sun, self.cone.val)
                # Near the surface there is less cloud around to scatter light in, but
                # only where the sun's light has come far: near the lit face the beam
                # feeds the point whatever its depth. The point's depth in transport
                # paths is the share it keeps, half at the near scale, its weight
                # rising with the sun's depth past the far scale.
                near_voxels = 2.0**self.near.val * transport_path
                nearness = np.maximum(self.sdf, 0.0) / (np.maximum(self.sdf, 0.0) + near_voxels)
                far = 1.0 - np.exp(-transport_depth / 2.0**self.far.val)
                light = smoothstep * np.exp(-rate * transport_depth) * (1.0 - far + far * nearness)
                label = f"smoothstep x exp(-{rate:.3f} transport depth) x sdf half at {near_voxels:.0f} vox past {2.0**self.far.val:.0f}"
                self.show_light(np.where(inside, blocks(light, factor), np.nan), label, extent)
            else:
                # A radius of half the transport mean free path saturates.
                image = self.axes.imshow(np.where(inside, blocks(curvature, factor), np.nan), origin="lower", extent=extent, cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -2.0, 2.0), interpolation="nearest")
                self.figure.colorbar(image, cax=self.colorbar_axes, label=f"curvature in inverse transport mean free paths ({transport_path:.1f} voxels at full density); convex positive")
            subtitle = f"{subtitle}; ring skew {self.skew.val:+.2f}, {points} ring points"
        self.axes.contour(sdf, levels=[0.0], colors="white", linewidths=0.6, origin="lower", extent=extent)
        self.axes.set_xlim(view[0], view[1])
        self.axes.set_ylim(view[2], view[3])
        if arrows is not None:
            draw_arrows(self.axes, arrows, inside, max(1, round((view[1] - view[0]) / factor / ARROWS_ACROSS)), factor, layer != "sdf gradient")
        angle = math.radians(sun)
        length = 0.12 * (view[1] - view[0])
        start = (view[1] - 1.5 * length, view[3] - 1.5 * length)
        self.axes.annotate("", xy=(start[0] + length * math.cos(angle), start[1] + length * math.sin(angle)), xytext=start, arrowprops={"arrowstyle": "->", "color": "yellow", "lw": 2})
        self.axes.text(start[0], start[1], "to sun", color="yellow", fontsize=9, ha="center", va="top")
        across, up = PLANE[axis]
        self.axes.set_xlabel(f"{across} (voxels)")
        self.axes.set_ylabel(f"{up} (voxels)")
        self.axes.set_title(f"{what}, slice {axis} = {offset}, sun {sun:.0f} deg, g {g:.3f}, density {fill}\n{subtitle}", fontsize=10)
        s = self.scattering
        self.note.set_text(
            f"{nx} x {ny} voxels, shown\nin blocks of {factor}\n{s.photons} photons in {s.seconds:.1f} s\n{s.dropped} dropped\n\nvoxel optical depth at\ndensity 1: {self.extinction * METRES_PER_UNIT * self.cloud['voxel']:.2f}\ncore fill density {self.core:.2f}"
        )
        # Clearing the axes took the old selector's box with it.
        if self.selector is not None:
            self.selector.disconnect_events()
        self.selector = RectangleSelector(self.axes, self.zoom, useblit=True, button=[1], minspanx=5, minspany=5, spancoords="pixels")
        self.figure.canvas.draw_idle()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cloud", type=Path, help="the volume's .ecld")
    parser.add_argument("--extinction", type=float, required=True, help="per metre at unit density")
    parser.add_argument("--cells", type=int, default=256, help="blocks of voxels shown along the view's longer side")
    parser.add_argument("--photons", type=int, default=1_000_000)
    parser.add_argument("--g", type=float, help="the phase's mean cosine, the cloud phase's by default")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=Path, help="write the first view to this image instead of opening a window")
    args = parser.parse_args()

    ti.init(arch=ti.cuda, random_seed=args.seed)
    cloud = read_cloud(args.cloud)
    g = args.g if args.g is not None else phase_mean_cosine()
    viewer = Viewer(cloud, args.extinction, args.cells, args.photons, g, f"{args.cloud.stem} at {args.extinction} /m, scattering in the slice")
    if args.save:
        viewer.figure.savefig(args.save, dpi=110)
        print(f"-> {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
