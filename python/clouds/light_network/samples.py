"""The light network's samples as `earth render --out-samples` writes them
(src/render/CloudBench.zig's `saveSamples`, shaders/modes/cloud_network.slang): points of
a frame's clouds drawn as the sphere light's march weighs its light, what a network
might read of the cloud about each, and the light there by paths traced from it."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common

# shaders/modes/cloud_network.slang's layout of a sample and of its tally.
DIRECTIONS = 26
SUN_DIRECTIONS = 14
RADII = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
HEAD = 16
DEPTHS = slice(HEAD, HEAD + DIRECTIONS * (len(RADII) + 1))
TAPS = slice(DEPTHS.stop, DEPTHS.stop + DIRECTIONS * len(RADII))
SUN_TAPS = slice(TAPS.stop, TAPS.stop + SUN_DIRECTIONS * len(RADII))
SPHERES = slice(SUN_TAPS.stop, SUN_TAPS.stop + 18)
# The network's inputs as the bricks' nodes take them from the ways (clouds/light_network.slang's `network_reads`), and
# as walks from the point give them.
# A point's own reads come first, then per direction the depth along it and the sun's light from it.
NETWORK_OWN = 7
NETWORK_INPUTS = NETWORK_OWN + 2 * DIRECTIONS
INPUTS = slice(SPHERES.stop, SPHERES.stop + NETWORK_INPUTS)
WALKED = slice(INPUTS.stop, INPUTS.stop + NETWORK_INPUTS)
# The view the point was drawn along, then per stencil level and direction (`stencil_directions`) the mean density and
# the mean density times the transmittance towards the sun through the rescaled medium over a box about the tap.
VIEW = slice(WALKED.stop, WALKED.stop + 3)
STENCIL_LEVELS = 10
STENCIL_NEAREST = 0.5
STENCIL_DIRECTIONS = 14
STENCIL = slice(VIEW.stop, VIEW.stop + 2 * STENCIL_LEVELS * STENCIL_DIRECTIONS)
# The same as the view network reads them in the bench: from the density pyramid.
PYRAMID = slice(STENCIL.stop, STENCIL.stop + 2 * STENCIL_LEVELS * STENCIL_DIRECTIONS)
# MRPNN's stencil about the point (mrpnn.py, shaders/clouds/mrpnn.slang): the turn of its frame about the view and the
# voxel its offsets are in, then per tap the density's mip and the sun's scaled transmittance.
MRPNN_TAPS = 192
MRPNN = slice(PYRAMID.stop, PYRAMID.stop + 4 + 2 * MRPNN_TAPS)
# The optical depth on along the view past the point, walked as deep as the view's march follows the cloud behind it.
ONWARD = slice(MRPNN.stop, MRPNN.stop + 1)
SH_COUNT = 16
TALLY_SKY = slice(2, 5)
TALLY_UNSCATTERED = 6
TALLY_HARMONICS = slice(7, 7 + SH_COUNT)
# The sky's parts: bands of the direction's height by their tops, each in quarters about the vertical from under the sun.
SKY_BAND_TOP = (-0.25, 0.0, 0.1, 0.3, 0.6, 1.0)
SKY_QUARTERS = 4
TALLY_PARTS = slice(TALLY_HARMONICS.stop, TALLY_HARMONICS.stop + len(SKY_BAND_TOP) * SKY_QUARTERS)
# The view's sun past the point's single scatter, its square, the view's sky, and per node of the sky what a unit
# radiance there gives the view (clouds/bench_frame.slang's `sky_node_weights`).
TALLY_VIEW = TALLY_PARTS.stop
SKY_NODES = 42
TALLY_VIEW_NODES = slice(TALLY_VIEW + 5, TALLY_VIEW + 5 + SKY_NODES)
# clouds/bench_frame.slang's BENCH_SKY_SIZE.
SKY_SIZE = (256, 128)


def sky_parts(table, sun):
    """The mean radiance of each of the sky's parts, from the bench's table by direction, (height, width, 3), under a
    sun towards `sun`: (parts, 3). The table's texels crowd the horizon (clouds/bench_frame.slang's `sky_direction`), so
    each weighs the solid angle it spans."""
    height, width = table.shape[:2]
    v = (np.arange(height) + 0.5) / height
    signed = 2.0 * v - 1.0
    elevation = np.sign(signed) * signed**2 * 0.5 * math.pi
    azimuth = ((np.arange(width) + 0.5) / width - 0.5) * 2.0 * math.pi
    weight = np.cos(elevation) * np.abs(signed)
    under = np.array([sun[0], sun[2]]) / max(math.hypot(sun[0], sun[2]), 1e-9)
    # The read frame's z is its x crossed with up.
    turn = np.arctan2(-np.cos(azimuth) * under[1] + np.sin(azimuth) * under[0], np.cos(azimuth) * under[0] + np.sin(azimuth) * under[1]) / (2.0 * math.pi)
    quarter = np.floor((turn + 1.125) * SKY_QUARTERS).astype(int) % SKY_QUARTERS
    band = np.searchsorted(np.array(SKY_BAND_TOP[:-1]), np.sin(elevation), side="right")
    parts = np.zeros((len(SKY_BAND_TOP) * SKY_QUARTERS, 3))
    for b in range(len(SKY_BAND_TOP)):
        for q in range(SKY_QUARTERS):
            w = weight[band == b][:, None] * (quarter == q)[None, :]
            parts[b * SKY_QUARTERS + q] = (table[band == b] * w[..., None]).sum((0, 1)) / max(w.sum(), 1e-12)
    return parts


def directions():
    """The read frame's directions, the bench's axes and diagonals, in the shader's order: (DIRECTIONS, 3), and which
    of them the sun's taps follow."""
    offsets = direction_cells()
    length = (offsets**2).sum(1)
    return offsets / np.sqrt(length)[:, None], length != 2


def stencil_directions():
    """The stencil's directions in its frame, whose y is the sun and x the view's part across it: the axes, then the
    cube's diagonals, in the shader's order: (STENCIL_DIRECTIONS, 3)."""
    axes = np.array([np.eye(3)[i // 2] * (1.0 if i % 2 == 0 else -1.0) for i in range(6)])
    corners = np.array([[-1.0 if (c >> b) & 1 else 1.0 for b in range(3)] for c in range(8)]) / math.sqrt(3.0)
    return np.concatenate([axes, corners])


def direction_cells():
    """Each direction's neighbour of a cube's middle cell, as steps along x, y and z: (DIRECTIONS, 3) of -1, 0 or 1."""
    return np.array([[c % 3 - 1, c // 3 % 3 - 1, c // 9 - 1] for c in range(27) if c != 13], np.float64)


def symmetries():
    """The turns and mirrorings of the frame about the vertical that take its directions to one another, eight of them:
    per symmetry the directions' permutation, so that a read along direction d becomes that along `permutation[d]`, and
    the 2 x 2 matrix that takes x and z along."""
    cells = direction_cells()
    index = {tuple(c): i for i, c in enumerate(cells.astype(int))}
    out = []
    for turn in range(4):
        for mirror in (1, -1):
            angle = turn * math.pi / 2
            matrix = np.array([[round(math.cos(angle)), -round(math.sin(angle))], [round(math.sin(angle)), round(math.cos(angle))]], np.float64) @ np.diag([1.0, mirror])
            moved = cells.copy()
            moved[:, [0, 2]] = cells[:, [0, 2]] @ matrix.T
            out.append((np.array([index[tuple(m)] for m in moved.astype(int)]), matrix))
    return out


class Samples:
    """A file's samples that found cloud. `sun` is the sun's fluence past the beam through the rescaled medium, per
    unit irradiance, which the sphere light's march adds that beam to; `sky` the sky's fluence in each colour, and
    `transfer` the same per harmonic of any sky's radiance. Files of format 2 also hold the sky's nodes' radiances and
    the view's light per unit radiance at each."""

    def __init__(self, path):
        raw = np.fromfile(path, np.uint8)
        magic = raw[:8].tobytes()
        assert magic in (b"ELNS0001", b"ELNS0002"), path
        texels = 1 + SH_COUNT + (SKY_NODES if magic == b"ELNS0002" else 0)
        count, sample_values, tally_values, paths = np.frombuffer(raw[8:24], "<u4")
        vectors = np.frombuffer(raw[24:88], "<f4").reshape(4, 4)
        light = np.frombuffer(raw[88 : 88 + texels * 16], "<f4").reshape(texels, 4)
        start = 88 + texels * 16
        table = np.frombuffer(raw[start : start + SKY_SIZE[0] * SKY_SIZE[1] * 8], "<f2").reshape(SKY_SIZE[1], SKY_SIZE[0], 4)[..., :3].astype(np.float64)
        body = np.frombuffer(raw[start + SKY_SIZE[0] * SKY_SIZE[1] * 8 :], "<f4")
        samples = body[: count * sample_values].reshape(count, sample_values)
        tally = body[count * sample_values :].reshape(count, tally_values).astype(np.float64)
        kept = samples[:, 15] > 0
        self.values = samples[kept]
        tally = tally[kept] / paths
        self.paths = int(paths)
        self.sun_direction = vectors[0, :3].astype(np.float64)
        self.extinction_per_metre = float(vectors[1, 0])
        self.metres_per_unit = float(vectors[2, 3])
        self.irradiance = light[0, :3].astype(np.float64)
        self.sky_harmonics = light[1 : 1 + SH_COUNT, :3].astype(np.float64)
        self.sky_nodes = light[1 + SH_COUNT :, :3].astype(np.float64) if texels > 1 + SH_COUNT else None
        self.sky_parts = sky_parts(table, self.sun_direction)
        self.share = 1.0 - common.droplet_mean_cosine()
        self.position = self.values[:, :3]
        self.cascade = self.values[:, 3].astype(int)
        self.density = self.values[:, 4]
        self.node = self.values[:, 5] > 0
        self.towards = self.values[:, 6].astype(np.float64)
        self.past = self.values[:, 7].astype(np.float64)
        self.sphere_light = self.values[:, 8:12].astype(np.float64)
        self.voxel = self.values[:, 13]
        self.transport = float(self.values[0, 14]) if len(self.values) else 0.0
        scattered = 4.0 * math.pi * tally[:, 0]
        self.sun_noise = 4.0 * math.pi * np.sqrt(np.maximum(tally[:, 1] - tally[:, 0] ** 2, 0.0) / paths)
        self.sun = scattered + np.exp(-self.towards) - np.exp(-self.share * self.towards)
        self.sky = 4.0 * math.pi * tally[:, TALLY_SKY]
        self.unscattered = tally[:, TALLY_UNSCATTERED]
        self.transfer = 4.0 * math.pi * tally[:, TALLY_HARMONICS]
        # Per part of the sky, the fluence a unit radiance there gives.
        self.parts = 4.0 * math.pi * tally[:, TALLY_PARTS]
        # Older samples carry no view.
        viewed = tally.shape[1] > TALLY_VIEW
        self.view = self.values[:, VIEW].astype(np.float64) if viewed else None
        self.view_sun = tally[:, TALLY_VIEW] if viewed else None
        self.view_sun_noise = np.sqrt(np.maximum(tally[:, TALLY_VIEW + 1] - tally[:, TALLY_VIEW] ** 2, 0.0) / paths) if viewed else None
        self.view_sky = tally[:, TALLY_VIEW + 2 : TALLY_VIEW + 5] if viewed else None
        self.view_transfer = tally[:, TALLY_VIEW_NODES] if self.sky_nodes is not None else None


if __name__ == "__main__":
    for path in sys.argv[1:]:
        s = Samples(path)
        n = len(s.values)
        print(f"{path}: {n} samples, {s.paths} paths each, extinction {s.extinction_per_metre} /m, sun {s.sun_direction.round(3)}, irradiance {s.irradiance.round(2)}")
        print(f"  cascades: {np.bincount(s.cascade)}; nodes {s.node.mean():.2f}; density 0 at {np.mean(s.density == 0):.3f}; towards median {np.median(s.towards):.2f}")
        total = s.sun + np.exp(-s.share * s.towards)
        own = s.sphere_light[:, 0] + np.exp(-s.share * s.towards)
        print(f"  sun, fluence with the rescaled beam: traced mean {total.mean():.3f}, sphere light {own.mean():.3f}; noise {np.median(s.sun_noise / np.maximum(total, 1e-6)):.3f} of it at the median")
        print(f"    sphere light |log2 ratio| mean {np.abs(np.log2(np.maximum(own, 1e-6) / np.maximum(total, 1e-6))).mean():.3f}, signed {np.log2(np.maximum(own, 1e-6) / np.maximum(total, 1e-6)).mean():+.3f}; relative abs {np.abs(own - total).sum() / total.sum():.3f}")
        print(f"  sky: traced mean {s.sky.mean(0).round(3)}, sphere light {s.sphere_light[:, 1:].mean(0).round(3)}, by harmonics {(s.transfer @ s.sky_harmonics).mean(0).round(3)}")
        sky, own = s.sky @ [0.2126, 0.7152, 0.0722], s.sphere_light[:, 1:] @ [0.2126, 0.7152, 0.0722]
        by = (s.transfer @ s.sky_harmonics) @ [0.2126, 0.7152, 0.0722]
        parts = (s.parts @ s.sky_parts) @ [0.2126, 0.7152, 0.0722]
        print(f"    by the sky's parts: mean {(s.parts @ s.sky_parts).mean(0).round(3)}, relative abs {np.abs(parts - sky).sum() / sky.sum():.3f}")
        if s.view_transfer is not None:
            view, nodes = s.view_sky @ [0.2126, 0.7152, 0.0722], (s.view_transfer @ s.sky_nodes) @ [0.2126, 0.7152, 0.0722]
            print(f"    the view's sky by the sky's nodes: relative abs {np.abs(nodes - view).sum() / view.sum():.3f}, log2 {np.log2(nodes.sum() / view.sum()):+.3f}")
        print(f"    sphere light relative abs {np.abs(own - sky).sum() / sky.sum():.3f}; harmonics to order 3 {np.abs(by - sky).sum() / sky.sum():.3f}, to order 2 {np.abs((s.transfer[:, :9] @ s.sky_harmonics[:9]) @ [0.2126, 0.7152, 0.0722] - sky).sum() / sky.sum():.3f}; unscattered share {s.unscattered.mean():.3f}")
