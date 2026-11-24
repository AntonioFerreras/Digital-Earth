"""What the sun network's scripts share: the bench's volumes, its sun, the droplets'
phase, and the stencil the networks read (shaders/clouds/mrpnn.slang).

The sun's network comes from four steps: ground_truth.py traces a volume under a sun
and an extinction, features.py reads rays of views all about it as the shader and the
view's march would, train.py fits the network to every such scene by the rays' light,
and export.py writes its weights for the renderer. The sky's network reads the
stencil's density alone: ground_truth.py --sky traces a volume's transfers under every
sky, and sky.py fits it to them on the same rays. The research record is
docs/research/20261022-cloud-bench.md, "The sun's stencil network" and "The sky's
stencil network".

The scripts take a volume at half its file's resolution, the WDAS cloud's half at its
quarter, which fits the GPU beside the desktop's: the light they trace there differs
from the file's resolution's by about 1 %, and the density's means are the same.
"""

import math
import struct

import numpy as np

# The bench's units (src/render/scene.zig), and its extinction per metre at unit density
# by default (`extinction`).
METRES_PER_UNIT = 10.0
EXTINCTION_PER_METRE = 0.1
# The reference's paths end after this many scatters (`bounce_limit`).
BOUNCE_LIMIT = 4096
# The density levels the shader's stencil reads (clouds/mrpnn.slang), their cells 2^level
# half-resolution voxels.
LEVEL_FIRST = 3
LEVEL_LAST = 7
# Of the shader's stencil network, after Hu et al. 2023's MRPNN: at
# each density level a grid of points a cell of that level apart, in a frame whose z is
# the sun's direction and whose x is turned about it by a draw, STENCIL_ACROSS cells
# either way across the sun, STENCIL_AWAY away from it and STENCIL_TOWARDS towards it,
# each read for the cell's optical depth and the sun's optical depth there.
STENCIL_ACROSS = 1
STENCIL_AWAY = 1
STENCIL_TOWARDS = 3
STENCIL_POINTS = (2 * STENCIL_ACROSS + 1) ** 2 * (STENCIL_AWAY + 1 + STENCIL_TOWARDS)
# The directions at which features.py marches each point's transmittance, spread evenly
# over the sphere, so that their mean is the sphere's integral over 4 pi.
TRANSMITTANCE_DIRECTIONS = 64


def stencil_offsets():
    """The stencil's points in cells along the frame's x, y and z, x fastest, then y, then
    z from away from the sun to towards it: (STENCIL_POINTS, 3)."""
    across = np.arange(-STENCIL_ACROSS, STENCIL_ACROSS + 1)
    along = np.arange(-STENCIL_AWAY, STENCIL_TOWARDS + 1)
    z, y, x = np.meshgrid(along, across, across, indexing="ij")
    return np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1).astype(np.float32)


def stencil_frame(sun, turns):
    """Per turn, the stencil frame's x: across the sun, turned about it by that fraction of
    a full turn, as the shader turns it; its y is the sun's direction crossed with it."""
    across, across2 = sun_frame(sun)
    angle = 2.0 * math.pi * turns[:, None]
    return np.cos(angle) * across + np.sin(angle) * across2


def load_cloud(path):
    """The `.ecld` file's density at half its resolution, as means of 2^3 voxels, z
    slowest, with the coarse voxel's edge and the grid's minimum corner."""
    with open(path, "rb") as f:
        header = f.read(64)
    assert header[:8] == b"ECLOUD02", path
    size = struct.unpack("<3I", header[8:20])
    voxel = struct.unpack("<f", header[36:40])[0]
    min_corner = np.array(struct.unpack("<3f", header[40:52]), np.float64)
    nx, ny, nz = size
    fine = np.memmap(path, dtype="<f2", mode="r", offset=64, shape=(nz, ny, nx))
    oz, oy, ox = nz // 2, ny // 2, nx // 2
    density = np.empty((oz, oy, ox), np.float16)
    for z in range(oz):
        slab = fine[2 * z : 2 * z + 2, : 2 * oy, : 2 * ox].astype(np.float32)
        density[z] = slab.reshape(2, oy, 2, ox, 2).mean(axis=(0, 2, 4))
    return density, 2.0 * voxel, min_corner


def sun_direction(cos_zenith, azimuth_degrees):
    """Towards the sun, as src/viewer/Config.zig's `bench_sun` places it."""
    sin_zenith = math.sqrt(max(0.0, 1.0 - cos_zenith * cos_zenith))
    azimuth = math.radians(azimuth_degrees)
    return np.array([sin_zenith * math.sin(azimuth), cos_zenith, sin_zenith * math.cos(azimuth)])


def droplet_fit():
    """The droplets' phase past the first scatter (atmosphere/phase.slang's
    `cloud_phase_fit` at 8 um with the reduced peak), a mixture of a Henyey-Greenstein
    lobe and a Draine lobe: the first's g, the second's g and alpha, and the second's
    weight."""
    d = 8.0
    g_hg = 0.91
    g_draine = math.exp(-2.20679 / (d + 3.91029) - 0.428934)
    alpha = math.exp(3.62489 - 8.29288 / (d + 5.52825))
    w_draine = math.exp(-0.599085 / (d - 0.641583) - 0.665888)
    return g_hg, g_draine, alpha, w_draine


def droplet_mean_cosine():
    """`droplet_fit`'s mean cosine (atmosphere/phase.slang's `cloud_phase_mean_cosine`)."""
    g_hg, g_draine, alpha, w_draine = droplet_fit()
    draine = g_draine * (1 + alpha * (3 + 2 * g_draine**2) / 5) / (1 + alpha * (1 + 2 * g_draine**2) / 3)
    return (1 - w_draine) * g_hg + w_draine * draine


def droplet_phase():
    """`droplet_fit` for sampling: the Henyey-Greenstein lobe's g, the Draine lobe's
    weight, and the Draine lobe's inverse cumulative distribution of the cosine over
    `table` + 1 evenly spaced probabilities."""
    g_hg, g_draine, alpha, w_draine = droplet_fit()
    table = 8192
    mu = np.linspace(-1.0, 1.0, 2_000_001)
    density = (1 + alpha * mu**2) / (1 + g_draine**2 - 2 * g_draine * mu) ** 1.5
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(mu))])
    cdf /= cdf[-1]
    inverse = np.interp(np.linspace(0.0, 1.0, table + 1), cdf, mu).astype(np.float32)
    return g_hg, w_draine, inverse


def sun_frame(sun):
    """Two unit vectors across the sun, as the shader takes them."""
    up = np.array([0.0, 1.0, 0.0]) if abs(sun[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    across = np.cross(sun, up)
    across /= np.linalg.norm(across)
    return across, np.cross(sun, across)


def sphere_directions(count):
    """`count` directions spread evenly over the sphere, evenly in the cosine and by the
    golden angle: (count, 3)."""
    index = np.arange(count) + 0.5
    cos_polar = 1.0 - 2.0 * index / count
    sin_polar = np.sqrt(1.0 - cos_polar**2)
    angle = math.pi * (1.0 + math.sqrt(5.0)) * index
    return np.stack([sin_polar * np.cos(angle), cos_polar, sin_polar * np.sin(angle)], axis=1)


def sh2_basis(x, y, z):
    """The real spherical harmonics to order 2 at the unit direction (x, y, z), as
    shaders/common/spherical_harmonics.slang's `sh_basis` gives them, orthonormal over
    the sphere, at index l (l + 1) + m, without the Condon-Shortley phase; of numbers,
    arrays, tensors or Taichi's expressions alike: a list of 9."""
    k0 = math.sqrt(1 / (4 * math.pi))
    k1 = math.sqrt(3 / (4 * math.pi))
    k2 = math.sqrt(15 / (4 * math.pi))
    k20 = math.sqrt(5 / (16 * math.pi))
    k22 = math.sqrt(15 / (16 * math.pi))
    return [k0 + 0 * x, k1 * y, k1 * z, k1 * x, k2 * x * y, k2 * y * z, k20 * (3 * z * z - 1), k2 * x * z, k22 * (x * x - y * y)]


def trilinear(values, point, cell, min_corner):
    """`values` (cz, cy, cx, ...) on cells of edge `cell` from `min_corner`, at points
    (n, 3) along x, y and z: trilinear between the cells' centres, clamped to the outer
    ones: (n, ...)."""
    cz, cy, cx = values.shape[:3]
    c = (point - min_corner) / cell - 0.5
    low = np.clip(np.floor(c).astype(int), 0, np.array([cx, cy, cz]) - 2)
    f = np.clip(c - low, 0.0, 1.0)
    out = np.zeros((len(point), *values.shape[3:]))
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out += w.reshape(-1, *[1] * (values.ndim - 3)) * values[low[:, 2] + dz, low[:, 1] + dy, low[:, 0] + dx]
    return out
