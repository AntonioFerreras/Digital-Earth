"""What the sphere-graph scripts share: the bench's units, its sun and the droplets'
phase."""

import math

import numpy as np

# The bench's units (src/render/scene.zig).
METRES_PER_UNIT = 10.0
# The reference's paths end after this many scatters (`bounce_limit`).
BOUNCE_LIMIT = 4096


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
    """Two unit vectors across the sun and each other."""
    up = np.array([0.0, 1.0, 0.0]) if abs(sun[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    across = np.cross(sun, up)
    across /= np.linalg.norm(across)
    return across, np.cross(sun, across)
