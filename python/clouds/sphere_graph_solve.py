"""The sphere light's cells and solve in NumPy, and a check of the cloud bench's cells
against them.

`build` measures the cells of a set of spheres as shaders/modes/cloud_cells.slang
does, in float64 and with its point sets: a cell a sphere, its field for the sun of
the second order about the sphere's centre, its equations the diffusion's weak form
tested by each of the field's ten monomials (shaders/clouds/sphere_graph.slang).
`sweep` and `solve` iterate the sun's right-hand side by block-Jacobi sweeps, and
`evaluate` reads the fluence at points. sphere_graph_table.py fits the sun's
correction against them.

With a `limit` `build` cuts a sphere whose cell is thicker than it into cells about
sites inside the sphere, each with a field of its own, as the shaders do where the
config's sphere_light_cells is cut. A cut cloud is solved in two stages: its spheres
whole, then `spread` over the cells and the cut ones `swept` plainly on from there.

Run as a script it reads what `earth render --out-graph` dumped of a frame's cells
(src/render/clouds/SphereGraph.zig's `save`), rebuilds them from the dump's spheres
alone, and prints how far the dump lies from the rebuild, part by part, then how far
the two's converged solves lie apart. The rebuild walks the sun's light through the
smooth spheres, the frame through its voxels, so render with the billows off to
compare the deposits closely.

Run: pixi run -e py python python/clouds/sphere_graph_solve.py cells.graph \\
         --cos-zenith 0.766083 --azimuth 64.9907 --extinction 0.1
"""

import argparse
import math
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import common

# shaders/modes/cloud_cells.slang's.
MEASURE_POINTS = 128
SURFACE_POINTS = 48
FAN_RAYS = 4
FAN_SET = 16
RAY_STRETCHES = 4
# A cut sphere's counts: the points that measure it, a site; its lines towards the sun, its surface's
# points and the samples of a face it has a side of, each times its sites' count to the two thirds; and the samples
# of a face between two of its cells, which lie on a disc about the point midway between the two sites, its radius
# this many times their distance.
CUT_MEASURE_POINTS = 64
CUT_SUN_LINES = 16
CUT_SURFACE_POINTS = 48
FACE_SAMPLES = 7
CUT_FACES_MAX, CUT_FACE_VALUES = 32, 4
SPLIT_SAMPLES = 31
SPLIT_RADIUS = 1.0
# shaders/modes/cloud_cells.slang's: by what share of the squared distance a third site is farther from a sample of a
# face between two.
SPLIT_TIE = 1e-5
SUN_LINES = 64
GAUSS_NODES = 4
JUMP_WEIGHT = 2.0
FAN_OFFSET = 1e-4
R1_STEP = 0.7548776662466927
CELL_POINTS_MIN = 10
BASIS = 10
GOLDEN_ANGLE = np.pi * (3.0 - np.sqrt(5.0))
# What clouds/sphere_light.slang's read snapped a point to, in its sphere's radii.
SNAP_RADIUS = 0.995
# In transport mean free paths: the depth below a free surface past which the diffusion's field holds, the transport
# mean free path being the length the diffusion resolves no finer than.
SURFACE_LAYER = 1.0
# shaders/clouds/sphere_graph.slang's layout of a dump.
RANGE_VALUES, NEIGHBOUR_VALUES, CELL_VALUES, EXCHANGES_MAX, EXCHANGE_VALUES, UNKNOWNS = 5, 3, 40, 32, 12, 7
RANGE_CUT_FIRST, RANGE_CUT_COUNT = 3, 4
CELL_SOLVE, CELL_EXPOSED = 1, 39
# The sun's numbers of a cell's rows that are its field's coefficients, in the
# monomials' order: the leaving light's row lies between.
COEFFICIENT_ROWS = (0, 1, 2, 3, 5, 6, 7, 8, 9, 10)
# Where a row of the sun's equations holds each of them, an element of its three float4s each.
ROW_PLACES = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10)


def fibonacci(count: int) -> np.ndarray:
    i = np.arange(count) + 0.5
    z = 1.0 - 2.0 * i / count
    ring = np.sqrt(1.0 - z * z)
    return np.stack([ring * np.cos(i * GOLDEN_ANGLE), ring * np.sin(i * GOLDEN_ANGLE), z], 1)


def local_to_world(local: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """common/geometry.slang's frame about `normal`, for (m, 3) locals."""
    h = np.array([1.0, 0.0, 0.0]) if abs(normal[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
    bitangent = np.cross(normal, h)
    bitangent /= np.linalg.norm(bitangent)
    tangent = np.cross(normal, bitangent)
    return local[:, :1] * tangent + local[:, 1:2] * bitangent + local[:, 2:] * normal


def power(points: np.ndarray, spheres: np.ndarray) -> np.ndarray:
    return ((points[:, None, :] - spheres[None, :, :3]) ** 2).sum(-1) - spheres[None, :, 3] ** 2


def union_chord(points: np.ndarray, spheres: np.ndarray, direction: np.ndarray) -> np.ndarray:
    pc = points[:, None, :] - spheres[None, :, :3]
    b = pc @ direction
    disc = b * b - ((pc**2).sum(-1) - spheres[None, :, 3] ** 2)
    hit = disc > 0
    root = np.sqrt(np.where(hit, disc, 0.0))
    t0 = np.where(hit, np.maximum(-b - root, 0.0), 1e30)
    t1 = np.where(hit, np.maximum(-b + root, 0.0), 1e30)
    order = np.argsort(t0, axis=1)
    t0 = np.take_along_axis(t0, order, 1)
    t1 = np.take_along_axis(t1, order, 1)
    reach = np.maximum.accumulate(t1, axis=1)
    reach = np.concatenate([np.zeros((len(points), 1)), reach[:, :-1]], axis=1)
    return np.maximum(0.0, t1 - np.maximum(t0, reach)).sum(1)


def pattern(count: int) -> np.ndarray:
    """The sites of a sphere of 7, 15 or 27 cells, in its radii from its centre."""
    axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    corners = np.array([[1.0 if bits & 1 else -1.0, 1.0 if bits & 2 else -1.0, 1.0 if bits & 4 else -1.0] for bits in range(8)]) / np.sqrt(3.0)
    shells = {7: [0.84 * axes], 15: [0.8 * axes, 0.8 * corners], 27: [0.45 * axes, 0.45 * corners, 0.85 * fibonacci(12)]}[count]
    return np.concatenate([np.zeros((1, 3))] + shells)


def sites_of(radius: float, transport: float, limit: float) -> np.ndarray:
    """A sphere's sites as offsets from its centre: the fewest of `pattern`'s counts that leave a cell, taken as a
    ball of the sphere's volume over the count, no more than `limit` transport mean free paths in radius, and the
    most of them where none does."""
    need = (transport * radius / limit) ** 3
    return np.zeros((1, 3)) if need <= 1.0 else radius * pattern(min((k for k in (7, 15, 27) if k >= need), default=27))

def ball(count: int) -> np.ndarray:
    return np.cbrt((0.5 + np.arange(count) * R1_STEP) % 1.0)[:, None] * fibonacci(count)


def disc(count: int) -> np.ndarray:
    k = np.arange(count)
    return np.sqrt((k + 0.5) / count)[:, None] * np.stack([np.cos(k * GOLDEN_ANGLE), np.sin(k * GOLDEN_ANGLE), np.zeros(count)], 1)


def basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A cell's monomials to the second order at the offsets `d` (p, 3) from its site, (p, BASIS), and their gradients,
    (p, BASIS, 3): in the order of the shaders' unknowns."""
    x, y, z = d.T
    one, zero = np.ones(len(d)), np.zeros(len(d))
    gradients = ((zero, zero, zero), (one, zero, zero), (zero, one, zero), (zero, zero, one), (2 * x, zero, zero), (zero, 2 * y, zero), (zero, zero, 2 * z),
                 (y, x, zero), (zero, z, y), (z, zero, x))
    return np.stack([one, x, y, z, x * x, y * y, z * z, x * y, y * z, z * x], 1), np.stack([np.stack(g, 1) for g in gradients], 1)


def walk(entry: np.ndarray, leave: np.ndarray, slope: np.ndarray, offset: np.ndarray, transport: float, through: bool) -> list[tuple[int, float, float]]:
    """shaders/modes/cloud_cells.slang's walk of a fan's ray: the stretches of a ray through the spheres it crosses,
    between `entry` and `leave` along it, whose power distance at t is t * t + slope * t + offset. Per stretch, the
    sphere's index among them, where along the ray its light is taken from, and its share of the ray's light: with
    `through` what a medium of the transport extinction emits along it, taken from the mean place of that towards the
    ray's start, the rest passing on, but for the last of RAY_STRETCHES, which takes all that is left; without, all of
    it at its start, as a wall."""
    stretches = []
    t, passed, owner = 0.0, 1.0, None
    while True:
        if owner is None:
            ahead = np.nonzero(entry >= t)[0]
            if not len(ahead):
                return stretches
            owner = ahead[entry[ahead].argmin()]
            t = entry[owner]
        end, taker = leave[owner], None
        lower = np.nonzero(slope < slope[owner])[0]
        crossing = (offset[lower] - offset[owner]) / (slope[owner] - slope[lower])
        within = (crossing > t) & (crossing < end)
        if within.any():
            first = crossing[within].argmin()
            end, taker = crossing[within][first], lower[within][first]
        kept = math.exp(-transport * (end - t)) if through and len(stretches) + 1 < RAY_STRETCHES else 0.0
        depth = transport * (end - t)
        at = t if not through else t + (0.5 * (end - t) if depth < 1e-6 else (1.0 - depth * math.exp(-depth) / -math.expm1(-depth)) / transport)
        stretches.append((owner, at, passed * (1.0 - kept)))
        passed *= kept
        if not passed > 0.0:
            return stretches
        if taker is None:
            distance = slope * end + offset
            inside = np.nonzero((entry < end) & (end < leave) & (distance < distance[owner]))[0]
            taker = inside[distance[inside].argmin()] if len(inside) else None
        t, owner = end, taker

def face_samples(spheres: np.ndarray, i: int, j: int) -> tuple[np.ndarray, np.ndarray, float]:
    """The samples of the disc where the surfaces of spheres i and j meet, laid out about the normal out of the first of
    the two; the normal out of i; and the area a sample stands for."""
    c, r = spheres[:, :3], spheres[:, 3]
    between = c[j] - c[i]
    d = np.linalg.norm(between)
    normal = between / d
    plane = (d * d + r[i] ** 2 - r[j] ** 2) / (2.0 * d)
    radius = np.sqrt(max(r[i] ** 2 - plane * plane, 0.0))
    points = c[i] + plane * normal + local_to_world(radius * disc(FACE_SAMPLES), normal if i < j else -normal)
    return points, normal, np.pi * radius * radius / FACE_SAMPLES


def build(spheres: np.ndarray, transport: float, sun: np.ndarray, through: bool = True, reach: float = np.inf, limit: float = np.inf,
          one_ray: np.ndarray | None = None, depth_max: float = np.inf) -> dict:
    """The cells of `spheres` as shaders/modes/cloud_cells.slang measures them, and the sun's deposit in each. A ray
    from a cell's exposed point is followed as far as `reach`; a whole sphere that `one_ray` marks, one the shaders
    cut, takes one ray of each point's fan, for all of it. A sphere whose cell would be more than `limit` transport
    mean free paths in radius is cut into cells about `sites_of`'s sites: cell `first[i] + a` is sphere i's a-th, and
    with no limit cell i is sphere i's. A node of the sun's deposit deeper than `depth_max` in cloud gets none, as the
    shaders' walk stops there."""
    n = len(spheres)
    c, r = spheres[:, :3], spheres[:, 3]
    apart = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
    overlaps = (apart < r[:, None] + r[None, :]) & ~np.eye(n, dtype=bool)
    neighbours = [np.nonzero(overlaps[i])[0] for i in range(n)]
    owned_by = lambda points, i: (lambda pw: (pw >= pw[:, i : i + 1]).all(1))(power(points, spheres))

    # A cut sphere keeps the sites its own part of the cloud holds, and is left whole where they are fewer than two.
    offsets = []
    for i in range(n):
        own = sites_of(r[i], transport, limit)
        if len(own) > 1:
            own = own[owned_by(c[i] + own, i)]
        offsets.append(own if len(own) > 1 else np.zeros((1, 3)))
    each = np.array([len(own) for own in offsets])
    first = np.concatenate([[0], np.cumsum(each)[:-1]])
    m = int(each.sum())
    sites = np.concatenate([c[i] + offsets[i] for i in range(n)])
    sphere_of = np.repeat(np.arange(n), each)
    spread = np.ceil(each ** (2.0 / 3.0)).astype(int)

    def cell_at(points, i, among=None):
        """The cell of sphere i whose site is nearest each point, of those `among` allows."""
        distance = np.linalg.norm(points[:, None, :] - sites[first[i] : first[i] + each[i]][None, :, :], axis=2)
        if among is not None:
            distance = np.where(among[None, first[i] : first[i] + each[i]], distance, np.inf)
        return first[i] + distance.argmin(1)

    diffusion = 1.0 / (3.0 * transport)
    volume = np.zeros(m)
    block, deposit = np.zeros((m, BASIS, BASIS)), np.zeros((m, BASIS))
    for i in range(n):
        count = MEASURE_POINTS if each[i] == 1 else CUT_MEASURE_POINTS * each[i]
        points = c[i] + r[i] * ball(count)
        points = points[owned_by(points, i)]
        cells = cell_at(points, i)
        weight = 4.0 / 3.0 * np.pi * r[i] ** 3 / count
        for cell in range(first[i], first[i] + each[i]):
            mine = points[cells == cell]
            if len(mine) >= CELL_POINTS_MIN:
                volume[cell] = weight * len(mine)
                gradients = basis(mine - sites[cell])[1]
                block[cell] = diffusion * weight * np.einsum("pjx,pkx->jk", gradients, gradients)
    valid = volume > 0
    holds = np.array([valid[first[i] : first[i] + each[i]].any() for i in range(n)])
    # A cut sphere's volume as its one cell's is measured.
    whole = np.array([volume[first[i]] if each[i] == 1 else 4.0 / 3.0 * np.pi * r[i] ** 3 / MEASURE_POINTS * owned_by(c[i] + r[i] * ball(MEASURE_POINTS), i).sum() for i in range(n)])

    # The sun's deposit, along lines towards the sun: a line's part in the sphere's own cloud is cut again where the
    # nearest site changes, the squared distance to a site being the line's own square plus a line in t.
    gauss_x, gauss_w = np.polynomial.legendre.leggauss(GAUSS_NODES)
    for i in np.nonzero(holds)[0]:
        lines = SUN_LINES if each[i] == 1 else CUT_SUN_LINES * spread[i]
        across = r[i] * local_to_world(disc(lines), sun)
        half = np.sqrt(np.maximum(r[i] ** 2 - (across**2).sum(1), 0.0))
        low, high = -half.copy(), half.copy()
        for j in neighbours[i]:
            to = c[i] + across - c[j]
            at_zero = (to**2).sum(1) - r[j] ** 2 - ((across**2).sum(1) - r[i] ** 2)
            slope = 2.0 * sun @ (c[i] - c[j])
            if slope > 0.0:
                low = np.maximum(low, -at_zero / slope)
            elif slope < 0.0:
                high = np.minimum(high, -at_zero / slope)
            else:
                high = np.where(at_zero < 0.0, low, high)
        past = union_chord(c[i] + across + half[:, None] * sun, spheres, sun)
        own = offsets[i]
        k = each[i]
        slopes = -2.0 * own @ sun
        share = np.pi * r[i] ** 2 / lines
        chunk = max(1, int(4e6 // (k * k)))
        for start in range(0, lines, chunk):
            rows = slice(start, start + chunk)
            lo = np.repeat(low[rows, None], k, 1)
            hi = np.repeat(high[rows, None], k, 1)
            if k > 1:
                level = ((across[rows, None, :] - own[None, :, :]) ** 2).sum(2)
                steeper = slopes[:, None] - slopes[None, :]
                higher = level[:, :, None] - level[:, None, :]
                with np.errstate(divide="ignore", invalid="ignore"):
                    cross = -higher / steeper[None, :, :]
                hi = np.minimum(hi, np.where(steeper[None] > 0.0, cross, np.inf).min(2))
                lo = np.maximum(lo, np.where(steeper[None] < 0.0, cross, -np.inf).max(2))
                same = (steeper[None] == 0.0) & (higher > 0.0)
                hi = np.where(same.any(2), lo, hi)
            line, site = np.nonzero(hi > lo)
            if not len(line):
                continue
            a, b = lo[line, site], hi[line, site]
            taken = -np.expm1(-transport * (b - a))
            depth = -np.log1p(-0.5 * taken[:, None] * (1.0 + gauss_x[None, :]))
            t = b[:, None] - depth / transport
            at = line + start
            ahead = transport * (past[at, None] + half[at, None] - t)
            rate = np.where(ahead <= depth_max, share * 0.5 * taken[:, None] * gauss_w[None, :] * np.exp(depth - ahead), 0.0)
            points = across[at][:, None, :] + t[:, :, None] * sun[None, None, :] - own[site][:, None, :]
            values = basis(points.reshape(-1, 3))[0].reshape(len(line), GAUSS_NODES, BASIS)
            np.add.at(deposit, first[i] + site, (rate[:, :, None] * values).sum(1))
    deposit[~valid] = 0.0

    faces = [[] for _ in range(m)]

    def face(a, b, points, weight, normal, kept=None):
        """What the face between cells a and b, sampled at `points` of area `weight` each with `normal` out of a,
        gives a's equations; `kept` is which of the face's disc's samples the points are, a flag a sample for a pair
        of whole cells and the samples' numbers for a cut cell's."""
        jump = JUMP_WEIGHT * weight * len(points) / min(volume[a], volume[b])
        values, gradients = basis(points - sites[a])
        beyond, beyond_gradients = basis(points - sites[b])
        block[a] += diffusion * weight * values.T @ (jump * values - 0.5 * gradients @ normal)
        faces[a].append((b, diffusion * weight * values.T @ (jump * beyond + 0.5 * beyond_gradients @ normal), kept, jump))

    for i in np.nonzero(holds)[0]:
        for j in neighbours[i]:
            if not holds[j] or apart[i, j] <= abs(r[i] - r[j]):
                continue
            samples = FACE_SAMPLES * max(spread[i], spread[j]) if each[i] > 1 else FACE_SAMPLES
            between = c[j] - c[i]
            normal = between / apart[i, j]
            plane = (apart[i, j] ** 2 + r[i] ** 2 - r[j] ** 2) / (2.0 * apart[i, j])
            radius = np.sqrt(max(r[i] ** 2 - plane * plane, 0.0))
            points = c[i] + plane * normal + local_to_world(radius * disc(samples), normal if i < j else -normal)
            pw = power(points, spheres)
            nearer = pw[:, min(i, j)].copy()
            pw[:, i] = pw[:, j] = np.inf
            kept = pw.min(1) > nearer
            which = np.nonzero(kept)[0]
            points = points[kept]
            if len(points) < 2:
                continue
            weight = np.pi * radius * radius / samples
            if each[i] == 1 and each[j] > 1:
                # An uncut cell keeps the face it has with a cut sphere whole, its samples and its jump's weight
                # as if the sphere were not cut, and takes at each sample the field of that sphere's cell nearest.
                a = first[i]
                jump = JUMP_WEIGHT * weight * len(points) / min(volume[a], whole[j])
                values, gradients = basis(points - sites[a])
                block[a] += diffusion * weight * values.T @ (jump * values - 0.5 * gradients @ normal)
                across = cell_at(points, j, valid)
                for b in np.unique(across):
                    beyond, beyond_gradients = basis(points[across == b] - sites[b])
                    faces[a].append((b, diffusion * weight * values[across == b].T @ (jump * beyond + 0.5 * beyond_gradients @ normal), None, jump))
                continue
            pair = cell_at(points, i) * m + cell_at(points, j)
            for value in np.unique(pair):
                mine = pair == value
                a, b = value // m, value % m
                if mine.sum() >= 2 and valid[a] and valid[b]:
                    face(a, b, points[mine], weight, normal, which[mine] if each[i] > 1 else kept)
        # The faces between the sphere's own cells, on the planes midway between sites near one another.
        if each[i] == 1:
            continue
        own = offsets[i]
        between = np.linalg.norm(own[:, None, :] - own[None, :, :], axis=2)
        nearest = np.where(between > 0.0, between, np.inf).min()
        for a_local, b_local in zip(*np.nonzero(np.triu(between <= 2.1 * nearest, 1))):
            a, b = first[i] + a_local, first[i] + b_local
            if not (valid[a] and valid[b]):
                continue
            normal = (own[b_local] - own[a_local]) / between[a_local, b_local]
            middle = 0.5 * (own[a_local] + own[b_local])
            along = middle @ normal
            if abs(along) >= r[i]:
                continue
            radius = SPLIT_RADIUS * between[a_local, b_local]
            local = middle + local_to_world(radius * disc(SPLIT_SAMPLES), normal)
            which = np.nonzero((local**2).sum(1) < r[i] ** 2)[0]
            local = local[which]
            if not len(local):
                continue
            distances = ((local[:, None, :] - own[None, :, :]) ** 2).sum(2)
            mine = distances[:, a_local].copy()
            distances[:, [a_local, b_local]] = np.inf
            shared = (distances.min(1) > (1.0 + SPLIT_TIE) * mine) & owned_by(c[i] + local, i)
            if shared.sum() >= 2:
                weight = np.pi * radius * radius / SPLIT_SAMPLES
                face(a, b, c[i] + local[shared], weight, normal, which[shared])
                face(b, a, c[i] + local[shared], weight, -normal, which[shared])

    fan_set = fibonacci(2 * FAN_SET)[: FAN_SET]
    exposed = [[] for _ in range(m)]
    surface_points = np.where(each == 1, SURFACE_POINTS, CUT_SURFACE_POINTS * spread)
    point_area = (4.0 * np.pi * r**2 / surface_points)[sphere_of]
    for i in np.nonzero(holds)[0]:
        for point_index, normal in enumerate(fibonacci(surface_points[i])):
            pos = c[i] + r[i] * normal
            pw = power(pos[None, :], spheres)[0]
            pw[i] = 0.0
            if not (pw >= 0.0).all():
                continue
            cell = int(cell_at(pos[None, :], i)[0])
            if not valid[cell]:
                continue
            fan = fan_set[(point_index + np.arange(FAN_RAYS) * (FAN_SET // FAN_RAYS)) % FAN_SET]
            origin = c[i] + (1.0 + FAN_OFFSET) * r[i] * normal
            dirs = local_to_world(fan, normal)
            pc = origin[None, :] - c
            b = pc @ dirs.T
            offset = (pc**2).sum(1) - r**2
            hit = b * b - offset[:, None]
            root = np.sqrt(np.maximum(hit, 0.0))
            crossed = (hit >= 0) & (-b - root > 0.0)
            crossed[i] = False
            taken = []
            single = one_ray is not None and each[i] == 1 and one_ray[i]
            for ray in range(FAN_RAYS):
                if single and ray != point_index % FAN_RAYS:
                    continue
                others = np.nonzero(crossed[:, ray])[0]
                # A ray that first meets a sphere past its reach sees the sky.
                if len(others) and (-b - root)[others, ray].min() >= reach:
                    continue
                for index, at, share in walk((-b - root)[others, ray], (-b + root)[others, ray], 2.0 * b[others, ray], offset[others], transport, through):
                    source = others[index]
                    source_cell = first[source] if each[source] == 1 else int(cell_at((origin + at * dirs[ray])[None, :], source, valid if holds[source] else None)[0])
                    taken.append((source_cell, fan[ray, 2] * 2.0 / FAN_RAYS * share * (FAN_RAYS if single else 1)))
            exposed[cell].append((pos, taken))
    surface = [None] * m
    inverse = np.zeros_like(block)
    for cell in np.nonzero(valid)[0]:
        if exposed[cell]:
            values = basis(np.array([pos for pos, _ in exposed[cell]]) - sites[cell])[0]
            taken = [(point, source, weight) for point, (_, stretches) in enumerate(exposed[cell]) for source, weight in stretches]
            surface[cell] = (values, *(np.array(column, kind) for column, kind in zip(zip(*taken) if taken else ((), (), ()), (int, int, float))))
            block[cell] += 0.5 * point_area[cell] * values.T @ values
        inverse[cell] = np.linalg.inv(block[cell])
    return dict(spheres=spheres, transport=transport, volume=volume, deposit=deposit, valid=valid, neighbours=neighbours, faces=faces, surface=surface, inverse=inverse,
                point_area=point_area, sites=sites, first=first, each=each, holds=holds)

def sweep(geo: dict, u: np.ndarray, leaving: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One block-Jacobi sweep of the sun's right-hand side: u (cells, BASIS) the fields' coefficients, leaving (cells)."""
    u_new = np.zeros_like(u)
    leaving_new = np.zeros_like(leaving)
    for a in np.nonzero(geo["valid"])[0]:
        given = geo["deposit"][a].copy()
        for b, coupling, _, _ in geo["faces"][a]:
            given += coupling @ u[b]
        if geo["surface"][a] is not None:
            values, point, source, weight = geo["surface"][a]
            arriving = np.bincount(point, weight * leaving[source], len(values))
            given += 2.0 * geo["point_area"][a] * values.T @ arriving
        u_new[a] = geo["inverse"][a] @ given
        if geo["surface"][a] is not None:
            leaving_new[a] = 0.5 * (values @ u_new[a]).mean() - arriving.mean()
    return u_new, leaving_new


def solve(geo: dict, sweeps: int) -> tuple[np.ndarray, np.ndarray]:
    m = len(geo["volume"])
    u = np.zeros((m, BASIS))
    leaving = np.zeros(m)
    for _ in range(sweeps):
        u, leaving = sweep(geo, u, leaving)
    return u, leaving


def evaluate(geo: dict, u: np.ndarray, points: np.ndarray, direction: np.ndarray, chunk: int = 4000, floored: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The sun's fluence at `points` and its derivative along `direction`, blended across the spheres within a
    transport mean free path of the nearest, each read no farther out than SNAP_RADIUS of its radius, and a cut
    sphere's over its cells within two of the nearest site; and the share of each point's blend that whole spheres
    give, all the sun's table corrects where the config's sphere_light_cut_skips_table is set. `floored` reads a
    whole sphere no lower than `surface_floor` allows, as the config's sphere_light_surface_floor does."""
    transport, spheres, first, each, valid, sites = geo["transport"], geo["spheres"], geo["first"], geo["each"], geo["valid"], geo["sites"]
    held = np.nonzero(geo["holds"])[0]
    value, slope, whole = np.zeros(len(points)), np.zeros(len(points)), np.zeros(len(points))
    for start in range(0, len(points), chunk):
        pos = points[start : start + chunk]
        d = pos[:, None, :] - spheres[None, held, :3]
        rho = np.linalg.norm(d, axis=2)
        gap = rho - spheres[held, 3]
        outer = np.maximum(1.0 - (gap - gap.min(1)[:, None]) * transport, 0.0) ** 2
        at = spheres[None, held, :3] + d * np.minimum(1.0, SNAP_RADIUS * spheres[held, 3] / np.maximum(rho, 1e-30))[:, :, None]
        total_value, total_slope, total_whole = np.zeros(len(pos)), np.zeros(len(pos)), np.zeros(len(pos))
        for column, i in enumerate(held):
            near = np.nonzero(outer[:, column] > 0.0)[0]
            if not len(near):
                continue
            if each[i] == 1:
                total_whole[near] += outer[near, column]
            cells = np.arange(first[i], first[i] + each[i])[valid[first[i] : first[i] + each[i]]]
            here = at[near, column]
            if len(cells) == 1:
                inner = np.ones((len(near), 1))
            else:
                distance = np.linalg.norm(here[:, None, :] - sites[None, cells, :], axis=2)
                inner = np.maximum(1.0 - 0.5 * (distance - distance.min(1, keepdims=True)) * transport, 0.0) ** 2
                inner /= inner.sum(1, keepdims=True)
            for k, cell in enumerate(cells):
                used = np.nonzero(inner[:, k] > 0.0)[0]
                if not len(used):
                    continue
                values, gradients = basis(here[used] - sites[cell])
                weight = outer[near[used], column] * inner[used, k]
                field, field_slope = values @ u[cell], (gradients @ direction) @ u[cell]
                if floored and each[i] == 1:
                    field, field_slope = surface_floor(spheres[i], sites[cell], u[cell], here[used], direction, transport, field, field_slope)
                total_value[near[used]] += weight * field
                total_slope[near[used]] += weight * field_slope
        value[start : start + chunk] = total_value / outer.sum(1)
        slope[start : start + chunk] = total_slope / outer.sum(1)
        whole[start : start + chunk] = total_whole / outer.sum(1)
    return value, slope, whole

def surface_floor(sphere: np.ndarray, site: np.ndarray, u: np.ndarray, points: np.ndarray, direction: np.ndarray, transport: float,
                  value: np.ndarray, slope: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A whole sphere's field at `points` within a transport mean free path of its surface, no lower than the
    diffusion allows there: with nothing arriving, the surface condition phi = 2 D dphi/dz at depth z = 0, and no
    absorption and no negative source between, the fluence lies above the line through the field's value one
    transport mean free path in on the same radius that meets zero 2 D outside the surface. Where that line is
    higher it is the read, and its slope the derivative along `direction`."""
    centre, radius = sphere[:3], sphere[3]
    offset = points - centre
    rho = np.maximum(np.linalg.norm(offset, axis=1), 1e-30)
    normal = offset / rho[:, None]
    depth = radius - rho
    anchor_depth = min(SURFACE_LAYER / transport, radius)
    two_d = 2.0 / (3.0 * transport)
    anchor = (basis(centre + normal * (radius - anchor_depth) - site)[0] @ u)
    line = anchor * (depth + two_d) / (anchor_depth + two_d)
    raised = (depth < anchor_depth) & (line > value)
    return np.where(raised, line, value), np.where(raised, -anchor / (anchor_depth + two_d) * (normal @ direction), slope)


def operators(inverse, deposit, faces, exchanges, exposed) -> tuple:
    """A sweep of the sun's numbers as z -> T z + c, z the cells' coefficients and then the light leaving each, given
    per cell its inverse (BASIS, BASIS), its deposit, its faces as (cell beyond, coupling), its exchanges as (cell the
    light leaves, what that light gives its equations, its share of the light arriving), and its exposed points' count
    and their monomials' sum."""
    m = len(inverse)
    cat = lambda parts: np.concatenate(parts) if parts else np.zeros(0)
    rows, cols, vals, grows, gcols, gvals, mrows, mcols, mvals, hrows, hcols, hvals = ([] for _ in range(12))
    grid = np.arange(BASIS)
    for a in range(m):
        for other, coupling in faces[a]:
            rows.append(a * BASIS + np.repeat(grid, BASIS)), cols.append(other * BASIS + np.tile(grid, BASIS)), vals.append(coupling.ravel())
        count, summed = exposed[a]
        for source, given, share in exchanges[a]:
            grows.append(a * BASIS + grid), gcols.append(np.full(BASIS, source)), gvals.append(given)
            mrows.append([a]), mcols.append([source]), mvals.append([share / count])
        if count:
            hrows.append(np.full(BASIS, a)), hcols.append(a * BASIS + grid), hvals.append(0.5 * summed / count)
    matrix = lambda values, at_rows, at_cols, shape: sp.csr_matrix((cat(values), (cat(at_rows).astype(int), cat(at_cols).astype(int))), shape=shape)
    F, G = matrix(vals, rows, cols, (m * BASIS, m * BASIS)), matrix(gvals, grows, gcols, (m * BASIS, m))
    H, M = matrix(hvals, hrows, hcols, (m, m * BASIS)), matrix(mvals, mrows, mcols, (m, m))
    S = sp.block_diag(list(inverse), format="csr")
    T = sp.bmat([[S @ F, S @ G], [H @ S @ F, H @ S @ G - M]], format="csc")
    first = S @ deposit.ravel()
    return T, np.concatenate([first, H @ first])


def numbers(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cells' coefficients (cells, BASIS) and the light leaving each, of a sweep's z."""
    m = len(z) // (BASIS + 1)
    return z[: m * BASIS].reshape(m, BASIS), z[m * BASIS :]


def converged(T, c: np.ndarray) -> np.ndarray:
    return spla.spsolve(sp.identity(T.shape[0], format="csc") - T, c)


def weighted(T, c: np.ndarray, sweeps: int, radius: float) -> np.ndarray:
    """`sweeps` sweeps from nothing, each weighted with the one before it by Chebyshev's recurrence for eigenvalues
    within `radius` of zero, as src/render/clouds/SphereGraph.zig's `solve` runs them."""
    before, z, weight = np.zeros(len(c)), np.zeros(len(c)), 1.0
    for done in range(sweeps):
        weight = 1.0 if done == 0 else 1.0 / (1.0 - 0.5 * radius**2) if done == 1 else 1.0 / (1.0 - 0.25 * radius**2 * weight)
        before, z = z, weight * (T @ z + c - before) + before
    return z


def spread(geo: dict, u: np.ndarray, leaving: np.ndarray) -> np.ndarray:
    """A sweep's z for `geo`'s cells from the numbers of the same spheres uncut: each cell its sphere's field about
    its own site, and its sphere's leaving light. Sweeps of a cut cloud start here: weighted from nothing as the
    uncut are, they grow without bound, the faces of small cells turning the sweep's errors as well as shrinking
    them, while the uncut solve leaves the cut one only what is near the surface to mend, which plain sweeps do."""
    sphere_of = np.repeat(np.arange(len(geo["spheres"])), geo["each"])
    o = geo["sites"] - geo["spheres"][sphere_of, :3]
    a = u[sphere_of]
    start = a.copy()
    start[:, 0] = (basis(o)[0] * a).sum(1)
    start[:, 1] += 2.0 * a[:, 4] * o[:, 0] + a[:, 7] * o[:, 1] + a[:, 9] * o[:, 2]
    start[:, 2] += 2.0 * a[:, 5] * o[:, 1] + a[:, 7] * o[:, 0] + a[:, 8] * o[:, 2]
    start[:, 3] += 2.0 * a[:, 6] * o[:, 2] + a[:, 8] * o[:, 1] + a[:, 9] * o[:, 0]
    start[~geo["valid"]] = 0.0
    return np.concatenate([start.ravel(), np.where(geo["valid"], leaving[sphere_of], 0.0)])


def swept(T, c: np.ndarray, z: np.ndarray, sweeps: int, moving: np.ndarray | None = None) -> np.ndarray:
    """`sweeps` plain sweeps on from z, of the numbers `moving` marks alone, all where it is None."""
    for _ in range(sweeps):
        z = T @ z + c if moving is None else np.where(moving, T @ z + c, z)
    return z


def cut_numbers(geo: dict) -> np.ndarray:
    """Which of a sweep's z for `geo`'s cells are a cut sphere's cell's, as the shaders' second stage sweeps them."""
    cut = np.repeat(geo["each"] > 1, geo["each"])
    return np.concatenate([np.repeat(cut, BASIS), cut])


def model_parts(geo: dict) -> tuple:
    """`geo` as `solved` takes cells."""
    faces = [[(other, coupling) for other, coupling, _, _ in cell] for cell in geo["faces"]]
    exchanges, exposed = [], []
    for a, surface in enumerate(geo["surface"]):
        if surface is None:
            exchanges.append([]), exposed.append((0, np.zeros(BASIS)))
            continue
        values, point, source, weight = surface
        exchanges.append([(s, 2.0 * geo["point_area"][a] * (values[point[source == s]] * weight[source == s, None]).sum(0), weight[source == s].sum()) for s in np.unique(source)])
        exposed.append((len(values), values.sum(0)))
    return geo["inverse"], geo["deposit"], faces, exchanges, exposed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump", type=Path)
    parser.add_argument("--cos-zenith", type=float, required=True)
    parser.add_argument("--azimuth", type=float, required=True, help="degrees")
    parser.add_argument("--extinction", type=float, required=True, help="per metre")
    parser.add_argument("--reach", type=float, default=1000.0, help="the config's sphere_light_reach_m")
    parser.add_argument("--sweeps", type=int, default=16, help="the config's sphere_light_sweeps")
    parser.add_argument("--radius", type=float, default=0.95, help="the config's sphere_light_radius")
    parser.add_argument("--cell-depth", type=float, default=0.0, help="the config's sphere_light_cell_depth where its sphere_light_cells is cut")
    parser.add_argument("--cut-sweeps", type=int, default=4, help="the config's sphere_light_cut_sweeps")
    parser.add_argument("--sun-depth-max", type=float, default=6.0, help="the config's sun_depth_max")
    args = parser.parse_args()
    raw = args.dump.read_bytes()
    places, neighbour_count, cut_count, cut_first = (int(v) for v in np.frombuffer(raw[:16], "<u4"))
    at = 16

    def part(kind: str, count: int) -> np.ndarray:
        nonlocal at
        values = np.frombuffer(raw, kind, count, at)
        at += values.nbytes
        return values

    placed = part("<f4", 4 * places).reshape(places, 4).astype(np.float64)
    ranges = part("<u4", RANGE_VALUES * places).reshape(places, RANGE_VALUES)
    listed = part("<u4", NEIGHBOUR_VALUES * neighbour_count).reshape(neighbour_count, NEIGHBOUR_VALUES)
    cells = part("<f4", 4 * CELL_VALUES * places).reshape(places, CELL_VALUES, 4).astype(np.float64)
    slots = part("<f4", EXCHANGES_MAX * EXCHANGE_VALUES * places).reshape(places, EXCHANGES_MAX, EXCHANGE_VALUES)
    given = part("<f4", 4 * UNKNOWNS * places).reshape(places, UNKNOWNS, 4).astype(np.float64)
    solution = part("<f4", 4 * UNKNOWNS * places).reshape(places, UNKNOWNS, 4).astype(np.float64)
    cut_owners = part("<u4", cut_count)
    cut_cells = part("<f4", 4 * CELL_VALUES * cut_count).reshape(cut_count, CELL_VALUES, 4).astype(np.float64)
    cut_faces = part("<u4", CUT_FACE_VALUES * CUT_FACES_MAX * cut_count).reshape(cut_count, CUT_FACES_MAX, CUT_FACE_VALUES)
    cut_slots = part("<f4", EXCHANGES_MAX * EXCHANGE_VALUES * cut_count).reshape(cut_count, EXCHANGES_MAX, EXCHANGE_VALUES)
    cut_given = part("<f4", 4 * UNKNOWNS * cut_count).reshape(cut_count, UNKNOWNS, 4).astype(np.float64)
    cut_solution = part("<f4", 4 * UNKNOWNS * cut_count).reshape(cut_count, UNKNOWNS, 4).astype(np.float64)
    assert at == len(raw)

    grown = np.nonzero(placed[:, 3] > 0.0)[0]
    index = -np.ones(places, int)
    index[grown] = np.arange(len(grown))
    spheres = placed[grown]
    transport = (1.0 - common.droplet_mean_cosine()) * args.extinction * common.METRES_PER_UNIT
    geo = build(spheres, transport, common.sun_direction(args.cos_zenith, args.azimuth), reach=args.reach / common.METRES_PER_UNIT, one_ray=ranges[grown, RANGE_CUT_COUNT] > 1, depth_max=args.sun_depth_max)
    valid = geo["valid"]
    relative = lambda got, want: np.abs(got - want).sum() / np.abs(want).sum()

    volume = cells[grown, 0, 3]
    dump_neighbours = [index[listed[ranges[i, 0] : ranges[i, 0] + ranges[i, 1], 0]] for i in grown]
    lists_agree = sum(set(mine) == set(theirs) for mine, theirs in zip(dump_neighbours, geo["neighbours"]))
    print(f"{len(spheres)} spheres, {int(valid.sum())} cells here and {int((volume > 0).sum())} in the dump; neighbours' lists that agree: {lists_agree}; "
          f"volume {relative(volume, geo['volume']):.2e}")

    # The dump's faces: a neighbour's samples kept and its jump's weight.
    faces, faces_agree, face_count = [], 0, 0
    diffusion = 1.0 / (3.0 * transport)
    for a, i in enumerate(grown):
        mine = []
        for other, samples, jump in listed[ranges[i, 0] : ranges[i, 0] + ranges[i, 1]]:
            if samples == 0:
                continue
            b = index[other]
            kept = (samples >> np.arange(FACE_SAMPLES) & 1).astype(bool)
            jump = float(np.array([jump], "<u4").view("<f4")[0])
            points, normal, weight = face_samples(spheres, a, b)
            values = basis(points[kept] - spheres[a, :3])[0]
            beyond, beyond_gradients = basis(points[kept] - spheres[b, :3])
            mine.append((b, diffusion * weight * values.T @ (jump * beyond + 0.5 * beyond_gradients @ normal)))
            wanted = [face for face in geo["faces"][a] if face[0] == b]
            faces_agree += bool(wanted) and np.array_equal(wanted[0][2], kept) and abs(wanted[0][3] - jump) <= 1e-4 * jump
        faces.append(mine)
        face_count += len(geo["faces"][a])
    print(f"faces: {sum(len(f) for f in faces)} in the dump, {face_count} here, {faces_agree} of the same samples and jump")

    # A cell's rows of the sun's numbers over its equations hold its inverse.
    rows = cells[grown, CELL_SOLVE : CELL_SOLVE + 3 * 11].reshape(len(grown), 11, 12)[:, :, ROW_PLACES]
    inverse = rows[:, COEFFICIENT_ROWS]
    off = [np.abs(inverse[a] - geo["inverse"][a]).sum() / np.abs(geo["inverse"][a]).sum() for a in np.nonzero(valid)[0]]
    print(f"inverses: off by {np.median(off):.2e} at the median, {np.max(off):.2e} at most")

    exchanges, exposed, shares = [], [], []
    for a, i in enumerate(grown):
        used = slots[i][slots[i, :, 0].view("<u4") != 0]
        # A slot names the cell its light leaves, a cut sphere's by its cut cell: here the spheres are whole.
        sources = np.array([int(slot[:1].view("<u4")[0]) - 1 for slot in used], int)
        sources = index[np.where(sources < cut_first, sources, cut_owners[np.maximum(sources - cut_first, 0) % max(cut_count, 1)] & 0xFFFFF if cut_count else sources)]
        exchanges.append([(source, used[sources == source, 1 : 1 + BASIS].astype(np.float64).sum(0), float(used[sources == source, EXCHANGE_VALUES - 1].sum())) for source in np.unique(sources)])
        count = round(1.0 / cells[i, CELL_EXPOSED, 0]) if cells[i, CELL_EXPOSED, 0] > 0 else 0
        surface = geo["surface"][a]
        exposed.append((count, np.zeros(BASIS) if surface is None else surface[0].sum(0)))
        if surface is not None:
            shares.append((sum(share for _, _, share in exchanges[-1]), surface[3].sum(), count, len(surface[0]), len(exchanges[-1]), len(np.unique(surface[2]))))
    shares = np.array(shares)
    print(f"exposed points: {int(shares[:, 2].sum())} in the dump, {int(shares[:, 3].sum())} here; the light they take from cells {relative(shares[:, 0], shares[:, 1]):.2e}; "
          f"cells taken from, a cell: {shares[:, 4].mean():.1f} in the dump, {shares[:, 5].mean():.1f} here, {int(shares[:, 5].max())} at most, "
          f"{int((shares[:, 5] > EXCHANGES_MAX).sum())} cells past the {EXCHANGES_MAX} kept")

    deposit = np.concatenate([given[grown, :4, 0], given[grown, 5, :3], given[grown, 6, :3]], 1)
    print(f"the sun's deposit: value {relative(deposit[:, 0], geo['deposit'][:, 0]):.2e}, all monomials {relative(deposit, geo['deposit']):.2e}")

    want_u, want_leaving = numbers(converged(*operators(*model_parts(geo))))
    lit = valid & (want_u[:, 0] > 0)
    off = lambda u, leaving: (relative((geo["volume"] * u[:, 0])[lit], (geo["volume"] * want_u[:, 0])[lit]), relative(leaving[lit], want_leaving[lit]))
    for label, parts in (("the dump's cells, the rebuild's deposit", (inverse, geo["deposit"], faces, exchanges, exposed)),
                         ("the dump's cells and deposit", (inverse, deposit, faces, exchanges, exposed))):
        T, c = operators(*parts)
        print("converged, %s: the cells' values off the rebuild's by %.2e summed by volume, the light leaving by %.2e" % (label, *off(*numbers(converged(T, c)))))
    # The frame's own sweeps: the dump's numbers against the same sweeps of its cells here, and against converged.
    swept_u = np.concatenate([solution[grown, :4, 0], solution[grown, 5, :3], solution[grown, 6, :3]], 1)
    swept_leaving = solution[grown, 4, 0]
    same_u, same_leaving = numbers(weighted(T, c, args.sweeps, args.radius))
    final_u, final_leaving = numbers(converged(T, c))
    # Where spheres are cut the dump's numbers are those of the cut cells' sweeps, compared below.
    if cut_count == 0:
        print(f"the dump's numbers after its {args.sweeps} sweeps: off the same sweeps here by {relative(swept_u[lit], same_u[lit]):.2e}, the light leaving by "
              f"{relative(swept_leaving[lit], same_leaving[lit]):.2e}; off its cells' converged values by "
              f"{relative((geo['volume'] * swept_u[:, 0])[lit], (geo['volume'] * final_u[:, 0])[lit]):.2e} summed by volume")

    if args.cell_depth > 0.0:
        cut = build(spheres, transport, common.sun_direction(args.cos_zenith, args.azimuth), reach=args.reach / common.METRES_PER_UNIT, limit=args.cell_depth, depth_max=args.sun_depth_max)
        counts = np.maximum(ranges[grown, RANGE_CUT_COUNT], 1)
        same = counts == cut["each"]
        apart = [np.abs(cut_cells[ranges[i, RANGE_CUT_FIRST] :][:count, 0, :3] - cut["sites"][first : first + count]).max()
                 for i, count, first, agreed in zip(grown, counts, cut["first"], same) if agreed and count > 1]
        print(f"cut at {args.cell_depth:g}: {cut_count} cells of {int((counts > 1).sum())} spheres in the dump, {int(cut['each'][cut['each'] > 1].sum())} of "
              f"{int((cut['each'] > 1).sum())} here; spheres of the same count: {int(same.sum())} of {len(grown)}; their sites apart by {max(apart, default=0.0):.2e} at most")
        # The dump's cut cells in the rebuild's order, where the two agree on a sphere's count.
        theirs = np.concatenate([ranges[i, RANGE_CUT_FIRST] + np.arange(count) for i, count, agreed in zip(grown, counts, same) if agreed and count > 1])
        mine = np.concatenate([first + np.arange(count) for count, first, agreed in zip(counts, cut["first"], same) if agreed and count > 1])
        print(f"cut cells: {int((cut_cells[theirs, 0, 3] > 0).sum())} with a volume in the dump, {int(cut['valid'][mine].sum())} here; volume {relative(cut_cells[theirs, 0, 3], cut['volume'][mine]):.2e}")
        # The dump's cells as the rebuild numbers them: a whole sphere's by its place, a cut cell by its own number.
        whole_cell = np.full(places, -1)
        whole_cell[grown] = cut["first"]
        cut_cell = np.full(cut_count, -1)
        cut_cell[theirs] = mine
        to_mine = lambda cell: cut_cell[cell - cut_first] if cell >= cut_first else whole_cell[cell]
        face_count, faces_agree, dump_faces = 0, 0, 0
        for their, a in zip(theirs, mine):
            found = {int(to_mine(other - 1)): (int(low) | int(high) << 32, float(np.array([jump], "<u4").view("<f4")[0])) for other, low, high, jump in cut_faces[their] if other}
            dump_faces += len(found)
            for b, _, which, jump in cut["faces"][a]:
                face_count += 1
                samples, weight = found.get(int(b), (0, 0.0))
                faces_agree += samples == sum(1 << int(k) for k in which) and abs(weight - jump) <= 1e-4 * jump
        print(f"cut cells' faces: {dump_faces} in the dump, {face_count} here, {faces_agree} of the same samples and jump")
        # Every cell's exchanges, the whole spheres' cells among them: their sources are the cut build's cells.
        off, total, most = 0.0, 0.0, 0
        for table, a in [(slots[i], cut["first"][n]) for n, i in enumerate(grown) if cut["each"][n] == 1] + [(cut_slots[their], a) for their, a in zip(theirs, mine)]:
            if not cut["valid"][a]:
                continue
            got = {}
            for slot in table[table[:, 0].view("<u4") != 0]:
                source = int(to_mine(int(slot[:1].view("<u4")[0]) - 1))
                got[source] = got.get(source, 0.0) + float(slot[EXCHANGE_VALUES - 1])
            surface = cut["surface"][a]
            want = {} if surface is None else {int(source): float(surface[3][surface[2] == source].sum()) for source in np.unique(surface[2])}
            off += sum(abs(got.get(source, 0.0) - want.get(source, 0.0)) for source in set(got) | set(want))
            total += sum(want.values())
            most = max(most, len(want))
        print(f"the cut build's exchanges: the light a cell takes from each cell off by {off / total:.2e} of all; {most} cells taken from at most")
        cut_deposit = np.concatenate([cut_given[theirs, :4, 0], cut_given[theirs, 5, :3], cut_given[theirs, 6, :3]], 1)
        print(f"cut cells' deposit: value {relative(cut_deposit[:, 0], cut['deposit'][mine, 0]):.2e}, all monomials {relative(cut_deposit, cut['deposit'][mine]):.2e}; "
              f"summed {cut_deposit[:, 0].sum():.4e} in the dump, {cut['deposit'][mine, 0].sum():.4e} here")
        kept = cut["valid"][mine]
        cut_rows = cut_cells[theirs, CELL_SOLVE : CELL_SOLVE + 3 * 11].reshape(len(theirs), 11, 12)[:, :, ROW_PLACES][:, COEFFICIENT_ROWS]
        off = [np.abs(cut_rows[k] - cut["inverse"][a]).sum() / np.abs(cut["inverse"][a]).sum() for k, a in enumerate(mine) if cut["valid"][a]]
        points = [(round(1.0 / cut_cells[their, CELL_EXPOSED, 0]) if cut_cells[their, CELL_EXPOSED, 0] > 0 else 0, 0 if cut["surface"][a] is None else len(cut["surface"][a][0]))
                  for their, a in zip(theirs[kept], mine[kept])]
        print(f"cut cells' inverses: off by {np.median(off):.2e} at the median, {np.max(off):.2e} at most; their exposed points: {sum(p[0] for p in points)} in the dump, "
              f"{sum(p[1] for p in points)} here, {sum(p[0] == p[1] for p in points)} of {len(points)} cells the same")
        # The two stages here, on the dump's deposits: the whole cells' sweeps, spread, then the cut cells' plain ones.
        whole_geo = dict(geo, deposit=deposit)
        whole_u, whole_leaving = numbers(weighted(*operators(*model_parts(whole_geo)), args.sweeps, args.radius))
        stays = np.nonzero(cut["each"] == 1)[0]
        both = cut["deposit"].copy()
        both[cut["first"][stays]] = deposit[stays]
        both[mine] = cut_deposit
        both[~cut["valid"]] = 0.0
        cut_geo = dict(cut, deposit=both)
        T, c = operators(*model_parts(cut_geo))
        want_u, want_leaving = numbers(swept(T, c, spread(cut_geo, whole_u, whole_leaving), args.cut_sweeps, cut_numbers(cut_geo)))
        final_u, _ = numbers(converged(T, c))
        got_u, got_leaving = np.zeros_like(want_u), np.zeros_like(want_leaving)
        got_u[cut["first"][stays]] = swept_u[stays]
        got_leaving[cut["first"][stays]] = swept_leaving[stays]
        got_u[mine] = np.concatenate([cut_solution[theirs, :4, 0], cut_solution[theirs, 5, :3], cut_solution[theirs, 6, :3]], 1)
        got_leaving[mine] = cut_solution[theirs, 4, 0]
        lit = cut["valid"] & (final_u[:, 0] > 0)
        by_volume = lambda u: (cut["volume"] * u[:, 0])[lit]
        print(f"the dump's numbers after its {args.cut_sweeps} sweeps of the cut cells: off the same two stages here by {relative(by_volume(got_u), by_volume(want_u)):.2e} summed by volume, "
              f"the light leaving by {relative(got_leaving[lit], want_leaving[lit]):.2e}; off the cut cells' converged values by {relative(by_volume(got_u), by_volume(final_u)):.2e}, "
              f"where the two stages here are off them by {relative(by_volume(want_u), by_volume(final_u)):.2e}")


if __name__ == "__main__":
    main()
