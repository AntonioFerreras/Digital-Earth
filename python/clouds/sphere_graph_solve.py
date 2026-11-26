"""The sphere light's cells and solve in NumPy, and a check of the cloud bench's cells
against them.

`build` measures the cells of a set of spheres as shaders/modes/cloud_cells.slang
does, in float64 and with its point sets: a cell a sphere, its field for the sun of
the second order about the sphere's centre, its equations the diffusion's weak form
tested by each of the field's ten monomials (shaders/clouds/sphere_graph.slang).
`sweep` and `solve` iterate the sun's right-hand side by block-Jacobi sweeps, and
`evaluate` reads the fluence at points. sphere_graph_table.py fits the sun's
correction against them.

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
CUT_SAMPLES = 7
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
# shaders/clouds/sphere_graph.slang's layout of a dump.
RANGE_VALUES, NEIGHBOUR_VALUES, CELL_VALUES, EXCHANGES_MAX, EXCHANGE_VALUES, UNKNOWNS = 3, 3, 40, 32, 12, 7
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


def walk(entry: np.ndarray, leave: np.ndarray, slope: np.ndarray, offset: np.ndarray, transport: float, through: bool) -> list[tuple[int, float]]:
    """shaders/modes/cloud_cells.slang's walk of a fan's ray: the stretches of a ray through the spheres it crosses, between `entry` and
    `leave` along it, whose power distance at t is t * t + slope * t + offset. Per stretch, the sphere's index among
    them and its share of the ray's light: with `through` what a medium of the transport extinction emits along it, the
    rest passing on, but for the last of RAY_STRETCHES, which takes all that is left; without, all of it, as a wall."""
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
        stretches.append((owner, passed * (1.0 - kept)))
        passed *= kept
        if not passed > 0.0:
            return stretches
        if taker is None:
            # Left through the sphere's surface: into the sphere nearest there, if any holds the point.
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
    points = c[i] + plane * normal + local_to_world(radius * disc(CUT_SAMPLES), normal if i < j else -normal)
    return points, normal, np.pi * radius * radius / CUT_SAMPLES


def build(spheres: np.ndarray, transport: float, sun: np.ndarray, through: bool = True, reach: float = np.inf) -> dict:
    """The cells of `spheres` as shaders/modes/cloud_cells.slang measures them, cell i sphere i's, and the sun's deposit
    in each. A ray from a cell's exposed point is followed as far as `reach`."""
    n = len(spheres)
    c, r = spheres[:, :3], spheres[:, 3]
    apart = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
    overlaps = (apart < r[:, None] + r[None, :]) & ~np.eye(n, dtype=bool)
    neighbours = [np.nonzero(overlaps[i])[0] for i in range(n)]
    owned_by = lambda points, i: (lambda pw: (pw >= pw[:, i : i + 1]).all(1))(power(points, spheres))

    diffusion = 1.0 / (3.0 * transport)
    volume = np.zeros(n)
    # Each cell's own equations, and what the sun's deposit gives them.
    block, deposit = np.zeros((n, BASIS, BASIS)), np.zeros((n, BASIS))
    for i in range(n):
        offsets = r[i] * ball(MEASURE_POINTS)
        offsets = offsets[owned_by(c[i] + offsets, i)]
        if len(offsets) >= CELL_POINTS_MIN:
            weight = 4.0 / 3.0 * np.pi * r[i] ** 3 / MEASURE_POINTS
            volume[i] = weight * len(offsets)
            gradients = basis(offsets)[1]
            block[i] = diffusion * weight * np.einsum("pjx,pkx->jk", gradients, gradients)
    valid = volume > 0

    # The sun's deposit: along lines towards the sun through the sphere's disc, each cut to the part of it the cell
    # holds, an exponential of the cloud ahead, the way to the sphere's far side and the cloud past it.
    gauss_x, gauss_w = np.polynomial.legendre.leggauss(GAUSS_NODES)
    for i in np.nonzero(valid)[0]:
        across = r[i] * local_to_world(disc(SUN_LINES), sun)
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
        for k in np.nonzero(high > low)[0]:
            # The nodes are Gauss-Legendre's in the share of the light a cell all of cloud has taken by a depth, which
            # puts them where the light is whatever the line's length.
            taken = 1.0 - np.exp(-transport * (high[k] - low[k]))
            depth = -np.log1p(-0.5 * taken * (1.0 + gauss_x))
            t = high[k] - depth / transport
            rate = np.pi * r[i] ** 2 / SUN_LINES * 0.5 * taken * gauss_w * np.exp(depth - transport * (past[k] + half[k] - t))
            deposit[i] += rate @ basis(across[k] + t[:, None] * sun)[0]

    # Per cell, its faces: the cell beyond, what that cell's unknowns give this one's equations, the samples kept and
    # the weight of the jump.
    faces = [[] for _ in range(n)]
    for i in np.nonzero(valid)[0]:
        for j in neighbours[i]:
            if not valid[j] or apart[i, j] <= abs(r[i] - r[j]):
                continue
            points, normal, weight = face_samples(spheres, i, j)
            pw = power(points, spheres)
            first = pw[:, min(i, j)].copy()
            pw[:, i] = pw[:, j] = np.inf
            kept = pw.min(1) > first
            if kept.sum() < 2:
                continue
            jump = JUMP_WEIGHT * weight * kept.sum() / min(volume[i], volume[j])
            values, gradients = basis(points[kept] - c[i])
            beyond, beyond_gradients = basis(points[kept] - c[j])
            block[i] += diffusion * weight * values.T @ (jump * values - 0.5 * gradients @ normal)
            faces[i].append((j, diffusion * weight * values.T @ (jump * beyond + 0.5 * beyond_gradients @ normal), kept, jump))

    fan_set = fibonacci(2 * FAN_SET)[:FAN_SET]
    template = fibonacci(SURFACE_POINTS)
    point_area = 4.0 * np.pi * r**2 / SURFACE_POINTS
    surface = [None] * n
    inverse = np.zeros_like(block)
    for i in np.nonzero(valid)[0]:
        exposed = []
        for point_index, normal in enumerate(template):
            pos = c[i] + r[i] * normal
            pw = power(pos[None, :], spheres)[0]
            pw[i] = 0.0
            if not (pw >= 0.0).all():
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
            for ray in range(FAN_RAYS):
                others = np.nonzero(crossed[:, ray])[0]
                # A ray that first meets a sphere past its reach sees the sky.
                if len(others) and (-b - root)[others, ray].min() >= reach:
                    continue
                for index, share in walk((-b - root)[others, ray], (-b + root)[others, ray], 2.0 * b[others, ray], offset[others], transport, through):
                    taken.append((others[index], fan[ray, 2] * 2.0 / FAN_RAYS * share))
            exposed.append((pos, taken))
        if exposed:
            values = basis(np.array([pos for pos, _ in exposed]) - c[i])[0]
            # Per point of the cell a ray's stretch gives light to: the point, the cell the light leaves, and its weight.
            taken = [(point, source, weight) for point, (_, stretches) in enumerate(exposed) for source, weight in stretches]
            surface[i] = (values, *(np.array(column, kind) for column, kind in zip(zip(*taken) if taken else ((), (), ()), (int, int, float))))
            # The points leak half the fluence there.
            block[i] += 0.5 * point_area[i] * values.T @ values
        inverse[i] = np.linalg.inv(block[i])
    return dict(spheres=spheres, transport=transport, volume=volume, deposit=deposit, valid=valid, neighbours=neighbours, faces=faces, surface=surface, inverse=inverse,
                point_area=point_area)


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


def evaluate(geo: dict, u: np.ndarray, points: np.ndarray, direction: np.ndarray, chunk: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """The sun's fluence at `points` and its derivative along `direction`, blended across the spheres within a
    transport mean free path of the nearest, each read no farther out than SNAP_RADIUS of its radius."""
    transport, spheres = geo["transport"], geo["spheres"]
    held = np.nonzero(geo["valid"])[0]
    value, slope = np.zeros(len(points)), np.zeros(len(points))
    for start in range(0, len(points), chunk):
        pos = points[start : start + chunk]
        d = pos[:, None, :] - spheres[None, held, :3]
        rho = np.linalg.norm(d, axis=2)
        gap = rho - spheres[held, 3]
        outer = np.maximum(1.0 - (gap - gap.min(1)[:, None]) * transport, 0.0) ** 2
        offsets = d * np.minimum(1.0, SNAP_RADIUS * spheres[held, 3] / np.maximum(rho, 1e-30))[:, :, None]
        total_value, total_slope = np.zeros(len(pos)), np.zeros(len(pos))
        for column, i in enumerate(held):
            values, gradients = basis(offsets[:, column])
            total_value += outer[:, column] * (values @ u[i])
            total_slope += outer[:, column] * ((gradients @ direction) @ u[i])
        value[start : start + chunk] = total_value / outer.sum(1)
        slope[start : start + chunk] = total_slope / outer.sum(1)
    return value, slope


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
    parser.add_argument("--reach", type=float, default=2000.0, help="the config's sphere_light_reach_m")
    parser.add_argument("--sweeps", type=int, default=16, help="the config's sphere_light_sweeps")
    parser.add_argument("--radius", type=float, default=0.95, help="the config's sphere_light_radius")
    args = parser.parse_args()
    raw = args.dump.read_bytes()
    places, neighbour_count = (int(v) for v in np.frombuffer(raw[:8], "<u4"))
    at = 8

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
    assert at == len(raw)

    grown = np.nonzero(placed[:, 3] > 0.0)[0]
    index = -np.ones(places, int)
    index[grown] = np.arange(len(grown))
    spheres = placed[grown]
    transport = (1.0 - common.droplet_mean_cosine()) * args.extinction * common.METRES_PER_UNIT
    geo = build(spheres, transport, common.sun_direction(args.cos_zenith, args.azimuth), reach=args.reach / common.METRES_PER_UNIT)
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
            kept = (samples >> np.arange(CUT_SAMPLES) & 1).astype(bool)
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
        exchanges.append([(index[int(slot[:1].view("<u4")[0]) - 1], slot[1 : 1 + BASIS].astype(np.float64), float(slot[EXCHANGE_VALUES - 1])) for slot in used])
        count = round(1.0 / cells[i, CELL_EXPOSED, 0]) if cells[i, CELL_EXPOSED, 0] > 0 else 0
        surface = geo["surface"][a]
        exposed.append((count, np.zeros(BASIS) if surface is None else surface[0].sum(0)))
        if surface is not None:
            shares.append((sum(share for _, _, share in exchanges[-1]), surface[3].sum(), count, len(surface[0]), len(used), len(np.unique(surface[2]))))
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
    print(f"the dump's numbers after its {args.sweeps} sweeps: off the same sweeps here by {relative(swept_u[lit], same_u[lit]):.2e}, the light leaving by "
          f"{relative(swept_leaving[lit], same_leaving[lit]):.2e}; off its cells' converged values by "
          f"{relative((geo['volume'] * swept_u[:, 0])[lit], (geo['volume'] * final_u[:, 0])[lit]):.2e} summed by volume")

if __name__ == "__main__":
    main()
