"""Checks the cloud bench's sphere-graph solve against the same solve in NumPy.

`earth render --out-graph` dumps what the last frame left: the spheres, their
cells as measured (shaders/modes/cloud_cells.slang), and per cell what the
frame gave its equations and its unknowns (src/render/SphereGraph.zig's `save`). This
rebuilds the cells, their faces and their fans from the spheres alone, in float64 and
with the host's point sets, sweeps the sun's right-hand side to convergence, and prints
how far the dump's cells and unknowns lie from it. A cell's field for the sun is of the
second order about its site, its equations the diffusion's weak form tested by each of
the field's ten monomials (shaders/clouds/sphere_graph.slang). The dump's unknowns are as converged
as its frames' sweeps leave them, so render a few frames to compare the two closely.

The volume must be unturned (yaw 0), so that the bench frame's sun is the config's.

`build`, `solve` and `evaluate` are also what sphere_graph_table.py fits the sun's
correction against.

Run: pixi run -e py python python/clouds/sphere_graph_solve.py graph.f32 \
         --cos-zenith 0.766083 --azimuth 64.9907 --extinction 0.1
"""

import argparse
import math
from pathlib import Path

import numpy as np

import common

# shaders/modes/cloud_cells.slang's.
CELL_COUNTS = (1, 7, 15, 27)
MEASURE_POINTS = 512
DEPOSIT_POINTS = (512, 1024, 2048, 3072)
SURFACE_POINTS = (48, 192, 384, 576)
FAN_RAYS = 16
CUT_SAMPLES = 61
SPLIT_SAMPLES = 4 * CUT_SAMPLES
JUMP_WEIGHT = 2.0
FAN_OFFSET = 1e-4
R1_STEP = 0.7548776662466927
CELL_POINTS_MIN = 10
BASIS = 10
GOLDEN_ANGLE = np.pi * (3.0 - np.sqrt(5.0))
# src/render/scene.zig's default, `graph_cells_cut` off: no sphere is cut.
CELL_DEPTH = np.inf
# clouds/sphere_light.slang's.
SNAP_RADIUS = 0.995
# The dump's floats per cell, each times four: SphereGraph.zig's `cell_values`, and its
# `unknown_rows` twice, of what the frame gave the unknowns and of the unknowns.
CELL_VALUES, UNKNOWNS = 46, 7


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


def sites_of(count: int) -> np.ndarray:
    """The sites of a sphere of `count` cells, in its radii from its centre."""
    axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    corners = np.array([[x if bits & 1 else -x, x if bits & 2 else -x, x if bits & 4 else -x] for bits in range(8) for x in [1.0]]) / np.sqrt(3.0)
    shells = {1: [], 7: [0.84 * axes], 15: [0.8 * axes, 0.8 * corners], 27: [0.45 * axes, 0.45 * corners, 0.85 * fibonacci(12)]}[count]
    return np.concatenate([np.zeros((1, 3))] + shells)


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
    """shaders/modes/cloud_cells.slang's walk of a fan's ray: the stretches of a ray through the spheres it crosses, between `entry` and
    `leave` along it, whose power distance at t is t * t + slope * t + offset. Per stretch, the sphere's index among
    them, where along the ray its cell is taken, and its share of the ray's light."""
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
        kept = math.exp(-transport * (end - t)) if through else 0.0
        stretches.append((owner, 0.5 * (t + end) if through else t, passed * (1.0 - kept)))
        passed *= kept
        if not passed > 0.0:
            return stretches
        if taker is None:
            # Left through the sphere's surface: into the sphere nearest there, if any holds the point.
            distance = slope * end + offset
            inside = np.nonzero((entry < end) & (end < leave) & (distance < distance[owner]))[0]
            taker = inside[distance[inside].argmin()] if len(inside) else None
        t, owner = end, taker


def build(spheres: np.ndarray, transport: float, sun: np.ndarray, through: bool, cell_depth: float = CELL_DEPTH) -> dict:
    """The cells of `spheres` as shaders/modes/cloud_cells.slang measures them, and the sun's deposit in each: cell
    `first[i] + a` is sphere i's a-th. `through` is its `through`, the config's `graph_exchange`."""
    n = len(spheres)
    c, r = spheres[:, :3], spheres[:, 3]
    split = np.array([next((s for s, k in enumerate(CELL_COUNTS) if transport * radius / np.cbrt(k) <= cell_depth), len(CELL_COUNTS) - 1) for radius in r])
    each = np.array(CELL_COUNTS)[split]
    first = np.concatenate([[0], np.cumsum(each)[:-1]])
    m = int(each.sum())
    sites = np.concatenate([c[i] + r[i] * sites_of(each[i]) for i in range(n)])
    sphere_of = np.repeat(np.arange(n), each)
    cell_at = lambda points, i: first[i] + np.linalg.norm(points[:, None, :] - sites[first[i] : first[i] + each[i]][None, :, :], axis=2).argmin(1)
    owned_by = lambda points, i: (lambda pw: (pw >= pw[:, i : i + 1]).all(1))(power(points, spheres))

    diffusion = 1.0 / (3.0 * transport)
    volume = np.zeros(m)
    # Each cell's own equations, and what the sun's deposit gives them.
    block, deposit = np.zeros((m, BASIS, BASIS)), np.zeros((m, BASIS))
    for i in range(n):
        points = c[i] + r[i] * ball(MEASURE_POINTS * each[i])
        points = points[owned_by(points, i)]
        cells = cell_at(points, i)
        weight = 4.0 / 3.0 * np.pi * r[i] ** 3 / (MEASURE_POINTS * each[i])
        for cell in range(first[i], first[i] + each[i]):
            mine = points[cells == cell]
            if len(mine) >= CELL_POINTS_MIN:
                volume[cell] = weight * len(mine)
                _, gradients = basis(mine - sites[cell])
                block[cell] += diffusion * weight * np.einsum("pjx,pkx->jk", gradients, gradients)
    valid = volume > 0
    holds = np.array([valid[first[i] : first[i] + each[i]].any() for i in range(n)])
    # The sun's deposit, over fewer points than measure the cells.
    for i in range(n):
        points = c[i] + r[i] * ball(DEPOSIT_POINTS[split[i]])
        points = points[owned_by(points, i)]
        cells = cell_at(points, i)
        rate = transport * np.exp(-transport * union_chord(points, spheres, sun))
        for cell in range(first[i], first[i] + each[i]):
            mine = cells == cell
            if valid[cell] and mine.any():
                deposit[cell] = volume[cell] * (rate[mine, None] * basis(points[mine] - sites[cell])[0]).mean(0)

    faces = [[] for _ in range(m)]

    def add(a, b, points, weight, normal):
        """The face between cells a and b, sampled at `points` of area `weight` each, its normal out of a: the flux
        through it, the fluence's jump times its weight less the mean slope, tested by each cell's monomials."""
        if not (valid[a] and valid[b]):
            return
        jump = JUMP_WEIGHT * weight * len(points) / min(volume[a], volume[b])
        for own, other, out in ((a, b, normal), (b, a, -normal)):
            values, gradients = basis(points - sites[own])
            beyond, beyond_gradients = basis(points - sites[other])
            block[own] += diffusion * weight * values.T @ (jump * values - 0.5 * gradients @ out)
            faces[own].append((other, diffusion * weight * values.T @ (jump * beyond + 0.5 * beyond_gradients @ out)))

    for i in range(n):
        if not holds[i]:
            continue
        for j in range(i + 1, n):
            between = c[j] - c[i]
            d = np.linalg.norm(between)
            if not holds[j] or d >= r[i] + r[j] or d <= abs(r[i] - r[j]):
                continue
            normal = between / d
            plane = (d * d + r[i] ** 2 - r[j] ** 2) / (2.0 * d)
            radius = np.sqrt(max(r[i] ** 2 - plane * plane, 0.0))
            samples = CUT_SAMPLES if each[i] == 1 and each[j] == 1 else SPLIT_SAMPLES
            points = c[i] + plane * normal + local_to_world(radius * disc(samples), normal)
            pw = power(points, spheres)
            own = pw[:, i].copy()
            pw[:, i] = pw[:, j] = np.inf
            points = points[pw.min(1) > own]
            if not len(points):
                continue
            pair = cell_at(points, i) * m + cell_at(points, j)
            for value in np.unique(pair):
                mine = pair == value
                if mine.sum() >= 2:
                    add(value // m, value % m, points[mine], np.pi * radius * radius / samples, normal)
        for a in range(first[i], first[i] + each[i]):
            for b in range(a + 1, first[i] + each[i]):
                normal = (sites[b] - sites[a]) / np.linalg.norm(sites[b] - sites[a])
                offset = (0.5 * (sites[a] + sites[b]) - c[i]) @ normal
                if abs(offset) >= r[i]:
                    continue
                radius = np.sqrt(r[i] ** 2 - offset * offset)
                points = c[i] + offset * normal + local_to_world(radius * disc(SPLIT_SAMPLES), normal)
                distances = np.linalg.norm(points[:, None, :] - sites[first[i] : first[i] + each[i]][None, :, :], axis=2)
                others = np.delete(distances, [a - first[i], b - first[i]], axis=1)
                shared = owned_by(points, i) & ((others.min(1) > distances[:, a - first[i]]) if others.shape[1] else True)
                if shared.sum() >= 2:
                    add(a, b, points[shared], np.pi * radius * radius / SPLIT_SAMPLES, normal)

    fan = fibonacci(2 * FAN_RAYS)[:FAN_RAYS]
    exposed = [[] for _ in range(m)]
    for i in range(n):
        if not holds[i]:
            continue
        template = fibonacci(SURFACE_POINTS[split[i]])
        for normal in template:
            pos = c[i] + r[i] * normal
            pw = power(pos[None, :], spheres)[0]
            pw[i] = 0.0
            cell = int(cell_at(pos[None, :], i)[0])
            if not (pw >= 0.0).all() or not valid[cell]:
                continue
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
                for index, at, share in walk((-b - root)[others, ray], (-b + root)[others, ray], 2.0 * b[others, ray], offset[others], transport, through):
                    source = others[index]
                    taken.append((first[source] if each[source] == 1 else cell_at((origin + at * dirs[ray])[None, :], source)[0], fan[ray, 2] * 2.0 / FAN_RAYS * share))
            exposed[cell].append((pos, taken))
    # The points leak half the fluence there.
    point_area = (4.0 * np.pi * r**2 / np.array(SURFACE_POINTS)[split])[sphere_of]
    surface = [None] * m
    inverse = np.zeros_like(block)
    for cell in np.nonzero(valid)[0]:
        if exposed[cell]:
            values = basis(np.array([pos for pos, _ in exposed[cell]]) - sites[cell])[0]
            # Per point of the cell a ray's stretch gives light to: the point, the cell the light leaves, and its weight.
            taken = [(point, source, weight) for point, (_, stretches) in enumerate(exposed[cell]) for source, weight in stretches]
            surface[cell] = (values, *(np.array(column, kind) for column, kind in zip(zip(*taken) if taken else ((), (), ()), (int, int, float))))
            block[cell] += 0.5 * point_area[cell] * values.T @ values
        inverse[cell] = np.linalg.inv(block[cell])
    return dict(spheres=spheres, first=first, each=each, sites=sites, transport=transport, volume=volume, deposit=deposit, valid=valid, faces=faces,
                surface=surface, inverse=inverse, point_area=point_area)


def sweep(geo: dict, u: np.ndarray, leaving: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One block-Jacobi sweep of the sun's right-hand side: u (cells, BASIS) the fields' coefficients, leaving (cells)."""
    u_new = np.zeros_like(u)
    leaving_new = np.zeros_like(leaving)
    for a in np.nonzero(geo["valid"])[0]:
        given = geo["deposit"][a].copy()
        for b, coupling in geo["faces"][a]:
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
    """The sun's fluence at `points` and its derivative along `direction`, blended across the spheres and over each
    sphere's cells as the view's march blends them (clouds/sphere_light.slang's `graph_fluence`)."""
    transport, spheres, first, each, valid = geo["transport"], geo["spheres"], geo["first"], geo["each"], geo["valid"]
    held = np.array([valid[first[i] : first[i] + each[i]].any() for i in range(len(spheres))])
    value, slope = np.zeros(len(points)), np.zeros(len(points))
    for start in range(0, len(points), chunk):
        pos = points[start : start + chunk]
        d = pos[:, None, :] - spheres[None, held, :3]
        rho = np.linalg.norm(d, axis=2)
        gap = rho - spheres[held, 3]
        outer = np.maximum(1.0 - (gap - gap.min(1)[:, None]) * transport, 0.0) ** 2
        at = spheres[None, held, :3] + d * np.minimum(1.0, SNAP_RADIUS * spheres[held, 3] / np.maximum(rho, 1e-30))[:, :, None]
        total_value, total_slope = np.zeros(len(pos)), np.zeros(len(pos))
        for column, i in enumerate(np.nonzero(held)[0]):
            cells = np.arange(first[i], first[i] + each[i])[valid[first[i] : first[i] + each[i]]]
            distance = np.linalg.norm(at[:, column, None, :] - geo["sites"][None, cells, :], axis=2)
            inner = np.maximum(1.0 - 0.5 * (distance - distance.min(1, keepdims=True)) * transport, 0.0) ** 2
            inner /= inner.sum(1, keepdims=True)
            for k, cell in enumerate(cells):
                values, gradients = basis(at[:, column] - geo["sites"][cell])
                total_value += outer[:, column] * inner[:, k] * (values @ u[cell])
                total_slope += outer[:, column] * inner[:, k] * ((gradients @ direction) @ u[cell])
        value[start : start + chunk] = total_value / outer.sum(1)
        slope[start : start + chunk] = total_slope / outer.sum(1)
    return value, slope


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump", type=Path)
    parser.add_argument("--cos-zenith", type=float, required=True)
    parser.add_argument("--azimuth", type=float, required=True, help="degrees")
    parser.add_argument("--extinction", type=float, required=True, help="per metre")
    parser.add_argument("--cell-depth", type=float, default=CELL_DEPTH, help="the config's graph_cell_depth where its graph_cells_cut is on")
    parser.add_argument("--exchange", choices=("through", "walls"), default="through", help="the config's graph_exchange")
    parser.add_argument("--sweeps", type=int, default=512, help="of the NumPy solve")
    args = parser.parse_args()
    raw = args.dump.read_bytes()
    count, cell_count = (int(v) for v in np.frombuffer(raw[:8], "<u4"))
    spheres = np.frombuffer(raw[8 : 8 + 16 * count], "<f4").reshape(count, 4).astype(np.float64)
    rows = np.frombuffer(raw[8 + 16 * count :], "<f4").reshape(cell_count, CELL_VALUES + 2 * UNKNOWNS, 4).astype(np.float64)
    cells, given, solved = rows[:, :CELL_VALUES], rows[:, CELL_VALUES : CELL_VALUES + UNKNOWNS], rows[:, CELL_VALUES + UNKNOWNS :]
    transport = (1.0 - common.droplet_mean_cosine()) * args.extinction * common.METRES_PER_UNIT

    geo = build(spheres, transport, common.sun_direction(args.cos_zenith, args.azimuth), args.exchange == "through", args.cell_depth)
    assert len(geo["volume"]) == cell_count, f"{len(geo['volume'])} cells here, {cell_count} in the dump"
    u, leaving = solve(geo, args.sweeps)
    relative = lambda got, want: np.abs(got - want).sum() / np.abs(want).sum()
    print(f"{count} spheres, {cell_count} cells, {int(geo['valid'].sum())} solved, {sum(len(f) for f in geo['faces']) // 2} faces, {sum(len(s[0]) for s in geo['surface'] if s is not None)} exposed points")
    # The sun's numbers of a cell's rows: its field's coefficients, and the light leaving its points.
    field = lambda rows: np.concatenate([rows[:, :4, 0], rows[:, 5, :3], rows[:, 6, :3]], 1)
    # What the deposit alone gives them: the host has each cell's equations solved.
    alone = np.einsum("cjk,ck->cj", geo["inverse"], geo["deposit"])
    alone_leaving = np.array([0.0 if surface is None else 0.5 * (surface[0] @ row).mean() for surface, row in zip(geo["surface"], alone)])
    print(f"cells: volume {relative(cells[:, 0, 3], geo['volume']):.2e}; the deposit alone: value {relative(field(given)[:, 0], alone[:, 0]):.2e}, "
          f"slope {relative(field(given)[:, 1:4], alone[:, 1:4]):.2e}, second order {relative(field(given)[:, 4:], alone[:, 4:]):.2e}, "
          f"leaving {relative(given[:, 4, 0], alone_leaving):.2e}")
    print(f"sun: value {relative(field(solved)[:, 0], u[:, 0]):.2e}, slope {relative(field(solved)[:, 1:4], u[:, 1:4]):.2e}, "
          f"second order {relative(field(solved)[:, 4:], u[:, 4:]):.2e}, leaving {relative(solved[:, 4, 0], leaving):.2e}")
    print(f"sun's value, mean: dump {solved[:, 0, 0].mean():.4f}, here {u[:, 0].mean():.4f}; sky's: {solved[:, 0, 1:].mean(0)}")


if __name__ == "__main__":
    main()
