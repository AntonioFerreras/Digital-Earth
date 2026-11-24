"""Slices of the cloud bench's probe field, for intuition: the sun's light past its
first scatter at the probes, its fluence as intensity and its flux as arrows, under a
sun whose direction two sliders pick among the field's 64 bins, or how far that flux
runs down the fluence's gradient. The slice's axis and offset are picked in the window too.

The sums come from the probe cache (src/render/ProbeCache.zig), beside which the
renderer writes the probes' positions, <stem>.epos, whenever it stores the probes; a
cache without one needs the bench run once more with the probes on. The probes lie on
an adaptive lattice, so each slice is resampled from its nearest probes by inverse
distance, and masked where the cloud has no density. The flux is the direction the light
travels; its arrows show the flux over the fluence in the slice's plane, the field's
mean cosine there, so a long arrow is a strongly directed field. Up is +y.

Run: pixi run -e py python python/clouds/probe_slice.py cache/clouds/wdas_cloud_half.ecld \\
         --extinction 0.2 [--save slice.png]
"""

import argparse
import math
import struct
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.widgets import RadioButtons, Slider
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
from metrics import BIN_CENTRES  # noqa: E402

FIELD_MAGIC = b"EPROBE01"
FIELD_HEADER_BYTES = 76
FIELD_OTHER_BYTES = 48
SH_COUNT = 16
SUN_BIN_COUNT = 64
# One probe's sums: the sky's transfer and the sun's bins, four floats each.
PROBE_BYTES = (SH_COUNT + SUN_BIN_COUNT) * 16
# Grid points of a slice per voxel along each axis, and the arrows' spacing in them.
STEP_VOXELS = 2
ARROW_POINTS = 14
# An arrow is fully opaque from this mean cosine up, and never fainter than the minimum.
ARROW_FADE_COSINE = 0.5
ARROW_ALPHA_MIN = 0.25
# The nearest probes a slice's point averages, enough for the corners of a leaf.
NEIGHBOURS = 8
# Fluence below this share of the slice's brightest is shown as the floor on the log scale.
LOG_FLOOR = 2.0**-12
AXES = "xyz"
# Of each slice axis, the two shown: across, then up.
PLANE = {"x": ("z", "y"), "y": ("x", "z"), "z": ("x", "y")}
FICK_LABEL = "cosine between the flux and minus the fluence's gradient (1: down the gradient, as Fick's law has it)"


def read_header(path: Path, magic: bytes, layout: str, names: tuple) -> dict:
    with open(path, "rb") as f:
        raw = f.read(64)
    if raw[:8] != magic:
        raise SystemExit(f"{path}: not {magic.decode()}")
    values = struct.unpack(layout, raw[8 : 8 + struct.calcsize(layout)])
    header, at = {}, 0
    for name, width in names:
        header[name] = values[at] if width == 1 else np.array(values[at : at + width])
        at += width
    return header


def read_cloud(path: Path) -> dict:
    """The .ecld's header and its density, (z, y, x) f16 (src/assets/CloudVolume.zig)."""
    cloud = read_header(path, b"ECLOUD02", "<3I I 3I f 3f 3I", (("size", 3), ("cell", 1), ("cells", 3), ("voxel", 1), ("min_corner", 3), ("distance_size", 3)))
    cloud["density"] = np.memmap(path, "<f2", "r", 64, tuple(cloud["size"][::-1]))
    return cloud


def field_header(path: Path) -> dict | None:
    """A probe cache's key, walks and probe count, or None where the file is not one."""
    with open(path, "rb") as f:
        raw = f.read(FIELD_HEADER_BYTES)
    if len(raw) < FIELD_HEADER_BYTES or raw[:8] != FIELD_MAGIC:
        return None
    names = (("format", 1), ("dense", 1), ("budget", 1), ("depth_ratio", 1), ("grid_size", 4), ("grid_min", 4), ("extinction", 1), ("bounce_limit", 1), ("options", 1), ("walks", 1), ("others", 1))
    values = struct.unpack("<3I f 4I 4f f 3I I", raw[8:])
    header, at = {}, 0
    for name, width in names:
        header[name] = values[at] if width == 1 else np.array(values[at : at + width])
        at += width
    listed = FIELD_HEADER_BYTES + header["others"] * FIELD_OTHER_BYTES
    rest = path.stat().st_size - listed
    header["caps"] = rest % PROBE_BYTES // 4
    header["sums_offset"] = listed + 4 * header["caps"]
    header["count"] = (rest - 4 * header["caps"]) // PROBE_BYTES
    return header


def find_field(cache: Path, cloud: dict, extinction: float) -> tuple[Path, dict]:
    """The cache's field over the cloud alone at `extinction` with the most walks."""
    best = None
    for path in sorted(cache.glob("*.eprb")):
        header = field_header(path)
        if header is None or header["others"] != 0:
            continue
        if not (np.array_equal(header["grid_size"][:3], cloud["size"]) and np.allclose(header["grid_min"][:3], cloud["min_corner"]) and math.isclose(header["extinction"], extinction, rel_tol=1e-6)):
            continue
        if best is None or header["walks"] > best[1]["walks"]:
            best = (path, header)
    if best is None:
        raise SystemExit(f"{cache}: no probe field over this cloud alone at extinction {extinction}")
    return best


class Field:
    """A probe cache's sun bins and the probes' positions, in voxels of the cloud."""

    def __init__(self, path: Path, header: dict, cloud: dict):
        count = header["count"]
        positions_path = path.with_suffix(".epos")
        if not positions_path.exists():
            raise SystemExit(f"{positions_path} missing: run the bench once with the probes on so that the renderer stores the probes' positions")
        positions = np.fromfile(positions_path, "<f4").reshape(count, 4)[:, :3]
        self.positions = (positions - cloud["min_corner"]) / cloud["voxel"]
        sums = np.memmap(path, "<f4", "r", header["sums_offset"], (count, SH_COUNT + SUN_BIN_COUNT, 4))
        self.bins = sums[:, SH_COUNT:, :]
        self.walks = header["walks"]
        self.tree = cKDTree(self.positions)

    def sun(self, bin_index: int) -> tuple[np.ndarray, np.ndarray]:
        """Fluence and flux per unit irradiance from a sun in the bin, as
        modes/cloud_bench_probes.slang's `to_fluence` takes the bins' sums."""
        sums = np.asarray(self.bins[:, bin_index, :], np.float64) * (SUN_BIN_COUNT / self.walks)
        return sums[:, 0], sums[:, 1:]


def sun_bin(cos_zenith: float, azimuth_degrees: float) -> int:
    """The bin whose centre lies nearest the sun: up is +y, the azimuth turns from +x
    towards +z (bench_volume.slang's `sky_uv`)."""
    sin_zenith = math.sqrt(max(1.0 - cos_zenith * cos_zenith, 0.0))
    azimuth = math.radians(azimuth_degrees)
    direction = np.array([sin_zenith * math.cos(azimuth), cos_zenith, sin_zenith * math.sin(azimuth)])
    return int(np.argmax(BIN_CENTRES @ direction))


def fick_agreement(phi: np.ndarray, flux: np.ndarray, gradient: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float]:
    """How far the flux runs down the fluence's gradient, as Fick's law F = -D grad phi
    has it in the diffusive regime: the cosine between the two at each point, NaN where
    not `valid` or where either is zero, and its fluence-weighted mean."""
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = -(flux * gradient).sum(-1) / (np.linalg.norm(flux, axis=-1) * np.linalg.norm(gradient, axis=-1))
    cosine = np.where(valid, cosine, np.nan)
    weight = np.where(np.isfinite(cosine), phi, 0.0)
    mean = float(np.nansum(cosine * weight) / weight.sum()) if weight.sum() > 0.0 else math.nan
    return cosine, mean


class Slice:
    """One plane of the grids: the axis, the offset in voxels, the grid points in
    voxels, (points, 3), and where among them the cloud is."""

    def __init__(self, axis: str, offset: int, cloud: dict):
        self.axis = AXES.index(axis)
        self.across, self.up = (AXES.index(a) for a in PLANE[axis])
        size = cloud["size"]
        self.offset = min(max(offset, 1), size[self.axis] - 2)
        across = np.arange(0, size[self.across], STEP_VOXELS)
        up = np.arange(0, size[self.up], STEP_VOXELS)
        self.shape = (len(up), len(across))
        grid = np.empty((len(up), len(across), 3))
        grid[..., self.across] = across[None, :] + 0.5
        grid[..., self.up] = up[:, None] + 0.5
        grid[..., self.axis] = self.offset + 0.5
        self.points = grid.reshape(-1, 3)
        self.inside = self.plane(cloud["density"], self.offset)[::STEP_VOXELS, ::STEP_VOXELS] > 0.0
        self.extent = (0, size[self.across], 0, size[self.up])

    def plane(self, grid: np.ndarray, offset: int) -> np.ndarray:
        """The grid's plane at `offset` along the axis, as (up, across)."""
        index = [slice(None)] * 3
        index[2 - self.axis] = offset
        plane = np.asarray(grid[tuple(index)], np.float64)
        # The grid is (z, y, x): the plane's rows are the higher of the remaining axes.
        return plane if self.up > self.across else plane.T

    def resample(self, field: Field) -> tuple[np.ndarray, np.ndarray]:
        """Each point's nearest probes and their inverse-distance weights."""
        distance, index = field.tree.query(self.points, NEIGHBOURS)
        weight = 1.0 / np.maximum(distance, 0.5) ** 2
        return index, weight / weight.sum(-1, keepdims=True)

    def fit_gradient(self, positions: np.ndarray, values: np.ndarray, index: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """The gradient of the probes' `values` at each point, (rows, columns, 3) per
        voxel: the slope of the plane fitted by least squares to the point's nearest
        probes with their resampling weights, so that the gradient is taken at the
        probes' own spacing, where a difference over the grid's step would read the
        resampling's bumps as the field's. The fit is about the probes' weighted
        centroid, so that nearest probes all in one plane leave the slope across it
        zero instead of trading it against the fit's constant."""
        neighbours = positions[index]
        offsets = neighbours - (neighbours * weight[..., None]).sum(1, keepdims=True)
        about = values[index] - (values[index] * weight).sum(1, keepdims=True)
        weighted = offsets * weight[..., None]
        moment = np.einsum("nki,nkj->nij", weighted, offsets)
        slope = np.einsum("nij,nj->ni", np.linalg.pinv(moment), np.einsum("nki,nk->ni", weighted, about))
        return slope.reshape(self.shape + (3,))


def draw_arrows(axes, arrows: np.ndarray, inside: np.ndarray, spacing: int, cell: float, fade: bool) -> None:
    """Every `spacing`th point's arrow of `arrows` (rows, columns, 2) inside the cloud,
    as a unit arrow spanning the spacing so that its direction reads wherever the field
    is, faded towards transparent as its length, a mean cosine, falls, when `fade`."""
    rows, columns = np.mgrid[spacing // 2 : arrows.shape[0] : spacing, spacing // 2 : arrows.shape[1] : spacing]
    picked = arrows[rows, columns]
    length = np.linalg.norm(picked, axis=-1)
    shown = inside[rows, columns] & np.isfinite(length) & (length > 0.0)
    unit = picked / np.where(length > 0.0, length, 1.0)[..., None]
    alpha = np.clip(length / ARROW_FADE_COSINE, ARROW_ALPHA_MIN, 1.0) if fade else np.ones_like(length)
    colors = np.zeros(length.shape + (4,))
    colors[..., :3] = 1.0
    colors[..., 3] = np.where(shown, alpha, 0.0)
    axes.quiver((columns + 0.5) * cell, (rows + 0.5) * cell, unit[..., 0], unit[..., 1], color=colors.reshape(-1, 4), angles="xy", scale_units="xy", scale=1.0 / (spacing * cell), width=0.0025, headwidth=4)


class Viewer:
    def __init__(self, cloud: dict, field: Field, title: str):
        self.cloud, self.field = cloud, field
        self.figure, self.axes = plt.subplots(figsize=(13, 8))
        self.figure.subplots_adjust(left=0.2, bottom=0.2, right=0.88, top=0.93)
        self.figure.suptitle(title)
        self.image = None
        self.colorbar_axes = self.figure.add_axes([0.9, 0.2, 0.015, 0.73])
        self.quiver = None
        self.contour = None
        self.slice = None
        self.samples = None
        self.controls()
        self.draw()

    def controls(self):
        size = self.cloud["size"]
        self.axis = RadioButtons(self.figure.add_axes([0.02, 0.8, 0.12, 0.1]), AXES, active=2)
        self.layer = RadioButtons(self.figure.add_axes([0.02, 0.62, 0.14, 0.15]), ("fluence + flux", "flux vs gradient"))
        self.scale = RadioButtons(self.figure.add_axes([0.02, 0.45, 0.12, 0.1]), ("log2", "linear"))
        self.intensity = RadioButtons(self.figure.add_axes([0.02, 0.33, 0.12, 0.1]), ("fluence", "|flux|"))
        self.offset = Slider(self.figure.add_axes([0.25, 0.1, 0.65, 0.03]), "offset (voxels)", 1, size.max() - 2, valinit=size[2] // 2, valstep=1)
        self.cos_zenith = Slider(self.figure.add_axes([0.25, 0.06, 0.65, 0.03]), "sun cos zenith", -1.0, 1.0, valinit=0.766)
        self.azimuth = Slider(self.figure.add_axes([0.25, 0.02, 0.65, 0.03]), "sun azimuth (deg)", -180.0, 180.0, valinit=65.0)
        for control in (self.axis, self.layer, self.scale, self.intensity):
            control.on_clicked(lambda _: self.draw())
        for control in (self.offset, self.cos_zenith, self.azimuth):
            control.on_changed(lambda _: self.draw())
        self.note = self.figure.text(0.02, 0.28, "", fontsize=9, va="top")

    def current_slice(self) -> Slice:
        axis = self.axis.value_selected
        offset = int(self.offset.val)
        if self.slice is None or self.slice.axis != AXES.index(axis) or self.slice.offset != min(max(offset, 1), self.cloud["size"][AXES.index(axis)] - 2):
            self.slice = Slice(axis, offset, self.cloud)
            self.samples = None
        return self.slice

    def draw(self):
        s = self.current_slice()
        inside = s.inside
        layer = self.layer.value_selected
        self.axes.clear()
        self.colorbar_axes.clear()
        bin_index = sun_bin(self.cos_zenith.val, self.azimuth.val)
        centre = BIN_CENTRES[bin_index]
        what = layer
        if self.samples is None:
            self.samples = s.resample(self.field)
        index, weight = self.samples
        fluence, flux = self.field.sun(bin_index)
        phi = (fluence[index] * weight).sum(-1).reshape(s.shape)
        f = (flux[index] * weight[..., None]).sum(1).reshape(s.shape + (3,))
        floor = np.nanmax(np.where(inside, phi, np.nan)) * LOG_FLOOR if np.any(inside) else 1.0
        # The flux over the fluence is a mean cosine, at most one; the probes'
        # noise takes it past that where the fluence is slight, and where the
        # fluence is below the floor it says nothing.
        with np.errstate(divide="ignore", invalid="ignore"):
            arrows = np.where(phi[..., None] > floor, f / phi[..., None], np.nan)
        length = np.linalg.norm(arrows, axis=-1, keepdims=True)
        arrows = np.where(length > 1.0, arrows / length, arrows)
        arrow_label = "arrows: flux direction (light's travel), fading as flux / fluence falls"
        if layer == "fluence + flux":
            flux_magnitude = self.intensity.value_selected == "|flux|"
            shown = np.where(inside, np.linalg.norm(f, axis=-1) if flux_magnitude else phi, np.nan)
            quantity = "|flux|" if flux_magnitude else "fluence"
            if self.scale.value_selected == "log2":
                shown = np.log2(np.maximum(shown, floor))
                label = f"log2 {quantity} per unit irradiance"
            else:
                label = f"{quantity} per unit irradiance"
            self.image = self.axes.imshow(shown, origin="lower", extent=s.extent, cmap="magma", interpolation="nearest")
            self.figure.colorbar(self.image, cax=self.colorbar_axes, label=label)
        else:
            agreement, mean = fick_agreement(phi, f, s.fit_gradient(self.field.positions, fluence, index, weight), inside & (phi > floor))
            self.image = self.axes.imshow(agreement, origin="lower", extent=s.extent, cmap="RdBu", norm=TwoSlopeNorm(0.0, -1.0, 1.0), interpolation="nearest")
            self.figure.colorbar(self.image, cax=self.colorbar_axes, label=FICK_LABEL)
            what = f"{layer}, fluence-weighted mean cosine {mean:.2f}"
        self.axes.contour(inside.astype(float), levels=[0.5], colors="white", linewidths=0.6, origin="lower", extent=s.extent)
        draw_arrows(self.axes, arrows[..., [s.across, s.up]], inside, ARROW_POINTS, STEP_VOXELS, True)
        sun_across, sun_up = centre[s.across], centre[s.up]
        length = 0.12 * (s.extent[1] - s.extent[0])
        start = (s.extent[1] - 1.5 * length, s.extent[3] - 1.5 * length)
        self.axes.annotate("", xy=(start[0] + length * sun_across, start[1] + length * sun_up), xytext=start, arrowprops={"arrowstyle": "->", "color": "yellow", "lw": 2})
        self.axes.text(start[0], start[1], "to sun", color="yellow", fontsize=9, ha="center", va="top")
        across, up = PLANE[AXES[s.axis]]
        self.axes.set_xlabel(f"{across} (voxels)")
        self.axes.set_ylabel(f"{up} (voxels)")
        self.axes.set_title(f"{what}, slice {AXES[s.axis]} = {s.offset}. {arrow_label}", fontsize=10)
        self.note.set_text(
            f"sun bin {bin_index} of {SUN_BIN_COUNT}\ncentre x {centre[0]:+.2f}\n y {centre[1]:+.2f}\n z {centre[2]:+.2f}\n\n{len(self.field.positions)} probes\n{self.field.walks} walks\n\nvoxel {self.cloud['voxel']:.3f} units"
        )
        self.figure.canvas.draw_idle()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cloud", type=Path, help="the volume's .ecld")
    parser.add_argument("--extinction", type=float, required=True, help="per metre at unit density, as the field was baked")
    parser.add_argument("--cache", type=Path, default=Path("cache/probes"))
    parser.add_argument("--save", type=Path, help="write the first view to this image instead of opening a window")
    args = parser.parse_args()

    cloud = read_cloud(args.cloud)
    path, header = find_field(args.cache, cloud, args.extinction)
    field = Field(path, header, cloud)
    viewer = Viewer(cloud, field, f"{args.cloud.stem} at {args.extinction} /m: {path.name}")
    if args.save:
        viewer.figure.savefig(args.save, dpi=110)
        print(f"{path} -> {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
