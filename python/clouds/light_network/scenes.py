"""scenes.py PRESET OUT_DIR NAME COUNT SPP [--seed N] [--low-sun SHARE] [--cos-zenith LOW HIGH] [--backlit SHARE] [--sizes TIMES] [--no-billows] [--bench KEY=VALUE ...] [--preset-at EXTINCTION ...]: writes COUNT configs of skies of
clouds for `earth render --jobs OUT_DIR/NAME.zon --out-samples`, each the preset with a sky, a sun, an extinction, cloud
sizes and a camera of its own, so that a network fitted to their samples has seen every light and view the bench takes;
with --preset-at, the preset itself at those extinctions instead."""

import argparse
import math
import re
from pathlib import Path

import numpy as np

# src/viewer/Panel.zig's `bench_extinctions`' range, per metre, the bench's own two the most often.
EXTINCTIONS = (0.05, 0.07, 0.1, 0.1, 0.14, 0.2, 0.2, 0.28, 0.4)
PLANET_RADIUS_M = 6371e3


def edit(text, key, value, count=1):
    pattern = r"(\." + key + r" = )[^,{}\n]+"
    assert len(re.findall(pattern, text)) >= count, key
    return re.sub(pattern, lambda found: found.group(1) + str(value).strip(), text, count=count)


def add(text, key, value):
    anchor = re.search(r"\.sky_seed = [^,]+,", text).group(0)
    return text.replace(anchor, f"{anchor}\n        .{key} = {value},")


def varied(preset, rng, low_sun_share, backlit_share, sizes, cos_zeniths=None):
    text = edit(preset, "extinction", rng.choice(EXTINCTIONS))
    low_sun = rng.random() < low_sun_share
    text = edit(text, "cos_zenith", rng.uniform(*cos_zeniths) if cos_zeniths else rng.uniform(0.03, 0.3) if low_sun else rng.uniform(0.3, 1.0))
    azimuth = rng.uniform(-180.0, 180.0)
    text = edit(text, "azimuth_degrees", azimuth)
    text = edit(text, "sky_seed", int(rng.integers(1, 9999)))
    text = edit(text, "sky_time_s", rng.uniform(0.0, 3600.0))
    text = add(text, "sky_coverage", rng.uniform(0.3, 0.9))
    text = add(text, "sky_size_min", sizes * rng.uniform(0.4, 1.0))
    text = add(text, "sky_size_max", sizes * rng.uniform(2.0, 5.0))
    text = edit(text, "scale", rng.uniform(0.7, 1.6))
    altitude = rng.uniform(200.0, 4500.0)
    pitch = math.radians(rng.uniform(-30.0, 30.0) + (12.0 if altitude < 1800.0 else -12.0 if altitude > 3200.0 else 0.0))
    yaw = rng.uniform(0.0, 2.0 * math.pi)
    if rng.random() < backlit_share:
        # src/viewer/Config.zig's `BenchSun.direction`: the sun lies towards (sin azimuth, ., cos azimuth).
        yaw = math.pi / 2 - math.radians(azimuth) + math.radians(rng.uniform(-40.0, 40.0))
    position = (rng.uniform(-5000.0, 5000.0), PLANET_RADIUS_M + altitude, rng.uniform(-5000.0, 5000.0))
    forward = (math.cos(pitch) * math.cos(yaw), math.sin(pitch), math.cos(pitch) * math.sin(yaw))
    text = re.sub(r"\.position = \.\{[^}]+\}", ".position = .{ %r, %r, %r }" % position, text, count=1)
    text = re.sub(r"\.forward = \.\{[^}]+\}", ".forward = .{ %r, %r, %r }" % forward, text, count=1)
    return edit(text, "vertical_fov_degrees", rng.uniform(30.0, 70.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset")
    parser.add_argument("out_dir")
    parser.add_argument("name")
    parser.add_argument("count", type=int)
    parser.add_argument("spp", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--low-sun", type=float, default=0.3, help="the share of scenes whose sun is within 17 degrees of the horizon")
    parser.add_argument("--cos-zenith", type=float, nargs=2, help="every scene's sun drawn evenly between these cosines of its zenith angle, in place of --low-sun")
    parser.add_argument("--backlit", type=float, default=0.0, help="the share of scenes whose camera looks within 40 degrees of the sun's bearing")
    parser.add_argument("--sizes", type=float, default=1.0, help="how many times larger the sky's clouds are drawn")
    parser.add_argument("--no-billows", action="store_true", help="the spheres' plain union")
    parser.add_argument("--bench", nargs="*", default=[], help="the bench's settings in every scene, as KEY=VALUE, e.g. sky_shapes=.cumulus")
    parser.add_argument("--preset-at", type=float, nargs="*")
    args = parser.parse_args()
    out = Path(args.out_dir)
    preset = Path(args.preset).read_text().replace(".view = .approximation", ".view = .coverage")
    if args.no_billows:
        billowy = re.search(r"\.cloud_billows = \.\{[^}]+\}", preset).group(0)
        preset = preset.replace(billowy, billowy.replace("true", "false"))
    for setting in args.bench:
        key, value = setting.split("=", 1)
        preset = edit(preset, key, value) if re.search(r"\." + key + r" = ", preset) else add(preset, key, value)
    rng = np.random.default_rng(args.seed)
    texts = [edit(preset, "extinction", e) for e in args.preset_at] if args.preset_at else [varied(preset, rng, args.low_sun, args.backlit, args.sizes, args.cos_zenith) for _ in range(args.count)]
    jobs = []
    for index, text in enumerate(texts):
        stem = out / f"{args.name}_{index:03d}"
        stem.with_suffix(".zon").write_text(text)
        jobs.append(f'    .{{ .config = "{stem}.zon", .out = "{out}/{args.name}.png", .spp = {args.spp}, .out_samples = "{stem}.elns", .samples_seed = {args.seed * 1000 + index} }},')
    (out / f"{args.name}.zon").write_text(".{\n" + "\n".join(jobs) + "\n}\n")


if __name__ == "__main__":
    main()
