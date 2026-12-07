"""pack.py FILE.elns ...: each file's samples as FILE.npz, the reads about the points in half floats, and the .elns
removed: a tenth the samples' share of memory a scene."""

import sys
from pathlib import Path

import numpy as np

import samples as S

for path in sys.argv[1:]:
    s = S.Samples(path)
    np.savez(
        Path(path).with_suffix(".npz"),
        head=s.values[:, : S.HEAD],
        reads=s.values[:, S.HEAD :].astype(np.float16),
        sun=s.sun.astype(np.float32),
        sun_noise=s.sun_noise.astype(np.float32),
        sky=s.sky.astype(np.float32),
        unscattered=s.unscattered.astype(np.float32),
        parts=s.parts.astype(np.float32),
        transfer=s.transfer.astype(np.float32),
        sky_parts=s.sky_parts,
        sky_harmonics=s.sky_harmonics,
        irradiance=s.irradiance,
        sun_direction=s.sun_direction,
        extinction_per_metre=s.extinction_per_metre,
        metres_per_unit=s.metres_per_unit,
        paths=s.paths,
        **({} if s.view is None else {"view_sun": s.view_sun.astype(np.float32), "view_sun_noise": s.view_sun_noise.astype(np.float32), "view_sky": s.view_sky.astype(np.float32)}),
        **({} if s.view_transfer is None else {"view_transfer": s.view_transfer.astype(np.float32), "sky_nodes": s.sky_nodes}),
    )
    Path(path).unlink()
    print(f"{path}: {len(s.values)} samples")
