"""python sweep.py SCRATCH REF ROUNDS name:key=val,key=val ...  bakes each variant on view 00
and prints time, split-half sigma, error against REF, bias by decile; deletes its fields."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, 'python/validation'); import validate, metrics
S, ref, rounds = Path(sys.argv[1]), metrics.Field(Path(sys.argv[2])), sys.argv[3]
sky_truth = ref.sky_fluence(metrics.TEST_SKY); order = np.argsort(sky_truth); order = order[sky_truth[order] > 0]
base = None
for spec in sys.argv[4:]:
    name, _, rest = spec.partition(':')
    bench = {'probe_walks': rounds, 'probe_rounds_per_frame': '8'} | dict(kv.split('=') for kv in rest.split(',') if kv)
    cfg = validate.write_config(Path('tests/validation/views/view_00_sun3.zon'), bench, S / f'{name}.zon')
    b = validate.bake(cfg, S / f'{name}.eprb', S / f'{name}_half.eprb')
    f, h = metrics.Field(S / f'{name}.eprb'), metrics.Field(S / f'{name}_half.eprb')
    c, fm = metrics.convergence(h, f), metrics.field_metrics(f, ref)
    sky = f.sky_fluence(metrics.TEST_SKY)
    s = b['bake_ms'] / 1000
    eff = (1 / (c['sun_sigma_median'] ** 2 * s), 1 / (c['sky_sigma_median'] ** 2 * s))
    base = base or eff
    print(f"{name:>14}: {s:6.2f} s  sun sigma {c['sun_sigma_median']:.3f} sky sigma {c['sky_sigma_median']:.4f}"
          f"  eff sun {eff[0] / base[0]:5.2f}x sky {eff[1] / base[1]:5.2f}x | sun err {fm['sun_error_median']:.3f}"
          f" p90 {fm['sun_error_p90']:.3f} sky err {fm['sky_error_median']:.4f}  sky total {sky[order].sum() / sky_truth[order].sum():.4f}", flush=True)
    print("     sun ratio by decile:", " ".join(f"{r:.3f}" for r in fm['sun_ratio_by_decile']), flush=True)
    for path in S.glob(f'{name}*.eprb*'):
        path.unlink()
