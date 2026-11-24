# Testing

## Unit tests

```sh
pixi run zig build test
```

## The sphere-graph solve

The cloud bench's sphere-graph light's solve (`shaders/modes/cloud_bench_spheres.slang`)
is checked against the same solve in NumPy: `earth render --out-graph`
dumps the spheres, their cells as the host measured them and the unknowns as the
last frame left them, and `python/clouds/sphere_graph_solve.py` rebuilds all of it
from the spheres alone, in float64, and prints how far the dump's lie from it. The
config must hold one unturned procedural cloud and `diffuse_light = .sphere_graph`,
and a few frames let the sweeps converge:

```sh
./zig-out/bin/earth render --config my_settings.zon --bench-view approximation --spp 24 --out-graph graph.f32
pixi run -e py python python/clouds/sphere_graph_solve.py graph.f32 \
    --cos-zenith 0.766083 --azimuth 64.9907 --extinction 0.1
```

The cells and, after 24 frames, the unknowns agree to float precision. A config with
`graph_cells_cut` on needs its `graph_cell_depth` passed as `--cell-depth`.
