// The sun's optical depths over the density's levels, which the MRPNN light's network
// for the sun reads (clouds/mrpnn.slang).

import clouds.bench_volume;
import clouds.mrpnn;
import shared.uniforms;

[format("r16f")]
RWTexture3D<float> bench_sun_depths_target;

// Texel `thread` of `bench_sun_depths`, zero where no volume's level holds it.
[shader("compute")]
[numthreads(4, 4, 4)]
void bake_sun_depths(uint3 thread: SV_DispatchThreadID)
{
    uint3 texels;
    bench_sun_depths_target.GetDimensions(texels.x, texels.y, texels.z);
    if (all(thread < texels))
        bench_sun_depths_target[thread] = max(texel_sun_depth(thread, bench.volume_count.x), 0.0);
}
