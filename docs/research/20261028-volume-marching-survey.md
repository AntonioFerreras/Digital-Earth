# Volume marching in the field: survey for the cloud bench

What renderers in production, in games and in research do to march voxel media fast, set
against where the bench's approximation spends its time. The bench's facts come from
`docs/research/20261022-cloud-bench.md` (What more volumes cost); everything else is
cited. Speedups quoted here are the sources' own, on their data and hardware.

## Where the bench spends its time

- The march towards the sun is about 80% of the approximation: the WDAS half at scale
  2.5 takes 2.6 ms per sample without it against 10.9 with it.
- Per cloud pixel the WDAS half takes 40 view steps and 1510 density reads towards the
  sun, about 37 per view step. Each sun march walks majorant cells of 32 voxels, steps at
  least a voxel, and stops at optical depth 6.
- Spiky clouds pay twice: a cell of `hd_cloud_1` averages 0.26 of its largest voxel
  (WDAS half 0.71), and the steps are paced by that largest voxel.
- Large, thin clouds lose cache locality: the cumulonimbus field reads less than the
  WDAS half per pixel and takes nearly as long.
- Empty space is not the cost: a far volume costs the approximation about 1%, and the
  walks already skip cells whose majorant is zero.

## 1. Sun transmittance: caches instead of a march per step

Every shipped real-time voxel-cloud renderer found avoids a full shadow march per view
step.

- **Guerrilla, Nubis³** (Schneider, SIGGRAPH 2023 Advances, "Nubis Cubed").
  - Voxel clouds; a 256×256×32 grid over the 512×512×64 density grid of 8 m voxels,
    so cells of 16 m, holds "summed density for some samples" towards the sun, and a
    summed ambient density.
  - The slides show it feeding the multiple scattering and ambient terms, as
    exp(−summed density × k) with k remapped by sun angle and depth in the cloud. The
    direct light keeps "a second ray-march". A secondary write-up says the first two
    light samples are marched live and the rest read from the grid; the slides do
    not say so.
  - It costs 0.1–0.2 ms every 8 frames and cut the cloud render by 40%. With the
    adaptive steps of section 3, three scenes went from 10, 12 and 10 ms to 2.2, 4.0
    and 4.0 ms.
- **Unreal Engine 5, Heterogeneous Volumes**: a dense lighting cache, at the volume's
  resolution over `LightingDownsampleFactor` (default 2), capped at 1024×1024×512.
  - Mode 2, the default, caches in-scattering, which forces an isotropic phase. Mode 1,
    transmittance, is marked deprecated.
  - It is rebuilt every frame (`HeterogeneousVolumesLiveShadingPipeline.usf`,
    `HeterogeneousVolumes.cpp`, EpicGames/UnrealEngine release branch).
  - Its shadow step is 2 times its view step, which is about half a voxel.
- **Light-space maps.**
  - **Beer shadow maps** store front depth, mean extinction and maximum optical depth
    (Hillaire, SIGGRAPH 2016 and 2020 PBS courses). UE's cloud shadow map uses one.
    They are exact only for a homogeneous medium behind the front.
  - **AVSM** (Salvi et al., EGSR 2010) needs 8–12 nodes per texel to be close.
  - **Fourier opacity maps** and **transmittance function maps** ring at sharp density
    rises. MPC dropped TFMs for dense pyroclastic clouds (DigiPro 2012).
  - **Moment-based maps** (Peters 2016; Münstermann et al. 2018) are bounded but loose
    for continuous density.
  - None resolves self-shadow at voxel scale inside a cloud.
- **Building τ for every voxel.**
  - **A light-aligned (sheared) grid, one thread per light ray**, each a serial prefix
    sum of trilinear density reads, costs about one read per light-grid cell. It leaves
    a single resample error at lookup, with no accumulation.
  - **A slice-by-slice sweep on the world grid**, τ_k = bilerp(τ_{k−1}) + σΔs, is
    bandwidth-bound and simple. It diffuses numerically when the sun's per-slice shift
    is fractional, up to about 15 voxels after 900 slices at half a voxel per slice.
  - The epipolar methods (Baran et al. 2010; Chen et al. 2011, 1D min-max mipmaps)
    assume a homogeneous medium and do not apply.
- **Near field exact, far field cached.** Optical depth is additive:
  τ(p) = τ_march(p, p + Kℓ) + τ_cache(p + Kℓ).
  - The live march keeps sharp self-shadow at the skin, where a trilinear τ lookup
    leaks or darkens.
  - The cached remainder is read where integration has already smoothed it.
  - Relatives: Nubis³'s grid beside its live light march, and HZD's five near cone
    samples plus one far (Schneider 2015).
- **Interpolate τ, not T**: exp(−mean τ) ≥ mean exp(−τ), so τ errs bright at edges, and
  T reproduces the footprint's mean. Both encodings should be checked.
- **The bench already bakes a related texture**: `bake_sun_reach` stores the least
  optical depth to the sun per depth cell, a lower bound the bake uses to skip work. A τ
  cache is that bake made exact and finer.

## 2. How the march's steps are paced

The approximation paces steps by the cell's largest density:
dt = clamp(0.25 (1 + depth) / majorant, 1 voxel, max). That makes spiky cells costly.

- **Production criterion: a cell's majorant optical depth near 1.**
  - RenderMan splits octree nodes while (max − min) · diagonal > 1/ln 2 = 1.44. It
    aims at one density read per segment and runs complex shots over 30% faster
    ("Elemental", SIGGRAPH 2023 Talks; Fong et al., "Production Volume Rendering",
    SIGGRAPH 2017 course §6.8).
  - Cycles 5.0 uses the same split with extrema baked on a 128³ grid
    (`intern/cycles/bvh/octree.cpp`).
  - The bench's 32-voxel cells towards the sun are far coarser than this.
- **Kutz et al. 2017** (Table 2, thick cloud): octree depth 1, 4, 8 and 16 took 106 G,
  22.8 G, 2.96 G and 2.49 G density reads. Traversal time rose from 64 s to 916 s, and
  depth 8–10 was the best trade.
- **pbrt-v4**: 16³ majorant grids for grid media and 64³ for NanoVDB. The book finds
  64–256 cells per side best. The trilinear filter's support is covered by one voxel of
  padding.
- **Pace by the residual or the mean, with a fixed sample count.**
  - **Kettunen et al. 2021** ("An unbiased ray-marching transmittance estimator", TOG):
    - It is jittered equidistant marching about 90% of the time. Samples are
      M = ⌈∛((0.015+τ̄)(0.65+τ̄)(60.3+τ̄))⌉ for the segment's (majorant − minorant)
      optical depth τ̄: 14 samples at τ̄ = 6.
    - Samples are warped along the ray by the means of 8³ super-voxels.
    - At equal reads it has 16 times less variance than ratio tracking; its biased
      form has 31 times less MSE.
  - **Jackknife transmittance** (Peters, SIGGRAPH Asia 2025):
    - Two jittered optical-depth estimates X0 and X1 give
      T = cos(|X0−X1|/2) · exp(−(X0+X1)/2), which removes the Jensen bias of exp(−X).
    - It takes a fixed 2×10 samples per ray, placed by RMS(μ − μ_min) over 16³ cells.
    - On a cloud: 42 ms against 69 for ratio tracking.
    - Random sample counts cost SIMD coherence; fixed counts do not.
  - Cycles 5.0's shadow rays march k = round((max − min) · L) samples per merged
    segment, with the same random number in every pixel, to keep the GPU's lanes
    together.
- **Clipping density** (the bench's `density_max`) is the biased cousin of progressive
  null tracking (Misso et al., SIGGRAPH 2023). Kutz et al. report variance rising
  abruptly with non-bounding majorants in trackers.

## 3. View-march shortcuts in shipped engines

- **Nubis³ adaptive steps**: step = max(SDF distance, max(1, 0.08 √distance)) + jitter.
  Density and light are evaluated only where the SDF is negative. This is the 6.1 →
  2.2 ms step above. The SDF is stored as BC1 beside the density.
- **HZD 2015**:
  - Cheap samples until cloud is found, then a step back and full samples.
  - Light samples go cheap once alpha passes 0.3, which made the shader 2× faster.
  - Quarter-resolution tracing that updates 1 of 16 pixels per frame was 10× faster or
    more.
- **RDR2** (Bauer, SIGGRAPH 2019 Advances): one extinction sample towards the sun for
  cloud lighting, plus an ESM cloud shadow map; half-resolution tracing at 1 ray per
  2×2 tile, with reprojection.
- **UE Volumetric Cloud**:
  - 10 shadow samples spaced on x² over 15 km;
  - 96 view samples, up to 768;
  - tracing at quarter resolution with a bilateral upsample.
- **Frostbite 2016**: 4 shadow samples, each at a constant multiple of the previous
  distance, with temporal jitter and an exponential moving average.
- **Volumetric ReSTIR** (Lin, Wyman, Yuksel, TOG 2021): marching a half-resolution
  BC4 mip, one mip voxel per step, took 140 ms to 49 ms for its resampling pass. Mip 3
  bought little more.

## 4. Grids: sparse, shared, hierarchical

- **Dense 3D textures beat sparse trees when the data fits.**
  - NanoVDB with software trilinear filtering ran 5–26% slower than dense CUDA 3D
    textures, WDAS 24.2 against 25.4 fps (arXiv 2504.04564, 2025).
  - Its authors kept a uniform macrocell min/max grid with a 3D DDA: a hierarchical
    VDB DDA showed diminishing returns.
  - This matches the bench's own result: bricks, then 8-bit dense.
- **Shallow and wide wins on GPUs.**
  - VDB's 8³ leaves and 16³/32³ internals (Museth, TOG 2013).
  - GVDB's large bricks with small upper levels ("Programming Guide 1.1").
  - Arbore et al. 2024: three levels of 8³ beat deep SVOs and DAGs.
  - fVDB's HDDA beat a dense bitfield DDA 1.5–3× (arXiv 2407.01781), but only on
    narrow-band surfaces in large empty domains.
  - Swapping a NeRF occupancy grid for VDB with HDDA gained 12% (arXiv 2404.10272).
- **Empty-space distance.**
  - Chebyshev distance maps (Cohen & Sheffer 1994; Deakin & Knackstedt 2019, 2020) are
    reported about 2× faster than octree and SparseLeap skipping (Rauter et al.,
    VIS 2024).
  - Nubis³'s SDF does the same job inside its march.
  - The gain is in empty space, which the bench rarely pays for.
- **Hardware ray tracing gives no win on cloud data.**
  - "Beyond ExaBricks" (CGF 2024, RTX 4090): a majorant grid walked by DDA beat the
    same grid in an RTX BVH on the cloud dataset, 20.8 against 18.1 and 62.1 against
    36.6 fps. RTX won on small objects in large empty domains.
  - AMD's BlockWalk (SIGGRAPH Asia 2021, Vulkan ray queries) gained about 5% once
    sampling dominated.
- **Different voxel sizes: keep them.**
  - ExaBricks (Wald et al., TVCG 2021) keeps each AMR level's native resolution under
    one shared structure of regions. Each region lists the bricks that overlap it and
    steps at its finest cell width.
  - Resampling every cloud to the WDAS half's 0.42 voxel would multiply the
    cumulonimbus field's voxels by (3.4/0.42)³ ≈ 530.
  - The structure worth sharing is the majorant grid, not the density.
- **Sparse residency.**
  - Vulkan's standard 3D sparse tiles are 64×32×32 for 8-bit texels, too coarse for
    clouds whose 16³ bricks are 11–33% occupied.
  - UE's sparse volume textures use a 16³ tile atlas with a page table.
  - Software indirection costs a dependent read, as the bench measured.
- **Cache locality.** Swizzling thread-group IDs so that neighbouring groups share
  footprints gave 47% and an L2 hit rate of 63% → 86% in NVIDIA's example ("Optimizing
  compute shaders for L2 locality using thread-group ID swizzling"). It is a candidate
  for the cumulonimbus's locality loss.
- **NanoVDB quantization** to 2–16 bits made rendering 10–30% faster, read as the
  workload being memory-bound (Museth, SIGGRAPH 2021 Talks).

## Applied to the bench

Ranked by expected gain on the measured profile. All of these are proposals, none is
built.

1. **A sun optical-depth volume with an exact near march.**
   - Rebuilt only when the sun or a volume moves. The bench's sun is static between
     drags, so unlike UE it need not rebuild per frame.
   - Light-aligned over the union of the boxes, so that shadows between clouds come
     for free, at half the finest voxel or coarser, in fp16.
   - Each view step marches K coarse cells live, then reads τ once.
   - Target: from about 37 reads per view step to about 2K + 1, on 80% of the frame.
   - Risks: memory at fine resolution, the seam at K, oblique-sun resampling.
   - Validation: the single scattering term against the current march at axis-aligned,
     45°, generic and grazing suns, then the reference.
2. **Pace steps by a cell's mean or RMS density, with its largest kept as a guard.**
   - A second channel beside the majorant, used by the view march and the sun march's
     near part.
   - Answers the spiky clouds directly: hd_cloud_1's steps are paced by a largest
     density about four times its mean.
   - Fixed counts per segment, as Kettunen et al. and Peters size them, keep the warp's
     lanes in step.
   - Biased, as the march already is; checked against the reference as the cap was.
3. **Finer cells for the sun's walk**: 8³ or 16³ instead of 32³, or cells split to a
   majorant optical depth near 1. This is cheap to try on its own, and folds into 1
   once the far part is cached.
4. **Thread-group swizzling**: a cheap experiment for the cumulonimbus's cache
   locality.
5. **A shared majorant grid over the boxes**, density kept at each volume's native
   voxel, ExaBricks-style. It removes the overlap branch and the per-box walks. It
   gains little in time on single clouds, so it waits on the many-volume scenes
   needing it.

Not recommended for the bench:
- hardware-RT space skipping;
- deeper hierarchies or VDB trees;
- resampling every cloud to one voxel size;
- sparse residency.
Each targets empty space or memory, not the bench's cost.
