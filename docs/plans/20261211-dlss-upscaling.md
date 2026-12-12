# DLSS Super Resolution for the cloud bench's approximation

The approximation would march at a fraction of the screen's pixels, each frame's rays
shifted by a sub-pixel jitter, and DLSS Super Resolution would rebuild the full image
from the frames it has seen. The reference path tracer keeps its full-resolution
accumulation. Frame generation is out of scope.

## Highlights

- **Integrate the raw NGX DLSS SDK, not Streamline.** Streamline ships Windows builds
  only. The NGX SDK ships Linux x86_64 libraries for Vulkan. The latest SDK is
  310.9.16 (2026-10-16). "DLSS 4.5" refers to Super Resolution presets L and M,
  added in 310.5.0 (2026-01-06).
- **Super Resolution, not Ray Reconstruction.** Ray Reconstruction denoises surfaces.
  It wants albedo, normals, roughness and specular hit distance, says nothing about
  participating media, and does not take a changing input size.
- **Cost:** about 0.41 ms a frame on a 4090 for preset M at 1080p output from a
  960×540 march (Performance mode), and 1.39 ms at 4K output.
- **Where it fits:** every world-space pass stays as it is: spheres, bricks, sun,
  light and network nodes. Only the screen passes change. The march and gather run at
  the render size, DLSS writes the display-size image, and Post reads that image.
- **The renderer has to start producing four things it has never had:**
  - a per-frame jitter of its view rays
  - step noise that changes every frame
  - a depth for each pixel
  - motion vectors, which need the previous frame's camera and how far the wind
    carried the clouds
- **Jitter, concretely:** shoot each ray through `texel + 0.5 − j` and hand DLSS `j`,
  with both in texel coordinates of the render-size image, `j` in [−0.5, 0.5], drawn
  from Halton(2, 3). This matches NVIDIA's own ray-generated path tracer (RTXPT). The
  SDK's development library has a jitter overlay to confirm the sign.

## What the renderer does today

These facts shape the plan. Paths are in this worktree.

- **One per-pixel resolution.** Every screen pass runs at the renderer's size: the
  window in the viewer, `--width/--height` headless. No render scale exists. The
  approximation's rays all go through pixel centres (`cloud_bench.slang:115-129`).
  Only the reference jitters, uniformly within the pixel.
- **Accumulation restarts on any change.** Moving the camera, editing a setting, or
  just the wind (`Viewer.zig:265` advances `sky_time_s` every frame when the sky is
  on) restarts both accumulations. So in the viewer the approximation is in practice
  one sample a frame, always.
- **The step noise freezes while things move.** `step_phases` shifts the blue-noise
  tile by the accumulated sample index. A restart every frame leaves that index at 0,
  so every frame repeats the same noise pattern.
- **The march already measures a depth.** `march_bricks` returns the coverage-weighted
  mean hit distance along the ray, or −1 where no cloud was hit. Aerial perspective
  and the view network use it; no pass stores it for the screen.
- **There is no surface.** The march ends at a black planet. Air and clouds are
  composited into one radiance in `through_air`, linear Rec.709 and unexposed, so it
  is already the HDR input DLSS wants.
- **Nothing remembers the previous frame:** no previous camera, no motion vectors, no
  temporal pass anywhere in the repo. The clouds move by a rigid drift along +x.
- **No texture read takes an implicit LOD.** Every cloud read is `SampleLevel(…, 0)`
  or `Load`, so DLSS's usual negative mip bias has nothing to act on.
- **GPU setup:**
  - slang-rhi `d825f48`, Vulkan on Linux, through the project's shim
    `lib/libearth_native.so`.
  - The shim exposes no native handles today. slang-rhi has everything needed:
    - `getNativeDeviceHandles`
    - `getNativeHandle` on textures and their default views
    - `ICommandEncoder::executeCallback`, which hands over the `VkCommandBuffer`,
      commits pending barriers before the call and invalidates bound state after it
    - `VulkanDeviceExtendedDesc` for extra instance and device extensions
  - Image rows are stored bottom-up (`bindings.slang:6-8`). Post flips them on
    display.

## How DLSS fits into a frame

```
world-space passes (unchanged)
  spheres → bricks → sun → light/network nodes
render size (W·s × H·s), jittered
  march / march: network / march: gather  → colour (rgba16f), depth (r32f), motion (rg16f)
display size (W × H)
  DLSS evaluate (inside executeCallback)  → upscaled colour (rgba16f, storage)
  resolve → Post (exposure, OpenDRT, sRGB) → image → swapchain / PNG
```

- **Approximation views** (`approximation`, `sphere_light`, `view_network`) go
  through DLSS.
- **The reference** stays at full resolution and keeps accumulating while everything
  is still.
- **The split and error views** then compare the reference against what DLSS
  actually shows. They are the quality gauge for every step below.
- **While upscaling, the approximation stops accumulating on our side.** DLSS's
  history does that job, while still and while moving alike.

## The inputs, one by one

**Colour**
- The march's radiance at the render size, linear, before exposure, with the
  `IsHDR` flag.
- rgba16f, provided the sun disk stays below fp16's 65504 in our units. Check this
  first; otherwise use rgba32f.

**Depth**
- Measured from the march's coverage-weighted hit distance `t` along the ray.
- Stored as the depth of an infinite reversed-Z projection: `n / (t · dot(dir, forward))`.
  Sky pixels (no cloud) get 0. Set the `DepthInverted` flag. `n` only has to be
  smaller than any cloud distance.
- r32f, because r16f is too coarse at the near end.

**Motion vectors**
- Pointing from the current texel to the previous one, in render-size texels, at
  render size (`MVLowRes`), computed from the unjittered pixel centre (`MVJittered`
  off). For each pixel:
  - **With cloud:** the point `P = camera + t·dir` was at `P − Δdrift` a frame ago.
    Project it with the previous camera.
  - **Without cloud:** treat the sky as infinitely far and rotate `dir` into the
    previous camera's basis. The air's look depends on position too, but a frame's
    camera move is small beside the atmosphere's scale.
- The host keeps the previous camera (basis, half-height, aspect) and passes the
  camera's move and the drift's change as deltas computed in f64. `camera_position`
  is f32 in metres from the planet's centre, about 0.5 m coarse, which would show
  as motion-vector noise on near clouds.
- **A pixel only partly covered by cloud gets one vector.** A setting chooses how.
  It starts with cloud motion where the cloud covers at least 25% of the pixel, sky
  motion below that.

**Exposure**
- DLSS blends its history in a tone-mapped space, so it has to know what brightness
  the image will be shown at.
- We hand DLSS our own exposure: the multiplier Post applies,
  `exp2(post.tone.x + ORIGINAL_ESTIMATOR_STOPS)` (`display.slang:33`), whether the
  viewer's auto exposure set it or the user did.
- A one-thread pass writes it each frame into a 1×1 r16f texture from Post's
  uniforms, so no upload is needed. `AutoExposure` stays off.
- The guide says preset L ignores the texture and always measures exposure itself.

**Jitter**
- Halton(2, 3), minus 0.5 on each axis, with a phase count of at least
  `8·(display/render)²`: 32 in Performance, 72 in Ultra Performance.
- Applied as described under Highlights, in texel coordinates of the image DLSS is
  given. The motion vectors share that coordinate system.

**Orientation**
- DLSS assumes texel [0, 0] is the top left. Everything is consistent in texel terms
  either way, but the model was trained on images with the sky up.
- The DLSS inputs are written top row first, and Post reads DLSS's output without
  its flip.

**Reset**
- `InReset` on a preset or view change, a teleport, a resize or a change of quality
  mode. A camera move or the wind blowing is not a reset.

**Noise**
- The approximation's step phases advance every frame (the frame index in place of
  the accumulated sample index), so that DLSS's history averages the step noise the
  way our accumulation does today.
- The phases keep the R4 shift used today. Super Resolution is not a denoiser, so
  how much of the noise it hides is something to judge in the viewer.

## Native integration

**SDK**
- Fetch NVIDIA/DLSS at v310.9.16 with CMake FetchContent, pinned by hash, in
  `native/CMakeLists.txt`.
- Link `lib/Linux_x86_64/libnvsdk_ngx.a` (with libstdc++ and libdl) into the shim.
- Install `libnvidia-ngx-dlss.so.310.9.16` into `lib/` beside the shim and point
  `PathListInfo` there:
  - the `rel` build by default
  - the `dev` build (watermark, overlays, hotkeys) behind a debug option
- Never commit the SDK (decision 2). A `-Ddlss` build option keeps builds
  without it working.

**Extensions**
- NGX names the Vulkan instance and device extensions it needs, but the device
  query needs a `VkInstance` and `VkPhysicalDevice` before slang-rhi has made
  either. Two ways to solve that:
  - **Recommended:** before creating the slang-rhi device, the shim creates a
    throwaway minimal `VkInstance`, finds the same adapter, asks
    `NVSDK_NGX_VULKAN_GetFeature{Instance,Device}ExtensionRequirements`, and passes
    the lists through `VulkanDeviceExtendedDesc` on `DeviceDesc.next`.
  - Creating the Vulkan device ourselves and handing slang-rhi
    `existingDeviceHandles` is the heavier alternative.
- slang-rhi already enables `VK_NVX_binary_import` and `VK_NVX_image_view_handle`
  when available. Those are the ones NGX has historically needed.

**Initialization**
- `NVSDK_NGX_VULKAN_Init_with_ProjectID`:
  - custom engine type
  - a fixed GUID-like project id; no NVIDIA application id is needed
  - a writable data directory, e.g. `~/.cache/earth/ngx`
  - `vkGetInstanceProcAddr` from `libvulkan.so.1` and the device's
    `vkGetDeviceProcAddr`
- Then check `SuperSampling_Available`, `NeedsUpdatedDriver` and `FeatureInitResult`.
  The shim reports the result and why. A machine without DLSS falls back to
  upscaling off.

**Feature**
- `NGX_DLSS_GET_OPTIMAL_SETTINGS` gives the render size for a quality mode. Create
  the feature at that size with the chosen preset per quality mode.
- Recreate it, after a `waitIdle`, on a resize, a quality change or a preset change.

**Evaluation**
- A new `en_cmd_dlss` records:
  - texture states (colour, depth and motion as shader resources; output as
    unordered access)
  - then `executeCallback`, whose callback builds `NVSDK_NGX_Resource_VK`s from the
    textures' `VkImage` and default `VkImageView`, and calls
    `NGX_VULKAN_EVALUATE_DLSS_EXT`
- slang-rhi records commands and replays them at submit, so the evaluation's
  parameters travel in the callback's copied `userData`.
- Textures need sampled usage for inputs and storage usage for the output. Our
  `shader_resource` and `unordered_access` flags map to those.

**Zig side**
- `en_dlss_*` in `earth_native.h`, wrapped in `src/gpu/`. An `Upscaler.zig` owned by
  `CloudBench`.
- Settings in `scene.zig`, with Panel combos (viewer only):
  - `upscaler: { off, dlss }`
  - `dlss_quality: { dlaa, quality, balanced, performance, ultra_performance }`,
    Balanced by default
  - `dlss_preset: { default, k, l, m }`

## Steps

Each step ends in a check before the next starts.

1. **NGX spike.** The shim initializes NGX on the device and prints the capability
   result and the optimal render sizes per quality mode. Nothing renders
   differently.
   - Check: the 4090 reports Super Resolution available in the viewer.
   - Done 2026-12-11 (branch `dlss`). `native/tests/test_dlss.c` on the 4090 (driver
     595.71.05) reports Super Resolution available. Render sizes at 1080p: DLAA
     1920×1080, Quality 1280×720, Balanced 1114×626, Performance 960×540, Ultra
     Performance 640×360. At 4K: 2227×1253 Balanced, 1920×1080 Performance.
   - NGX looks for `libnvidia-ngx-dlss.so.*` beside the shim, so the build copies it
     there in the build tree as well as in the install. Without it, NGX reports
     FeatureNotFound (`0xbad00004`).
   - The SDK archive is 718 MB. A worktree built with
     `FETCHCONTENT_FULLY_DISCONNECTED` points `FETCHCONTENT_SOURCE_DIR_DLSS_SDK` at an
     unpacked copy instead.
2. **Render size split.** Screen passes run at a render size from a new uniform.
   `camera_direction` and the gather use it, and Post stays at display size. With
   upscaling off, a render scale scales the march with a plain bilinear stretch.
   - Check: at scale 1, images are bit-identical to today.
   - Done 2026-12-11. A `render scale` slider (⅓ to 1, under the bench's view)
     sets `CloudBenchUniforms.render`. The reference keeps its own sums at the
     image's size, so changing the scale restarts only the approximation.
     `camera_direction` takes the size of the image it maps pixels from. The resolve
     stretches the approximation with a bilinear that leaves out zero-weight texels,
     so at scale 1 it reads each texel alone.
   - Bit identity could not be measured: the bench itself differs run to run.
     Two runs of the base build differ in ~400k of 920k pixels, even in the
     preview, which only marches the bricks, and even when every brick is filled
     every frame. On the H100 (1280×720, 8 spp, the sky preset in split view, with
     the view network, without its averaged points, and the preview), the new
     build's difference from the base equals the base's own run-to-run difference,
     in both halves. With this preset, the sphere light and the octaves fail
     before and after (`binding.buffer is NULL`).
3. **Jitter and per-frame noise.** Halton jitter in every approximation ray
   (`approximation_main`, sphere light, view network, gather, `light_point`'s rebuilt
   direction). The frame index keys the step phases while upscaling.
   - Check: at scale 1 with jitter, our own accumulation of a still frame converges
     to an anti-aliased image within the noise of the reference.
   - Done 2026-12-11. A `jitter` checkbox under `render scale`, off by default. The
     host hands the shaders the frame's offset of the rays from their pixels' centres
     (`CloudBenchUniforms.jitter`). The offset is the Halton (2, 3) point less a half,
     cycling over 8 phases for each image pixel a render pixel covers. The host also
     hands a noise key (`render.z`): the frame count while jittering, else the
     accumulated samples as before. Toggling the jitter restarts the approximation
     only.
   - H100, the sky preset's approximation at 1280×720 and 64 spp: with the jitter
     off, the image matches the previous build within its run-to-run noise (mean
     relative difference 2.61e-3 against a floor of 2.59e-3). Against the
     unjittered approximation at 2× size, box-filtered down, the jitter cuts the
     error on the 5% sharpest-edged pixels from 1.85e-2 to 1.68e-2 and leaves the
     rest the same. The cumulus edges are soft, so there is little aliasing to
     remove. A side-by-side crop shows the jittered edges as smooth as the
     target's.
4. **Depth and motion.** The march writes depth and motion. The host passes the
   previous camera and the drift's change, and the inputs are written top row first.
   New views `depth` and `motion` show them.
   - Check in the viewer, panning by hand, first with the wind still and then with
     it blowing fast: a `reprojection error` view warps the previous frame's colour
     by the motion vectors and shows its difference from the current frame. It
     should be dark on the sky and on cloud bodies, with residuals only at cloud
     edges and on refreshed brick slabs.
   - Done 2026-12-11, not yet checked in the viewer. The march kernels write
     their hit distance to `bench_depth`. The host passes the previous frame's camera
     basis and the camera's move against the clouds (its f64 step from `Renderer`, less
     the sky's drift since the previous frame) in `CloudBenchUniforms`.
     `motion_of` projects each unjittered pixel centre with the previous camera: a
     cloud point if the pixel's coverage reaches `motion cloud coverage` (0.25), else
     the sky's direction. The new `depth`, `motion` and `reprojection` views show
     them; depth and motion are shown at unit exposure.
   - H100, a still camera: the default image is unchanged (2.61e-3 against a floor of
     2.59e-3), motion is zero to within 2e-4 pixels, and the nearest cloud reads
     about 4.3 km. The panning check, with the wind still and blowing, is left to the
     viewer.
5. **DLSS evaluate.** The approximation views go through DLSS, with the settings and
   reset rules above. Use the `dev` library first:
   - The jitter overlay (Ctrl+Alt+F12) shows the sequence in range and with enough
     phases.
   - Jitter debug mode (Ctrl+Alt+F6) converges a still scene to native sharpness.
   - The motion-vector overlay is clean on the sky.
   - On Linux, Ctrl+Alt+F-keys switch virtual terminals. Remap them in
     `~/ngx/settings.ngxconfig` first.
   - Built 2026-12-11. `en_dlss_feature_create` and `en_cmd_dlss` run NGX inside
     slang-rhi's `executeCallback`. Creation blocks on its own command list;
     evaluation copies plain image handles into the list, and a failure surfaces on
     the next call. DLSS clears its output, so the output also needs copy-destination
     usage.
   - `upscale_inputs_main` writes this frame's colour (rgba16f, clamped at the half
     float's maximum), reversed depth with the near plane a bench unit away, and
     motion, all top row first, plus the exposure texel from Post's stops. The resolve
     reads `bench_upscaled` flipped. The approximation stops accumulating on our side.
   - The feature is made anew for a new quality, preset or size, and its history
     resets with it. Beyond that it resets only on a cut: another view, atmosphere,
     set of named clouds, or sky of a new size or seed. Resetting on any approximation
     restart (the first build) reset it on every sun drag and slider move. The guide
     keeps resets for scene transitions and warns they cause flicker (§3.13).
   - Ghosting on the sky where a cloud passes (2026-12-11, in the viewer). The guide
     confirms the sky inputs (§3.6, §3.8): far depth is 0 when inverted, and the sky's
     motion comes from rotation alone. In the sky preset, 12% of cloud pixels have
     coverage between 1% and 25%. Below `motion cloud coverage` they get the sky's
     motion and depth, and DLSS dilates motion by about a pixel only, so that fringe
     moves with the sky. Lowering the setting towards 0 tests this.
   - Defaults since (the user's call): `motion cloud coverage` 0, any cloud moving
     with the cloud, and preset M. The guide takes the exposure texture for presets J
     and K only, so with M DLSS measures exposure itself.
   - Jitter handed to NGX is the negative of the rays' offset (x right, y down), per
     the plan. That sign is still to be confirmed with the development library's
     jitter overlay. `-DEN_DLSS_DEV=ON` installs that library in place of the release
     one.
   - `native/tests/test_dlss.c` on the 4090 with validation on: a Balanced 1080p
     feature upscales a constant 0.5 grey to 0.499 to 0.5 over two evaluations, with
     no validation errors.
   - Viewer: `upscaler` (off / dlss), `dlss quality` (Balanced) and `dlss preset`
     under the bench's view; render scale and jitter show only with the upscaler off.
     The laps show `dlss` apart from the march.
6. **Judge in the viewer.**
   - Look: split and error views against the reference for presets K, L and M at
     Quality and Performance, still and in motion, with the wind still and blowing
     fast.
   - The viewer's GPU laps show march ms and DLSS ms separately. Timing runs stay
     native, without DLSS.
7. **Write it up** under `docs/research/`.

## Risks

- **Brick refreshes are invisible to motion vectors.** A refreshed slab of kept
  bricks changes the clouds' shape in a step. DLSS sees new content where its
  history says otherwise, which shows as lag or ghosting on those rows. The wind
  makes it constant.
- **Translucency:**
  - Thin cloud over sky moves two ways at once, and one motion vector cannot
    describe both.
  - The coverage-weighted depth can sit in empty space between two layers.
  - One public report already shows DLSS grid artifacts on Unreal's volumetric fog.
- **Noise:** Super Resolution may smear step noise into crawling blotches instead of
  averaging it, especially in Performance mode.
- **Tooling:** NGX refuses RenderDoc captures. DLSS exists only in the viewer on the
  local 4090.

## Decisions (2026-12-11)

1. **DLSS is a viewer feature on the local 4090 only.** Timing runs, on the H100 and
   on the 4090 alike, march natively without DLSS. There are no headless DLSS flags,
   and a machine without NGX simply has no DLSS option.
2. **Licence.** The repository is public on GitHub and has no licence file. That
   makes it all-rights-reserved, not open source, so the SDK's clause against
   open-source licensing does not apply today.
   - Either way, only our own glue code lives in the repository. CMake fetches the
     SDK at build time from NVIDIA's repository, and the headers, static library and
     `.so` are never committed.
   - This keeps the code safe under any licence chosen later. Bevy's `dlss_wgpu`
     (MIT/Apache) works the same way, with the user supplying the SDK.
3. **Motion for partly covered pixels:** options to try, as a setting. First, cloud
   motion where the cloud covers at least 25% of the pixel, sky motion below that.
4. **Step noise:** the R4 shift of the blue-noise phases, advanced every frame.
5. **Quality mode:** Balanced by default, with a viewer setting for the others.
   Each mode's per-axis scale and march size for each output size:

   | mode | per axis | pixels | 1080p | 1440p | 4K |
   | --- | --- | --- | --- | --- | --- |
   | DLAA | 1.0 | 100% | 1920×1080 | 2560×1440 | 3840×2160 |
   | Quality | 1/1.5 | 44% | 1280×720 | 1707×960 | 2560×1440 |
   | Balanced | 1/1.724 | 34% | ~1114×626 | ~1485×835 | ~2227×1253 |
   | Performance | 1/2 | 25% | 960×540 | 1280×720 | 1920×1080 |
   | Ultra Performance | 1/3 | 11% | 640×360 | 853×480 | 1280×720 |

   NGX's optimal-settings query gives the exact sizes.
6. **DLSS stays on while still.** The approximation never accumulates on our side
   while upscaling.
7. **Wind:** the first checks run with the wind still, then with it blowing fast.
   Real cloud motion will be slow.
8. **No scripted camera.** The motion checks are done by hand in the viewer.
9. **Orientation:** the inputs are written top row first, an internal detail.
10. **Exposure:** DLSS gets our own exposure value (preset L ignores it).
11. **SDK at build time:** the standard pattern. CMake fetches it from NVIDIA's
    repository, and nothing of it is committed.

## Sources

- NGX DLSS SDK and releases: <https://github.com/NVIDIA/DLSS>, <https://github.com/NVIDIA/DLSS/releases>
- *DLSS Programming Guide*, rev. 310.6.0 (31 March 2026), the latest the repo carries:
  - §3.4 resource states
  - §3.6 motion vectors
  - §3.7 jitter
  - §3.8 depth
  - §3.9–3.10 exposure
  - §3.12 presets
  - §8 debug overlays
- *DLSS-RR Integration Guide*, rev. 08 (June 2026)
- DLSS 4.5 announcement:
  <https://www.nvidia.com/en-us/geforce/news/dlss-4-5-dynamic-multi-frame-gen-6x-2nd-gen-transformer-super-res/>
- Streamline releases, Windows only: <https://github.com/NVIDIA-RTX/Streamline/releases>
- RTXPT's jitter and sky-motion conventions (`Rtxpt/Sample.cpp`,
  `PathTracerHelpers.hlsli`, `DonutBridgeCommon.hlsli`): <https://github.com/NVIDIA-RTX/RTXPT>
- slang-rhi `d825f48`: `include/slang-rhi.h`, `src/vulkan/vk-command.cpp`
  (`cmdExecuteCallback`)
