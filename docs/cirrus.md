# Cirrus in the cloud bench

Run `./zig-out/bin/earth view --config presets/cirrus.zon` for a mixed field
above scattered cumulus. To add the layer to another cloud bench preset,
enable **sky** and choose a **formation** under **cirrus**. The equivalent
config fields inside `.cloud_bench` are `.sky = true,` and `.cirrus = .mixed,`.

**Coverage** changes the area of sky where ice forms. **Density** changes how
opaque the existing ice looks. **Trail direction** rotates the field, **trail
length** stretches it along the flow, and **formation size** scales both
horizontal axes. **Formation seed** changes the pattern independently of the
cumulus seed. The showcase preset starts with zero wind. Increase **wind speed**
to see the clouds drift. The viewer advances `sky_time_s` while `sky_side`
is greater than zero.

## Formations

The links below open the photographs in the WMO International Cloud Atlas.
The first five choices model species. The last four model varieties, which
describe how the clouds are arranged. The viewer offers each as a separate
choice. In `mixed`, regions of filaments, hooks, tufts and dense patches blend
across the sky.

| Formation | What to look for |
| --- | --- |
| [Fibratus](https://cloudatlas.wmo.int/en/species-cirrus-fibratus-ci-fib.html) | Fine strands opening into broad translucent fans |
| [Uncinus](https://cloudatlas.wmo.int/en/species-cirrus-uncinus-ci-unc.html) | Hooked heads with long, curved fall streaks |
| [Spissatus](https://cloudatlas.wmo.int/en/species-cirrus-spissatus-ci-spi.html) | Dense banks with fibrous margins |
| [Floccus](https://cloudatlas.wmo.int/en/species-cirrus-floccus-ci-flo.html) | Small detached tufts shedding short trails |
| [Castellanus](https://cloudatlas.wmo.int/en/species-cirrus-castellanus-ci-cas.html) | Turrets rising from a shared base |
| [Radiatus](https://cloudatlas.wmo.int/en/varieties-cirrus-radiatus-ci-ra.html) | Long bands that appear to converge near the horizon |
| [Vertebratus](https://cloudatlas.wmo.int/en/varieties-cirrus-vertebratus-ci-ve.html) | Feathery ribs branching from a spine |
| [Intortus](https://cloudatlas.wmo.int/en/varieties-cirrus-intortus-ci-in.html) | Strands curving past one another |
| [Duplicatus](https://cloudatlas.wmo.int/en/varieties-cirrus-duplicatus-ci-du.html) | Two layers crossing at different heights |

## Rendering

The [ice shader](../shaders/clouds/cirrus.slang) samples a spherical shell
1.4 km thick, centered by default at 10.5 km. The shapes approximate
[wind shear acting on falling ice crystals](https://cloudatlas.wmo.int/en/physical-constitution-cirrus.html).
The shader reuses the cumulus noise texture and needs no extra voxel bricks.

The approximation composites the ice at a representative distance along
each ray. This can flatten overlapping layers when viewed edge-on. Wind
translates the field without simulating growth or dissipation.

### Light scattered by the ice

All formations use the same lighting model. The view march weights the
lighting point toward visible ice and measures how far the ice extends
along the ray. When the density is spread across separate layers, the
lighting point can fall in a gap. The shader then gives more weight to
an optical depth estimate from the view column.

Like the cumulus sun trace, `trace_ice_sun` integrates optical depth
once along each parallel sun ray. The ice has its own grid because its
thin shell sits well above the voxel cascades. The grid indexes rays by
the XZ position where sunlight enters the top of the spherical shell.
Each ray ends at the bottom of the shell. Its 25 R16F values store zero
at the entrance and the running depth after each of 24 equal intervals.
Intervals longer than 470 m use two density samples. The sample positions
vary between rays and along each ray to avoid repeated bands.

The grid spans 98.3 km at 256 m spacing. The 384 × 384 × 25 texture
uses 7.03 MiB before driver alignment. The approximation allocates it
on demand and releases it when switching to cirrus off or reference only.
The cache updates when the sun, ice settings, wind displacement or
10.24 km camera tile changes. Rotating the camera or changing cumulus
alone reuses the trace. Animated wind or sun can require a trace every
frame.

The camera resolves the short segment next to the lighting point with
one procedural sample and looks up the remaining depth. The join varies
with the blue-noise sun sample. At low sun, two neighbouring rays help
filter the depth. Their lookup distances shift along the rays to keep the
three samples near the same point in space. Sky lighting uses the same
cache. Near the grid boundary and where rays graze the shell, the shader
blends back to the procedural march of up to 32 km. That march uses
2–13 density samples for the camera and 2–7 for the probes. A grazing
sun ray may travel farther through ice or cross the layer again beyond
the tangent point. Five additional samples cover the remaining icy
segments, skipping the clear gap. For shadows on air above the layer,
the shader estimates both crossings from the same projected transmission.
When a ray enters the ice and misses its base, the projection integrates
from the tangent point to the sunward exit. This keeps grazing rays from
leaking sunlight into the air above a shadowed cloud.

Four octaves share that sun ray. The first uses the reference's two-lobe
phase function with a small correction for forward scattering. Each
additional order scales the sun optical depth by 0.33 and the phase
asymmetry by 0.41, starting from the mean cosine of the ice phase
function. The contribution depends on optical thickness, sun elevation
and viewing angle. At low sun the ice also attenuates the clear-air
diffuse term. The coefficients are empirical fits to spectral renders.
The sun shadow map still uses the original ice extinction. When a
camera-visible ice point has a sun ray crossing the lower cloud band,
it also receives the existing outer cascade's direct cumulus shadow.
Sky bakes omit this reverse shadow so they can run independently of
the current liquid trace.

### Earth shadow at sunrise and sunset

The cloud bench uses a 320 × 162 RGBA16F table (405 KiB) for sunlight
through the atmosphere. `bake_solar_disk` clips the solar disk against
the spherical horizon at each altitude and sun angle. It integrates
16 horizontal strips over the visible area. Each strip has its own
atmospheric column and 64 wavelength samples. The bake averages
transmission after extinction and weights strips by chord length.
The last two rows include the ground cosine for direct irradiance and
the estimate of scattered irradiance.

The approximation rebuilds the table when atmospheric properties change.
Moving the camera or sun reuses it. Cumulus, cirrus, sky lighting and
aerial perspective each use a filtered lookup. Shadow maps and sky probes
use the central direction of the sun. For camera-visible cirrus at low
sun, the fallback shadow march samples across the solar disk during
accumulation. This softens streaks cast by distant ice without adding
density samples. The diffuse sky correction at grazing
angles is an empirical fit to the path tracer. The reference continues
to sample directions on the solar disk independently.

In deep twilight the ice receives almost all its light from the sky. The
isotropic clear-air table includes the warm horizon even when the ice
above that horizon blocks it. `ice_skylight_gain` blends toward a bluer
estimate as the Sun approaches the local limb. Its colour follows the
atmosphere's relative Rayleigh coefficients and its intensity depends
on viewing direction and the air density at the height of the deck.
The attenuation uses vertical optical thickness so an oblique view of
a thin sheet does not darken it like a thick cloud. These weights are
fits to path-traced views. They affect camera and sky-probe lighting.

## Checking aerial perspective

With **sky** enabled, the bench reference traces the atmosphere, liquid
clouds, ice and Lambertian ground together. It shares the Earth path tracer's
spectral free flights, wavelength weighting, phase sampling and clear-air
column densities for direct sunlight. It samples the same ice density and
phase function as the approximation, tracking individual collisions in the
spherical layer and tracing sun rays through both cloud fields. It uses no
sky radiance table, multiple-scattering table, probes or cloud shadow maps.
Both bench views omit the visible solar disk.

In **split**, the reference accumulates on the left. Change **aerial
perspective**, **cloud shadows on air** or **spatial sky light** to compare
the approximation on the right without restarting the reference. Allow
many more samples for the sky than for the approximation. The bench bounce
limit counts all interactions, including air and ground.

### Long sight lines

The [air march](../shaders/clouds/air.slang) uses the same lighting calculation
for sky probes and the camera. It retains part of the forward aerosol lobe on
the ray and tapers that correction near the sun. The spare channel of the RGB
air table estimates how much light the ground returns as its albedo changes.
Above a procedural cloud field, tile occupancy gives a rough estimate of the
area reflecting sunlight back into the air.

At low sun angles, cloud shadows can reach the horizon. The approximation
keeps these shadows over longer distances and reduces diffuse light primarily
in the wavelengths that still reach the shadowed region in the direct beam.
These estimates are specific to the approximation.

## Approximate lighting below the ice

* Each sun shadow cascade has one extra RG16F slice. Its red channel holds
  direct transmission along the sun's rays. The bake reads the last
  cached depth where available and integrates the shell elsewhere.
  Cumulus, air and ground share this projection.
  The ground filter widens with the distance to the ice. Above the layer,
  only a sun ray that dips back into the shell receives an ice shadow.
* The green channel on two wide cascades stores a coarse estimate of how
  the incident irradiance changes under the ice. It uses 16 cosine-weighted
  sky directions per grid point. The ground and atmospheric multiple scattering
  share this approximation. **cloud shadows on air** controls these effects and
  the direct shadows on the ground and air.
* With spatial sky lighting, the 64 probe rays include light scattered and
  absorbed by cirrus. Each of the 42 sky nodes can become brighter or darker
  than clear sky. Probes store luminance, so the colour of extra scattered light
  is approximate. Without spatial sky lighting, the global sky includes cirrus.
* The view network still sees the original cumulus stencil and optical depths.
  Transmission scales the single-scatter beam and the network's sun contribution
  separately from skylight.

The shadow bake runs when the cloud layer, wind displacement, sun, atmosphere
or cascade layout changes. The extra slices stay allocated when cirrus is off,
but the bake is skipped. At the current bench settings the six 370 by 370
slices add 3.13 MiB of texture data.
