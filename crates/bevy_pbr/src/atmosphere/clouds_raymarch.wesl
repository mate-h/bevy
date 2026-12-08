// Dedicated low-resolution volumetric cloud raymarch (design.md §1.2, roadmap step 1b).
//
// Traces 1 of every 2x2 half-res pixels per frame (checkerboard order from `view.frame_count`,
// RDR2 slides 51-55); `clouds_reconstruct.wesl` fills the rest from reprojected history.
// Runs at a fraction of the view resolution (half res by default) as its own compute pass, so the
// cloud cost is decoupled from `render_sky` and from the atmosphere `AtmosphereMode`.
// Outputs:
// - `out_clouds` RGBA16F: rgb = cloud in-scattered luminance (pre-exposed, *without* aerial
//   perspective), a = cloud transmittance (wavelength independent).
// - `out_clouds_depth` R32F: transmittance-weighted cloud distance in meters (FB16 §5.9.1, eq. 21),
//   0 when the ray sees no cloud. `render_sky` applies aerial perspective once at this distance.

import bevy_render::maths::{PI, ray_sphere_intersect};
// Per-sample cloud lighting (sun, multiple scattering, ambient), shared with the environment probe.
import package::atmosphere::cloud_lighting::{
    cloud_sample_lighting, CLOUD_LIGHT_FULL, cloud_phase, sample_sky_irradiance,
};
import package::atmosphere::{
    bindings::{atmosphere, settings, view, lights, atmosphere_lut_sampler, cloud_field_sdf, cloud_shadow_map, medium_density_lut},
    bruneton_functions::{ray_intersects_ground, sample_transmittance_lut_segment, sample_transmittance_lut_segment_tau_red, distance_to_top_atmosphere_boundary},
    functions::{
        uv_to_ray_direction, uv_to_ray_direction_unjittered, uv_to_ndc, ndc_to_camera_dist, get_view_position,
        sample_transmittance_lut, sample_multiscattering_lut, sample_sky_view_lut, direction_world_to_atmosphere, sample_cloud_shadow_map, cloud_shadow_frame, cloud_shadow_ground_uv, cloud_shadow_optical_depth, cloud_far_transmittance,
        hg_phase, cloud_mie_phase, CLOUD_MIE_MEAN_COS, CLOUD_MIE_G_HG, CLOUD_MIE_G_D, CLOUD_MIE_ALPHA, CLOUD_MIE_W_D, sample_aerial_view_lut, raymarch_atmosphere_jittered, sample_density_lut, sample_scattering_lut,
        ABSORPTION_DENSITY, SCATTERING_DENSITY, stbn_vec3, stbn_static, GOLDEN_RATIO_FRAC,
    },
    clouds::{
        cloud_layer_segment, get_cloud_medium_density_coarse, near_camera_reshape,
        get_cloud_medium_density_lod, cloud_mip_from_distance, get_cloud_scattering_coeff, cloud_step_scatter_od,
        get_cloud_absorption_coeff, cloud_density_context, cloud_layer, cirrus_slant_optical_depth, CIRRUS_SLICES,
        cloud_field_uvw, cloud_field_voxel_m, CLOUD_FIELD_EXTENT_M, CLOUD_FIELD_RES_Z,
        cloud_profile_lut, CLOUD_PROFILE_TYPE_ROWS, CLOUD_SCHEME_ROW,
        cloud_column_at, CloudColumn, cloud_coarse_from_column, cloud_shape_from_column, CLOUD_USE_NOISE_SHAPE,
        cloud_field_frame_xz, cloud_far_grid_cell, cloud_far_grid_texel, cloud_far_grid_tag,
        CLOUD_FAR_GRID_RES_Z, CLOUD_FAR_GRID_CELL_M, cloud_shadow_lod, CLOUD_SHADOW_WARP_A,
        voxel_cloud_sdf, VOXEL_SDF_UNKNOWN, cloud_droplet_extinction_factor,
    },
};

@if(MULTISAMPLED_DEPTH)
@group(0) @binding(13) var depth_texture: texture_depth_multisampled_2d;
@else
@group(0) @binding(13) var depth_texture: texture_depth_2d;
@group(0) @binding(26) var out_clouds: texture_storage_2d<rgba16float, write>;
@group(0) @binding(27) var out_clouds_depth: texture_storage_2d<r32float, write>;

const CLOUD_DIST_UNKNOWN: f32 = 1e9;
// SDF empty-space skip safety margin in voxels: the windowed EDT is exact only to ~1 voxel and
// trilinear filtering of a distance field under-/over-shoots by up to ~1 voxel (Hart 1996 sphere
// tracing needs a conservative bound), plus 0.5 voxel for the coarse-density seed threshold.
const CLOUD_SDF_SKIP_MARGIN_VOXELS: f32 = 2.5;
// Far empty-space grid (cloud_field.wesl `far_grid`): r = 1 where the cell is clear, g its tag.
@group(0) @binding(61) var cloud_far_grid: texture_3d<u32>;

/// Distance along the ray from p to where it leaves p's far-grid cell, if that cell is certainly
/// clear (and was built for this world cell); 0 otherwise. Cells are boxes in the cloud frame's
/// x/z (a translation of atmosphere space) and spherical slabs of the layer, here planar over a
/// cell (the shell's curvature lifts it ~0.2 m over 1.5 km).
fn cloud_far_leap(p: vec3<f32>, r_p: f32, ray_dir: vec3<f32>) -> f32 {
    let xz = cloud_field_frame_xz(p);
    let cell = cloud_far_grid_cell(xz);
    let dz = (cloud_layer.cloud_layer_end - cloud_layer.cloud_layer_start) / f32(CLOUD_FAR_GRID_RES_Z);
    let slab = clamp(i32(floor((r_p - cloud_layer.cloud_layer_start) / dz)), 0, CLOUD_FAR_GRID_RES_Z - 1);
    let v = textureLoad(cloud_far_grid, vec3<i32>(cloud_far_grid_texel(cell), slab), 0).rg;
    if (v.x != 1u || v.y != cloud_far_grid_tag(cell)) {
        return 0.0;
    }
    let d = ray_dir.xz;
    let lo = vec2<f32>(cell) * CLOUD_FAR_GRID_CELL_M;
    let to_x = select(lo.x + CLOUD_FAR_GRID_CELL_M, lo.x, d.x < 0.0) - xz.x;
    let to_z = select(lo.y + CLOUD_FAR_GRID_CELL_M, lo.y, d.y < 0.0) - xz.y;
    let t_x = select(1e30, to_x / d.x, abs(d.x) > 1e-6);
    let t_z = select(1e30, to_z / d.y, abs(d.y) > 1e-6);
    let mu_p = dot(ray_dir, p) / r_p;
    let r_lo = cloud_layer.cloud_layer_start + f32(slab) * dz;
    let to_r = select(r_lo + dz, r_lo, mu_p < 0.0) - r_p;
    let t_r = select(1e30, to_r / mu_p, abs(mu_p) > 1e-6);
    return max(min(min(t_x, t_z), t_r), 0.0);
}

/// Nubis Cubed GetVoxelCloudDistance: signed distance (m, negative inside) from the coarse SDF
/// (cloud_field.wesl). Outside the grid: CLOUD_DIST_UNKNOWN. Positive distances are capped by
/// the distance to the grid's side so clouds beyond the grid are never skipped over.
fn cloud_distance(p: vec3<f32>, cam: vec3<f32>) -> f32 {
    let uvw = cloud_field_uvw(p, textureLoad(cloud_field_sdf, vec3(0), 0).ba);
    if (any(uvw.xy < vec2(0.0)) || any(uvw.xy > vec2(1.0))) {
        return CLOUD_DIST_UNKNOWN;
    }
    let d = textureSampleLevel(cloud_field_sdf, atmosphere_lut_sampler, saturate(uvw), 0.0).r;
    let border = min(min(uvw.x, 1.0 - uvw.x), min(uvw.y, 1.0 - uvw.y)) * CLOUD_FIELD_EXTENT_M;
    return select(d, min(d, border), d > 0.0);
}

// Hard caps for the first version of the pass; these become `VolumetricCloudSettings` (design §3.3).
// Step budgets: `settings.cloud_max_steps` (VolumetricCloudSettings::max_steps, 96 at MEDIUM)
// per ray, and this many times more for rays inside the layer (1024 at MEDIUM).
const CLOUD_IN_LAYER_STEP_RATIO: f32 = 1024.0 / 96.0;
// Distance-adaptive step (Nubis3): near + far_offset · dist / 16384.
const CLOUD_STEP_NEAR_M: f32 = 40.0;
const CLOUD_STEP_FAR_OFFSET_M: f32 = 220.0;
const CLOUD_STEP_FAR_REF_M: f32 = 16384.0;
// Near the camera the step is a fixed fraction of the distance (like exponential froxel slices):
// a constant 40 m step at 100 m puts a cloud into a few translucent slices whose spacing is a
// large fraction of the view distance, and they slide visibly as the camera moves (crawl).
// Floor: the detail-noise texel (the density has no finer structure to sample).
const CLOUD_STEP_REL: f32 = 0.1;

/// View-ray step length (m) at distance `t`.
fn cloud_view_step(t: f32) -> f32 {
    let far = CLOUD_STEP_NEAR_M + CLOUD_STEP_FAR_OFFSET_M * clamp(t / CLOUD_STEP_FAR_REF_M, 0.0, 8.0);
    let floor_m = max(cloud_layer.detail_noise_scale, 1.0) / 128.0;
    var step = min(far, max(CLOUD_STEP_REL * t, floor_m));
    // Step-size convergence (audit 24 validation).
    @if(ATM_DBG_STEP_DIV2) { step *= 0.5; }
    @if(ATM_DBG_STEP_DIV4) { step *= 0.25; }
    @if(ATM_DBG_STEP_DIV16) { step *= 0.0625; }
    return step;
}
// Nubis Cubed near/far jitter split (Schneider, Advances 2023, voxel ray-marcher slide:
// `jitter_offset = distance_from_camera < 250.0 ? animated_hash : static_hash`; talk 2:22:20:
// the jitter "switches from an animated jitter close by to a static one far away to reduce
// under sampling artifacts without making distant clouds shimmer"). Samples nearer than this
// take the per-frame blue noise, which the reconstruction's history averages; beyond it a
// frame-independent blue noise of the screen pixel, so the distant quadrature error is a fixed
// pattern rather than shimmer. The 250 m is N3's value (its view steps are 8 % of the distance,
// close to the 10 % `CLOUD_STEP_REL` here, so the step lengths it was chosen for match).
const CLOUD_JITTER_ANIMATED_MAX_M: f32 = 250.0;

/// The view-march jitter for a sample at distance `t`: `animated` (per frame) within
/// `CLOUD_JITTER_ANIMATED_MAX_M`, `static_j` (per screen pixel, frame-independent) beyond.
fn cloud_march_jitter(t: f32, animated: f32, static_j: f32) -> f32 {
    return select(static_j, animated, t < CLOUD_JITTER_ANIMATED_MAX_M);
}

// In-cloud view steps longer than this take `settings.cloud_step_samples` density samples
// (VolumetricCloudSettings::step_samples). Shorter steps are near the camera, where the
// density changes little within one.
const CLOUD_STEP_SUB_MIN_M: f32 = 100.0;
const CLOUD_FINE_EMPTY_TO_COARSE: u32 = 10u;
const CLOUD_COARSE_DENSITY_EPS: f32 = 0.0005;
// Grazing rays enter a 1.5-4 km shell ~140-230 km away, so keep the horizon covered.
const CLOUD_MIN_TRANSMITTANCE: f32 = 0.01;
// Lit samples recorded per ray for lighting after the march (99 % of rays have at most 6; the
// march stops below CLOUD_MIN_TRANSMITTANCE); further ones are lit like the last.
const CLOUD_LIT_SAMPLES: u32 = 6u;
// The lit samples live in threadgroup memory, one slot per invocation of the 8x8 group
// (`[k][local_invocation_index]`, so a SIMD group's accesses to one k are contiguous): as a
// private array they were 24 floats live through the whole view march, part in registers, part
// on the stack, and set the march loop's register budget (spills, bevy-sgl.1). 6 KB per group.
var<workgroup> lit_samples: array<array<vec4<f32>, 64>, CLOUD_LIT_SAMPLES>;

// Cloud-entry refinement (bevy-20n.14; `ATM_DBG_NO_ENTRY_REFINE` turns it off). A long fine
// step (0.1-1.8 km beyond a few km) that enters a cloud from empty space puts its one sample a
// static-jittered fraction of the step past the body's surface, and lighting it there starts the
// light march up to a step deep: distant clouds came out dull (lit/shadow 1.97 vs 2.55 against a
// 16x finer march, legacy preset) and grainy, the per-pixel jitter's pattern showing through.
// The entry's lit sample is moved to the surface instead: bisection over the step before it (the
// previous fine sample, or the coarse step back, was empty), then the step's mean scattering
// depth below it (`cloud_step_scatter_od(sigma_t dt) / sigma_t`, ~1 / sigma_t for the usual
// opaque far step), never deeper than the old sample. Only the lighting position moves: the
// step's optical depth, its in-scatter weight and the depth stay those of the jittered sample,
// so the transmittance estimator is untouched. Done after the march (in the lighting loop, on
// entries flagged by a negative view optical depth), so the march loop keeps its registers.
// Blended in over 2-4 km: nearer clouds are bit-identical. Front view vs that march (NO_TAA, band
// relRMSE blurred, legacy / fair_weather): 0.133 / 0.104 without; with 0, 1, 2, 4, 8 bisection
// steps 0.100 / 0.094, 0.096 / 0.092, 0.090 / 0.097, 0.094 / 0.100, 0.093 / 0.100 (most of the
// gain is moving the light off the jittered sample at all; lighting at the surface itself, without
// the scattering depth, 0.108 / 0.123). Two steps resolve a quarter step (<= 450 m).
const CLOUD_ENTRY_REFINE_START_M: f32 = 2000.0;
const CLOUD_ENTRY_REFINE_FULL_M: f32 = 4000.0;
const CLOUD_ENTRY_REFINE_ITERS: u32 = 0u;

/// The view march's fine density at p (one sample, as in the march loop).
fn cloud_view_density(p: vec3<f32>, mip: f32) -> f32 {
    let r_p = length(p);
    if (CLOUD_USE_NOISE_SHAPE) {
        let in_shell = r_p >= cloud_layer.cloud_layer_start && r_p <= cloud_layer.cloud_layer_end;
        return select(0.0, cloud_shape_from_column(cloud_column_at(r_p, p), mip) * cloud_layer.cloud_density, in_shell);
    }
    return get_cloud_medium_density_lod(r_p, p, mip);
}

/// Distance at which to light an entry sample recorded at `t` (density > 0, the step before it
/// empty): see CLOUD_ENTRY_REFINE_START_M. `sigma_t` the step's extinction, `tau_v` its mean
/// scattering optical depth (the lit sample's view optical depth at an entry).
fn cloud_refine_entry(origin: vec3<f32>, dir: vec3<f32>, t: f32, sigma_t: f32, tau_v: f32) -> f32 {
    let mip = cloud_mip_from_distance(t);
    var lo = t - cloud_view_step(t);
    var hi = t;
    for (var i = 0u; i < CLOUD_ENTRY_REFINE_ITERS; i++) {
        let mid = 0.5 * (lo + hi);
        if (cloud_view_density(origin + dir * mid, mip) > 0.0) { hi = mid; } else { lo = mid; }
    }
    let t_ref = min(0.5 * (lo + hi) + tau_v / max(sigma_t, 1e-9), t);
    return mix(t, t_ref, smoothstep(CLOUD_ENTRY_REFINE_START_M, CLOUD_ENTRY_REFINE_FULL_M, t));
}

// Order in which the 4 pixels of each 2x2 half-res block are traced (shared with reconstruct).
const CHECKER_OFFSETS: array<vec2<u32>, 4> = array(
    vec2(0u, 0u), vec2(1u, 1u), vec2(1u, 0u), vec2(0u, 1u)
);



// Aerial perspective between the camera and the cloud (at the transmittance-weighted depth d).
// The cloud shadow is baked into the aerial-perspective froxel LUT and the sky-view LUT (Hillaire
// 2020 AP volume; RDR2 / Bauer 2019 froxel fog with cloud shadows; UE5 volumetric cloud shadow on
// the SkyAtmosphere): low-frequency and temporally stable. The former per-pixel shadow-map march
// along the ray was noisy at the horizon and blue-shifted it (purple line).

/// Single scattering by a plane-parallel slab of optical depth `tau` (Liou, An Introduction to
/// Atmospheric Radiation, ch. 3/6): radiance per unit (albedo x phase x normal sun irradiance).
/// Sun and viewer on the same side (reflection): mu0 / (mu0 + mu) (1 - exp(-tau (1/mu0 + 1/mu)));
/// opposite sides (transmission): mu0 / (mu0 - mu) (exp(-tau/mu0) - exp(-tau/mu)).
/// mu0, mu: |cosines| of the sun and view directions to the slab normal. Multiple scattering is
/// neglected: the similarity-reduced depth (1 - g) tau <= 0.08 for thin cirrus.
fn slab_single_scatter(tau: f32, mu0: f32, mu: f32, same_side: bool) -> f32 {
    if (same_side) {
        return mu0 / (mu0 + mu) * (1.0 - exp(-tau * (1.0 / mu0 + 1.0 / mu)));
    }
    if (abs(mu0 - mu) < 1e-3) {
        return tau / mu * exp(-tau / mu);
    }
    return mu0 / (mu0 - mu) * (exp(-tau / mu0) - exp(-tau / mu));
}

/// Composites the cirrus shell into the cloud result (rgb pre-exposed, a = transmittance) and its
/// transmittance-weighted depth. Behind the cumulus when the camera is below the shell, in front
/// when above. Haze in front of the cirrus as for the cumulus: T_ap(0..t) L_ci + (1 - T_ci) L_ap,
/// with L_ap(0..t) ~ the sky-view radiance of the full path (the in-scatter above 9 km is
/// neglected: ~25 % of the Rayleigh depth, weighted by the cirrus opacity 1 - T_ci).
fn composite_cirrus(layer: u32, c: vec4<f32>, depth_io: ptr<function, f32>, origin: vec3<f32>,
    dir: vec3<f32>, r: f32, mu: f32, t_scene: f32, slice_jitter: f32) -> vec4<f32> {
    // The layer's mid-level shell sets the compositing distance; the optical depth integrates
    // the whole thickness along the ray.
    let thin = cloud_layer.thin[layer];
    let r_ci = thin.top - 0.5 * thin.thickness;
    let b = r * mu;
    let disc = b * b - (r * r - r_ci * r_ci);
    if (disc <= 0.0) {
        return c;
    }
    let below = r < r_ci;
    let t_ci = select(-b - sqrt(disc), -b + sqrt(disc), below);
    if (t_ci <= 0.0 || t_ci > t_scene || (below && ray_intersects_ground(r, mu))) {
        return c;
    }
    let p = origin + dir * t_ci;
    let up = p / r_ci;
    let up_comp = dot(dir, up);
    let mu_v = max(abs(up_comp), 1e-3);
    // Pixel footprint on the shell (half-res pixel ~2.2 mrad, stretched by the slant).
    let tau_slant = cirrus_slant_optical_depth(layer, origin, dir, t_ci, select(-mu_v, mu_v, up_comp > 0.0), t_ci * 2.2e-3 / mu_v, CIRRUS_SLICES, slice_jitter);
    if (tau_slant <= 0.0) {
        return c;
    }
    // Normal-incidence optical depth of the column the ray crosses (slab formulas below).
    let tau = tau_slant * mu_v;
    let t_view = exp(-tau_slant);
    var l_ci = vec3(0.0);
    let sky_down = sample_sky_irradiance(r_ci);
    var ground_up = sample_sky_irradiance(atmosphere.inner_radius);
    for (var light_i: u32 = 0u; light_i < lights.n_directional_lights; light_i++) {
        let light = &lights.directional_lights[light_i];
        let l = (*light).direction_to_light;
        let mu0 = dot(l, up);
        let t_atm = sample_transmittance_lut(r_ci, mu0) * f32(!ray_intersects_ground(r_ci, mu0));
        let k = slab_single_scatter(tau, max(abs(mu0), 1e-3), mu_v, (mu0 > 0.0) != below);
        l_ci += (*light).color.rgb * t_atm * hg_phase(dot(l, dir), thin.asymmetry) * k;
        // Sunlit ground below (Lambertian), seen as flux-equivalent radiance from beneath.
        let mu_g = dot(l, normalize(p));
        ground_up += (*light).color.rgb * sample_transmittance_lut(atmosphere.inner_radius, mu_g)
            * max(mu_g, 0.0) / PI;
    }
    // Diffuse sky (above) and ground (below, albedo) light: isotropic mean intensity over both
    // hemispheres; single scattering of diffuse light by the slab ~ (1 - T) J.
    let j = 0.5 * (sky_down + atmosphere.ground_albedo * ground_up);
    l_ci += j * (1.0 - t_view);
    var t_ap = sample_transmittance_lut_segment(r, mu, t_ci);
    t_ap = t_ap * exp(sample_transmittance_lut_segment_tau_red(r, mu, t_ci));
    var lum_ci = (t_ap * l_ci + (1.0 - t_view) * sample_sky_view_lut(r, dir)) * view.exposure;
    // CloudIsolation: the sheet's own light, no haze in front of it.
    @if(CLOUD_ISOLATE) { lum_ci = l_ci * view.exposure; }
    // Representative depth weighted by each layer's visible opacity: the layer behind is seen
    // through the one in front (audit 27: above the sheet the cumulus kept its full weight 1 - T_c,
    // so an opaque cirrus foreground still pulled the depth to the cumulus behind it).
    var out: vec4<f32>;
    var w_ci: f32;
    var w_c: f32;
    if (below) {
        out = vec4(c.rgb + c.a * lum_ci, c.a * t_view);
        w_c = 1.0 - c.a;
        w_ci = c.a * (1.0 - t_view);
    } else {
        out = vec4(lum_ci + t_view * c.rgb, c.a * t_view);
        w_ci = 1.0 - t_view;
        w_c = t_view * (1.0 - c.a);
    }
    if (w_c + w_ci > 0.0) {
        *depth_io = (w_c * *depth_io + w_ci * t_ci) / (w_c + w_ci);
    }
    return out;
}

fn cloud_shadowed_haze(uv: vec2<f32>, origin: vec3<f32>, ray_dir: vec3<f32>, d: f32, r: f32, mu: f32, j: f32) -> vec3<f32> {
    // Composited by the caller as L = T_ap * L_cloud + (1 - T_cloud) * L_ap (Hillaire 2020 §5.2):
    // the cloud is never replaced by sky colour. L_ap is the same per-pixel, cloud-shadowed
    // atmosphere raymarch the sky pixels use (RDR2 integrates haze along the cloud ray too), so
    // light shafts are continuous across cloud edges. The 32x32-froxel AP LUT (Hillaire 2020,
    // which assumes no clouds) made shafts in front of clouds blocky and speckled
    // (ATM_DBG_HAZE_AP_LUT restores it). Cost: ~+0.1 ms clouds_raymarch (hero:35).
    @if(ATM_DBG_HAZE_AP_LUT) {
        if (d <= settings.aerial_view_lut_max_distance) {
            return sample_aerial_view_lut(uv, d);
        }
    }
    // Marched with the trace texel's own jitter `j` (dense-texel STBN, per frame): the march's
    // default IGN at `uv * viewport` is a full-resolution lattice read at this pass's half-res
    // stride, the strided-IGN aliasing again (audit 5, the "faint far-haze checker").
    // RDR2 offsets its haze march origin by blue noise the same way (Bauer 2019, slide 51).
    return raymarch_atmosphere_jittered(origin, ray_dir, d, settings.sky_max_samples, uv, false, j).inscattering;
}

// ---------------------------------------------------------------------------------------------
// Reference path tracer (CLOUD_REFERENCE): ground truth for clouds AND atmosphere.
// One combined participating medium = Bevy's atmosphere (same medium density / scattering LUTs
// that the realtime LUTs are built from: Rayleigh + Mie + ozone absorption, per-altitude, with
// their phase functions) + the cloud layer (same density WESL at mip 0, same sigma_s/sigma_a,
// same dual-lobe HG). Delta tracking for free flights (piecewise majorants: air everywhere,
// + cloud inside the cloud shell), ratio tracking for camera-ray transmittance and sun shadow
// rays through the clouds; air transmittance toward the sun from the transmittance LUT (exact
// integral of the same medium). Sun is the only light: no sky LUT, space is black; ground is a
// Lambertian sphere (albedo atmosphere.ground_albedo) with sun NEE and cosine-sampled bounces.
// Unlimited bounces with Russian roulette. RGB via hero-channel sampling: each traced sample
// handles one channel (cycled per pixel sample), weighted by 3.
// Output: rgb = in-scattered radiance along the camera ray up to the scene depth (sky pixels: the
// whole sky minus the sun disk), a = luminance-weighted camera-ray transmittance.
struct RefOut { c: vec4<f32>, d: f32 }

var<private> ref_rng: u32;
fn ref_hash(v: u32) -> u32 {
    let st = v * 747796405u + 2891336453u;
    let w = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
    return (w >> 22u) ^ w;
}
fn ref_rand() -> f32 {
    ref_rng = ref_rng * 747796405u + 2891336453u;
    var w = ((ref_rng >> ((ref_rng >> 28u) + 4u)) ^ ref_rng) * 277803737u;
    w = (w >> 22u) ^ w;
    return f32(w) * (1.0 / 4294967296.0);
}

// Majorants of the null-collision estimators (audit 33): the air's per-channel extinction and an
// upper bound of the cloud density, from the data the tracer samples. Linear interpolation never
// exceeds the largest texel, so the maxima over the texels bound every lookup: the air over the
// medium's density LUT (absorption + scattering rows), the clouds `cloud_density` times the
// factors of the up-res density (`sample_cumulus_shape_lod`): the profile's liquid water
// relative to `liquid_water` and the thermal magnitude (each can exceed 1); the eroded density
// and its near-camera reshape stay <= 1 at any LOD (`ref_cloud_density`). Each workgroup
// reduces them cooperatively before tracing (`ref_compute_bounds`). The previous majorant
// (cloud_density) did not bound the physical profiles, whose density reaches ~3.
@if(CLOUD_REFERENCE)
var<workgroup> ref_wg_bounds: array<vec4<f32>, 64>;
@if(CLOUD_REFERENCE)
var<workgroup> ref_wg_magnitude: array<f32, 64>;
var<private> ref_air_majorant: vec3<f32>;
var<private> ref_cloud_bound: f32;

@if(CLOUD_REFERENCE)
fn ref_compute_bounds(li: u32) {
    var b = vec4(0.0);
    var magnitude = 0.0;
    let n_air = textureDimensions(medium_density_lut);
    for (var i = li; i < n_air.x; i += 64u) {
        var e = vec3(0.0);
        for (var row = 0u; row < n_air.y; row++) {
            e += textureLoad(medium_density_lut, vec2(i, row), 0).xyz;
        }
        b = vec4(max(b.xyz, e), b.w);
    }
    if (cloud_layer.profile_mode == 0u) {
        let n = textureDimensions(cloud_profile_lut);
        for (var i = li; i < n.x * u32(CLOUD_PROFILE_TYPE_ROWS); i += 64u) {
            b.w = max(b.w, textureLoad(cloud_profile_lut, vec2(i % n.x, i / n.x), 0).b);
        }
        for (var i = li; i < n.x; i += 64u) {
            magnitude = max(magnitude, textureLoad(cloud_profile_lut, vec2(i, u32(CLOUD_SCHEME_ROW)), 0).b);
        }
    }
    ref_wg_bounds[li] = b;
    ref_wg_magnitude[li] = magnitude;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (li < stride) {
            ref_wg_bounds[li] = max(ref_wg_bounds[li], ref_wg_bounds[li + stride]);
            ref_wg_magnitude[li] = max(ref_wg_magnitude[li], ref_wg_magnitude[li + stride]);
        }
        workgroupBarrier();
    }
    let bounds = ref_wg_bounds[0];
    ref_air_majorant = max(bounds.xyz, vec3(1e-9));
    var shape = 1.0;
    if (cloud_layer.profile_mode == 0u) {
        shape *= bounds.w / max(cloud_layer.liquid_water, 1e-9) * ref_wg_magnitude[0];
        // The droplets' extinction per liquid water (`cloud_droplet_extinction_factor`) at the
        // window's largest droplet number (bevy-e3a.5: above the default it exceeded the bound).
        shape *= cloud_droplet_extinction_factor(max(cloud_layer.droplet_number_max, cloud_layer.droplet_number));
    }
    ref_cloud_bound = max(cloud_layer.cloud_density, 0.0) * shape;
}

// The camera of the traced pixel (atmosphere space), for the cloud LOD.
var<private> ref_camera: vec3<f32>;

// The cloud medium at p as the realtime march defines it for this camera: the density at the
// LOD of p's distance to the camera (Q22). Mip 0 everywhere also applied the near-camera reshape
// and high-frequency detail (keyed to the LOD's inferred camera distance, < 150 m) to every
// cloud, a different medium from the realtime one beyond 150 m. Bounces and sun paths use the
// same field (one medium per camera), so the comparison isolates transport. Like the realtime
// march, the field ends at `cloud_max_distance` from the camera: the reference traced every
// cloud to the horizon, 0.09 more opaque on average in a hero view.
fn ref_cloud_density(p: vec3<f32>) -> f32 {
    @if(CLOUD_REF_NO_CLOUDS) { return 0.0; }
    let d = distance(p, ref_camera);
    if (d > settings.cloud_max_distance) { return 0.0; }
    return get_cloud_medium_density_lod(length(p), p, cloud_mip_from_distance(d));
}

// Cap diagnostics (ATM_DBG_REF_CAPS, Q21): x the bounce cap, y a flight's segment budget, z the
// sun ray's null-collision budget was reached by this sample (each truncates the path), w a
// flight continued past a segment's null-collision budget (exact, no truncation).
var<private> ref_caps: vec4<f32>;
const REF_NULL_CANDIDATES: u32 = 8192u;
// Boundary crossings per flight: the shell spheres, and with the local majorants every far-grid
// cell (1.5 km, 8 slabs) a ray crosses, ~100-200 along a low-sun ray through the shell.
const REF_SEGMENTS: u32 = 4096u;
const REF_SUN_CANDIDATES: u32 = 65536u;
const REF_MAX_BOUNCES: u32 = 16384u;
// Beyond this many events, each further event also survives with REF_DEEP_SURVIVAL (unbiased
// Russian roulette, weight 1 / q): analog cloud events keep throughput 1, so the throughput
// roulette never ended diffusion paths in thick clouds (~tau^2 events, thousands at tau ~ 50),
// which a hard cap of 1024 truncated (Q21). Termination and variance only, not physics.
const REF_DEEP_EVENTS: u32 = 256u;
const REF_DEEP_SURVIVAL: f32 = 0.99;

// Distance from p0 + d t to the next intersection of the ray p0 + d s with a sphere of radius R
// beyond s = t (inf if none). The roots are always solved from the ray's origin p0, so a
// boundary just crossed is never found again: stepping a little past it from the crossing point
// (5 cm) could land back on the sphere, as a float32 position resolves only ~0.5 m at planetary
// radius, and a ray re-hit the same boundary until its segment budget ran out (and counted as
// escaped: the clear colour showed through the ground from orbit, audit 35/36).
fn ref_sphere_after(p0: vec3<f32>, d: vec3<f32>, radius: f32, t: f32) -> f32 {
    let r = length(p0);
    let b = dot(p0, d);
    let c = (r - radius) * (r + radius);
    let disc = b * b - c;
    if (disc < 0.0) { return 1e30; }
    let s = sqrt(disc);
    if (-b - s > t) { return -b - s - t; }
    if (-b + s > t) { return -b + s - t; }
    return 1e30;
}

fn ref_air(r: f32) -> mat2x3<f32> {
    // [0] = absorption, [1] = scattering (rgb, m^-1)
    return mat2x3<f32>(sample_density_lut(r, ABSORPTION_DENSITY), sample_density_lut(r, SCATTERING_DENSITY));
}

// Local cloud majorants (CLOUD_REFERENCE): the far empty-space grid's cells (`cloud_far_grid`,
// CLOUD_FAR_GRID_CELL_M boxes in the cloud frame's x/z times CLOUD_FAR_GRID_RES_Z spherical slabs
// of the layer) split each flight through the cloud shell, and a cell the grid marks certainly
// clear (`cloud_possible_footprint` failing over footprints that cover it) has cloud majorant 0.
// Null-collision tracking stays exact with any majorant that bounds the medium over its segment;
// the shell-wide bound made a low-sun ray through ~100 km of mostly clear shell draw a candidate
// (and evaluate the full cloud density) every few metres. Cells outside the grid's window or not
// built for that world cell keep the shell-wide bound. CLOUD_REF_NO_GRID turns it off (A/B).

/// Distance from p0 + d t to the next crossing of a far-grid x or z face (cloud frame), > 0 in
/// float: each face is solved from the ray's origin (like `ref_sphere_after`), and a face not
/// strictly beyond t is replaced by the next one, so t always advances. Stepping from the current
/// position with a small nudge stalled once t or the cloud-frame offset grew large (the nudge
/// fell under one ulp; review Nov 21).
fn ref_grid_xz_exit(p0: vec3<f32>, d: vec3<f32>, t: f32) -> f32 {
    let o = cloud_field_frame_xz(p0);
    let dd = d.xz;
    var best = 1e30;
    for (var a = 0; a < 2; a++) {
        let di = dd[a];
        if (abs(di) < 1e-9) { continue; }
        let s = sign(di);
        let x = o[a] + di * t;
        var k = select(ceil(x / CLOUD_FAR_GRID_CELL_M) - 1.0, floor(x / CLOUD_FAR_GRID_CELL_M) + 1.0, di > 0.0);
        var cand = (k * CLOUD_FAR_GRID_CELL_M - o[a]) / di;
        for (var i = 0; i < 4 && cand <= t; i++) {
            k += s;
            cand = (k * CLOUD_FAR_GRID_CELL_M - o[a]) / di;
        }
        best = min(best, cand - t);
    }
    return best;
}

/// Distance from p0 + d t to the next crossing of one of the far grid's interior slab spheres.
fn ref_grid_slab_after(p0: vec3<f32>, d: vec3<f32>, t: f32) -> f32 {
    let dz = (cloud_layer.cloud_layer_end - cloud_layer.cloud_layer_start) / f32(CLOUD_FAR_GRID_RES_Z);
    var b = 1e30;
    for (var k = 1; k < CLOUD_FAR_GRID_RES_Z; k++) {
        b = min(b, ref_sphere_after(p0, d, cloud_layer.cloud_layer_start + f32(k) * dz, t));
    }
    return b;
}

/// Whether the far-grid cell holding q (a segment's midpoint) is certainly clear of cloud.
fn ref_grid_clear(q: vec3<f32>) -> bool {
    let r = length(q);
    let cell = cloud_far_grid_cell(cloud_field_frame_xz(q));
    let dz = (cloud_layer.cloud_layer_end - cloud_layer.cloud_layer_start) / f32(CLOUD_FAR_GRID_RES_Z);
    let slab = clamp(i32(floor((r - cloud_layer.cloud_layer_start) / dz)), 0, CLOUD_FAR_GRID_RES_Z - 1);
    let v = textureLoad(cloud_far_grid, vec3<i32>(cloud_far_grid_texel(cell), slab), 0).rg;
    return v.x == 1u && v.y == cloud_far_grid_tag(cell);
}

struct RefFlight {
    t: f32,
    // 0 = reached t_max, 1 = air scatter, 2 = cloud scatter, 3 = absorbed, 4 = ground, 5 = space
    event: u32,
    tr: f32, // ratio-tracking transmittance (ratio mode only)
}

// Free flight (delta tracking) or transmittance (ratio tracking, `ratio` = true) along `d` from
// `p` up to `t_max` in channel `ch`, through air + clouds.
fn ref_flight(p0: vec3<f32>, d: vec3<f32>, t_max: f32, ch: u32, air_max: f32, ratio: bool) -> RefFlight {
    var o: RefFlight;
    o.tr = 1.0;
    let sigma_s_c = get_cloud_scattering_coeff();
    let sigma_t_c = sigma_s_c + get_cloud_absorption_coeff();
    let r_cs = cloud_layer.cloud_layer_start;
    let r_ce = cloud_layer.cloud_layer_end;
    var t = 0.0;
    for (var seg = 0u; seg < REF_SEGMENTS; seg++) {
        let p = p0 + d * t;
        // Next boundary: cloud shell spheres, ground, top of atmosphere, t_max.
        var tb = t_max - t;
        var ev = 0u;
        let t_g = ref_sphere_after(p0, d, atmosphere.inner_radius, t);
        if (t_g < tb) { tb = t_g; ev = 4u; }
        let t_top = ref_sphere_after(p0, d, atmosphere.outer_radius, t);
        if (t_top < tb) { tb = t_top; ev = 5u; }
        var t_shell = min(ref_sphere_after(p0, d, r_cs, t), ref_sphere_after(p0, d, r_ce, t));
        if (t_shell < tb) { tb = t_shell; ev = 6u; }
        var pm = p + d * (0.5 * tb);
        let rm = length(pm);
        // The top of the atmosphere at the end of a segment in vacuum is entry from space, crossed
        // like the shell boundaries; from inside it is escape (audit 36).
        if (ev == 5u && rm > atmosphere.outer_radius) { ev = 6u; }
        let in_shell = rm > r_cs && rm < r_ce;
        // Cloud majorant of this segment: the shell-wide bound, or 0 in a far-grid cell that is
        // certainly clear (the segment then ends at the cell's faces; see `ref_grid_xz_exit`).
        var cloud_maj = 0.0;
        @if(!CLOUD_REF_NO_CLOUDS) {
            if (in_shell) {
                cloud_maj = sigma_t_c * ref_cloud_bound;
                @if(!CLOUD_REF_NO_GRID) {
                    let t_cell = min(ref_grid_slab_after(p0, d, t), ref_grid_xz_exit(p0, d, t));
                    if (t_cell < tb) { tb = t_cell; ev = 6u; pm = p + d * (0.5 * tb); }
                    if (ref_grid_clear(pm)) { cloud_maj = 0.0; }
                }
            }
        }
        // Vacuum outside the atmosphere: no collisions (the density LUT clamps to the top value).
        let maj = select(air_max, 0.0, rm > atmosphere.outer_radius) + cloud_maj;
        var tt = 0.0;
        var reached = maj <= 0.0;
        for (var i = 0u; i < REF_NULL_CANDIDATES && !reached; i++) {
            tt += -log(1.0 - ref_rand()) / maj;
            if (tt >= tb) { reached = true; break; }
            let q = p + d * tt;
            let rq = length(q);
            var air = ref_air(rq);
            let a_air = air[0][ch];
            let s_air = air[1][ch];
            var dens = 0.0;
            if (cloud_maj > 0.0) { dens = ref_cloud_density(q); }
            let s_cl = dens * sigma_s_c;
            let t_cl = dens * sigma_t_c;
            if (ratio) {
                o.tr *= max(0.0, 1.0 - (a_air + s_air + t_cl) / maj);
                if (o.tr < 1e-5) { o.t = t + tt; o.event = 3u; return o; }
                continue;
            }
            let u = ref_rand() * maj;
            if (u < s_cl) { o.t = t + tt; o.event = 2u; return o; }
            if (u < t_cl) { o.t = t + tt; o.event = 3u; return o; }
            if (u < t_cl + s_air) { o.t = t + tt; o.event = 1u; return o; }
            if (u < t_cl + s_air + a_air) { o.t = t + tt; o.event = 3u; return o; }
        }
        if (!reached) {
            // Candidate budget used up inside the segment: continue from the last candidate
            // (exact: the candidates are a memoryless Poisson process).
            ref_caps.w = 1.0;
            t += tt;
            continue;
        }
        t += tb;
        if (ev != 6u) { o.t = t; o.event = ev; return o; }
    }
    ref_caps.y = 1.0;
    o.t = t;
    o.event = 0u;
    return o;
}

fn ref_sample_hg(g: f32) -> f32 {
    let u = ref_rand();
    if (abs(g) < 1e-3) { return 1.0 - 2.0 * u; }
    let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
    return (1.0 + g * g - s * s) / (2.0 * g);
}

/// Samples cos(theta) from cloud_mie_phase exactly: the HG lobe with probability 1 - w_D, else the
/// Draine lobe by rejection (Draine = HG(g_D) * (1 + alpha mu^2) / norm: propose HG(g_D), accept
/// with (1 + alpha mu^2) / (1 + alpha)).
fn ref_sample_cloud_phase() -> f32 {
    if (ref_rand() >= CLOUD_MIE_W_D) {
        return ref_sample_hg(CLOUD_MIE_G_HG);
    }
    var mu = ref_sample_hg(CLOUD_MIE_G_D);
    for (var i = 0u; i < 64u; i++) {
        if (ref_rand() * (1.0 + CLOUD_MIE_ALPHA) <= 1.0 + CLOUD_MIE_ALPHA * mu * mu) { break; }
        mu = ref_sample_hg(CLOUD_MIE_G_D);
    }
    return mu;
}

fn ref_dir_around(d: vec3<f32>, cos_t: f32) -> vec3<f32> {
    let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
    let phi = 2.0 * PI * ref_rand();
    let a = select(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), abs(d.x) > 0.9);
    let x = normalize(cross(a, d));
    let y = cross(d, x);
    return normalize(x * (cos(phi) * sin_t) + y * (sin(phi) * sin_t) + d * cos_t);
}

const REF_AIR_HG_G: f32 = 0.8;

// Sun visibility from p (channel ch): air via transmittance LUT, clouds via ratio tracking.
fn ref_sun_vis(p: vec3<f32>, l: vec3<f32>, ch: u32) -> f32 {
    let r = length(p);
    let mu = dot(l, p / r);
    if (ray_intersects_ground(r, mu)) { return 0.0; }
    var v = sample_transmittance_lut(r, mu)[ch];
    @if(CLOUD_REF_QUAD_T) {
    // Direct quadrature of the density LUT (bypasses the transmittance LUT).
    let t_top = distance_to_top_atmosphere_boundary(atmosphere, r, mu);
    var od = 0.0;
    let n = 256u;
    for (var i = 0u; i < n; i++) {
        let u0 = f32(i) / f32(n); let u1 = f32(i + 1u) / f32(n);
        let ta = t_top * u0 * u0; let tb = t_top * u1 * u1;
        let q = p + l * (0.5 * (ta + tb));
        let m = ref_air(length(q));
        od += (m[0][ch] + m[1][ch]) * (tb - ta);
    }
    v = exp(-od);
    }
    @if(!CLOUD_REF_NO_CLOUDS) {
    let seg = cloud_layer_segment(p, l);
    if (seg.z > 0.5 && v > 0.0 && ref_cloud_bound > 0.0) {
        // Ratio tracking with the cloud majorant sigma_t * ref_cloud_bound, per far-grid cell:
        // certainly clear cells are crossed without candidates (local majorant 0). Candidates are
        // a memoryless Poisson process, so restarting them at each cell face is exact.
        let sigma_t_c = get_cloud_scattering_coeff() + get_cloud_absorption_coeff();
        var t = max(seg.x, 0.0);
        let t_end = min(seg.y, settings.cloud_max_distance);
        var done = t >= t_end;
        var n = 0u;
        for (var s = 0u; s < REF_SEGMENTS && !done; s++) {
            var tb = t_end - t;
            var clear = false;
            @if(!CLOUD_REF_NO_GRID) {
                tb = min(tb, min(ref_grid_slab_after(p, l, t), ref_grid_xz_exit(p, l, t)));
                clear = ref_grid_clear(p + l * (t + 0.5 * tb));
            }
            if (!clear) {
                var tt = 0.0;
                loop {
                    tt += -log(1.0 - ref_rand()) / (sigma_t_c * ref_cloud_bound);
                    if (tt >= tb || v < 1e-6) { break; }
                    n++;
                    if (n >= REF_SUN_CANDIDATES) { ref_caps.z = 1.0; done = true; break; }
                    v *= 1.0 - ref_cloud_density(p + l * (t + tt)) / ref_cloud_bound;
                }
            }
            t += tb;
            if (t >= t_end || v < 1e-6) { done = true; }
        }
        // Segment budget used up before the layer's exit: the sun ray was truncated (review 1a).
        if (!done) { ref_caps.z = 1.0; }
    }
    }
    return v;
}

/// ATM_DBG_REF_NO_CLEAR_REENTRY (bevy-e3a.16, measurement): whether the flight from `p1 - d len`
/// to `p1` crossed a run of clear air (zero cloud density, 10 m samples, at most 512) at least one
/// cloud-field cell long along d (187.5 m horizontally, the layer depth / 32 vertically). The
/// realtime solve's Marshak faces to clear field cells let the diffuse light out and never take it
/// back in, so light leaving one cloud (or lobe) and entering another across a clear cell is the
/// part of the reference the solve cannot have.
fn ref_clear_gap(p1: vec3<f32>, d: vec3<f32>, len: f32) -> bool {
    let up = normalize(p1);
    let v = dot(d, up);
    let hz = (cloud_layer.cloud_layer_end - cloud_layer.cloud_layer_start) / f32(CLOUD_FIELD_RES_Z);
    let cell = 1.0 / max(max(abs(d.x), abs(d.z)) / cloud_field_voxel_m(), abs(v) / hz);
    if (len < cell) { return false; }
    let n = min(u32(ceil(len / 10.0)), 512u);
    let step = len / f32(n);
    var run = 0.0;
    for (var i = 0u; i < n; i++) {
        let q = p1 - d * ((f32(i) + 0.5) * step);
        if (ref_cloud_density(q) > 0.0) {
            run = 0.0;
        } else {
            run += step;
            if (run >= cell) { return true; }
        }
    }
    return false;
}

fn cloud_reference_trace(origin: vec3<f32>, view_dir: vec3<f32>, t_scene: f32, px: vec2<u32>) -> RefOut {
    let sample_index = view.frame_count / 4u;
    // Decorrelated per pixel and per frame (nested PCG hashes; a linear seed correlates).
    var salt = 0u;
    @if(CLOUD_REF_SEED2) { salt = 0x9e3779b9u; }
    // CLOUD_REF_SEED=<0..15> (resources.rs, four bit defs): independent sample streams, so
    // several reference processes can run side by side and their means be averaged.
    @if(CLOUD_REF_SEED_B0) { salt ^= 0x85ebca6bu; }
    @if(CLOUD_REF_SEED_B1) { salt ^= 0xc2b2ae35u; }
    @if(CLOUD_REF_SEED_B2) { salt ^= 0x27d4eb2fu; }
    @if(CLOUD_REF_SEED_B3) { salt ^= 0x165667b1u; }
    ref_rng = ref_hash(px.x ^ ref_hash(px.y ^ ref_hash(view.frame_count ^ salt)));
    ref_camera = origin;
    ref_caps = vec4(0.0);
    let ch = (sample_index + px.x * 7u + px.y * 13u) % 3u;
    var lum_w = array<f32, 3>(0.2126, 0.7152, 0.0722);

    let air_max = ref_air_majorant[ch];

    let has_light = lights.n_directional_lights > 0u;
    var l = vec3(0.0, 1.0, 0.0);
    var sun = 0.0;
    if (has_light) {
        l = lights.directional_lights[0].direction_to_light;
        sun = lights.directional_lights[0].color.rgb[ch];
    }

    var out: RefOut;
    // Camera-ray transmittance (ratio tracking, same channel).
    let tf = ref_flight(origin, view_dir, t_scene, ch, air_max, true);
    // The ground is opaque (audit 35): only reaching the scene depth or escaping transmits.
    let t_cam = select(tf.tr, 0.0, tf.event == 3u || tf.event == 4u);

    var L = 0.0;
    var thr = 1.0;
    var p = origin;
    var d = view_dir;
    var t_max = t_scene;
    var first_t = 0.0;
    // ATM_DBG_REF_CLOUD_SUN: only paths whose every event is a cloud scatter (the sunlight the
    // clouds scatter, orders >= 1, to compare with the realtime sun terms); 0 after any air or
    // ground event (sky/ground ambient and haze).
    var nee_w = 1.0;
    // ATM_DBG_REF_NO_CLEAR_REENTRY: whether the last event was a cloud scatter.
    var after_cloud = false;
    var bounce = 0u;
    for (; bounce < REF_MAX_BOUNCES; bounce++) {
        let f = ref_flight(p, d, t_max, ch, air_max, false);
        if (bounce == 0u) { first_t = f.t; }
        if (f.event == 0u || f.event == 5u || f.event == 3u) { break; }
        p = p + d * f.t;
        @if(ATM_DBG_REF_NO_CLEAR_REENTRY) {
            // A cloud scatter reached from another across a clear field cell: the path ends.
            if (f.event == 2u && after_cloud && ref_clear_gap(p, d, f.t)) { break; }
        }
        after_cloud = f.event == 2u;
        t_max = 1e30;
        if (f.event == 4u) {
            if (bounce == 0u && t_scene < 1e29) { break; } // scene geometry handled by the raster
            // Lambertian ground.
            @if(ATM_DBG_REF_CLOUD_SUN) { nee_w = 0.0; }
            let n = normalize(p);
            p = n * (atmosphere.inner_radius + 0.5);
            if (has_light) {
                L += nee_w * thr * atmosphere.ground_albedo[ch] / PI * sun * max(dot(l, n), 0.0) * ref_sun_vis(p, l, ch);
            }
            thr *= atmosphere.ground_albedo[ch];
            // cosine-weighted hemisphere
            let u1 = ref_rand();
            d = ref_dir_around(n, sqrt(u1));
        } else if (f.event == 2u) {
            // Cloud scatter (albedo folded into the analog absorption event).
            if (has_light) {
                L += nee_w * thr * cloud_phase(dot(l, d)) * sun * ref_sun_vis(p, l, ch);
            }
            d = ref_dir_around(d, clamp(ref_sample_cloud_phase(), -1.0, 1.0));
        } else {
            // Air scatter: phase = scattering LUT (sum_i sigma_s,i * p_i) / sigma_s.
            @if(ATM_DBG_REF_CLOUD_SUN) { nee_w = 0.0; }
            let r = length(p);
            let s_air = max(sample_density_lut(r, SCATTERING_DENSITY)[ch], 1e-20);
            if (has_light) {
                let ph = sample_scattering_lut(r, dot(l, d))[ch] / s_air;
                L += nee_w * thr * ph * sun * ref_sun_vis(p, l, ch);
            }
            // Sample 50% uniform sphere / 50% HG(0.8), weight by phase / mixture pdf.
            var nd: vec3<f32>;
            if (ref_rand() < 0.5) {
                nd = ref_dir_around(d, 1.0 - 2.0 * ref_rand());
            } else {
                nd = ref_dir_around(d, clamp(ref_sample_hg(REF_AIR_HG_G), -1.0, 1.0));
            }
            let cs = dot(nd, d);
            let pdf = 0.5 / (4.0 * PI) + 0.5 * hg_phase(cs, REF_AIR_HG_G);
            thr *= (sample_scattering_lut(r, cs)[ch] / s_air) / pdf;
            d = nd;
        }
        // CLOUD_TERMS=s1: single scattering only (sun NEE at the first event), to validate the
        // realtime single-scatter octave in isolation.
        @if(CLOUD_TERM_S1) { break; }
        if (bounce > 3u) {
            var q = clamp(thr, 0.05, 1.0);
            if (bounce >= REF_DEEP_EVENTS) { q *= REF_DEEP_SURVIVAL; }
            if (ref_rand() > q) { break; }
            thr /= q;
        }
    }
    if (bounce == REF_MAX_BOUNCES) { ref_caps.x = 1.0; }
    var rgb = vec3(0.0);
    rgb[ch] = 3.0 * L;
    out.c = vec4(rgb, 3.0 * lum_w[ch] * t_cam);
    @if(ATM_DBG_REF_CAPS) { out.c = ref_caps; }
    out.d = first_t;
    return out;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    // Before any invocation returns: the whole workgroup takes part (barriers).
    @if(CLOUD_REFERENCE) { ref_compute_bounds(li); }
    let trace_size = textureDimensions(out_clouds);
    if (any(id.xy >= trace_size)) {
        return;
    }
    // The cloud targets cover the camera's viewport; the depth texture covers the whole render
    // target, so its texels are offset by the viewport origin.
    let full_size_u = max(vec2<u32>(view.viewport.zw), vec2(1u));
    let viewport_origin = vec2<i32>(view.viewport.xy);
    // Cloud-buffer pixel traced by this invocation this frame. The buffer is half the viewport,
    // or smaller (`VolumetricCloudSettings::max_render_size`; then even-sized, so the trace is
    // exactly half of it): its size is the smaller of the two.
    let half_size = max(min(full_size_u / 2u, trace_size * 2u), vec2(1u));
    let half_px = min(id.xy * 2u + CHECKER_OFFSETS[view.frame_count % 4u], half_size - 1u);
    let uv = (vec2<f32>(half_px) + 0.5) / vec2<f32>(half_size);

    // Conservative scene depth over the low-res footprint: the farthest of the covered texels
    // (reverse-Z: smallest depth), so thin occluders don't punch holes into the reconstruction.
    // The footprint is the full-res pixels the texel overlaps (2 x 2 at half resolution, up to
    // ~4 x 4 under the size cap).
    let scale = vec2<f32>(full_size_u) / vec2<f32>(half_size);
    let base_px = vec2<i32>(floor(vec2<f32>(half_px) * scale));
    let footprint = vec2<i32>(ceil(vec2<f32>(half_px + 1u) * scale)) - base_px;
    var depth = 1.0;
    for (var y = 0; y < footprint.y; y++) {
        for (var x = 0; x < footprint.x; x++) {
            let p = viewport_origin + min(base_px + vec2(x, y), vec2<i32>(full_size_u) - 1);
            @if(MULTISAMPLED_DEPTH) {
                // MSAA: the farthest sample of the pixel too (edges partly cover the sky).
                for (var s = 0u; s < textureNumSamples(depth_texture); s++) {
                    depth = min(depth, textureLoad(depth_texture, p, i32(s)));
                }
            } @else {
                depth = min(depth, textureLoad(depth_texture, p, 0));
            }
        }
    }

    var result = vec4(0.0, 0.0, 0.0, 1.0);
    var weighted_depth = 0.0;
    // ATM_DBG_OUT_STEPS: (coarse samples, fine samples, lit samples, all steps) of the view march.
    var dbg_steps = vec4(0.0);

    var ray_dir = uv_to_ray_direction_unjittered(uv);
    @if(ATM_DBG_CLOUD_JITTER) { ray_dir = uv_to_ray_direction(uv); }
    let ray_origin = get_view_position();
    let r = length(ray_origin);
    let mu = dot(ray_dir, normalize(ray_origin));

    let seg = cloud_layer_segment(ray_origin, ray_dir);
    var t_start = seg.x;
    var t_end = min(seg.y, settings.cloud_max_distance);
    // Early exits: shell miss, planet occlusion, scene depth bound.
    if (ray_intersects_ground(r, mu)) {
        t_end = min(t_end, ray_sphere_intersect(r, mu, atmosphere.inner_radius).x);
    }
    if (depth > 0.0) {
        t_end = min(t_end, ndc_to_camera_dist(vec3(uv_to_ndc(uv), depth)));
    }

    @if(CLOUD_REFERENCE) {
    var t_scene = 1e30;
    if (depth > 0.0) {
        t_scene = ndc_to_camera_dist(vec3(uv_to_ndc(uv), depth));
    }
    let rp = cloud_reference_trace(ray_origin, ray_dir, t_scene, half_px);
    weighted_depth = rp.d;
    result = vec4(rp.c.rgb * view.exposure, rp.c.a);
    @if(ATM_DBG_REF_CAPS) { result = rp.c; }
    }
    @if(!CLOUD_REFERENCE) {
    if (seg.z > 0.5 && t_end > t_start && cloud_layer.cloud_density > 0.0) {
        // Per-pixel, per-frame blue noise (STBN when bound, IGN otherwise; `stbn_vec3`), one
        // channel per quadrature of this ray so they stay decorrelated: r jitters the view
        // march, g the light taps. Indexed by the trace texel (dense), not the half-res pixel
        // (both noises): the checkerboard's half_px samples at a stride of 2 with a per-frame
        // offset, which loses the blue-noise spectrum (IGN: its diagonal structure aliases) and
        // left diagonal hatching in near-camera fog when flying through clouds, which the
        // reconstruction then took frames to average out.
        let noise = stbn_vec3(id.xy, view.frame_count);
        let jitter = noise.r;
        let tap_jitter = noise.g;
        // Static (frame-independent) view-march jitter for samples beyond
        // CLOUD_JITTER_ANIMATED_MAX_M: STBN layer 0 (`stbn_static`) of the *screen* pixel, the same
        // whenever that pixel is traced (the trace texel `id.xy` maps to a different screen
        // pixel each frame of the checkerboard cycle, so it cannot index a static value).
        let jitter_static = stbn_static(half_px);

        let sigma_s_unit = get_cloud_scattering_coeff();
        let sigma_t_unit = sigma_s_unit + get_cloud_absorption_coeff();
        var transmittance = 1.0;
        // Optical depth along the view ray since it entered the current cloud (reset on empty
        // samples): the view-side half of the local escape estimate below.
        var view_od_in_cloud = 0.0;
        // ATM_DBG_OUT_SUN_OD: (sun optical depth local, the field's diffusion solution, the
        // field's escape probability, density) at the first in-cloud sample.
        var dbg_sun = vec4(-1.0);
        var dbg_ms = vec4(0.0);
        var depth_weight_sum = 0.0;
        var depth_sum = 0.0;
        var luminance = vec3(0.0);
        // Sky irradiance once per ray (reduction stand-in); height/profile modulate per sample.
        let sky_irr = sample_sky_irradiance(r);


        // Coarse/fine march (HZD15 / Nubis17 / design.md §1.4): large steps with weather+profile
        // only; on hit, step back and switch to fine with full noise. After N empty fine samples
        // return to coarse. Light taps only in fine mode with density > 0.
        var t = t_start + cloud_march_jitter(t_start, jitter, jitter_static) * cloud_view_step(t_start);
        var fine_mode = false;
        // Count of coarse leaps and fine re-entries so far: the k-th gets the phase
        // fract(jitter + k phi) (golden-ratio / Kronecker sequence, `GOLDEN_RATIO_FRAC`) instead
        // of the ray-start jitter again. One value reused at every re-entry made all the fine
        // runs of a ray share one sub-step phase (audit 3): neighbouring pixels decorrelated it
        // into noise rather than bands, but with the 0.1 history weight on a 1-in-4 trace that
        // noise took ~40 frames to converge.
        var reentry_i = 0u;
        // Ground-truth march: no coarse gate at all.
        @if(ATM_DBG_NO_COARSE) { fine_mode = true; }
        @if(ATM_DBG_NO_COARSE) { fine_mode = true; }
        var fine_empty: u32 = 0u;
        // Length of the last coarse leap: a coarse hit steps back over it, and only it.
        var last_leap = 0.0;
        var step_i: u32 = 0u;
        // Step budget from the traced in-layer distance (UE5 volumetric clouds scale the view
        // sample count with it up to a maximum), not from where the camera is: a near-horizontal
        // ray from just below the base (or above the top) is as long an in-slab path as one from
        // inside, and a fixed 96 steps ran out in the first clouds, leaving the rest unmarched.
        let in_layer = r > cloud_layer.cloud_layer_start && r < cloud_layer.cloud_layer_end;
        let base_steps = f32(max(settings.cloud_max_steps, 1u));
        let in_layer_steps = round(base_steps * CLOUD_IN_LAYER_STEP_RATIO);
        let budget = clamp((t_end - t_start) / CLOUD_STEP_NEAR_M, base_steps, in_layer_steps);
        var max_steps = select(u32(budget), u32(in_layer_steps), in_layer);
        // Ground-truth march for skip validation: fine samples everywhere, no budget limit.
        @if(ATM_DBG_NO_COARSE) { max_steps = 16384u; }

        // Lit samples of the march (`lit_samples[k][li]`): (t, luminance weight, view optical
        // depth, density).
        var n_lit = 0u;

        loop {
            if (t >= t_end || step_i >= max_steps || transmittance < CLOUD_MIN_TRANSMITTANCE) {
                break;
            }
            step_i += 1u;

            // Never let the step budget end before the segment does (Hillaire 2016 / UE5: the
            // sample count is spread over the in-layer segment): inside the slab a grazing ray
            // spends its budget on near wisps and distant clouds were clipped away.
            // Only empty-space (coarse) steps stretch; in-cloud steps keep their spacing.
            let remaining = max(t_end - t, 0.0) / f32(max_steps - step_i + 1u);
            let dist_step = cloud_view_step(t);
            // Coarse (empty-space) samples use the fine spacing: the coarse predicate is only
            // sampled, so a longer step (HZD15's 3x) hops over the thin cloud caps a grazing ray
            // crosses, and those clouds pop in and out as the camera moves. Coarse mode stays
            // cheaper per sample (weather only), and the SDF and the budget stretch make the leaps.
            let dt = select(dist_step, max(dist_step, remaining), !fine_mode);
            let p = ray_origin + ray_dir * t;
            let r_p = length(p);
            let mip = cloud_mip_from_distance(t);

            var density = 0.0;
            @if(ATM_DBG_OUT_STEPS) { dbg_steps.w += 1.0; }
            // The column (weather, lean, profile) both branches need, once for every ray of the
            // SIMD group before they diverge (`CloudColumn`).
            let in_shell = r_p >= cloud_layer.cloud_layer_start && r_p <= cloud_layer.cloud_layer_end;
            // Far empty-space grid (coarse mode): leave a clear cell in one step, before the
            // column, so leaping rays skip its fetch chain (review 2d; a SIMD group of far rays
            // in clear cells skips it entirely). The leap is certified
            // clear, so a hit after it does not step back over it (which would land in the
            // same cell, leap to the same hit and loop): only the jittered fraction of a step
            // past the cell's side is uncertain. The jitter keeps the fine runs that start
            // there from lining up on the world-fixed cell sides (bands).
            @if(!ATM_DBG_NO_FAR_GRID) {
                if (!fine_mode) {
                    let leap = cloud_far_leap(p, r_p, ray_dir);
                    if (leap > dt) {
                        reentry_i += 1u;
                        let phase = fract(cloud_march_jitter(t, jitter, jitter_static) + f32(reentry_i) * GOLDEN_RATIO_FRAC);
                        let past = phase * dist_step;
                        t += leap + past;
                        last_leap = past;
                        continue;
                    }
                }
            }
            // Long fine steps: the step's density is the mean of evenly spaced samples across
            // it, also when the first is empty, which keeps the step's optical depth unbiased
            // (audit 24). exp of one jittered sample averages too transparent where the density
            // varies within the step. Lighting stays one evaluation per step (sigma_s / sigma_t
            // does not depend on density). The samples share one loop with the step's own column
            // (k = 0, which the coarse branch reads too): a separate sub-sample loop inlined a
            // second copy of the column's fetch chain, whose ~400 hoisted invariants sized the
            // march loop's registers even at one sample per step (spills, bevy-sgl.1).
            let sub_n = max(settings.cloud_step_samples, 1u);
            let n_samples = select(1u, sub_n, fine_mode && sub_n > 1u && dt > CLOUD_STEP_SUB_MIN_M);
            var column: CloudColumn;
            var density_sum = 0.0;
            for (var k = 0u; k < n_samples; k++) {
                let pk = p + ray_dir * (dt * f32(k) / f32(n_samples));
                let rk = select(length(pk), r_p, k == 0u);
                let ck = cloud_column_at(rk, pk);
                if (k == 0u) { column = ck; }
                if (fine_mode) {
                    if (CLOUD_USE_NOISE_SHAPE) {
                        let in_k = rk >= cloud_layer.cloud_layer_start && rk <= cloud_layer.cloud_layer_end;
                        density_sum += select(0.0, cloud_shape_from_column(ck, mip) * cloud_layer.cloud_density, in_k);
                    } else {
                        density_sum += get_cloud_medium_density_lod(rk, pk, mip);
                    }
                }
            }
            if (fine_mode) {
                @if(ATM_DBG_OUT_STEPS) { dbg_steps.y += 1.0; }
                density = select(density_sum, density_sum / f32(n_samples), n_samples > 1u);
                if (density <= 0.0) {
                    view_od_in_cloud = 0.0;
                    fine_empty += 1u;
                    var to_coarse = fine_empty >= CLOUD_FINE_EMPTY_TO_COARSE;
                    @if(ATM_DBG_NO_COARSE) { to_coarse = false; }
                    if (to_coarse) {
                        fine_mode = false;
                        last_leap = 0.0;
                        fine_empty = 0u;
                    }
                    t += dt;
                    continue;
                }
                fine_empty = 0u;
            } else {
                // The fine density's near-camera reshape raises small densities (pow 0.5), so the
                // bound gets it too, or thin near-camera cloud failed the coarse test (audit 25).
                @if(ATM_DBG_OUT_STEPS) { dbg_steps.x += 1.0; }
                var coarse_shape = select(0.0, cloud_coarse_from_column(column), in_shell);
                if (!CLOUD_USE_NOISE_SHAPE) {
                    coarse_shape = get_cloud_medium_density_coarse(r_p, p) / max(cloud_layer.cloud_density, 1e-6);
                }
                let coarse = near_camera_reshape(coarse_shape, mip) * cloud_layer.cloud_density;
                if (coarse > CLOUD_COARSE_DENSITY_EPS) {
                    // Step back and enter fine mode (Nubis17).
                    // Undo the leap that landed here (not the current step, which with the
                    // budget stretch can exceed the fine run since the last hit: the march
                    // then moved backwards until the budget ran out).
                    // The fine run then starts a jittered fraction of a fine step in: coarse
                    // leaps (budget stretch, SDF) are much longer than the ray-start jitter, so
                    // hits land at nearly the same distances on every pixel and frame, and the
                    // fine slices line up into bands and rings that crawl with the camera.
                    // Only after a real leap: with no leap yet (the first sample, already at the
                    // jittered ray start) adding the jitter again moved the first fine sample by
                    // up to two steps and lost near-entry optical depth (audit 23).
                    if (last_leap > 0.0) {
                        reentry_i += 1u;
                        let phase = fract(cloud_march_jitter(t, jitter, jitter_static) + f32(reentry_i) * GOLDEN_RATIO_FRAC);
                        t = max(t_start, t - last_leap + phase * dist_step);
                    }
                    fine_mode = true;
                    fine_empty = 0u;
                    continue;
                }
                // Nubis Cubed SDF ray march: step = max(sdf_cloud_distance, adaptive_step).
                // Margin: trilinear SDF error (~half a voxel diagonal) plus up to one voxel of
                // camera-snap offset, since the field is rebuilt over 4 of every 8 frames.
                // Inside the field grid the SDF bounds the skip; the budget stretch (`remaining`)
                // applies only beyond it, where it would otherwise step over whole clouds that the
                // SDF knows about (holes that depend on how much budget nearer clouds used).
                var skip = dt;
                @if(!ATM_DBG_NO_SDF_SKIP) {
                    let d_sdf = cloud_distance(p, ray_origin);
                    if (d_sdf < CLOUD_DIST_UNKNOWN) {
                        skip = max(dist_step,
                            d_sdf - CLOUD_SDF_SKIP_MARGIN_VOXELS * cloud_field_voxel_m());
                    }
                    // Inside the voxel cloud's box its NVDF's own signed distance leaps too
                    // (Nubis Cubed voxel ray-marcher, Advances 2023 slides l.832-858:
                    // `step_size = max(sdf_cloud_distance, adaptive_step_size) + jitter_offset`,
                    // with the density sampled only where `sdf_cloud_distance < 0`). The leap is
                    // the larger of the two fields': both bound the distance to any cloud, the
                    // coarse one (187 m voxels, 2.5 voxels of margin) to every cloud, the NVDF's
                    // to the voxel cloud, the only cloud in its box (`cloud_column_at`), capped by
                    // the box's side. Surface band: the cloud's (profile > 0) fringe extends
                    // past the field's zero, so `voxel_cloud_sdf` is the distance less a margin
                    // (NVDF_SDF_MARGIN_M, 1.5 of the pack's voxels, scaled with the box) and the
                    // band [0, margin) is marched at the fine spacing, so the coarse predicate
                    // meets the first occupied voxel as without the leap. Like the far grid's, the leap
                    // is certified clear, so it is a re-entry: the hit after it does not step
                    // back over it (stepping back re-marched the whole leap at the fine spacing
                    // and cost more than the leap saved), only over the jittered fraction of a
                    // step past it, with the re-entry's own phase.
                    @if(!ATM_DBG_NO_NVDF_SKIP) {
                        let d_nvdf = voxel_cloud_sdf(p);
                        if (d_nvdf < VOXEL_SDF_UNKNOWN) {
                            let leap = d_nvdf;
                            if (leap > skip) {
                                reentry_i += 1u;
                                let phase = fract(cloud_march_jitter(t, jitter, jitter_static) + f32(reentry_i) * GOLDEN_RATIO_FRAC);
                                let past = phase * dist_step;
                                t += leap + past;
                                last_leap = past;
                                continue;
                            }
                        }
                    }
                }
                t += skip;
                last_leap = skip;
                continue;
            }

            let sigma_t = density * sigma_t_unit;
            let sigma_s = density * sigma_s_unit;
            @if(ATM_DBG_OUT_STEPS) { dbg_steps.z += 1.0; }
            let step_t = exp(-sigma_t * dt);
            // Lit after the march (`lit_samples`): the luminance gains this weight times the
            // in-scattered radiance per unit sigma_s at t.
            var lit = vec4(
                t,
                transmittance * (1.0 - step_t) / max(sigma_t, 1e-9) * sigma_s,
                view_od_in_cloud + cloud_step_scatter_od(sigma_t * dt),
                density,
            );
            // An entry from empty space beyond the near field: flagged (negative view optical
            // depth) for the lighting loop to move it to the surface (CLOUD_ENTRY_REFINE_START_M).
            @if(!ATM_DBG_NO_ENTRY_REFINE) {
                if (view_od_in_cloud == 0.0 && t > CLOUD_ENTRY_REFINE_START_M) { lit.z = -lit.z; }
            }
            if (n_lit < CLOUD_LIT_SAMPLES) {
                lit_samples[n_lit][li] = lit;
                n_lit += 1u;
            } else {
                // Beyond the list (~1 % of rays): merged into the last kept sample, which moves
                // to their weight-averaged distance, view optical depth and density, so the
                // far side of a deep cloud is not lit at the 6th sample's point (review 2g).
                // A merged sample is no entry (its view optical depth unflagged).
                let last = lit_samples[CLOUD_LIT_SAMPLES - 1u][li];
                let wy = last.y + lit.y;
                let a = select(0.0, lit.y / wy, wy > 0.0);
                lit_samples[CLOUD_LIT_SAMPLES - 1u][li] = vec4(mix(last.x, lit.x, a), wy, mix(abs(last.z), abs(lit.z), a), mix(last.w, lit.w, a));
            }
            let w = transmittance * (1.0 - step_t);
            depth_sum += w * t;
            depth_weight_sum += w;
            transmittance *= step_t;
            view_od_in_cloud += sigma_t * dt;
            t += dt;
        }

        // Lighting of the recorded samples (sun: light taps, shadow map beyond, multiple
        // scattering; sky and ground ambient). Outside the march loop: inside it, every step on
        // which any of a SIMD group's 32 rays was lit ran the whole lighting for the group (about
        // half the steps for ~1 lit sample per ray), and its registers sized the whole loop.
        for (var lit_i = 0u; lit_i < n_lit; lit_i++) {
            let lit = lit_samples[lit_i][li];
            var t = lit.x;
            var tau_view = lit.z;
            if (tau_view < 0.0) {
                tau_view = -tau_view;
                t = cloud_refine_entry(ray_origin, ray_dir, t, lit.w * sigma_t_unit, tau_view);
            }
            let p = ray_origin + ray_dir * t;
            let lighting = cloud_sample_lighting(p, ray_dir, tau_view, cloud_mip_from_distance(t),
                sigma_s_unit, sigma_t_unit, sky_irr, tap_jitter, lit_i, CLOUD_LIGHT_FULL, lit.w);
            @if(ATM_DBG_OUT_SUN_OD || ATM_DBG_OUT_SUN_TAU) {
                if (dbg_sun.x < 0.0) { dbg_sun = lighting.dbg; }
            }
            // ATM_DBG_OUT_MS: luminance-weighted (field branch fraction, |relative jump| between
            // the branches, inside-field fraction, weight), normalised at the end.
            @if(ATM_DBG_OUT_MS) {
                let d = lighting.dbg;
                if (d.x >= 0.0) {
                    let w = lit.y;
                    let jump = abs(d.z - d.y) / max(max(d.y, d.z), 1e-6);
                    dbg_ms += w * vec4(d.x, jump, d.w, 1.0);
                }
            }
            luminance += lit.y * lighting.radiance;
        }

        if (transmittance < CLOUD_MIN_TRANSMITTANCE) {
            luminance /= max(1.0 - transmittance, 1e-4);
            transmittance = 0.0;
        }
        weighted_depth = select(0.0, depth_sum / depth_weight_sum, depth_weight_sum > 0.0);
        // Pre-composite the aerial perspective in front of the cloud here (half-res, jittered,
        // temporally reconstructed) instead of in the full-res render_sky pass:
        //   rgb = T_ap(0..d) * L_c + (1 - T_c) * L_ap_shadowed(0..d)
        var lum = luminance;
        var haze_on = true;
        @if(CLOUD_NO_HAZE) { haze_on = false; }
        // CloudIsolation: the clouds alone, no aerial perspective in front of them.
        @if(CLOUD_ISOLATE) { haze_on = false; }
        if (haze_on && transmittance < 0.999 && weighted_depth > 0.0) {
            let j = fract(jitter + f32(view.frame_count % 64u) * 0.61803398875);
            var t_ap = sample_transmittance_lut_segment(r, mu, weighted_depth);
            // Similarity-scaled AP transmittance for extended sources (clouds behind haze/Mie):
            // T_sim = exp(-(τ_a + τ_s_ray + (1-g)τ_s_mie)) = T_bal · exp(τ_red),
            // τ_red = ∫ g·σ_s_mie from the transmittance LUT alpha (Rayleigh stays ballistic).
            // Homogeneous-haze MC: τ=1.2 T_bal 0.30 vs MC vis 0.73; T_sim 0.64 (progress run 10).
            // Optional ATM_DBG_AP_BAL keeps ballistic T.
            let tau_red = sample_transmittance_lut_segment_tau_red(r, mu, weighted_depth);
            @if(!ATM_DBG_AP_BAL) {
                // Similarity (delta-scaling, Joseph, Wiscombe & Weinman 1976) applied uniformly:
                // assumes the cloud is extended relative to the haze's forward lobe, so light
                // scattered out of the line of sight is replaced from neighbouring cloud.
                t_ap = t_ap * exp(tau_red);
            }
            var haze = cloud_shadowed_haze(uv, ray_origin, ray_dir, weighted_depth, r, mu, j);
            @if(ATM_DBG_TAP_ONE) { t_ap = vec3(1.0); }
            lum = t_ap * luminance + (1.0 - transmittance) * haze;
        }
        result = vec4(lum * view.exposure, transmittance);
        @if(ATM_DBG_OUT_SUN_OD) { result = dbg_sun; }
        @if(ATM_DBG_OUT_SUN_TAU) { result = dbg_sun; }
        @if(ATM_DBG_OUT_MS) { result = vec4(dbg_ms.xyz / max(dbg_ms.w, 1e-9), dbg_ms.w); }
        @if(ATM_DBG_OUT_H) {
            let ph = ray_origin + ray_dir * weighted_depth;
            let ch = cloud_density_context(length(ph), ph);
            result = vec4(ch.z, ch.x, weighted_depth * 1e-4, transmittance);
        }
    }

    // Thin (ice) layers, lowest first: a shell above the camera goes behind what is composited
    // (nearest first, the lowest), one below in front of it (farthest first, again the lowest).
    if (cloud_layer.thin_count > 0u) {
        var t_scene = 1e30;
        if (depth > 0.0) {
            t_scene = ndc_to_camera_dist(vec3(uv_to_ndc(uv), depth));
        }
        // Slice-depth jitter: blue noise per trace texel and frame, the third STBN channel so it
        // is decorrelated from the cumulus ray start (r) and light taps (g). Indexed by the dense
        // trace texel `id.xy` like the main ray: IGN at the strided half-res pixel `half_px`
        // (a stride of 2 with a per-frame offset) aliased IGN's diagonal lattice into hatching
        // (audit 4, the mechanism already fixed for the main jitter).
        let j = stbn_vec3(id.xy, view.frame_count).b;
        for (var layer = 0u; layer < min(cloud_layer.thin_count, 4u); layer++) {
            result = composite_cirrus(layer, result, &weighted_depth, ray_origin, ray_dir, r, mu, t_scene, j);
        }
    }
    }
    @if(ATM_DBG_OUT_STEPS) { result = dbg_steps; }
    textureStore(out_clouds, id.xy, result);
    textureStore(out_clouds_depth, id.xy, vec4(weighted_depth, 0.0, 0.0, 0.0));
}
