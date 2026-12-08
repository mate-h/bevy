// Coarse cloud signed-distance field (Nubis Cubed, Advances 2023, "SDF" / "Voxel Cloud
// Ray-Marcher"). Three steps:
//   init:  inside/outside of the coarse density (same predicate the raymarch uses to enter fine
//          mode) -> squared-distance seeds (rg) + vertical voxel size (b).
//   edt_x/edt_y/edt_z: separable exact Euclidean distance transform (Felzenszwalb & Huttenlocher
//          2012 lower-envelope form, brute-force within a window) for both the outside and the
//          inside distance. edt_z writes the final signed distance in metres (negative inside).
//   escape: per-voxel escape probability of multiply scattered light (Hillaire 2020 f_ms with the
//          similarity-reduced optical depth, see `escape`), from the extinction written by init.
//   diffusion_source / sor_red / sor_black / diffusion_publish: the diffuse (multiply scattered)
//          sunlight of the cloud field from a delta-Eddington diffusion solve (see `sor`).

import bevy_render::maths::PI;
import package::atmosphere::bindings::{atmosphere, view, lights, settings, cloud_shadow_map, cloud_field_sdf, atmosphere_lut_sampler};
import package::atmosphere::functions::{CLOUD_MIE_MEAN_COS, GOLDEN_RATIO_FRAC};
// The diffusion source's sun optical depth (its pipelines alone set CLOUDS_ENABLED).
@if(CLOUDS_ENABLED)
import package::atmosphere::functions::{cloud_shadow_frame, cloud_shadow_transmittance, cloud_thin_shadow_weight};
// The sky and ground light entering the diffusion solve (CLOUD_SKY_SH_BOUNDARY): the sky's
// harmonics, the ground's sun (transmittance LUT) and skylight (the ground skylight column map).
@if(CLOUD_SKY_SH_BOUNDARY)
import package::atmosphere::bindings::sky_sh;
@if(CLOUD_SKY_SH_BOUNDARY)
import package::atmosphere::functions::{sample_transmittance_lut, cloud_column_map, sample_sky_view_lut};
@if(CLOUD_SKY_SH_BOUNDARY)
import package::atmosphere::clouds::{cloud_column_map_origin, CLOUD_COLUMN_MAP_EXTENT_M};
@if(CLOUD_SKY_SH_BOUNDARY)
import package::light_probe::environment_sh::{sh9_irradiance, excess_light_irradiance};
import package::atmosphere::clouds::{
    cloud_layer,
    cloud_column_at,
    cloud_coarse_from_column,
    cloud_shape_from_column,
    get_cloud_scattering_coeff,
    get_cloud_absorption_coeff,
    cloud_field_origin_from_cell,
    cloud_field_frame_to_atmosphere_xz,
    cloud_field_cell,
    cloud_field_voxel_m,
    CLOUD_FIELD_RES_XY,
    CLOUD_FIELD_RES_Z,
    cloud_shadow_xy_to_uv,
    cloud_field_frame_xz,
    cloud_possible_footprint,
    cloud_far_grid_cell,
    cloud_far_grid_texel,
    cloud_far_grid_tag,
    CLOUD_FAR_GRID_RES_XY,
    CLOUD_FAR_GRID_RES_Z,
    CLOUD_FAR_GRID_CELL_M,
    CLOUD_FIELD_EXTENT_M,
    CLOUD_SUN_OD_RES_XY,
    CLOUD_SUN_OD_RES_Z,
    cloud_sun_od_voxel_m,
    cloud_sun_od_step_m,
    cloud_sun_od_lod,
    cloud_layer_segment,
    cloud_field_uvw,
    get_cloud_medium_density_lod,
    CLOUD_LIGHT_TAP_STEP_M,
    CLOUD_LIGHT_TAP_GROWTH,
    CLOUD_SUN_OD_LOCAL_TAPS,
    CLOUD_LIGHT_LONG_TAP_M,
    voxel_cloud_uvw,
    voxel_cloud_sdf,
    VOXEL_SDF_UNKNOWN,
};
import package::atmosphere::voxel_sun_od::{voxel_sun_od_dir_uvw, voxel_sun_od_exit_m, voxel_sun_od_step_m, voxel_sun_od_point};

@group(0) @binding(40) var out_field_init: texture_storage_3d<rgba16float, write>;
@group(0) @binding(41) var in_field: texture_3d<f32>;
@group(0) @binding(42) var out_field: texture_storage_3d<rgba16float, write>;
@group(0) @binding(43) var out_field_sdf: texture_storage_3d<rgba16float, write>;
// Extinction per voxel (r, m^-1), vertical voxel size (g, m), build cell (ba). Written by init.
@group(0) @binding(45) var out_field_ext: texture_storage_3d<rgba16float, write>;
@group(0) @binding(47) var in_field_ext: texture_3d<f32>;
// Escape probability (r), optical depth to the layer top (g) and bottom (b). Written by escape
// in the same frame as edt_z, so it shares cloud_field_sdf's build cell.
@group(0) @binding(46) var out_field_esc: texture_storage_3d<rgba16float, write>;
// Far empty-space grid (`far_grid`): r = 1 where the cell is certainly clear, g = its world-cell
// tag (`cloud_far_grid_tag`).
@group(0) @binding(61) var out_far_grid: texture_storage_3d<rg32uint, write>;

// Squared distances are stored in xy-voxel units (fp16-safe: < 2048 within the windows).
const BIG: f32 = 60000.0;
// Same threshold as the raymarch's coarse -> fine switch (clouds_raymarch.wesl).
const INSIDE_EPS: f32 = 1e-4;
// Search windows (voxels): ~1.5 km horizontally, the whole layer vertically.
const WIN_XY: i32 = 8;
const WIN_Z: i32 = 31;

fn view_position() -> vec3<f32> {
    let p = (atmosphere.world_to_atmosphere * vec4(view.world_position, 1.0)).xyz;
    let r = length(p);
    let rmin = atmosphere.inner_radius + 1.0;
    return select(p, p / max(r, 1e-6) * rmin, r < rmin);
}

@compute @workgroup_size(8, 8, 1)
fn init(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= CLOUD_FIELD_RES_XY || id.y >= CLOUD_FIELD_RES_XY || id.z >= CLOUD_FIELD_RES_Z) {
        return;
    }
    let vox = cloud_field_voxel_m();
    let thick = cloud_layer.cloud_layer_end - cloud_layer.cloud_layer_start;
    let dz = thick / f32(CLOUD_FIELD_RES_Z);
    let cell = cloud_field_cell(view_position());
    let xz = cloud_field_frame_to_atmosphere_xz(cloud_field_origin_from_cell(cell) + (vec2<f32>(id.xy) + 0.5) * vox);
    let r = cloud_layer.cloud_layer_start + (f32(id.z) + 0.5) * dz;
    let p = vec3(xz.x, sqrt(max(r * r - dot(xz, xz), 0.0)), xz.y);
    // One column (weather, profile) for the coarse test and the fine density (r is inside the
    // layer by construction).
    let column = cloud_column_at(length(p), p);
    let coarse = cloud_coarse_from_column(column) * cloud_layer.cloud_density;
    let inside = coarse > INSIDE_EPS;
    // a: optical depth of the voxel's vertical extent (same mip-3 density as the shadow map),
    // blurred by edt_x/edt_y and summed by edt_z into the column optical depth.
    var od = 0.0;
    if (coarse > 0.0) {
        od = cloud_shape_from_column(column, AO_DENSITY_MIP) * cloud_layer.cloud_density
            * (get_cloud_scattering_coeff() + get_cloud_absorption_coeff()) * dz;
    }
    // r: squared distance to the nearest inside voxel, g: to the nearest outside voxel.
    // b: the build cell (x at z = 0, z at z = 1) and dz / vox (z >= 2) travel to edt_z.
    let cell_c = select(select(dz / vox, cell.y, id.z == 1u), cell.x, id.z == 0u);
    textureStore(out_field_init, id, vec4(select(BIG, 0.0, inside), select(0.0, BIG, inside), cell_c, od));
    textureStore(out_field_ext, id, vec4(od / dz, dz, cell));
}

// Escape probability of multiply scattered light, P_esc(x) = (1/4pi) ∫ exp(-tau'(x, w)) dw, with
// the similarity-reduced optical depth tau' = (1 - <cos>) tau (Joseph, Wiscombe & Weinman 1976:
// for orders >= 2 a forward-scattering medium acts like an isotropic one with sigma (1 - g)).
// The cloud pass turns it into Hillaire 2020's transfer fraction f_ms = albedo (1 - P_esc) and
// the series 1 / (1 - f_ms). Validated against MC (validation/sky/ms_depth_mc.py,
// ms_models_vs_mc.py). Quadrature: the 14 cube directions (6 faces, 8 corners), equal weights.
// March: steps growing x1.35 from 40 m (12 steps, ~4 km) through the voxel extinction; the
// layer top/bottom and the grid side end the path (no cloud beyond). Stored at half the field's
// horizontal resolution (375 m): P_esc varies over the reduced mean free path 1/((1-g) sigma),
// ~400 m at full density.
const ESC_STEPS: u32 = 12u;
const ESC_STEP0_M: f32 = 40.0;
const ESC_STEP_GROWTH: f32 = 1.35;
const ESC_XY_DOWNSAMPLE: u32 = 2u;
const ESC_DIRS: array<vec3<f32>, 14> = array(
    vec3(1.0, 0.0, 0.0), vec3(-1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0),
    vec3(0.0, -1.0, 0.0), vec3(0.0, 0.0, 1.0), vec3(0.0, 0.0, -1.0),
    vec3(0.57735, 0.57735, 0.57735), vec3(-0.57735, 0.57735, 0.57735),
    vec3(0.57735, -0.57735, 0.57735), vec3(-0.57735, -0.57735, 0.57735),
    vec3(0.57735, 0.57735, -0.57735), vec3(-0.57735, 0.57735, -0.57735),
    vec3(0.57735, -0.57735, -0.57735), vec3(-0.57735, -0.57735, -0.57735),
);

@compute @workgroup_size(4, 4, 4)
fn escape(@builtin(global_invocation_id) id: vec3<u32>) {
    let res_xy = CLOUD_FIELD_RES_XY / ESC_XY_DOWNSAMPLE;
    if (id.x >= res_xy || id.y >= res_xy || id.z >= CLOUD_FIELD_RES_Z) {
        return;
    }
    // Centre of the 2x2 block in field-voxel coordinates.
    let centre = vec3(vec2<f32>(id.xy * ESC_XY_DOWNSAMPLE) + 0.5 * f32(ESC_XY_DOWNSAMPLE), f32(id.z) + 0.5);
    let e0 = textureLoad(in_field_ext, vec3<u32>(id.xy * ESC_XY_DOWNSAMPLE, id.z), 0);
    let dz = e0.g;
    let vox = cloud_field_voxel_m();
    // Grid space (voxels): x, y horizontal (field xy), z vertical.
    let scale = vec3(1.0 / vox, 1.0 / vox, 1.0 / max(dz, 1e-3));
    let res = vec3(f32(CLOUD_FIELD_RES_XY), f32(CLOUD_FIELD_RES_XY), f32(CLOUD_FIELD_RES_Z));
    let k = 1.0 - CLOUD_MIE_MEAN_COS;
    var p_esc = 0.0;
    var tau_vert = vec2(0.0);
    for (var d = 0u; d < 14u; d++) {
        let dir = ESC_DIRS[d] * scale;
        var t = 0.0;
        var dt = ESC_STEP0_M;
        var tau = 0.0;
        for (var s = 0u; s < ESC_STEPS; s++) {
            let q = centre + dir * (t + 0.5 * dt);
            if (any(q < vec3(0.0)) || any(q >= res)) { break; }
            tau += textureLoad(in_field_ext, vec3<i32>(q), 0).r * dt;
            t += dt;
            dt *= ESC_STEP_GROWTH;
        }
        p_esc += exp(-k * tau);
        // Directions 4 and 5 are straight up and down (grid z): the column above and below,
        // for the ambient (clouds_raymarch `cloud_ambient_term`).
        if (d == 4u) { tau_vert.x = tau; }
        if (d == 5u) { tau_vert.y = tau; }
    }
    textureStore(out_field_esc, id, vec4(p_esc / 14.0, tau_vert, 0.0));
}

// One workgroup per grid line: the line is loaded into workgroup memory once, so each voxel's
// windowed min reads shared memory instead of 2*WIN+1 global texels (was ~5.7 ms, bandwidth bound).
var<workgroup> line: array<vec2<f32>, 256>;
var<workgroup> line_od: array<f32, 256>;
var<workgroup> line_cell: array<f32, 32>;

// Cloud AO (UE5 volumetric clouds: a top-down cloud optical-depth map, blurred, occludes the
// sky light on the ground). Gaussian blur of the voxel optical depth along x and y, sigma in
// voxels (~ 750 m, of the order of the cloud-base height times the skylight cone).
const AO_BLUR_SIGMA: f32 = 4.0;
const AO_DENSITY_MIP: f32 = 3.0;

fn blur_line(lane: u32, n: u32) -> f32 {
    var acc = 0.0;
    var wsum = 0.0;
    let c = i32(lane);
    for (var k = -WIN_XY; k <= WIN_XY; k++) {
        let j = clamp(c + k, 0, i32(n) - 1);
        let w = exp(-0.5 * f32(k * k) / (AO_BLUR_SIGMA * AO_BLUR_SIGMA));
        acc += w * line_od[j];
        wsum += w;
    }
    return acc / wsum;
}

fn edt_line(lane: u32, n: u32, win: i32, s: f32) -> vec2<f32> {
    var best = vec2(BIG);
    let c = i32(lane);
    for (var k = -win; k <= win; k++) {
        let j = c + k;
        if (j < 0 || j >= i32(n)) { continue; }
        let d = f32(k) * s;
        best = min(best, line[j] + vec2(d * d));
    }
    return best;
}

// Dispatch (1, RES_XY, RES_Z): lane = x.
@compute @workgroup_size(128, 1, 1)
fn edt_x(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let q = vec3<i32>(i32(lane), i32(wg.y), i32(wg.z));
    let v = textureLoad(in_field, q, 0);
    line[lane] = v.xy;
    line_od[lane] = v.w;
    workgroupBarrier();
    textureStore(out_field, q, vec4(edt_line(lane, CLOUD_FIELD_RES_XY, WIN_XY, 1.0), v.z, blur_line(lane, CLOUD_FIELD_RES_XY)));
}

// Dispatch (RES_XY, 1, RES_Z): lane = y.
@compute @workgroup_size(128, 1, 1)
fn edt_y(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let q = vec3<i32>(i32(wg.x), i32(lane), i32(wg.z));
    let v = textureLoad(in_field, q, 0);
    line[lane] = v.xy;
    line_od[lane] = v.w;
    workgroupBarrier();
    textureStore(out_field, q, vec4(edt_line(lane, CLOUD_FIELD_RES_XY, WIN_XY, 1.0), v.z, blur_line(lane, CLOUD_FIELD_RES_XY)));
}

// Dispatch (RES_XY, RES_XY, 1): lane = z.
@compute @workgroup_size(32, 1, 1)
fn edt_z(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let q = vec3<i32>(i32(wg.x), i32(wg.y), i32(lane));
    let v4 = textureLoad(in_field, q, 0);
    line_cell[lane] = v4.z;
    workgroupBarrier();
    let dz = line_cell[2];
    line[lane] = v4.xy;
    line_od[lane] = v4.w;
    workgroupBarrier();
    var column_od = 0.0;
    for (var k = 0u; k < CLOUD_FIELD_RES_Z; k++) {
        column_od += line_od[k];
    }
    let v = edt_line(lane, CLOUD_FIELD_RES_Z, WIN_Z, dz) ;
    let vox = cloud_field_voxel_m();
    // Voxel centres -> surface: the boundary lies half a voxel between an inside and an outside
    // centre (smallest voxel axis).
    let half = 0.5 * min(1.0, dz);
    // Nothing found inside the window: the window radius is a safe lower bound.
    let d_out = min(sqrt(v.x), f32(WIN_XY));
    let d_in = min(sqrt(v.y), f32(WIN_XY));
    let sdf = select(d_out - half, half - d_in, v.x == 0.0) * vox;
    textureStore(out_field_sdf, q, vec4(sdf, column_od, line_cell[0], line_cell[1]));
}

// ---------------------------------------------------------------------------------------------
// Diffuse sunlight: the delta-Eddington diffusion equation on the field's cells (Joseph, Wiscombe &
// Weinman 1976: forward peak g^2 left in the direct beam, sigma' = (1 - g^2) sigma, g' = g / (1 + g)),
// for U = 4 pi J_diff per unit sun irradiance (the cloud pass's multiple-scattering source is
// E U / (4 pi) per unit sigma_s). The Eddington moments of the delta-scaled equation (albedo 1,
// diffuse radiance I = (U + 3 F.w) / (4 pi), beam T' along s_b = -l) are
//     div F = sigma' T',                                       (zeroth)
//     grad U / 3 = -sigma' (1 - g') F + sigma' g' T' s_b,       (first; Shettle & Weinman 1970,
//                                                                JWW 1976 eq. 5-6 in 3D)
// so F = -D grad U + g T' s_b with D = 1 / (3 sigma' (1 - g')) = 1 / (3 (1 - g) sigma) (the
// transport coefficient: sigma' (1 - g') = (1 - g) sigma) and g' / (1 - g') = g. With
// div(T' s_b) = -sigma' T' (the beam's attenuation, pointwise):
//     -div(D grad U) = sigma' T' / (1 - g') = (1 + g) sigma' T'_sun,   D = 1 / (3 (1 - g) sigma),
// and the Marshak condition (no diffuse light entering, U / 4 - F.n / 2 = 0, i.e. F.n = U / 2) is
// on the total F, beam part g T' (s_b . n) included (`diffusion_source_cell`). This conserves
// energy: the light leaving the cloud is the beam's deposit sigma' T' (bevy-e3a.15; the former
// D = 1 / (3 sigma'), source (1 + g') sigma' T', Marshak on -D grad U dropped the (1 - g') of the
// first moment and put out (1 + g') = 1.47 x the deposit; slab vs Monte Carlo, optical depth
// 12-50: field 1.26-1.50 x -> 0.90-1.04 x, reflected + transmitted 1.47 -> 1.00,
// scratchpad e3a14/slab1d.py; ATM_DBG_DIFF_OLD_EDDINGTON keeps the former).
// T'_sun is the delta-scaled transmittance toward the sun through the field at the cell centre
// (its cell average: `diffusion_source_cell`, bevy-e3a.14), solved on the cloud
// cells (sigma > DIFF_SIGMA_MIN) with the Marshak condition at every face to clear air or the grid
// edge. The diffuse light at a point depends
// on the whole cloud around it (it peaks inside the sunlit side and falls toward the far side),
// which no local estimate reproduces: against a 3D Monte Carlo of the IPRT C2 cube (Emde et al.
// 2019) the solve (the former form) gives 0.82 x the MC field at 100 m cells, 0.65-0.69 x on this
// grid, where the escape series gives 0.44 x (.clouds-handoff/validation/iprt_c2/c2_field.py, c2_sor.py).
// Red-black successive over-relaxation in place, warm-started from the previous frame: 32
// iterations converge from zero (0.3 %), 1-2 track a sun moved by 2 degrees.
//
// Sky and ground light (CLOUD_SKY_SH_BOUNDARY; diff_src.gba, diff_u.gba, absolute radiance x 4 pi,
// r stays the sun's per unit irradiance): the same equation with no volume source, driven by the
// diffuse light entering through the open faces. The Marshak condition states the incoming
// hemispheric flux: with the P1 radiance I = (U + 3 F.w) / (4 pi), the flux into the cloud through
// a face of outward normal n is U / 4 - F.n / 2 = F_in, so the net outward flux is
// F.n = U / 2 - 2 F_in (F_in = 0 is the condition above). With the half-cell ghost value U_f
// (F.n = 2 D (U_c - U_f) / h) this gives F.n = 2 D (U_c - 4 F_in) / (h + 4 D): the face's usual
// diagonal term plus a source 8 D F_in / (h (h + 4 D)) per unit volume, which
// `diffusion_boundary_source` writes into diff_src.gba (the operator is the sun's, so one SOR
// sweep solves both). F_in is the irradiance on the face from the clear air outside it
// (`diffusion_face_irradiance`). Check: an isotropic radiance L on every face of a conservative
// cloud gives U = 4 pi L with F.n = 0 everywhere, the uniform field it must be. The cloud pass
// reads U.gba / (4 pi) as its ambient mean intensity where the solve has a value, in place of the
// two-stream slab term, so sky and ground light enter once (clouds_raymarch.wesl).
@group(0) @binding(55) var diff_src: texture_storage_3d<rgba32float, read_write>;
@group(0) @binding(56) var diff_u: texture_storage_3d<rgba32float, read_write>;
@group(0) @binding(57) var out_field_diff: texture_storage_3d<rgba16float, write>;
// The sky and ground light's solution for the cloud pass (rgb: 4 pi J pre-exposed, a: 1 where
// the solve has a value).
@if(CLOUD_SKY_SH_BOUNDARY)
@group(0) @binding(67) var out_field_diff_amb: texture_storage_3d<rgba16float, write>;
// The solution and source moved with the grid (z < RES_Z: U, above: the source).
@group(0) @binding(58) var diff_tmp: texture_storage_3d<rgba32float, read_write>;
// (0, 1): the build cell the solution and source are indexed by; (2, 3): the pending shift.
@group(0) @binding(60) var diff_state: texture_storage_3d<r32float, read_write>;

const DIFF_SIGMA_MIN: f32 = 1e-4;
const DIFF_OMEGA: f32 = 1.85;
const DIFF_SUN_STEPS: u32 = 16u;

fn diff_g() -> vec2<f32> {
    let g = CLOUD_MIE_MEAN_COS;
    return vec2(1.0 - g * g, g / (1.0 + g));
}

fn field_in_range(id: vec3<i32>) -> bool {
    return all(id >= vec3(0)) && all(id < vec3(i32(CLOUD_FIELD_RES_XY), i32(CLOUD_FIELD_RES_XY), i32(CLOUD_FIELD_RES_Z)));
}

/// Optical depth toward the first directional light from p, past the field's own march, from the
/// cloud shadow map (one texel: the field's cells are coarser than its texels), including the thin
/// layers above p; 0 off the map. Only beyond the march: inside a cloud the map's front depth and
/// mean extinction give 5-10x too little optical depth (hero/backlit views against the light
/// taps, ATM_DBG_OUT_SUN_TAU), as for the cloud pass's own lookup past its light taps.
@if(CLOUDS_ENABLED)
fn diffusion_sun_tau_beyond(p: vec3<f32>, l: vec3<f32>) -> f32 {
    let frame = cloud_shadow_frame(l);
    let extent = settings.cloud_shadow_map_extent;
    let rel = p - frame.anchor;
    let xy = vec2(dot(rel, frame.bx), dot(rel, frame.by));
    if (!frame.mapped || extent <= 0.0 || any(abs(xy) > vec2(extent))) {
        return 0.0;
    }
    let d_sample = dot(rel, normalize(-l)) + 2.0 * extent;
    let size = vec2<i32>(textureDimensions(cloud_shadow_map));
    let texel = clamp(vec2<i32>(cloud_shadow_xy_to_uv(xy, extent) * vec2<f32>(size)), vec2(0), size - 1);
    let q = textureLoad(cloud_shadow_map, texel, 0);
    let t = cloud_shadow_transmittance(q.rgb, d_sample) * exp(-cloud_thin_shadow_weight(p) * q.a);
    return -log(max(t, 1e-6));
}

/// The diffusion coefficient D of the solve at extinction `sigma`: 1 / (3 (1 - g) sigma) (the
/// derivation above; `ATM_DBG_DIFF_OLD_EDDINGTON`: the former 1 / (3 (1 - g^2) sigma)).
fn diffusion_d(sigma: f32) -> f32 {
    var k = 1.0 - CLOUD_MIE_MEAN_COS;
    @if(ATM_DBG_DIFF_OLD_EDDINGTON) { k = diff_g().x; }
    return 1.0 / (3.0 * k * sigma);
}

/// Whether the field cell q is a cloud cell of the solve (out of the grid: no).
fn diffusion_is_cloud(q: vec3<i32>) -> bool {
    return field_in_range(q) && textureLoad(in_field_ext, q, 0).r > DIFF_SIGMA_MIN;
}

/// Source of one cell: (1 + g) sigma' <T'_sun> plus the beam's flux in its Marshak faces (the
/// derivation above), the sun's optical depth marched toward the first directional light through
/// the field's extinction (16 steps growing from 40 m, ~14 km) and the shadow map beyond the
/// march's end (clouds past the grid, the thin layers).
///
/// <T'_sun> is the cell average of exp(-sigma' tau_sun), not its value at the centre (bevy-e3a.14):
/// cumulus cells (187.5 x 187.5 x 78 m, sigma 0.05-0.4 /m) are 3-30 reduced optical depths
/// thick along the sun, and the centre value missed most of the beam's deposit in the cell
/// (exp(-x) of it in the thick limit; slab at sigma 0.16 /m, sun 35 deg: 0.42 x the energy). Model:
/// within the cell the delta-scaled optical depth grows linearly from the cell's sunlit face at
/// the rate sigma' / |s_a| along that face's axis a (exact in a layer of the cell's extinction
/// whose surface is that face), so with x = sigma' h_a / (2 |s_a|) (half the cell's reduced
/// optical depth along the sun across axis a) and T'_e the transmittance at the face,
///     <T'> = T'_e (1 - exp(-2 x)) / (2 x) = T'_c sinh(x) / x,
/// the face values T'_e (sunlit face), T'_e exp(-2x) (opposite face) and T'_c = T'_e exp(-x)
/// (the axis' other faces) for the Marshak beam terms. The face: the sun-side face open to clear
/// air (or the grid edge) with the shortest chord h_a / |s_a|; inside a cloud (no open sun-side
/// face) the cell's own exit face along the sun from its centre. The march runs from the centre
/// with the cell's own part (sigma times the half chord to its exit) exact, T'_e from the march's
/// optical depth less x / (1 - g^2) sigma. Homogeneous box on this grid, sun 35 deg, rendered
/// as the cloud pass reads the solve (scratchpad e3a14/box3d.py, box_split.py): this
/// cell average within 0.88-1.03 x the exact (6^3-point) average's image on every face, the
/// centre value 0.17-0.31 x. Off by default (the centre value; `ATM_DBG_DIFF_CELL_AVG_SOURCE` turns
/// it on, with the deposit split below unless `ATM_DBG_DIFF_NO_SPLIT`): the average alone, put
/// at the node, over-brightened sunlit faces 1.3-1.7 x (bevy-e3a.14 review). With the split, the
/// box's images are within 0.95-0.97 x of a fine (h/8) solve on the top and front faces but 1.57-1.67 x
/// on the unlit back and side faces (the centre value: 1.33-1.42 x; the mean-filled readout), and the hero
/// front-lit cloud sunlight is 1.19 x the reference without cloud-to-cloud light (centre 0.91 x).
@if(CLOUDS_ENABLED)
fn diffusion_source_cell(id: vec3<u32>) {
    if (id.x >= CLOUD_FIELD_RES_XY || id.y >= CLOUD_FIELD_RES_XY || id.z >= CLOUD_FIELD_RES_Z) {
        return;
    }
    let e = textureLoad(in_field_ext, id, 0);
    let gg = diff_g();
    var src = vec4(0.0);
    if (e.r > DIFF_SIGMA_MIN && lights.n_directional_lights > 0u) {
        let l = lights.directional_lights[0].direction_to_light;
        let vox = cloud_field_voxel_m();
        let hz = max(e.g, 1e-3);
        // Grid space (voxels): x, y horizontal (atmosphere xz), z vertical.
        let dir = vec3(l.x / vox, l.z / vox, l.y / hz);
        let res = vec3(f32(CLOUD_FIELD_RES_XY), f32(CLOUD_FIELD_RES_XY), f32(CLOUD_FIELD_RES_Z));
        let centre = vec3<f32>(id) + 0.5;
        // The light along the grid axes, the cell's size, and the half chords h_a / (2 |s_a|) (m).
        let lg = vec3(l.x, l.z, l.y);
        let h = vec3(vox, vox, hz);
        let half_chord = 0.5 * h / max(abs(lg), vec3(1e-6));
        let c = vec3<i32>(id);
        // The exit face along the sun from the centre (the shortest half chord), and the open
        // sun-side face with the shortest half chord.
        var exit_axis = 0;
        var open_axis = -1;
        for (var a = 0; a < 3; a++) {
            if (half_chord[a] < half_chord[exit_axis]) { exit_axis = a; }
            if (abs(lg[a]) < 1e-6) { continue; }
            var o = vec3(0);
            o[a] = select(-1, 1, lg[a] > 0.0);
            if (!diffusion_is_cloud(c + o) && (open_axis < 0 || half_chord[a] < half_chord[open_axis])) {
                open_axis = a;
            }
        }
        let face_axis = select(exit_axis, open_axis, open_axis >= 0);
        var tau = e.r * half_chord[exit_axis];
        var t = half_chord[exit_axis];
        @if(!ATM_DBG_DIFF_CELL_AVG_SOURCE) {
            tau = 0.0;
            t = 0.0;
        }
        var dt = ESC_STEP0_M;
        for (var s = 0u; s < DIFF_SUN_STEPS; s++) {
            let q = centre + dir * (t + 0.5 * dt);
            if (any(q < vec3(0.0)) || any(q >= res)) { break; }
            tau += textureLoad(in_field_ext, vec3<i32>(q), 0).r * dt;
            t += dt;
            dt *= ESC_STEP_GROWTH;
        }
        // The cell centre in atmosphere space (as `init`, with the extinction's own build cell,
        // where the cloud it holds is this frame).
        let xz = cloud_field_frame_to_atmosphere_xz(cloud_field_origin_from_cell(e.ba) + (vec2<f32>(id.xy) + 0.5) * vox);
        let r = cloud_layer.cloud_layer_start + (f32(id.z) + 0.5) * e.g;
        let p = vec3(xz.x, sqrt(max(r * r - dot(xz, xz), 0.0)), xz.y);
        tau += diffusion_sun_tau_beyond(p + l * t, l);
        // Delta-scaled: x the cell's half reduced optical depth across the face axis, tau_e the
        // reduced optical depth to the sunlit face (from the centre's, which the march holds).
        let x = gg.x * e.r * half_chord[face_axis];
        let tau_e = max(gg.x * tau - x, 0.0);
        // (1 - exp(-2x)) / (2x), its series below 1e-3.
        let avg = select((1.0 - exp(-2.0 * x)) / (2.0 * x), 1.0 - x, x < 1e-3);
        var t_mean = exp(-tau_e) * avg;
        @if(!ATM_DBG_DIFF_CELL_AVG_SOURCE) { t_mean = exp(-gg.x * tau); }
        @if(ATM_DBG_DIFF_OLD_EDDINGTON) {
            src.x = (1.0 + gg.y) * gg.x * e.r * t_mean;
        }
        @if(!ATM_DBG_DIFF_OLD_EDDINGTON) {
            // Volume part sigma' <T'> / (1 - g'), and per Marshak face the beam's flux
            // b = g T'_f (s_b . n) in F.n = U_f / 2: with the half-cell ghost U_f,
            // 2 D (U_c - U_f) / h + b = U_f / 2 gives an outflow 2 D U_c / (h + 4 D)
            // - 4 D b / (h + 4 D), i.e. the usual diagonal and a source 4 D b / (h (h + 4 D)) per
            // unit volume (negative on the sunlit faces, s_b . n < 0).
            let g = CLOUD_MIE_MEAN_COS;
            let d = diffusion_d(e.r);
            var q = (1.0 + g) * gg.x * e.r * t_mean;
            // The split's direct flux through the sunlit face (per unit area), for the readout.
            var j_dir = 0.0;
            @if(ATM_DBG_DIFF_CELL_AVG_SOURCE && !ATM_DBG_DIFF_NO_SPLIT) {
                // Deposit split: the cell average puts the deposit of the outer ~1/sigma' at
                // the node, which inflates U_c and feeds the unlit faces. The half cell between
                // the open sunlit face and the node as a 1D element (the node held, the face
                // Marshak: U = 0 at 2D outside it): a deposit at depth z0 leaves through the face
                // with probability (h/2 - z0) / (h/2 + 2D). Over the deposit exp(-z / ell) on
                // [0, h], ell = |s_a| / sigma', x = h / (2 ell):
                //   phi = (x - 1 + e^-x) / ((x + 2D / ell)(1 - e^-2x))
                // leaves directly (not in U); the node keeps q (1 - phi). Slab on this grid vs a
                // fine solve: top cell U 1.04-1.10 x (cell average alone 1.2-3.5 x), R + T
                // unchanged (scratchpad e3a14/slab1d.py).
                if (open_axis >= 0) {
                    let ell = abs(lg[open_axis]) / (gg.x * e.r);
                    let b = 2.0 * d / ell;
                    let phi = select((x - 1.0 + exp(-x)) / ((x + b) * (1.0 - exp(-2.0 * x))),
                        x / (4.0 * (x + b)), x < 1e-3);
                    j_dir = q * h[open_axis] * phi;
                    q *= 1.0 - phi;
                }
            }
            for (var k = 0; k < 6; k++) {
                let axis = k / 2;
                var o = vec3(0);
                o[axis] = select(-1, 1, (k & 1) == 1);
                if (diffusion_is_cloud(c + o)) { continue; }
                // T'_f: on the face axis the sunlit face (o along the light) has tau_e, the
                // opposite one tau_e + 2x; the other faces the centre's tau_e + x.
                var tau_f = tau_e + x;
                if (axis == face_axis) {
                    tau_f = select(tau_e + 2.0 * x, tau_e, f32(o[axis]) * lg[axis] > 0.0);
                }
                @if(!ATM_DBG_DIFF_CELL_AVG_SOURCE) { tau_f = gg.x * tau; }
                let b = g * (-lg[axis] * f32(o[axis])) * exp(-tau_f);
                let hh = h[axis];
                q += 4.0 * d * b / (hh * (hh + 4.0 * d));
                @if(ATM_DBG_CLOUD_EXCHANGE) {
                    q += 8.0 * d * diffusion_exchange_in(c, axis, o[axis], hz) / (hh * (hh + 4.0 * d));
                }
            }
            src.x = q;
            // For the ghost readout (`diffusion_ghost`): the face transmittances' optical
            // depths (y: tau'_e, the sunlit face of the face axis; z: x + 1024 x face axis) and
            // the split's direct flux (w). The sky's channels hold the sky's source instead.
            var tau_y = tau_e;
            var x_z = x;
            @if(!ATM_DBG_DIFF_CELL_AVG_SOURCE) {
                tau_y = gg.x * tau;
                x_z = 0.0;
            }
            src = vec4(q, tau_y, min(x_z, 1000.0) + 1024.0 * f32(face_axis), j_dir);
        }
    }
    @if(CLOUD_SKY_SH_BOUNDARY) {
        if (e.r > DIFF_SIGMA_MIN) {
            src = vec4(src.x, diffusion_boundary_source(id, e));
        }
    }
    textureStore(diff_src, id, src);
}

/// E / pi of the sky's harmonics (and excess lights) at the atmosphere-space normal `n`, in
/// absolute units (the probe is pre-exposed by the view that renders it, taken as this view).
/// `ATM_DBG_SKY_SH_LUT_TOP`: the clear sky-view LUT at radius `r` instead (the slab term's
/// source), cosine-weighted quadrature of the hemisphere around `n` (mu = sqrt(1 - u) for
/// stratified u, golden-angle azimuths: the plain mean of the samples is E / pi, as
/// `sample_sky_irradiance` in clouds_raymarch.wesl), so that the boundary formulation can be
/// measured apart from the probe's position at the camera.
@if(CLOUD_SKY_SH_BOUNDARY)
fn sky_sh_irradiance_over_pi(n: vec3<f32>, r: f32) -> vec3<f32> {
    @if(ATM_DBG_SKY_SH_LUT_TOP) {
        let t = normalize(cross(n, select(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0), abs(n.x) > 0.9)));
        let b = cross(n, t);
        var sum = vec3(0.0);
        for (var i = 0u; i < 16u; i++) {
            let u = (f32(i) + 0.5) / 16.0;
            let mu = sqrt(1.0 - u);
            let s = sqrt(u);
            let a = f32(i) * 2.399963;
            sum += sample_sky_view_lut(r, n * mu + (t * cos(a) + b * sin(a)) * s);
        }
        return sum / 16.0;
    }
    // Environment maps are oriented in world space.
    let n_world = normalize((atmosphere.atmosphere_to_world * vec4(n, 0.0)).xyz);
    var e = sh9_irradiance(sky_sh.coefficients, n_world);
    for (var i = 0u; i < sky_sh.excess_count; i++) {
        e += excess_light_irradiance(sky_sh.excess_directions[i].xyz, sky_sh.excess_radiances[i].rgb, n_world);
    }
    return e / view.exposure;
}

/// Radiant exitance of the Lambertian ground under the cell at atmosphere-space `xz`:
/// albedo (E_sun V + E_sky), V the cloud shadow map's sun transmittance at the ground point
/// (the thin layers included), E_sky the ground skylight column map (cloud-occluded, converged;
/// the sky's harmonics at the camera where the map does not reach). The same quantities the
/// cloud pass's two-stream ground term uses (`ground_rad` in clouds_raymarch.wesl), at one point
/// per 187 m cell instead of its disc averages: the solve spreads it over the cloud.
@if(CLOUD_SKY_SH_BOUNDARY)
fn diffusion_ground_exitance(xz: vec2<f32>) -> vec3<f32> {
    let r_g = atmosphere.inner_radius;
    let p_g = vec3(xz.x, sqrt(max(r_g * r_g - dot(xz, xz), 0.0)), xz.y);
    let up_g = normalize(p_g);
    var e_sun = vec3(0.0);
    if (lights.n_directional_lights > 0u) {
        let l = lights.directional_lights[0].direction_to_light;
        let mu_g = dot(l, up_g);
        let vis = exp(-diffusion_sun_tau_beyond(p_g, l));
        e_sun = lights.directional_lights[0].color.rgb * sample_transmittance_lut(r_g, mu_g) * max(mu_g, 0.0) * vis;
    }
    var e_sky = PI * sky_sh_irradiance_over_pi(up_g, r_g);
    let camera_xz = (atmosphere.world_to_atmosphere * vec4(view.world_position, 1.0)).xz;
    let uv = (xz - cloud_column_map_origin(camera_xz)) / (2.0 * CLOUD_COLUMN_MAP_EXTENT_M);
    if (all(uv >= vec2(0.0)) && all(uv <= vec2(1.0))) {
        // Stored pre-exposed, as the sky-view LUT.
        e_sky = textureSampleLevel(cloud_column_map, atmosphere_lut_sampler, uv, 0.0).gba / view.exposure;
    }
    return atmosphere.ground_albedo * (e_sun + e_sky);
}

/// The diffuse irradiance F_in entering a cloud cell through an open face of outward normal
/// `n` (atmosphere space, `up` the cell's vertical), given the ground's exitance `m_g` below it:
/// - top (n = up): the sky's irradiance E(up) = pi (E/pi)_SH(up); the clamped cosine at the
///   zenith normal excludes the probe's lower hemisphere.
/// - base (n = -up): the ground's exitance (Lambert: pi L_g = albedo (E_sun V + E_sky)).
/// - sides: the harmonics' irradiance at n, whose lower half is the probe's own ground (the
///   camera's foot point, one shadow state for the whole field), replaced by the column's
///   ground: a uniform lower hemisphere of radiance L contributes pi L / 2 to a vertical face
///   and pi L = E_SH(-up) to the nadir normal, so E(n) = E_SH(n) + (pi L_g - E_SH(-up)) / 2.
@if(CLOUD_SKY_SH_BOUNDARY)
fn diffusion_face_irradiance(n: vec3<f32>, up: vec3<f32>, r: f32, m_g: vec3<f32>) -> vec3<f32> {
    let vertical = dot(n, up);
    if (vertical > 0.5) {
        return PI * sky_sh_irradiance_over_pi(up, r);
    }
    if (vertical < -0.5) {
        return m_g;
    }
    let e_side = PI * sky_sh_irradiance_over_pi(n, r);
    let e_nadir = PI * sky_sh_irradiance_over_pi(-up, r);
    return max(e_side + 0.5 * (m_g - e_nadir), vec3(0.0));
}

/// The sky and ground light's source of a cloud cell: 8 D F_in / (h (h + 4 D)) summed over its
/// faces open to clear air or the grid edge (the Marshak derivation above), absolute radiance
/// units. Face normals: the atmosphere's x/z axes for the horizontal faces (the grid is a
/// translation of atmosphere space) and the cell's vertical for the top and base.
@if(CLOUD_SKY_SH_BOUNDARY)
fn diffusion_boundary_source(id: vec3<u32>, e: vec4<f32>) -> vec3<f32> {
    let d = diffusion_d(e.r);
    let vox = cloud_field_voxel_m();
    let hz = max(e.g, 1e-3);
    let xz = cloud_field_frame_to_atmosphere_xz(cloud_field_origin_from_cell(e.ba) + (vec2<f32>(id.xy) + 0.5) * vox);
    let r = cloud_layer.cloud_layer_start + (f32(id.z) + 0.5) * e.g;
    let up = normalize(vec3(xz.x, sqrt(max(r * r - dot(xz, xz), 0.0)), xz.y));
    var m_g = vec3(0.0);
    var have_ground = false;
    let c = vec3<i32>(id);
    var src = vec3(0.0);
    for (var k = 0; k < 6; k++) {
        let axis = k / 2;
        var o = vec3(0);
        o[axis] = select(-1, 1, (k & 1) == 1);
        let q = c + o;
        if (field_in_range(q) && textureLoad(in_field_ext, q, 0).r > DIFF_SIGMA_MIN) {
            continue;
        }
        // Grid x, y, z -> atmosphere x, z, up.
        let n = f32(o[axis]) * select(select(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0), axis == 1), up, axis == 2);
        // The ground's exitance, once, for the base and the sides (not the top).
        if (!have_ground && (axis != 2 || o.z < 0)) {
            m_g = diffusion_ground_exitance(xz);
            have_ground = true;
        }
        let h = select(vox, hz, axis == 2);
        src += 8.0 * d * diffusion_face_irradiance(n, up, r, m_g) / (h * (h + 4.0 * d));
    }
    return src;
}

/// The source of every cell (a full build).
@if(CLOUDS_ENABLED)
@compute @workgroup_size(4, 4, 4)
fn diffusion_source(@builtin(global_invocation_id) id: vec3<u32>) {
    diffusion_source_cell(id);
}

/// The source of one cell in every 2 x 2 x 2 block (the frame's corner, frame mod 8), dispatched
/// over an eighth of the cells: each frame refreshes 1/8 of the cells spread over the whole field
/// (layers instead put the cloudy middle of the layer in two frames: 0.13-0.57 ms), all of them
/// every 8 frames (the field's own rebuild cadence).
@if(CLOUDS_ENABLED)
@compute @workgroup_size(4, 4, 4)
fn diffusion_source_slice(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = view.frame_count % 8u;
    diffusion_source_cell(2u * id + vec3(k & 1u, (k >> 1u) & 1u, k >> 2u));
}

/// One colour of a red-black sweep, dispatched over half the cells in x: cell x = 2 i + the
/// parity of (y + z + colour), so every invocation updates a cell of that colour.
fn sor(half_id: vec3<u32>, parity: u32) {
    let id = vec3(2u * half_id.x + ((half_id.y + half_id.z + parity) & 1u), half_id.y, half_id.z);
    if (id.x >= CLOUD_FIELD_RES_XY || id.y >= CLOUD_FIELD_RES_XY || id.z >= CLOUD_FIELD_RES_Z) {
        return;
    }
    let e = textureLoad(in_field_ext, id, 0);
    if (e.r <= DIFF_SIGMA_MIN) {
        textureStore(diff_u, id, vec4(0.0));
        return;
    }
    let d = diffusion_d(e.r);
    let vox = cloud_field_voxel_m();
    let hz = max(e.g, 1e-3);
    let c = vec3<i32>(id);
    // r: the sun's U, gba: the sky and ground's; one operator, four right-hand sides.
    var sum = vec4(0.0);
    var diag = 0.0;
    for (var k = 0; k < 6; k++) {
        let axis = k / 2;
        var o = vec3(0);
        o[axis] = select(-1, 1, (k & 1) == 1);
        let h = select(vox, hz, axis == 2);
        let n = c + o;
        var dn = 0.0;
        if (field_in_range(n)) {
            let sn = textureLoad(in_field_ext, n, 0).r;
            if (sn > DIFF_SIGMA_MIN) {
                dn = diffusion_d(sn);
            }
        }
        if (dn > 0.0) {
            let cond = 2.0 * d * dn / (d + dn) / (h * h);
            sum += cond * textureLoad(diff_u, n);
            diag += cond;
        } else {
            // Marshak face: the incoming light's part is in diff_src.gba (diffusion_boundary_source).
            diag += 1.0 / (h * (h / (2.0 * d) + 2.0));
        }
    }
    let u = textureLoad(diff_u, c);
    var s = textureLoad(diff_src, c);
    // Without the sky's boundary the source's gba hold the readout's face data, not sources.
    @if(!CLOUD_SKY_SH_BOUNDARY) { s = vec4(s.x, 0.0, 0.0, 0.0); }
    let new_u = (s + sum) / max(diag, 1e-30);
    textureStore(diff_u, c, max(mix(u, new_u, DIFF_OMEGA), vec4(0.0)));
}

@compute @workgroup_size(4, 4, 4)
fn sor_red(@builtin(global_invocation_id) id: vec3<u32>) {
    sor(id, 0u);
}

@compute @workgroup_size(4, 4, 4)
fn sor_black(@builtin(global_invocation_id) id: vec3<u32>) {
    sor(id, 1u);
}

/// Ghost readout (bevy-e3a.14 review, `ATM_DBG_DIFF_GHOST_READOUT`): the value a clear cell next to
/// the cloud cell q (offset o from the clear cell to q) publishes for the sun's U, 2 U_f - U_q
/// with U_f the Marshak face value of q's face toward it, so that the trilinear lookup gives U_f
/// at the cloud surface instead of U_q (the mean fill read the cell's node value at the surface,
/// 1.3-1.7 x too bright on unlit faces of a homogeneous box vs a fine solve). From
/// 2 D (U_q - U_f) / h + b = U_f / 2 (the solve's Marshak face with the beam's flux
/// b = g T'_f (s_b . n)): U_f = (2 D U_q / h + b) / (1/2 + 2 D / h), plus 2 J on the face the split
/// sends its direct flux J through (outflow U_f / 2). Without the beam terms the ghost is
/// U_q (4 D - h) / (h + 4 D), negative for h > 4 D (optically thick cells): clamped at 0 (the
/// surface then reads U_q / 2). With CLOUD_SKY_SH_BOUNDARY the face data are not stored (b = J = 0).
/// Off by default: on this grid the clamp fires on most cloud faces (box sigma 0.16: 100 % with the
/// centre source, 69 % with the split), the box's unlit faces fall to 0.70-0.80 x a fine (h/8) solve,
/// and the hero's cloud sunlight drops 3-6 % in every class, away from the reference (scratchpad
/// e3a14/RESULTS.txt, follow-up 2).
fn diffusion_ghost(q: vec3<i32>, o: vec3<i32>, u_q: f32, sigma_q: f32) -> f32 {
    let axis = select(select(0, 1, o.y != 0), 2, o.z != 0);
    // q's face toward the clear cell: outward normal -o.
    let u_f = diffusion_face_u(q, axis, -f32(o[axis]), u_q, sigma_q);
    return max(2.0 * u_f - u_q, 0.0);
}

/// The sun's U on the face of cloud cell q along `axis` with outward normal sign `n` (+-1): the
/// Marshak face value (2 D U_q / h + b) / (1/2 + 2 D / h), b the beam's flux g T'_f (s_b . n),
/// plus 2 J on the face the split sends its direct flux J through (`diffusion_ghost`). The face's
/// outgoing hemispheric flux is U_f / 2.
fn diffusion_face_u(q: vec3<i32>, axis: i32, n: f32, u_q: f32, sigma_q: f32) -> f32 {
    let h = select(cloud_field_voxel_m(), max(textureLoad(in_field_ext, q, 0).g, 1e-3), axis == 2);
    let d = diffusion_d(sigma_q);
    var b = 0.0;
    var j = 0.0;
    @if(!CLOUD_SKY_SH_BOUNDARY && !ATM_DBG_DIFF_OLD_EDDINGTON) {
        if (lights.n_directional_lights > 0u) {
            let l = lights.directional_lights[0].direction_to_light;
            let lg = vec3(l.x, l.z, l.y);
            let info = textureLoad(diff_src, q).yzw;
            let face_axis = i32(floor(info.y / 1024.0));
            let x = info.y - 1024.0 * f32(face_axis);
            var tau_f = info.x + x;
            if (axis == face_axis) {
                let lit = n * lg[axis] > 0.0;
                tau_f = select(info.x + 2.0 * x, info.x, lit);
                j = select(0.0, info.z, lit);
            }
            b = CLOUD_MIE_MEAN_COS * (-lg[axis] * n) * exp(-tau_f);
        }
    }
    return (2.0 * d * u_q / h + b) / (0.5 + 2.0 * d / h) + 2.0 * j;
}

/// Cloud-to-cloud exchange (bevy-e3a.16, `ATM_DBG_CLOUD_EXCHANGE`): the sun's diffuse irradiance
/// F_in on the open face (`axis`, outward sign `sgn`) of cloud cell c from other cloud faces it sees
/// across clear air, for the face's Marshak source 8 D F_in / (h (h + 4 D)) (the incoming-flux
/// boundary term of the derivation above, as the sky's). The Marshak condition with F_in = 0 lets
/// the light leaving one cloud's face go nowhere: the light another cloud (or another lobe across a
/// gap) sends in was missing, and the shaded sides it lights were dark (path-traced hero,
/// sun 35 deg: 30 % (back-lit) and 53 % (front-lit) of the shadowed class's cloud sunlight crosses
/// clear air between scatterings, ATM_DBG_REF_NO_CLEAR_REENTRY). A radiosity gather: the ESC_DIRS
/// with a positive cosine to the face (the axis and 4 diagonals) marched from the face's centre
/// through clear cells, one cell per step along the ray's dominant axis, at most
/// DIFF_EXCH_STEPS (~1.5 km across, ~1.1 km on the diagonals); a cloud cell reached after at least
/// one clear cell sends its face's outgoing flux U_f / 2 (`diffusion_face_u`, the face the ray
/// crosses fastest) as a Lambertian radiance U_f / (2 pi); directions that leave the grid or the
/// march see the sky, which has no sun channel (the sky's own boundary term, CLOUD_SKY_SH_BOUNDARY,
/// is not changed: it still sees the sky in every direction). F_in = pi sum L cos / sum cos (the
/// cosine-weighted mean over the directions; exact for a uniform radiance). U of the other cells is
/// the solve's current state (the previous frames'): the exchange converges over frames with it.
/// Two boxes on this grid vs a Monte Carlo of the pair (scratchpad e3a16/two_box.py): the gain of
/// a face's multiple-scattered radiance from the other box, model / MC, 1.11 / 1.14 on the face
/// toward the other box's bright downstream face, 1.09 / 1.05 between side faces, 1.00-1.05 /
/// 1.00-1.09 elsewhere (9 directions instead of 5: the same within 0.01). Hero vs the path-traced
/// reference, sun 35 deg, front-lit (az 180): shadowed / lit / all cloud 0.81 / 0.85 / 0.83 ->
/// 0.88 / 0.89 / 0.89 (cloud sunlight 0.37 / 0.95 / 0.79 -> 0.61 / 1.02 / 0.90); back-lit (az 0)
/// 0.80 / 0.91 / 0.90 -> 0.85 / 0.93 / 0.92. Off by default: against the photos the cloud's block
/// contrast falls (front 0.070 -> 0.055, hero 0.108 -> 0.099, backlit 0.107 -> 0.095, photos
/// 0.16-0.18), and the backlit view's lit / shadow ratio too (scratchpad e3a16/RESULTS.txt).
/// Cost: up to 5 rays x 8 texel reads per open face of the cells the source pass refreshes.
const DIFF_EXCH_STEPS: u32 = 8u;
fn diffusion_exchange_in(c: vec3<i32>, axis: i32, sgn: i32, hz: f32) -> f32 {
    let h = vec3(cloud_field_voxel_m(), cloud_field_voxel_m(), hz);
    var sum = 0.0;
    var wsum = 0.0;
    for (var k = 0u; k < 14u; k++) {
        let dm = ESC_DIRS[k];
        let cosw = dm[axis] * f32(sgn);
        if (cosw <= 0.0) { continue; }
        wsum += cosw;
        let dg = dm / h;
        let dc = dg / max(max(abs(dg.x), abs(dg.y)), abs(dg.z));
        // The axis the ray crosses fastest: the hit cell's face toward the ray is on it.
        let ha = select(select(0, 1, abs(dg.y) > abs(dg.x)), 2, abs(dg.z) > max(abs(dg.x), abs(dg.y)));
        var p0 = vec3<f32>(c) + 0.5;
        p0[axis] += 0.501 * f32(sgn);
        var seen_clear = false;
        for (var s = 1u; s <= DIFF_EXCH_STEPS; s++) {
            let qi = vec3<i32>(floor(p0 + dc * (f32(s) - 0.5)));
            if (!field_in_range(qi)) { break; }
            let sq = textureLoad(in_field_ext, qi, 0).r;
            if (sq > DIFF_SIGMA_MIN) {
                if (seen_clear) {
                    let u_f = diffusion_face_u(qi, ha, -sign(dm[ha]), textureLoad(diff_u, qi).r, sq);
                    sum += 0.5 * max(u_f, 0.0) * cosw;
                }
                break;
            }
            seen_clear = true;
        }
    }
    return sum / max(wsum, 1e-6);
}

/// Copies the solution into the filterable volume the cloud pass samples (r: U per unit sun
/// irradiance, gb: build cell, a: extinction); `diffusion_reset` restarts the solve from zero.
@compute @workgroup_size(4, 4, 4)
fn diffusion_publish(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= CLOUD_FIELD_RES_XY || id.y >= CLOUD_FIELD_RES_XY || id.z >= CLOUD_FIELD_RES_Z) {
        return;
    }
    // g, b: the build cell of the extinction the solve used (cloud_field_uvw), so the cloud pass
    // maps positions with the solution's own cell while the SDF of a new build is pending.
    let e = textureLoad(in_field_ext, id, 0);
    var u = textureLoad(diff_u, id);
    // Whether the published cell holds a solution (its own or its cloud neighbours' mean).
    var valid = 1.0;
    // a: the extinction the solve used (per metre), for the diffuse flux F = -grad U / (3 sigma')
    // the cloud pass takes from this volume; the filled clear cells take their neighbours' mean.
    var sigma = e.r;
    // Clear cells next to cloud take the mean of their cloud neighbours: the camera sees the
    // outer tens of metres of a cloud, within a cell of clear air, and trilinear filtering
    // against a stored 0 halved the diffuse light at every surface. Cells far from cloud (the
    // field's distance, more than two cells) skip the neighbourhood.
    // The SDF may still be indexed by the previous build cell (it switches at edt_z, three
    // frames after the extinction): read it at this cell's position in its own grid.
    let sdf_cell = textureLoad(cloud_field_sdf, vec3(0), 0).ba;
    let qs = vec3<i32>(id) + vec3(vec2<i32>(e.ba - sdf_cell), 0);
    let far = field_in_range(qs) && textureLoad(cloud_field_sdf, qs, 0).r > 2.0 * cloud_field_voxel_m();
    if (e.r <= DIFF_SIGMA_MIN && far) {
        u = vec4(0.0);
        sigma = 0.0;
        valid = 0.0;
    } else if (e.r <= DIFF_SIGMA_MIN) {
        var sum = vec4(0.0);
        var sum_sigma = 0.0;
        var n = 0.0;
        for (var k = 0; k < 6; k++) {
            var o = vec3(0);
            o[k / 2] = select(-1, 1, (k & 1) == 1);
            let q = vec3<i32>(id) + o;
            let sq = select(0.0, textureLoad(in_field_ext, q, 0).r, field_in_range(q));
            if (sq > DIFF_SIGMA_MIN) {
                var un = textureLoad(diff_u, q);
                @if(ATM_DBG_DIFF_GHOST_READOUT) { un.x = diffusion_ghost(q, o, un.x, sq); }
                sum += un;
                sum_sigma += sq;
                n += 1.0;
            }
        }
        u = select(vec4(0.0), sum / max(n, 1.0), n > 0.0);
        sigma = select(0.0, sum_sigma / max(n, 1.0), n > 0.0);
        valid = select(0.0, 1.0, n > 0.0);
    }
    textureStore(out_field_diff, id, vec4(u.x, e.ba, sigma));
    // Pre-exposed for f16 (4 pi J of the sky's radiance exceeds its range), as the sky-view LUT.
    @if(CLOUD_SKY_SH_BOUNDARY) {
        textureStore(out_field_diff_amb, id, vec4(u.yzw * view.exposure, valid));
    }
}

@compute @workgroup_size(4, 4, 4)
fn diffusion_reset(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= CLOUD_FIELD_RES_XY || id.y >= CLOUD_FIELD_RES_XY || id.z >= CLOUD_FIELD_RES_Z) {
        return;
    }
    textureStore(diff_u, id, vec4(0.0));
    if (all(id == vec3(0u))) {
        let cell = textureLoad(in_field_ext, id, 0).ba;
        textureStore(diff_state, vec3(0, 0, 0), vec4(cell.x));
        textureStore(diff_state, vec3(1, 0, 0), vec4(cell.y));
        textureStore(diff_state, vec3(2, 0, 0), vec4(0.0));
        textureStore(diff_state, vec3(3, 0, 0), vec4(0.0));
    }
}

// The grid follows the camera in whole blocks (cloud_field_cell): when the extinction is rebuilt
// at a new cell, the warm-started solution and the source move with it (they are indexed by
// cell), else the light sat two cells off the clouds and blinked until the SOR re-converged
// (every ~375 m of flight). Two passes, so no invocation reads the state another writes:
// shift copies into diff_tmp and records the offset, commit copies back and records the cell.
fn diffusion_shift_offset() -> vec2<i32> {
    return vec2<i32>(vec2(textureLoad(diff_state, vec3(2, 0, 0)).r, textureLoad(diff_state, vec3(3, 0, 0)).r));
}

@compute @workgroup_size(4, 4, 4)
fn diffusion_shift(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= CLOUD_FIELD_RES_XY || id.y >= CLOUD_FIELD_RES_XY || id.z >= CLOUD_FIELD_RES_Z) {
        return;
    }
    let cell = textureLoad(in_field_ext, vec3(0), 0).ba;
    let old = vec2(textureLoad(diff_state, vec3(0, 0, 0)).r, textureLoad(diff_state, vec3(1, 0, 0)).r);
    let o = vec2<i32>(round(cell - old));
    if (all(id == vec3(0u))) {
        textureStore(diff_state, vec3(2, 0, 0), vec4(f32(o.x)));
        textureStore(diff_state, vec3(3, 0, 0), vec4(f32(o.y)));
    }
    if (all(o == vec2(0))) {
        return;
    }
    // Cell id of the new grid is cell id + o of the old one (cloud_field_origin_from_cell).
    let q = vec3<i32>(id) + vec3(o, 0);
    let inside = field_in_range(q);
    let u = select(vec4(0.0), textureLoad(diff_u, q), inside);
    let src = select(vec4(0.0), textureLoad(diff_src, q), inside);
    textureStore(diff_tmp, vec3<i32>(id), u);
    textureStore(diff_tmp, vec3<i32>(id) + vec3(0, 0, i32(CLOUD_FIELD_RES_Z)), src);
}

@compute @workgroup_size(4, 4, 4)
fn diffusion_shift_commit(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= CLOUD_FIELD_RES_XY || id.y >= CLOUD_FIELD_RES_XY || id.z >= CLOUD_FIELD_RES_Z) {
        return;
    }
    let o = diffusion_shift_offset();
    if (all(o == vec2(0))) {
        return;
    }
    textureStore(diff_u, id, textureLoad(diff_tmp, vec3<i32>(id)));
    textureStore(diff_src, id, textureLoad(diff_tmp, vec3<i32>(id) + vec3(0, 0, i32(CLOUD_FIELD_RES_Z))));
    if (all(id == vec3(0u))) {
        let cell = textureLoad(in_field_ext, vec3(0), 0).ba;
        textureStore(diff_state, vec3(0, 0, 0), vec4(cell.x));
        textureStore(diff_state, vec3(1, 0, 0), vec4(cell.y));
    }
}

// Far empty-space grid: whether a CLOUD_FAR_GRID_CELL_M cell of one of CLOUD_FAR_GRID_RES_Z slabs
// of the layer can hold cloud, over CLOUD_FAR_GRID_RES_XY cells around the camera (~190 km), where
// the SDF field (24 km) does not reach. The view march leaps over clear cells; beyond the field it
// spent ~35 coarse samples per ray, ~80 % of them in cells this calls clear.
// A cell is clear when the coarse test over a cell-sized footprint (`cloud_possible_footprint`)
// fails at its centre and four corners, at the slab's bottom, middle and top: the footprints cover
// the cell, the scheme's footprint statistics the noise inside them.
// Dispatch (RES_XY / 8, RES_XY / 8, slabs): slab (z + frame) % RES_Z, i.e. one slab per frame, all
// of them with RES_Z. Texels wrap (world cell modulo RES_XY), so a built cell stays valid as the
// window follows the camera; each stores its world cell, and the march ignores mismatches.
@compute @workgroup_size(8, 8, 1)
fn far_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= vec2(u32(CLOUD_FAR_GRID_RES_XY)))) {
        return;
    }
    let slab = i32((id.z + view.frame_count) % u32(CLOUD_FAR_GRID_RES_Z));
    // The world cell of this texel in the window [camera cell - RES/2, camera cell + RES/2).
    let lo = cloud_far_grid_cell(cloud_field_frame_xz(view_position())) - vec2(CLOUD_FAR_GRID_RES_XY / 2);
    let cell = lo + cloud_far_grid_texel(vec2<i32>(id.xy) - lo);
    let dz = (cloud_layer.cloud_layer_end - cloud_layer.cloud_layer_start) / f32(CLOUD_FAR_GRID_RES_Z);
    let r0 = cloud_layer.cloud_layer_start + f32(slab) * dz;
    var clear = true;
    for (var k = 0; k < 15 && clear; k++) {
        let corner = vec2(f32(k % 5 >= 1 && k % 5 <= 2), f32(k % 5 >= 2 && k % 5 <= 3));
        let uv = select(corner, vec2(0.5), k % 5 == 4);
        let xz = cloud_field_frame_to_atmosphere_xz((vec2<f32>(cell) + uv) * CLOUD_FAR_GRID_CELL_M);
        let r = min(r0 + f32(k / 5) * 0.5 * dz, cloud_layer.cloud_layer_end - 0.5);
        let p = vec3(xz.x, sqrt(max(r * r - dot(xz, xz), 0.0)), xz.y);
        clear = !cloud_possible_footprint(r, p, CLOUD_FAR_GRID_CELL_M);
    }
    let texel = vec3<i32>(cloud_far_grid_texel(cell), slab);
    textureStore(out_far_grid, texel, vec4(u32(clear), cloud_far_grid_tag(cell), 0u, 0u));
}

// Sun optical-depth grid (Nubis Cubed, Schneider, Advances 2023, transcript 2:09:52-2:11:00: the
// light march decoupled from the view march; "the first two samples are taken as we did before.
// But the remaining samples are pre-computed in a separate pass and stored in a 256 by 256 by 32
// voxel grid that we sample after the first two samples ... If a voxel has cloud in it, then a
// ray is marched between that voxel and the boundaries of the voxel grid, and density is
// accumulated for each step ... amortized over 8 frames"; slide "Voxel Cloud Lighting": 0.1-0.2 ms
// every 8 frames, -40 % render time, long-distance shadows).
// Per voxel (CLOUD_SUN_OD_RES_XY^2 x CLOUD_SUN_OD_RES_Z over the cloud field's extent and the
// layer, the field's frame and build cell):
//   r: the taps' quantity, int density ds (density x metres; the consumer multiplies by its
//      sigma_t per unit density, `cloud_lighting.wesl`) from the voxel centre along the first
//      directional light to where the ray leaves the layer shell or the field's horizontal
//      extent (geometry the consumer recomputes to continue with the cloud shadow map), or
//      where the similarity-reduced depth passes `cloud_sun_od_max`;
//   g: the density at the voxel centre (per unit density, at the grid's LOD): the directional
//      derivative of r along the light, -d(r)/ds, with which the consumer extrapolates the
//      integral from the voxel centre to its read point (`cloud_sun_od_read`; at this scene's
//      extinction, 0.4 / m at full density, a sunlit rim is metres thick);
//   ba: the build cell (`cloud_field_cell`), as the field volumes carry it.
// The march from the voxel centre is the cloud pass's former light march from its sample: the
// taps that continue the pass's sequence (taps CLOUD_SUN_OD_LOCAL_TAPS .. settings.cloud_light_taps
// of 20 m x 1.4^k at LOD 0.25 k, `cloud_sun_od_lod`) through the procedural density, the long
// tap (1.5 km at LOD 3), and only beyond them, where the pass read the cloud shadow map's proxy,
// the field's extinction volume (`init`: the mip-3 shape density at the 187 x 118 m field voxels,
// read trilinearly one field voxel per step, as `escape` marches it) to the exit. Nubis Cubed
// marches its voxel clouds' own density texture; here a march of the procedural density at one
// grid voxel per step (3.2 ms per frame for 1/8 of the voxels, hero:35, M1 Pro) cost what the
// cloud pass saved, while the extinction volume alone, or after a few taps, fattened every cloud
// by its trilinear halo (~1 lattice spacing of partial density around each edge), one-sided for
// the rays that leave a sunlit rim: +1-3 to their sun optical depth, the rims -44 % (hero:35,
// ATM_DBG_OUT_SUN_TAU against ATM_DBG_LIGHT_BRUTE; the taps alone to 279 m: +0.5). The volume
// serves as the oracle instead: a tap whose extinction reads zero there is in clear air (the
// trilinear halo makes the volume conservative at the lattice's scale) and skips its density
// evaluation, so the taps cost only along cloudy stretches; a centre whose extinction is zero (a
// zero cell around it) skips them all. The grid is at 256^2 (94 m): the integral varies within a
// field voxel, and the consumer's read of it (one voxel, jittered: `cloud_sun_od_read`) is what
// the sunlit side of a cloud edge resolves. Every voxel is marched, not only the cloudy ones
// (N3): the consumer reads the grid
// 48-140 m sunward of a cloudy sample, which is often in a clear voxel, and the clear voxels
// carry the inter-cloud shadows.
// Amortised over 8 frames (N3): dispatch (RES_XY / 8, RES_XY / 8, RES_Z / 8) writes the slices
// z = stage + 8 i, stage = frame % 8, into the back buffer, which `node.rs` publishes once all 8
// stages are in; a dispatch of RES_Z groups in z writes every slice (a view's first build, and
// while the light turns faster than the cycle follows: `CloudLightTurn::sun_od_tolerance`).
// The build cell is fixed for a cycle: stage 0 (or a full write) takes it from the camera and
// records it in `sun_od_state`; the later stages read it there, so a camera crossing a field
// cell mid-cycle does not split the buffer between two origins. The extinction volume is read
// with its own build cell (it may have been rebuilt at another cell within the cycle).

/// Where the grid's march stops: the stored depth at which the consumer's weakest use of it,
/// the multiple-scattering term exp(-(1 - g) tau_sun) (`cloud_lighting.wesl`), has fallen to
/// the smallest RGBA16F subnormal, 2^-24 (the cloud pass's output format): reduced depth
/// (1 - g) tau = 24 ln 2 = 16.6, in the stored density x metres (tau = od x sigma_t per unit
/// density). Direct light, exp(-tau), is far below that by then.
fn cloud_sun_od_max() -> f32 {
    let sigma_t = get_cloud_scattering_coeff() + get_cloud_absorption_coeff();
    return 24.0 * log(2.0) / max((1.0 - CLOUD_MIE_MEAN_COS) * sigma_t, 1e-9);
}

@group(0) @binding(80) var out_sun_od: texture_storage_3d<rgba16float, write>;
// (0, 1): the build cell of the cycle in progress.
@group(0) @binding(81) var sun_od_state: texture_storage_3d<r32float, read_write>;
// Spatiotemporal blue noise (binding 25 as in the shadow map's layout; `bindings.wesl` declares
// it under CLOUDS_ENABLED only, which the field pipelines do not set).
@group(0) @binding(25) var stbn_texture: texture_2d_array<f32>;

@compute @workgroup_size(8, 8, 1)
fn sun_od(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    if (id.x >= CLOUD_SUN_OD_RES_XY || id.y >= CLOUD_SUN_OD_RES_XY) {
        return;
    }
    let full = groups.z >= CLOUD_SUN_OD_RES_Z;
    let stage = view.frame_count % 8u;
    let k = select(stage + 8u * id.z, id.z, full);
    if (k >= CLOUD_SUN_OD_RES_Z) {
        return;
    }
    var cell: vec2<f32>;
    if (full || stage == 0u) {
        cell = cloud_field_cell(view_position());
        if (all(id == vec3(0u))) {
            textureStore(sun_od_state, vec3(0, 0, 0), vec4(cell.x));
            textureStore(sun_od_state, vec3(1, 0, 0), vec4(cell.y));
        }
    } else {
        cell = vec2(textureLoad(sun_od_state, vec3(0, 0, 0)).r, textureLoad(sun_od_state, vec3(1, 0, 0)).r);
    }
    let vox = cloud_sun_od_voxel_m();
    let thick = cloud_layer.cloud_layer_end - cloud_layer.cloud_layer_start;
    let dz = thick / f32(CLOUD_SUN_OD_RES_Z);
    let origin = cloud_field_origin_from_cell(cell);
    let xz = cloud_field_frame_to_atmosphere_xz(origin + (vec2<f32>(id.xy) + 0.5) * vox);
    let r = cloud_layer.cloud_layer_start + (f32(k) + 0.5) * dz;
    let p = vec3(xz.x, sqrt(max(r * r - dot(xz, xz), 0.0)), xz.y);
    let voxel = vec3<i32>(vec2<i32>(id.xy), i32(k));
    // The centre's density at the first grid tap's LOD (the derivative the consumer extrapolates
    // with belongs to the integral's first metres).
    let lod = cloud_sun_od_lod(CLOUD_SUN_OD_LOCAL_TAPS);
    if (lights.n_directional_lights == 0u) {
        textureStore(out_sun_od, voxel, vec4(0.0, get_cloud_medium_density_lod(r, p, lod), cell));
        return;
    }
    let l = lights.directional_lights[0].direction_to_light;
    // Exit: the layer shell (`cloud_layer_segment` from inside the layer: t_min = 0) or the
    // field's horizontal extent (slab intersection of the ray's x/z with the field square; the
    // cloud frame's x/z axes are the atmosphere's).
    let seg = cloud_layer_segment(p, l);
    var s_exit = select(0.0, seg.y, seg.z > 0.5);
    let fxz = cloud_field_frame_xz(p);
    let inv = 1.0 / select(l.xz, vec2(1e-9), abs(l.xz) < vec2(1e-9));
    let t0 = (origin - fxz) * inv;
    let t1 = (origin + CLOUD_FIELD_EXTENT_M - fxz) * inv;
    let t_box = min(max(t0.x, t1.x), max(t0.y, t1.y));
    s_exit = clamp(min(s_exit, t_box), 0.0, 65504.0);
    // The steps' phases from the spatiotemporal blue noise at the voxel (the lattice's
    // quadrature decorrelated between neighbours, which the consumer's jittered read averages
    // over frames) spread over the steps by the Kronecker sequence (`GOLDEN_RATIO_FRAC`, as the
    // shadow map's and the light taps').
    let mu = dot(l, normalize(p));
    let od_max = cloud_sun_od_max();
    let stbn_size = vec2<i32>(textureDimensions(stbn_texture));
    let layers = i32(textureNumLayers(stbn_texture));
    let xi = textureLoad(stbn_texture, vec2<i32>(id.xy) % stbn_size, i32(k) % layers, 0).r;
    // The extinction volume: sigma_t per metre at its own build cell; the stored quantity is
    // density x metres, so it is divided by sigma_t per unit density (the consumer's factor).
    let ext_cell = textureLoad(in_field_ext, vec3(0), 0).ba;
    let inv_sigma_t = 1.0 / max(get_cloud_scattering_coeff() + get_cloud_absorption_coeff(), 1e-9);
    var od = 0.0;
    var s = 0.0;
    var i = 0u;
    // CLOUD_VOXEL_SUN_OD: a voxel centre inside the voxel cloud's box stores the integral beyond
    // the box only (from where its ray leaves the box; density 0): the box's own sun
    // optical-depth volume (`voxel_sun_od`) holds the part inside, and the reader adds the two
    // (`cloud_lighting.wesl` cloud_sun_od_read). The march starts at the box exit.
    var in_box = false;
    @if(CLOUD_VOXEL_SUN_OD) {
        let box_uvw = voxel_cloud_uvw(p);
        if (box_uvw.x >= 0.0) {
            in_box = true;
            s = min(voxel_sun_od_exit_m(box_uvw, voxel_sun_od_dir_uvw(l)), s_exit);
        }
    }
    // Validation: the procedural density all the way (`ATM_DBG_SUN_OD_FINE_ALL`).
    var fine_all = false;
    @if(ATM_DBG_SUN_OD_FINE_ALL) { fine_all = true; }
    // A zero extinction at the centre is a zero cell around it (trilinear of non-negative
    // corners): no density at the centre, and no taps to take through the first field voxel.
    let ext_here = textureSampleLevel(in_field_ext, atmosphere_lut_sampler, saturate(cloud_field_uvw(p, ext_cell)), 0.0).r;
    var density_here = 0.0;
    if (ext_here > 0.0 || fine_all || in_box) {
        if (!in_box) {
            density_here = get_cloud_medium_density_lod(r, p, lod);
        }
        let n_taps = max(settings.cloud_light_taps, CLOUD_SUN_OD_LOCAL_TAPS);
        // Taps LOCAL_TAPS .. n_taps - 1 of the sequence from the centre, then its long tap
        // (interval n_taps, 1.5 km, LOD 3).
        var k = CLOUD_SUN_OD_LOCAL_TAPS;
        var dt = CLOUD_LIGHT_TAP_STEP_M * pow(CLOUD_LIGHT_TAP_GROWTH, f32(k));
        for (; k <= n_taps && s < s_exit; k++) {
            let dt_k = select(dt, CLOUD_LIGHT_LONG_TAP_M, k == n_taps);
            let dt_i = min(dt_k, s_exit - s);
            let q = p + l * (s + fract(xi + f32(i) * GOLDEN_RATIO_FRAC) * dt_i);
            let clear = textureSampleLevel(in_field_ext, atmosphere_lut_sampler, saturate(cloud_field_uvw(q, ext_cell)), 0.0).r <= 0.0;
            if (!clear || fine_all) {
                od += get_cloud_medium_density_lod(length(q), q, cloud_sun_od_lod(k)) * dt_i;
            }
            s += dt_i;
            dt *= CLOUD_LIGHT_TAP_GROWTH;
            i++;
        }
    }
    // One field voxel per step through the extinction volume (`cloud_sun_od_step_m` with the
    // field's lattice: its trilinear reconstruction has no finer detail).
    let ds = cloud_sun_od_step_m(mu, cloud_field_voxel_m(), dz);
    let n = i + u32(ceil(max(s_exit - s, 0.0) / ds));
    var no_ext = false;
    @if(ATM_DBG_SUN_OD_NO_EXT) { no_ext = true; }
    for (; i < n && od < od_max && !no_ext; i++) {
        let dt = min(ds, s_exit - s);
        let q = p + l * (s + fract(xi + f32(i) * GOLDEN_RATIO_FRAC) * dt);
        let uvw = saturate(cloud_field_uvw(q, ext_cell));
        if (fine_all) {
            od += get_cloud_medium_density_lod(length(q), q, lod) * dt;
        } else {
            od += textureSampleLevel(in_field_ext, atmosphere_lut_sampler, uvw, 0.0).r * inv_sigma_t * dt;
        }
        s += dt;
    }
    textureStore(out_sun_od, voxel, vec4(min(od, 65504.0), density_here, cell));
}

// Sun optical-depth volume of the voxel cloud's box (CLOUD_VOXEL_SUN_OD, `voxel_sun_od.wesl`):
// per cell, the integral of the density from the cell centre along the first directional light
// to the box's exit (r, density x metres) and the density at the centre (g), in the box's own
// texture coordinates (fixed in the world). The march takes one box cell per step
// (`voxel_sun_od_step_m`) through the density the lit samples use (`get_cloud_medium_density_lod`;
// inside the box, the NVDF eroded by the detail noise; LOD `voxel_sun_od_lod`), its phases
// from the spatiotemporal blue noise spread by the Kronecker sequence as the global grid's; it
// leaps over the NVDF's empty space by its signed distance (`voxel_cloud_sdf`, stopping one SDF
// code step short of the surface, as the view march does) and stops at the grid's optical-depth
// cap (`cloud_sun_od_max`). Amortised over 8 frames like the global grid: dispatch
// (RES_X / 8, RES_Y / 8, ceil(RES_Z / 8)) writes the slices z = stage + 8 i into the back buffer,
// a dispatch of RES_Z groups in z writes every slice (`node.rs`).
@group(0) @binding(90) var out_voxel_sun_od: texture_storage_3d<rgba16float, write>;

/// Detail LOD of the box volume's march: the global grid's first tap's (`cloud_sun_od_lod`, the
/// LOD that stretch of the light march had for its finest consumer, a sample at mip 0). The
/// cell's own footprint by the mip convention (`ATM_DBG_VOXEL_SUN_OD_CELL_LOD`: mip =
/// log2(1 + d / 4 km) for a half-res pixel of 2.2 mrad at d, the cell's footprint at d =
/// cell_m / 2.2e-3) blurred the detail erosion the lit samples see: at the 8x parkouring cloud
/// (62 m cells, LOD 3), mean |luminance error| against ATM_DBG_LIGHT_BRUTE 2.05 / 255 against
/// 1.37 with the tap LOD (scale 1: no difference).
fn voxel_sun_od_lod(cell_m: f32) -> f32 {
    @if(ATM_DBG_VOXEL_SUN_OD_CELL_LOD) {
        return log2(1.0 + cell_m / (4000.0 * 2.2e-3));
    }
    return cloud_sun_od_lod(CLOUD_SUN_OD_LOCAL_TAPS);
}

@compute @workgroup_size(8, 8, 1)
fn voxel_sun_od(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let res = textureDimensions(out_voxel_sun_od);
    if (id.x >= res.x || id.y >= res.y) {
        return;
    }
    let full = groups.z >= res.z;
    let stage = view.frame_count % 8u;
    let k = select(stage + 8u * id.z, id.z, full);
    if (k >= res.z) {
        return;
    }
    let cell = vec3<i32>(vec2<i32>(id.xy), i32(k));
    let resf = vec3<f32>(res);
    let uvw = (vec3<f32>(cell) + 0.5) / resf;
    let p = voxel_sun_od_point(uvw);
    let r = length(p);
    // The box's metres per texture coordinate along each axis (`voxel_cloud_extent_m`).
    let m = cloud_layer.voxel_uvw_from_atmosphere;
    let extent_m = 1.0 / vec3(
        length(vec3(m[0].x, m[1].x, m[2].x)),
        length(vec3(m[0].y, m[1].y, m[2].y)),
        length(vec3(m[0].z, m[1].z, m[2].z)),
    );
    let cell_m = extent_m / resf;
    let lod = voxel_sun_od_lod(min(min(cell_m.x, cell_m.y), cell_m.z));
    if (cloud_layer.voxel_enabled == 0u) {
        textureStore(out_voxel_sun_od, cell, vec4(0.0));
        return;
    }
    let density_here = get_cloud_medium_density_lod(r, p, lod);
    if (lights.n_directional_lights == 0u) {
        textureStore(out_voxel_sun_od, cell, vec4(0.0, density_here, 0.0, 0.0));
        return;
    }
    let l = lights.directional_lights[0].direction_to_light;
    let l_uvw = voxel_sun_od_dir_uvw(l);
    let s_exit = voxel_sun_od_exit_m(uvw, l_uvw);
    let ds = voxel_sun_od_step_m(l_uvw, resf);
    let od_max = cloud_sun_od_max();
    let stbn_size = vec2<i32>(textureDimensions(stbn_texture));
    let layers = i32(textureNumLayers(stbn_texture));
    let xi = textureLoad(stbn_texture, (cell.xy + cell.z * vec2(17, 29)) % stbn_size, cell.z % layers, 0).r;
    // `voxel_cloud_sdf` already stops NVDF_SDF_MARGIN_M (scaled with the box) short of the
    // profile's fringe beyond the stored zero, so its distance is leapt as is.
    var no_skip = false;
    @if(ATM_DBG_NO_NVDF_SKIP) { no_skip = true; }
    var od = 0.0;
    var i = 0u;
    let n = u32(ceil(s_exit / ds));
    for (; i < n && od < od_max; i++) {
        let s0 = f32(i) * ds;
        if (!no_skip) {
            // Whole steps of certified clear air ahead (the step lattice and its phases kept).
            let d = voxel_cloud_sdf(p + l * s0);
            if (d < VOXEL_SDF_UNKNOWN) {
                let skip = u32(max(floor(d / ds), 0.0));
                if (skip > 0u) {
                    i += skip - 1u;
                    continue;
                }
            }
        }
        let dt = min(ds, s_exit - s0);
        let q = p + l * (s0 + fract(xi + f32(i) * GOLDEN_RATIO_FRAC) * dt);
        od += get_cloud_medium_density_lod(length(q), q, lod) * dt;
    }
    textureStore(out_voxel_sun_od, cell, vec4(min(od, 65504.0), density_here, 0.0, 0.0));
}
