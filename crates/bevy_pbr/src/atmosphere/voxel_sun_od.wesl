// Sun optical-depth volume of the voxel cloud's box (CLOUD_VOXEL_SUN_OD): the global sun
// optical-depth grid's role (`cloud_field.wesl` sun_od, Nubis Cubed 2:09:52) inside the voxel
// cloud, in the box's own texture coordinates (fixed in the world: the wind does not slide its
// lattice through the cloud). Built by `cloud_field.wesl` voxel_sun_od, read by
// `cloud_lighting.wesl`. Per cell (`resources.rs` voxel_sun_od_resolution: one per NVDF voxel,
// capped):
//   r: int density ds from the cell centre along the first directional light to the box's exit
//      (density x metres, as the global grid stores it), or to where it passes the grid's
//      optical-depth cap (`cloud_sun_od_max`);
//   g: the density at the cell centre (the first-order carry of the read, as the global grid's).
// The box is the NVDF's exclusive domain (the sky's clouds do not enter it, `cloud_column_at`),
// so the reader adds the global grid's integral beyond the box exit without double counting;
// the global grid stores, for its voxels inside the box, the integral beyond the box only.

import package::atmosphere::clouds::cloud_layer;

/// The sun (or any) direction in the box's texture coordinates per metre.
fn voxel_sun_od_dir_uvw(l: vec3<f32>) -> vec3<f32> {
    return (cloud_layer.voxel_uvw_from_atmosphere * vec4(l, 0.0)).xyz;
}

/// Distance (m) from the box point `uvw` along the direction whose texture-coordinate rate is
/// `l_uvw` (`voxel_sun_od_dir_uvw`) to the box's exit (slab test).
fn voxel_sun_od_exit_m(uvw: vec3<f32>, l_uvw: vec3<f32>) -> f32 {
    let inv = 1.0 / select(l_uvw, vec3(1e-9), abs(l_uvw) < vec3(1e-9));
    let t = max(-uvw * inv, (vec3(1.0) - uvw) * inv);
    return max(min(min(t.x, t.y), t.z), 0.0);
}

/// The distance along the direction over which it crosses one cell of a box volume of `res`
/// cells (`cloud_sun_od_step_m`'s rule in the box's lattice): the build's march step and the
/// read's jitter range.
fn voxel_sun_od_step_m(l_uvw: vec3<f32>, res: vec3<f32>) -> f32 {
    return 1.0 / max(length(l_uvw * res), 1e-6);
}

/// Atmosphere-space point of the box point `uvw` (the inverse of the box's affine map; its
/// linear part inverted by the adjugate).
fn voxel_sun_od_point(uvw: vec3<f32>) -> vec3<f32> {
    let m = cloud_layer.voxel_uvw_from_atmosphere;
    let a0 = m[0].xyz;
    let a1 = m[1].xyz;
    let a2 = m[2].xyz;
    let c0 = cross(a1, a2);
    let c1 = cross(a2, a0);
    let c2 = cross(a0, a1);
    let inv = transpose(mat3x3<f32>(c0, c1, c2)) * (1.0 / dot(a0, c0));
    return inv * (uvw - m[3].xyz);
}
