#!/usr/bin/env python3
"""Converts a Nubis voxel cloud (NVDF, Guerrilla's Nubis Voxel Cloud Pack, SIGGRAPH 2023) to one
3D KTX2 texture that `VoxelCloud` (bevy_pbr atmosphere) loads.

Input, either:
- the cloud's VDB (`NVDFs/Examples/<Cloud>/VDB/<Cloud>.vdb`, read by `nvdf_vdb.py`): float32
  grids `dimensional_profile`, `detail_type`, `density_scale` and the level set `sdf` (metres),
  512 x 64 x 512 voxels of 8 m (the grids' transform: uniform scale 8, translation (-2044, 324,
  -2044)). Preferred: the TGAs are its 8-bit rounding, whose signed distance has a 4352 / 255 =
  17 m step (two voxels; only 9 codes within 64 m of the surface).
- a directory with its TGA slices, `modeling_data.NNN.tga` (RGB: dimensional profile, detail
  type, density scale) and `field_data.NNN.tga` (R: signed distance), one slice per height, slice
  001 at the bottom; 512 x 512 x 64 in the pack. The slices are z-up (Houdini), image rows along
  -Y. The VDB's index (x, y, z) is the TGAs' (column, slice, 511 - row) (checked: the VDB's
  values round to the TGAs' codes).

The volume is cropped to the cloud (the voxels with a profile > 0) plus a margin of
`--margin` voxels (default 4), each side rounded up to a multiple of 8 for the mip chain; the pack
holds one cloud in a 4 km x 500 m x 4 km domain. `--no-crop` keeps the whole domain. The voxel size
is unchanged (the pack's 8 m), so `VoxelCloud` sizes its box from the texture.

Output: a linear 3D texture, R profile, G type, B density scale, A signed distance (-256 m ..
4096 m mapped to 0..1, as in the pack): from a VDB R16G16B16A16 UNORM (the distance in steps of
4352 / 65535 = 0.066 m), from TGAs R8G8B8A8 UNORM (the pack's codes as they are). Y is up: width
= X, height = the slices (row 0 = the bottom slice, so v is the normalized height), depth = the
image rows. Full mip chain, 2x2x2 box filter per level (the shader picks the level by distance).
Written uncompressed, then supercompressed with `ktx deflate --zstd` (KTX-Software) when
available.

Usage: nvdf_to_ktx2.py [--no-crop] [--margin N] <cloud.vdb | slice_dir> <out.ktx2>
"""
import pathlib
import shutil
import struct
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # nvdf_vdb.py, also under -I
from nvdf_vdb import read_vdb  # noqa: E402

VK_FORMAT_R8G8B8A8_UNORM = 37
VK_FORMAT_R16G16B16A16_UNORM = 91

# The pack's signed-distance range, mapped to 0..1 ("-256 to 4096 but ranged to 0-1", pack
# NVDFs/Readme.txt).
SDF_MIN_M, SDF_MAX_M = -256.0, 4096.0


def load_vdb(path: pathlib.Path) -> np.ndarray:
    """(depth, height, width, 4) uint16: the VDB's grids as the TGAs lay them out (see `load`)."""
    grids, _lo, voxel_size, translation = read_vdb(path)
    print(f"{path}: {voxel_size} m voxels, origin {translation}")
    sdf = (grids["sdf"] - SDF_MIN_M) / (SDF_MAX_M - SDF_MIN_M)
    volume = np.stack(
        [grids["dimensional_profile"], grids["detail_type"], grids["density_scale"], sdf], axis=-1
    )
    # VDB index [x, y, z] -> texture (depth = row = 511 - z, height = y, width = x).
    volume = volume.transpose(2, 1, 0, 3)[::-1]
    return np.ascontiguousarray(np.rint(np.clip(volume, 0.0, 1.0) * 65535.0).astype(np.uint16))


def load(slice_dir: pathlib.Path) -> np.ndarray:
    def stack(kind):
        files = sorted(slice_dir.glob(f"{kind}.*.tga"), key=lambda p: int(p.suffixes[-2][1:]))
        if not files:
            sys.exit(f"no {kind}.*.tga in {slice_dir}")
        return np.stack([np.asarray(Image.open(f).convert("RGBA")) for f in files])

    modeling = stack("modeling_data")  # (slices, rows, cols, 4)
    field = stack("field_data")
    if modeling.shape != field.shape:
        sys.exit(f"modeling {modeling.shape} and field {field.shape} differ")
    volume = modeling.copy()
    volume[..., 3] = field[..., 0]
    # (slice = height, row, col) -> texture (depth = row, height = slice, width = col).
    return np.ascontiguousarray(volume.transpose(1, 0, 2, 3))


def crop(volume: np.ndarray, margin: int) -> np.ndarray:
    """Crops (depth, height, width, 4) to the voxels with a profile > 0 plus `margin`, each side
    rounded up to a multiple of 8 (centred on the cloud, within the domain).

    "> 0" at the TGAs' 8 bits (a profile >= 1 / 510) for either input, so the VDB's crop, and with
    it the box's placement around the cloud, is the TGAs'. The VDB's finer fringe (profiles below
    1 / 510, which the TGAs round to 0) lies within one voxel of those, inside the margin."""
    occupied = np.nonzero(volume[..., 0] > np.iinfo(volume.dtype).max / 510.0)
    if not occupied[0].size:
        sys.exit("empty volume: no voxel has a profile > 0")
    slices = []
    for axis, idx in enumerate(occupied):
        n = volume.shape[axis]
        lo, hi = max(int(idx.min()) - margin, 0), min(int(idx.max()) + 1 + margin, n)
        size = min(-(-(hi - lo) // 8) * 8, n)
        lo = max(min(lo - (size - (hi - lo)) // 2, n - size), 0)
        slices.append(slice(lo, lo + size))
    return np.ascontiguousarray(volume[tuple(slices)])


def downsample(level: np.ndarray) -> np.ndarray:
    """2x2x2 box filter, rounded to the level's integer codes; an axis already at 1 texel stays 1."""
    v = level.astype(np.float32)
    for axis in range(3):
        n = v.shape[axis]
        if n > 1:
            v = v.take(range(0, n - n % 2, 2), axis=axis) * 0.5 + v.take(range(1, n - n % 2 + 1, 2), axis=axis) * 0.5
    return np.clip(np.rint(v), 0, np.iinfo(level.dtype).max).astype(level.dtype)


def dfd_rgba_linear(bits: int) -> bytes:
    """Basic data format descriptor of an RGBA UNORM format of `bits` bits per channel."""
    samples = b"".join(
        struct.pack("<HBBIII", i * bits, bits - 1, channel, 0, 0, (1 << bits) - 1)
        for i, channel in enumerate((0, 1, 2, 15))
    )
    block_size = 24 + len(samples)
    block = struct.pack(
        "<IIBBBB4B8B",
        0,  # vendor 0, descriptor type 0 (basic)
        2 | (block_size << 16),  # version 2, block size
        1,  # color model RGBSDA
        1,  # primaries BT.709
        1,  # transfer linear
        0,  # flags: straight alpha
        0, 0, 0, 0,  # texel block 1x1x1x1
        bits // 2, 0, 0, 0, 0, 0, 0, 0,  # bytes per texel
    ) + samples
    return struct.pack("<I", 4 + len(block)) + block


def write_ktx2(path: pathlib.Path, levels: list) -> None:
    depth, height, width, _ = levels[0].shape
    type_size = levels[0].dtype.itemsize
    vk_format = {1: VK_FORMAT_R8G8B8A8_UNORM, 2: VK_FORMAT_R16G16B16A16_UNORM}[type_size]
    dfd = dfd_rgba_linear(8 * type_size)
    # Levels are aligned to lcm(texel size, 4) (KTX2 spec, "mipPadding").
    align = 4 * type_size
    header_size = 80
    index_size = 24 * len(levels)
    dfd_offset = header_size + index_size
    data_start = dfd_offset + len(dfd)
    # Level data runs from the smallest level to the largest, each `align`-byte aligned.
    offsets = [0] * len(levels)
    cursor = data_start
    for i in reversed(range(len(levels))):
        cursor = -(-cursor // align) * align
        offsets[i] = cursor
        cursor += levels[i].nbytes
    out = bytearray(cursor)
    out[0:12] = b"\xabKTX 20\xbb\r\n\x1a\n"
    struct.pack_into(
        "<9I", out, 12, vk_format, type_size, width, height, depth, 0, 1, len(levels), 0
    )
    struct.pack_into("<4I2Q", out, 48, dfd_offset, len(dfd), 0, 0, 0, 0)
    for i, level in enumerate(levels):
        struct.pack_into("<3Q", out, header_size + 24 * i, offsets[i], level.nbytes, level.nbytes)
        out[offsets[i] : offsets[i] + level.nbytes] = level.tobytes()
    out[dfd_offset : dfd_offset + len(dfd)] = dfd
    path.write_bytes(out)


def main() -> None:
    args = sys.argv[1:]
    cropped, margin = True, 4
    if "--no-crop" in args:
        args.remove("--no-crop")
        cropped = False
    if "--margin" in args:
        i = args.index("--margin")
        margin = int(args[i + 1])
        del args[i : i + 2]
    if len(args) != 2:
        sys.exit(__doc__)
    source, out = pathlib.Path(args[0]), pathlib.Path(args[1])
    volume = load_vdb(source) if source.suffix == ".vdb" else load(source)
    levels = [crop(volume, margin) if cropped else volume]
    while max(levels[-1].shape[:3]) > 1:
        levels.append(downsample(levels[-1]))
    depth, height, width, _ = levels[0].shape
    print(f"{source}: {width} x {height} x {depth}, {len(levels)} levels")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_ktx2(out, levels)
    ktx = shutil.which("ktx")
    if ktx:
        subprocess.run([ktx, "validate", str(out)], check=True)
        subprocess.run([ktx, "deflate", "--zstd", "19", str(out), str(out)], check=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
