"""Minimal OpenVDB reader for the Nubis Voxel Cloud Pack's VDBs (`tools/nvdf_to_ktx2.py`).

The pack's VDBs (`NVDFs/Examples/<Cloud>/VDB/<Cloud>.vdb`, Houdini 19.5, OpenVDB file version
224) hold four float grids over the same 512 x 64 x 512 index box: `dimensional_profile`,
`detail_type`, `density_scale` (fog volumes; the TGAs are their 8-bit rounding) and `sdf` (a level
set in metres, -62 .. 3309 m in the parkouring cloud, the TGA field data's source), each with a
uniform 8 m voxel (`UniformScaleTranslateMap`, scale 8, translation (-2044, 324, -2044)).

Reads only what those files use: `Tree_float_5_4_3` trees (root, 32^3 and 16^3 internal nodes,
8^3 leaves), the per-node value compression of OpenVDB >= 222 (`readCompressedValues` with its
metadata byte) and blosc-LZ4 chunks (blosc 1.x frames, byte shuffle). numpy only: LZ4 is decoded
in Python unless the `lz4` package is importable (then `lz4.block`); a pack file reads in ~5 s
either way. Inactive voxels hold their tile's or the background's value, as
OpenVDB's dense copy (`copyToDense`) gives them.
"""
import struct

import numpy as np

try:
    import lz4.block as _lz4_block
except ImportError:  # pure-Python fallback below
    _lz4_block = None


class _Reader:
    def __init__(self, data: bytes, pos: int = 0):
        self.b, self.p = data, pos

    def unpack(self, fmt: str):
        v = struct.unpack_from(fmt, self.b, self.p)
        self.p += struct.calcsize(fmt)
        return v if len(v) > 1 else v[0]

    def raw(self, n: int) -> bytes:
        v = self.b[self.p : self.p + n]
        self.p += n
        return v

    def string(self) -> str:
        return self.raw(self.unpack("<I")).decode("latin1")

    def mask(self, bits: int) -> np.ndarray:
        """A node mask: `bits` bits, little-endian bit order within 64-bit words."""
        return np.unpackbits(np.frombuffer(self.raw(bits // 8), np.uint8), bitorder="little").astype(bool)


def _metadata(r: _Reader) -> dict:
    decode = {
        "vec3i": "<3i", "vec3d": "<3d", "vec3s": "<3f", "float": "<f", "double": "<d",
        "int32": "<i", "int64": "<q",
    }
    meta = {}
    for _ in range(r.unpack("<I")):
        key, typ = r.string(), r.string()
        value = r.raw(r.unpack("<I"))
        if typ == "string":
            value = value.decode("latin1")
        elif typ == "bool":
            value = bool(value[0])
        elif typ in decode:
            value = struct.unpack(decode[typ], value)
            value = value[0] if len(value) == 1 else value
        meta[key] = value
    return meta


def _lz4_decode(src: bytes, n: int) -> bytes:
    """One raw LZ4 block (no frame) decoding to `n` bytes."""
    if _lz4_block is not None:
        return _lz4_block.decompress(src, uncompressed_size=n)
    out, p, end = bytearray(), 0, len(src)
    while p < end:
        token = src[p]
        p += 1
        length = token >> 4
        if length == 15:
            while True:
                c = src[p]
                p += 1
                length += c
                if c != 255:
                    break
        out += src[p : p + length]
        p += length
        if p >= end:
            break
        offset = src[p] | (src[p + 1] << 8)
        p += 2
        length = token & 15
        if length == 15:
            while True:
                c = src[p]
                p += 1
                length += c
                if c != 255:
                    break
        length += 4
        start = len(out) - offset
        if offset >= length:
            out += out[start : start + length]
        else:  # overlapping match: the last `offset` bytes repeat
            out += (bytes(out[start:]) * (length // offset + 1))[:length]
    if len(out) != n:
        raise ValueError(f"LZ4 block decoded to {len(out)} bytes, expected {n}")
    return bytes(out)


def _blosc_decode(b: bytes, p: int) -> bytes:
    """A blosc 1.x frame at `p` (OpenVDB's `bloscFromStream`): LZ4 blocks, optional byte shuffle."""
    _version, _lz_version, flags, typesize, nbytes, blocksize, _cbytes = struct.unpack_from("<BBBBIII", b, p)
    if flags & 0x2:  # memcpyed
        return bytes(b[p + 16 : p + 16 + nbytes])
    if flags >> 5 != 1:
        raise ValueError(f"blosc compressor {flags >> 5} is not LZ4")
    if flags & 0x4:
        raise ValueError("blosc bit shuffle is not supported")
    out = bytearray()
    for i in range(-(-nbytes // blocksize)):
        q = p + struct.unpack_from("<i", b, p + 16 + 4 * i)[0]
        size = min(blocksize, nbytes - i * blocksize)
        # blosc splits a full block into one stream per byte of the type (c-blosc `split_block`).
        split = not flags & 0x10 and typesize <= 16 and size // typesize >= 128 and size == blocksize
        streams = typesize if split else 1
        block = bytearray()
        for _ in range(streams):
            csize = struct.unpack_from("<i", b, q)[0]
            q += 4
            n = size // streams
            block += b[q : q + n] if csize == n else _lz4_decode(bytes(b[q : q + csize]), n)
            q += csize
        if flags & 0x1 and typesize > 1:  # byte shuffle: byte j of every element together
            whole = (size // typesize) * typesize
            block = (
                np.frombuffer(bytes(block[:whole]), np.uint8).reshape(typesize, -1).T.tobytes()
                + bytes(block[whole:])
            )
        out += block
    return bytes(out)


def _compressed_values(r: _Reader, value_mask: np.ndarray, background: float) -> np.ndarray:
    """A node's values (OpenVDB `readCompressedValues`, file version >= 222, float, blosc)."""
    n = value_mask.size
    mode = r.unpack("<B")
    inactive = [background, -background]
    if mode == 1:  # NO_MASK_AND_MINUS_BG
        inactive[0] = -background
    elif mode in (2, 4, 5):  # one or two inactive values stored
        inactive[0] = r.unpack("<f")
        if mode == 5:
            inactive[1] = r.unpack("<f")
    selection = r.mask(n) if mode in (3, 4, 5) else None
    count = n if mode == 6 else int(value_mask.sum())  # 6: NO_MASK_AND_ALL_VALS
    nbytes = r.unpack("<q")
    if nbytes <= 0:  # stored uncompressed
        data = r.raw(-nbytes)
    else:
        data = _blosc_decode(r.b, r.p)
        r.p += nbytes
    values = np.frombuffer(data, "<f4")
    if values.size != count:
        raise ValueError(f"{values.size} values, expected {count} (mode {mode})")
    if count == n:
        return values.copy()
    out = np.full(n, inactive[0], np.float32)
    if selection is not None:
        out[selection] = inactive[1]
    out[value_mask] = values
    return out


def _read_grid(b: bytes, topology_pos: int, block_pos: int, lo, shape) -> np.ndarray:
    """A `Tree_float_5_4_3` grid as a dense float32 array over index [lo, lo + shape)."""
    r = _Reader(b, topology_pos)
    _buffer_count, background, tiles, children = r.unpack("<ifII")
    volume = np.full(shape, background, np.float32)

    def fill(origin, size, value):
        idx = tuple(
            slice(min(max(o - l, 0), s), min(max(o - l + size, 0), s))
            for o, l, s in zip(origin, lo, shape)
        )
        volume[idx] = value

    for _ in range(tiles):
        origin = r.unpack("<3i")
        value, _active = r.unpack("<fB")
        fill(origin, 4096, value)
    leaves = []

    def internal(origin, log2):
        # Children are 128^3 (log2 5: 32^3 children of the 4096^3 node) or 8^3 (log2 4) voxels.
        n = 1 << (3 * log2)
        child_size = 128 if log2 == 5 else 8
        child_mask, value_mask = r.mask(n), r.mask(n)
        values = _compressed_values(r, value_mask, background)
        coords = lambda i: (
            origin[0] + (i >> (2 * log2)) * child_size,
            origin[1] + ((i >> log2) & ((1 << log2) - 1)) * child_size,
            origin[2] + (i & ((1 << log2) - 1)) * child_size,
        )
        for i in np.nonzero(~child_mask & (values != background))[0]:
            fill(coords(i), child_size, values[i])
        for i in np.nonzero(child_mask)[0]:
            if log2 == 5:
                internal(coords(i), 4)
            else:
                r.mask(512)  # the leaf's topology: its value mask (read again with its buffer)
                leaves.append(coords(i))

    for _ in range(children):
        internal(r.unpack("<3i"), 5)
    # Leaf buffers, in topology order: value mask, then the values.
    r.p = block_pos
    for origin in leaves:
        values = _compressed_values(r, r.mask(512), background).reshape(8, 8, 8)
        o = [origin[i] - lo[i] for i in range(3)]
        dst = tuple(slice(max(o[i], 0), min(o[i] + 8, shape[i])) for i in range(3))
        src = tuple(slice(dst[i].start - o[i], dst[i].stop - o[i]) for i in range(3))
        volume[dst] = values[src]
    return volume


def read_vdb(path) -> tuple:
    """Every float grid of a VDB as dense float32 arrays indexed [x, y, z] over the union of the
    grids' index bounding boxes, and that box's `(lo, voxel_size, translation)` (from the first
    grid's transform). Returns `(grids, lo, voxel_size, translation)`."""
    b = open(path, "rb").read()
    r = _Reader(b)
    if r.raw(8) != b" BDV\0\0\0\0":
        raise ValueError(f"{path}: not a VDB file")
    file_version = r.unpack("<I")
    if file_version < 222:
        raise ValueError(f"{path}: VDB file version {file_version} < 222 is not supported")
    r.unpack("<IIB")  # library version, has grid offsets
    r.raw(36)  # UUID
    _metadata(r)
    descriptors = []
    for _ in range(r.unpack("<I")):
        name, typ, _instance = r.string(), r.string(), r.string()
        grid_pos, block_pos, end_pos = r.unpack("<3q")
        if typ != "Tree_float_5_4_3":
            raise ValueError(f"{path}: grid {name} is a {typ}, not Tree_float_5_4_3")
        g = _Reader(b, grid_pos)
        compression = g.unpack("<I")
        if compression & 0x1:  # zip
            raise ValueError(f"{path}: grid {name} is zip compressed, not blosc")
        meta = _metadata(g)
        map_type = g.string()
        if map_type != "UniformScaleTranslateMap":
            raise ValueError(f"{path}: grid {name} has a {map_type}")
        translation, scale = g.unpack("<3d"), g.unpack("<3d")
        g.raw(24 + 72)  # voxel size, then the inverse scale and derived terms
        descriptors.append((name, g.p, block_pos, meta, scale, translation))
        r.p = end_pos
    lo = np.min([d[3]["file_bbox_min"] for d in descriptors], axis=0)
    hi = np.max([d[3]["file_bbox_max"] for d in descriptors], axis=0)
    shape = tuple(int(v) for v in hi - lo + 1)
    grids = {name: _read_grid(b, pos, block, lo, shape) for name, pos, block, *_ in descriptors}
    return grids, tuple(int(v) for v in lo), descriptors[0][4][0], descriptors[0][5]
