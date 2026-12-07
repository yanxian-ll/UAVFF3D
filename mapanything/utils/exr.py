"""Depth EXR fallback reader."""
from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _exr_cstr(data: bytes, pos: int) -> Tuple[str, int]:
    end = data.index(b"\x00", pos)
    return data[pos:end].decode("ascii"), end + 1


def _exr_zip_reconstruct(payload: bytes) -> bytes:
    raw = bytearray(zlib.decompress(payload))
    for i in range(1, len(raw)):
        raw[i] = (raw[i] + raw[i - 1] - 128) & 0xFF

    out = bytearray(len(raw))
    t1 = 0
    t2 = (len(raw) + 1) // 2
    s = 0
    while s < len(raw):
        out[s] = raw[t1]
        s += 1
        t1 += 1
        if s >= len(raw):
            break
        out[s] = raw[t2]
        s += 1
        t2 += 1
    return bytes(out)


def read_exr_depth(path: Path) -> np.ndarray:
    """Read simple scanline EXR depth files without OpenCV/OpenEXR support.

    This intentionally supports the UAV depth-map case: scanline EXR with
    UINT/HALF/FLOAT channels and NONE/ZIPS/ZIP compression. It is not a full
    general-purpose EXR implementation.
    """
    try:
        import OpenEXR

        exr = OpenEXR.File(str(path))
        channels = exr.channels()
        for name in ("Y", "Z", "R", "depth", "Depth"):
            if name in channels:
                return np.asarray(channels[name].pixels, dtype=np.float32)
        first = next(iter(channels.values()))
        return np.asarray(first.pixels, dtype=np.float32)
    except Exception:
        pass

    data = Path(path).read_bytes()
    if len(data) < 16 or data[:4] != b"v/1\x01":
        raise ValueError(f"Not an OpenEXR file: {path}")

    pos = 8
    attrs: Dict[str, Tuple[str, bytes]] = {}
    while True:
        name, pos = _exr_cstr(data, pos)
        if name == "":
            break
        attr_type, pos = _exr_cstr(data, pos)
        size = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        attrs[name] = (attr_type, data[pos : pos + size])
        pos += size

    compression = 0
    if "compression" in attrs:
        compression = int(attrs["compression"][1][0])

    if "dataWindow" not in attrs:
        raise ValueError(f"EXR missing dataWindow: {path}")
    xmin, ymin, xmax, ymax = struct.unpack("<iiii", attrs["dataWindow"][1])
    width = int(xmax - xmin + 1)
    height = int(ymax - ymin + 1)
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid EXR dataWindow for {path}: {(xmin, ymin, xmax, ymax)}")

    if "channels" not in attrs:
        raise ValueError(f"EXR missing channels: {path}")
    ch_data = attrs["channels"][1]
    ch_pos = 0
    channels: List[Tuple[str, int, int]] = []
    while ch_pos < len(ch_data):
        name, ch_pos = _exr_cstr(ch_data, ch_pos)
        if name == "":
            break
        pixel_type = struct.unpack_from("<i", ch_data, ch_pos)[0]
        ch_pos += 4
        ch_pos += 4  # pLinear + reserved
        x_sampling = struct.unpack_from("<i", ch_data, ch_pos)[0]
        ch_pos += 4
        y_sampling = struct.unpack_from("<i", ch_data, ch_pos)[0]
        ch_pos += 4
        if int(x_sampling) == 1 and int(y_sampling) == 1:
            channels.append((name, int(pixel_type), ch_pos))

    if not channels:
        raise ValueError(f"EXR has no supported full-resolution channels: {path}")

    preferred_names = {"Y", "Z", "R", "depth", "Depth"}
    selected_i = 0
    for i, (name, _pixel_type, _unused) in enumerate(channels):
        if name in preferred_names:
            selected_i = i
            break

    pixel_sizes = {0: 4, 1: 2, 2: 4}
    if any(pixel_type not in pixel_sizes for _name, pixel_type, _unused in channels):
        raise ValueError(f"EXR has unsupported channel pixel type: {path}")
    bytes_per_line = sum(pixel_sizes[pixel_type] * width for _name, pixel_type, _unused in channels)
    selected_name, selected_type, _unused = channels[selected_i]
    selected_size = pixel_sizes[selected_type]
    selected_offset = sum(
        pixel_sizes[pixel_type] * width
        for _name, pixel_type, _unused in channels[:selected_i]
    )

    if compression == 0:
        lines_per_chunk = 1
    elif compression == 2:
        lines_per_chunk = 1
    elif compression == 3:
        lines_per_chunk = 16
    else:
        raise ValueError(
            f"Unsupported EXR compression={compression} for {path}; "
            f"channel={selected_name}"
        )

    num_chunks = int(math.ceil(float(height) / float(lines_per_chunk)))
    offset_table_pos = pos
    chunk_offsets = [
        struct.unpack_from("<Q", data, offset_table_pos + 8 * i)[0]
        for i in range(num_chunks)
    ]

    depth = np.empty((height, width), dtype=np.float32)
    for chunk_offset in chunk_offsets:
        chunk_pos = int(chunk_offset)
        y = struct.unpack_from("<i", data, chunk_pos)[0]
        packed_size = struct.unpack_from("<I", data, chunk_pos + 4)[0]
        packed = data[chunk_pos + 8 : chunk_pos + 8 + int(packed_size)]
        if compression == 0:
            unpacked = packed
        else:
            unpacked = _exr_zip_reconstruct(packed)

        y0 = int(y - ymin)
        chunk_lines = min(lines_per_chunk, height - y0)
        expected_size = int(bytes_per_line * chunk_lines)
        if len(unpacked) < expected_size:
            raise ValueError(
                f"Short EXR chunk in {path}: got {len(unpacked)}, expected {expected_size}"
            )

        for line_i in range(chunk_lines):
            line_start = line_i * bytes_per_line + selected_offset
            line_bytes = unpacked[line_start : line_start + selected_size * width]
            if selected_type == 1:
                row = np.frombuffer(line_bytes, dtype="<f2").astype(np.float32)
            elif selected_type == 2:
                row = np.frombuffer(line_bytes, dtype="<f4").astype(np.float32)
            else:
                row = np.frombuffer(line_bytes, dtype="<u4").astype(np.float32)
            depth[y0 + line_i] = row.reshape(width)

    return depth
