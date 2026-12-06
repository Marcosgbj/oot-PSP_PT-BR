#!/usr/bin/env python3
"""Build data/segments/oot_psp_assets.bin on the host from an NTSC 1.0 ROM.

Mirrors OotPspAssetBuilder_Build() in src/port/psp/oot_psp_asset_builder.c using
the checked-in assets/psp/ntsc-1.0/generated.zip and asset_transform.z metadata.
"""

from __future__ import annotations

import argparse
import re
import struct
import zipfile
import zlib
from pathlib import Path


ROM_SIZE = 0x02000000
EXPECTED_HEADER = bytes.fromhex("803712400000000f8000040000001449")
DMADATA_OFFSET = 0x7430
DMADATA_COUNT = 1510
TRANSFORM_ZERO_SELECTOR = 56
TRANSFORM_MAPPED_SELECTOR = 57

ASSET_ENTRY_RE = re.compile(
    r"\{ (0x[0-9A-F]+), (0x[0-9A-F]+), (0x[0-9A-F]+), (0x[0-9A-F]+), "
    r'(0x[0-9A-F]+), (0x[0-9A-F]+), "([^"]+)" \}'
)


def decompress_yaz0(data: bytes, output_size: int) -> bytes:
    """Decompress a Yaz0-compressed N64 asset."""
    if len(data) < 16 or data[:4] != b"Yaz0":
        raise ValueError("Invalid Yaz0 header")
    if struct.unpack_from(">I", data, 4)[0] != output_size:
        raise ValueError("Unexpected Yaz0 uncompressed size")

    output = bytearray(output_size)
    src = 16
    dst = 0
    code = 0
    valid_bits = 0
    data_len = len(data)

    while dst < output_size:
        if valid_bits == 0:
            if src >= data_len:
                raise ValueError("Truncated Yaz0 input")
            code = data[src]
            src += 1
            valid_bits = 8

        if code & 0x80:
            if src >= data_len:
                raise ValueError("Truncated Yaz0 literal")
            output[dst] = data[src]
            src += 1
            dst += 1
        else:
            if src + 2 > data_len:
                raise ValueError("Truncated Yaz0 match")
            b1 = data[src]
            b2 = data[src + 1]
            src += 2
            distance = ((b1 & 0x0F) << 8) | b2
            length = b1 >> 4
            if length == 0:
                if src >= data_len:
                    raise ValueError("Truncated Yaz0 extended length")
                length = data[src] + 0x12
                src += 1
            else:
                length += 2
            if distance + 1 > dst or dst + length > output_size:
                raise ValueError("Invalid Yaz0 backreference")
            copy_pos = dst - distance - 1
            for _ in range(length):
                output[dst] = output[copy_pos]
                dst += 1
                copy_pos += 1

        code <<= 1
        valid_bits -= 1

    return bytes(output)


def load_asset_entries(generated_zip: Path) -> list[tuple[int, int, int, int, int, int, str]]:
    """Parse gOotPspExternalAssets entries from generated.zip."""
    with zipfile.ZipFile(generated_zip, "r") as archive:
        text = archive.read("oot_psp_asset_segments.c").decode("utf-8")

    return [
        (int(vs, 16), int(ve, 16), int(ovs, 16), int(ove, 16), int(fl, 16), int(foff, 16), name)
        for vs, ve, ovs, ove, fl, foff, name in ASSET_ENTRY_RE.findall(text)
    ]


def load_dma_table(rom: bytes) -> dict[tuple[int, int], tuple[int, int]]:
    """Load the ROM's dmadata table keyed by (vromStart, vromEnd)."""
    table: dict[tuple[int, int], tuple[int, int]] = {}
    for index in range(DMADATA_COUNT):
        vs, ve, rs, re_ = struct.unpack_from(">IIII", rom, DMADATA_OFFSET + (index * 16))
        table[(vs, ve)] = (rs, re_)
    return table


def transform_asset(
    data: bytes,
    asset_index: int,
    opz: bytes,
    cursor: int,
    permutations: list[bytes],
) -> tuple[bytes, int]:
    """Apply one OPZ4 asset transform entry."""
    manifest_index, manifest_size, payload_size, compressed_size = struct.unpack_from("<IIII", opz, cursor)
    cursor += 16
    size = len(data)
    selector_count = (size + 7) // 8
    if manifest_index != asset_index or manifest_size != size or payload_size < selector_count:
        raise ValueError(f"OPZ4 header mismatch at asset {asset_index}")

    payload = zlib.decompress(opz[cursor : cursor + compressed_size])
    cursor += compressed_size
    if len(payload) != payload_size:
        raise ValueError(f"OPZ4 payload size mismatch at asset {asset_index}")

    selectors = payload[:selector_count]
    mappings = memoryview(payload)[selector_count:]
    mapping_cursor = 0
    output = bytearray(size)

    for block_index, selector in enumerate(selectors):
        offset = block_index * 8
        block_size = min(8, size - offset)

        if selector < len(permutations):
            if block_size != 8:
                raise ValueError(f"Non-8-byte permutation block at asset {asset_index}")
            perm = permutations[selector]
            for i in range(8):
                output[offset + i] = data[offset + perm[i]]
        elif selector == TRANSFORM_ZERO_SELECTOR:
            pass
        elif selector == TRANSFORM_MAPPED_SELECTOR:
            for i in range(block_size):
                source_offset, delta = struct.unpack_from("<IB", mappings, mapping_cursor)
                mapping_cursor += 5
                output[offset + i] = (data[source_offset] + delta) & 0xFF
        else:
            raise ValueError(f"Unknown OPZ4 selector {selector} at asset {asset_index}")

    if mapping_cursor != len(mappings):
        raise ValueError(f"Unconsumed OPZ4 mapping bytes at asset {asset_index}")

    return bytes(output), cursor


def build_packed_assets(rom_path: Path, generated_zip: Path, transform_path: Path, output_path: Path) -> int:
    """Extract and transform all PSP assets from rom_path into output_path."""
    rom = rom_path.read_bytes()
    if len(rom) != ROM_SIZE or rom[:16] != EXPECTED_HEADER:
        raise ValueError(f"{rom_path} is not a 32 MiB big-endian NTSC 1.0 .z64 ROM")

    entries = load_asset_entries(generated_zip)
    dma_table = load_dma_table(rom)
    opz = transform_path.read_bytes()
    if len(opz) < 12 or opz[:4] != b"OPZ4":
        raise ValueError(f"Invalid transform file: {transform_path}")

    manifest_count, permutation_count = struct.unpack_from("<II", opz, 4)
    if permutation_count != TRANSFORM_ZERO_SELECTOR:
        raise ValueError(f"Unexpected permutation count: {permutation_count}")

    perm_end = 12 + (permutation_count * 8)
    permutations = [opz[12 + (i * 8) : 12 + ((i + 1) * 8)] for i in range(permutation_count)]
    cursor = perm_end
    native_seen = 0

    last = entries[-1]
    expected_size = last[5] + (last[1] - last[0])
    packed = bytearray(expected_size)

    for asset_index, (vs, ve, ovs, ove, flags, file_offset, name) in enumerate(entries):
        asset_size = ve - vs
        dma_entry = dma_table.get((ovs, ove))
        if dma_entry is None and name == "nes_message_data_static":
            for (d_vs, d_ve), (d_rs, d_re) in dma_table.items():
                if d_vs == ovs and d_re == 0 and (d_ve - d_vs) >= asset_size:
                    dma_entry = (d_rs, d_re)
                    break

        if dma_entry is None:
            if flags == 0 and name == "bump_texture_static":
                packed[file_offset : file_offset + asset_size] = bytes(asset_size)
                continue
            raise ValueError(f"Missing DMA entry for {name} ({ovs:08X}-{ove:08X})")

        rom_start, rom_end = dma_entry
        if rom_start == 0xFFFFFFFF:
            raise ValueError(f"Unmapped ROM entry for {name}")

        if rom_end == 0:
            raw = rom[rom_start : rom_start + asset_size]
        else:
            raw = decompress_yaz0(rom[rom_start:rom_end], asset_size)

        if flags != 0:
            raw, cursor = transform_asset(raw, asset_index, opz, cursor, permutations)
            native_seen += 1

        if len(raw) != asset_size:
            raise ValueError(f"Size mismatch for {name}: {len(raw)} != {asset_size}")
        packed[file_offset : file_offset + asset_size] = raw

    if native_seen != manifest_count or cursor != len(opz):
        raise ValueError("Transform manifest did not match asset table")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(packed)
    return expected_size


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build PSP oot_psp_assets.bin from an NTSC 1.0 .z64 ROM.")
    parser.add_argument("rom", type=Path, help="Path to NTSC 1.0 .z64 ROM")
    parser.add_argument("output", type=Path, help="Output path for oot_psp_assets.bin")
    parser.add_argument(
        "--generated-zip",
        type=Path,
        default=repo_root / "assets/psp/ntsc-1.0/generated.zip",
        help="Path to generated.zip",
    )
    parser.add_argument(
        "--transform",
        type=Path,
        default=repo_root / "assets/psp/ntsc-1.0/asset_transform.z",
        help="Path to asset_transform.z",
    )
    args = parser.parse_args()

    size = build_packed_assets(args.rom, args.generated_zip, args.transform, args.output)
    print(f"Built {args.output} ({size} bytes) from {args.rom}")


if __name__ == "__main__":
    main()
