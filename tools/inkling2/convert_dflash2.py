#!/usr/bin/env python3
"""Package the pinned Inkling-2-Mini DFlash2 BF16 weights for Gufo."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import struct
import sys
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gufo.safetensors import SafetensorsError, read_header, validate_file

SOURCE_REVISION = "4f9088ea66c21f2b99ed657d1941c306b03e84d2"
SOURCE_SHA256 = "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee"
SOURCE_BYTES = 989_975_616
HEADER_ALIGNMENT = 32
GGUF_STRING = 8
GGML_BF16 = 30
COPY_CHUNK = 4 << 20
ARCHITECTURE = "inkling2_dflash2"


class TensorSpec(NamedTuple):
    shape: tuple[int, ...]

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * 2


def specs() -> dict[str, TensorSpec]:
    """Describe source extents in row-major order and retain checkpoint names."""
    hidden, query, kv, ff = 2304, 4096, 1024, 6912
    rank, vocab, taps, groups = 256, 201024, 2, hidden // 16
    result = {
        "fc.weight": (hidden, 4 * hidden),
        "hidden_norm.weight": (hidden,),
        "norm.weight": (hidden,),
        "candidate_selector.hidden_projection.weight": (rank, hidden),
        "candidate_selector.predecessor_codebook": (vocab, rank),
        "candidate_selector.successor_codebook": (vocab, rank),
    }
    layer = {
        "input_layernorm.weight": (hidden,),
        "post_attention_layernorm.weight": (hidden,),
        "attention_conv.base_kernel": (2, taps, hidden),
        "attention_conv.kernel_projection.weight": (2 * taps * groups, hidden),
        "mlp_conv.base_kernel": (2, taps, hidden),
        "mlp_conv.kernel_projection.weight": (2 * taps * groups, hidden),
        "self_attn.q_proj.weight": (query, hidden),
        "self_attn.k_proj.weight": (kv, hidden),
        "self_attn.v_proj.weight": (kv, hidden),
        "self_attn.o_proj.weight": (hidden, query),
        "self_attn.q_norm.weight": (128,),
        "self_attn.k_norm.weight": (128,),
        "mlp.gate_proj.weight": (ff, hidden),
        "mlp.up_proj.weight": (ff, hidden),
        "mlp.down_proj.weight": (hidden, ff),
    }
    for index in range(5):
        for name, shape in layer.items():
            result[f"layers.{index}.{name}"] = shape
    return {name: TensorSpec(shape) for name, shape in result.items()}


def validate_specs(declared: dict) -> None:
    """Reject extra, missing or mis-shaped checkpoint tensors."""
    expected = specs()
    if declared.keys() != expected.keys():
        missing = sorted(expected.keys() - declared.keys())
        extra = sorted(declared.keys() - expected.keys())
        raise ValueError(f"checkpoint tensor inventory differs: missing {missing}, extra {extra}")
    for name, spec in expected.items():
        dtype, shape, _ = declared[name]
        if dtype != "BF16" or shape != spec.shape:
            raise ValueError(f"{name} must be BF16 {spec.shape}, got {dtype} {shape}")


def encode_header(tensors: dict[str, TensorSpec]) -> tuple[bytes, dict[str, int]]:
    """Encode a GGUF v3 tensor directory with aligned data-relative offsets."""
    metadata = {"general.architecture": ARCHITECTURE, "dflash2.source_revision": SOURCE_REVISION}
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))

    def write_string(value: str) -> None:
        binary = value.encode("ascii")
        header.extend(struct.pack("<Q", len(binary)))
        header.extend(binary)

    for key, value in metadata.items():
        write_string(key)
        header.extend(struct.pack("<I", GGUF_STRING))
        write_string(value)
    offsets = {}
    offset = 0
    for name, spec in tensors.items():
        write_string(name)
        header.extend(struct.pack("<I", len(spec.shape)))
        for extent in reversed(spec.shape):
            header.extend(struct.pack("<Q", extent))
        header.extend(struct.pack("<IQ", GGML_BF16, offset))
        offsets[name] = offset
        offset += spec.nbytes
        offset += (-offset) % HEADER_ALIGNMENT
    header.extend(bytes((-len(header)) % HEADER_ALIGNMENT))
    return bytes(header), offsets


def convert(source: Path, output: Path) -> None:
    """Verify source identity and stream its tensors into a new file."""
    if source.stat().st_size != SOURCE_BYTES:
        raise ValueError(f"{source} must be the pinned {SOURCE_BYTES}-byte checkpoint")
    with source.open("rb") as infile:
        if hashlib.file_digest(infile, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError(f"{source} does not match pinned revision {SOURCE_REVISION}")
    declared = validate_file(source)
    validate_specs(declared)
    _, data_start = read_header(source)
    header, offsets = encode_header(specs())
    with source.open("rb") as infile, output.open("xb") as outfile:
        outfile.write(header)
        for name, offset in offsets.items():
            begin, end = declared[name][2]
            outfile.write(bytes(len(header) + offset - outfile.tell()))
            infile.seek(data_start + begin)
            remaining = end - begin
            while remaining:
                chunk = infile.read(min(remaining, COPY_CHUNK))
                if not chunk:
                    raise ValueError(f"{name} ended before its declared size")
                outfile.write(chunk)
                remaining -= len(chunk)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="pinned model.safetensors")
    parser.add_argument("output", type=Path, help="new BF16 GGUF path")
    args = parser.parse_args()
    try:
        convert(args.source, args.output)
    except (OSError, SafetensorsError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
