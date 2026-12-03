"""Fit an Inkling2 INT4 output head to the diagonal activation second moment."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gufo.gguf import parse_gguf

EMBEDDING = 2304
BLOCK = 32
Q8_BYTES = 34
INT4_BYTES = 18
GROUPS = EMBEDDING // BLOCK
HEADER_BYTES = 72
TILE = 1024
SCALES = (13, 14, 15, 16, 17, 18, 19)


def model_identity(path: Path) -> bytes:
    with path.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    key = f"gguf-sha256-v1:{path.stat().st_size}:{checksum}".encode()
    return hashlib.sha256(key).hexdigest().encode()


def activation_import(paths: list[Path], identity: bytes) -> np.ndarray:
    moments = np.zeros(EMBEDDING, dtype=np.float64)
    rows = 0
    for path in paths:
        with path.open("rb") as source:
            if source.read(HEADER_BYTES) != b"IH4ACT01" + identity:
                raise ValueError(f"wrong activation header or model identity in {path}")
        payload_bytes = path.stat().st_size - HEADER_BYTES
        if payload_bytes <= 0 or payload_bytes % (EMBEDDING * 4):
            raise ValueError(f"incomplete activation rows in {path}")
        data = np.memmap(path, dtype="<f4", mode="r", offset=HEADER_BYTES)
        data = data.reshape(-1, EMBEDDING)
        if not np.isfinite(data).all():
            raise ValueError(f"nonfinite activation in {path}")
        rows += len(data)
        for start in range(0, len(data), TILE):
            batch = data[start:start + TILE].astype(np.float64)
            moments += (batch * batch).sum(axis=0)
    if rows < BLOCK or np.any(moments == 0):
        raise ValueError("capture at least 32 dense decode activations with nonzero channel energies")
    return (moments / rows).astype(np.float32).reshape(GROUPS, BLOCK)


def embed_weights(model: Path) -> np.ndarray:
    metadata = parse_gguf(model)
    candidates = [t for t in metadata["tensors"] if t["name"] == "output.weight"]
    if len(candidates) != 1:
        raise ValueError("a single-file Inkling2 GGUF with output.weight is required")
    output = candidates[0]
    vocab, channels = output["shape"]
    if channels != EMBEDDING or output["type_name"] != "Q8_0":
        raise ValueError("output.weight must be a 2304-channel Q8_0 matrix")
    text_vocab = metadata["user_kv"].get("inkling2_loop.vocab_size_unpadded")
    if not isinstance(text_vocab, int) or not 0 < text_vocab <= vocab:
        raise ValueError("missing or invalid Inkling2 text vocabulary size")
    return np.memmap(model, dtype=np.uint8, mode="r",
                     offset=metadata["data_offset"] + output["offset"],
                     shape=(text_vocab, GROUPS, Q8_BYTES))


def fit_tile(blocks: np.ndarray, moments: np.ndarray) -> np.ndarray:
    original_scale = blocks[..., :2].copy().view("<f2").astype(np.float32)[..., 0]
    raw = blocks[..., 2:].view(np.int8).astype(np.int16)
    values = raw * original_scale[..., None]
    if not np.isfinite(values).all() or np.any(original_scale < 0):
        raise ValueError("Q8_0 scale must be finite and nonnegative")
    best_codes = np.clip((raw + 136) // 16 - 8, -8, 7).astype(np.int8)
    best_scale = original_scale.astype("<f2")
    best_error = (((best_codes * (16 * original_scale[..., None]) - values) ** 2)
                  * moments).sum(axis=-1)
    for ratio in SCALES:
        denominator = ratio * original_scale[..., None]
        proposal = np.divide(values, denominator, out=np.zeros_like(values),
                             where=denominator > 0)
        codes = np.rint(proposal).clip(-8, 7).astype(np.int8)
        moment_codes = moments * codes
        norm = (moment_codes * codes).sum(axis=-1)
        weighted = (moment_codes * values).sum(axis=-1)
        scale = (np.divide(weighted, norm, out=np.zeros_like(weighted),
                           where=norm > 0) / 16).astype("<f2")
        represented = scale.astype(np.float32)[..., None] * 16
        updated = np.divide(values, represented, out=np.zeros_like(values),
                            where=represented > 0)
        codes = np.rint(updated).clip(-8, 7).astype(np.int8)
        error = (((codes * represented - values) ** 2) * moments).sum(axis=-1)
        improved = error < best_error
        best_error[improved] = error[improved]
        best_codes[improved] = codes[improved]
        best_scale[improved] = scale[improved]
    pack = np.empty((*blocks.shape[:-1], INT4_BYTES), dtype=np.uint8)
    pack[..., :2] = best_scale[..., None].view(np.uint8)
    nibbles = best_codes.view(np.uint8) & 15
    pack[..., 2:] = nibbles[..., :16] | (nibbles[..., 16:] << 4)
    return pack


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("captures", type=Path, nargs="+")
    args = parser.parse_args()
    identity = model_identity(args.model)
    moments = activation_import(args.captures, identity)
    weights = embed_weights(args.model)
    with NamedTemporaryFile(dir=args.output.parent) as output:
        output.write(b"IH4CAL01" + identity)
        for start in range(0, len(weights), TILE):
            output.write(fit_tile(weights[start:start + TILE], moments))
        output.flush()
        os.link(output.name, args.output)
    print(f"wrote {len(weights)} calibrated rows to {args.output}")


if __name__ == "__main__":
    main()
