#!/usr/bin/env python3
"""Train and export an optional Inkling 2 loop-state proposal head.

Trace files come from inkling2_bench --loop-head-training-trace. Training and
validation must use distinct prompt hashes. Runtime verification remains the
source of truth; the confidence gate only controls how many proposals to try.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Final

try:
    import numpy as np
    import torch
    from torch import Tensor, nn
except ModuleNotFoundError as error:
    raise SystemExit(
        "loop-head training needs PyTorch and NumPy; install them in the "
        "training environment before exporting an artifact"
    ) from error


INPUTS: Final = 9216
RANK: Final = 128
HORIZONS: Final = 7
ROWS: Final = 32768
CLASSES: Final = ROWS + 1
Q8_ROW_BYTES: Final = 136
REQUIRED_CONTEXT: Final = 131072
TRACE_MAGIC: Final = b"GUFOLH1\0"
ARTIFACT_MAGIC: Final = b"GUFOMH1\0"


@dataclass(frozen=True)
class Trace:
    model_hash: bytes
    prompt_hash: bytes
    target_vocab: int
    context: int
    vocab_ids: np.ndarray
    features: np.ndarray
    labels: np.ndarray


def read_trace(path: Path) -> Trace:
    """Read and validate one fixed-shape autoregressive trace."""
    raw = path.read_bytes()
    if len(raw) < 8 or raw[:8] != TRACE_MAGIC:
        raise ValueError(f"{path}: invalid trace magic; regenerate with bench")
    offset = 8
    version, width, rank, horizons, rows, vocab = struct.unpack_from("<6I", raw, offset)
    offset += 24
    context, samples = struct.unpack_from("<2Q", raw, offset)
    offset += 16
    model_hash = raw[offset : offset + 32]
    prompt_hash = raw[offset + 32 : offset + 64]
    offset += 64
    expected = (1, INPUTS, RANK, HORIZONS, ROWS)
    if (version, width, rank, horizons, rows) != expected:
        raise ValueError(f"{path}: incompatible trace dimensions; regenerate")
    if len(model_hash) != 32 or len(prompt_hash) != 32 or samples == 0:
        raise ValueError(f"{path}: invalid trace metadata")
    vocab_ids = np.frombuffer(raw, dtype="<u4", count=ROWS, offset=offset).copy()
    offset += ROWS * 4
    if np.any(vocab_ids >= vocab) or np.unique(vocab_ids).size != ROWS:
        raise ValueError(f"{path}: candidate token map is invalid")
    row_bytes = INPUTS * 4 + HORIZONS * 4
    if len(raw) != offset + samples * row_bytes:
        raise ValueError(f"{path}: trace length does not match sample count")
    features = np.empty((samples, INPUTS), dtype=np.float32)
    labels = np.empty((samples, HORIZONS), dtype=np.int64)
    for sample in range(samples):
        start = offset + sample * row_bytes
        features[sample] = np.frombuffer(raw, dtype="<f4", count=INPUTS, offset=start)
        labels[sample] = np.frombuffer(
            raw, dtype="<u4", count=HORIZONS, offset=start + INPUTS * 4
        )
    if not np.isfinite(features).all() or np.any(labels >= vocab):
        raise ValueError(f"{path}: non-finite feature or out-of-range label")
    return Trace(model_hash, prompt_hash, vocab, context, vocab_ids, features, labels)


class SharedLoopHead(nn.Module):
    """One shared feature trunk, horizon projections, and one shared classifier."""

    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Linear(INPUTS, RANK)
        self.horizons = nn.ModuleList(nn.Linear(RANK, RANK) for _ in range(HORIZONS))
        self.output = nn.Linear(RANK, CLASSES)

    def forward(self, features: Tensor) -> Tensor:
        hidden = torch.relu(self.input(features))
        states = torch.stack([torch.relu(layer(hidden)) for layer in self.horizons], dim=1)
        return self.output(states)


def calibrated_threshold(confidence: np.ndarray, correct: np.ndarray,
                         minimum_precision: float, minimum_support: int) -> float:
    """Return the broadest confidence cutoff meeting held-out precision."""
    order = np.argsort(-confidence, kind="stable")
    ordered_correct = correct[order].astype(np.int64)
    cumulative = np.cumsum(ordered_correct)
    support = np.arange(1, len(order) + 1)
    eligible = (support >= minimum_support) & (cumulative / support >= minimum_precision)
    if not np.any(eligible):
        return 1.0
    accepted = int(np.flatnonzero(eligible)[-1])
    return float(confidence[order[accepted]])


def round_threshold_up_f16(value: float) -> float:
    """Round a confidence cutoff upward so F16 export cannot weaken it."""
    rounded = np.float16(value)
    if float(rounded) < value:
        rounded = np.nextafter(rounded, np.float16(np.inf))
    return float(rounded)


def quantize_q8_rows(weights: np.ndarray) -> bytes:
    """Encode [classes, 128] weights as four GGML-compatible Q8_0 blocks."""
    output = bytearray()
    for row in weights:
        for block in row.reshape(4, 32):
            maximum = float(np.max(np.abs(block)))
            scale = np.float16(maximum / 127.0 if maximum else 0.0).item()
            if not math.isfinite(scale):
                raise ValueError("Q8_0 output scale overflowed F16")
            quantized = np.zeros(32, dtype=np.int8) if scale == 0 else np.clip(
                np.rint(block / scale), -127, 127
            ).astype(np.int8)
            output.extend(struct.pack("<e", scale))
            output.extend(quantized.tobytes())
    return bytes(output)


def dequantize_q8_rows(encoded: bytes) -> np.ndarray:
    """Decode exported Q8_0 rows for confidence calibration."""
    decoded = np.empty((CLASSES, RANK), dtype=np.float32)
    offset = 0
    for row in range(CLASSES):
        for block in range(4):
            scale = struct.unpack_from("<e", encoded, offset)[0]
            values = np.frombuffer(encoded, dtype=np.int8, count=32, offset=offset + 2)
            decoded[row, block * 32 : (block + 1) * 32] = values * scale
            offset += 34
    return decoded


def f16_bytes(values: np.ndarray) -> bytes:
    """Serialize finite arrays as little-endian IEEE F16."""
    converted = np.asarray(values, dtype="<f2")
    if not np.isfinite(converted).all():
        raise ValueError("export contains non-finite F16 weights")
    return converted.tobytes(order="C")


def fit(args: argparse.Namespace) -> dict[str, object]:
    """Train, calibrate on a held-out prompt, and write GUFOMH1 weights."""
    training = read_trace(args.train)
    validation = read_trace(args.validation)
    if (training.context != REQUIRED_CONTEXT or
            validation.context != REQUIRED_CONTEXT):
        raise ValueError(
            "training and validation traces must both start at 131072 tokens"
        )
    if training.prompt_hash == validation.prompt_hash:
        raise ValueError("training and validation prompt hashes must differ")
    if (training.model_hash != validation.model_hash or
            training.target_vocab != validation.target_vocab or
            not np.array_equal(training.vocab_ids, validation.vocab_ids)):
        raise ValueError("trace model identity or candidate maps differ")
    token_to_class = np.full(training.target_vocab, ROWS, dtype=np.int64)
    token_to_class[training.vocab_ids] = np.arange(ROWS, dtype=np.int64)
    train_labels = token_to_class[training.labels]
    validation_labels = token_to_class[validation.labels]

    mean = training.features.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = training.features.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    x_train = torch.from_numpy((training.features - mean) / scale)
    y_train = torch.from_numpy(train_labels)
    # Deployment folds feature standardization into the first F16 layer, so
    # calibration must feed the same raw feature values as the runtime.
    x_validation = torch.from_numpy(validation.features)
    y_validation = torch.from_numpy(validation_labels)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = SharedLoopHead().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    generator = torch.Generator().manual_seed(args.seed)
    model.train()
    for _epoch in range(args.epochs):
        permutation = torch.randperm(len(x_train), generator=generator)
        for start in range(0, len(permutation), args.batch_size):
            indices = permutation[start : start + args.batch_size]
            x = x_train[indices].to(device)
            y = y_train[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, CLASSES), y.reshape(-1)
            )
            loss.backward()
            optimizer.step()

    input_weight = model.input.weight.detach().cpu().numpy().astype(np.float32)
    input_bias = model.input.bias.detach().cpu().numpy().astype(np.float32)
    effective_weight = input_weight / scale[np.newaxis, :]
    effective_bias = input_bias - effective_weight @ mean
    horizon_weights = np.stack([
        layer.weight.detach().cpu().numpy() for layer in model.horizons
    ]).astype(np.float32)
    horizon_bias = np.stack([
        layer.bias.detach().cpu().numpy() for layer in model.horizons
    ]).astype(np.float32)
    output_weight = model.output.weight.detach().cpu().numpy().astype(np.float32)
    output_bias = model.output.bias.detach().cpu().numpy().astype(np.float32)
    # Calibrate the exact F16/Q8 artifact representation, so the gate reflects
    # deployed proposals instead of the higher-precision training model.
    input_weight = effective_weight.astype("<f2").astype(np.float32)
    input_bias = effective_bias.astype("<f2").astype(np.float32)
    horizon_weights = horizon_weights.astype("<f2").astype(np.float32)
    horizon_bias = horizon_bias.astype("<f2").astype(np.float32)
    output_bias = output_bias.astype("<f2").astype(np.float32)
    if not all(np.isfinite(values).all() for values in (
        input_weight, input_bias, horizon_weights, horizon_bias, output_bias
    )):
        raise ValueError("F16 conversion overflowed; reduce training scale")
    q8_output = quantize_q8_rows(output_weight)
    output_weight = dequantize_q8_rows(q8_output)
    torch_input_weight = torch.from_numpy(input_weight).to(device)
    torch_input_bias = torch.from_numpy(input_bias).to(device)
    torch_horizon_weights = torch.from_numpy(horizon_weights).to(device)
    torch_horizon_bias = torch.from_numpy(horizon_bias).to(device)
    torch_output_weight = torch.from_numpy(output_weight).to(device)
    torch_output_bias = torch.from_numpy(output_bias).to(device)
    confidences = np.empty((len(validation.features), HORIZONS), dtype=np.float32)
    correct = np.empty((len(validation.features), HORIZONS), dtype=np.bool_)
    with torch.no_grad():
        for start in range(0, len(validation.features), args.batch_size):
            end = min(start + args.batch_size, len(validation.features))
            x = x_validation[start:end].to(device)
            hidden = torch.relu(nn.functional.linear(
                x, torch_input_weight, torch_input_bias,
            ))
            states = torch.relu(torch.einsum(
                "br,hkr->bhk", hidden, torch_horizon_weights
            ) + torch_horizon_bias)
            logits = nn.functional.linear(
                states.reshape(-1, RANK),
                torch_output_weight, torch_output_bias,
            ).reshape(end - start, HORIZONS, CLASSES)
            probabilities = torch.softmax(logits, dim=-1)
            max_values, predictions = probabilities.max(dim=-1)
            confidences[start:end] = max_values.cpu().numpy()
            correct[start:end] = (
                predictions.cpu().numpy() == validation_labels[start:end]
            )
    thresholds = np.empty(HORIZONS, dtype=np.float32)
    for horizon in range(HORIZONS):
        prior_prefix_correct = correct[:, :horizon].all(axis=1)
        thresholds[horizon] = round_threshold_up_f16(
            calibrated_threshold(
                confidences[prior_prefix_correct, horizon],
                correct[prior_prefix_correct, horizon],
                args.minimum_precision, args.minimum_support,
            )
        )
    artifact = bytearray(ARTIFACT_MAGIC)
    artifact.extend(struct.pack(
        "<8I", 1, INPUTS, RANK, HORIZONS, ROWS, CLASSES,
        training.target_vocab, 0,
    ))
    artifact.extend(training.model_hash)
    artifact.extend(np.asarray(training.vocab_ids, dtype="<u4").tobytes())
    artifact.extend(f16_bytes(effective_weight))
    artifact.extend(f16_bytes(effective_bias))
    artifact.extend(f16_bytes(horizon_weights))
    artifact.extend(f16_bytes(horizon_bias))
    artifact.extend(q8_output)
    artifact.extend(f16_bytes(output_bias))
    artifact.extend(f16_bytes(thresholds))
    with args.output.open("xb") as output_file:
        output_file.write(artifact)
    report: dict[str, object] = {
        "model_hash": training.model_hash.hex(),
        "train_prompt_hash": training.prompt_hash.hex(),
        "validation_prompt_hash": validation.prompt_hash.hex(),
        "train_samples": len(training.features),
        "validation_samples": len(validation.features),
        "train_context_tokens": training.context,
        "validation_context_tokens": validation.context,
        "target_vocab": training.target_vocab,
        "candidate_coverage": float(np.mean(validation_labels != ROWS)),
        "per_horizon_accuracy": correct.mean(axis=0).tolist(),
        "confidence_thresholds": thresholds.tolist(),
        "artifact_bytes": len(artifact),
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "minimum_precision": args.minimum_precision,
        "minimum_support": args.minimum_support,
    }
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--minimum-precision", type=float, default=0.98)
    parser.add_argument("--minimum-support", type=int, default=20)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.minimum_support < 1:
        parser.error("epochs, batch-size, and minimum-support must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be finite and positive")
    if not 0.0 < args.minimum_precision <= 1.0:
        parser.error("minimum-precision must be in (0, 1]")
    return args


def main() -> int:
    args = parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("output and report paths must be new to preserve prior results")
    report = fit(args)
    with args.report.open("x", encoding="utf-8") as report_file:
        report_file.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
