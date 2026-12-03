"""Inkling 2 の途中状態とgreedyラベルのバイナリ対応を検査する。"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO


_STATE_MAGIC = b"GUFOLP1\0"
_TARGET_MAGIC = b"GUFOTG1\0"
_STATE_VERSION = 1
_TARGET_VERSION = 1
_MAX_SAMPLES = 4096
_MAX_PASSES = 8
_DRAFT_WIDTH = 7
_STATE_PREFIX = struct.Struct("<QiiII")
_TARGET_RECORD = struct.Struct("<Qii")


@dataclass(frozen=True)
class TracePairSummary:
    """対応検査の結果を保持する不変レコード。"""

    context_length: int
    sample_count: int
    pass_visits: tuple[int, ...]
    embedding_width: int
    finite_state_values: int
    greedy_matches_input_next: int


def _read_exact(stream: BinaryIO, size: int, label: str) -> bytes:
    """要求したバイト数を読み、途中切れを入力エラーとして返す。"""
    payload = stream.read(size)
    if len(payload) != size:
        raise ValueError(f"{label} length is truncated: expected {size} bytes")
    return payload


def _read_state_header(stream: BinaryIO) -> tuple[int, int, int, tuple[int, ...]]:
    """loop-state形式のヘッダーを読み、寸法と訪問位置を検証する。"""
    fixed = _read_exact(stream, 36, "state header")
    magic, version, pass_count, embedding_width, context, sample_count = (
        struct.unpack("<8sIIIQQ", fixed)
    )
    if magic != _STATE_MAGIC or version != _STATE_VERSION:
        raise ValueError("state trace magic or version is unsupported")
    if not 1 <= pass_count <= _MAX_PASSES:
        raise ValueError("state trace pass count is outside the supported range")
    if embedding_width <= 0 or context <= 0:
        raise ValueError("state trace dimensions must be positive")
    if not 1 <= sample_count <= _MAX_SAMPLES:
        raise ValueError("state trace sample count is outside the supported range")
    visit_bytes = _read_exact(stream, pass_count * 4, "state visits")
    visits = struct.unpack(f"<{pass_count}i", visit_bytes)
    if any(right <= left for left, right in zip(visits, visits[1:])):
        raise ValueError("state trace visits must be strictly increasing")
    return context, sample_count, embedding_width, visits


def _read_target_header(stream: BinaryIO) -> tuple[int, int]:
    """target-label形式のヘッダーを読み、版と件数を検証する。"""
    payload = _read_exact(stream, 28, "target header")
    magic, version, context, sample_count = struct.unpack("<8sIQQ", payload)
    if magic != _TARGET_MAGIC or version != _TARGET_VERSION:
        raise ValueError("target trace magic or version is unsupported")
    if context <= 0 or not 1 <= sample_count <= _MAX_SAMPLES:
        raise ValueError("target trace dimensions are outside the supported range")
    return context, sample_count


def _validate_file_length(path: Path, expected: int, label: str) -> None:
    """トレースの余分な末尾データと切り詰めを拒否する。"""
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(
            f"{label} length mismatch: expected {expected} bytes, found {actual}"
        )


def validate_trace_pair(state_path: Path, target_path: Path) -> TracePairSummary:
    """状態トレースとgreedyラベルの各標本が同じ入力位置か検査する。

    引数:
        state_path: GUFOLP1形式のloop状態トレース。
        target_path: GUFOTG1形式のtarget greedyラベル。
    戻り値:
        寸法、訪問位置、有限状態値数、入力次トークンとのgreedy一致数。
    使用例:
        `validate_trace_pair(Path("states.bin"), Path("target.bin"))`
    注意:
        この関数は予測ヘッドの品質や速度を評価せず、採取データの整合性だけを検証する。
    """
    with state_path.open("rb") as state_stream, target_path.open("rb") as target_stream:
        context, sample_count, embedding_width, visits = _read_state_header(
            state_stream
        )
        target_context, target_samples = _read_target_header(target_stream)
        if (context, sample_count) != (target_context, target_samples):
            raise ValueError("trace context or sample count does not match")

        state_header_size = 36 + len(visits) * 4
        state_record_size = (
            _STATE_PREFIX.size
            + _DRAFT_WIDTH * 4
            + _DRAFT_WIDTH * 4
            + len(visits) * embedding_width * 4
        )
        _validate_file_length(
            state_path,
            state_header_size + sample_count * state_record_size,
            "state trace",
        )
        _validate_file_length(
            target_path, 28 + sample_count * _TARGET_RECORD.size, "target trace"
        )

        finite_state_values = 0
        greedy_matches = 0
        for index in range(sample_count):
            state_prefix = _STATE_PREFIX.unpack(
                _read_exact(state_stream, _STATE_PREFIX.size, "state record")
            )
            position, current_token, next_token, draft_count, accepted_count = (
                state_prefix
            )
            if position != context + index:
                raise ValueError(f"state position mismatch at sample {index}")
            if current_token < 0 or next_token < 0:
                raise ValueError(f"negative token id in state record {index}")
            if draft_count > _DRAFT_WIDTH or accepted_count > draft_count:
                raise ValueError(f"invalid draft counts at sample {index}")

            proposals = struct.unpack(
                f"<{_DRAFT_WIDTH}i",
                _read_exact(state_stream, _DRAFT_WIDTH * 4, "draft proposals"),
            )
            if any(token < 0 for token in proposals[:draft_count]):
                raise ValueError(f"negative draft token id at sample {index}")
            confidences = struct.unpack(
                f"<{_DRAFT_WIDTH}f",
                _read_exact(state_stream, _DRAFT_WIDTH * 4, "draft confidences"),
            )
            if any(not math.isfinite(value) for value in confidences):
                raise ValueError(f"non-finite draft confidence at sample {index}")
            if accepted_count and proposals[0] != next_token:
                raise ValueError(f"accepted draft does not match next token at sample {index}")

            state_bytes = _read_exact(
                state_stream,
                len(visits) * embedding_width * 4,
                "loop state values",
            )
            state_values = struct.unpack(f"<{len(state_bytes) // 4}f", state_bytes)
            if any(not math.isfinite(value) for value in state_values):
                raise ValueError(f"non-finite loop state at sample {index}")
            finite_state_values += len(state_values)

            target_position, prediction, target_next = _TARGET_RECORD.unpack(
                _read_exact(target_stream, _TARGET_RECORD.size, "target record")
            )
            if target_position != position:
                raise ValueError(f"target position mismatch at sample {index}")
            if prediction < 0 or target_next < 0:
                raise ValueError(f"negative target token id at sample {index}")
            if target_next != next_token:
                raise ValueError(f"target next token mismatch at sample {index}")
            greedy_matches += prediction == target_next

    return TracePairSummary(
        context_length=context,
        sample_count=sample_count,
        pass_visits=visits,
        embedding_width=embedding_width,
        finite_state_values=finite_state_values,
        greedy_matches_input_next=greedy_matches,
    )


def main() -> int:
    """CLI境界で引数を検証し、整合性サマリーをJSON出力する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state_trace", type=Path)
    parser.add_argument("target_trace", type=Path)
    args = parser.parse_args()
    try:
        summary = validate_trace_pair(args.state_trace, args.target_trace)
    except (OSError, ValueError, struct.error) as error:
        print(f"trace validation failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(asdict(summary), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
