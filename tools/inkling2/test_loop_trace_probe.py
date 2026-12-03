"""Inkling 2 ループ状態トレース検査器の契約テスト。"""

from __future__ import annotations

import math
import struct
import tempfile
import unittest
from pathlib import Path

from loop_trace_probe import validate_trace_pair


def _write_trace_pair(directory: Path, target_position: int, state_value: float) -> tuple[Path, Path]:
    """1サンプルの有効形式を合成し、指定した不整合を注入する。"""
    state_path = directory / "state.bin"
    target_path = directory / "target.bin"

    with state_path.open("wb") as output:
        output.write(struct.pack("<8sIIIQQi", b"GUFOLP1\0", 1, 1, 2, 100, 1, 17))
        output.write(struct.pack("<QiiII7i7f2f", 100, 3, 4, 1, 1, 4, 0, 0, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0, 0, state_value, -state_value))

    with target_path.open("wb") as output:
        output.write(struct.pack("<8sIQQ", b"GUFOTG1\0", 1, 100, 1))
        output.write(struct.pack("<Qii", target_position, 4, 4))

    return state_path, target_path


class LoopTraceProbeTests(unittest.TestCase):
    """形式とペアリングの不変条件を検証する。"""

    def test_accepts_aligned_finite_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state_path, target_path = _write_trace_pair(Path(temporary), 100, 0.25)
            result = validate_trace_pair(state_path, target_path)
            self.assertEqual(result.sample_count, 1)
            self.assertEqual(result.pass_visits, (17,))
            self.assertEqual(result.finite_state_values, 2)

    def test_rejects_misaligned_positions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state_path, target_path = _write_trace_pair(Path(temporary), 101, 0.25)
            with self.assertRaisesRegex(ValueError, "position"):
                validate_trace_pair(state_path, target_path)

    def test_rejects_non_finite_state_values(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state_path, target_path = _write_trace_pair(
                Path(temporary), 100, math.nan
            )
            with self.assertRaisesRegex(ValueError, "finite"):
                validate_trace_pair(state_path, target_path)

    def test_rejects_negative_target_token_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state_path, target_path = _write_trace_pair(Path(temporary), 100, 0.25)
            with target_path.open("r+b") as output:
                output.seek(28)
                output.write(struct.pack("<Qii", 100, -1, 4))
            with self.assertRaisesRegex(ValueError, "negative target token id"):
                validate_trace_pair(state_path, target_path)

    def test_rejects_truncated_trace(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state_path, target_path = _write_trace_pair(Path(temporary), 100, 0.25)
            state_path.write_bytes(state_path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "length"):
                validate_trace_pair(state_path, target_path)


if __name__ == "__main__":
    unittest.main()
