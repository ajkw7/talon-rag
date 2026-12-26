"""End-to-end tests for PyTorch and JAX ONNX export and parity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR / "pytorch"))
sys.path.insert(0, str(ML_DIR / "jax"))

from train_and_export import run as run_pytorch  # noqa: E402
from train_fusion import run as run_jax  # noqa: E402


def test_pytorch_export_and_parity(tmp_path: Path) -> None:
    stats = run_pytorch(tmp_path, out_dim=32, max_seq_len=32)
    assert (tmp_path / "vocab.json").is_file()
    assert (tmp_path / "bi_encoder.onnx").is_file()
    assert (tmp_path / "cross_encoder.onnx").is_file()
    assert stats["bi_encoder_max_diff"] < 1e-4
    assert stats["cross_encoder_max_diff"] < 1e-4


def test_jax_fusion_and_projection_parity(tmp_path: Path) -> None:
    config, max_diff = run_jax(tmp_path, in_dim=32, out_dim=16)
    assert (tmp_path / "fusion_config.json").is_file()
    assert (tmp_path / "projection.onnx").is_file()
    loaded = json.loads((tmp_path / "fusion_config.json").read_text(encoding="utf-8"))
    assert loaded["dense_weight"] > loaded["bm25_weight"]
    assert config["rrf_k"] == 60.0
    assert max_diff < 1e-5
