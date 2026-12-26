"""Optimize hybrid fusion weights and a Matryoshka projection in JAX with Optax."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import optax
from onnx import TensorProto, helper, numpy_helper

import jax


def _build_synthetic_ranking_data(
    num_queries: int = 32,
    num_candidates: int = 6,
    in_dim: int = 32,
    seed: int = 42,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    rng = np.random.default_rng(seed)
    bm25_scores = rng.uniform(0.0, 1.0, size=(num_queries, num_candidates)).astype(np.float32)
    dense_scores = rng.uniform(0.0, 1.0, size=(num_queries, num_candidates)).astype(np.float32)
    # True relevance favors a weighted blend of dense (0.65) and BM25 (0.35).
    signal = 0.35 * bm25_scores + 0.65 * dense_scores
    targets = jax.nn.softmax(jnp.asarray(signal * 5.0), axis=-1)

    query_vecs = rng.normal(size=(num_queries, in_dim)).astype(np.float32)
    doc_vecs = rng.normal(size=(num_queries, num_candidates, in_dim)).astype(np.float32)
    # Align top candidate embedding with the query direction for learnable projection signal.
    best_idx = np.argmax(signal, axis=-1)
    for i, idx in enumerate(best_idx):
        doc_vecs[i, idx] = query_vecs[i] + 0.1 * doc_vecs[i, idx]

    return (
        jnp.asarray(bm25_scores),
        jnp.asarray(dense_scores),
        targets,
        jnp.asarray(query_vecs),
        jnp.asarray(doc_vecs),
    )


def _listnet_loss(logits: jnp.ndarray, target_probs: jnp.ndarray) -> jnp.ndarray:
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.sum(target_probs * log_probs, axis=-1)


def train_fusion_and_projection(
    in_dim: int = 32,
    out_dim: int = 16,
    steps: int = 200,
) -> tuple[dict[str, float], np.ndarray]:
    bm25, dense, targets, q_vecs, d_vecs = _build_synthetic_ranking_data(in_dim=in_dim)

    key = jax.random.PRNGKey(0)
    init_proj = jax.random.normal(key, (in_dim, out_dim)) * (1.0 / np.sqrt(in_dim))
    params = {
        "bm25_weight": jnp.array(0.5, dtype=jnp.float32),
        "dense_weight": jnp.array(0.5, dtype=jnp.float32),
        "bias": jnp.array(0.0, dtype=jnp.float32),
        "proj": init_proj,
    }

    def single_query_loss(
        p: dict[str, jnp.ndarray],
        b: jnp.ndarray,
        d: jnp.ndarray,
        t: jnp.ndarray,
        q: jnp.ndarray,
        docs: jnp.ndarray,
    ) -> jnp.ndarray:
        fusion_logits = p["bm25_weight"] * b + p["dense_weight"] * d + p["bias"]
        q_p = q @ p["proj"]
        d_p = docs @ p["proj"]
        q_norm = q_p / (jnp.linalg.norm(q_p) + 1e-6)
        d_norm = d_p / (jnp.linalg.norm(d_p, axis=-1, keepdims=True) + 1e-6)
        proj_logits = jnp.dot(d_norm, q_norm) * 4.0
        return _listnet_loss(fusion_logits, t) + 0.25 * _listnet_loss(proj_logits, t)

    batched_loss_fn = jax.vmap(single_query_loss, in_axes=(None, 0, 0, 0, 0, 0))

    def loss_fn(p: dict[str, jnp.ndarray]) -> jnp.ndarray:
        return jnp.mean(batched_loss_fn(p, bm25, dense, targets, q_vecs, d_vecs))

    optimizer = optax.adam(learning_rate=0.05)
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(
        p: dict[str, jnp.ndarray], state: optax.OptState
    ) -> tuple[dict[str, jnp.ndarray], optax.OptState, jnp.ndarray]:
        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, next_state = optimizer.update(grads, state, p)
        next_params = optax.apply_updates(p, updates)
        return next_params, next_state, loss

    for _ in range(steps):
        params, opt_state, _ = train_step(params, opt_state)

    fusion_config = {
        "bm25_weight": float(params["bm25_weight"]),
        "dense_weight": float(params["dense_weight"]),
        "bias": float(params["bias"]),
        "temperature": 1.0,
        "rrf_k": 60.0,
    }
    return fusion_config, np.asarray(params["proj"], dtype=np.float32)


def export_projection_onnx(proj: np.ndarray, out_path: Path) -> float:
    in_dim, out_dim = proj.shape
    out_path.parent.mkdir(parents=True, exist_ok=True)

    weight_init = numpy_helper.from_array(proj, name="projection_weight")
    input_info = helper.make_tensor_value_info(
        "input_embeddings", TensorProto.FLOAT, ["batch", in_dim]
    )
    output_info = helper.make_tensor_value_info(
        "projected_embeddings", TensorProto.FLOAT, ["batch", out_dim]
    )
    node = helper.make_node(
        "MatMul",
        inputs=["input_embeddings", "projection_weight"],
        outputs=["projected_embeddings"],
    )
    graph = helper.make_graph(
        [node], "jax_matryoshka_projection", [input_info], [output_info], [weight_init]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))

    rng = np.random.default_rng(123)
    sample = rng.normal(size=(4, in_dim)).astype(np.float32)
    expected = sample @ proj

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    actual = session.run(["projected_embeddings"], {"input_embeddings": sample})[0]
    max_diff = float(np.max(np.abs(expected - actual)))
    if max_diff >= 1e-5:
        raise RuntimeError(f"JAX->ONNX parity failed: max_diff={max_diff}")
    return max_diff


def run(out_dir: Path, in_dim: int = 32, out_dim: int = 16) -> tuple[dict[str, float], float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fusion_config, proj = train_fusion_and_projection(in_dim=in_dim, out_dim=out_dim)
    (out_dir / "fusion_config.json").write_text(
        json.dumps(fusion_config, indent=2), encoding="utf-8"
    )
    max_diff = export_projection_onnx(proj, out_dir / "projection.onnx")
    return fusion_config, max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Train JAX fusion weights and ONNX projection.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--in-dim", type=int, default=32)
    parser.add_argument("--out-dim", type=int, default=16)
    args = parser.parse_args()
    config, max_diff = run(args.out_dir, in_dim=args.in_dim, out_dim=args.out_dim)
    print(f"Exported JAX artifacts to {args.out_dir}: config={config}, max_diff={max_diff}")


if __name__ == "__main__":
    main()
