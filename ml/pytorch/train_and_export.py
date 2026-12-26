"""Train compact PyTorch bi-encoder & cross-encoder models and export verified ONNX files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from model import BiEncoder, CrossEncoder, Vocab

TRAINING_PAIRS: list[tuple[str, str]] = [
    ("model context protocol server", "mcp json rpc server and client over stdio and http"),
    ("hybrid retrieval bm25 vector", "tantivy bm25 lexical search combined with pgvector hnsw"),
    ("onnx runtime inference rust", "ort session runs bi encoder and cross encoder models"),
    ("jax fusion calibration optax", "differentiable listnet loss optimizes hybrid fusion weights"),
    ("pytorch contrastive embedding", "infonce loss trains dense bi encoder representations"),
    ("reciprocal rank fusion rrf", "merges ranked lexical and dense candidate lists"),
]

NEGATIVE_PASSAGES: list[str] = [
    "baking sourdough bread with high hydration flour",
    "gardening tomatoes in raised beds during spring",
    "acoustic guitar tuning standard notes and chords",
    "astronomy telescope alignment for lunar craters",
]


def _encode_batch(
    vocab: Vocab, texts: list[str]
) -> tuple[torch.Tensor, torch.Tensor]:
    ids_list, mask_list = [], []
    for text in texts:
        ids, mask = vocab.encode(text)
        ids_list.append(ids)
        mask_list.append(mask)
    return (
        torch.tensor(ids_list, dtype=torch.long),
        torch.tensor(mask_list, dtype=torch.long),
    )


def _encode_pair_batch(
    vocab: Vocab, pairs: list[tuple[str, str]]
) -> tuple[torch.Tensor, torch.Tensor]:
    ids_list, mask_list = [], []
    for q, p in pairs:
        ids, mask = vocab.encode_pair(q, p)
        ids_list.append(ids)
        mask_list.append(mask)
    return (
        torch.tensor(ids_list, dtype=torch.long),
        torch.tensor(mask_list, dtype=torch.long),
    )


def train_bi_encoder(vocab: Vocab, out_dim: int, epochs: int = 80) -> BiEncoder:
    torch.manual_seed(7)
    model = BiEncoder(len(vocab), hidden_dim=out_dim, out_dim=out_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    q_ids, q_mask = _encode_batch(vocab, [q for q, _ in TRAINING_PAIRS])
    p_ids, p_mask = _encode_batch(vocab, [p for _, p in TRAINING_PAIRS])
    labels = torch.arange(len(TRAINING_PAIRS), dtype=torch.long)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        q_emb = model(q_ids, q_mask)
        p_emb = model(p_ids, p_mask)
        logits = (q_emb @ p_emb.T) * 10.0
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

    model.eval()
    return model


def train_cross_encoder(vocab: Vocab, epochs: int = 80) -> CrossEncoder:
    torch.manual_seed(13)
    model = CrossEncoder(len(vocab), hidden_dim=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    pairs: list[tuple[str, str]] = []
    targets: list[float] = []
    for i, (q, pos) in enumerate(TRAINING_PAIRS):
        pairs.append((q, pos))
        targets.append(1.0)
        neg = NEGATIVE_PASSAGES[i % len(NEGATIVE_PASSAGES)]
        pairs.append((q, neg))
        targets.append(0.0)

    ids, mask = _encode_pair_batch(vocab, pairs)
    y = torch.tensor(targets, dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(ids, mask)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        optimizer.step()

    model.eval()
    return model


def export_and_verify(
    model: torch.nn.Module,
    sample_ids: torch.Tensor,
    sample_mask: torch.Tensor,
    out_path: Path,
    output_name: str,
) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (sample_ids, sample_mask),
        str(out_path),
        input_names=["input_ids", "attention_mask"],
        output_names=[output_name],
        dynamic_axes={
            "input_ids": {0: "batch"},
            "attention_mask": {0: "batch"},
            output_name: {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    with torch.no_grad():
        expected = model(sample_ids, sample_mask).numpy()

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    actual = session.run(
        [output_name],
        {
            "input_ids": sample_ids.numpy().astype(np.int64),
            "attention_mask": sample_mask.numpy().astype(np.int64),
        },
    )[0]
    max_diff = float(np.max(np.abs(expected - actual)))
    if max_diff >= 1e-4:
        raise RuntimeError(f"ONNX parity check failed for {out_path.name}: max_diff={max_diff}")
    return max_diff


def run(out_dir: Path, out_dim: int = 32, max_seq_len: int = 32) -> dict[str, float]:
    corpus = [t for pair in TRAINING_PAIRS for t in pair] + NEGATIVE_PASSAGES
    vocab = Vocab.from_texts(corpus, max_seq_len=max_seq_len)
    vocab.save(out_dir / "vocab.json")

    bi_encoder = train_bi_encoder(vocab, out_dim=out_dim)
    cross_encoder = train_cross_encoder(vocab)

    bi_ids, bi_mask = _encode_batch(vocab, ["hybrid retrieval pgvector", "sourdough bread"])
    ce_ids, ce_mask = _encode_pair_batch(
        vocab,
        [
            ("hybrid retrieval", "tantivy bm25 lexical search combined with pgvector hnsw"),
            ("hybrid retrieval", "baking sourdough bread with high hydration flour"),
        ],
    )

    bi_diff = export_and_verify(
        bi_encoder, bi_ids, bi_mask, out_dir / "bi_encoder.onnx", "embeddings"
    )
    ce_diff = export_and_verify(
        cross_encoder, ce_ids, ce_mask, out_dir / "cross_encoder.onnx", "logits"
    )
    return {"bi_encoder_max_diff": bi_diff, "cross_encoder_max_diff": ce_diff}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export PyTorch ONNX models.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=32)
    args = parser.parse_args()
    stats = run(args.out_dir, out_dim=args.dim, max_seq_len=args.max_seq_len)
    print(f"Exported PyTorch ONNX models to {args.out_dir}: {stats}")


if __name__ == "__main__":
    main()
