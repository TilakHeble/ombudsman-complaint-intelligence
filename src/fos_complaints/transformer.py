"""Transformer models on the leakage-safe complaint text (CPU-friendly MiniLM sentence encoders).

Two uses of the same pre-trained encoder:

* **Frozen embeddings + logistic regression.** Each decision is split into 256-token chunks, each chunk is
  mean-pooled, and the chunk vectors are averaged. The same embeddings power the similar-decision search (part 3).
* **Fine-tuning.** The encoder and a linear head are trained end to end on uphold / not upheld, with the input cut to
  a head-and-tail window (the opening of the complaint and the end of the facts, where the firm's response sits).

    PYTHONPATH=src python -m fos_complaints.transformer embed     --model models/all-MiniLM-L6-v2
    PYTHONPATH=src python -m fos_complaints.transformer finetune  --model models/all-MiniLM-L6-v2 --epochs 3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer

from . import modeling as M

torch.set_num_threads(max(1, torch.get_num_threads()))


# ----------------------------------------------------------------------------- tokenising
def head_tail_ids(tok, text: str, max_len: int = 256, head: int | None = None) -> list[int]:
    """[CLS] + first `head` tokens + last (max_len - 2 - head) tokens + [SEP]. head=None keeps the head only."""
    ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
    room = max_len - 2
    if len(ids) > room:
        ids = ids[:room] if head is None else ids[:head] + ids[-(room - head):]
    return [tok.cls_token_id] + ids + [tok.sep_token_id]


def chunk_ids(tok, text: str, max_len: int = 256, max_chunks: int = 8) -> list[list[int]]:
    ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
    room = max_len - 2
    chunks = [ids[i:i + room] for i in range(0, max(len(ids), 1), room)][:max_chunks]
    return [[tok.cls_token_id] + c + [tok.sep_token_id] for c in chunks]


def pad(batch: list[list[int]], pad_id: int):
    n = max(len(b) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, : len(b)] = torch.tensor(b)
        att[i, : len(b)] = 1
    return ids, att


def mean_pool(hidden, att):
    m = att.unsqueeze(-1).float()
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)


# ----------------------------------------------------------------------------- frozen embeddings
@torch.no_grad()
def embed_texts(texts, model_dir, max_len=256, batch_size=32, mode="chunks", head=128) -> np.ndarray:
    """L2-normalised document vectors. mode: 'chunks' (average of all chunks), 'head', 'head_tail'."""
    tok = AutoTokenizer.from_pretrained(model_dir)
    enc = AutoModel.from_pretrained(model_dir).eval()
    seqs, owner = [], []
    for i, t in enumerate(texts):
        if mode == "chunks":
            cs = chunk_ids(tok, t, max_len)
        else:
            cs = [head_tail_ids(tok, t, max_len, head if mode == "head_tail" else None)]
        seqs += cs
        owner += [i] * len(cs)
    order = np.argsort([len(s) for s in seqs])          # length bucketing: far less padding
    vecs = np.zeros((len(seqs), enc.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        ids, att = pad([seqs[j] for j in idx], tok.pad_token_id)
        vecs[idx] = mean_pool(enc(input_ids=ids, attention_mask=att).last_hidden_state, att).numpy()
        if b // batch_size % 50 == 0:
            print(f"  {b + len(idx):,}/{len(seqs):,} chunks, {time.time() - t0:.0f}s", flush=True)
    owner = np.array(owner)
    doc = np.zeros((len(texts), vecs.shape[1]), dtype=np.float32)
    np.add.at(doc, owner, vecs)
    doc /= np.bincount(owner, minlength=len(texts))[:, None]
    return doc / np.linalg.norm(doc, axis=1, keepdims=True)


# ----------------------------------------------------------------------------- fine-tuning
class Classifier(torch.nn.Module):
    def __init__(self, model_dir, dropout=0.1):
        super().__init__()
        self.enc = AutoModel.from_pretrained(model_dir)
        self.drop = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, ids, att):
        h = mean_pool(self.enc(input_ids=ids, attention_mask=att).last_hidden_state, att)
        return self.head(self.drop(h)).squeeze(-1)


@torch.no_grad()
def predict(model, seqs, pad_id, batch_size=64) -> np.ndarray:
    model.eval()
    order = np.argsort([len(s) for s in seqs])
    out = np.zeros(len(seqs), dtype=np.float32)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        ids, att = pad([seqs[j] for j in idx], pad_id)
        out[idx] = torch.sigmoid(model(ids, att)).numpy()
    return out


def finetune(model_dir, tr, va, te, epochs=3, lr=4e-5, head_lr=1e-3, batch_size=16, max_len=256, head=128,
             seed=0, out_name=None, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(model_dir)
    S = {k: [head_tail_ids(tok, t, max_len, head) for t in d.model_text] for k, d in
         (("train", tr), ("valid", va), ("test", te))}
    y = torch.tensor(tr.upheld.values, dtype=torch.float32)
    model = Classifier(model_dir)
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": lr},
                             {"params": model.head.parameters(), "lr": head_lr}], weight_decay=0.01)
    steps = epochs * int(np.ceil(len(tr) / batch_size))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / (0.06 * steps)) * max(0.0, (steps - s) / steps))
    loss_fn = torch.nn.BCEWithLogitsLoss()   # unweighted, so raw scores stay probabilities
    best, best_state, history = -1, None, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(tr))
        # bucket by length within shuffled blocks: faster, still random
        blocks = [perm[i:i + batch_size * 50] for i in range(0, len(perm), batch_size * 50)]
        batches = []
        for blk in blocks:
            blk = blk[np.argsort([len(S["train"][j]) for j in blk])]
            batches += [blk[i:i + batch_size] for i in range(0, len(blk), batch_size)]
        np.random.shuffle(batches)
        tot = 0.0
        for k, idx in enumerate(batches):
            ids, att = pad([S["train"][j] for j in idx], tok.pad_token_id)
            loss = loss_fn(model(ids, att), y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tot += loss.item()
            if k % 100 == 0:
                log(f"  epoch {ep + 1} batch {k}/{len(batches)} loss {tot / (k + 1):.4f} {time.time() - t0:.0f}s")
        pv = predict(model, S["valid"], tok.pad_token_id)
        auc = roc_auc_score(va.upheld, pv)
        history.append({"epoch": ep + 1, "train_loss": tot / len(batches), "valid_auc": auc,
                        "seconds": time.time() - t0})
        log(f"epoch {ep + 1}: valid AUC {auc:.4f}")
        if auc > best:
            best, best_state = auc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    preds = {k: predict(model, S[k], tok.pad_token_id) for k in S}
    if out_name:
        d = M.MODELS / out_name
        d.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), d / "classifier.pt")
        tok.save_pretrained(d)
        model.enc.config.save_pretrained(d)
        (d / "train_config.json").write_text(json.dumps(
            {"base": str(model_dir), "epochs": epochs, "lr": lr, "head_lr": head_lr, "batch_size": batch_size,
             "max_len": max_len, "head": head, "seed": seed, "history": history}, indent=1))
    return preds, history


# ----------------------------------------------------------------------------- CLI
def _add_preds(col, preds_by_split):
    p = pd.read_parquet(M.TABLES / "predictions.parquet")
    for s, v in preds_by_split.items():
        p.loc[p.split == s, col] = v
    p.to_parquet(M.TABLES / "predictions.parquet", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "finetune"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--head", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=256)
    a = ap.parse_args(argv)
    name = Path(a.model).name
    tr, va, te = M.load()
    if a.cmd == "embed":
        from .experiments import tune_lr
        res = []
        for mode in ("head", "head_tail", "chunks"):
            E = {s: embed_texts(d.model_text, a.model, a.max_len, mode=mode, head=a.head)
                 for s, d in (("train", tr), ("valid", va), ("test", te))}
            m, c = tune_lr(E["train"], tr.upheld, E["valid"], va.upheld, grid=(0.1, 0.3, 1, 3, 10, 30))
            col = f"emb_{name}_{mode}"
            _add_preds(col, {s: m.predict_proba(E[s])[:, 1] for s in E})
            res.append({"mode": mode, "C": c, "valid_auc": roc_auc_score(va.upheld, m.predict_proba(E["valid"])[:, 1])})
            print(res[-1], flush=True)
            if mode == "chunks":
                np.save(M.MODELS / f"embeddings_{name}.npy",
                        np.vstack([E["train"], E["valid"], E["test"]]).astype(np.float16))
                pd.concat([tr.drn, va.drn, te.drn]).to_frame().to_parquet(M.MODELS / f"embeddings_{name}_drn.parquet")
        pd.DataFrame(res).to_csv(M.TABLES / f"embedding_modes_{name}.csv", index=False)
    else:
        preds, hist = finetune(a.model, tr, va, te, epochs=a.epochs, lr=a.lr, head=a.head, max_len=a.max_len,
                               out_name=f"ft_{name}")
        _add_preds(f"ft_{name}", preds)
        pd.DataFrame(hist).to_csv(M.TABLES / f"finetune_history_{name}.csv", index=False)


if __name__ == "__main__":
    main()
