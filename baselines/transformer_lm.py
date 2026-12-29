#!/usr/bin/env python3
"""
Matched-budget modern GPT-style Dense Transformer baseline (PyTorch CPU).
Architecture: RoPE + RMSNorm + SwiGLU + Weight-Tied Embedding/LM Head + Causal SDPA.

Sizes (matched parameter-byte budgets for fair comparison vs weightless models):
  - tx_tiny  : ~100K params (~400KB FP32 / 200KB BF16)
  - tx_small : ~500K params (~2.0MB FP32 / 1.0MB BF16)
  - tx_med   : ~2.0M params (~8.0MB FP32 / 4.0MB BF16)

All evaluations pass strictly through benchmarks/evaluate.py validation checks
(no NaN/Inf, strictly p > 0, |sum - 1| < 1e-5, causality canary test!).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from benchmarks.evaluate import load_benchmark, score_predictions_streaming, verify_causality_canary


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope(dim: int, max_seq_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, freqs)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0)
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class CausalSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.attn = CausalSelfAttn(d_model, n_heads, dropout)
        self.n2 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.n1(x), cos, sin))
        x = x + self.drop(self.ff(self.n2(x)))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int,
                 d_ff: int, max_seq_len: int = 256, dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.emb = nn.Embedding(vocab_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight  # weight tying

        cos, sin = precompute_rope(d_model // n_heads, max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.drop(self.emb(idx))
        cos, sin = self.rope_cos, self.rope_sin
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.lm_head(self.norm(x))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def get_size_config(size_name: str, vocab_size: int) -> Dict:
    # Choose balanced GPT configs matching ~100K, ~500K, ~2M total params
    if size_name == "tx_tiny":
        if vocab_size > 1000:
            return dict(d_model=32, n_layers=2, n_heads=2, d_ff=80)  # ~100K with V=2048 emb!
        return dict(d_model=48, n_layers=4, n_heads=4, d_ff=112)     # ~115K with V<=256
    if size_name == "tx_small":
        if vocab_size > 1000:
            return dict(d_model=112, n_layers=3, n_heads=4, d_ff=288)  # ~650K with V=2048
        return dict(d_model=96, n_layers=4, n_heads=4, d_ff=256)       # ~475K with V<=256
    if size_name == "tx_small_2l":
        if vocab_size > 1000:
            return dict(d_model=128, n_layers=2, n_heads=4, d_ff=320)  # ~630K with V=2048
        return dict(d_model=128, n_layers=2, n_heads=4, d_ff=352)      # ~420K with V<=256
    if size_name == "tx_med":
        if vocab_size > 1000:
            return dict(d_model=192, n_layers=4, n_heads=6, d_ff=512)  # ~2.2M with V=2048
        return dict(d_model=160, n_layers=6, n_heads=4, d_ff=432)      # ~1.9M with V<=256
    raise ValueError(f"Unknown size: {size_name}")


def split_sequences(tokens: np.ndarray, eos_id: int) -> List[np.ndarray]:
    cuts = np.where(tokens == eos_id)[0]
    seqs = []
    start = 0
    for c in cuts:
        seqs.append(tokens[start : int(c) + 1])
        start = int(c) + 1
    if start < len(tokens):
        seqs.append(tokens[start:])
    return seqs


@torch.no_grad()
def eval_stream(model: TinyGPT, bench: Dict, ctx_len: int, batch_size: int = 32, max_eval_tokens: int = 0) -> Dict:
    model.eval()
    tokens = bench["tokens"]
    if max_eval_tokens > 0 and len(tokens) > max_eval_tokens:
        tokens = tokens[:max_eval_tokens]
    mask = bench["mask"][: len(tokens)] if bench["mask"] is not None else None
    subtask = bench["subtask"][: len(tokens)] if bench["subtask"] is not None else None
    V = bench["vocab_size"]
    reset_eos = bench["reset_on_eos"]
    eos_id = bench["eos_id"]

    t_eval_start = time.perf_counter()

    def predict_gen():
        if reset_eos and eos_id is not None:
            # Evaluate sequence-by-sequence using batched forward passes (zero cross-seq leakage!)
            seqs = split_sequences(tokens, int(eos_id))
            # Store per-sequence predicted probability arrays aligned by sequence index
            pred_by_seq: List[Optional[np.ndarray]] = [None] * len(seqs)
            # Separate short (<= max_seq_len) vs long (> max_seq_len)
            short_indices = []
            long_indices = []
            for si, seq in enumerate(seqs):
                if len(seq) == 0:
                    continue
                if len(seq) - 1 <= model.max_seq_len:
                    short_indices.append(si)
                else:
                    long_indices.append(si)

            # Batch short sequences sorted by length for minimal padding
            # Feed [EOS, s_0, ..., s_{L-2}] so RoPE positions match training identically!
            short_indices.sort(key=lambda si: len(seqs[si]))
            for b0 in range(0, len(short_indices), batch_size):
                grp = short_indices[b0 : b0 + batch_size]
                max_inp = max(len(seqs[si]) for si in grp)
                inp = torch.full((len(grp), max_inp), int(eos_id), dtype=torch.long)
                for row, si in enumerate(grp):
                    s = seqs[si]
                    inp[row, 0] = int(eos_id)
                    if len(s) > 1:
                        inp[row, 1 : len(s)] = torch.from_numpy(s[:-1].astype(np.int64))
                lg = model(inp)
                pr = F.softmax(lg.double(), dim=-1).clamp(min=1e-15)
                pr = pr / pr.sum(dim=-1, keepdim=True)
                pr_np = pr.numpy()
                for row, si in enumerate(grp):
                    L = len(seqs[si])
                    if si == 0:
                        # Token 0 of stream is not scored; yield positions [1..L-1]
                        pred_by_seq[si] = pr_np[row, 1:L] if L > 1 else np.empty((0, V))
                    else:
                        # Yield positions [0..L-1] (0 predicts s[0] from [EOS])
                        pred_by_seq[si] = pr_np[row, :L]

            # Handle any long sequences with causal sliding window
            for si in long_indices:
                s = seqs[si]
                # Prepend EOS as BOS
                full_inp = np.empty(len(s), dtype=np.int64)
                full_inp[0] = int(eos_id)
                if len(s) > 1:
                    full_inp[1:] = s[:-1].astype(np.int64)
                inp = torch.from_numpy(full_inp).unsqueeze(0)
                win_len = inp.size(1)
                first_end = min(model.max_seq_len, win_len)
                lg_f = model(inp[:, :first_end])[0]
                pr_f = F.softmax(lg_f.double(), dim=-1).clamp(min=1e-15)
                pr_f = pr_f / pr_f.sum(dim=-1, keepdim=True)
                parts = [pr_f.numpy()]
                if first_end < win_len:
                    w_list = [inp[0, max(0, p + 1 - model.max_seq_len) : p + 1] for p in range(first_end, win_len)]
                    for w0 in range(0, len(w_list), batch_size):
                        wb = torch.stack(w_list[w0 : w0 + batch_size], dim=0)
                        lg_w = model(wb)[:, -1, :]
                        pr_w = F.softmax(lg_w.double(), dim=-1).clamp(min=1e-15)
                        pr_w = pr_w / pr_w.sum(dim=-1, keepdim=True)
                        parts.append(pr_w.numpy())
                arr = np.concatenate(parts, axis=0)
                pred_by_seq[si] = arr[1:] if si == 0 else arr

            # Yield in exact monotonic global position order
            pos = 1
            for si, seq in enumerate(seqs):
                if len(seq) == 0:
                    continue
                arr = pred_by_seq[si]
                if arr is not None and arr.shape[0] > 0:
                    yield (pos, arr)
                    pos += arr.shape[0]
        else:
            # Continuous stream: use strided sliding window with overlap = ctx_len // 2
            stride = max(1, ctx_len // 2)
            n = len(tokens)
            t_arr = torch.from_numpy(tokens.astype(np.int64))
            # First chunk: predict positions [1 .. min(ctx_len, n-1)]
            end = min(ctx_len + 1, n)
            inp = t_arr[0 : end - 1].unsqueeze(0)
            lg = model(inp)[0]
            pr = F.softmax(lg.double(), dim=-1).clamp(min=1e-15)
            pr = pr / pr.sum(dim=-1, keepdim=True)
            yield (1, pr.numpy())
            covered = end  # next target index to predict is `covered`

            # Remaining chunks: each window ends at cur_end, predict last `stride` targets
            starts = []
            while covered < n:
                target_end = min(covered + stride, n)
                win_start = max(0, target_end - 1 - ctx_len)
                starts.append((covered, win_start, target_end))
                covered = target_end

            # Batch windows of identical length (all except possibly the last)
            i = 0
            while i < len(starts):
                c0, w0, e0 = starts[i]
                wlen = (e0 - 1) - w0
                j = i + 1
                while j < len(starts) and j - i < batch_size:
                    cj, wj, ej = starts[j]
                    if (ej - 1) - wj != wlen or (ej - cj) != (e0 - c0):
                        break
                    j += 1
                b_inp = torch.stack([t_arr[starts[k][1] : starts[k][2] - 1] for k in range(i, j)], dim=0)
                b_lg = model(b_inp)
                for off, k in enumerate(range(i, j)):
                    ck, wk, ek = starts[k]
                    n_pred = ek - ck
                    lg_k = b_lg[off, -n_pred:, :]
                    pr_k = F.softmax(lg_k.double(), dim=-1).clamp(min=1e-15)
                    pr_k = pr_k / pr_k.sum(dim=-1, keepdim=True)
                    yield (ck, pr_k.numpy())
                i = j

    stats = score_predictions_streaming(
        tokens, V, predict_gen(),
        mask=mask, subtask=subtask,
        bytes_per_token=bench["bytes_per_token"],
        subtask_names=bench["meta"].get("subtasks"),
    )
    stats["eval_time_s"] = round(time.perf_counter() - t_eval_start, 4)
    stats["tok_per_s"] = round(stats["num_tokens"] / max(stats["eval_time_s"], 1e-9), 1)
    return stats


def train_and_eval(args) -> Dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)

    tr_b = load_benchmark(args.bench, "train")
    va_b = load_benchmark(args.bench, "val")
    V = tr_b["vocab_size"]
    cfg = get_size_config(args.size, V)
    max_seq = max(args.ctx_len, 160 if tr_b["reset_on_eos"] else args.ctx_len)
    model = TinyGPT(V, cfg["d_model"], cfg["n_layers"], cfg["n_heads"], cfg["d_ff"],
                    max_seq_len=max_seq, dropout=args.dropout)
    n_params = model.num_params()

    # Causality canary check (anti-cheat!)
    def _canary_fn(seq_arr: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            x = torch.from_numpy(seq_arr.astype(np.int64)).unsqueeze(0)
            lg = model(x)[0]
            return F.softmax(lg.double(), dim=-1).numpy()

    verify_causality_canary(_canary_fn, V, length=32, probe_pos=16)

    # Optimizer & LR schedule
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": args.wd},
        {"params": nodecay, "weight_decay": 0.0},
    ], lr=args.lr, betas=(0.9, 0.95))

    tr_tok = torch.from_numpy(tr_b["tokens"].astype(np.int64))
    reset_eos = tr_b["reset_on_eos"]
    eos_id = tr_b["eos_id"]

    # Prepare training sequence bank if reset_on_eos
    tr_seqs = None
    if reset_eos and eos_id is not None:
        tr_seqs = [torch.from_numpy(s.astype(np.int64)) for s in split_sequences(tr_b["tokens"], int(eos_id)) if len(s) >= 2]

    def sample_batch(rng_py: np.random.Generator):
        if tr_seqs is not None:
            idxs = rng_py.integers(0, len(tr_seqs), size=args.batch_size)
            batch = [tr_seqs[int(i)] for i in idxs]
            max_l = min(max(len(s) for s in batch), args.ctx_len)
            x = torch.full((args.batch_size, max_l), int(eos_id), dtype=torch.long)
            y = torch.full((args.batch_size, max_l), -100, dtype=torch.long)
            for bi, s in enumerate(batch):
                sl = min(len(s), max_l)
                # Prepend EOS as BOS so EOS -> s[0] matches eval_stream identically!
                x[bi, 0] = int(eos_id)
                if sl > 1:
                    x[bi, 1:sl] = s[: sl - 1]
                y[bi, :sl] = s[:sl]
            return x, y
        else:
            starts = rng_py.integers(0, len(tr_tok) - args.ctx_len - 1, size=args.batch_size)
            x = torch.stack([tr_tok[int(s) : int(s) + args.ctx_len] for s in starts])
            y = torch.stack([tr_tok[int(s) + 1 : int(s) + args.ctx_len + 1] for s in starts])
            return x, y

    rng_py = np.random.default_rng(args.seed + 7)
    t_train = time.perf_counter()
    warmup = max(1, int(0.05 * args.steps))
    best_score = float("inf")
    best_state = None
    best_step = args.steps
    val_curve = []
    model.train()
    last_loss = 0.0
    for step in range(1, args.steps + 1):
        # Cosine LR
        if step <= warmup:
            lr = args.lr * step / warmup
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        x, y = sample_batch(rng_py)
        opt.zero_grad(set_to_none=True)
        lg = model(x)
        loss = F.cross_entropy(lg.view(-1, V), y.view(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        if args.log_every and (step % args.log_every == 0 or step == args.steps):
            dt = time.perf_counter() - t_train
            print(f"  [{args.bench}/{args.size}] step {step:4d}/{args.steps} loss={last_loss:.4f} (bpt={last_loss/math.log(2):.3f}) lr={lr:.2e} t={dt:.1f}s", flush=True)

        if args.eval_val_every > 0 and (step % args.eval_val_every == 0 or step == args.steps):
            va_lim = args.val_eval_tokens if va_b["meta"]["family"] != "comp_ood" else 0
            vst = eval_stream(model, va_b, ctx_len=args.ctx_len, batch_size=32, max_eval_tokens=va_lim)
            score_key = "scored_bpt" if (args.select_metric == "scored_bpt" and "scored_bpt" in vst) else "bpt"
            sc_val = float(vst[score_key])
            val_curve.append({"step": step, score_key: sc_val, "bpt": vst["bpt"],
                              "top1": vst.get("scored_top1", vst["top1"])})
            dt = time.perf_counter() - t_train
            print(f"    -> val@{step}: {score_key}={sc_val:.4f} bpt={vst['bpt']:.4f} t1={vst.get('scored_top1', vst['top1']):.4f} (t={dt:.1f}s)", flush=True)
            if args.select_best and sc_val < best_score:
                best_score = sc_val
                best_step = step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.train()
            if args.stop_below > 0.0 and sc_val < args.stop_below:
                print(f"    -> Early stop: {score_key}={sc_val:.4f} < {args.stop_below}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"  [restore] best val@{best_step} ({args.select_metric}={best_score:.4f})", flush=True)

    train_s = time.perf_counter() - t_train

    result = {
        "model": args.size,
        "arch": cfg,
        "params": n_params,
        "state_bytes_fp32": n_params * 4,
        "state_bytes_bf16": n_params * 2,
        "steps": args.steps,
        "best_step": best_step if best_state is not None else args.steps,
        "ctx_len": args.ctx_len,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "dropout": args.dropout,
        "wd": args.wd,
        "train_time_s": round(train_s, 3),
        "final_train_bpt": round(last_loss / math.log(2), 5),
        "val_curve": val_curve,
        "splits": {},
    }

    for sp in args.eval_splits.split(","):
        sp = sp.strip()
        if sp not in tr_b["meta"]["splits"]:
            continue
        b = load_benchmark(args.bench, sp)
        ev_limit = args.max_eval_tokens if b["meta"]["family"] != "comp_ood" else 0
        # Use larger eval window if OOD sequences exceed ctx_len
        eval_ctx = args.ctx_len
        stats = eval_stream(model, b, ctx_len=eval_ctx, batch_size=32, max_eval_tokens=ev_limit)
        result["splits"][sp] = stats
        sc = f" scored_bpt={stats['scored_bpt']:.4f} scored_top1={stats['scored_top1']:.4f}" if "scored_bpt" in stats else ""
        print(f"  [eval {args.bench}/{args.size}/{sp}] bpt={stats['bpt']:.4f} ppl={stats['ppl']:.2f} top1={stats['top1']:.4f}{sc} ({stats['tok_per_s']:.0f} tok/s)", flush=True)

    if args.save_json:
        p = Path(args.save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--size", default="tx_tiny", choices=["tx_tiny", "tx_small", "tx_small_2l", "tx_med"])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--ctx-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-splits", default="val,test_id,test_ood")
    ap.add_argument("--max-eval-tokens", type=int, default=102400)
    ap.add_argument("--eval-val-every", type=int, default=0)
    ap.add_argument("--val-eval-tokens", type=int, default=32768)
    ap.add_argument("--select-best", action="store_true")
    ap.add_argument("--select-metric", default="bpt", choices=["bpt", "scored_bpt"])
    ap.add_argument("--stop-below", type=float, default=0.0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-json", default="")
    args = ap.parse_args()
    train_and_eval(args)


if __name__ == "__main__":
    main()
