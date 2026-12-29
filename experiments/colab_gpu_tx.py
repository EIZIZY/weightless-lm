#!/usr/bin/env python3
"""
Honest, converged RoPE+RMSNorm+SwiGLU Dense Transformer scaling suite on Colab Tesla T4 GPU.
Uses native FP16 AMP (Tensor Cores on T4 CC 7.5), AdamW, cosine LR, best-val checkpoint restore.
Measures: val/ID/OOD BPB & PPL, adjusted compression rate (model_bytes + corpus_bits/8),
VRAM peak MB, wall-clock train seconds, inference tok/s, and exact tokens/epochs seen.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "colab_wt103"
META = json.loads((DATA / "meta.json").read_text())

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight

def precompute_rope(dim: int, max_seq_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, freqs)
    return torch.cos(freqs), torch.sin(freqs)

def apply_rope(x, cos, sin):
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0).type_as(x)
    s = sin[:T].unsqueeze(0).unsqueeze(0).type_as(x)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)

class Attn(nn.Module):
    def __init__(self, d, nh, dr):
        super().__init__()
        self.nh = nh; self.hd = d // nh; self.dr = dr
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
    def forward(self, x, cos, sin):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = apply_rope(qkv[0], cos, sin), apply_rope(qkv[1], cos, sin), qkv[2]
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dr if self.training else 0.0, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))

class SwiGLU(nn.Module):
    def __init__(self, d, dff, dr):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * dff, bias=False)
        self.w3 = nn.Linear(dff, d, bias=False)
        self.drop = nn.Dropout(dr)
    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))

class Block(nn.Module):
    def __init__(self, d, nh, dff, dr):
        super().__init__()
        self.n1 = RMSNorm(d); self.attn = Attn(d, nh, dr)
        self.n2 = RMSNorm(d); self.ff = SwiGLU(d, dff, dr)
        self.drop = nn.Dropout(dr)
    def forward(self, x, cos, sin):
        x = x + self.drop(self.attn(self.n1(x), cos, sin))
        x = x + self.drop(self.ff(self.n2(x)))
        return x

class GPT(nn.Module):
    def __init__(self, V, d, nl, nh, dff, max_len=256, dr=0.1):
        super().__init__()
        self.V = V; self.max_len = max_len
        self.emb = nn.Embedding(V, d)
        self.drop = nn.Dropout(dr)
        self.blocks = nn.ModuleList([Block(d, nh, dff, dr) for _ in range(nl)])
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, V, bias=False)
        self.lm_head.weight = self.emb.weight
        cos, sin = precompute_rope(d // nh, max_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(lambda m: nn.init.normal_(m.weight, 0.0, 0.02) if isinstance(m, (nn.Linear, nn.Embedding)) else None)
    def forward(self, idx):
        x = self.drop(self.emb(idx))
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        return self.lm_head(self.norm(x))
    def nparams(self):
        return sum(p.numel() for p in self.parameters())

ARCHS = {
    "tx_0.5m_byte": dict(d=96,  nl=4, nh=4, dff=256,  dr=0.05),
    "tx_2m_byte":   dict(d=160, nl=6, nh=4, dff=432,  dr=0.05),
    "tx_10m_byte":  dict(d=320, nl=8, nh=8, dff=896,  dr=0.10),
    "tx_2m_bpe":    dict(d=192, nl=4, nh=6, dff=512,  dr=0.10),
    "tx_12m_bpe":   dict(d=384, nl=6, nh=6, dff=1024, dr=0.10),
    "tx_30m_bpe":   dict(d=512, nl=8, nh=8, dff=1408, dr=0.10),
    "tx_65m_bpe":   dict(d=640, nl=12, nh=10, dff=1728, dr=0.10),
    "tx_2m_long":   dict(d=160, nl=6, nh=4, dff=432,  dr=0.00),
}

def load_bin_u16(name):
    return np.fromfile(DATA / f"{name}.bin", dtype=np.uint16)

@torch.no_grad()
def eval_continuous_gpu(model, toks_np, ctx_len, bs=64, device="cuda", bpt_bytes=1.0):
    model.eval()
    stride = ctx_len // 2
    n = len(toks_np)
    t_arr = torch.from_numpy(toks_np.astype(np.int64))
    nll_sum = 0.0; cnt = 0; t1 = 0
    t0 = time.perf_counter()
    # First chunk
    end = min(ctx_len + 1, n)
    inp = t_arr[:end - 1].unsqueeze(0).to(device)
    tgt = t_arr[1:end].to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg = model(inp)[0].float()
    loss_vec = F.cross_entropy(lg, tgt, reduction="none")
    nll_sum += float(loss_vec.sum().item()) / math.log(2)
    t1 += int((lg.argmax(-1) == tgt).sum().item())
    cnt += int(tgt.numel())
    covered = end

    reqs = []
    while covered < n:
        te = min(covered + stride, n)
        ws = max(0, te - 1 - ctx_len)
        reqs.append((covered, ws, te))
        covered = te
    i = 0
    while i < len(reqs):
        c0, w0, e0 = reqs[i]; wl = (e0 - 1) - w0; np_ = e0 - c0
        j = i + 1
        while j < len(reqs) and j - i < bs:
            cj, wj, ej = reqs[j]
            if (ej - 1) - wj != wl or (ej - cj) != np_: break
            j += 1
        bi = torch.stack([t_arr[reqs[k][1]:reqs[k][2]-1] for k in range(i, j)]).to(device)
        bt = torch.stack([t_arr[reqs[k][0]:reqs[k][2]] for k in range(i, j)]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            bl = model(bi)[:, -np_:, :].float()
        lv = F.cross_entropy(bl.reshape(-1, bl.size(-1)), bt.reshape(-1), reduction="none")
        nll_sum += float(lv.sum().item()) / math.log(2)
        t1 += int((bl.argmax(-1) == bt).sum().item())
        cnt += int(bt.numel())
        i = j
    torch.cuda.synchronize()
    ev_s = time.perf_counter() - t0
    bpt = nll_sum / max(1, cnt)
    return {
        "num_tokens": cnt, "bpt": round(bpt, 6), "bpb": round(bpt / bpt_bytes, 6),
        "ppl": round(2.0 ** min(bpt, 100.0), 4), "top1": round(t1 / max(1, cnt), 6),
        "eval_time_s": round(ev_s, 4), "tok_per_s": round(cnt / max(ev_s, 1e-9), 1),
        "nll_bits_total": round(nll_sum, 2),
    }

def run_job(cfg):
    device = "cuda"
    torch.manual_seed(42); np.random.seed(42)
    torch.cuda.reset_peak_memory_stats()

    arch = ARCHS[cfg["arch"]]
    V = cfg["V"]
    ctx = cfg["ctx"]
    model = GPT(V, arch["d"], arch["nl"], arch["nh"], arch["dff"], max_len=ctx, dr=arch["dr"]).to(device)
    np_ = model.nparams()
    fp16_b = np_ * 2; fp32_b = np_ * 4

    tr_np = load_bin_u16(cfg["train"])
    tr_gpu = torch.from_numpy(tr_np.astype(np.int64)).to(device)
    val_np = load_bin_u16(cfg["val"])
    bpt_val = cfg.get("val_bpt_bytes", 1.0)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=(0.9, 0.95), fused=True)
    scaler = torch.amp.GradScaler("cuda")
    bs = cfg["bs"]; steps = cfg["steps"]; warmup = max(10, int(0.05 * steps))
    eval_every = cfg["eval_every"]

    rng = np.random.default_rng(1234)
    best_bpb = 1e9; best_step = 0; best_sd = None
    curve = []
    t_start = time.perf_counter()
    model.train()
    last_loss = 0.0
    max_start = len(tr_gpu) - ctx - 1
    for step in range(1, steps + 1):
        if step <= warmup: lr = cfg["lr"] * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = cfg["lr"] * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups: pg["lr"] = lr

        starts = torch.from_numpy(rng.integers(0, max_start, size=bs)).to(device)
        offs = torch.arange(ctx, device=device).unsqueeze(0)
        idx = starts.unsqueeze(1) + offs
        x = tr_gpu[idx]; y = tr_gpu[idx + 1]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(x)
            loss = F.cross_entropy(lg.view(-1, V), y.view(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        last_loss = float(loss.item())

        if step % eval_every == 0 or step == steps:
            vr = eval_continuous_gpu(model, val_np, ctx, bs=64, bpt_bytes=bpt_val)
            dt = time.perf_counter() - t_start
            curve.append({"step": step, "tok_seen": step * bs * ctx, "val_bpb": vr["bpb"], "val_bpt": vr["bpt"], "tr_bpb": round((last_loss / math.log(2)) / bpt_val, 4), "t_s": round(dt, 1)})
            print(f"  [{cfg['tag']}] step {step:4d}/{steps} ({step*bs*ctx/1e6:5.1f}M tok) tr={curve[-1]['tr_bpb']:.4f} val={vr['bpb']:.4f} bpb t={dt:.1f}s", flush=True)
            if vr["bpb"] < best_bpb:
                best_bpb = vr["bpb"]; best_step = step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    train_s = time.perf_counter() - t_start
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    if best_sd is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})

    splits = {}
    for sp_name, bin_name, bpt_b in cfg["evals"]:
        arr = load_bin_u16(bin_name)
        splits[sp_name] = eval_continuous_gpu(model, arr, ctx, bs=64, bpt_bytes=bpt_b)

    # Adjusted compression rate on test_id (exact model bytes + corpus bits/8)
    tid = splits["test_id"]
    adj_fp16_bpb = (fp16_b * 8 + tid["nll_bits_total"]) / (tid["num_tokens"] * bpt_val)
    adj_fp32_bpb = (fp32_b * 8 + tid["nll_bits_total"]) / (tid["num_tokens"] * bpt_val)
    res = {
        "tag": cfg["tag"], "arch": cfg["arch"], "params": np_,
        "state_bytes_fp32": fp32_b, "state_bytes_fp16": fp16_b,
        "train_split": cfg["train"], "train_tokens": int(len(tr_np)),
        "tokens_seen": steps * bs * ctx, "epochs": round((steps * bs * ctx) / len(tr_np), 2),
        "ctx_len": ctx, "steps": steps, "best_step": best_step, "bs": bs, "lr": cfg["lr"],
        "train_time_s": round(train_s, 2), "peak_vram_mb": round(peak_vram_mb, 1),
        "adj_bpb_fp16_test_id": round(adj_fp16_bpb, 4),
        "adj_bpb_fp32_test_id": round(adj_fp32_bpb, 4),
        "val_curve": curve, "splits": splits,
    }
    print(f"DONE [{cfg['tag']}] params={np_/1e6:.2f}M fp16={fp16_b/1e6:.2f}MB tr={train_s:.1f}s "
          f"val={splits['val']['bpb']:.4f} ID={splits['test_id']['bpb']:.4f} OOD_ts={splits['ood_ts']['bpb']:.4f} "
          f"OOD_sh={splits['ood_sh']['bpb']:.4f} t/s={splits['test_id']['tok_per_s']:.0f}", flush=True)
    del model, tr_gpu, opt, best_sd
    torch.cuda.empty_cache()
    return res

JOBS = {
    "wt103_10m_0.5m": dict(tag="wt103_10m_tx_0.5m", arch="tx_0.5m_byte", V=256, ctx=256, train="byte_train_10m", val="byte_val",
                           bs=64, steps=1500, lr=3e-3, eval_every=300,
                           evals=[("val","byte_val",1.0),("test_id","byte_test_id",1.0),("ood_ts","byte_ood_ts",1.0),("ood_sh","byte_ood_sh",1.0),("ood_al","byte_ood_al",1.0)]),
    "wt103_10m_2m":   dict(tag="wt103_10m_tx_2m", arch="tx_2m_byte", V=256, ctx=256, train="byte_train_10m", val="byte_val",
                           bs=64, steps=1500, lr=2e-3, eval_every=300,
                           evals=[("val","byte_val",1.0),("test_id","byte_test_id",1.0),("ood_ts","byte_ood_ts",1.0),("ood_sh","byte_ood_sh",1.0),("ood_al","byte_ood_al",1.0)]),
    "wt103_10m_10m":  dict(tag="wt103_10m_tx_10m", arch="tx_10m_byte", V=256, ctx=256, train="byte_train_10m", val="byte_val",
                           bs=32, steps=1800, lr=1.2e-3, eval_every=300,
                           evals=[("val","byte_val",1.0),("test_id","byte_test_id",1.0),("ood_ts","byte_ood_ts",1.0),("ood_sh","byte_ood_sh",1.0),("ood_al","byte_ood_al",1.0)]),
    "wt103_50m_10m":  dict(tag="wt103_50m_tx_10m", arch="tx_10m_byte", V=256, ctx=256, train="byte_train_50m", val="byte_val",
                           bs=32, steps=4000, lr=1e-3, eval_every=800,
                           evals=[("val","byte_val",1.0),("test_id","byte_test_id",1.0),("ood_ts","byte_ood_ts",1.0),("ood_sh","byte_ood_sh",1.0),("ood_al","byte_ood_al",1.0)]),
    "wt103_50m_bpe_2m": dict(tag="wt103_50m_bpe_tx_2m", arch="tx_2m_bpe", V=META["bpe_vocab_size"], ctx=256, train="bpe_train_50m", val="bpe_val",
                             val_bpt_bytes=META["splits"]["bpe_val"]["bytes_per_token"],
                             bs=64, steps=1800, lr=2e-3, eval_every=300,
                             evals=[("val","bpe_val",META["splits"]["bpe_val"]["bytes_per_token"]),
                                    ("test_id","bpe_test_id",META["splits"]["bpe_test_id"]["bytes_per_token"]),
                                    ("ood_ts","bpe_ood_ts",META["splits"]["bpe_ood_ts"]["bytes_per_token"]),
                                    ("ood_sh","bpe_ood_sh",META["splits"]["bpe_ood_sh"]["bytes_per_token"])]),
    "wt103_50m_bpe_12m": dict(tag="wt103_50m_bpe_tx_12m", arch="tx_12m_bpe", V=META["bpe_vocab_size"], ctx=256, train="bpe_train_50m", val="bpe_val",
                              val_bpt_bytes=META["splits"]["bpe_val"]["bytes_per_token"],
                              bs=32, steps=2400, lr=1e-3, eval_every=400,
                              evals=[("val","bpe_val",META["splits"]["bpe_val"]["bytes_per_token"]),
                                     ("test_id","bpe_test_id",META["splits"]["bpe_test_id"]["bytes_per_token"]),
                                     ("ood_ts","bpe_ood_ts",META["splits"]["bpe_ood_ts"]["bytes_per_token"]),
                                     ("ood_sh","bpe_ood_sh",META["splits"]["bpe_ood_sh"]["bytes_per_token"])]),
    "wt103_50m_10m_full": dict(tag="wt103_50m_tx_10m_65mb", arch="tx_10m_byte", V=256, ctx=256, train="byte_train_50m", val="byte_val",
                               bs=32, steps=8000, lr=1e-3, eval_every=1600,
                               evals=[("val","byte_val",1.0),("test_id","byte_test_id",1.0),("ood_ts","byte_ood_ts",1.0),("ood_sh","byte_ood_sh",1.0),("ood_al","byte_ood_al",1.0)]),
    "wt103_50m_bpe_65m": dict(tag="wt103_50m_bpe_tx_65m", arch="tx_65m_bpe", V=META["bpe_vocab_size"], ctx=256, train="bpe_train_50m", val="bpe_val",
                              val_bpt_bytes=META["splits"]["bpe_val"]["bytes_per_token"],
                              bs=32, steps=2400, lr=5e-4, eval_every=600,
                              evals=[("val","bpe_val",META["splits"]["bpe_val"]["bytes_per_token"]),
                                     ("test_id","bpe_test_id",META["splits"]["bpe_test_id"]["bytes_per_token"]),
                                     ("ood_ts","bpe_ood_ts",META["splits"]["bpe_ood_ts"]["bytes_per_token"]),
                                     ("ood_sh","bpe_ood_sh",META["splits"]["bpe_ood_sh"]["bytes_per_token"])]),
    "wt103_50m_bpe_30m": dict(tag="wt103_50m_bpe_tx_30m", arch="tx_30m_bpe", V=META["bpe_vocab_size"], ctx=256, train="bpe_train_50m", val="bpe_val",
                              val_bpt_bytes=META["splits"]["bpe_val"]["bytes_per_token"],
                              bs=32, steps=2400, lr=7e-4, eval_every=400,
                              evals=[("val","bpe_val",META["splits"]["bpe_val"]["bytes_per_token"]),
                                     ("test_id","bpe_test_id",META["splits"]["bpe_test_id"]["bytes_per_token"]),
                                     ("ood_ts","bpe_ood_ts",META["splits"]["bpe_ood_ts"]["bytes_per_token"]),
                                     ("ood_sh","bpe_ood_sh",META["splits"]["bpe_ood_sh"]["bytes_per_token"])]),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_p = Path(args.out)
    existing = json.loads(out_p.read_text()) if out_p.exists() else []
    done_tags = {r["tag"] for r in existing}
    for j in args.jobs:
        cfg = JOBS[j]
        if cfg["tag"] in done_tags:
            print(f"Skipping {cfg['tag']} (already done)")
            continue
        existing.append(run_job(cfg))
        out_p.write_text(json.dumps(existing, indent=2))
    print(f"Saved {len(existing)} jobs to {out_p}")
