#!/usr/bin/env python3
"""
Build all reproducible, anti-cheat benchmarks for weightless_llm.

Real-text benchmarks:
  - wt2_mini_byte   : 512KB WT2 train, 100KB val, 100KB test (UTF-8 bytes, V=256)
                      + OOD test (TinyStories + TinyShakespeare + Alice, 100KB each)
  - wt2_full_byte   : Full WT2 train (10.8MB), val (1.1MB), test (1.25MB) (V=256)
                      + same OOD test
  - ts_byte         : TinyStories 2MB train, 200KB val, 200KB test (V=256, story-split, dedup)
                      + OOD test (WT2 + Shakespeare + Alice, 100KB each)
  - wt2_mini_bpe    : 512KB WT2 train, 100KB val, 100KB test (BPE-2048 trained on wt2_train only)
                      + OOD test (TinyStories + Shakespeare)
  - wt2_full_bpe    : Full WT2 train, val, test (BPE-2048 trained on wt2_train only)
                      + OOD test (TinyStories + Shakespeare)
  - ts_bpe          : TinyStories 2MB train, 200KB val, 200KB test (BPE-2048 trained on ts_train only)
                      + OOD test (WT2 + Shakespeare)

Compositional Generalization & OOD Suite (comp_ood):
  - svo_comp        : Held-out relational tuples with latent equivalence classes
  - induction_ood   : Long-range associative recall with unseen (k,v) pairs & longer OOD gaps
  - syntax_ood      : Dyck-4 nested brackets + long-range S-V agreement with attractors
  - morph_ood       : Char-level novel word copying + phonological inflection rules

Every benchmark is saved under data/benchmarks/<name>/ with:
  - meta.json
  - train.npy, val.npy, test_id.npy, test_ood.npy (uint16)
  - Optional *_mask.npy (uint8: 1 = scored target slot, 0 = context/unscored)
  - Optional *_subtask.npy (uint8: subtask tag for breakdown)
  - SHA256 checksums in meta.json for anti-cheat integrity verification.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "benchmarks"


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()


def save_benchmark(
    name: str,
    meta: Dict,
    splits: Dict[str, np.ndarray],
    masks: Dict[str, np.ndarray] | None = None,
    subtasks: Dict[str, np.ndarray] | None = None,
    extra_files: Dict[str, Dict] | None = None,
) -> None:
    d = OUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    meta_out = dict(meta)
    meta_out["name"] = name
    meta_out["splits"] = {}
    for sname, arr in splits.items():
        arr_u16 = np.asarray(arr, dtype=np.uint16)
        assert int(arr_u16.max()) < meta["vocab_size"], (
            f"{name}/{sname}: token {arr_u16.max()} >= vocab_size {meta['vocab_size']}"
        )
        fpath = d / f"{sname}.npy"
        np.save(fpath, arr_u16)
        sinfo = {
            "file": f"{sname}.npy",
            "num_tokens": int(arr_u16.shape[0]),
            "sha256": sha256_array(arr_u16),
        }
        if masks and sname in masks:
            m = np.asarray(masks[sname], dtype=np.uint8)
            assert m.shape == arr_u16.shape
            mpath = d / f"{sname}_mask.npy"
            np.save(mpath, m)
            sinfo["eval_mask"] = f"{sname}_mask.npy"
            sinfo["num_scored"] = int(m.sum())
            sinfo["mask_sha256"] = sha256_array(m)
        if subtasks and sname in subtasks:
            st = np.asarray(subtasks[sname], dtype=np.uint8)
            assert st.shape == arr_u16.shape
            stpath = d / f"{sname}_subtask.npy"
            np.save(stpath, st)
            sinfo["subtask_file"] = f"{sname}_subtask.npy"
        meta_out["splits"][sname] = sinfo

    if extra_files:
        for fname, obj in extra_files.items():
            with open(d / fname, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2)

    with open(d / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)
    summary = ", ".join(
        f"{k}={v['num_tokens']}" + (f"(scored={v['num_scored']})" if "num_scored" in v else "")
        for k, v in meta_out["splits"].items()
    )
    print(f"[built] {name:16s} V={meta['vocab_size']:4d} | {summary}")


def strip_gutenberg(text: str) -> str:
    start = text.find("*** START OF THE PROJECT GUTENBERG EBOOK")
    if start != -1:
        nl = text.find("\n", start)
        text = text[nl + 1 :] if nl != -1 else text
    end = text.find("*** END OF THE PROJECT GUTENBERG EBOOK")
    if end != -1:
        text = text[:end]
    return text.strip()


def load_clean_tinystories() -> List[str]:
    raw = (RAW_DIR / "tinystories_head.txt").read_text(encoding="utf-8", errors="ignore")
    parts = raw.split("<|endoftext|>")
    # Drop first and last because download was a byte-range slice
    if len(parts) > 2:
        parts = parts[1:-1]
    seen = set()
    stories = []
    for p in parts:
        s = p.strip()
        if len(s) < 100:
            continue
        h = hashlib.md5(s.encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        stories.append(s + "\n\n")
    return stories


def split_stories_by_bytes(stories: List[str], train_b: int, val_b: int, test_b: int, ood_b: int = 102400):
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(stories))
    buckets = [[], [], [], []]
    targets = [train_b, val_b, test_b, ood_b]
    cur = 0
    sizes = [0, 0, 0, 0]
    for i in idx:
        s = stories[i]
        b = len(s.encode("utf-8"))
        while cur < 4 and sizes[cur] >= targets[cur]:
            cur += 1
        if cur >= 4:
            break
        buckets[cur].append(s)
        sizes[cur] += b
    return ["".join(bk) for bk in buckets]


def bytes_arr(text: str, limit: int | None = None) -> np.ndarray:
    b = text.encode("utf-8")
    if limit is not None:
        b = b[:limit]
    return np.frombuffer(b, dtype=np.uint8).astype(np.uint16)


def build_real_byte_benchmarks():
    wt2_tr = (RAW_DIR / "wt2_train.txt").read_text(encoding="utf-8")
    wt2_va = (RAW_DIR / "wt2_valid.txt").read_text(encoding="utf-8")
    wt2_te = (RAW_DIR / "wt2_test.txt").read_text(encoding="utf-8")
    alice = strip_gutenberg((RAW_DIR / "alice.txt").read_text(encoding="utf-8"))
    shakes = (RAW_DIR / "tinyshakespeare.txt").read_text(encoding="utf-8")
    stories = load_clean_tinystories()
    ts_tr, ts_va, ts_te, ts_ood_slice = split_stories_by_bytes(stories, 2_000_000, 200_000, 200_000, 102_400)

    # Combined diverse OOD test for WT2 (100KB TS + 100KB Shakespeare + 100KB Alice = 300KB)
    wt2_ood_ts = bytes_arr(ts_ood_slice, 100_000)
    wt2_ood_sh = bytes_arr(shakes, 100_000)
    wt2_ood_al = bytes_arr(alice, 100_000)

    # wt2_mini_byte: fast smoke & sweep benchmark
    save_benchmark(
        "wt2_mini_byte",
        {
            "family": "real_byte",
            "vocab_size": 256,
            "unit": "byte",
            "bytes_per_token": 1.0,
            "reset_on_eos": False,
            "eos_id": None,
            "description": "WikiText-2 mini (512KB train, 100KB val, 100KB test) UTF-8 bytes; OOD=TinyStories/Shakespeare/Alice.",
            "anti_cheat": "Val/test strictly disjoint WT2 splits; OOD sets from completely separate corpora.",
        },
        {
            "train": bytes_arr(wt2_tr, 524_288),
            "val": bytes_arr(wt2_va, 102_400),
            "test_id": bytes_arr(wt2_te, 102_400),
            "test_ood": wt2_ood_ts,
            "test_ood_shakespeare": wt2_ood_sh,
            "test_ood_alice": wt2_ood_al,
        },
    )

    # wt2_full_byte: full WikiText-2
    save_benchmark(
        "wt2_full_byte",
        {
            "family": "real_byte",
            "vocab_size": 256,
            "unit": "byte",
            "bytes_per_token": 1.0,
            "reset_on_eos": False,
            "eos_id": None,
            "description": "Full WikiText-2 (10.8MB train, 1.1MB val, 1.25MB test) UTF-8 bytes; OOD=TinyStories/Shakespeare/Alice.",
            "anti_cheat": "Canonical WikiText-2 splits; OOD sets from completely separate corpora.",
        },
        {
            "train": bytes_arr(wt2_tr),
            "val": bytes_arr(wt2_va),
            "test_id": bytes_arr(wt2_te),
            "test_ood": wt2_ood_ts,
            "test_ood_shakespeare": wt2_ood_sh,
            "test_ood_alice": wt2_ood_al,
        },
    )

    # ts_byte: TinyStories clean story-level split
    save_benchmark(
        "ts_byte",
        {
            "family": "real_byte",
            "vocab_size": 256,
            "unit": "byte",
            "bytes_per_token": 1.0,
            "reset_on_eos": False,
            "eos_id": None,
            "description": "TinyStories (2MB train, 200KB val, 200KB test) deduped story-level UTF-8 bytes; OOD=WT2/Shakespeare/Alice.",
            "anti_cheat": "Story-level MD5 dedup before split; OOD sets from unrelated domains.",
        },
        {
            "train": bytes_arr(ts_tr, 2_000_000),
            "val": bytes_arr(ts_va, 200_000),
            "test_id": bytes_arr(ts_te, 200_000),
            "test_ood": bytes_arr(wt2_te, 100_000),
            "test_ood_shakespeare": wt2_ood_sh,
            "test_ood_alice": wt2_ood_al,
        },
    )
    return wt2_tr, wt2_va, wt2_te, ts_tr, ts_va, ts_te, ts_ood_slice, shakes, alice


class ByteBPE:
    """Self-contained deterministic Byte-Level BPE (GPT-style space-prefixed chunks, zero UNK)."""

    _CHUNK_RE = re.compile(r" ?[^\s]+|\s+")

    def __init__(self, merges: List[Tuple[int, int, int]] | None = None, vocab_size: int = 256):
        self.merges: List[Tuple[int, int, int]] = merges or []
        self.merge_rank: Dict[Tuple[int, int], int] = {}
        self.merge_tok: Dict[Tuple[int, int], int] = {}
        for rank, (a, b, new_id) in enumerate(self.merges):
            self.merge_rank[(a, b)] = rank
            self.merge_tok[(a, b)] = new_id
        self.vocab_size = vocab_size
        # Token bytes lookup for decoding
        self.id_to_bytes: List[bytes] = [bytes([i]) for i in range(256)]
        for a, b, new_id in self.merges:
            assert new_id == len(self.id_to_bytes)
            self.id_to_bytes.append(self.id_to_bytes[a] + self.id_to_bytes[b])

    @classmethod
    def train(cls, train_text: str, vocab_size: int = 2048, min_freq: int = 2) -> "ByteBPE":
        from collections import Counter, defaultdict

        # Aggregate unique chunks with counts (super fast: ~33K unique chunks for WT2)
        chunk_counts = Counter(cls._CHUNK_RE.findall(train_text))
        words: List[List[int]] = []
        freqs: List[int] = []
        for ch, f in chunk_counts.items():
            b = list(ch.encode("utf-8"))
            if b:
                words.append(b)
                freqs.append(f)

        pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_words: Dict[Tuple[int, int], set] = defaultdict(set)
        for wi, (w, f) in enumerate(zip(words, freqs)):
            for j in range(len(w) - 1):
                p = (w[j], w[j + 1])
                pair_counts[p] += f
                pair_words[p].add(wi)

        merges: List[Tuple[int, int, int]] = []
        next_id = 256
        import heapq
        heap = [(-cnt, p) for p, cnt in pair_counts.items() if cnt >= min_freq]
        heapq.heapify(heap)

        while next_id < vocab_size and heap:
            neg_c, pair = heapq.heappop(heap)
            cur_c = pair_counts.get(pair, 0)
            if cur_c != -neg_c or cur_c < min_freq:
                continue
            a, b = pair
            merges.append((a, b, next_id))
            affected = list(pair_words.pop(pair, ()))
            pair_counts.pop(pair, None)

            touched = set()
            for wi in affected:
                w = words[wi]
                if len(w) < 2:
                    continue
                f = freqs[wi]
                # Remove old pairs for this word
                for j in range(len(w) - 1):
                    op = (w[j], w[j + 1])
                    if op != pair:
                        pair_counts[op] -= f
                        touched.add(op)
                # Apply merge left-to-right
                nw = []
                j = 0
                L = len(w)
                while j < L:
                    if j + 1 < L and w[j] == a and w[j + 1] == b:
                        nw.append(next_id)
                        j += 2
                    else:
                        nw.append(w[j])
                        j += 1
                words[wi] = nw
                # Add new pairs for this word
                for j in range(len(nw) - 1):
                    np_pair = (nw[j], nw[j + 1])
                    pair_counts[np_pair] += f
                    pair_words[np_pair].add(wi)
                    touched.add(np_pair)
            for tp in touched:
                tc = pair_counts.get(tp, 0)
                if tc >= min_freq:
                    heapq.heappush(heap, (-tc, tp))
            next_id += 1
        return cls(merges=merges, vocab_size=next_id)

    def _encode_chunk_bytes(self, b: bytes) -> List[int]:
        ids = list(b)
        if len(ids) < 2:
            return ids
        mr = self.merge_rank
        mt = self.merge_tok
        while len(ids) >= 2:
            best_rank = 10**9
            best_pair = None
            for i in range(len(ids) - 1):
                r = mr.get((ids[i], ids[i + 1]))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (ids[i], ids[i + 1])
            if best_pair is None:
                break
            a, bb = best_pair
            nid = mt[best_pair]
            out = []
            i = 0
            L = len(ids)
            while i < L:
                if i + 1 < L and ids[i] == a and ids[i + 1] == bb:
                    out.append(nid)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode(self, text: str) -> List[int]:
        cache: Dict[str, List[int]] = {}
        out: List[int] = []
        for ch in self._CHUNK_RE.findall(text):
            c = cache.get(ch)
            if c is None:
                c = self._encode_chunk_bytes(ch.encode("utf-8"))
                cache[ch] = c
            out.extend(c)
        return out

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab_size": self.vocab_size, "merges": self.merges}, f)

    @classmethod
    def load(cls, path: Path) -> "ByteBPE":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(merges=[tuple(m) for m in data["merges"]], vocab_size=int(data["vocab_size"]))


def train_bpe_tokenizer(train_text: str, vocab_size: int, save_path: Path) -> ByteBPE:
    tok = ByteBPE.train(train_text, vocab_size=vocab_size, min_freq=2)
    tok.save(save_path)
    return tok


def encode_bpe(tok: ByteBPE, text: str) -> Tuple[np.ndarray, float]:
    ids = np.array(tok.encode(text), dtype=np.uint16)
    nbytes = len(text.encode("utf-8"))
    return ids, nbytes / max(len(ids), 1)


def build_real_bpe_benchmarks(wt2_tr, wt2_va, wt2_te, ts_tr, ts_va, ts_te, ts_ood_slice, shakes, alice):
    tok_dir = OUT_DIR / "_tokenizers"
    tok_dir.mkdir(parents=True, exist_ok=True)

    # 1. WT2 BPE-2048 trained strictly on wt2_train
    wt2_tok_path = tok_dir / "wt2_bpe2048.json"
    wt2_tok = train_bpe_tokenizer(wt2_tr, 2048, wt2_tok_path)
    wt2_v = wt2_tok.get_vocab_size()

    tr_full, bpt_tr = encode_bpe(wt2_tok, wt2_tr)
    va_full, bpt_va = encode_bpe(wt2_tok, wt2_va)
    te_full, bpt_te = encode_bpe(wt2_tok, wt2_te)
    ood_ts, bpt_ots = encode_bpe(wt2_tok, ts_ood_slice[:100_000])
    ood_sh, bpt_osh = encode_bpe(wt2_tok, shakes[:100_000])

    # wt2_mini_bpe (512KB train text -> ~140K tokens)
    tr_mini, bpt_trm = encode_bpe(wt2_tok, wt2_tr[:524_288])
    va_mini, bpt_vam = encode_bpe(wt2_tok, wt2_va[:102_400])
    te_mini, bpt_tem = encode_bpe(wt2_tok, wt2_te[:102_400])

    save_benchmark(
        "wt2_mini_bpe",
        {
            "family": "real_bpe",
            "vocab_size": wt2_v,
            "unit": "token",
            "bytes_per_token": float(bpt_vam),
            "split_bytes_per_token": {
                "train": float(bpt_trm), "val": float(bpt_vam), "test_id": float(bpt_tem),
                "test_ood": float(bpt_ots), "test_ood_shakespeare": float(bpt_osh),
            },
            "tokenizer": "_tokenizers/wt2_bpe2048.json",
            "reset_on_eos": False,
            "eos_id": None,
            "description": "WikiText-2 mini (512KB train, 100KB val/test) ByteLevel BPE-2048 (trained on full wt2_train).",
            "anti_cheat": "ByteLevel BPE has zero UNK; tokenizer trained strictly on wt2_train.",
        },
        {
            "train": tr_mini, "val": va_mini, "test_id": te_mini,
            "test_ood": ood_ts, "test_ood_shakespeare": ood_sh,
        },
    )

    save_benchmark(
        "wt2_full_bpe",
        {
            "family": "real_bpe",
            "vocab_size": wt2_v,
            "unit": "token",
            "bytes_per_token": float(bpt_va),
            "split_bytes_per_token": {
                "train": float(bpt_tr), "val": float(bpt_va), "test_id": float(bpt_te),
                "test_ood": float(bpt_ots), "test_ood_shakespeare": float(bpt_osh),
            },
            "tokenizer": "_tokenizers/wt2_bpe2048.json",
            "reset_on_eos": False,
            "eos_id": None,
            "description": "Full WikiText-2 ByteLevel BPE-2048 (trained strictly on wt2_train).",
            "anti_cheat": "ByteLevel BPE has zero UNK; val/test/OOD never seen by tokenizer or model.",
        },
        {
            "train": tr_full, "val": va_full, "test_id": te_full,
            "test_ood": ood_ts, "test_ood_shakespeare": ood_sh,
        },
    )

    # 2. TinyStories BPE-2048 trained strictly on ts_tr
    ts_tok_path = tok_dir / "ts_bpe2048.json"
    ts_tok = train_bpe_tokenizer(ts_tr[:2_000_000], 2048, ts_tok_path)
    ts_v = ts_tok.get_vocab_size()

    ts_tr_ids, ts_bpt_tr = encode_bpe(ts_tok, ts_tr[:2_000_000])
    ts_va_ids, ts_bpt_va = encode_bpe(ts_tok, ts_va[:200_000])
    ts_te_ids, ts_bpt_te = encode_bpe(ts_tok, ts_te[:200_000])
    ts_ood_wt, ts_bpt_ow = encode_bpe(ts_tok, wt2_te[:100_000])
    ts_ood_sh, ts_bpt_os = encode_bpe(ts_tok, shakes[:100_000])

    save_benchmark(
        "ts_bpe",
        {
            "family": "real_bpe",
            "vocab_size": ts_v,
            "unit": "token",
            "bytes_per_token": float(ts_bpt_va),
            "split_bytes_per_token": {
                "train": float(ts_bpt_tr), "val": float(ts_bpt_va), "test_id": float(ts_bpt_te),
                "test_ood": float(ts_bpt_ow), "test_ood_shakespeare": float(ts_bpt_os),
            },
            "tokenizer": "_tokenizers/ts_bpe2048.json",
            "reset_on_eos": False,
            "eos_id": None,
            "description": "TinyStories (2MB train, 200KB val/test) ByteLevel BPE-2048; OOD=WT2/Shakespeare.",
            "anti_cheat": "Story-level dedup + tokenizer trained strictly on ts_train.",
        },
        {
            "train": ts_tr_ids, "val": ts_va_ids, "test_id": ts_te_ids,
            "test_ood": ts_ood_wt, "test_ood_shakespeare": ts_ood_sh,
        },
    )


# ---------------------------------------------------------------------------
# Compositional Generalization & OOD Suite (comp_ood)
# ---------------------------------------------------------------------------

def build_svo_comp():
    """
    Task A: Held-out Relational Tuples (systematic slot equivalence).
    Latent classes:
      - Subject: 8 classes x 8 entities = 64 tokens (IDs 0..63)
      - Modifier: 4 classes x 4 tokens  = 16 tokens (IDs 64..79)
      - Verb:     8 classes x 4 tokens  = 32 tokens (IDs 80..111)
      - Object:   8 classes x 8 tokens  = 64 tokens (IDs 112..175)
      - Location: 4 classes x 4 tokens  = 16 tokens (IDs 176..191)
      - Det:      4 tokens (IDs 192..195)
      - Prep:     4 tokens (IDs 196..199)
      - EOS:      1 token  (ID 200)
      Total V = 201

    Sequence: DET_s SUBJ MOD DET_v? -> DET_s SUBJ MOD VERB DET_o OBJ PREP LOC EOS (len=9)
    Wait: add 1-token random distractor slot? Actually let's keep len=10:
      [DET, SUBJ, MOD, PREP_sep, VERB, DET, OBJ, PREP, LOC, EOS]
    Latent compositional rules:
      c_v = (c_s + c_m) % 8
      c_o = (c_s * 3 + c_m) % 8
      c_l = (c_o + c_m) % 4

    Anti-cheat systematicity split:
      For each subject entity s in 0..63, pick ONE held-out modifier class h(s) in 0..3
      (balanced: 16 subjects hold out class 0, 16 class 1, 16 class 2, 16 class 3).
      - Train & test_id ONLY sample (s, m) where c_m != h(s).
        So in train, every (s, c_m) pair for c_m == h(s) has ZERO occurrences, AND
        the resulting (s, *, verb_class) and (s, *, obj_class) pairs have ZERO occurrences!
      - test_ood ONLY samples (s, m) where c_m == h(s)!!
        Therefore:
          * P(verb | s) bigram/skip-gram assigns ~0 mass to the true verb class!
          * P(obj | s) gives ~0 mass to the true obj class!
          * Exact-match (s, m, ...) n-gram / Infini-gram gets 0 hits!
          * Yet every s appears with 3 other m-classes (uniquely identifying c_s!),
            and every m appears with 48 other s's (uniquely identifying c_m!).
          * Oracle entropy on scored slots (VERB, OBJ, LOC) = (log2(4)+log2(8)+log2(4))/3 = 2.3333 bits!
    """
    rng = np.random.default_rng(1001)
    SUBJ_OFF, MOD_OFF, VERB_OFF, OBJ_OFF, LOC_OFF = 0, 64, 80, 112, 176
    DET_OFF, PREP_OFF, EOS = 192, 196, 200
    V = 201

    # Held-out modifier class per subject entity (balanced across each subject class)
    heldout_cm = np.zeros(64, dtype=np.int32)
    for cs in range(8):
        perm = rng.permutation(8)
        for j, idx in enumerate(perm):
            heldout_cm[cs * 8 + idx] = j % 4

    def gen_split(n_seqs: int, ood: bool, split_rng: np.random.Generator):
        toks = np.zeros(n_seqs * 10, dtype=np.uint16)
        mask = np.zeros(n_seqs * 10, dtype=np.uint8)
        subtask = np.zeros(n_seqs * 10, dtype=np.uint8)  # 1=verb, 2=obj, 3=loc
        for i in range(n_seqs):
            s = int(split_rng.integers(0, 64))
            cs = s // 8
            if ood:
                cm = int(heldout_cm[s])
            else:
                choices = [c for c in range(4) if c != heldout_cm[s]]
                cm = int(choices[split_rng.integers(0, 3)])
            m = cm * 4 + int(split_rng.integers(0, 4))
            cv = (cs + cm) % 8
            co = (cs * 3 + cm) % 8
            cl = (co + cm) % 4

            v = cv * 4 + int(split_rng.integers(0, 4))
            o = co * 8 + int(split_rng.integers(0, 8))
            l = cl * 4 + int(split_rng.integers(0, 4))

            d1 = int(DET_OFF + split_rng.integers(0, 4))
            d2 = int(DET_OFF + split_rng.integers(0, 4))
            p1 = int(PREP_OFF + split_rng.integers(0, 4))
            p2 = int(PREP_OFF + split_rng.integers(0, 4))

            base = i * 10
            toks[base : base + 10] = [
                d1, SUBJ_OFF + s, MOD_OFF + m, p1,
                VERB_OFF + v, d2, OBJ_OFF + o, p2, LOC_OFF + l, EOS
            ]
            mask[base + 4] = 1  # VERB
            mask[base + 6] = 1  # OBJ
            mask[base + 8] = 1  # LOC
            subtask[base + 4] = 1
            subtask[base + 6] = 2
            subtask[base + 8] = 3
        return toks, mask, subtask

    # Note: train=16000 seqs (160K toks), val=2000, test_id=2000, test_ood=3000
    tr, tr_m, tr_st = gen_split(16000, False, np.random.default_rng(1002))
    va, va_m, va_st = gen_split(2000, False, np.random.default_rng(1003))
    ti, ti_m, ti_st = gen_split(2000, False, np.random.default_rng(1004))
    to, to_m, to_st = gen_split(3000, True, np.random.default_rng(1005))

    # Anti-cheat verification: zero (s, verb_class) overlap in test_ood vs train!
    tr_sv = set(zip(tr[1::10].tolist(), ((tr[4::10] - VERB_OFF) // 4).tolist()))
    to_sv = set(zip(to[1::10].tolist(), ((to[4::10] - VERB_OFF) // 4).tolist()))
    assert len(tr_sv & to_sv) == 0, f"Leakage in svo_comp: {len(tr_sv & to_sv)}"
    tr_so = set(zip(tr[1::10].tolist(), ((tr[6::10] - OBJ_OFF) // 8).tolist()))
    to_so = set(zip(to[1::10].tolist(), ((to[6::10] - OBJ_OFF) // 8).tolist()))
    assert len(tr_so & to_so) == 0, f"Leakage in svo_comp obj: {len(tr_so & to_so)}"

    save_benchmark(
        "svo_comp",
        {
            "family": "comp_ood",
            "vocab_size": V,
            "unit": "token",
            "bytes_per_token": 1.0,
            "reset_on_eos": True,
            "eos_id": EOS,
            "oracle_bpt_scored": float((np.log2(4) + np.log2(8) + np.log2(4)) / 3.0),
            "subtasks": {"1": "verb", "2": "obj", "3": "loc"},
            "description": "Held-out relational tuples: c_v=(c_s+c_m)%8, c_o=(3c_s+c_m)%8, c_l=(c_o+c_m)%4. Each subj holds out 1 modifier class in OOD.",
            "anti_cheat": "Verified 0 overlap on both (subj, verb_class) and (subj, obj_class) between train and test_ood.",
        },
        {"train": tr, "val": va, "test_id": ti, "test_ood": to},
        {"train": tr_m, "val": va_m, "test_id": ti_m, "test_ood": to_m},
        {"train": tr_st, "val": va_st, "test_id": ti_st, "test_ood": to_st},
    )


def build_induction_ood():
    """
    Task B: Long-Range Associative Recall / Induction.
    Vocab:
      0..63   : keys (64)
      64..127 : values (64)
      128..159: noise tokens (32)
      160     : QUERY
      161     : EOS
      Total V = 162

    Sequence:
      k1 v1 k2 v2 ... kM vM  [G noise tokens]  QUERY k_q1 v_q1 QUERY k_q2 v_q2 ... EOS
    Splits:
      - train   : M=8 pairs, gap G in [8, 24],  Q=4 queries, uses 50% of (k,v) pairs
      - val     : M=8 pairs, gap G in [8, 24],  Q=4 queries, uses same 50% of (k,v) pairs
      - test_id : M=8 pairs, gap G in [8, 24],  Q=4 queries, uses same 50% of (k,v) pairs
      - test_ood: M=12 pairs, gap G in [32, 80], Q=4 queries, uses 100% HELD-OUT 50% (k,v) pairs!
    Oracle entropy on scored value slots = 0.0 bits/token (100% acc)!
    Corpus n-gram floor on test_ood >= 6.0 bits/token (uniform over 64 values)!
    """
    KEY_OFF, VAL_OFF, NOISE_OFF, QUERY, EOS = 0, 64, 128, 160, 161
    V = 162

    rng = np.random.default_rng(2001)
    # Partition 64x64=4096 (k,v) pairs: for each key, 32 values train/ID, 32 values OOD
    val_split = np.zeros((64, 64), dtype=np.uint8)  # 0=id, 1=ood
    for k in range(64):
        p = rng.permutation(64)
        val_split[k, p[32:]] = 1
    id_vals = [np.where(val_split[k] == 0)[0] for k in range(64)]
    ood_vals = [np.where(val_split[k] == 1)[0] for k in range(64)]

    def gen_split(n_seqs: int, M: int, g_lo: int, g_hi: int, Q: int, ood: bool, split_rng: np.random.Generator):
        toks_list, mask_list = [], []
        for _ in range(n_seqs):
            keys = split_rng.choice(64, size=M, replace=False)
            seq = []
            msk = []
            kv = {}
            for k in keys:
                pool = ood_vals[k] if ood else id_vals[k]
                v = int(pool[split_rng.integers(0, len(pool))])
                kv[int(k)] = v
                seq.extend([KEY_OFF + int(k), VAL_OFF + v])
                msk.extend([0, 0])
            G = int(split_rng.integers(g_lo, g_hi + 1))
            noise = split_rng.integers(NOISE_OFF, NOISE_OFF + 32, size=G).tolist()
            seq.extend(noise)
            msk.extend([0] * G)
            qkeys = split_rng.choice(keys, size=Q, replace=False)
            for k in qkeys:
                seq.extend([QUERY, KEY_OFF + int(k), VAL_OFF + kv[int(k)]])
                msk.extend([0, 0, 1])  # score the recalled value token
            seq.append(EOS)
            msk.append(0)
            toks_list.append(np.array(seq, dtype=np.uint16))
            mask_list.append(np.array(msk, dtype=np.uint8))
        return np.concatenate(toks_list), np.concatenate(mask_list)

    tr, tr_m = gen_split(4000, 8, 8, 24, 4, False, np.random.default_rng(2002))
    va, va_m = gen_split(500, 8, 8, 24, 4, False, np.random.default_rng(2003))
    ti, ti_m = gen_split(500, 8, 8, 24, 4, False, np.random.default_rng(2004))
    to, to_m = gen_split(800, 12, 32, 80, 4, True, np.random.default_rng(2005))

    # Anti-cheat verify: zero (k,v) overlap on queried pairs between train and test_ood
    def extract_kv(arr, msk):
        idx = np.where(msk == 1)[0]
        return set(zip(arr[idx - 1].tolist(), (arr[idx] - VAL_OFF).tolist()))
    assert len(extract_kv(tr, tr_m) & extract_kv(to, to_m)) == 0

    save_benchmark(
        "induction_ood",
        {
            "family": "comp_ood",
            "vocab_size": V,
            "unit": "token",
            "bytes_per_token": 1.0,
            "reset_on_eos": True,
            "eos_id": EOS,
            "oracle_bpt_scored": 0.0,
            "chance_bpt_scored": float(np.log2(64)),
            "description": "Long-range associative recall: M key-value pairs, G noise tokens, Q queries. OOD has M=12, gap G in [32,80], and 100% unseen (k,v) pairs.",
            "anti_cheat": "Verified 0 overlap on (key, value) pairs between train and test_ood.",
        },
        {"train": tr, "val": va, "test_id": ti, "test_ood": to},
        {"train": tr_m, "val": va_m, "test_id": ti_m, "test_ood": to_m},
    )


def build_syntax_ood():
    """
    Task C: Dyck-4 Nested Brackets + Long-Range Subject-Verb Agreement with Attractors.
    Vocab:
      0..3   : open brackets  ( [ { <
      4..7   : close brackets ) ] } >
      8      : MODE_DYCK
      9      : MODE_AGR
      10..17 : SG nouns (8)
      18..25 : PL nouns (8)
      26..29 : SG verbs (4)
      30..33 : PL verbs (4)
      34..37 : preps / rel-pronouns (in, near, with, that)
      38..41 : fillers / adj (4)
      42     : EOS
      Total V = 43

    Subtask 1 (Dyck-4):
      train/ID: depth <= 4, len 8..24
      test_ood: depth 5..8, len 28..64 (scored on closing brackets -> oracle 0.0 bits!)
    Subtask 2 (S-V Agreement with opposite-number attractors):
      Subject is followed by K distractor phrases "[prep] [filler]? [NOUN_attractor]"
      where 70% of attractors have OPPOSITE number to the subject!
      train/ID: K in [1, 4] (gap 3..12 tokens)
      test_ood: K in [5, 10] (gap 15..32 tokens) (scored on VERB -> oracle log2(4)=2.0 bits, number acc=100%!)
    """
    OPEN = [0, 1, 2, 3]
    CLOSE = [4, 5, 6, 7]
    MODE_DYCK, MODE_AGR = 8, 9
    SG_N, PL_N = list(range(10, 18)), list(range(18, 26))
    SG_V, PL_V = list(range(26, 30)), list(range(30, 34))
    PREPS = [34, 35, 36, 37]
    FILL = [38, 39, 40, 41]
    EOS = 42
    V = 43

    def gen_dyck(split_rng: np.random.Generator, min_d: int, max_d: int, min_pairs: int, max_pairs: int):
        while True:
            n_pairs = int(split_rng.integers(min_pairs, max_pairs + 1))
            stack = []
            seq = [MODE_DYCK]
            msk = [0]
            st = [0]
            max_seen = 0
            opens_left = n_pairs
            while opens_left > 0 or stack:
                can_open = opens_left > 0 and len(stack) < max_d
                can_close = len(stack) > 0
                if can_open and can_close:
                    p_open = 0.65 if len(stack) < min_d else 0.45
                    do_open = split_rng.random() < p_open
                else:
                    do_open = can_open
                if do_open:
                    b = int(split_rng.integers(0, 4))
                    stack.append(b)
                    seq.append(OPEN[b])
                    msk.append(0)
                    st.append(0)
                    opens_left -= 1
                    max_seen = max(max_seen, len(stack))
                else:
                    b = stack.pop()
                    seq.append(CLOSE[b])
                    msk.append(1)
                    st.append(1)  # dyck close
            if max_seen >= min_d:
                seq.append(EOS)
                msk.append(0)
                st.append(0)
                return seq, msk, st

    def gen_agr(split_rng: np.random.Generator, k_lo: int, k_hi: int):
        is_pl = int(split_rng.integers(0, 2))
        subj = int((PL_N if is_pl else SG_N)[split_rng.integers(0, 8)])
        seq = [MODE_AGR, subj]
        msk = [0, 0]
        st = [0, 0]
        K = int(split_rng.integers(k_lo, k_hi + 1))
        for _ in range(K):
            prep = int(PREPS[split_rng.integers(0, 4)])
            seq.append(prep); msk.append(0); st.append(0)
            if split_rng.random() < 0.5:
                seq.append(int(FILL[split_rng.integers(0, 4)])); msk.append(0); st.append(0)
            # 70% opposite-number attractor!
            attr_pl = (1 - is_pl) if split_rng.random() < 0.7 else is_pl
            an = int((PL_N if attr_pl else SG_N)[split_rng.integers(0, 8)])
            seq.append(an); msk.append(0); st.append(0)
        verb = int((PL_V if is_pl else SG_V)[split_rng.integers(0, 4)])
        seq.extend([verb, EOS])
        msk.extend([1, 0])
        st.extend([2, 0])  # agr verb
        return seq, msk, st

    def gen_split(n_each: int, ood: bool, seed: int):
        sr = np.random.default_rng(seed)
        ts, ms, ss = [], [], []
        for _ in range(n_each):
            if ood:
                s, m, t = gen_dyck(sr, 5, 8, 14, 28)
            else:
                s, m, t = gen_dyck(sr, 1, 4, 4, 12)
            ts.append(np.array(s, dtype=np.uint16))
            ms.append(np.array(m, dtype=np.uint8))
            ss.append(np.array(t, dtype=np.uint8))
            if ood:
                s, m, t = gen_agr(sr, 5, 10)
            else:
                s, m, t = gen_agr(sr, 1, 4)
            ts.append(np.array(s, dtype=np.uint16))
            ms.append(np.array(m, dtype=np.uint8))
            ss.append(np.array(t, dtype=np.uint8))
        return np.concatenate(ts), np.concatenate(ms), np.concatenate(ss)

    tr, tr_m, tr_st = gen_split(4000, False, 3002)
    va, va_m, va_st = gen_split(500, False, 3003)
    ti, ti_m, ti_st = gen_split(500, False, 3004)
    to, to_m, to_st = gen_split(800, True, 3005)

    save_benchmark(
        "syntax_ood",
        {
            "family": "comp_ood",
            "vocab_size": V,
            "unit": "token",
            "bytes_per_token": 1.0,
            "reset_on_eos": True,
            "eos_id": EOS,
            "subtasks": {"1": "dyck4_close", "2": "sv_agreement"},
            "description": "Dyck-4 nested brackets (OOD depth 5-8 vs train 1-4) + S-V agreement with 70% opposite-number attractors (OOD 5-10 vs train 1-4 distractors).",
            "anti_cheat": "OOD strictly exceeds max training depth (Dyck) and max distractor count (agreement).",
        },
        {"train": tr, "val": va, "test_id": ti, "test_ood": to},
        {"train": tr_m, "val": va_m, "test_id": ti_m, "test_ood": to_m},
        {"train": tr_st, "val": va_st, "test_id": ti_st, "test_ood": to_st},
    )


def build_morph_ood():
    """
    Task D: Character-level Novel Word & Morphological Generalization.
    Vocab:
      0..25: 'a'..'z'
      26   : ' '
      27   : '|' (separator)
      28   : marker codes? Wait — keep raw characters only! So marker words are letters:
             "pl", "ps", "pr", "ag" (or single marker chars? Using words "pl", "ps", "pr", "ag" keeps pure char stream!)
      28   : EOS
      Total V = 29

    Format: "<stem> | <tag> <inflected> EOS"
      tags:
        "pl" -> plural
        "ps" -> past
        "pr" -> progressive
        "ag" -> agent
      Phonological rules determined by final consonant of stem:
        ends in {t, d, k, p}: pl=+s,  ps=+ed,   pr=+ing,   ag=+er
        ends in {s, x, z}   : pl=+es, ps=+ed,   pr=+ing,   ag=+er
        ends in {n, m, l, r}: pl=+s,  ps=+Xed,  pr=+Xing,  ag=+Xer  (consonant doubling!)

    Stems: 240 distinct pronounceable CVCVC/CVCV stems (length 4-6).
      - 160 train_full stems (seen with all 4 tags in train)
      - 40  train_partial stems (seen with only {pl, ps} in train; {pr, ag} are held-out OOD!)
      - 40  novel_ood stems (NEVER seen in train at all! Tested with all 4 tags in test_ood!)
    Scored mask: every character of `<inflected>` AND the trailing EOS (so stopping length is scored too!).
    Oracle entropy on scored slots = 0.0 bits/char!
    """
    CHARS = "abcdefghijklmnopqrstuvwxyz |"
    C2I = {c: i for i, c in enumerate(CHARS)}
    EOS = 28
    V = 29

    ONSETS = ["b", "c", "d", "f", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "z"]
    VOWELS = ["a", "e", "i", "o", "u"]
    CODAS_0 = ["t", "d", "k", "p"]
    CODAS_1 = ["s", "x", "z"]
    CODAS_2 = ["n", "m", "l", "r"]
    CODA_GROUPS = [CODAS_0, CODAS_1, CODAS_2]

    rng = np.random.default_rng(4001)
    stems = []
    seen = set()
    # 80 stems per phonological class = 240 stems total
    for grp in CODA_GROUPS:
        while sum(1 for s in stems if s[-1] in grp) < 80:
            n_syl = int(rng.choice([2, 3], p=[0.7, 0.3]))
            w = ""
            for _ in range(n_syl):
                w += ONSETS[int(rng.integers(len(ONSETS)))]
                w += VOWELS[int(rng.integers(len(VOWELS)))]
            # Avoid accidentally matching wrong coda before adding final
            w += grp[int(rng.integers(len(grp)))]
            if w not in seen and 4 <= len(w) <= 7:
                seen.add(w)
                stems.append(w)

    def inflect(stem: str, tag: str) -> str:
        c = stem[-1]
        if c in CODAS_0:
            return stem + {"pl": "s", "ps": "ed", "pr": "ing", "ag": "er"}[tag]
        if c in CODAS_1:
            return stem + {"pl": "es", "ps": "ed", "pr": "ing", "ag": "er"}[tag]
        if c in CODAS_2:
            return stem + {"pl": "s", "ps": c + "ed", "pr": c + "ing", "ag": c + "er"}[tag]
        raise ValueError(stem)

    # Shuffle stems deterministically preserving class balance
    train_full, train_part, novel_ood = [], [], []
    for gi, grp in enumerate(CODA_GROUPS):
        gs = [s for s in stems if s[-1] in grp]
        perm = rng.permutation(len(gs))
        gs = [gs[i] for i in perm]
        train_full.extend(gs[:52])    # 156
        train_part.extend(gs[52:66])  # 42
        novel_ood.extend(gs[66:80])   # 42

    def encode_pairs(pairs: List[Tuple[str, str, int]], repeat: int, split_rng: np.random.Generator):
        toks, masks, subs = [], [], []
        for _ in range(repeat):
            order = split_rng.permutation(len(pairs))
            for idx in order:
                stem, tag, sub = pairs[idx]
                infl = inflect(stem, tag)
                prefix = f"{stem} | {tag} "
                seq = [C2I[ch] for ch in prefix] + [C2I[ch] for ch in infl] + [EOS]
                msk = [0] * len(prefix) + [1] * (len(infl) + 1)
                st = [0] * len(prefix) + [sub] * (len(infl) + 1)
                toks.append(np.array(seq, dtype=np.uint16))
                masks.append(np.array(msk, dtype=np.uint8))
                subs.append(np.array(st, dtype=np.uint8))
        return np.concatenate(toks), np.concatenate(masks), np.concatenate(subs)

    ALL_TAGS = ["pl", "ps", "pr", "ag"]
    tr_pairs = [(s, t, 1) for s in train_full for t in ALL_TAGS] + [(s, t, 1) for s in train_part for t in ["pl", "ps"]]
    va_pairs = [(s, t, 1) for s in train_full[:30] for t in ALL_TAGS]
    ti_pairs = [(s, t, 1) for s in train_full[30:70] for t in ALL_TAGS]
    # OOD: subtask 1 = seen stem + unseen tag, subtask 2 = completely unseen stem!
    to_pairs = [(s, t, 1) for s in train_part for t in ["pr", "ag"]] + [(s, t, 2) for s in novel_ood for t in ALL_TAGS]

    # Anti-cheat check
    tr_pair_set = {(s, t) for s, t, _ in tr_pairs}
    to_pair_set = {(s, t) for s, t, _ in to_pairs}
    assert len(tr_pair_set & to_pair_set) == 0
    tr_stem_set = {s for s, _, _ in tr_pairs}
    novel_set = {s for s, _, sub in to_pairs if sub == 2}
    assert len(tr_stem_set & novel_set) == 0

    tr, tr_m, tr_st = encode_pairs(tr_pairs, 12, np.random.default_rng(4002))   # ~8.5K examples, ~170K chars
    va, va_m, va_st = encode_pairs(va_pairs, 4, np.random.default_rng(4003))
    ti, ti_m, ti_st = encode_pairs(ti_pairs, 4, np.random.default_rng(4004))
    to, to_m, to_st = encode_pairs(to_pairs, 4, np.random.default_rng(4005))    # ~1K OOD examples

    save_benchmark(
        "morph_ood",
        {
            "family": "comp_ood",
            "vocab_size": V,
            "unit": "char",
            "bytes_per_token": 1.0,
            "reset_on_eos": True,
            "eos_id": EOS,
            "oracle_bpt_scored": 0.0,
            "subtasks": {"1": "heldout_tag_seen_stem", "2": "novel_stem"},
            "description": "Character-level phonological inflection (plural/past/prog/agent with consonant doubling & +es rules). OOD tests both held-out tags and 100% novel stems.",
            "anti_cheat": "Verified 0 overlap on (stem, tag) pairs and 0 overlap on novel stems between train and test_ood.",
        },
        {"train": tr, "val": va, "test_id": ti, "test_ood": to},
        {"train": tr_m, "val": va_m, "test_id": ti_m, "test_ood": to_m},
        {"train": tr_st, "val": va_st, "test_id": ti_st, "test_ood": to_st},
        extra_files={"vocab.json": {"chars": CHARS, "eos_id": EOS}},
    )


def main():
    print("Building real byte benchmarks...")
    res = build_real_byte_benchmarks()
    print("Building real BPE benchmarks...")
    build_real_bpe_benchmarks(*res)
    print("Building comp_ood benchmarks...")
    build_svo_comp()
    build_induction_ood()
    build_syntax_ood()
    build_morph_ood()
    print("Done!")


if __name__ == "__main__":
    main()
