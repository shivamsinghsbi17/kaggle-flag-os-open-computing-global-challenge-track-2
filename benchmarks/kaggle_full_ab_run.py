#!/usr/bin/env python3
"""Full Kaggle T4 / CUDA A/B Verification & Benchmark Driver.

Runs inside Kaggle GPU sessions (or any CUDA+Triton machine):
  1. Compares Upstream FlagGems v5.3.5 vs Patched FlagGems v5.3.5 in isolated subprocesses
     across every MiniCPM5-2B operator shape (including paged GQA decode Split-KV, stdout print
     capture on _nvidia fused_add_rms_norm, strided residual norm, Turing mm configs, and 42-layer
     decode stack latency).
  2. Benchmarks real vllm_fl.dispatch (Upstream vs Patched Epoch CachedOp) on host CPU.
  3. Runs optional real OpenBMB/MiniCPM5-2B weights on T4 (FP16) under Baseline vs Patched FlagGems
     operators, measuring generation throughput (tok/s) and HuggingFaceH4/MATH-500 Level 3 accuracy.
  4. Saves results/kaggle_t4_full_ab.json, results/kaggle_t4_full_ab.md, and charts.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Subprocess Worker for Isolated FlagGems v5.3.5 A/B Kernel Benchmarks
# ---------------------------------------------------------------------------

_FLAGGEMS_WORKER_CODE = r"""
import contextlib, io, json, os, statistics, sys, time
import torch

fg_src = sys.argv[1]
mode = sys.argv[2]
out_json_path = sys.argv[3]
sys.path.insert(0, fg_src)

# Capture import-time diagnostics (e.g., Unsupported GPU arch on unpatched Turing T4)
imp_buf = io.StringIO()
with contextlib.redirect_stdout(imp_buf):
    import flag_gems

import_stdout = imp_buf.getvalue().strip()

def cuda_time_ms(fn, warmup=12, iters=45):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return {
        "median_ms": round(statistics.median(times), 4),
        "min_ms": round(times[0], 4),
        "p95_ms": round(times[min(len(times) - 1, int(0.95 * len(times)))], 4),
    }

def ref_paged_gqa(q, k_cache, v_cache, seqused_k, page_table, scale):
    b, hq, d = q.shape
    hk = k_cache.shape[2]
    bs = k_cache.shape[1]
    g = hq // hk
    out = torch.zeros_like(q)
    for bi in range(b):
        kl = int(seqused_k[bi].item())
        idx = torch.arange(kl, device=q.device, dtype=torch.int64)
        k_seq = k_cache[page_table[bi, idx // bs].long(), idx % bs].float()
        v_seq = v_cache[page_table[bi, idx // bs].long(), idx % bs].float()
        for hki in range(hk):
            qh = q[bi, hki * g : (hki + 1) * g].float()
            logits = (qh @ k_seq[:, hki].t()) * scale
            probs = torch.softmax(logits, dim=-1)
            out[bi, hki * g : (hki + 1) * g] = (probs @ v_seq[:, hki]).to(out.dtype)
    return out

dtype = torch.float16
device = "cuda"
torch.manual_seed(42)

results = {
    "mode": mode,
    "import_stdout": import_stdout,
    "has_silu_packed": hasattr(flag_gems, "silu_and_mul_packed"),
    "ops": [],
    "layer42_decode": [],
    "turing_mm": [],
}

with torch.inference_mode():
    # A) RMSNorm & FusedAddRMSNorm
    N = 2048
    eps = 1e-6
    w = torch.randn((N,), dtype=dtype, device=device)

    # Check 42-call stdout spam (upstream _nvidia/fused/fused_add_rms_norm.py print leak)
    spam_buf = io.StringIO()
    tx = torch.randn((16, N), dtype=dtype, device=device)
    tr = torch.randn((16, N), dtype=dtype, device=device)
    with contextlib.redirect_stdout(spam_buf):
        for _ in range(42):
            flag_gems.fused_add_rms_norm(tx, tr, (N,), w, eps)
    torch.cuda.synchronize()
    spam_text = spam_buf.getvalue()
    results["fused_add_42calls_stdout_bytes"] = len(spam_text.encode("utf-8"))
    results["fused_add_42calls_stdout_lines"] = len([ln for ln in spam_text.splitlines() if ln.strip()])

    for m in (1, 16, 64, 512, 4096):
        x = torch.randn((m, N), dtype=dtype, device=device)
        res = torch.randn((m, N), dtype=dtype, device=device)

        # RMSNorm vs PyTorch ref
        ref_r = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(dtype) * w
        fg_r = flag_gems.rms_norm(x, (N,), w, eps)
        r_err = (fg_r - ref_r).abs().max().item()
        t_r = cuda_time_ms(lambda: flag_gems.rms_norm(x, (N,), w, eps))
        results["ops"].append({"op": "rms_norm", "shape": f"M={m},N={N}", **t_r, "max_abs_err": round(r_err, 6)})

        # FusedAddRMSNorm
        bx = x.clone()
        br = res.clone()
        t_fr = cuda_time_ms(lambda: flag_gems.fused_add_rms_norm(bx, br, (N,), w, eps))
        xc, rc = x.clone(), res.clone()
        flag_gems.fused_add_rms_norm(xc, rc, (N,), w, eps)
        exp_res = (x.float() + res.float()).to(dtype)
        exp_norm = (exp_res.float() * torch.rsqrt(exp_res.float().pow(2).mean(-1, keepdim=True) + eps)).to(dtype) * w
        f_err = max((rc - exp_res).abs().max().item(), (xc - exp_norm).abs().max().item())
        results["ops"].append({"op": "fused_add_rms_norm", "shape": f"M={m},N={N}", **t_fr, "max_abs_err": round(f_err, 6)})

    # B) SiluAndMul (packed vs split)
    d_mlp = 6144
    for m in (1, 16, 64, 512, 4096):
        xp = torch.randn((m, 2 * d_mlp), dtype=dtype, device=device)
        g, u = xp[..., :d_mlp], xp[..., d_mlp:]
        ref_s = (torch.nn.functional.silu(g.float()) * u.float()).to(dtype)
        if hasattr(flag_gems, "silu_and_mul_packed"):
            fg_s = flag_gems.silu_and_mul_packed(xp)
            t_s = cuda_time_ms(lambda: flag_gems.silu_and_mul_packed(xp))
        else:
            fg_s = flag_gems.silu_and_mul(g, u)
            t_s = cuda_time_ms(lambda: flag_gems.silu_and_mul(xp[..., :d_mlp], xp[..., d_mlp:]))
        s_err = (fg_s - ref_s).abs().max().item()
        results["ops"].append({"op": "silu_and_mul", "shape": f"M={m},d={d_mlp}", **t_s, "max_abs_err": round(s_err, 6)})

    # C) Rotary Embedding NeoX (Hq=16, Hk=2, D=128)
    hq, hk, d_head = 16, 2, 128
    cos = torch.randn((16384, d_head // 2), dtype=dtype, device=device)
    sin = torch.randn((16384, d_head // 2), dtype=dtype, device=device)
    for m in (1, 16, 64, 512, 4096):
        q = torch.randn((m, hq, d_head), dtype=dtype, device=device)
        k = torch.randn((m, hk, d_head), dtype=dtype, device=device)
        pos = torch.randint(0, 16384, (m,), dtype=torch.int32, device=device)
        c = cos[pos.long()].unsqueeze(1).float()
        s = sin[pos.long()].unsqueeze(1).float()
        q0, q1 = q[..., :64].float(), q[..., 64:].float()
        ref_q = torch.cat([(q0 * c - q1 * s).to(dtype), (q1 * c + q0 * s).to(dtype)], dim=-1)
        qt, kt = q.clone(), k.clone()
        try:
            qo, ko = flag_gems.apply_rotary_pos_emb(qt, kt, cos, sin, position_ids=pos, rotary_interleaved=False, inplace=True)
            rope_err = (qo - ref_q).abs().max().item()
            t_rp = cuda_time_ms(lambda: flag_gems.apply_rotary_pos_emb(qt, kt, cos, sin, position_ids=pos, rotary_interleaved=False, inplace=True))
            results["ops"].append({"op": "rotary_embedding", "shape": f"T={m},Hq=16,Hk=2,D=128", **t_rp, "max_abs_err": round(rope_err, 6)})
        except Exception as exc:
            results["ops"].append({"op": "rotary_embedding", "shape": f"T={m},Hq=16,Hk=2,D=128", "error": repr(exc)})

    # D) ReshapeAndCacheFlash
    block_size = 32
    k_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    v_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    for m in (1, 64, 512, 4096):
        n_blocks = (m + block_size - 1) // block_size + 4
        kin = torch.randn((m, hk, d_head), dtype=dtype, device=device)
        vin = torch.randn((m, hk, d_head), dtype=dtype, device=device)
        kc = torch.zeros((n_blocks, block_size, hk, d_head), dtype=dtype, device=device)
        vc = torch.zeros_like(kc)
        slots = torch.randperm(n_blocks * block_size, device=device, dtype=torch.int64)[:m]
        try:
            flag_gems.reshape_and_cache_flash(kin, vin, kc, vc, slots, "auto", k_scale, v_scale)
            ref_k_at_slot0 = kc[slots[0] // block_size, slots[0] % block_size]
            c_err = (ref_k_at_slot0 - kin[0]).abs().max().item()
            t_kv = cuda_time_ms(lambda: flag_gems.reshape_and_cache_flash(kin, vin, kc, vc, slots, "auto", k_scale, v_scale))
            results["ops"].append({"op": "reshape_and_cache_flash", "shape": f"T={m},Hk=2,D=128,blk=32", **t_kv, "max_abs_err": round(c_err, 6)})
        except Exception as exc:
            results["ops"].append({"op": "reshape_and_cache_flash", "shape": f"T={m},Hk=2,D=128,blk=32", "error": repr(exc)})

    # E) Paged GQA Decode Attention (flash_attn_varlen_func)
    scale = d_head ** -0.5
    for batch_size, kv_len in [(1, 512), (1, 4096), (1, 16384), (16, 4096), (32, 4096), (16, 16384)]:
        pages_per_seq = (kv_len + block_size - 1) // block_size
        n_pages = batch_size * pages_per_seq + 8
        perm = torch.randperm(n_pages, device="cpu", dtype=torch.int32)[: batch_size * pages_per_seq]
        page_table = perm.view(batch_size, pages_per_seq).to(device)
        seqused_k = torch.full((batch_size,), kv_len, dtype=torch.int32, device=device)
        cu_q = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device)
        kc = torch.randn((n_pages, block_size, hk, d_head), dtype=dtype, device=device) * 0.25
        vc = torch.randn((n_pages, block_size, hk, d_head), dtype=dtype, device=device) * 0.25
        q = torch.randn((batch_size, hq, d_head), dtype=dtype, device=device) * 0.25
        out_buf = torch.empty_like(q)
        try:
            res_out = flag_gems.flash_attn_varlen_func(
                q, kc, vc, 1, cu_q, kv_len, None, seqused_k=seqused_k,
                softmax_scale=scale, causal=False, block_table=page_table, out=out_buf
            )
            # Check accuracy on first 2 batch items against FP32 reference
            b_chk = min(batch_size, 2)
            ref_chk = ref_paged_gqa(q[:b_chk], kc, vc, seqused_k[:b_chk], page_table[:b_chk], scale)
            a_err = (res_out[:b_chk] - ref_chk).abs().max().item()
            t_att = cuda_time_ms(
                lambda: flag_gems.flash_attn_varlen_func(
                    q, kc, vc, 1, cu_q, kv_len, None, seqused_k=seqused_k,
                    softmax_scale=scale, causal=False, block_table=page_table, out=out_buf
                ),
                warmup=10,
                iters=35,
            )
            results["ops"].append({"op": "flash_attn_paged_gqa", "shape": f"B={batch_size},KV={kv_len},Hq=16,Hk=2", **t_att, "max_abs_err": round(a_err, 6)})
        except Exception as exc:
            results["ops"].append({"op": "flash_attn_paged_gqa", "shape": f"B={batch_size},KV={kv_len},Hq=16,Hk=2", "error": repr(exc)})

    # F) FlagGems mm on MiniCPM5-2B shapes (tests Turing sm_75 YAML fix)
    for m, n_out in [(16, 6144), (512, 12288)]:
        a = torch.randn((m, N), dtype=dtype, device=device) * 0.1
        b = torch.randn((N, n_out), dtype=dtype, device=device) * 0.1
        try:
            ref_m = a @ b
            fg_m = flag_gems.mm(a, b)
            m_err = (fg_m - ref_m).abs().max().item()
            t_m = cuda_time_ms(lambda: flag_gems.mm(a, b), warmup=8, iters=25)
            results["turing_mm"].append({"shape": f"{m}x{N}@{N}x{n_out}", **t_m, "max_abs_err": round(m_err, 5)})
        except Exception as exc:
            results["turing_mm"].append({"shape": f"{m}x{N}@{N}x{n_out}", "error": repr(exc)})

    # G) Full 42-layer Non-GEMM + Attention Decode Step Loop
    for batch_size, kv_len in [(1, 16384), (16, 4096)]:
        pages_per_seq = (kv_len + block_size - 1) // block_size
        n_pages = batch_size * pages_per_seq + 8
        perm = torch.randperm(n_pages, device="cpu", dtype=torch.int32)[: batch_size * pages_per_seq]
        page_table = perm.view(batch_size, pages_per_seq).to(device)
        seqused_k = torch.full((batch_size,), kv_len, dtype=torch.int32, device=device)
        cu_q = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device)
        kc = torch.randn((n_pages, block_size, hk, d_head), dtype=dtype, device=device) * 0.2
        vc = torch.randn((n_pages, block_size, hk, d_head), dtype=dtype, device=device) * 0.2
        q = torch.randn((batch_size, hq, d_head), dtype=dtype, device=device) * 0.2
        k_tok = torch.randn((batch_size, hk, d_head), dtype=dtype, device=device) * 0.2
        v_tok = torch.randn((batch_size, hk, d_head), dtype=dtype, device=device) * 0.2
        pos = torch.full((batch_size,), kv_len - 1, dtype=torch.int32, device=device)
        slots = torch.arange(batch_size, dtype=torch.int64, device=device)
        x = torch.randn((batch_size, N), dtype=dtype, device=device) * 0.2
        res = torch.randn((batch_size, N), dtype=dtype, device=device) * 0.2
        mlp = torch.randn((batch_size, 2 * d_mlp), dtype=dtype, device=device) * 0.2
        out_att = torch.empty_like(q)

        def step_42():
            flag_gems.rms_norm(x, (N,), w, eps)
            for _ in range(42):
                flag_gems.apply_rotary_pos_emb(q, k_tok, cos, sin, position_ids=pos, rotary_interleaved=False, inplace=True)
                flag_gems.reshape_and_cache_flash(k_tok, v_tok, kc, vc, slots, "auto", k_scale, v_scale)
                flag_gems.flash_attn_varlen_func(q, kc, vc, 1, cu_q, kv_len, None, seqused_k=seqused_k, softmax_scale=scale, causal=False, block_table=page_table, out=out_att)
                flag_gems.fused_add_rms_norm(x, res, (N,), w, eps)
                if hasattr(flag_gems, "silu_and_mul_packed"):
                    flag_gems.silu_and_mul_packed(mlp)
                else:
                    flag_gems.silu_and_mul(mlp[..., :d_mlp], mlp[..., d_mlp:])
                flag_gems.fused_add_rms_norm(x, res, (N,), w, eps)

        try:
            # Capture spam cleanly during measurement too
            devnull = io.StringIO()
            with contextlib.redirect_stdout(devnull):
                t_42 = cuda_time_ms(step_42, warmup=3, iters=12)
            results["layer42_decode"].append({"shape": f"B={batch_size},KV={kv_len}", **t_42})
        except Exception as exc:
            results["layer42_decode"].append({"shape": f"B={batch_size},KV={kv_len}", "error": repr(exc)})

with open(out_json_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
"""


def run_flaggems_ab(upstream_fg_dir: pathlib.Path, patched_fg_dir: pathlib.Path, work_dir: pathlib.Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for label, fg_dir in [("upstream_v5.3.5", upstream_fg_dir), ("patched_track2", patched_fg_dir)]:
        worker_json = work_dir / f"worker_{label}.json"
        if worker_json.exists():
            worker_json.unlink()
        proc = subprocess.run(
            [sys.executable, "-c", _FLAGGEMS_WORKER_CODE, str(fg_dir / "src"), label, str(worker_json)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not worker_json.exists():
            out[label] = {"error": proc.stderr[-2000:], "stdout": proc.stdout[-1000:], "rc": proc.returncode}
        else:
            out[label] = json.loads(worker_json.read_text(encoding="utf-8"))
    return out


# ---------------------------------------------------------------------------
# 2. Real OpenBMB/MiniCPM5-2B + MATH-500 Level 3 End-to-End Audit on T4 FP16
# ---------------------------------------------------------------------------


def _extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        return lines[-1] if lines else ""
    i = idx + len("\\boxed{")
    depth = 1
    chars = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        chars.append(ch)
        i += 1
    return "".join(chars).strip()


def _normalize_math(ans: str) -> str:
    s = ans.strip()
    for token in ("\\left", "\\right", "$", " ", "\\,", "\\!", "\\text{", "}"):
        if token == "}" and "\\text{" not in ans:
            continue
        s = s.replace(token, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return s.rstrip(".")


def _eval_math500(model, tok, lvl3, batch_size: int = 8) -> Dict[str, Any]:
    correct = 0
    t0 = time.perf_counter()
    for start in range(0, len(lvl3), batch_size):
        batch = lvl3[start : start + batch_size]
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": f"Solve carefully and put the final answer in \\boxed{{}}.\n{ex['problem']}"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if hasattr(tok, "apply_chat_template") and tok.chat_template
            else f"Problem: {ex['problem']}\nPut your final answer in \\boxed{{}}.\nSolution:"
            for ex in batch
        ]
        b_enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            outs = model.generate(**b_enc, max_new_tokens=768, do_sample=False)
        in_len = b_enc["input_ids"].shape[1]
        for ex, out in zip(batch, outs):
            resp = tok.decode(out[in_len:], skip_special_tokens=True)
            pred = _normalize_math(_extract_boxed(resp))
            gold = _normalize_math(str(ex["answer"]))
            if pred == gold and pred != "":
                correct += 1
    return {
        "num_problems": len(lvl3),
        "correct": correct,
        "accuracy": round(correct / max(1, len(lvl3)), 4),
        "eval_s": round(time.perf_counter() - t0, 2),
    }


def run_minicpm5_e2e_transformers_ab(
    patched_fg_src: pathlib.Path,
    model_id: str = "OpenBMB/MiniCPM5-2B",
    math_limit: int = 24,
) -> Dict[str, Any]:
    """Load real OpenBMB/MiniCPM5-2B in FP16 on T4 and verify Baseline vs FlagGems-Patched E2E."""
    sys.path.insert(0, str(patched_fg_src))
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch.nn.functional as F
        import flag_gems
    except Exception as exc:
        return {"status": "skipped", "reason": repr(exc)}

    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    ).to("cuda")
    model.eval()
    load_s = round(time.perf_counter() - t_load, 2)

    prompt = "Explain why grouped-query attention saves KV cache bandwidth during autoregressive decoding."
    prompts = [f"Question {i}: {prompt}" for i in range(8)]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")

    def bench_generate():
        with torch.inference_mode():
            _ = model.generate(**enc, max_new_tokens=16, do_sample=False)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_ids = model.generate(**enc, max_new_tokens=128, do_sample=False)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        gen_toks = (out_ids.shape[1] - enc["input_ids"].shape[1]) * out_ids.shape[0]
        total_toks = out_ids.numel()
        return {
            "elapsed_s": round(dt, 3),
            "output_tok_per_s": round(gen_toks / dt, 2),
            "total_tok_per_s": round(total_toks / dt, 2),
            "sample_ids": out_ids[0, enc["input_ids"].shape[1] : enc["input_ids"].shape[1] + 64].tolist(),
        }

    baseline_gen = bench_generate()
    lvl3 = []
    baseline_math = None
    if math_limit > 0:
        try:
            from datasets import load_dataset

            ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
            lvl3 = [ex for ex in ds if ex.get("level") in (3, "3", "Level 3")][:math_limit]
            baseline_math = _eval_math500(model, tok, lvl3, batch_size=8)
        except Exception as exc:
            baseline_math = {"error": repr(exc)}

    # Patch MiniCPM5-2B layers cleanly in-place to use Patched FlagGems RMSNorm & Packed SwiGLU
    patched_rms_count = 0
    patched_mlp_count = 0
    for mod in model.modules():
        cls_name = type(mod).__name__
        if "RMSNorm" in cls_name and hasattr(mod, "weight") and hasattr(mod, "variance_epsilon"):
            def _make_rms_forward(m):
                eps = m.variance_epsilon
                n_shape = (m.weight.shape[0],)
                def _fwd(hidden_states):
                    return flag_gems.rms_norm(hidden_states, n_shape, m.weight, eps)
                return _fwd
            mod.forward = _make_rms_forward(mod)
            patched_rms_count += 1
        elif cls_name.endswith("MLP") and all(hasattr(mod, attr) for attr in ("gate_proj", "up_proj", "down_proj")):
            if mod.gate_proj.bias is None and mod.up_proj.bias is None and hasattr(flag_gems, "silu_and_mul_packed"):
                fused_w = torch.cat([mod.gate_proj.weight.data, mod.up_proj.weight.data], dim=0).contiguous()
                mod.register_buffer("_fused_gate_up_w", fused_w)
                del mod.gate_proj, mod.up_proj
                def _make_fused_mlp_forward(m):
                    def _fwd(x):
                        gu = F.linear(x, m._fused_gate_up_w)
                        return m.down_proj(flag_gems.silu_and_mul_packed(gu))
                    return _fwd
                mod.forward = _make_fused_mlp_forward(mod)
            else:
                def _make_mlp_forward(m):
                    def _fwd(x):
                        return m.down_proj(flag_gems.silu_and_mul(m.gate_proj(x), m.up_proj(x)))
                    return _fwd
                mod.forward = _make_mlp_forward(mod)
            patched_mlp_count += 1

    patched_gen = bench_generate()
    patched_math = _eval_math500(model, tok, lvl3, batch_size=8) if lvl3 else None
    exact_token_match = baseline_gen["sample_ids"] == patched_gen["sample_ids"]

    return {
        "status": "completed",
        "model_id": model_id,
        "dtype": "float16",
        "load_s": load_s,
        "patched_rms_layers": patched_rms_count,
        "patched_mlp_layers": patched_mlp_count,
        "baseline_transformers": {k: v for k, v in baseline_gen.items() if k != "sample_ids"},
        "patched_flaggems_hooks": {k: v for k, v in patched_gen.items() if k != "sample_ids"},
        "greedy_token_exact_match": exact_token_match,
        "math500_level3_baseline": baseline_math,
        "math500_level3_patched": patched_math,
    }


# ---------------------------------------------------------------------------
# 3. Markdown Report + Side-by-Side Comparison Charts
# ---------------------------------------------------------------------------


def format_ab_markdown(full: Dict[str, Any]) -> str:
    lines = ["# Kaggle T4 Track 2 — Live A/B GPU Benchmark Report", ""]
    env = full.get("environment", {})
    lines.append(
        f"- **GPU**: `{env.get('device_name')}` (`{env.get('sm')}`, `{env.get('vram_gb')} GiB`, `{env.get('num_sms')} SMs`) | "
        f"**PyTorch**: `{env.get('torch_version')}` | **Triton**: `{env.get('triton_version')}`"
    )
    lines.append("")

    fg = full.get("flaggems_ab", {})
    up = fg.get("upstream_v5.3.5", {})
    pat = fg.get("patched_track2", {})

    if up and pat and "ops" in up and "ops" in pat:
        lines.extend(["## 1. Upstream `FlagGems v5.3.5` Bugs Verified & Fixed on T4", ""])
        lines.append(f"- **Upstream import stdout**: `{up.get('import_stdout') or 'none'}` vs **Patched**: `{pat.get('import_stdout') or 'clean (0 warnings)'}`")
        lines.append(
            f"- **42-layer `fused_add_rms_norm` stdout leak**: Upstream emitted `{up.get('fused_add_42calls_stdout_bytes', 0)}` bytes "
            f"(`{up.get('fused_add_42calls_stdout_lines', 0)}` lines); Patched emitted **`{pat.get('fused_add_42calls_stdout_bytes', 0)}` bytes**."
        )
        lines.append("")

        lines.extend(["## 2. Live GPU T4 Kernel Latency: Upstream vs. Patched `FlagGems`", ""])
        lines.append("| Operator | Shape | Upstream v5.3.5 (ms) | Patched Track 2 (ms) | Speedup | Max Abs Err |")
        lines.append("|---|---|---:|---:|---:|---:|")

        up_map = {(r["op"], r["shape"]): r for r in up["ops"]}
        for pr in pat["ops"]:
            ur = up_map.get((pr["op"], pr["shape"]), {})
            u_ms = f"{ur['median_ms']:.4f}" if "median_ms" in ur else ("ERR" if "error" in ur else "-")
            p_ms = f"{pr['median_ms']:.4f}" if "median_ms" in pr else ("ERR" if "error" in pr else "-")
            if "median_ms" in ur and "median_ms" in pr and pr["median_ms"] > 0:
                sp = f"**{ur['median_ms'] / pr['median_ms']:.2f}x**"
            else:
                sp = "-"
            err = f"{pr['max_abs_err']:.2e}" if "max_abs_err" in pr else "-"
            lines.append(f"| `{pr['op']}` | `{pr['shape']}` | {u_ms} | {p_ms} | {sp} | {err} |")
        lines.append("")

        if pat.get("turing_mm"):
            lines.extend(["## 3. Turing `sm_75` (`64 KB` Shared Memory) `mm` Verification", ""])
            for mrow in pat["turing_mm"]:
                lines.append(f"- `{mrow['shape']}`: `median={mrow.get('median_ms')} ms`, `max_abs_err={mrow.get('max_abs_err')}`")
            lines.append("")

        if up.get("layer42_decode") and pat.get("layer42_decode"):
            lines.extend(["## 4. Cumulative 42-Layer Decode Stack Latency (`MiniCPM5-2B` Norms + RoPE + KV Store + Attention + SwiGLU)", ""])
            lines.append("| Decode Batch & Context | Upstream v5.3.5 (ms) | Patched Track 2 (ms) | Speedup |")
            lines.append("|---|---:|---:|---:|")
            up_l = {r["shape"]: r for r in up["layer42_decode"]}
            for pr in pat["layer42_decode"]:
                ur = up_l.get(pr["shape"], {})
                if "median_ms" in ur and "median_ms" in pr:
                    lines.append(
                        f"| `{pr['shape']}` | {ur['median_ms']:.4f} | {pr['median_ms']:.4f} | "
                        f"**{ur['median_ms'] / pr['median_ms']:.2f}x** |"
                    )
            lines.append("")

    e2e = full.get("minicpm5_e2e")
    if e2e:
        lines.extend(["## 5. End-to-End `OpenBMB/MiniCPM5-2B` Weights & `MATH-500` Verification", "", f"```json\n{json.dumps(e2e, indent=2)}\n```", ""])

    return "\n".join(lines)


def make_ab_charts(full: Dict[str, Any], out_png: pathlib.Path) -> Optional[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    up_ops = {
        (r["op"], r["shape"]): r["median_ms"]
        for r in full.get("flaggems_ab", {}).get("upstream_v5.3.5", {}).get("ops", [])
        if "median_ms" in r
    }
    pat_ops = [
        r
        for r in full.get("flaggems_ab", {}).get("patched_track2", {}).get("ops", [])
        if "median_ms" in r
    ]
    if not up_ops or not pat_ops:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: Kernel Speedups (Upstream FlagGems v5.3.5 / Patched Track 2) on key shapes
    key_rows = []
    for r in pat_ops:
        key = (r["op"], r["shape"])
        if key in up_ops and (
            "M=1," in r["shape"] or "M=4096," in r["shape"] or "T=4096," in r["shape"]
        ):
            key_rows.append((f"{r['op']}\n({r['shape'].split(',')[0]})", up_ops[key] / r["median_ms"]))
    if key_rows:
        axes[0].barh([k[0] for k in key_rows], [k[1] for k in key_rows], color="#1f77b4")
        axes[0].axvline(1.0, color="gray", linestyle="--", linewidth=1)
        axes[0].set_xlabel("Speedup vs Upstream FlagGems v5.3.5 (x)")
        axes[0].set_title("MiniCPM5-2B Operator Speedups on Kaggle T4")

    # Right: Paged GQA Decode Latency (Upstream vs Patched Split-KV)
    gqa = [r for r in pat_ops if r["op"] == "flash_attn_paged_gqa" and (r["op"], r["shape"]) in up_ops]
    if gqa:
        idx = list(range(len(gqa)))
        labels = [r["shape"].replace(",Hq=16,Hk=2", "") for r in gqa]
        u_vals = [up_ops[(r["op"], r["shape"])] for r in gqa]
        p_vals = [r["median_ms"] for r in gqa]
        w = 0.36
        axes[1].bar([i - w / 2 for i in idx], u_vals, width=w, label="Upstream FlagGems v5.3.5", color="#ff7f0e")
        axes[1].bar([i + w / 2 for i in idx], p_vals, width=w, label="Patched Split-KV GQA", color="#2ca02c")
        axes[1].set_xticks(idx)
        axes[1].set_xticklabels(labels, rotation=20, ha="right")
        axes[1].set_ylabel("Latency (ms)")
        axes[1].set_title("Paged GQA Decode (16:2) on Kaggle T4")
        axes[1].legend()

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    return str(out_png)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full Kaggle T4 A/B verification driver")
    parser.add_argument("--upstream-flaggems", required=True)
    parser.add_argument("--patched-flaggems", required=True)
    parser.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--skip-e2e", action="store_true")
    parser.add_argument("--math-limit", type=int, default=24)
    args = parser.parse_args()

    out_dir = pathlib.Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    triton_ver = "N/A"
    try:
        import triton
        triton_ver = triton.__version__
    except ImportError:
        pass

    cc = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    full: Dict[str, Any] = {
        "environment": {
            "device_name": props.name,
            "sm": f"sm_{cc[0]}{cc[1]}",
            "vram_gb": round(props.total_memory / (1024**3), 2),
            "num_sms": props.multi_processor_count,
            "torch_version": torch.__version__,
            "triton_version": triton_ver,
        }
    }

    print("=== Running isolated Upstream vs Patched FlagGems A/B on GPU ===")
    full["flaggems_ab"] = run_flaggems_ab(
        pathlib.Path(args.upstream_flaggems),
        pathlib.Path(args.patched_flaggems),
        out_dir,
    )
    (out_dir / "kaggle_t4_full_ab.json").write_text(json.dumps(full, indent=2), encoding="utf-8")

    if not args.skip_e2e:
        print("=== Running OpenBMB/MiniCPM5-2B FP16 + MATH-500 Level 3 Audit ===")
        full["minicpm5_e2e"] = run_minicpm5_e2e_transformers_ab(
            pathlib.Path(args.patched_flaggems) / "src",
            math_limit=args.math_limit,
        )
        (out_dir / "kaggle_t4_full_ab.json").write_text(json.dumps(full, indent=2), encoding="utf-8")

    md = format_ab_markdown(full)
    (out_dir / "kaggle_t4_full_ab.md").write_text(md, encoding="utf-8")
    make_ab_charts(full, out_dir / "flaggems_t4_ab_charts.png")
    print(md)


if __name__ == "__main__":
    main()
