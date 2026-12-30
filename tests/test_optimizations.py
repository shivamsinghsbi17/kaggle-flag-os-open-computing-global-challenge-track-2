#!/usr/bin/env python3
"""Comprehensive verification suite for FlagOS Track 2 MiniCPM5-2B optimizations."""

from __future__ import annotations

import ast
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.minicpm5_kernels import (  # noqa: E402
    HARDWARE_PROFILES,
    MINICPM5_2B_CONFIG,
    choose_paged_decode_splits,
    estimate_decode_step_memory_traffic,
    estimate_kv_capacity,
    ref_fused_add_rms_norm,
    ref_paged_gqa_attention,
    ref_paged_gqa_decode_splitkv,
    ref_reshape_and_cache_flash,
    ref_rms_norm,
    ref_rotary_neox_2d,
    ref_silu_and_mul_packed,
)


class TestPatchIntegrity(unittest.TestCase):
    def test_all_patch_python_and_yaml_valid(self) -> None:
        patch_dirs = [REPO_ROOT / "patches/flaggems", REPO_ROOT / "patches/vllm_fl"]
        py_files = 0
        yaml_files = 0
        for d in patch_dirs:
            self.assertTrue(d.exists(), f"Missing patch dir {d}")
            for p in d.rglob("*"):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                if p.suffix == ".py":
                    ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
                    py_files += 1
                elif p.suffix in (".yaml", ".yml"):
                    data = yaml.safe_load(p.read_text(encoding="utf-8"))
                    self.assertIsNotNone(data)
                    yaml_files += 1
        self.assertEqual(py_files, 25)
        self.assertEqual(yaml_files, 1)

    def test_nvidia_print_removed_and_turing_configs_safe(self) -> None:
        nvidia_fused = (
            REPO_ROOT
            / "patches/flaggems/src/flag_gems/runtime/backend/_nvidia/fused/fused_add_rms_norm.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("print(", nvidia_fused)
        self.assertIn("fused_add_rms_norm", nvidia_fused)

        nvidia_init = (
            REPO_ROOT / "patches/flaggems/src/flag_gems/runtime/backend/_nvidia/__init__.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"7": "turing"', nvidia_init)

        turing_yaml = yaml.safe_load(
            (
                REPO_ROOT
                / "patches/flaggems/src/flag_gems/runtime/backend/_nvidia/turing/tune_configs.yaml"
            ).read_text(encoding="utf-8")
        )
        self.assertIn("mm", turing_yaml)
        for cfg in turing_yaml["mm"]:
            self.assertLessEqual(cfg.get("num_stages", 2), 2)
            self.assertNotIn("SPLIT_K", cfg.get("META", {}))

    def test_unified_git_patches_apply_cleanly(self) -> None:
        pairs = [
            (
                pathlib.Path("/tmp/upstream/FlagGems"),
                REPO_ROOT / "patches/flaggems_v5.3.5_track2.patch",
            ),
            (
                pathlib.Path("/tmp/upstream/vllm-plugin-FL"),
                REPO_ROOT / "patches/vllm_plugin_fl_s2_track2.patch",
            ),
        ]
        for upstream_dir, patch_file in pairs:
            self.assertTrue(patch_file.exists(), f"Missing patch file {patch_file}")
            if not upstream_dir.exists():
                self.skipTest(f"Upstream checkout {upstream_dir} not present")
            with tempfile.TemporaryDirectory() as tmp:
                dst = pathlib.Path(tmp) / upstream_dir.name
                shutil.copytree(upstream_dir, dst, symlinks=True)
                subprocess.run(["git", "-C", str(dst), "reset", "--hard", "-q"], check=True)
                subprocess.run(["git", "-C", str(dst), "clean", "-fdq"], check=True)
                subprocess.run(
                    ["git", "-C", str(dst), "apply", "--check", str(patch_file)],
                    check=True,
                )


class TestMiniCPM5Analytics(unittest.TestCase):
    def test_architecture_and_kv_math(self) -> None:
        cfg = MINICPM5_2B_CONFIG
        self.assertEqual(cfg.gqa_group_size, 8)
        # 2 * 42 * 2 * 128 * 2 = 43,008 bytes/token
        self.assertEqual(cfg.kv_bytes_per_token, 43008)
        self.assertGreater(cfg.approx_param_count, 2_400_000_000)
        self.assertLess(cfg.approx_param_count, 2_700_000_000)

        t4_cap = estimate_kv_capacity(HARDWARE_PROFILES["kaggle_t4"])
        c500_cap = estimate_kv_capacity(HARDWARE_PROFILES["metax_c500"])
        self.assertGreater(t4_cap["max_kv_tokens"], 150_000)
        self.assertFalse(t4_cap["exceeds_int32_kv_elements"])
        # 64 GB MetaX C500 K/V pools exceed 2^31 fp16 elements (4 GiB) -> int64 offsets needed!
        self.assertTrue(c500_cap["exceeds_int32_kv_elements"])

        traffic = estimate_decode_step_memory_traffic(batch_size=32, kv_len=16384)
        self.assertGreater(traffic["kv_read_mib"], traffic["weights_read_mib"])
        self.assertGreater(traffic["kv_fraction"], 0.70)

    def test_splitkv_heuristic_bounds(self) -> None:
        self.assertEqual(choose_paged_decode_splits(1, 2, 128, 40, 0), 1)
        self.assertEqual(choose_paged_decode_splits(0, 2, 4096, 40, 0), 1)
        # Low-occupancy B=1, Hk=2 at 16k on 40-SM T4 -> max 8 splits
        self.assertEqual(choose_paged_decode_splits(1, 2, 16384, 40, 0), 8)
        # High-batch short seq -> keeps 1 split; long seq -> splits
        self.assertEqual(choose_paged_decode_splits(64, 2, 512, 40, 0), 1)
        self.assertEqual(choose_paged_decode_splits(16, 2, 16384, 104, 0), 7)
        # Manual override respected & clamped
        self.assertEqual(choose_paged_decode_splits(1, 2, 16384, 40, 4), 4)
        self.assertEqual(choose_paged_decode_splits(1, 2, 16384, 40, 32), 8)


class TestOperatorMathematicalEquivalence(unittest.TestCase):
    def test_rms_and_fused_add_rms_norm_contiguous_and_strided(self) -> None:
        torch.manual_seed(0)
        N = MINICPM5_2B_CONFIG.hidden_size
        eps = MINICPM5_2B_CONFIG.rms_norm_eps
        w = torch.randn((N,), dtype=torch.float16)

        for M in (1, 7, 64, 300):
            x = torch.randn((M, N), dtype=torch.float16)
            r = torch.randn((M, N), dtype=torch.float16)

            # Separate reference sum + RMSNorm
            expected_res = (x.float() + r.float()).to(torch.float16)
            expected_norm = ref_rms_norm(expected_res, w, eps=eps)

            x_work = x.clone()
            r_work = r.clone()
            out_x, out_r = ref_fused_add_rms_norm(x_work, r_work, w, eps=eps)
            self.assertTrue(out_x is x_work)
            self.assertTrue(out_r is r_work)
            self.assertTrue(torch.equal(r_work, expected_res))
            self.assertLess((x_work - expected_norm).abs().max().item(), 1e-3)

        # Non-contiguous 2D row-strided slice (simulates QKV / residual slicing)
        base_x = torch.randn((33, 2 * N), dtype=torch.float16)
        base_r = torch.randn((33, 2 * N), dtype=torch.float16)
        xv = base_x[:, :N]
        rv = base_r[:, N:]
        self.assertFalse(xv.is_contiguous())
        self.assertEqual(xv.stride(-1), 1)
        canary_x = base_x[:, N:].clone()
        canary_r = base_r[:, :N].clone()
        expected_res_v = (xv.float() + rv.float()).to(torch.float16)
        expected_norm_v = ref_rms_norm(expected_res_v, w, eps=eps)
        ref_fused_add_rms_norm(xv, rv, w, eps=eps)
        self.assertLess((xv - expected_norm_v).abs().max().item(), 1e-3)
        self.assertTrue(torch.equal(rv, expected_res_v))
        # Adjacent slice columns remain untouched
        self.assertTrue(torch.equal(base_x[:, N:], canary_x))
        self.assertTrue(torch.equal(base_r[:, :N], canary_r))

    def test_silu_and_mul_packed(self) -> None:
        torch.manual_seed(1)
        for d in (128, 307, MINICPM5_2B_CONFIG.intermediate_size):
            gate = torch.randn((17, d), dtype=torch.float16)
            up = torch.randn((17, d), dtype=torch.float16)
            packed = torch.cat([gate, up], dim=-1)
            expected = (F.silu(gate.float()) * up.float()).to(torch.float16)
            actual = ref_silu_and_mul_packed(packed)
            self.assertEqual(actual.shape, (17, d))
            self.assertLess((actual - expected).abs().max().item(), 1e-3)

    def test_rotary_neox_2d_3d_and_4d(self) -> None:
        torch.manual_seed(2)
        D = MINICPM5_2B_CONFIG.head_dim
        half = D // 2
        cos = torch.randn((256, half), dtype=torch.float32)
        sin = torch.randn((256, half), dtype=torch.float32)

        q3 = torch.randn((19, 16, D), dtype=torch.float32)
        k3 = torch.randn((19, 2, D), dtype=torch.float32)
        pos = torch.randint(0, 256, (19,), dtype=torch.int64)

        oq, ok = ref_rotary_neox_2d(q3, k3, cos, sin, position_ids=pos, inplace=False)
        # Verify manual formula on explicit half-splits
        c = cos[pos].unsqueeze(1)
        s = sin[pos].unsqueeze(1)
        q_exp = torch.cat(
            [q3[..., :half] * c - q3[..., half:] * s, q3[..., half:] * c + q3[..., :half] * s],
            dim=-1,
        )
        k_exp = torch.cat(
            [k3[..., :half] * c - k3[..., half:] * s, k3[..., half:] * c + k3[..., :half] * s],
            dim=-1,
        )
        self.assertLess((oq - q_exp).abs().max().item(), 1e-6)
        self.assertLess((ok - k_exp).abs().max().item(), 1e-6)

        # In-place 4D test
        q4 = torch.randn((2, 5, 16, D), dtype=torch.float32)
        k4 = torch.randn((2, 5, 2, D), dtype=torch.float32)
        q4_clone = q4.clone()
        pos4 = torch.randint(0, 256, (2, 5), dtype=torch.int64)
        oq4, _ = ref_rotary_neox_2d(q4, k4, cos, sin, position_ids=pos4, inplace=True)
        self.assertTrue(oq4 is q4)
        self.assertGreater((q4 - q4_clone).abs().max().item(), 1e-3)

    def test_reshape_and_cache_flash_skips_negative_slots(self) -> None:
        torch.manual_seed(3)
        num_blocks, block_size, hk, d = 16, 32, 2, 128
        kc = torch.full((num_blocks, block_size, hk, d), -99.0, dtype=torch.float16)
        vc = torch.full_like(kc, -99.0)
        k = torch.randn((6, hk, d), dtype=torch.float16)
        v = torch.randn((6, hk, d), dtype=torch.float16)
        slots = torch.tensor([5, -1, 35, -1, 511, 0], dtype=torch.int64)
        ref_reshape_and_cache_flash(k, v, kc, vc, slots)

        self.assertTrue(torch.equal(kc[0, 5], k[0]))
        self.assertTrue(torch.equal(kc[1, 3], k[2]))
        self.assertTrue(torch.equal(kc[15, 31], k[4]))
        self.assertTrue(torch.equal(vc[0, 0], v[5]))
        # Sentinel check that untouched slot remained -99
        self.assertEqual(kc[0, 1].abs().max().item(), 99.0)

    def test_paged_gqa_decode_splitkv_exact_including_empty_splits(self) -> None:
        """Tests split-KV LSE combination across MiniCPM5-2B GQA (16:2), k_len=0, unaligned tails, and empty splits."""
        torch.manual_seed(4)
        block_size = 32
        hk, hq, d = 2, 16, 128
        seq_lens = [0, 1, 17, 63, 64, 65, 193, 777]
        B = len(seq_lens)
        max_len = max(seq_lens)
        max_pages = (max_len + block_size - 1) // block_size + 1
        total_pages = B * max_pages + 5

        perm = torch.randperm(total_pages, dtype=torch.int32)[: B * max_pages]
        page_table = perm.view(B, max_pages)
        seqused_k = torch.tensor(seq_lens, dtype=torch.int32)
        k_cache = torch.randn((total_pages, block_size, hk, d), dtype=torch.float32) * 0.3
        v_cache = torch.randn((total_pages, block_size, hk, d), dtype=torch.float32) * 0.3
        q = torch.randn((B, hq, d), dtype=torch.float32) * 0.3

        ref_out, ref_lse = ref_paged_gqa_attention(
            q, k_cache, v_cache, seqused_k, page_table, return_lse=True
        )
        for n_splits in (1, 2, 4, 8):
            sp_out, sp_lse = ref_paged_gqa_decode_splitkv(
                q,
                k_cache,
                v_cache,
                seqused_k,
                page_table,
                n_splits=n_splits,
                block_n=64,
                return_lse=True,
            )
            self.assertFalse(torch.isnan(sp_out).any().item(), f"NaN in output for n_splits={n_splits}")
            # k_len == 0 row must be exact zeros and -inf LSE
            self.assertEqual(sp_out[0].abs().max().item(), 0.0)
            self.assertTrue(torch.isinf(sp_lse[:, 0]).all().item())

            out_diff = (sp_out[1:] - ref_out[1:]).abs().max().item()
            lse_diff = (sp_lse[:, 1:] - ref_lse[:, 1:]).abs().max().item()
            self.assertLess(out_diff, 1e-5, f"Out diff {out_diff} for n_splits={n_splits}")
            self.assertLess(lse_diff, 1e-5, f"LSE diff {lse_diff} for n_splits={n_splits}")


class TestRealVllmFlDispatchSubprocess(unittest.TestCase):
    def test_patched_cached_op_semantics_and_ab_speedup(self) -> None:
        upstream_dir = "/tmp/upstream/vllm-plugin-FL"
        if not os.path.exists(upstream_dir):
            self.skipTest("Upstream checkout /tmp/upstream/vllm-plugin-FL not present")

        patched_script = r"""
import importlib.util, json, os, shutil, sys, tempfile, time, types

search_roots = sys.argv[1:]
pkg = types.ModuleType("vllm_fl")
pkg.__path__ = [os.path.join(r, "vllm_fl") for r in search_roots]
sys.modules["vllm_fl"] = pkg

u_stub = types.ModuleType("vllm_fl.utils")
u_stub.get_op_config = lambda name=None: None
u_stub.VENDOR_DEVICE_MAP = {}
u_stub.use_flaggems_op = lambda *a, **kw: True
sys.modules["vllm_fl.utils"] = u_stub

d_paths = [os.path.join(r, "vllm_fl", "dispatch") for r in search_roots]
b_stub = types.ModuleType("vllm_fl.dispatch.builtin_ops")
b_stub.register_builtins = lambda registry: None
sys.modules["vllm_fl.dispatch.builtin_ops"] = b_stub

init_file = next(
    os.path.join(r, "vllm_fl", "dispatch", "__init__.py")
    for r in search_roots
    if os.path.exists(os.path.join(r, "vllm_fl", "dispatch", "__init__.py"))
)
spec = importlib.util.spec_from_file_location("vllm_fl.dispatch", init_file, submodule_search_locations=d_paths)
pat = importlib.util.module_from_spec(spec)
sys.modules["vllm_fl.dispatch"] = pat
spec.loader.exec_module(pat)

mgr = pat.get_default_manager()
mgr.ensure_initialized()

resolve_calls = 0
orig_resolve = mgr._resolve_impl
def counted_resolve(op_name):
    global resolve_calls
    resolve_calls += 1
    return orig_resolve(op_name)
mgr._resolve_impl = counted_resolve

def flagos_fn(x):
    return ("flagos", x + 1)

def ref_fn(x):
    return ("ref", x + 2)

mgr.registry.register_impl(pat.OpImpl(op_name="unit_op", impl_id="default.flagos", kind=pat.BackendImplKind.DEFAULT, fn=flagos_fn, priority=150))
mgr.registry.register_impl(pat.OpImpl(op_name="unit_op", impl_id="reference.pt", kind=pat.BackendImplKind.REFERENCE, fn=ref_fn, priority=50))

cached = pat.CachedOp("unit_op")
assert cached(10) == ("flagos", 11)
assert resolve_calls == 1
for _ in range(500):
    assert cached(10) == ("flagos", 11)
assert resolve_calls == 1, f"Expected cached fast path without _resolve_impl, got {resolve_calls}"

# Policy switch via with_preference invalidates epoch cleanly
with pat.with_preference("reference"):
    assert cached(10) == ("ref", 12)
assert cached(10) == ("flagos", 11)

# IO dump active falls back cleanly to OpManager.call
dump_tmp = tempfile.mkdtemp(prefix="vllm_fl_iodump_")
try:
    pat.enable_io_dump(dump_tmp)
    assert cached(10) == ("flagos", 11)
    pat.disable_io_dump()
finally:
    shutil.rmtree(dump_tmp, ignore_errors=True)
assert cached(10) == ("flagos", 11)

# Fallback vs strict mode error handling
mgr.clear_failed_impls()
def bad_vendor(x):
    raise RuntimeError("boom")
mgr.registry.register_impl(pat.OpImpl(op_name="fail_op", impl_id="vendor.cuda", kind=pat.BackendImplKind.VENDOR, vendor="cuda", fn=bad_vendor, priority=200))
mgr.registry.register_impl(pat.OpImpl(op_name="fail_op", impl_id="reference.pt", kind=pat.BackendImplKind.REFERENCE, fn=ref_fn, priority=50))
fc = pat.CachedOp("fail_op")
assert fc(5) == ("ref", 7)

mgr.clear_failed_impls("fail_op")
fc2 = pat.CachedOp("fail_op")
raised_strict = False
with pat.with_strict_mode():
    try:
        fc2(5)
    except RuntimeError:
        raised_strict = True
assert raised_strict

for _ in range(2000):
    cached(1)
t0 = time.perf_counter_ns()
for _ in range(100000):
    cached(1)
cached_ns = (time.perf_counter_ns() - t0) / 100000.0

for _ in range(1000):
    pat.call_op("unit_op", 1)
t1 = time.perf_counter_ns()
for _ in range(100000):
    pat.call_op("unit_op", 1)
call_op_ns = (time.perf_counter_ns() - t1) / 100000.0

print(json.dumps({"cached_ns": round(cached_ns, 2), "call_op_ns": round(call_op_ns, 2)}))
"""
        patched_overlay = str(REPO_ROOT / "patches/vllm_fl")
        proc_pat = subprocess.run(
            [sys.executable, "-c", patched_script, patched_overlay, upstream_dir],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_pat.returncode, 0, msg=f"Patched dispatch test failed:\n{proc_pat.stderr}")
        pat_data = json.loads(proc_pat.stdout.strip().splitlines()[-1])

        upstream_script = r"""
import importlib.util, json, os, sys, time, types

root = sys.argv[1]
pkg = types.ModuleType("vllm_fl")
pkg.__path__ = [os.path.join(root, "vllm_fl")]
sys.modules["vllm_fl"] = pkg

u_stub = types.ModuleType("vllm_fl.utils")
u_stub.get_op_config = lambda name=None: None
u_stub.VENDOR_DEVICE_MAP = {}
u_stub.use_flaggems_op = lambda *a, **kw: True
sys.modules["vllm_fl.utils"] = u_stub

b_stub = types.ModuleType("vllm_fl.dispatch.builtin_ops")
b_stub.register_builtins = lambda registry: None
sys.modules["vllm_fl.dispatch.builtin_ops"] = b_stub

spec = importlib.util.spec_from_file_location(
    "vllm_fl.dispatch",
    os.path.join(root, "vllm_fl", "dispatch", "__init__.py"),
    submodule_search_locations=[os.path.join(root, "vllm_fl", "dispatch")],
)
up = importlib.util.module_from_spec(spec)
sys.modules["vllm_fl.dispatch"] = up
spec.loader.exec_module(up)

umgr = up.get_default_manager()
umgr.ensure_initialized()
def flagos_fn(x):
    return ("flagos", x + 1)
umgr.registry.register_impl(up.OpImpl(op_name="unit_op", impl_id="default.flagos", kind=up.BackendImplKind.DEFAULT, fn=flagos_fn, priority=150))

up_cached = up.CachedOp("unit_op") if hasattr(up, "CachedOp") else None
for _ in range(1000):
    (up_cached(1) if up_cached is not None else up.call_op("unit_op", 1))
t0 = time.perf_counter_ns()
for _ in range(100000):
    (up_cached(1) if up_cached is not None else up.call_op("unit_op", 1))
up_ns = (time.perf_counter_ns() - t0) / 100000.0
print(json.dumps({"up_ns": round(up_ns, 2), "had_cached_op": up_cached is not None}))
"""
        proc_up = subprocess.run(
            [sys.executable, "-c", upstream_script, upstream_dir],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_up.returncode, 0, msg=f"Upstream dispatch test failed:\n{proc_up.stderr}")
        up_data = json.loads(proc_up.stdout.strip().splitlines()[-1])
        self.assertLess(pat_data["cached_ns"], pat_data["call_op_ns"])
        self.assertLess(
            pat_data["cached_ns"],
            up_data["up_ns"],
            f"Expected patched CachedOp ({pat_data['cached_ns']} ns) < upstream ({up_data['up_ns']} ns)",
        )


class TestSmokeBenchmarkDriver(unittest.TestCase):
    def test_smoke_benchmark_cli_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "benchmarks/kaggle_t4_benchmark.py"),
                    "--mode",
                    "smoke",
                    "--results-dir",
                    tmp,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            rep = json.loads((pathlib.Path(tmp) / "benchmark_report.json").read_text(encoding="utf-8"))
            self.assertIn("python_dispatch", rep)
            self.assertTrue((pathlib.Path(tmp) / "summary_tables.md").exists())


if __name__ == "__main__":
    unittest.main()
