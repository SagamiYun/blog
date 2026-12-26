+++
title = "Porting Masterless 4-Bit AdamW to Apple Silicon Metal 3.1: Three Hardware Traps, Leak-Free M4 Benchmarks, and 1.01x Peak Memory"
description = "Engineering notes from bringing ZipSR-AdamW and Muon INT8+UE8M0 to Apple M4 (16 GB, MLX 0.29.3, Metal 3.1): octal float literal errors, FP64 host precompute (0x3dccccd0 vs 0x3dcccccd), FTZ subnormal collapse at 1e-38f, eliminating CoW retention (1.405x to 1.012x-1.022x), leak-free Qwen2.5-0.5B/1.5B r2 benchmarks, and 6/6 0-bit SHA-256 parity."
date = 2026-12-26
authors = ["Kit Kyo · A2O Labs"]
draft = false

[taxonomies]
tags = ["apple-silicon", "mlx", "metal", "optimization", "low-precision", "stochastic-rounding"]

[extra]
show_author = true
math = false
+++

The first time our Metal 3.1 optimizer kernel compiled on an Apple Mac mini M4, the compiler threw an octal constant error before a single thread ever ran:

```text
program_source:691:6: error: invalid digit 'f' in octal constant
    0f, 0.0570087731f, 0.0880340859f, 0.145773798f,
     ^
```

That was the easy bug. Replacing `0f` and `1f` with `0.0f` and `1.0f` got the shader running in seconds. The three bugs that actually broke bit-exact parity and unified-memory headroom took much longer to catch: a `0x3dccccd0` vs `0x3dcccccd` single-ULP drift in `1.0f - 0.9f`, a silent flush-to-zero collapse on `1e-38f` subnormals that later reproduced on Kaggle's `jax 0.11.1` CPU backend too, and a Python list holding every old parameter tensor alive until `model.update()` finished at the end of the step.

Apple Silicon Macs pair 16 GB to 512 GB unified memory with 120 to 800 GB/s bandwidth — right where deleting the 4.0 B/p FP32 master copy shifts what fits without QLoRA adapters. The entire `zipsr-mlx` `v0.1.0` core Python implementation stays small (`1,360` LOC core Python; `1,595` LOC wheel Python, `1,643` LOC total Python including `staging/`, and `515` LOC Metal shader). Below are the verified measurements on an M4 (16 GB, macOS 15.3.2, Python 3.9.6, MLX 0.29.3), including the leak-free `r2` `Qwen2.5-0.5B` and `Qwen2.5-1.5B` runs and the exact places where stock `bf16_rtn` still wins on a 16 GB box.

**Links:** [GitHub (`a2o-labs/zipsr-mlx`)](https://github.com/a2o-labs/zipsr-mlx) · [Release `v0.1.0` (wheel + sdist)](https://github.com/a2o-labs/zipsr-mlx/releases/tag/v0.1.0) · [Apple Silicon Community Leaderboard](https://github.com/a2o-labs/zipsr-mlx/discussions/1) · [Companion CUDA/ROCm Repo (`a2o-labs/zipsr-adamw`)](https://github.com/a2o-labs/zipsr-adamw) · [Paper (`arXiv:2612.32866`)](https://arxiv.org/abs/2612.32866)

## 1. Static Footprint vs. Per-Step Traffic (Keep These Separate)

On dense 2D BF16 trunk layers with block size 128, `ZipSRAdamW` stores `2.0 B/p` BF16 weights (updated via unbiased Philox-4x32-7 stochastic rounding), `0.5 B/p` packed NF4 first moment, `0.5 B/p` packed Dyn4 second moment, and `0.0625 B/p` shared FP32 block scales (`m_scale` + `v_scale`).

- **Static resident footprint:** `3.0625 B/p` on 2D trunk weights (embeddings, 1D norms, and small or unaligned tensors stay protected in FP32).
- **Per-step memory traffic:** `10.125 B/p` (`2.0` weight read + `2.0` weight write + `1.0625` state read + `1.0625` state write + `4.0` gradient read when gradients are FP32, or `8.125 B/p` with BF16 gradients — never claim `3.0625 B/p` is per-step bandwidth).

That distinction matters even more on MLX because `mx.fast.metal_kernel` unconditionally allocates fresh output buffers (`out.set_data(compute_encoder.malloc(out.nbytes()))`) with zero buffer donation and zero in-place read-write. Running an entire optimizer step as one lazy graph duplicates weights and states across the whole model until `mx.eval()` completes. Evaluating one parameter update at a time bounds temporary allocation to the largest single tensor instead of the whole network.

## 2. Three Real Apple Silicon Bugs We Caught and Fixed

### Bug 1: Whole-Model Old-Weight Retention (`1.405x` -> `1.012x–1.022x`, `-2.62 GB` at `1.5B`)

Even after switching to per-tensor `mx.eval(p_new)`, the first version of `ZipSRAdamW.step_model` still peaked at `1.405x`–`1.421x` active memory. It evaluated each `p_new` into a Python list and only called `model.update(...)` after the loop finished. During the whole step, `model` held every old weight buffer (`2.0 B/p`) while the Python list held every new weight buffer (`+2.0 B/p`).

The fix is blunt: pop each group entry and drop the local reference right after updating the leaf (`groups.pop(0) + del param` inside `step_model`) so MLX frees the old `MTLBuffer` immediately before stepping the next matrix. On `1.5B` (`1420.3M` params in `cli.bench`), peak memory dropped from `~9.41 GB` down to `6.791 GB` — saving `2.62 GB` on a 16 GB machine.

### Bug 2: `1.0f - 0.9f` Host vs. Metal Drift (`0x3dccccd0` -> `0x3dcccccd`)

On the first live M4 Metal parity test against the CPU reference, `philox4x32_7` and `bf16_sr_special` matched bit-for-bit, while `adamw_block128_nf4_dyn4` disagreed on `5` weights with `ms_max_abs = 7.45e-09` and `vs_max_abs = 1.38e-09`. Enabling precise math changed nothing.

The culprit was `1.0f - beta1` computed on device. Under `beta1 = 0.9`, Metal FP32 evaluated `1.0f - 0.9f` to `0x3dccccd0` instead of the host FP64-rounded FP32 value `0x3dcccccd` — one single ULP off in the complement scalar, enough to flip stochastic-rounding carry thresholds on 5 elements. Precomputing `1.0 - beta1` and `1.0 - beta2` in FP64 on the host before casting to FP32 cleared all 5 mismatches and dropped both scale deltas to zero.

### Bug 3: `1e-38f` FTZ Subnormal Collapse (Confirmed Across Both Metal M4 and XLA CPU)

On `muon_int8_ue8m0_edges`, our M4 GPU matched four of five test blocks bit-for-bit and silently mis-encoded the subnormal block:

- Expected UE8M0 bytes: `[127, 122, 0, 122, 130]`
- Actual M4 GPU bytes before fix: `[127, 122, 127, 122, 130]`

Flush-to-zero (FTZ) on Apple M4 turned the `1e-38f` subnormal magnitude into `0.0f` before the scale comparison, so the kernel took the all-zero sentinel branch (`e8m0 = 127`) instead of exponent `0`. Replacing floating-point magnitude reduction with an integer bit reduction (`threadgroup uint s_abs_bits[128]`), detecting non-zero subnormals directly in `uint32` bit space, and rescaling via `exp2(-22.0f)` fixed it.

The exact same failure class later reproduced independently on Kaggle's `jax 0.11.1` XLA CPU backend: `block_2_tiny_subnormal_underflow` (8 non-zero subnormals with `max_u32_hex = 0x6ce3ee < 0x00800000`) flushed to `e8m0_got = 127` instead of `0` under both `jax_jit_div` and `jax_jit_ftz_safe`. Floating-point `amax == 0.0` is simply unsafe for UE8M0 scale selection on DAZ/FTZ targets.

## 3. Verified Apple M4 (16 GB) Benchmarks

### 3.1 Optimizer Micro-Scaling (`m4_cli_bench_r2.json`)

After `groups.pop(0) + del param`, `zipsr-mlx-bench` measured on an **Apple Mac mini M4 (16 GB, macOS 15.3.2, Python 3.9.6, MLX 0.29.3)**:

| Preset | Params | Active (GB) | Peak (GB) | Peak / Active | Median Step (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `124m` | `123.9M` | `0.586` | `0.599` | `1.022x` | `119.73` |
| `500m` | `503.3M` | `2.373` | `2.401` | `1.012x` | `320.62` |
| `1.5b` | `1420.3M` | `6.700` | `6.791` | `1.014x` | `628.16` |

Against the earlier live M4 synthetic baseline (`m4_live_metal_report.json`), keep genuine bandwidth speedups separate from the macOS swap cliff:

- **In-RAM speedup (`124M`, no swap):** Stock FP32 AdamW ran at `167.8 ms` (`1.85 GB` active / `3.902 GB` peak) vs. ZipSR chunked eval at `43.037 ms` (`0.818 GB` active / `0.840 GB` peak, `1.027x`) — **`3.90x` faster** purely from lower memory traffic.
- **Swap-cliff speedup (`500M`, unified memory):** Stock FP32 AdamW peaked at `14.262 GB` on a 16 GB machine and collapsed to `10847.246 ms/step` (`1.29 GB/s`). ZipSR chunked eval stayed at `3.334 GB` peak (`1.014x`) and `145.41 ms/step` (`34.82 GB/s`) — **`74.6x` faster**. Quote `3.90x` for bandwidth and `74.6x` only with the swap-cliff label attached.

### 3.2 Leak-Free `mlx-lm` `Qwen2.5-0.5B` Fair 4-Arm SFT (`r2`, 100 steps, `seq_len=128`)

Every arm below starts from **`0.000 GB` baseline active memory** (the temporary tokenizer-loading model is freed and MLX cache cleared prior to arm timing) and shares identical hyperparameters: **10-step linear warmup (`0.1*lr -> lr`) + cosine decay to `0.1*lr`**, global L2 gradient clip **`1.0`**, `betas=(0.9, 0.999)`, `eps=1e-8`, `wd=0.01`, `seed=42`, with exact 1-based step labels (`Loss s90 = losses[89]`, `Loss s100 = losses[99]`):

| LR | Arm | Loss s1 | Loss s10 | Loss s50 | Loss s90 | Loss s100 | Active (GB) | Peak (GB) | Median ms/step | NaN/Inf |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2e-5` | `stock_adamw_fp32` | `4.9149` | `0.5283` | `0.0648` | `0.0011` | `0.1268` | `5.521` | `8.096` | `862.6` | `0` |
| `2e-5` | `stock_adamw_bf16_rtn` | `4.9133` | `0.5661` | `0.0153` | `0.0016` | `0.0730` | `2.761` | `4.084` | `504.3` | `0` |
| `2e-5` | `zipsr_mlx_nocautious` | `4.9133` | `0.9520` | `0.0678` | `0.0828` | `0.0713` | `2.800` | `6.763` | `709.2` | `0` |
| `2e-5` | `zipsr_mlx_cautious` | `4.9133` | `0.8989` | `0.0750` | `0.0836` | `0.0608` | `2.800` | `6.763` | `724.7` | `0` |
| `5e-5` | `stock_adamw_fp32` | `4.9149` | `0.7540` | `0.0062` | `0.0810` | `0.0380` | `5.521` | `8.096` | `863.1` | `0` |
| `5e-5` | `stock_adamw_bf16_rtn` | `4.9133` | `0.9755` | `0.1273` | `0.0113` | `0.1392` | `2.761` | `4.084` | `504.3` | `0` |
| `5e-5` | `zipsr_mlx_nocautious` | `4.9133` | `0.5813` | `0.0545` | `0.0782` | `0.0717` | `2.800` | `6.763` | `708.4` | `0` |
| `5e-5` | `zipsr_mlx_cautious` | `4.9133` | `0.5340` | `0.0479` | `0.0654` | `0.0639` | `2.800` | `6.763` | `724.4` | `0` |

Read both comparisons plainly:

- **vs. `stock_adamw_fp32`:** steady-state Active drops **`49.3%`** (`2.800` vs `5.521 GB`), Peak drops **`16.5%`** (`6.763` vs `8.096 GB`), step time is **`1.19x–1.22x` faster** (`708.4–724.7` vs `862.6–863.1 ms`), with `0` NaN/Inf across all arms.
- **vs. `stock_adamw_bf16_rtn`:** `zipsr_mlx` is **worse** on Peak (`+65.6%`, `6.763` vs `4.084 GB`) and step time (`+40.5%–43.7%`, `708.4–724.7` vs `504.3 ms`). At `0.5B`, the tied vocabulary embedding plus norms put **`27.6%`** of parameters on the FP32-protected island, and `290` per-leaf `mx.eval()` syncs add host launch overhead.

### 3.3 Leak-Free `Qwen2.5-1.5B` 3-Arm Fit Proof (`r2`, 20 steps, `seq_len=64`, `lr=2e-5`)

| Arm | Loss s1 | Loss s10 | Loss s20 | Active (GB) | Peak (GB) | Median ms/step | NaN/Inf |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stock_adamw_bf16_rtn` | `4.3767` | `1.0206` | `2.4205` | `8.626` | `11.921` | `1404.4` | `0` |
| `zipsr_mlx_nocautious` | `4.3767` | `1.7087` | `2.5561` | `6.784` | `14.876` | `8328.8` | `0` |
| `zipsr_mlx_cautious` | `4.3767` | `1.3446` | `1.9092` | `6.784` | `14.876` | `7815.1` | `0` |

This is where the curve crosses over. At `1.5B`, the FP32-protected island shrinks to **`15.1%`** (`233.5M / 1,543.7M` params), and `zipsr_mlx` steady-state Active drops to **`6.784 GB`** — beating `stock_adamw_bf16_rtn` (`8.626 GB`) by **`21.4%`** (`1.842 GB`). `zipsr_mlx_cautious` also finishes with the lowest step-20 loss (**`1.9092`** vs `2.4205`).

Still, be honest about the 16 GB ceiling: full BF16 gradients (`2.88 GB`) plus temporary FP32 island buffers push peak to `14.876 GB` on a 16 GB M4, triggering macOS wired-memory pressure and slowing steps to **`7.8–8.3 s`** (vs `1.40 s` for `bf16_rtn`). The 16 GB mini is a stress harness; **`64–512 GB` Max/Ultra** Macs are the actual target sweet spot.

## 4. `6/6` 0-Bit SHA-256 Parity

All six Metal 3.1 test vectors live in [`tests/fixtures/golden_vectors.json`](https://github.com/a2o-labs/zipsr-mlx/blob/v0.1.0/tests/fixtures/golden_vectors.json) and match our pure-Python CPU oracle bit-for-bit on M4 (`0` bit mismatches; `4/4` live Metal test functions pass; CPU suite `15 passed`, zero warnings):

| Kernel / Test Vector | SHA-256 (4x16 hex) | Status |
| :--- | :--- | :--- |
| `philox4x32_7` | `916a4912f7e1beae:eb0a4325af8a8148:5f27b98689b1997b:5ea5c1f66bd54d72` | 0-bit exact |
| `bf16_sr_special` | `2bc977b227e77ef1:f6c185c17f5d696f:4f72d52631fc8a9c:c92a0d314c4ec2d2` | 0-bit exact |
| `muon_int8_ue8m0_edges` | `fd5c2733612cf837:e866004d9c97b981:9129df5bb804c2c4:fb42ae30dd3f8b29` | 0-bit exact |
| `adamw_block128_nf4_dyn4` | `2f19a6c5045337ec:d0093012a2e2edce:4d8e481ab38fa46a:9451cb67ce899d1f` | 0-bit exact |
| `muon_step1_3x200` (`is_first=True`, `(3, 200)`) | `c01a3fbac33a5a38:4a98a0201149af21:0910246fe13c98e0:bc84ecb6666ca446` | 0-bit exact |
| `muon_step2_3x200` (`is_first=False`, `beta=0.95`, `(3, 200)`) | `50faae742acb1d70:1cd918bd3be13c8f:14e9851a4834e5dd:9f6d327aa905cbf9` | 0-bit exact |

## 5. Hardened in `v0.1.0` vs. Open for `v0.2`

Before tagging `v0.1.0`, our numerical and systems red team audited the Metal shader, host scalar math, and optimizer policy. Four edge-case classes were fixed and re-verified on live Apple M4 hardware in `v0.1.0` (`1a88796`), while three larger systems items stay cleanly scoped for `v0.2`:

### Hardened & M4-Verified in `v0.1.0` (`1a88796`)
- **Tail-block uniform barrier guard & writeback fences:** `Kernel 3` enforces uniform control flow before `threadgroup_barrier` (`blk_id * 128u >= numel`) with `mem_flags::mem_threadgroup | mem_flags::mem_device` writeback fences, and `is_fp32_island` routes `numel <= 0` or `numel % 128 != 0` tensors to FP32.
- **Low-payload NaN quiet-bit preservation:** `fp32_to_bf16_sr_u16` ORs `0x0040u` onto NaN inputs whose payload bits sit strictly in the low 16 bits (`0x7F800001`/`0xFF800001`), so NaN never collapses to `±Inf` (`0x7FC0`/`0xFFC0` verified on M4).
- **`Kernel 2` FTZ rescaling & OCP `255` sentinels:** normal-domain `exp2(24.0f)` rescaling on `beta != 0.0` paths closes the `1e-36`/`1e-37` near-subnormal FTZ dead zone, and `±Inf`/`NaN` blocks emit the OCP MX UE8M0 `255` sentinel.
- **AdamW policy hygiene:** 1D norms/biases automatically skip weight decay, explicitly tied weights are deduplicated by `id(p)` with summed gradients, factored `w - lr_wd * w` (`lr_wd_host = lr * wd` in FP64 on host) preserves sub-ULP weight decay at `lr=2e-6, wd=0.01`, invalid `eps`/`step`/`betas`/`block_size` fail closed, and Metal compilation probes MLX `0.33+` `compile_options={"math_mode": "safe"}`.

### Open for `v0.2`
- **Zero-CoW C++ MLX `Primitive` staging sync & optimizer ergonomics:** pure Python `mx.fast.metal_kernel` cannot donate input buffers; syncing the staged C++ MLX `Primitive` (`is_donatable()` + `copy_shared_buffer()`) unlocks zero-copy in-place buffer reuse alongside a native `mlx.optimizers.Optimizer` subclass and optimizer `state_dict()` / `load_state_dict()` checkpointing.
- **Full `ZipSRMuon` optimizer wrapper:** the FTZ-safe INT8-RTN + UE8M0 primitive kernel (`launch_muon_int8` / `step_muon_int8_cpu_ref`) already ships in `v0.1.0`; a full `ZipSRMuon` optimizer class with Newton-Schulz orthogonalization lands in `v0.2`.
- **Large-Mac `7B`–`32B` scaling:** `64–512 GB` M3/M4 Max & Ultra benchmarks and long-horizon natural-corpus annealing comparisons against `BF16-RTN`, `mlx.optimizers.Adafactor`, and `mlx-lm` QLoRA.

`zipsr-mlx` `v0.1.0` is live now on [GitHub (`a2o-labs/zipsr-mlx`)](https://github.com/a2o-labs/zipsr-mlx) with wheel and sdist artifacts on [Release `v0.1.0`](https://github.com/a2o-labs/zipsr-mlx/releases/tag/v0.1.0). If you have an M3/M4 Pro, Max, or Ultra (64–512 GB unified memory), run `zipsr-mlx-bench --scales 124m,500m,1.5b,7b,14b,32b --emit-leaderboard-row` and drop your rows into the [Apple Silicon Community Leaderboard](https://github.com/a2o-labs/zipsr-mlx/discussions/1) — hardware numbers at `7B`–`32B` are the exact data points a 16 GB mini cannot measure.
