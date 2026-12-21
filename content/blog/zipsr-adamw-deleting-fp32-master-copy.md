+++
title = "Deleting the FP32 Master Copy: ZipSRAdamW From 3.10 B/p Core to Single-GPU RLVR, 2.52x ROCm, and 50B Host Paging"
description = "Unified engineering report for ZipSRAdamW (v0.1.0 through v0.2.0): deleting the 4.0 B/p FP32 master copy in pure Triton, 2.68x SM120 and 2.52x RX 7800 XT ROCm speedups, 0 B GPU HostPolyakEMA (-5.38 LAMBADA PPL), 1.97 ms RLVR weight sync, BS=1..64 crossover, and MegaTrain-orthogonal 50B host paging."
date = 2026-12-21
authors = ["Kit Kyo · A2O Labs"]
aliases = ["/blog/zipsr-adamw-v020-single-gpu-rl-and-50b-paging/"]

[taxonomies]
tags = ["optimization", "gpu-kernels", "triton", "rlvr", "low-precision", "llm-training"]

[extra]
show_author = true
math = true
+++

Every week another optimizer paper announces 4-bit AdamW. Open the source file and look for the weight tensor. Almost all of them still allocate a 4.0 B/p FP32 master copy right beside the compressed moments. You squeeze optimizer state down to 1.0 B/p, or 0.51 B/p with row-column factorization like ReAdam (arXiv:2612.29311). Yet persistent storage stalls near 4.51 to 5.52 B/p.

The optimizer state stopped being the final wall. On a 6.74B Llama model, fused FP32 AdamW runs straight out of memory even on a 96 GB Blackwell GPU. Drop the master copy naively in BF16 and tiny updates vanish below half-ULP ($3.91 \times 10^{-3}$ near 1.0). Training freezes.

We built **ZipSRAdamW** (`v3.1` Triton kernel, Schema v2) to delete that 4.0 B/p anchor cleanly. It ships as pure Python plus Triton with zero C++ build extensions. Over the 24 hours from `v0.1.0` through `v0.2.0`, we pushed `v0.1.1`, `v0.1.2`, and `v0.1.3` to PyPI and built out the `M2.1`–`M2.6` stack around one clear wedge: **single-GPU fine-tuning and small-scale RL (1–2 card GRPO / RLVR)**. Why focus there? Because on a 16 GB to 24 GB card, policy weights, optimizer state, log-probability passes, and the `vLLM` or `SGLang` rollout engine all fight for the same HBM. Every byte deleted from the optimizer converts straight into rollout KV cache, larger micro-batches, or turning off `+33%` activation recomputation. Every number below comes straight from locked logs across NVIDIA Blackwell SM120, A100 SM80, dual Tesla T4 NCCL, and AMD RX 7800 XT ROCm 6.4.

**Links:** [GitHub (`a2o-labs/zipsr-adamw`)](https://github.com/a2o-labs/zipsr-adamw) · [PyPI (`zipsr-adamw`)](https://pypi.org/project/zipsr-adamw/) · [Release `v0.2.0` (wheel + videos + chart)](https://github.com/a2o-labs/zipsr-adamw/releases/tag/v0.2.0) · [45s Zero-Shake Video (1440p60)](https://github.com/a2o-labs/zipsr-adamw/releases/download/v0.2.0/zipsr_v020_launch_1440p60.mp4) · [Release `v0.1.0`](https://github.com/a2o-labs/zipsr-adamw/releases/tag/v0.1.0) · [Paper PDF (`v1r2`, `arXiv:submit/8559921`)](https://github.com/a2o-labs/zipsr-adamw/releases/download/v0.1.0/zipsr_adamw_v1r2_paper.pdf)

## 1. Where Competing 4-Bit Optimizers Stop

Put persistent weight bytes, state bytes, and master-weight policy in the same table. Do not hide the 4.0 B/p master copy inside a footnote.

| Method | Weight B/p | State B/p | Persistent Total | No Master | Backend |
|---|---:|---:|---:|---|---|
| FP32 AdamW (fused) | 4.00 | 8.00 | 12.00 | No | CUDA and ROCm |
| bitsandbytes 8-bit | 4.00 | 2.03 | 6.03 | No | C++/CUDA/ROCm wheel |
| nubank ZIP-SR (meas.) | 4.00 | 1.00 | 5.00 | No | PyTorch reference |
| ReAdam Eq. 6 (meas.) | 4.00 | 0.51 | 4.51 | No | CUDA CMake bnb fork |
| torchao AdamW4bit (774M) | 2.17 | 1.06 | 3.23 | Yes (SR) | CUDA/CPU compile |
| ZipSRAdamW v3.1 (774M) | 2.17 | 1.06 | 3.23 | Yes | Pure Triton CUDA + ROCm |
| ZipSRAdamW v3.1 (6.74B) | 2.04 | 1.06 | 3.10 | Yes | Pure Triton CUDA + ROCm |

ReAdam (arXiv:2612.29311) is smart state factorization. Still, its CUDA fork writes weights back with plain round-to-nearest conversion and retains a 4.0 B/p FP32 master copy. Official `nubank/adamw4bit` (commit `2221636b`) also keeps FP32 master weights at 5.00 B/p measured on SM120. We go orthogonal: delete the master copy via unbiased BF16 stochastic rounding, protect sparse embeddings and 1D norms in FP32, and stay 100% pure Triton.

## 2. Keeping BF16 Alive Without Divisions

Why did naive masterless BF16 stall when we first tried it? Two precision traps hit together. First, 1D RMSNorm/LayerNorm gains drift badly under BF16 rounding while costing under 0.001 B/p in FP32. Second, sparse token embeddings accumulate rare tiny updates. Protecting embeddings and norms in FP32 keeps persistent weight bytes at 2.04 to 2.63 B/p across 124M to 6.74B models.

For optimizer states, we pack signed NF4 first moments $m$ (RTN by default, `m_nf4_sr=False`) and unsigned Dyn4 second moments $v$ at block size 128. Both share one FP32 absmax scale per block, landing at 1.0625 B/p theoretical state. To round $v$ in preconditioner space $1/(\sqrt{x/\beta\_{2c}} + \varepsilon)$ without extra divisions or square roots, we reuse `inv_den` from the Adam step:

$$p\_{left} = (\text{inv} \cdot d\_{L}) \cdot \bigl(\sqrt{q\_{hi}}\,S - \sqrt{v/\beta\_{2c}}\bigr) \cdot \frac{1}{\sqrt{q\_{hi}} - \sqrt{q\_{lo}}} \cdot \frac{1}{S}.$$

Notice $\varepsilon$ sits strictly outside the square root. Here is the exact L1-cached zero-division inner block from our Triton kernel:

```python
pair = tl.load(sqrt_pair_u64_ptr + lo, cache_modifier=".ca")
sqrt_lo = (pair & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
sqrt_hi = ((pair >> 32) & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
inv_dsqrt = tl.load(packed_tbl_ptr + 48 + lo, cache_modifier=".ca")
d_L = sqrt_lo * scale_sqrt_bc2 + eps
diff_R = sqrt_hi * scale_sqrt_bc2 - sqrt_v_bc2
prob_left_raw = (inv_den * d_L) * (diff_R * inv_dsqrt) * inv_scale_sqrt_bc2
prob_left = tl.where(
    scale_sqrt_bc2 > 1e-30,
    tl.minimum(tl.maximum(prob_left_raw, 0.0), 1.0),
    1.0,
)
chosen = tl.where(u_rand < prob_left, lo, hi)
return chosen.to(tl.uint8) & 0x0F
```

One `tl.randint4x` call with Philox-7 per element pair feeds BF16 weight SR, 24-bit Dyn4 SR, and optional NF4 momentum SR. On SM80 and SM120, our kernel compiles with zero register spills (`triton_kernel_spills = []`). On our untied 125M Llama ablation, applying Cautious sign masking to an untied `lm_head` hurt validation loss by +0.0355 nats. Dot-segment matching exempts embeddings, norms, routers, and untied heads while keeping dense SwiGLU `gate_proj` masked.

## 3. Clean 2x2 Ablation: Separating Cautious-2D From 4-Bit Compression

Early 4-bit benchmarks often bundle two ideas together and claim the whole loss drop for compression. We refuse to do that. On an NVIDIA RTX PRO 6000 Blackwell (SM120), we ran a zero-confounder 2x2 ablation across all 8 arms at 124M (1,500 steps) and 7 arms at 774M (500 steps), including official `nubank/adamw4bit` and fixed ReAdam Eq. 6 reference code.

| Model (SM120) | Arm | Tot B/p | opt.step (ms) | Val Loss | Speed Note |
|---|---|---:|---:|---:|---|
| GPT-2 124M, 1500s | CAdamW (FP32 master) | 12.00 | 9.11 | 5.1251 | Unfused ref |
| GPT-2 124M, 1500s | ZipSR v3.1 Full | 3.70 | 3.37 | 5.1613 | Triton MT |
| GPT-2 124M, 1500s | torchao 4b BF16 SR | 3.06 | 19.53 | 5.1978 | 5.79x slower |
| GPT-2 124M, 1500s | AdamW (FP32 master) | 12.00 | 2.54 | 5.2208 | Fused |
| GPT-2 124M, 1500s | nubank ZIP-SR | 5.00 | 43.77 | 5.2333 | 12.99x slower |
| GPT-2 124M, 1500s | ZipSR v3.1 NoCautious | 3.70 | 3.33 | 5.2345 | Triton MT |
| GPT-2 124M, 1500s | ReAdam Eq. 6 ref | 4.51 | 38.49 | 5.2898 | Unfused ref |
| GPT-2 774M, 500s | CAdamW (FP32 master) | 12.00 | 43.49 | 6.1088 | Unfused ref |
| GPT-2 774M, 500s | ZipSR v3.1 Full | 3.23 | 13.11 | 6.1172 | Triton MT |
| GPT-2 774M, 500s | AdamW (FP32 master) | 12.00 | 15.14 | 6.1981 | Fused |
| GPT-2 774M, 500s | nubank ZIP-SR | 5.00 | 209.06 | 6.2161 | 15.94x slower |
| GPT-2 774M, 500s | ReAdam Eq. 6 ref | 4.51 | 176.63 | 6.2413 | Unfused ref |
| GPT-2 774M, 500s | ZipSR v3.1 NoCautious | 3.23 | 13.06 | 6.2431 | Triton MT |
| GPT-2 774M, 500s | torchao 4b + Emb32 | 3.23 | 54.55 | 6.2699 | 4.18x slower |

Look closely at the split. At 124M, Cautious-2D alone delivers **-0.0732 nats** (`5.1613` vs `5.2345`). At 774M, Cautious-2D delivers **-0.1259 nats** (`6.1172` vs `6.2431`), landing just +0.0085 nats from 12 B/p CAdamW while using 6.67 GiB reserved VRAM instead of 19.82 GiB. Pure masterless 4-bit compression (`ZipSR NoCautious`) still beats `torchao + Emb32` at 774M (`6.2431` vs `6.2699`) and runs **4.16x faster** than `torchao` and **15.94x faster** than official `nubank/adamw4bit`. At 124M, ZipSR runs **5.79x faster** than `torchao` and **12.98x faster** than `nubank`.

## 4. Hardware Speed Crossover: SM120, A100, and the 24-Hour RX 7800 XT ROCm Comeback

Move past 1B parameters and HBM bandwidth dominates everything. Fused FP32 AdamW moves 28.0 bytes per parameter. ZipSRAdamW v3.1 moves 10.20 to 10.47 bytes per parameter.

On **SM120 Blackwell**, pure `opt.step()` beats fused FP32 AdamW across the entire ladder: **1.65x to 2.68x faster** (`24.94` vs `66.82` ms at 3.48B). It beats `torchao` 4-bit by **4.73x to 14.3x** (`46.82` vs `266.02` ms at 6.74B, where fused FP32 AdamW OOMs 96 GB). On **A100 SM80**, crossover hits at 1.42B (**1.43x**) and 3.48B (**1.44x**).

On **AMD RX 7800 XT (ROCm 6.4, Triton 3.5.1, `gfx1101`)**, `v0.1.0` shipped with an honest regression: Wave64 register pressure spilled in the OSS `v3.1` kernel and pushed pure step latency slower than fused FP32 AdamW (`11.73` vs `9.13` ms, `0.779x` at 124M; `11.52` vs `9.51` ms, `0.825x` at 125M — even though our legacy `v2` kernel had run at `1.365x`). In `v0.1.1`, we split `IS_HIP` launch defaults (`num_warps=1`, `num_stages=1`, `waves_per_eu=2`, `blocks_per_program_mt=4`), moved 64-bit block bases into scalar SGPRs, and switched to `_philox4x32_scalar_hi`. Zero VGPR or SGPR spills remain.

| Model (RX 7800 XT, ROCm 6.4) | AdamW Fused (ms) | ZipSR v0.1.0 (ms) | ZipSR v0.1.1+ (ms) | Speedup vs Fused | Live Alloc (GiB) |
|---|---:|---:|---:|---:|---:|
| GPT-2 124M equiv (124.4M) | 9.05 | 11.73 | 3.59 | 2.52x | 0.75 vs 1.86 |
| ModernLlama 125M equiv (134.1M) | 9.36 | 11.52 | 3.89 | 2.41x | 0.74 vs 2.00 |

One packaging rule stays mandatory on AMD: never run `pip install "zipsr-adamw[triton]"` on ROCm, or PyPI `triton` will clobber `pytorch-triton-rocm`. Keep the Triton wheel bundled with ROCm PyTorch.

## 5. Downstream Parity and Closing Tail Perplexity With 0 B GPU HostPolyakEMA

At 4,000 steps (`GPT-2 124M`, 2.1B tokens, RX 7800 XT), `v0.1.0` hit **38.48%** macro zero-shot accuracy versus **38.13%** for FP32 AdamW and **38.19%** for `bnb` 8-bit. The one weaker sub-metric we flagged right away was LAMBADA perplexity: **118.7** vs **109.2** for FP32 AdamW (still lower than `bnb` 8-bit at **122.2**).

Why did `BF16` stochastic rounding leave a small tail gap on `124M`? Near the end of cosine decay, unbiased `BF16` quantization noise ($\pm 2^{-8} \approx 3.91 \times 10^{-3}$ around $1.0$) acts like a tiny constant temperature around the minimum. In `v0.1.3`, we added `HostPolyakEMA`: an asynchronous FP32 Polyak/EMA shadow living strictly in pinned host RAM (`0 B` GPU VRAM delta, default `update_every=10` to amortize D2H wait on `3B+` models). Running it over the tail of the exact `GPT-2 124M` `4,000`-step (`2.1B` tokens) RX 7800 XT run dropped **LAMBADA perplexity from `120.53` to `115.15` (`-5.38`)**, nudged FineWeb validation loss from `3.5163` to `3.5073`, and lifted 4-benchmark macro zero-shot accuracy to **`38.50%`** vs **`38.13%`** for FP32 AdamW—at `0.00 GiB` extra GPU VRAM.

## 6. Built for Single-GPU Fine-Tuning and Small-Scale RLVR / GRPO

Here are the honest single-GPU memory tiers you can run today:

- **1.5B on 16 GB:** `ModernLlamaLM_1.42B` runs in `6.50` GiB reserved (`step_in_backward`, `mbs=4`, SM120). Our single-seed `Qwen2.5-1.5B` RLVR stability check peaked at `10.68` GiB reserved with zero nonfinite events across 200 steps (`61.2%` to `73.6%` greedy `dev_500`).
- **3.48B on 24 GB (normal mode) or 16 GB (tight bound):** `auto_bypass` takes `17.80` GiB reserved on SM120 (`17.75` GiB on A100). Folding updates into backward (`ga=1, mbs=1`, unclipped, uncompiled) drops it to `14.29` GiB on A100 and `14.52` GiB on SM120. Legacy `v2` standard transient FP32 accumulation takes `27.42` GiB.
- **6.74B on 24 GB (full run):** Turn on `CPUOffloadZipSR` plus `step_in_backward` (`mbs=1, seq=512`). Peak GPU memory sits at **`16.76` GiB allocated / `17.79` GiB reserved** from step 0 through steady state (`0` bytes of optimizer state on GPU, `8.07` GB pinned host RAM, `400.07` ms/step on SM120).

In single-GPU or 2-GPU GRPO / RLVR, optimizer memory is only half the pain. The other half is moving updated weights from the trainer to `vLLM` or `SGLang` without burning seconds or introducing silent train-vs-infer precision drift, plus keeping log-probability and entropy passes from blowing up VRAM on `152k`-token vocabularies. Because ZipSRAdamW trains directly on unbiased `BF16` weights on all dense 2D matrices (`3.0625 B/p` persistent on 2D layers, `3.15–3.23 B/p` end-to-end), there is no FP32 master copy to downcast and no quantized weight format to dequantize before rollout:

- **Zero-copy BF16 weight push (`ZipSRWeightSync`, `M2.3`):** Packs parameters via `FlattenedTensorBucket` (`0.74 ms` bucket pack on SM120) and pushes directly into `vLLM V1` or `SGLang` (`colocate_ipc` or `nccl_bucketed`). Measured push latency on RTX PRO 6000 Blackwell (SM120): **`1.97 ms`** at `1.5B` (`0.668 GB` pushed) and **`5.23 ms`** at `3.5B` (`2.118 GB` pushed), with `0.0` max abs diff and `0` nonfinite values.
- **Unbiased FP32-to-BF16 cast on `Emb32/LN32`:** Embeddings and 1D norms stay in FP32 during training (~`14–15%` of parameters on `152k`-vocab models). Rather than round-to-nearest truncation during rollout sync, `sr_cast_fp32_to_bf16` uses Philox-7 stochastic rounding (`0 / 65,536` uint16 mismatches vs reference; `2.73 ms` at `512.8 GB/s` on RX 7800 XT ROCm 6.4).
- **Zero-sync RLVR logprobs & entropy (`chunked_per_token_logps_and_entropy`):** Exact chunked per-token log-probabilities and Shannon entropy with causal-shift leakage guards (`shift_inputs=True`), zero `.item()` host syncs, and `0` Dynamo graph breaks under `torch.compile(fullgraph=True)`.
- **Single-GPU `step_in_backward` survival (`v0.1.2`):** Added zero-host-sync `lagged_global_clip=True` inside `ZipsrEmb32StepController` (reusing the Triton `lr_scale_t` path) so one dirty RL rollout spike does not wreck an unclipped single-GPU run, alongside `ZipSRGRPOTrainer` (TRL), `ZipSRVerlAdamW` (`verl v1`), `ZipSRAxolotlPlugin`, and `ZipSRTrainerMixin` (LLaMA-Factory).

## 7. Answering the Large-Batch and MegaTrain Question

Hanchi Sun (MegaTrain) asked the right skeptical question on X: *why run small batch sizes in the first place if host-to-GPU layer streaming hides PCIe latency at large batches?* Instead of arguing theory, we ran both experiments on the same NVIDIA RTX PRO 6000 Blackwell Server Edition (`94.97 GiB` usable VRAM, `176.88 GiB` `MemTotal`, `170.84 GiB` `MemAvailable`, `0` swap).

### 7.1 Same-GPU `BS = 1..64` Crossover

Small micro-batches win on step latency (`opt.step()` is `3.00x–3.04x` faster than fused FP32 AdamW). At large micro-batches, you spend the saved `~9 B/p` of optimizer VRAM to disable `+33%` activation recomputation (`grad_ckpt=False`) or push to batches where FP32 AdamW OOMs.

| Model (SM120, seq=1024) | BS | Grad Ckpt | AdamW Fused (tok/s / GiB) | ZipSR (tok/s / GiB) | Delta |
|---|---:|---|---|---|---|
| ModernLlama 3.02B tied | 1 | Off | 6,018 / 51.10 | 9,956 / 23.56 | 1.65x, -27.54 GiB |
| ModernLlama 3.02B tied | 4 | Off | 10,355 / 62.26 | 12,809 / 34.47 | 1.24x, -27.79 GiB |
| ModernLlama 3.02B tied | 16 | Off | OOM | 12,751 / 90.78 | +31.6% vs AdamW ckpt=On |
| ModernLlama 3.02B tied | 16 | On | 9,690 / 49.25 | 10,332 / 29.90 | 1.07x, -19.35 GiB |
| ModernLlama 3.02B tied | 64 | On | 10,332 / 80.94 | 10,669 / 58.48 | +3.3%, -22.46 GiB |
| ModernLlama 5.93B tied | 1 | Off | 3,412 / 92.09 | 5,957 / 46.53 | 1.75x, -45.56 GiB |
| ModernLlama 5.93B tied | 4 | Off | OOM | 7,316 / 58.24 | +31.2% vs AdamW ckpt=On (-35.36 GiB) |
| ModernLlama 5.93B tied | 16 | On | 5,578 / 93.59 | 5,958 / 54.23 | 1.07x, -39.36 GiB |
| ModernLlama 5.93B tied | 64 | On | OOM | 6,039 / 93.94 | Only arm fitting BS=64 |

The crossover is clean. At `5.93B`, running ZipSR with `BS=4` and `grad_ckpt=False` (`7,316 tok/s`, `58.24 GiB`) beats FP32 AdamW's best surviving `BS=16` `grad_ckpt=True` run (`5,578 tok/s`, `93.59 GiB`) by **`+31.2%` throughput while using `35.36 GiB` less VRAM**.

### 7.2 Orthogonal Host Streaming: `15B` OOM to `50B` on `176.88 GiB` Host RAM

Layer streaming and masterless 4-bit state compression are orthogonal axes. A standard MegaTrain-style FP32 CPU host pool needs `12.0 B/p` (`4.0` master + `4.0` `m` + `4.0` `v`), which blows through a `176.88 GiB` (`170.84 GiB` available) single-GPU cloud host around `15B` parameters. Plugging ZipSR's `3.0625 B/p` host state into 4KB-aligned pinned host slabs (`LayerPagedZipSR` and duck-typed `ZipSRHostOptimizer`) cuts host memory by **`3.92x`**.

<img src="/images/zipsr-v020-megatrain-50b.png" alt="Live Blackwell host-RAM sweep comparing 12.0 B/p FP32 host paging hitting OOM at 15B against 3.0625 B/p ZipSR host paging fitting 50B in 143.84 GiB with 0.22 GiB GPU stream slice" loading="lazy" decoding="async">

We verified this in isolated child subprocesses touching every physical page and reading Linux `VmHWM` on the live `96 GiB` Blackwell + `176.88 GiB` RAM box (`0` swap):

| Scale | FP32 Host Pool (12.0 B/p, GiB) | ZipSR Host Pool (3.0625 B/p, GiB) | ZipSR GPU Stream Slice (GiB) | Status |
|---|---:|---:|---:|---|
| 7B | 81.26 | 21.19 | 0.22 | Both ok |
| 12B | 137.14 | — | — | FP32 ok |
| 14B | 159.49 | 41.16 | 0.22 | Both ok |
| 15B | SIGKILL OOM (-9) | — | — | Exceeded 170.84 GiB MemAvail |
| 24B | OOM | 69.68 | 0.22 | ZipSR ok |
| 32B | OOM | 92.50 | 0.22 | ZipSR ok |
| 50B | OOM | 143.84 | 0.22 | ZipSR ok (~27 GiB headroom) |

Both functional harnesses passed on the same GPU (`LayerPagedZipSR`: `3.0625 B/p`, `3.918x`, loss `7.09375 -> 0.14515`; `ZipSRHostOptimizer`: `3.0698 B/p`, `3.909x`, loss `0.65763 -> 0.19736`).

## 8. Dual-Paged MoE, Bidirectional `zipsr-convert`, 3-Byte Muon, and Offline Estimator

- **Dual-paged 3D/4D MoE (`ExpertPagedZipSR(page_mode="weights_and_states")`, `M2.1`):** Relocates cold `BF16` expert weights alongside 4-bit states into 4KB pinned host slabs while keeping exact $\theta\_t = q\_t$ masterless SR semantics, paired with a spare-VRAM `ExpertLRUCache` and `Lazy-Step` zero-grad cold skip. On SM120 verification, GPU expert weights dropped from `385 MiB` to `1 MiB` (`146.98 MiB` peak alloc), LRU hit rate reached `92.9%`, and cold-expert max diff stayed `0.0`. On earlier live MoE runs, `MiniCPM5-15B-A2.5B` hit `62.47%` cold-expert skip and `LFM2.5-24B-A2B` saved `~3.49 GB` of state after fixing conv-parameter grouping (`503.5M -> 184.3K` FP32 conv params).
- **Bidirectional migration (`zipsr-convert`, `M2.2`):** Converts checkpoints between `AdamW`, `bitsandbytes`, `torchao`, and `ZipSR` (single-GPU or DCP), plus clean Hugging Face `safetensors` export with tied-weight deduplication and optional `HostPolyakEMA` folding. On SM120 mid-run migration (`step 30 -> 31`), checkpoint size dropped from `949 MB` to `126.3 MB` (`7.51x`) with **`0.0` step-31 loss jump** (`0.0` step-101 diff on RX 7800 XT ROCm as well).
- **Opt-in 3-byte `MuonWithZipSRAux` (`M2.5`):** Packs 2D Muon momentum into row-wise block-128 symmetric `INT8` (`1.03125 B/p` FP32-scale, `1.007812 B/p` E8M0-scale) plus Philox-7 `BF16` SR weight writeback (`2.0 B/p`), cutting the 2D Muon trunk from `8.0 B/p` to **`3.03125 B/p`** (or **`3.007812 B/p`** with E8M0 scale; strictly zero 4-bit Muon momentum, standard quintic Newton-Schulz only). On SM120, it runs **`1.31x` faster** than FP32 Muon (`2.537` vs `3.314 ms`, `+0.00097` loss delta). On our complete `9/9` RX 7800 XT ROCm 6.4 3-seed gate (`GPTSimple162M`, `400` steps, `26.2M` tokens/run across seeds `5101`, `5131`, `5161`), **both** modes cleared `KILL-MM-2` with `ADOPT_DEFAULT`, `0` fallbacks, and `0` spills: FP32-scale hit mean val delta **`+0.001414`** (`max +0.001925`, median step latency **`0.9918x`**), and E8M0-scale hit mean val delta **`+0.001320`** (`max +0.001686`, median step latency **`0.9912x`**). `fp32` momentum remains default so callers opt in explicitly via `muon_momentum_mode="int8_block128"`.
- **Offline estimator (`zipsr-calc`, `M2.4`):** CLI + zero-CDN static VRAM/configuration calculator covering 16 GB to 96 GB cards across `TRL`, `verl v1`, `Axolotl`, and raw PyTorch.

## 9. Production Verification, `v0.2.0` GA Post-Audit Fixes, and Honest Boundaries

Across our release progression from `v0.1.0` (`f910f885`) through **`v0.2.0` GA** (`zipsr_adamw-0.2.0-py3-none-any.whl`, `sha16=69014bde142be150`, alongside the zero-shake 45s launch video and updated 300 DPI host-RAM chart), the core production matrix stayed green:

- **SM120 CUDA:** `torch.compile` Inductor `fullgraph=True` hits zero graph breaks. `CUDAGraph` passes 4/4 combos, and `capturable=True` SR leaves 0/4096 frozen elements. The `ZipSRState4Bit` subclass holds `1.0625` B/p physical at 774M equiv. `MuonWithZipSRAux` and offline `transformers 5.24.1` `Trainer(bf16=True)` both pass.
- **Dual Tesla T4 NCCL (bf16 and fp32):** DDP async transient FP32 passes cleanly. FSDP2 + DTensor + `ZipSRState4Bit` DCP reshard gives `0.0` diff, and plain `ZipSRAdamW` DCP works via `allow_dcp_stripped=True`. Uneven `[191,128]` shards and FSDP2 `lm_head` + `chunked_linear_cross_entropy` both pass.

Before cutting `v0.2.0` GA, our second read-only adversarial audit plus live SM120 smoke check caught five real bugs we fixed and locked down with regression tests:

1. `(0,)` sentinel parameters in `LayerPagedZipSR` and dual-paged `ExpertPagedZipSR` stamped `"param_shape": (0,)` into `pager.state_dict()`; `optim.py` now resolves `_zipsr_logical_shape` and `convert.py` falls back cleanly on `(0,)` sentinels (`to-adamw` verified live on SM120).
2. `ZipSRWeightSync.push_weights()` now merges `host_weights` from both `model._zipsr_expert_pager` and `model._zipsr_layer_pager` (`11` tensors pushed, `0` empty sentinels on SM120).
3. `ZipSRHostOptimizer` now enforces `split_zipsr_named_params` on decay/no-decay `param_groups`, refuses silent BF16 demotion on unnamed iterators, skips detachment on shared flat CPU master buffers, and writes back newly allocated state keys (`kahan_i8`).
4. Our live SM120 GA smoke test caught a CPython pointer-recycling bug in `_fp32_state_decision_cache`: temporary GPU slab views (`d_w`) could reuse the `id()` of a prior 4-bit param and cause protected FP32 params to raise `KeyError: 'm_q'` under `lr_scale != 1.0`. The cache now stores only registered live parameters and is cleared on `d_w` teardown.
5. In the launch video and 300 DPI chart, all host-RAM ceiling/axis labels were unified to `GiB`, `Station 2` plots exact live measured `VmHWM` rows (`143.8 GiB @ 50B`), and the `15B` `SIGKILL` marker notes `170.8 GiB avail`.

Final `v0.2.0` gates: `214 passed, 3 skipped, 0 failed` in the triton-free CPU suite (`torch 2.15.0+cpu`), `ruff` clean, and live SM120 GA verification `all_pass: true` (`1.62 s`). Intentional engineering boundaries remain explicit: `step_in_backward=True` skips synchronous global `max_grad_norm` (use `lagged_global_clip=True` on 1 GPU) and `DDP`/`DTensor` (use `FSDP2StepInBackwardController` for FSDP2); `use_transient_fp32_grad="auto"` turns on at `grad_accum >= 5` (pass `transient_fp32_min_grad_accum=2` for sensitive SFT/RLVR `ga=2..4` runs); our `Qwen2.5-1.5B` RLVR run is a single-seed stability check; grouped 3D/4D MoE Triton kernels in `v0.2.0` do not yet support `capturable=True`; and `nvme_spill_dir` / `fp8_e4m3` cold MoE weights intentionally fail closed with `NotImplementedError`.

## Acknowledgments

Thanks to **AMD Developer Cloud** for compute resources supporting our ROCm and low-precision engineering work, alongside our local AMD Radeon RX 7800 XT (ROCm 6.4) box, Google Colab (RTX PRO 6000 Blackwell SM120 / A100 SM80), and Kaggle (2x Tesla T4 NCCL verification). Thanks as well to Hanchi Sun for prompting the MegaTrain crossover and host-RAM stress test, and to the open-source teams behind PyTorch, `torchao`, Cautious Optimizers, `bitsandbytes`, `nubank/adamw4bit`, `Muon`, `TRL`, `verl`, `vLLM`, and `SGLang`.
