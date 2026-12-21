+++
title = "Deleting the FP32 Master Copy: 3.10 B/p, 2.68x Faster Steps, and Full-Param 6.74B Inside 17.8 GiB"
description = "ZipSRAdamW v0.1.0 deletes the 4.0 B/p FP32 master copy in pure Triton: 3.10-3.23 B/p persistent, 2.68x faster than fused AdamW at 3.48B on SM120, and full-param 6.74B in 17.79 GiB reserved VRAM."
date = 2026-12-20
authors = ["Kit Kyo · A2O Labs"]

[taxonomies]
tags = ["optimization", "gpu-kernels", "triton", "low-precision", "llm-training"]

[extra]
show_author = true
math = true
+++

Every week another optimizer paper announces 4-bit AdamW. Open the source file and look for the weight tensor. Almost all of them still allocate a 4.0 B/p FP32 master copy right beside the compressed moments. You squeeze optimizer state down to 1.0 B/p, or 0.51 B/p with row-column factorization like ReAdam (arXiv:2612.29311). Yet persistent storage stalls near 4.51 to 5.52 B/p.

The optimizer state stopped being the final wall. On a 6.74B Llama model, fused FP32 AdamW runs straight out of memory even on a 96 GB Blackwell GPU. Drop the master copy naively in BF16 and tiny updates vanish below half-ULP ($3.91 \times 10^{-3}$ near 1.0). Training freezes.

We built **ZipSRAdamW v0.1.0** (`v3.1` Triton kernel, Schema v2) to delete that 4.0 B/p anchor cleanly. It ships as pure Python plus Triton with zero C++ build extensions. The final wheel passed verification across NVIDIA Blackwell SM120, A100 SM80, dual Tesla T4 NCCL, and AMD RX 7800 XT ROCm 6.4. Every single number below comes straight from those locked logs.

**Release links:** [GitHub (`a2o-labs/zipsr-adamw`)](https://github.com/a2o-labs/zipsr-adamw) · [PyPI (`zipsr-adamw`)](https://pypi.org/project/zipsr-adamw/) · [Release `v0.1.0` (wheel + videos)](https://github.com/a2o-labs/zipsr-adamw/releases/tag/v0.1.0) · [Paper PDF (`v1r2`, 13 pp)](https://github.com/a2o-labs/zipsr-adamw/releases/download/v0.1.0/zipsr_adamw_v1r2_paper.pdf) · [45s Video (1440p60)](https://github.com/a2o-labs/zipsr-adamw/releases/download/v0.1.0/zipsr_adamw_launch_1440p60.mp4)

> [!NOTE]
> **24-hour update (`2026-12-21`):** Read [24 Hours From v0.1.0 to v0.2.0: Single-GPU RLVR, 2.52x ROCm Comeback, and 50B Host Paging](/blog/zipsr-adamw-v020-single-gpu-rl-and-50b-paging/). `v0.1.1` fixed the RX 7800 XT ROCm Wave64 slowdown (`0.78x -> 2.52x`), `v0.1.3` added `0 B` GPU `HostPolyakEMA` (`LAMBADA PPL 120.53 -> 115.15`) and the `BS=1..64` crossover, and `v0.2.0` adds `1.97 ms` RLVR weight sync, MegaTrain-orthogonal `50B` host paging, dual-paged MoE, `zipsr-convert`, and 3-byte Muon.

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

## 4. Speed Crossover and Consumer GPU Memory Tiers

Move past 1B parameters and HBM bandwidth dominates everything. Fused FP32 AdamW moves 28.0 bytes per parameter. ZipSRAdamW v3.1 moves 10.20 to 10.47 bytes per parameter.

On **SM120 Blackwell**, pure `opt.step()` beats fused FP32 AdamW across the entire ladder: **1.65x to 2.68x faster** (`24.94` vs `66.82` ms at 3.48B). It beats `torchao` 4-bit by **4.73x to 14.3x** (`46.82` vs `266.02` ms at 6.74B, where fused FP32 AdamW OOMs 96 GB). On **A100 SM80**, crossover hits at 1.42B (**1.43x**) and 3.48B (**1.44x**).

Be equally blunt about **AMD RX 7800 XT (ROCm 6.4, Triton 3.5.1)**. Our earlier legacy `v2` Triton kernel beat fused FP32 AdamW at 124M (`6.76` vs `9.23` ms, **1.365x**) and 125M (`6.56` vs `8.92` ms, **1.361x**). In the final OSS `v3.1` wheel, Wave64 Philox-7 register cost puts pure step latency at `11.73` ms vs `9.13` ms (**0.779x**) and `11.52` ms vs `9.51` ms (**0.825x**). Memory drops by half, yet we still have an RDNA3 Wave64 tuning pass ahead of us.

Here are the honest single-GPU memory tiers you can actually run today:

- **1.5B on 16 GB:** `ModernLlamaLM_1.42B` runs in `6.50` GiB reserved (`step_in_backward`, `mbs=4`, SM120). Our single-seed `Qwen2.5-1.5B` RLVR run peaked at `10.68` GiB reserved with zero nonfinite events across 200 steps (`61.2%` to `73.6%` greedy `dev_500`, single-seed VRAM/stability check).
- **3.48B on 24 GB (normal mode) or 16 GB (tight bound):** `auto_bypass` takes `17.80` GiB reserved on SM120 (`17.75` GiB on A100). Folding updates into backward (`ga=1, mbs=1`, unclipped, uncompiled) drops it to `14.29` GiB on A100 and `14.52` GiB on SM120. Legacy `v2` standard transient FP32 accumulation takes `27.42` GiB.
- **6.74B on 24 GB (full run):** Turn on `CPUOffloadZipSR` plus `step_in_backward` (`mbs=1, seq=512`). Peak GPU memory sits at **`16.76` GiB allocated / `17.79` GiB reserved** from step 0 through steady state (`0` bytes of optimizer state on GPU, `8.07` GB pinned host RAM, `400.07` ms/step on SM120).

## 5. Downstream Parity, Production Checks, and Honest Boundaries

At 4,000 steps (`GPT-2 124M`, 2.1B tokens, RX 7800 XT), ZipSR hits **38.48%** macro zero-shot accuracy versus **38.13%** for FP32 AdamW and **38.19%** for `bnb` 8-bit. We disclose the one weaker sub-metric plainly: LAMBADA perplexity sits at **118.7** vs **109.2** for FP32 AdamW (still lower than `bnb` 8-bit at **122.2**).

The final `v0.1.0` wheel (`f910f885`) passed every major production integration check before writing this post:

- **SM120 CUDA (6/6 + 3/3):** `torch.compile` Inductor `fullgraph=True` hits zero graph breaks. `CUDAGraph` passes 4/4 combos, and `capturable=True` SR leaves 0/4096 frozen elements. The `ZipSRState4Bit` subclass holds `1.0625` B/p physical at 774M equiv. `MuonWithZipSRAux` and offline `transformers 5.24.1` `Trainer(bf16=True)` both pass.
- **Dual Tesla T4 NCCL (bf16 and fp32):** DDP async transient FP32 passes cleanly. FSDP2 + DTensor + `ZipSRState4Bit` DCP reshard gives `0.0` diff, and plain `ZipSRAdamW` DCP works via `allow_dcp_stripped=True`. Uneven `[191,128]` shards and FSDP2 `lm_head` + `chunked_linear_cross_entropy` both pass.
- **Remaining caveats:** `step_in_backward=True` skips global gradient clipping and cannot coexist with DDP, FSDP2, `torch.compile`, or GradScaler. `auto` transient FP32 buffers turn on at `ga >= 5`. Our `Qwen2.5-1.5B` RLVR run is a single-seed stability check with no optimizer-arm control; a clean dual-seed rerun is underway.

## Acknowledgments

We thank **AMD Developer Cloud** for compute resources supporting the ROCm and low-precision optimization work. All reported measurements ran across our verified hardware testbeds: a local AMD Radeon RX 7800 XT (ROCm 6.4), cloud NVIDIA RTX PRO 6000 Blackwell (SM120) and A100-SXM4-80GB (SM80) servers, and dual NVIDIA Tesla T4 (SM75, NCCL) nodes.

## Appendix: 45-Second 120 BPM Launch Video Storyboard

Built for zero-voiceover X and README playback using pure-function SVG/Canvas (`window.render(t)`) and procedural 120 BPM cue audio (`90` beats total, Frame-0 cover reuse).

| Station | Time (Beats) | Visual Action | Audio Cue | On-Screen Caption |
|---|---|---|---|---|
| 0. Cover Hook | 0.0-0.5s (0-1) | Static hero showing 12.0 to 3.10 B/p tower collapse | logo | None (clean feed cover) |
| 1. Memory Wall | 0.5-6.5s (1-13) | Isometric stack bursts past red 24 GB line; 6.74B AdamW hits OOM | land x4 + drop | Optimizer states and FP32 master weights break consumer GPUs. |
| 2. Drop Master | 6.5-14.5s (13-29) | FP32 Master block vanishes; states shrink to 4-bit slabs | whoosh + down + land | ZipSRAdamW: masterless BF16 weights + 4-bit block-scaled states. |
| 3. Zero-Div SR | 14.5-23.5s (29-47) | Dual rail: RTN stalls (red); BF16 SR hops cleanly (green) | type + pop x3 + chime | Nearest rounding freezes tiny updates; zero-div SR keeps descending. |
| 4. 2x2 Split | 23.5-32.5s (47-65) | Bar wipe separates Cautious-2D (-0.126 nat) from 4-bit engine | tangle + whoosh + key | Faster than torchao (4.18x) and nubank (15.9x) at 774M on SM120. |
| 5. 6.74B Proof | 32.5-40.5s (65-81) | Dual bars: 6.74B in 17.8 GiB + 2.68x speedup at 3.48B | fill + ding + chime2 | Full-param 6.74B fits inside 17.8 GiB reserved VRAM with CPU offload. |
| 6. Outro | 40.5-45.0s (81-90) | Logo recenters; install line types out on chord tail | type + outro | Pure Python + Triton v0.1.0. Zero C++ build extensions. |
