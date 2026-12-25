+++
title = "Deleting the FP32 Master Copy: ZipSRAdamW v0.2.8 — Full-Param LLM, MoE, FLUX, VLA, io_uring FDP DCP & 9/9 TLA+"
description = "Engineering report for ZipSRAdamW v0.1.0 through v0.2.8: deleting the 4.0 B/p FP32 master copy in pure Triton, A100 80GB memory & speed win over torchao 0.10.0, real OLMoE-1B-7B sparse MoE, 704→2 capturable MT CUDA Graph fusion, ZipSR-FDP io_uring O_DIRECT DCP (8.62× vs FP32 POSIX), 9/9 TLA+ formal proofs, and B200 head-to-head benchmarks."
date = 2026-12-23
authors = ["Kit Kyo · A2O Labs"]
aliases = ["/blog/zipsr-adamw-v020-single-gpu-rl-and-50b-paging/"]

[taxonomies]
tags = ["optimization", "gpu-kernels", "triton", "rlvr", "diffusion", "robotics", "low-precision", "llm-training"]

[extra]
show_author = true
math = true
+++

Every week another optimizer paper announces 4-bit AdamW. Open the source file and look for the weight tensor. Almost all of them still allocate a 4.0 B/p FP32 master copy right beside the compressed moments. You squeeze optimizer state down to 1.0 B/p, or 0.51 B/p with row-column factorization like ReAdam (arXiv:2612.29311). Yet persistent storage stalls near 4.51 to 5.52 B/p.

The optimizer state stopped being the final wall. On a 6.74B Llama model, fused FP32 AdamW runs straight out of memory even on a 96 GB Blackwell GPU. Drop the master copy naively in BF16 and tiny updates vanish below half-ULP ($3.91 \times 10^{-3}$ near 1.0). Training freezes.

We built **ZipSRAdamW** (v3.1 Triton kernel, Schema v2, Apache-2.0, torch >= 2.4 with zero numpy) to delete that 4.0 B/p anchor cleanly. It ships as pure Python plus Triton with zero C++ build extensions. Across v0.1.0 through v0.2.5, we expanded the stack from single-GPU fine-tuning and small-scale RL (1–2 card GRPO / RLVR) to full-parameter LLM, diffusion/flow matching, and robotics VLA training with tiny delta exports—so you keep full-parameter optimization on one GPU and still ship a small adapter file at the end. Every number below comes straight from locked hardware logs across NVIDIA Blackwell SM120, A100 SM80, dual Tesla T4 NCCL, and AMD RX 7800 XT ROCm 6.4.

**Links:** [GitHub (a2o-labs/zipsr-adamw)](https://github.com/a2o-labs/zipsr-adamw) · [PyPI v0.2.8](https://pypi.org/project/zipsr-adamw/0.2.8/) · [GitHub Release v0.2.8](https://github.com/a2o-labs/zipsr-adamw/releases/tag/v0.2.8) · [HF Benchmarks Dataset](https://huggingface.co/datasets/lngel/zipsr-adamw-benchmarks) · [VRAM Calculator](https://a2o-labs.github.io/zipsr-adamw/) · [Paper (arXiv:2612.32866v2)](https://arxiv.org/abs/2612.32866v2) · [OloganAI Sleek Experiments](https://github.com/ologan/sleek-experiments) · [Prior Release v0.2.5](https://github.com/a2o-labs/zipsr-adamw/releases/tag/v0.2.5)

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

ReAdam (arXiv:2612.29311) is smart state factorization. Still, its CUDA fork writes weights back with plain round-to-nearest conversion and retains a 4.0 B/p FP32 master copy. Official nubank/adamw4bit (commit 2221636b) also keeps FP32 master weights at 5.00 B/p measured on SM120. We go orthogonal: delete the master copy via unbiased BF16 stochastic rounding, protect sparse embeddings and 1D norms in FP32, and stay 100% pure Triton.

## 2. Keeping BF16 Alive Without Divisions

Why did naive masterless BF16 stall when we first tried it? Two precision traps hit together. First, 1D RMSNorm and LayerNorm gains drift badly under BF16 rounding while costing under 0.001 B/p in FP32. Second, sparse token embeddings accumulate rare tiny updates. Protecting embeddings and norms in FP32 keeps persistent weight bytes at 2.04 to 2.63 B/p across 124M to 6.74B models.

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

One `tl.randint4x` call with Philox-7 per element pair feeds BF16 weight SR, 24-bit Dyn4 SR, and optional NF4 momentum SR. On SM80 and SM120, our kernel compiles with zero register spills. On our untied 125M Llama ablation, applying Cautious sign masking to an untied lm_head hurt validation loss by +0.0355 nats. Dot-segment matching exempts embeddings, norms, routers, and untied heads while keeping dense SwiGLU gate_proj masked.

## 3. Clean 2x2 Ablation: Separating Cautious-2D From 4-Bit Compression

Early 4-bit benchmarks often bundle two ideas together and claim the whole loss drop for compression. We refuse to do that. On an NVIDIA RTX PRO 6000 Blackwell (SM120), we ran a zero-confounder 2x2 ablation across all 8 arms at 124M (1,500 steps) and 7 arms at 774M (500 steps), including official nubank/adamw4bit and fixed ReAdam Eq. 6 reference code.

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

Look closely at the split. At 124M, Cautious-2D alone delivers **-0.0732 nats** (5.1613 vs 5.2345). At 774M, Cautious-2D delivers **-0.1259 nats** (6.1172 vs 6.2431), landing just +0.0085 nats from 12 B/p CAdamW while using 6.67 GiB reserved VRAM instead of 19.82 GiB. Pure masterless 4-bit compression (ZipSR NoCautious) still beats torchao + Emb32 at 774M (6.2431 vs 6.2699) and runs **4.16x faster** than torchao and **15.94x faster** than official nubank/adamw4bit. At 124M, ZipSR runs **5.79x faster** than torchao and **12.98x faster** than nubank.

## 4. Hardware Speed Crossover: SM120, A100, and the RX 7800 XT ROCm Comeback

Move past 1B parameters and HBM bandwidth dominates everything. Fused FP32 AdamW moves 28.0 bytes per parameter. ZipSRAdamW v3.1 moves 10.20 to 10.47 bytes per parameter.

On **SM120 Blackwell**, pure `opt.step()` beats fused FP32 AdamW across the entire ladder: **1.65x to 2.68x faster** (24.94 vs 66.82 ms at 3.48B). It beats torchao 4-bit by **4.73x to 14.3x** (46.82 vs 266.02 ms at 6.74B, where fused FP32 AdamW OOMs 96 GB). On **A100 SM80**, crossover hits at 1.42B (**1.43x**) and 3.48B (**1.44x**).

On **AMD RX 7800 XT (ROCm 6.4, Triton 3.5.1, gfx1101)**, v0.1.0 shipped with an honest regression: Wave32 register pressure spilled in the OSS v3.1 kernel (Triton compiles `gfx1101` to `.wavefront_size: 32`) and pushed pure step latency slower than fused FP32 AdamW (11.73 vs 9.13 ms, 0.779x at 124M; 11.52 vs 9.51 ms, 0.825x at 125M — even though our legacy v2 kernel had run at 1.365x). In v0.1.1, we split HIP launch defaults (num_warps=1, num_stages=1, waves_per_eu=2, blocks_per_program_mt=4), moved 64-bit block bases into scalar SGPRs, and switched to scalar-high Philox. Zero VGPR or SGPR spills remain. *(Correction: thanks to `u/Outside_Barracuda599` for catching the Wave64/Wave32 mix-up — only CDNA3/CDNA2 such as `gfx942`/`gfx90a` compile as Wave64, and we have now split a separate `num_warps=2` default launch profile for CDNA3/CDNA2.)*

| Model (RX 7800 XT, ROCm 6.4) | AdamW Fused (ms) | ZipSR v0.1.0 (ms) | ZipSR v0.1.1+ (ms) | Speedup vs Fused | Live Alloc (GiB) |
|---|---:|---:|---:|---:|---:|
| GPT-2 124M equiv (124.4M) | 9.05 | 11.73 | 3.59 | 2.52x | 0.75 vs 1.86 |
| ModernLlama 125M equiv (134.1M) | 9.36 | 11.52 | 3.89 | 2.41x | 0.74 vs 2.00 |

One packaging rule stays mandatory on AMD: never run `pip install -U "zipsr-adamw[triton]"` on ROCm, or PyPI triton will clobber pytorch-triton-rocm. Use plain `pip install -U zipsr-adamw` and keep the Triton wheel bundled with ROCm PyTorch.

## 5. Downstream Parity and Closing Tail Perplexity With 0 B GPU HostPolyakEMA

At 4,000 steps (GPT-2 124M, 2.1B tokens, RX 7800 XT), v0.1.0 hit **38.48%** macro zero-shot accuracy versus **38.13%** for FP32 AdamW and **38.19%** for bnb 8-bit. The one weaker sub-metric we flagged right away was LAMBADA perplexity: **118.7** vs **109.2** for FP32 AdamW (still lower than bnb 8-bit at **122.2**).

Why did BF16 stochastic rounding leave a small tail gap on 124M? Near the end of cosine decay, unbiased BF16 quantization noise ($\pm 2^{-8} \approx 3.91 \times 10^{-3}$ around $1.0$) acts like a tiny constant temperature around the minimum. In v0.1.3, we added `HostPolyakEMA`: an asynchronous FP32 Polyak/EMA shadow living strictly in pinned host RAM (0 B GPU VRAM delta, default update_every=10 to amortize D2H wait on 3B+ models). Running it over the tail of the exact GPT-2 124M 4,000-step (2.1B tokens) RX 7800 XT run dropped **LAMBADA perplexity from 120.53 to 115.15 (-5.38)**, nudged FineWeb validation loss from 3.5163 to 3.5073, and lifted 4-benchmark macro zero-shot accuracy to **38.50%** vs **38.13%** for FP32 AdamW—at 0.00 GiB extra GPU VRAM.

## 6. Built for Single-GPU Fine-Tuning and Small-Scale RLVR / GRPO

Here are the honest single-GPU memory tiers you can run today:

- **1.5B on 16 GB:** ModernLlamaLM 1.42B runs in 6.50 GiB reserved (step_in_backward=True, mbs=4, SM120). Our single-seed Qwen2.5-1.5B RLVR stability check peaked at 10.68 GiB reserved with zero nonfinite events across 200 steps (61.2% to 73.6% greedy dev_500).
- **3.48B on 24 GB (normal mode) or 16 GB (tight bound):** auto_bypass takes 17.80 GiB reserved on SM120 (17.75 GiB on A100). Folding updates into backward (ga=1, mbs=1, unclipped, uncompiled) drops it to 14.29 GiB on A100 and 14.52 GiB on SM120. Legacy v2 standard transient FP32 accumulation takes 27.42 GiB.
- **6.74B on 24 GB (full run):** Turn on `CPUOffloadZipSR` plus step_in_backward=True (mbs=1, seq=512). Peak GPU memory sits at **16.76 GiB allocated / 17.79 GiB reserved** from step 0 through steady state (0 bytes of optimizer state on GPU, 8.07 GB pinned host RAM, 400.07 ms/step on SM120).

In single-GPU or 2-GPU GRPO / RLVR, optimizer memory is only half the pain. The other half is moving updated weights from the trainer to vLLM or SGLang without burning seconds or introducing silent train-vs-infer precision drift, plus keeping log-probability and entropy passes from blowing up VRAM on 152k-token vocabularies. Because ZipSRAdamW trains directly on unbiased BF16 weights on all dense 2D matrices (3.0625 B/p persistent on 2D layers, 3.15–3.23 B/p end-to-end), there is no FP32 master copy to downcast and no quantized weight format to dequantize before rollout:

- **Zero-copy BF16 weight push (`ZipSRWeightSync`):** Packs parameters via FlattenedTensorBucket (0.74 ms bucket pack on SM120) and pushes directly into vLLM V1 or SGLang (colocate_ipc or nccl_bucketed). Measured push latency on RTX PRO 6000 Blackwell (SM120): **1.97 ms** at 1.5B (0.668 GB pushed) and **5.23 ms** at 3.5B (2.118 GB pushed), with 0.0 max abs diff and 0 nonfinite values.
- **Unbiased FP32-to-BF16 cast on Emb32/LN32:** Embeddings and 1D norms stay in FP32 during training (~14–15% of parameters on 152k-vocab models). Rather than round-to-nearest truncation during rollout sync, `sr_cast_fp32_to_bf16` uses Philox-7 stochastic rounding (0 / 65,536 uint16 mismatches vs reference; 2.73 ms at 512.8 GB/s on RX 7800 XT ROCm 6.4).
- **Zero-sync RLVR logprobs & entropy (`chunked_per_token_logps_and_entropy`):** Exact chunked per-token log-probabilities and Shannon entropy with causal-shift leakage guards, zero host syncs, and 0 Dynamo graph breaks under torch.compile fullgraph mode.
- **Single-GPU step-in-backward survival (v0.1.2):** Added zero-host-sync `lagged_global_clip=True` so one dirty RL rollout spike does not wreck an unclipped single-GPU run, alongside TRL GRPO, verl v1, Axolotl, and LLaMA-Factory integrations.

## 7. Answering the Large-Batch and MegaTrain Question

Hanchi Sun (MegaTrain) asked the right skeptical question on X: *why run small batch sizes in the first place if host-to-GPU layer streaming hides PCIe latency at large batches?* Instead of arguing theory, we ran both experiments on the same NVIDIA RTX PRO 6000 Blackwell Server Edition (94.97 GiB usable VRAM, 176.88 GiB MemTotal, 170.84 GiB MemAvailable, 0 swap).

### 7.1 Same-GPU BS = 1..64 Crossover

Small micro-batches win on step latency (optimizer step is 3.00x–3.04x faster than fused FP32 AdamW). At large micro-batches, you spend the saved ~9 B/p of optimizer VRAM to disable +33% activation recomputation or push to batches where FP32 AdamW OOMs.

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

The crossover is clean. At 5.93B, running ZipSR with BS=4 and activation checkpointing off (7,316 tok/s, 58.24 GiB) beats FP32 AdamW's best surviving BS=16 checkpointed run (5,578 tok/s, 93.59 GiB) by **+31.2% throughput while using 35.36 GiB less VRAM**.

### 7.2 Orthogonal Host Streaming: 15B OOM to 50B on 176.88 GiB Host RAM

Layer streaming and masterless 4-bit state compression are orthogonal axes. A standard MegaTrain-style FP32 CPU host pool needs 12.0 B/p (4.0 master + 4.0 m + 4.0 v), which blows through a 176.88 GiB (170.84 GiB available) single-GPU cloud host around 15B parameters. Plugging ZipSR's 3.0625 B/p host state into 4KB-aligned pinned host slabs (`LayerPagedZipSR` and duck-typed ZipSRHostOptimizer) cuts host memory by **3.92x**.

<img src="/images/zipsr-v020-megatrain-50b.png" alt="Live Blackwell host-RAM sweep comparing 12.0 B/p FP32 host paging hitting OOM at 15B against 3.0625 B/p ZipSR host paging fitting 50B in 143.84 GiB with 0.22 GiB GPU stream slice" loading="lazy" decoding="async">

We verified this in isolated child subprocesses touching every physical page and reading Linux VmHWM on the live 96 GiB Blackwell + 176.88 GiB RAM box (0 swap):

| Scale | FP32 Host Pool (12.0 B/p, GiB) | ZipSR Host Pool (3.0625 B/p, GiB) | ZipSR GPU Stream Slice (GiB) | Status |
|---|---:|---:|---:|---|
| 7B | 81.26 | 21.19 | 0.22 | Both ok |
| 12B | 137.14 | — | — | FP32 ok |
| 14B | 159.49 | 41.16 | 0.22 | Both ok |
| 15B | SIGKILL OOM (-9) | — | — | Exceeded 170.84 GiB MemAvail |
| 24B | OOM | 69.68 | 0.22 | ZipSR ok |
| 32B | OOM | 92.50 | 0.22 | ZipSR ok |
| 50B | OOM | 143.84 | 0.22 | ZipSR ok (~27 GiB headroom) |

Both functional harnesses passed on the same GPU (LayerPagedZipSR: 3.0625 B/p, 3.918x, loss 7.09375 → 0.14515; ZipSRHostOptimizer: 3.0698 B/p, 3.909x, loss 0.65763 → 0.19736).

## 8. Dual-Paged MoE, Bidirectional zipsr-convert, 3-Byte Muon, and Offline Estimator

- **Dual-paged 3D/4D MoE (`ExpertPagedZipSR`):** Relocates cold BF16 expert weights alongside 4-bit states into 4KB pinned host slabs while keeping exact $\theta\_t = q\_t$ masterless SR semantics, paired with a spare-VRAM ExpertLRUCache and zero-grad cold skip. On SM120, GPU expert weights dropped from 385 MiB to 1 MiB (146.98 MiB peak alloc), LRU hit rate reached 92.9%, and cold-expert max diff stayed 0.0. On earlier live MoE runs, MiniCPM5-15B-A2.5B hit 62.47% cold-expert skip and LFM2.5-24B-A2B saved ~3.49 GB of state after fixing conv-parameter grouping (503.5M → 184.3K FP32 conv params).
- **Bidirectional migration (`zipsr-convert`):** Converts checkpoints between AdamW, bitsandbytes, torchao, and ZipSR (single-GPU or DCP), plus clean Hugging Face safetensors export with tied-weight deduplication and optional HostPolyakEMA folding. On SM120 mid-run migration (step 30 → 31), checkpoint size dropped from 949 MB to 126.3 MB (7.51x) with **0.0 step-31 loss jump** (0.0 step-101 diff on RX 7800 XT ROCm as well).
- **Opt-in 3-byte Muon (`MuonWithZipSRAux`):** Packs 2D Muon momentum into row-wise block-128 symmetric INT8 (1.03125 B/p FP32-scale, 1.007812 B/p E8M0-scale) plus Philox-7 BF16 SR weight writeback (2.0 B/p), cutting the 2D Muon trunk from 8.0 B/p to **3.03125 B/p** (or **3.007812 B/p** with E8M0 scale; zero 4-bit Muon momentum, standard quintic Newton-Schulz only). On SM120, it runs **1.31x faster** than FP32 Muon (2.537 vs 3.314 ms, +0.00097 loss delta). On our complete 9/9 RX 7800 XT ROCm 6.4 3-seed gate (GPTSimple162M, 400 steps, 26.2M tokens/run across seeds 5101, 5131, 5161), both modes cleared KILL-MM-2 with ADOPT_DEFAULT, 0 fallbacks, and 0 spills: FP32-scale hit mean val delta **+0.001414** (max +0.001925, median step latency 0.9918x), and E8M0-scale hit mean val delta **+0.001320** (max +0.001686, median step latency 0.9912x). FP32 momentum remains default so callers opt in explicitly.
- **Offline estimator (`zipsr-calc`):** CLI plus zero-CDN static VRAM/configuration calculator covering 16 GB to 96 GB cards across TRL, verl v1, Axolotl, and raw PyTorch.

## 9. v0.2.2: Row-FP32 Vocab State, Gemma-4-E2B 7-Arm RLVR, and CI Hardening

Large-vocabulary models (152k–262k tokens) expose a structural trade-off on embedding tables: full FP32 optimizer state burns huge VRAM, while naive 4-bit embedding state lags FP32 on rare-token tails. In v0.2.2, we added `row_v_fp32_m_int8` (row-wise FP32 second moment plus block-128 INT8 momentum: 1.032 B/p vocab state on Gemma-4 vs 1.063 B/p 4-bit and 8.0 B/p FP32) and wired it into `preset="rlvr"`.

On google/gemma-4-E2B-it (SM120, 40 GRPO steps, batch_prompts=4, G=4, lr=5e-6, GSM8K dev_100 base 64.0%), all 7 seed=42 arms plus 3 P1 fair-ablation / seed=43 follow-up arms completed with 0 nonfinite events:

| Arm | Seed 42 | Seed 43 | 2-Seed Mean | Opt State (GiB) | Peak Alloc (GiB) | opt.step (ms) |
|---|---:|---:|---:|---:|---:|---:|
| fp32_adamw_fused | 89.0% | 82.0% | **85.5%** | 34.486 | 90.837 / 90.840 | 89.79 / 89.65 |
| ZipSR preset=rlvr (nocaut) | 85.0% | **86.0%** | **85.5%** | **6.252** | **59.522 / 58.224** | **48.39 / 47.12** |
| zipsr_kahan_4bit_emb_nocaut | 85.0% | — | — | 6.330 | 68.640 | 44.96 |
| zipsr_kahan_v030 (4-bit, cautious) | 83.0% | — | — | 6.330 | 68.554 | 45.55 |
| zipsr_kahan_emb_rowv_m8 | 82.0% | — | — | 6.252 | 58.221 | 50.33 |
| zipsr_sr_emb_rowv_m8 | 80.0% | — | — | 4.504 | 59.522 | 47.50 |
| zipsr_adamw_v030 | 80.0% | — | — | 4.582 | 66.810 | 42.61 |
| bf16_rtn_adamw | 74.0% | — | — | 34.486 | 67.517 | 225.10 |

Across two matched seeds (42 and 43), ZipSR's RLVR preset ties FP32 fused AdamW **dead-even (85.5% vs 85.5% mean)**—FP32 led +4.0 pp on seed 42, while ZipSR led +4.0 pp on seed 43—while cutting optimizer state **5.52x** (34.486 → 6.252 GiB), dropping peak allocated VRAM **31.3–32.6 GiB**, and running `opt.step()` **1.86–1.90x faster**. The 4-bit embedding ablation with cautious disabled also hits **85.0%** on seed 42, confirming that disabling cautious drove the +2–3 pp RLVR jump while row-FP32 v_row + INT8 m still saves peak VRAM (~10.4 GiB lower) and stays safe past 2.14B vocab elements.

**Honest miss — 124M 4,000-step LAMBADA OpenAI (n=5,153):** HostPolyakEMA with RMS-T (0 B GPU VRAM) drops perplexity sharply on both runs: with `emb_state_fp32=False` (warmup=200), raw **140.31 PPL** falls to **125.81 PPL** (1,155/5,153); with `row_v_fp32_m_int8` (1.0365 B/p emb state, warmup=100), raw **128.20 PPL** falls to **125.84 PPL** (1,176/5,153, FineWeb val 3.508962). Both still trail the legacy FP32 fused AdamW 4k anchor (**109.22 PPL**, 3.4911 val). We are not hiding that gap behind a macro average. *Update 2026-12-24: see [§10.6](#10-6-closing-the-124m-tail-ppl-gap-wsd-1-sqrt-0-0-shared-trunk-parity-on-a100-80gb-2026-12-24) below — switching the schedule to WSD `1-sqrt → 0.0` with `emb_state_fp32=True` and `0 B` GPU `HostPolyakEMA(polyak_window)` closes and reverses this gap on A100 80GB (`113.94` vs `115.23` LAMBADA PPL).*

On the supply-chain side, a2o-labs/zipsr-adamw uses SHA-pinned CI workflows (10/10 introduced in v0.2.6) plus immutable `tla2tools.jar v1.7.4` formal pinning (`9/9` TLC checks) and `565 passed, 3 skipped` CPU tests as of `v0.2.8.5`. *(The earlier static OpenSSF Scorecard number was removed pending a fresh verified scorecard link.)*

## 10. v0.2.4 / v0.2.5: Full-Param Training, Small-Delta Export (Three Real Models)

Most teams still reach for LoRA for three practical reasons: optimizer VRAM, checkpoint distribution size, and catastrophic forgetting on small datasets. In v0.2.4 and v0.2.5, we wrapped `HostAnchorW0` (CPU RAM anchor decay and WiSE-FT blending at 0 B extra GPU VRAM), HostPolyakEMA / EDM2 power-function EMA, and chunked cross-entropy into one call (`enable_fast_full_ft()`), paired with `zipsr-export-delta` to emit tiny PEFT, Diffusers, ComfyUI, BitDelta, or lossless 0-ULP .zdelta artifacts from a full-parameter checkpoint. Then we tested it across three real models in three domains.

### 10.1 LLM: Qwen/Qwen3.5-4B (4.54B, 3:1 GDN + 248K vocab, SM120)

Micro-batch bs=2, ga=2, seq_len=256, 40 steps, 4,205,751,296 trainable params (297 visual tensors frozen).

| Arm | Peak Alloc / Resv (GiB) | Opt State (GiB) | Step Median (ms) | Target NLL | Forget Delta NLL |
|---|---:|---:|---:|---:|---:|
| fp32_adamw_full | 73.474 / 76.264 | 31.335 | 581.09 | 0.19990 | +1.65548 |
| fp32_adamw_anchor + WiSE-FT (0.7) | 73.474 / 76.264 | 31.335 | 585.91 | 0.16393 | +0.49062 |
| lora_r16 | 10.811 / 11.412 | 0.227 | 532.71 | 0.17538 | +0.95897 |
| lora_r64 | 12.235 / 13.203 | 0.908 | 535.18 | 0.19076 | +1.54377 |
| zipsr_full | 34.678 / 39.031 | 4.150 | 497.25 | 0.20890 | +1.18269 |
| zipsr_low_forget_anchor + WiSE-FT (0.7) | 38.018 / 42.338 | 7.475 | 505.26 | 0.16807 | +0.54989 |

Full-parameter ZipSR cuts peak allocation from **73.474 to 34.678 GiB**, shrinks optimizer state **7.55x** (4.150 GiB), and runs faster per step than LoRA r=16 (**497.25 ms vs 532.71 ms**). Adding HostAnchorW0 plus WiSE-FT (alpha=0.7) hits **0.16807** target NLL / **+0.54989** forget delta on ZipSR (**1.74x less forgetting** than LoRA r=16)—and our fair control confirms the same recipe on FP32 AdamW reaches **0.16393 / +0.49062** (pre-blend 0.18627 / +1.47780). So anti-forgetting belongs cleanly to HostAnchorW0 + WiSE-FT, orthogonal to the optimizer, while ZipSR delivers the same Pareto curve at **1.93x lower peak VRAM**, **4.19x smaller optimizer state**, and **1.16x faster steps**. From the 8,021.83 MB trainable BF16 checkpoint, zipsr-export-delta writes:

- PEFT LoRA r=16: **58.24 MB** (0.0073x)
- PEFT LoRA r=64: **232.62 MB** (0.0290x, reconstructed target NLL 0.18212, retention 2.60228)
- BitDelta: **507.71 MB** (0.0633x)
- Exact 0-ULP .zdelta: **2,710.09 MB** (0.3378x, 0.0 max abs diff)

### 10.2 Diffusion / Flow Matching: unsloth/FLUX.1-schnell (11.89B, SM120)

Trained on frgfm/imagenette (imagenette2-320, Apache-2.0, n_train=512, n_val=128, 150 steps, bs=4, ga=2, base val flow MSE 0.83371).

| Arm | Peak Alloc / Resv (GiB) | Opt State (GiB) | Step Median (ms) | Val Flow MSE | Artifact Size |
|---|---:|---:|---:|---:|---|
| fp32_adamw_gpu_ema | OOM (93.964 / 94.289) | — | — | — | — |
| bnb_8bit_adamw_gpu_ema | OOM (93.460 / 94.293) | — | — | — | — |
| bnb_8bit_adamw_no_ema | 70.042 / 72.291 | 22.501 | 2,878.05 | 0.47941 | — |
| diffusers_lora_r64 | 28.044 / 28.939 | 1.393 | 2,623.01 | 0.47498 | 713.36 MB native |
| zipsr_diffusion_flow (0 B Host EDM2 EMA) | 81.928 / 84.482 | 12.052 | 2,727.96 | 0.46927 | 356.76 / 356.80 MB |

Both FP32+EMA and bnb8+EMA hit OOM on a 94.97 GiB card. Moving EDM2 EMA into pinned host RAM (0 B GPU VRAM) fits all 11.89B params at **81.928 GiB allocated**, lands the **best validation flow MSE (0.46927)**, and exports a LoRA half the size of native diffusers LoRA r=64 (**356.76 MB diffusers / 356.80 MB ComfyUI vs 713.36 MB native**). Fixing diffusion block grouping also cut over-promoted FP32 parameters from **42.6% (5.065B)** to **0.371% (44.17M)**.

### 10.3 Robotics VLA: LeRobot DiffusionPolicy (76.07M, 94.57% Conv1d, RX 7800 XT ROCm 6.4)

Trained on lerobot/pusht (MIT, bs=64, 50 physical gym-pusht rollouts per arm, 8/8 arms complete, 0 nonfinite events across two learning rates).

| Regime | Arm | Peak Alloc (MiB) | Opt State (MiB) | Final MSE | Success (n=50) | Avg Max Reward | Avg Sum Reward |
|---|---|---:|---:|---:|---:|---:|---:|
| lr=1e-4 (7,754 steps) | fp32_adamw | 2,276.17 | 580.34 | 0.03115 | 2/50 (4%) | 0.6901 | 107.97 |
| lr=1e-4 (7,754 steps) | bf16_rtn | 1,779.25 | 290.17 | 0.04568 | 0/50 (0%) | 0.2668 | 20.24 |
| lr=1e-4 (7,754 steps) | zipsr_bf16_int8_kahan | 1,796.86 | 153.12 | 0.03209 | 2/50 (4%) | 0.6811 | 110.19 |
| lr=1e-4 (7,754 steps) | zipsr_bf16_sr_noeco | 1,121.74 | 82.03 | 0.03191 | 1/50 (2%) | 0.6675 | 106.53 |
| lr=2.5e-5 (4,652 steps) | fp32_adamw | 1,670.84 | 580.34 | 0.04482 | 1/50 (2%) | 0.2349 | 16.49 |
| lr=2.5e-5 (4,652 steps) | bf16_rtn | 1,173.56 | 290.17 | 0.07757 | 0/50 (0%) | 0.1295 | 8.64 |
| lr=2.5e-5 (4,652 steps) | zipsr_bf16_int8_kahan | 1,199.66 | 153.86 | 0.04574 | 0/50 (0%) | 0.2474 | 18.19 |
| lr=2.5e-5 (4,652 steps) | zipsr_bf16_sr_noeco | 1,121.24 | 82.03 | 0.04567 | 0/50 (0%) | 0.2254 | 14.99 |

BF16 RTN stalls at both learning rates (0.04568 / 0.07757 MSE). Pure stochastic rounding (sr_noeco) already breaks stiction at **7.07x smaller optimizer state (82.03 MiB)** and matches FP32 train MSE, while adding Kahan (+1 B/p) consistently edges rollouts at both learning rates (**110.19 vs 106.53** at 1e-4; **18.19 vs 14.99** at 2.5e-5, slightly above FP32 at 2.5e-5). Note that median step time is ~252 ms across all three BF16 arms (including bf16_rtn at 256.57 ms) versus ~129 ms FP32—ROCm 6.4 gfx1101 BF16 Conv1d kernel overhead, not optimizer overhead.

All planned v0.2.5 / P1 fair ablations across LLM, diffusion/flow matching, RLVR, and robotics VLA are now harvested and published.

### 10.4 Hardening & Dual-Hardware Checks in v0.2.5

Before tagging v0.2.5, three parallel Red-Team audits closed **16/16 P1 blockers**: FNV-1a-64 signed-zero canonicalization (`canonicalize_signed_zero=True` default across Triton, CPU ref, and HSDP patrol), strict < FP32_MAX and overflow guards across all epilogues, bit-exact zero-LR Kahan no-op, cold-expert skipping and cross-device pulls on HostAnchorW0, and updated qwen3.5-4b / qwen3.6-35b-a3b calculator profiles.

- **CPU test suite:** 365/365 passing (2 skipped), ruff clean, static calculator build OK.
- **AMD RX 7800 XT (gfx1101, ROCm 6.4, post-Red-Team):** all_pass=True, **0 spills** across 12 compiled Triton variants, 28/32 cold experts bit-exact.
- **NVIDIA RTX PRO 6000 Blackwell (SM120, post-Red-Team v0.2.5):** all_pass=True, **0 spills** across 18 compiled Triton variants across all 5 kernels (fnv64 4, single_v3 3, fp8_epilogue 5, mxfp8_dual 3, target_ema 3), canonicalized signed-zero default enabled, cross-device Kahan pull PASS, and 28/32 cold experts bit-exact.

### 10.5 What Landed in v0.2.6 – v0.2.8.5 (A100 vs torchao, Real MoE, B200, io_uring FDP DCP, 9/9 TLA+ & De-Roughening)

Releases through `v0.2.8.5` closed out architecture hardening, independent Blackwell B200 verification, real sparse MoE evidence, formally verified storage bypass, and API/safety de-roughening:

- **Fair A100 80GB Memory & Speed Win vs `torchao 0.10.0` (post-`_mt_cache` fix, `pytorch/ao#5261`)**: After fixing stale gradient retention in `_mt_cache` (`v0.2.7`), matched weight-parity runs on `NVIDIA A100-SXM4-80GB` (`torch 2.14.1+cu130`, `CUDA 13.0`, `zipsr-adamw 0.2.7`) beat `torchao 0.10.0` on **both** memory and speed:
  - **1.5B**: steady peak **`6.678` vs `8.146 GiB` (`-1.468 GiB`)**, optimizer step median **`24.35` vs `158.03 ms` (`6.49×`)**, full step `265.96` vs `337.14 ms` (`15,400.6` vs `12,149.3 tok/s`).
  - **3.5B**: steady peak **`16.247` vs `18.449 GiB` (`-2.202 GiB`)**, optimizer step median **`55.45` vs `182.67 ms` (`3.29×`)**, faster than fused FP32 (`57.30 ms`).
- **Real Sparse MoE End-to-End (`OLMoE-1B-7B`, 6.92B, `transformers 5.24.1` 3D-fused × `openai/gsm8k`, A100 80GB)**: FP32 AdamW OOMs (`77.661 GiB` alloc, `110.71 GB` theoretical). ZipSR resident runs at **`33.511 GiB` (`3.0925 B/p`)** with val loss `1.3590 → 1.1160` (`-0.2430`, `0` NaN), and expert-paged state runs at **`26.807 GiB` (`2.0000 B/p`, `-6.70 GiB`)** with val loss `1.3600 → 1.1153` (`-0.2447`, `0` NaN).
- **Capturable Multi-Tensor CUDA Graph Fusion (`704 → 2` optimizer kernel nodes)**: Added `_zipsr_mt_cap_prep_kernel` and `O(1)` `UNIFORM_CTAS_PER_TENSOR` indexing (`64 × (1024, 1024)` BF16). On RX 7800 XT (`gfx1101`, ROCm 6.4), cold-L2 CUDA Graph latency dropped **`5,908.9 → 1,986.8 µs` (`2.974×`)** and eager **`5.38×`** with bit-exact parity. We also rejected `philox_rounds=4` after catching lag-128 inter-block autocorrelation (`z=+8.15`, `max_abs=0.09485`) and `8–16 B` spills at `nw=1` on `sm_100a`/`sm_120a`, keeping `DEFAULT_PHILOX_ROUNDS=7` and `num_warps=1`.
- **Independent Blackwell B200 Dual-Track Head-to-Head (`OloganAI`)**: On Modal B200 (`67.11M`, `8192×8192`, `128 MB` L2 flush, [ologan/sleek-experiments](https://github.com/ologan/sleek-experiments)): `sleek_zipsr_v4_hw` = **`202.72 us`**, `sleek_zipsr_v4_sw` = **`206.82 us`**, `torch_fused_adamw_fp32` = **`309.28 us`**, and `official_zipsr` (`triton_v3.py`, `nw=1`, `pr=7`) = **`489.47 us`** (`1.11 TB/s`; RTX 5070 Ti `sm_120a`: `751.6 us`, `3.31×` vs FP32). Hardware `cvt.rs.bf16x2.f32` contributes only **`4.10 us` (`2.0%`)** and is restricted to datacenter Blackwell `sm_100a`/`sm_103a` (unsupported on workstation `sm_120a` RTX 5090 / RTX PRO 6000); the primary B200 gap in pure Triton is 1D `nw=1` occupancy / ALU latency. `v0.2.8` upgrades the plugin ABI (`STATE_LAYOUT_CONTRACT`, `use_cautious`/`m_nf4_sr`, optional `ZipSRMultiTensorKernelBackend`) plus `cautious_semantics` and `state_layout_contract` conformance checks.
- **Path A `ZipSR-FDP` (`io_uring` `O_DIRECT` + NVMe FDP PyTorch DCP) & `9/9` TLA+**: Pure-Python Linux `x86_64` `io_uring` wrapper (zero C extensions, pure JSON `.metadata` codec with zero `pickle`, ZipSlip/`memmove` guards, `read_only` ROFS probing, `4KB` tail pad + `fstat` fallback, `EINTR` retry, Linux `>=6.16` `sqe->write_stream` gate, bounded streaming reads, and 2-rank `gloo` resharded load test). On local Linux `6.18.37` `ext4` NVMe (`256M` params): **`216.982 ms` (`3.7887 GB/s`, `3.062506 B/p`)** — **`2.225×`** faster than ZipSR POSIX (`482.850 ms`) and **`8.617×`** faster than FP32 POSIX (`1,869.768 ms`). `formal/check_tla.sh` runs **`9/9` TLC checks** (`2` safety proofs + `7` unshadowed negative-control mutants incl. `NoSlotReuseBeforeCQE` and `NoTornRecoveryOnCrash`) in CI.
- **`v0.2.8` Patches `1`–`5` Summary**: Adds fail-closed MoE expert layout signature guard (`F1`), SSM/GDN/Mamba2/MoE router precision islands + `looped_tied` VLA preset (`F2`), zero-scan `active_expert_mask` + `cold_wd_policy="lazy_exact"` with overflow-skip guard (`F3`), v2 `ZipSRFlatArenaKernelBackend` + `is_triton_pdl_safe()` ABI (`F4`), `ZipSRAdamW.switch_mode()`, `HostPolyakEMA` `mode="swa"`, CDNA3 `num_warps=2` / Blackwell `num_stages=1` launch defaults, immutable `tla2tools.jar v1.7.4`, and in **`v0.2.8.5`**: typed `PrecisionConfig`/`KernelConfig`/`MoEConfig` (`zipsr_adamw.core.config`) + 5 `profile=` presets (`Keep-7-Default`), PyTorch 2.6 `weights_only=True` / DCP `zipsr_meta["param_shapes"]`, structure-first FSDP2 MRO / AdaLN / MoE router grouping (`fp32_non_emb_2d_ratio <= 0.05` guard), streaming FP64 + HMT `rSVD` delta spectrum diagnostics, tail-weighted `1×` Host RAM `HostPolyakEMA`, `core_total_loc = 11,808` (`core_non_kernels_loc = 7,951`), and `565 passed, 3 skipped` CPU tests.

### 10.6 Closing the 124M Tail-PPL Gap: WSD `1-sqrt → 0.0` Shared-Trunk Parity on A100 80GB (2026-12-24)

To test our root-cause diagnosis on the remaining 124M Cosine tail-PPL gap (rare-token curvature plus Cosine's `0.1×` LR floor keeping BF16-SR diffusion alive), we ran a zero-confounder shared-trunk WSD benchmark (`1-sqrt → 0.0`, `seed=42`, `2.10B` tokens, `4,000` steps = `3,400` shared trunk + `600`-step cooldown, `emb_state_fp32=True`, `cautious_2d_only=True`, exact FP32 MATH SDPA on full `5,153`-item LAMBADA OpenAI and `248,832`-token WikiText-103) on `NVIDIA A100-SXM4-80GB` (`torch 2.14.1+cu130`, `zipsr-adamw 0.2.8.1`). Reproducible script: [`benchmarks/bench_gpt2_124m_wsd_4k.py`](https://github.com/a2o-labs/zipsr-adamw/blob/main/benchmarks/bench_gpt2_124m_wsd_4k.py). Across all 5 arms (`9,200` optimizer steps), there were **`0` non-finite events**, and **`6/8` ZipSR step-4000 endpoints cleared `PASS_PARITY`** (`LAMBADA <= FP32 + 1.5` and `FineWeb val <= FP32 + 0.005`):

| Arm / Endpoint (`step 4000`) | FineWeb val (`Δ`) | LAMBADA PPL (`Δ`) | Hits / `5,153` (`Δ`) | WT-103 PPL (`Δ`) | Peak Resv / Speed |
|---|---:|---:|---:|---:|---|
| `P1-FP32` (`AdamW fused`) | `3.522133` | `115.2322` | `1,213` | `51.2798` | `29.33 GiB` / `199.4k tok/s` |
| **`P1-C1` (`noeco + polyak_fp32`, `0 B` GPU)** | `3.52413` (`+0.0020`) | **`113.9413`** (**`-1.2909`**) | **`1,229`** (**`+16`**) | `51.051` (`-0.2288`) | **`25.73 GiB`** (`-3.60`) |
| `P1-C1` (`noeco + polyak_bf16_2d`) | `3.52413` (`+0.0020`) | `114.0909` (`-1.1413`) | `1,228` (`+15`) | `51.0508` (`-0.2290`) | `25.73 GiB` |
| `P1-C3` (`kahan + polyak_fp32`) | `3.523834` (`+0.0017`) | `114.0173` (`-1.2149`) | `1,215` (`+2`) | `50.998` (`-0.2818`) | `25.80 GiB` |
| **`P1-C2` (`kahan raw`, zero EMA)** | **`3.515099`** (**`-0.0070`**) | `116.6444` (`+1.4122`) | `1,193` | **`50.1358`** (**`-1.1440`**) | `25.80 GiB` / `193.5k tok/s` |
| `P1-C0` (`noeco raw`, zero EMA) | `3.515743` (`-0.0064`) | `116.6864` (`+1.4542`) | `1,186` | `50.2178` (`-1.0620`) | `25.73 GiB` / **`206.7k tok/s`** |

- **Two clean findings**: (1) `HostPolyakEMA(mode="polyak_window", window_size=300, update_every=2, restore_row_rms=True)` at **`0 B` extra GPU VRAM** beats `P1-FP32` outright on LAMBADA (`-1.29` PPL, `+16` hits) and WT-103 (`-0.23` PPL), even after rounding 2D weights back to BF16 (`114.0909`); (2) raw `bf16_int8_kahan` cooldown (and even zero-overhead `bf16_sr_noeco`, faster than fused FP32 at `206.7k tok/s`) beats FP32 on both FineWeb val (`-0.0070` / `-0.0064`) and WT-103 (`-1.14` / `-1.06`).
- **Honest boundaries**: `edm2_power` missed the LAMBADA threshold (`117.1871` / `117.2115`, `+1.95`/`+1.98` PPL) because its tail-heavy weighting tracks the raw endpoint too closely (though its FineWeb `3.516103` still beat FP32). This Phase 1 run is single-seed (`seed=42`, shared trunk eliminates fork variance); Phase 2A results on `Qwen/Qwen3.5-0.8B-Base` and the `4B-Base` preflight follow below.

### 10.7 Phase 2A Hybrid-Recurrent Parity: Qwen3.5-0.8B-Base WSD PASS_PARITY_QWEN35 and 4B-Base Preflight (2026-12-26)

To stress-test masterless optimization beyond pure dense Transformers, we ran Phase 2A on **Qwen/Qwen3.5-0.8B-Base** (hybrid Gated DeltaNet recurrent layers + 248k tied vocabulary, `visual.*` frozen on CPU, `A_log`/`dt_bias`/`embed_tokens`/norms in FP32, `conv1d` with `fp32_state=True`) on NVIDIA A100-SXM4-80GB (torch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0, transformers 5.24.1, zipsr-adamw v0.2.8 patch 2, fla 0.6.2). All four arms shared the identical deterministic FineWeb-Edu stream (seq_len 2048, mbs 8, ga 32, 524,288 tok/step, 400 steps = 209.7M tok, seed 42, `grad_ckpt=False`) and WSD 1-sqrt → 0.0 schedule (warmup 1..20, stable 21..320 at 3e-5, decay 321..400).

Across all 4 arms there were **0 non-finite events**, and **10/10 ZipSR step-400 endpoints cleared PASS_PARITY_QWEN35**, strictly beating P2A-FP32 on **both** full 5,153-item LAMBADA and 260,096-token WikiText-103:

| Arm & Endpoint (step 400) | FineWeb-Edu val (Δ) | LAMBADA PPL (Δ) | Hits / 5,153 | WT-103 PPL (Δ) | Peak Alloc / Resv |
|---|---:|---:|---:|---:|---|
| Step-0 Zero-Shot ref | 2.665488 | 11.6382 | 2,638 | 13.5367 | — |
| P2A-Trunk (step 320, raw) | 2.639932 | 13.9043 | 2,443 | 14.5416 | 66.4816 / 69.5645 GiB |
| **P2A-C1 (swa_full_fp32)** | 2.622696 (+0.001112) | **12.5715** (**-0.3969**, **-3.06%**) | **2,572** | 14.3287 (-0.1333) | **66.4816** / 73.0430 GiB |
| P2A-C1 (swa_tail50_fp32) | 2.622199 (+0.000615) | 12.6419 (-0.3265) | 2,565 | 14.3496 (-0.1124) | 66.4816 / 73.0430 GiB |
| **P2A-C1 (raw, zero SWA)** | 2.621983 (+0.000399) | 12.6883 (-0.2801) | 2,559 | **14.3221** (**-0.1399**) | 66.4816 / 73.0430 GiB |
| P2A-C2_C3 (swa_full_fp32) | 2.622611 (+0.001027) | 12.5912 (-0.3772) | 2,569 | 14.3330 (-0.1290) | 66.9454 / 73.2051 GiB |
| P2A-C2_C3 (swa_tail50_fp32) | 2.622071 (+0.000487) | 12.6554 (-0.3130) | 2,571 | 14.3548 (-0.1072) | 66.9454 / 73.2051 GiB |
| **P2A-C2_C3 (raw, zero SWA)** | **2.621818** (+0.000234) | 12.7177 (-0.2507) | 2,553 | 14.3269 (-0.1351) | 66.9454 / 73.2051 GiB |
| P2A-FP32 (fp32 baseline) | 2.621584 (0.000000) | 12.9684 (0.0000) | 2,527 | 14.4620 (0.0000) | 71.5522 / 73.6934 GiB |

- **Why 1-sqrt → 0.0 closes the loop**: At the end of the constant-LR plateau (step 320), P2A-Trunk trailed P2A-FP32 on LAMBADA (13.9043 vs 13.2339), though it led FineWeb-Edu (2.639932 vs 2.644915) and WT-103 (14.5416 vs 14.7538). Once the 1-sqrt → 0.0 cooldown ended (step 400), **even raw ZipSR without SWA** beat FP32 on both LAMBADA (12.6883 / 12.7177) and WT-103 (14.3221 / 14.3269), while P2A-C1 (swa_full_fp32) widened the LAMBADA lead to **-0.3969 PPL (+45 exact hits)** at **-5.0706 GiB** peak allocated VRAM (-0.6504 GiB peak reserved; max-VRAM ZipSR arm P2A-C2_C3 saves -0.4883 GiB). Casting 2D weights back to BF16 after SWA cost only +0.0251 PPL (P2A-C1, 12.5966) and +0.0129 PPL (P2A-C2_C3, 12.6041).
- **Live hot-switch & host-RAM guardrail**: P2A-C2_C3 hot-switched `bf16_sr_noeco` → `bf16_int8_kahan` at step 320 (186 Kahan tensors zero-initialized, 444,618,372 non-zero `kahan_i8` elements verified after 2 steps, 0 non-finite). `HostPolyakEMA(mode="swa", update_every=2, restore_row_rms=True)` held 144.57 GiB available host RAM with zero OOMs.
- **Qwen/Qwen3.5-4B-Base A100 80GB Preflight (grad_ckpt enabled)**: We originally targeted 4B-Base, but P2A-FP32 failed the 76.5 GiB reserved VRAM cap across every layout tested — (seq 2048, mbs 4) **OOM'd** (77.041 GiB), and (seq 2048, mbs 2) hit 76.654 GiB alloc / **77.920 GiB** reserved (3,106.4 tok/s). By contrast, ZipSR `bf16_sr_noeco` (seq 2048, mbs 4) ran cleanly at 44.896 GiB alloc / **50.947 GiB** reserved (**-26.973 GiB** reserved, **3,767.4 tok/s**, **+21.28%** faster), triggering the pre-registered fallback to 0.8B-Base for the 4-arm FP32 parity test.
- **Honest scope limits**: Single-seed (seed 42); 0.8B-Base fallback rather than full 4B-Base 400-step training; `conv1d.weight` ran with `fp32_state=True` over native BF16 weights on v0.2.8 patch 2; and `sub_ulp_update_ratio` logged 0.0 due to an upstream telemetry-wiring omission in `core/step_dispatch.py` (`monitor_row`/`monitor_cnt` omitted in `flush_mt_buckets`) in v0.2.8 patch 2 when P2A ran (already wired in main / v0.2.8 patch 3+ via commit fae3f37).

## 11. Prior Production Checks, v0.2.0 GA Fixes, and Intentional Boundaries

Across our release progression from v0.1.0 through v0.2.5, core distributed and compiler checks stayed green:

- **SM120 CUDA:** torch.compile Inductor fullgraph mode hits zero graph breaks. CUDAGraph passes 4/4 combos, and capturable SR leaves 0/4096 frozen elements. ZipSRState4Bit holds 1.0625 B/p physical at 774M equiv. MuonWithZipSRAux and offline transformers 5.24.1 Trainer(bf16=True) both pass.
- **Dual Tesla T4 NCCL (bf16 and fp32):** DDP async transient FP32 passes cleanly. FSDP2 + DTensor + ZipSRState4Bit DCP reshard gives 0.0 diff, plain ZipSRAdamW DCP works with allow_dcp_stripped=True, uneven [191,128] shards pass, and FSDP2 lm_head + chunked CE pass.

Before cutting v0.2.0 GA, an adversarial audit caught five bugs we locked down with regressions: (1) resolving logical shapes instead of (0,) sentinel shapes in pager state dicts; (2) merging host_weights from both expert and layer pagers during weight sync; (3) enforcing named-param split rules in ZipSRHostOptimizer; (4) clearing CPython-recycled temporary GPU slab IDs from the FP32 state decision cache; and (5) unifying all video/chart host-RAM labels to GiB.

Intentional boundaries stay explicit: `step_in_backward=True` skips synchronous global max_grad_norm (use `lagged_global_clip=True` on 1 GPU) and vanilla DDP/DTensor (use FSDP2StepInBackwardController for FSDP2); auto transient FP32 accumulation activates at grad_accum >= 5 (lower to 2 for sensitive SFT/RLVR runs); grouped 3D/4D MoE Triton kernels support capturable=True, CUDAGraph, and Tensor lr in the core path while intentionally failing closed (refusing capture) when sparse_pg_indexing=True or expert_id_map is not None; and cold-MoE NVMe spill / FP8 E4M3 weights intentionally fail closed with NotImplementedError.

## 12. Why v0.3.0 Is Still Held — 5 Hardware PRs Welcome

I am building this solo with one RX 7800 XT and single-GPU cloud credits. The v0.3.0 distributed code—single-pass FP8/MXFP8 epilogue, Async DCP N → N-k shrink, 4D parallelism with HSDP replica hash patrol, zero-sync monitoring, and capturable MoE3D CUDAGraph (core path; sparse_pg_indexing and expert_id_map fail closed)—is already in the repository. I am holding the v0.3.0 tag until real **16–32 GPU IB/RoCE or MI300X multi-node scaling traces** land.

| # | Hardware Target | What to Run | Entry Point |
|---:|---|---|---|
| 1 | 16–32 GPU IB NDR / 400GbE RoCEv2 (H100/H200/B200) | 7B–32B weak scaling, zero HSDP drift, Async DCP shrink | benchmarks/verify_m32_async_dcp_stall.py |
| 2 | 8–32 GPU FSDP2 FP8/MXFP8 | End-to-end MFU delta from single-pass FP8/MXFP8 epilogue | benchmarks/verify_m31_fp8_mxfp8_epilogue.py |
| 3 | AMD CDNA3 (MI300X / MI350X) | Wave64 tuning, opt.step() vs fused AdamW, 8-GPU RCCL | benchmarks/bsz_crossover_bench.py |
| 4 | Intel XPU (torch.xpu + triton-xpu) | First live silicon check of the XPU cache path | tests/gpu/ |
| 5 | Multi-GPU frameworks + 124M ablation | TorchTitan, torchao, vLLM V1, SGLang, TRL, verl, Axolotl, MegaTrain | docs/upstream_prs/ |

If you care about automated research loops, edge and open-source models, and AI-native-for-anything tooling, reach out about joining **A2O Labs** and **AntiAnthropic** as a co-founder. Fair warning up front: I may never raise VC, you will probably be doing a lot of unpaid work, and you will have to put up with my rough edges.

## Quick Install

```bash
# Core / CPU / AMD ROCm (do NOT install [triton] on ROCm!)
pip install -U zipsr-adamw

# CUDA Triton kernels (CUDA only)
pip install -U "zipsr-adamw[triton]"
```

## Acknowledgments

Thanks to **AMD Developer Cloud** for compute resources supporting our ROCm and low-precision engineering work, alongside our local AMD Radeon RX 7800 XT (ROCm 6.4) box, Google Colab (RTX PRO 6000 Blackwell SM120 / A100 SM80), and Kaggle (2x Tesla T4 NCCL verification). Thanks as well to Hanchi Sun for prompting the MegaTrain crossover and host-RAM stress test, and to the open-source teams behind PyTorch, torchao, Cautious Optimizers, bitsandbytes, nubank/adamw4bit, Muon, TRL, verl, vLLM, and SGLang.
