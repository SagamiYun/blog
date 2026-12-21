+++
title = "24 Hours From v0.1.0 to v0.2.0: Single-GPU RLVR, 2.52x ROCm Comeback, and 50B Host Paging"
description = "One-day engineering log for ZipSRAdamW v0.1.1 through v0.2.0: 2.52x RX 7800 XT ROCm comeback, 0 B GPU HostPolyakEMA (-5.38 LAMBADA PPL), 1.97 ms vLLM/SGLang BF16 RLVR sync, BS=1..64 crossover (+31.6%), and MegaTrain-orthogonal 15B OOM to 50B host paging."
date = 2026-12-21
authors = ["Kit Kyo · A2O Labs"]

[taxonomies]
tags = ["optimization", "gpu-kernels", "triton", "rlvr", "low-precision", "llm-training"]

[extra]
show_author = true
math = true
+++

Yesterday we published [ZipSRAdamW v0.1.0](/blog/zipsr-adamw-deleting-fp32-master-copy/) with two honest sore spots sitting right in the middle of the post: our OSS Triton `v3.1` kernel had dropped to `0.78x` on an AMD RX 7800 XT under Wave64, and `GPT-2 124M` LAMBADA perplexity trailed FP32 AdamW at `118.7` vs `109.2`. Roughly 24 hours later, we have pushed `v0.1.1`, `v0.1.2`, and `v0.1.3` to PyPI and built out the `v0.2.0` stack (`M2.1`–`M2.6`) targeting one clear wedge: **single-GPU fine-tuning and small-scale RL (1–2 card GRPO / RLVR)**.

Why move this fast on that specific regime? Because 16 GB to 24 GB single-GPU SFT and 1–2 card RLVR are where standard `12.0 B/p` FP32-master AdamW hurts worst. Your policy weights, optimizer state, log-probability pass, and `vLLM` or `SGLang` rollout engine all fight for the same HBM. Every byte you delete from the optimizer turns directly into rollout KV cache, larger micro-batches, or turning off `+33%` activation recomputation.

**Links:** [GitHub (`a2o-labs/zipsr-adamw`)](https://github.com/a2o-labs/zipsr-adamw) · [Release `v0.2.0` (wheel + videos + chart)](https://github.com/a2o-labs/zipsr-adamw/releases/tag/v0.2.0) · [45s Zero-Shake Video (1440p60)](https://github.com/a2o-labs/zipsr-adamw/releases/download/v0.2.0/zipsr_v020_launch_1440p60.mp4) · [PyPI (`zipsr-adamw`)](https://pypi.org/project/zipsr-adamw/) · [v0.1.0 Architecture Post](/blog/zipsr-adamw-deleting-fp32-master-copy/) · [Paper PDF (`v1r2`, `arXiv:submit/8559921`)](https://github.com/a2o-labs/zipsr-adamw/releases/download/v0.1.0/zipsr_adamw_v1r2_paper.pdf)

## 1. Closing Yesterday's Two Weak Spots (`v0.1.1` and `v0.1.3`)

Start with the two numbers that annoyed me most yesterday. Both are fixed.

First, **AMD RX 7800 XT (ROCm 6.4, Triton 3.5.1, `gfx1101`)**. In `v0.1.0`, the OSS `v3.1` kernel ran slower than fused FP32 AdamW (`0.779x` on `124M`, `0.825x` on `125M`) because Wave64 register pressure spilled and our launch profile was tuned for NVIDIA SM80/SM120. In `v0.1.1`, we split `IS_HIP` launch defaults (`num_warps=1`, `num_stages=1`, `waves_per_eu=2`, `blocks_per_program_mt=4`), moved 64-bit block bases into scalar SGPRs, and switched to `_philox4x32_scalar_hi`. Zero VGPR or SGPR spills remain.

| Model (RX 7800 XT, ROCm 6.4) | AdamW Fused (ms) | ZipSR v0.1.0 (ms) | ZipSR v0.1.1+ (ms) | Speedup vs Fused | Live Alloc (GiB) |
|---|---:|---:|---:|---:|---:|
| GPT-2 124M equiv (124.4M) | 9.05 | 11.73 | 3.59 | 2.52x | 0.75 vs 1.86 |
| ModernLlama 125M equiv (134.1M) | 9.36 | 11.52 | 3.89 | 2.41x | 0.74 vs 2.00 |

One packaging rule stays mandatory on AMD: never run `pip install "zipsr-adamw[triton]"` on ROCm, or PyPI `triton` will clobber `pytorch-triton-rocm`. Keep the Triton wheel bundled with ROCm PyTorch.

Second, **tail LAMBADA perplexity**. Why did `BF16` stochastic rounding leave a small tail gap on `124M`? Near the end of cosine decay, unbiased `BF16` quantization noise ($\pm 2^{-8} \approx 3.91 \times 10^{-3}$ around $1.0$) acts like a tiny constant temperature around the minimum. In `v0.1.3`, we added `HostPolyakEMA`: an asynchronous FP32 Polyak/EMA shadow living strictly in pinned host RAM (`0 B` GPU VRAM delta, default `update_every=10` to amortize D2H wait on `3B+` models). Running it over the tail of the exact `GPT-2 124M` `4,000`-step (`2.1B` tokens) RX 7800 XT run dropped **LAMBADA perplexity from `120.53` to `115.15` (`-5.38`)**, nudged FineWeb validation loss from `3.5163` to `3.5073`, and lifted 4-benchmark macro zero-shot accuracy to **`38.50%`** vs **`38.13%`** for FP32 AdamW—at `0.00 GiB` extra GPU VRAM.

## 2. Built for Single-GPU Fine-Tuning and Small-Scale RLVR / GRPO

In single-GPU or 2-GPU GRPO / RLVR, optimizer memory is only half the pain. The other half is moving updated weights from the trainer to `vLLM` or `SGLang` without burning seconds or introducing silent train-vs-infer precision drift, plus keeping log-probability and entropy passes from blowing up VRAM on `152k`-token vocabularies.

Because ZipSRAdamW trains directly on unbiased `BF16` weights on all dense 2D matrices (`3.0625 B/p` persistent on 2D layers, `3.15–3.23 B/p` end-to-end), there is no FP32 master copy to downcast and no quantized weight format to dequantize before rollout. That gave us a clean end-to-end RL stack inside one Apache-2.0 (`torch>=2.4`) package:

- **Zero-copy BF16 weight push (`ZipSRWeightSync`, `M2.3`):** Packs parameters via `FlattenedTensorBucket` (`0.74 ms` bucket pack on SM120) and pushes directly into `vLLM V1` or `SGLang` (`colocate_ipc` or `nccl_bucketed`). Measured push latency on RTX PRO 6000 Blackwell (SM120): **`1.97 ms`** at `1.5B` (`0.668 GB` pushed) and **`5.23 ms`** at `3.5B` (`2.118 GB` pushed), with `0.0` max abs diff and `0` nonfinite values.
- **Unbiased FP32-to-BF16 cast on `Emb32/LN32`:** Embeddings and 1D norms stay in FP32 during training (~`14–15%` of parameters on `152k`-vocab models). Rather than round-to-nearest truncation during rollout sync, `sr_cast_fp32_to_bf16` uses Philox-7 stochastic rounding (`0 / 65,536` uint16 mismatches vs reference; `2.73 ms` at `512.8 GB/s` on RX 7800 XT ROCm 6.4).
- **Zero-sync RLVR logprobs & entropy (`chunked_per_token_logps_and_entropy`):** Exact chunked per-token log-probabilities and Shannon entropy with causal-shift leakage guards (`shift_inputs=True`), zero `.item()` host syncs, and `0` Dynamo graph breaks under `torch.compile(fullgraph=True)`.
- **Single-GPU `step_in_backward` survival (`v0.1.2`):** Added zero-host-sync `lagged_global_clip=True` inside `ZipsrEmb32StepController` (reusing the Triton `lr_scale_t` path) so one dirty RL rollout spike does not wreck an unclipped single-GPU run, alongside `ZipSRGRPOTrainer` (TRL), `ZipSRVerlAdamW` (`verl v1`), `ZipSRAxolotlPlugin`, and `ZipSRTrainerMixin` (LLaMA-Factory).

On a 16 GB consumer card, our `Qwen2.5-1.5B` RLVR stability check still peaks at **`10.68 GiB`** reserved VRAM; `3.48B` fits in `13.3–14.3 GiB` (`step_in_backward`, `ga=1`); and `6.74B` fits in **`17.79 GiB`** reserved with `CPUOffloadZipSR` (`0 B` GPU optimizer state).

## 3. Answering the Large-Batch and MegaTrain Question

Yesterday Hanchi Sun (MegaTrain) asked the right skeptical question on X: *why run small batch sizes in the first place if host-to-GPU layer streaming hides PCIe latency at large batches?* Instead of arguing theory, we ran both experiments on the same NVIDIA RTX PRO 6000 Blackwell Server Edition (`94.97 GiB` usable VRAM, `176.88 GiB` `MemTotal`, `170.84 GiB` `MemAvailable`, `0` swap).

### 3.1 Same-GPU `BS = 1..64` Crossover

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

### 3.2 Orthogonal Host Streaming: `15B` OOM to `50B` on `176.88 GiB` Host RAM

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

## 4. Dual-Paged MoE, Bidirectional `zipsr-convert`, and 3-Byte Muon

Three more subsystems landed in the same 24-hour sprint:

- **Dual-paged 3D/4D MoE (`ExpertPagedZipSR(page_mode="weights_and_states")`, `M2.1`):** Relocates cold `BF16` expert weights alongside 4-bit states into 4KB pinned host slabs while keeping exact $\theta\_t = q\_t$ masterless SR semantics, paired with a spare-VRAM `ExpertLRUCache` and `Lazy-Step` zero-grad cold skip. On SM120 verification, GPU expert weights dropped from `385 MiB` to `1 MiB` (`146.98 MiB` peak alloc), LRU hit rate reached `92.9%`, and cold-expert max diff stayed `0.0`. On earlier live MoE runs, `MiniCPM5-15B-A2.5B` hit `62.47%` cold-expert skip and `LFM2.5-24B-A2B` saved `~3.49 GB` of state after fixing conv-parameter grouping (`503.5M -> 184.3K` FP32 conv params).
- **Bidirectional migration (`zipsr-convert`, `M2.2`):** Converts checkpoints between `AdamW`, `bitsandbytes`, `torchao`, and `ZipSR` (single-GPU or DCP), plus clean Hugging Face `safetensors` export with tied-weight deduplication and optional `HostPolyakEMA` folding. On SM120 mid-run migration (`step 30 -> 31`), checkpoint size dropped from `949 MB` to `126.3 MB` (`7.51x`) with **`0.0` step-31 loss jump** (`0.0` step-101 diff on RX 7800 XT ROCm as well).
- **Opt-in 3-byte `MuonWithZipSRAux` (`M2.5`):** Packs 2D Muon momentum into row-wise block-128 symmetric `INT8` (`1.03125 B/p` FP32-scale, `1.007812 B/p` E8M0-scale) plus Philox-7 `BF16` SR weight writeback (`2.0 B/p`), cutting the 2D Muon trunk from `8.0 B/p` to **`3.03125 B/p`** (or **`3.007812 B/p`** with E8M0 scale; strictly zero 4-bit Muon momentum, standard quintic Newton-Schulz only). On SM120, it runs **`1.31x` faster** than FP32 Muon (`2.537` vs `3.314 ms`, `+0.00097` loss delta). On our complete `9/9` RX 7800 XT ROCm 6.4 3-seed gate (`GPTSimple162M`, `400` steps, `26.2M` tokens/run across seeds `5101`, `5131`, `5161`), **both** modes cleared `KILL-MM-2` with `ADOPT_DEFAULT`, `0` fallbacks, and `0` spills: FP32-scale hit mean val delta **`+0.001414`** (`max +0.001925`, median step latency **`0.9918x`**), and E8M0-scale hit mean val delta **`+0.001320`** (`max +0.001686`, median step latency **`0.9912x`**). `fp32` momentum remains default so callers opt in explicitly via `muon_momentum_mode="int8_block128"`.
- **Offline estimator (`zipsr-calc`, `M2.4`):** CLI + zero-CDN static VRAM/configuration calculator covering 16 GB to 96 GB cards across `TRL`, `verl v1`, `Axolotl`, and raw PyTorch.

## 5. `v0.2.0` GA Shipped: Post-Audit Fixes and Honest Boundaries

**`v0.2.0` is now tagged and published on GitHub Releases** (`zipsr_adamw-0.2.0-py3-none-any.whl`, `sha16=69014bde142be150`, alongside the re-rendered zero-shake 45s launch video and updated 300 DPI host-RAM chart).

Before cutting the final wheel, our second read-only adversarial audit plus live SM120 smoke check caught five real bugs we fixed and locked down with regression tests:

1. `(0,)` sentinel parameters in `LayerPagedZipSR` and dual-paged `ExpertPagedZipSR` stamped `"param_shape": (0,)` into `pager.state_dict()`; `optim.py` now resolves `_zipsr_logical_shape` and `convert.py` falls back cleanly on `(0,)` sentinels (`to-adamw` verified live on SM120).
2. `ZipSRWeightSync.push_weights()` now merges `host_weights` from both `model._zipsr_expert_pager` and `model._zipsr_layer_pager` (`11` tensors pushed, `0` empty sentinels on SM120).
3. `ZipSRHostOptimizer` now enforces `split_zipsr_named_params` on decay/no-decay `param_groups`, refuses silent BF16 demotion on unnamed iterators, skips detachment on shared flat CPU master buffers, and writes back newly allocated state keys (`kahan_i8`).
4. Our live SM120 GA smoke test caught a CPython pointer-recycling bug in `_fp32_state_decision_cache`: temporary GPU slab views (`d_w`) could reuse the `id()` of a prior 4-bit param and cause protected FP32 params to raise `KeyError: 'm_q'` under `lr_scale != 1.0`. The cache now stores only registered live parameters and is cleared on `d_w` teardown.
5. In the launch video and 300 DPI chart, all host-RAM ceiling/axis labels were unified to `GiB`, `Station 2` plots exact live measured `VmHWM` rows (`143.8 GiB @ 50B`), and the `15B` `SIGKILL` marker notes `170.8 GiB avail`.

Final `v0.2.0` gates: `214 passed, 3 skipped, 0 failed` in the triton-free CPU suite (`torch 2.15.0+cpu`), `ruff` clean, and live SM120 GA verification `all_pass: true` (`1.62 s`). Intentional design boundaries remain unchanged: `step_in_backward=True` skips synchronous global `max_grad_norm` (use `lagged_global_clip=True` on 1 GPU) and `DDP`/`DTensor` (use `FSDP2StepInBackwardController` for FSDP2); `use_transient_fp32_grad="auto"` turns on at `grad_accum >= 5` (pass `transient_fp32_min_grad_accum=2` for sensitive SFT/RLVR `ga=2..4` runs); grouped 3D/4D MoE Triton kernels do not yet support `capturable=True`; and `nvme_spill_dir` / `fp8_e4m3` cold MoE weights intentionally fail closed with `NotImplementedError`.

## Acknowledgments

Thanks to **AMD Developer Cloud** for compute resources supporting our ROCm and low-precision engineering work, alongside our local AMD Radeon RX 7800 XT (ROCm 6.4) box, Google Colab (RTX PRO 6000 Blackwell SM120 / A100 SM80), and Kaggle (2x Tesla T4 NCCL verification). Thanks as well to Hanchi Sun for prompting the MegaTrain crossover and host-RAM stress test, and to the open-source teams behind PyTorch, `torchao`, Cautious Optimizers, `bitsandbytes`, `nubank/adamw4bit`, `Muon`, `TRL`, `verl`, `vLLM`, and `SGLang`.
