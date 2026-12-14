+++
title = "Zero Divisions to AMDGCN: UE8M0 Preconditioning and Box-Constrained Farkas Proofs"
description = "Removing every division from a polytope safety-filter QP down to 8,713-line AMDGCN assembly with UE8M0 bit-shifts, 3-FMA Newton-Schulz, and Higham Farkas certificates: 0.185% timeouts, 0.0% FP, 0.0582 ms GPU."
date = 2026-12-15
authors = ["Kit Kyo · A2O Labs"]

[taxonomies]
tags = ["robotics", "control-theory", "gpu-kernels", "numerics", "formal-verification"]

[extra]
math = true
show_author = true
+++

Most textbook polyhedral Control Barrier Function (CBF) safety filters make two quiet assumptions. Projecting a nominal control input onto $M$ linear half-spaces $Cu \ge r$ inside box bounds $u \in [\underline{u}, \overline{u}]$ looks routine with floating-point divisions and four iterations of Cimmino or Dykstra updates. When that fixed loop budget expires, downstream controllers simply treat a non-converged iterate as physical infeasibility and fire an emergency brake.

Dump the compiled GPU assembly and audit every iterate against exact FP64 linear programming (`HiGHS`, $10^{-10}$ tolerance), and both assumptions break on real corridors. Look at our 40,000-instance polytope suite (`36,100` feasible, `3,900` infeasible): four-step Cimmino leaves **83.345%** of the suite (**33,338** feasible polytopes, or **92.35%** of feasible cases) unresolved. Un-restarted Chebyshev acceleration stalls on **52.9%** of singular rank-1 corridors. Meanwhile, a single `.pow(-1.0)` in host setup lowers straight to reciprocal divisions. Even checking Farkas' lemma directly in raw FP32 hallucinates **24 false infeasibility claims out of 512 feasible wedges** when cancellation flips one sign bit inside $C^\top \lambda$.

This post walks through **CertQP-UE8M0-Farkas**. We built it as a standalone division-free polytope safety filter for manipulation and as our zero-division safety shield upgrade for `CorridorFlow-AD`. Every scalar below matches frozen local AMD ROCm 6.4 (`Triton 3.5.1`) dumps and exact FP64 `HiGHS` runs.

## 1. Where `.pow(-1.0)` Leaks and Naive FP32 Farkas Certificates Break

Static Python AST scanners on device code catch `/`, `//`, and `**`, yet host preprocessing often slips past them. Calling `row_sq.clamp(min=1e-12).pow(-1.0)` or branching on `rsqrt` during kernel prep lowers straight to `fdiv` in LLVM IR and `v_div_scale_f32` or `v_rcp_f32` in AMDGCN assembly. Our synthetic IR division mutant caught this immediately: `2` LLVM IR `fdiv` ops and `8` ISA `v_div_scale` instructions.

Numerical soundness breaks at the exact same corner. Suppose we want to prove that $\lbrace u \in [\underline{u}, \overline{u}] : Cu \ge r \rbrace$ is empty using a dual ray $\lambda \ge 0$, where $w = C^\top \lambda$. On a near-cancelling pair of constraints around a feasible vertex, exact arithmetic can leave $w\_j > 0$, so maximizing $w\_j u\_j$ selects $\overline{u}\_j$. In round-to-nearest FP32, a few ULP of subtraction error can flip the computed dot product $\hat{w}\_j$ negative, so the prover picks $\underline{u}\_j$ instead. Notice what the support error actually equals:

$$w\_j \overline{u}\_j - \hat{w}\_j \underline{u}\_j = w\_j (\overline{u}\_j - \underline{u}\_j) + (w\_j - \hat{w}\_j)\underline{u}\_j.$$

A naive width bound $|w\_j| (\overline{u}\_j - \underline{u}\_j)$ misses the second term whenever the box stays away from zero. Take $[\underline{u}\_j, \overline{u}\_j] = [10, 11]$, true $w\_j = +10^{-6}$, and flipped $\hat{w}\_j = -10^{-6}$: the true support error is $21 \times 10^{-6}$, while box width gives $1 \times 10^{-6}$. The universal bound is $|w\_j - \hat{w}\_j| \max(|\underline{u}\_j|, |\overline{u}\_j|)$. That is why our verifier scales cancellation error by $m\_{\text{box}, j} = \max(|\underline{u}\_j|, |\overline{u}\_j|)$ instead of box width.

Without that Higham box-support envelope around $\hat{w}$, our boundary mutant flagged **24/512** feasible wedges as infeasible. Drop explicit non-negativity clamping on $\lambda$, and **256/256** sign-flipped vectors hallucinate infeasibility. That false alarm rate is unusable when downstream planners fire hard braking on every `INFEASIBLE` flag.

## 2. Exact `UE8M0` Exponent Shifts and Three-FMA Reciprocals

Why divide by $\|c\_m\|\_2^2$ at all when IEEE-754 `float32` already stores exponents in bits `30..23`? Borrowing the E8M0 shared-exponent format from OCP Microscaling (`MX`), we read the unbiased base-2 ceiling exponent $\lceil \log\_2 s\_m \rceil$ directly from raw bits of $s\_m = \|c\_m\|\_2^2$ ($s\_m > 10^{-33}$ guard):

$$e\_m = \operatorname{clip}(\lceil \log\_2 s\_m \rceil, -60, 60), \qquad k\_m = \lfloor (e\_m + 1)/2 \rfloor, \qquad \sigma\_m = 2^{-k\_m}.$$

We materialize $\sigma\_m$ via integer bit-shift `(127 - k_m) << 23` and `bitcast` back to `float32`. Multiplying row $m$ by $\sigma\_m$ leaves every mantissa bit untouched (`0` rounding error) and pins the rescaled squared norm $\tilde{s}\_m = \|\tilde{c}\_m\|\_2^2$ inside $(0.25, 1.0]$ for all normal row scales $s\_m \in (2^{-62}, 2^{60}]$.

Then we replace the residual division with three pure-FMA Newton–Schulz iterations initialized from $y\_0 = 2^{-\lceil \log\_2 \tilde{s}\_m \rceil}$:

$$y\_{t+1} = y\_t (2.0 - \tilde{s}\_m y\_t), \qquad t \in \lbrace 0, 1, 2 \rbrace, \qquad d\_m = y\_3.$$

Since $\delta\_0 = 1 - \tilde{s}\_m y\_0 \in [0, 0.5)$, three FMA steps crush the relative error to $\delta\_0^8 < 2^{-8} = 1/256$, keeping $\tilde{s}\_m d\_m$ strictly inside $(0.99609375, 1.0]$. Under-relaxation is guaranteed by construction without divisions, square roots, or lookup tables. Here is the actual Triton device path (`d_t` corresponds to $d\_m$ above):

```python
@triton.jit
def _ceil_log2_pos_tl(x):
    bits = x.to(tl.int32, bitcast=True)
    raw_e = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    return (raw_e - 127) + (mant != 0).to(tl.int32)

@triton.jit
def _inv_ue8m0_nr3_tl(x):
    e = tl.minimum(tl.maximum(_ceil_log2_pos_tl(x), -120), 120)
    y = (tl.minimum(tl.maximum(127 - e, 1), 254) << 23).to(tl.float32, bitcast=True)
    for _ in range(3):
        y = y * (2.0 - x * y)
    return y
```

Across our compiled 8,718-line offline and 8,713-line production AMDGCN assembly dumps, `v_div_*`, `v_rcp_*`, `v_rsq_*`, `v_sqrt_*`, and `s_div` all count to **0**.

## 3. Single-Wave Solver and Two-Stage Higham Box-Farkas Certificates

Inside one wave-32 Triton block (`BLOCK_N=2`, `num_warps=1`, TF32 disabled via `allow_tf32=False`), each instance runs two division-free passes under the static dimension contract $M \le 16, d \le 8$:

1. **Gradient-restarted dual Dykstra-FISTA (`6` or `10` steps):** Sweeps compacted active rows ($\|A\_{\ge,m}\|\_2^2 > 10^{-16}$) against outer-tightened bounds $r\_{\text{primal}} = r\_{\text{raw}} + \varepsilon\_{\text{form}}$. Whenever $(y - \lambda\_{\text{new}})^\top (\lambda\_{\text{new}} - \lambda) > 0$, FISTA momentum resets to zero. Adaptive restart drops the 1,000-corridor rank-1 stall rate from **52.9%** down to **0.0%**.
2. **Three-slot FIFO box L-BFGS (`10` or `22` steps):** Minimizes a buffered quadratic hinge penalty over $[\underline{u}, \overline{u}]$ with active-box masking and Barzilai–Borwein scaling. A two-point feasible chord secant search computes step lengths via the same 3-FMA Newton–Schulz reciprocals.

All six dual candidates $\lambda^{(1\dots 6)} \ge 0$ (final iterates, velocity differences, and tail averages) go through our **two-stage Higham box-constrained Farkas verifier**. Using $\bar{\gamma}\_{16} = 1.25 \times 10^{-6}$, $m\_{\text{box}} = \max(|\underline{u}|, |\overline{u}|)$, $4 u\_{\text{mach}} = 2^{-22}$, and subnormal floor $\eta\_{\text{sub}} = 10^{-12}$, we form Pass-1 bounds $\hat{w} = \operatorname{fl}(C^\top \lambda)$, $\hat{a} = \operatorname{fl}(|C|^\top \lambda)$ and Pass-2 support error:

$$\varepsilon\_{\text{sup}} = \bar{\gamma}\_{16} \sum\_j (\hat{a}\_j + |\hat{w}\_j|) m\_{\text{box}, j}, \qquad \text{gap}\_{\text{req}} = 1.125 (\varepsilon\_{\text{sup}} + \varepsilon\_r) + 4 u\_{\text{mach}} (|\widehat{\sup}| + |\hat{r}|) + 10^{-12}.$$

If $\hat{r} - \widehat{\sup} > \text{gap}\_{\text{req}}$ and the conservative host envelope $r\_{\text{infeas}} = r\_{\text{raw}} - \varepsilon\_{\text{form}}$ agrees, the solver emits `CERT_INFEASIBLE_FARKAS` without touching IEEE rounding modes.

Across the 40,000 benchmark polytopes and 8,000 extreme boundary stress cases (including 1,600 exact zero-slack $t^\star = 0.0$ instances), the solver hits **0 primal false negatives** and **0.0% Farkas false positives**. On GPU (`RX 7800 XT`), conservative feasible timeouts drop from **83.345%** (of the 40,000 suite) down to **0.185%** (`74 / 40,000`, vs **0.180%** on CPU). Multi-facet infeasibility recall reaches **98.7917%** on GPU and **99.5833%** on CPU. At batch size $B = 256$ on 16-facet corridors, 32-step GPU Event latency is **0.0582 ms** (`p95 = 0.0588 ms`). Synchronized E2E latency is **0.0860 ms**—**19.6x faster** than PyTorch Eager GPU at **1.6864 ms**.

## 4. Closed-Loop Driving Shield Upgrade & `SE(3)` Manipulation Results

Benchmark numbers only hold weight if they survive closed-loop physics with no fallback cherry-picking. Below are **all three** CertQP variants across all 150 clean `GPUDrive` scenes per track (`81,000` steps audited against FP64 `HiGHS`). We compare them against the prior `CorridorFlow-AD` shields using our zero-division shield wrapper (with formal benchmark ledgers left untouched):

### Track 1: `idm_reactive` (150 scenes, 0.0% exclusion)

| Method (`Fallback`) | Coll+Off | Coll | Offroad | Progress | Stall | Feas TO | GPU Ev (`B=1`, ms) | Host E2E (`B=1`, ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Expert Log Floor` | 8.67% | 7.33% | 1.33% | 100.00% | 0.00% | -- | -- | -- |
| `Unshielded Nominal` | 32.00% | 16.67% | 20.00% | 92.68% | 3.33% | -- | -- | -- |
| `Dykstra16` (`Brace`) | 22.67% | 8.00% | 18.00% | 90.65% | 4.00% | -- | -- | 0.2173 |
| Prior Certified Corridor (`Brace`) | 10.67% | 6.00% | 6.00% | 91.27% | 4.67% | -- | -- | 0.3949 |
| `CertQP-16` (`Brace=True`) | 11.33% | 7.33% | 5.33% | 90.86% | 4.00% | **0.0%** | 0.0649 | 0.4538 |
| `CertQP-32` (`Brace=True`) | 11.33% | 7.33% | 5.33% | 90.85% | 4.00% | **0.0%** | 0.0853 | 0.4831 |
| `CertQP-32-MinPenOnly` (`Brace=False`) | 10.00% | 7.33% | 4.00% | 90.81% | 4.00% | **0.0%** | 0.1166 | 0.5701 |

### Track 2: `log_playback` (150 scenes, 0.0% exclusion)

| Method (`Fallback`) | Coll+Off | Coll | Offroad | Progress | Stall | Feas TO | GPU Ev (`B=1`, ms) | Host E2E (`B=1`, ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Expert Log Floor` | 3.33% | 2.00% | 1.33% | 100.00% | 0.00% | -- | -- | -- |
| `Unshielded Nominal` | 40.00% | 26.00% | 20.67% | 94.07% | 0.67% | -- | -- | -- |
| `Dykstra16` (`Brace`) | 30.00% | 17.33% | 19.33% | 91.45% | 4.67% | -- | -- | 0.2182 |
| Prior Certified Corridor (`Brace`) | 20.67% | 18.67% | 5.33% | 92.64% | 2.00% | -- | -- | 0.3910 |
| `CertQP-16` (`Brace=True`) | 20.00% | 17.33% | 6.67% | 91.91% | 2.67% | **0.0%** | 0.0642 | 0.4499 |
| `CertQP-32` (`Brace=True`) | 21.33% | 18.00% | 7.33% | 91.92% | 2.67% | **0.0%** | 0.0851 | 0.4809 |
| `CertQP-32-MinPenOnly` (`Brace=False`) | 21.33% | 18.67% | 5.33% | 92.01% | 3.33% | **0.0%** | 0.1140 | 0.5448 |

Two trade-offs show up right away in these tables. First, no single fallback rule dominates both tracks on task metrics alone. With emergency braking enabled (`Brace=True`), `CertQP-16` lowers `log_playback` `Coll+Off` to **20.00%** versus **20.67%** prior (`Coll` **17.33%** vs **18.67%**, `Offroad` **6.67%** vs **5.33%**). That improvement carries a **-0.73 pp progress cost** (**91.91%** vs **92.64%**). Disabling emergency braking (`MinPenOnly`, `Brace=False`) reaches **10.00%** `Coll+Off` and **4.00%** `Offroad` on `idm_reactive` (`Stall` **4.00%** vs **4.67%**), while logging **21.33%** on `log_playback`. Across all 81,000 steps of all three arms, `HiGHS` FP64 confirms **0 false negatives**, **0 single-facet/Farkas false positives**, and **0.0% feasible timeouts** (`100.0%` multi-facet Farkas recall on `CertQP-16/32`, `99.7118%` on `MinPenOnly`).

The $B = 1$ latency split tells an equally blunt story: host Python/NumPy glue dominates single-frame evaluation. Inside the GPU, the kernel runs in **0.0642–0.0649 ms** (16-step) and **0.0851–0.0853 ms** (32-step). Wrapping each $B = 1$ step in NumPy host envelope prep, H2D/D2H transfers, and `synchronize()` brings `filter_latency_p50` to **0.4499–0.4538 ms** (16-step) and **0.4809–0.4831 ms** (32-step). That host glue makes $B = 1$ Python step time slower than the lighter prior corridor wrapper (**0.3910–0.3949 ms**) until envelope assembly moves onto the GPU.

Finally, re-auditing 310,000 polytopes across 4-DoF `SE(3)` manipulation, static polyhedra, and time-varying corridors shows where restarted dual FISTA + UE8M0 pays off most directly. On 100,000 `SE(3)` cases, conservative feasible timeouts drop from **3.081% to 0.0%** with **24,341/24,341 (100.0%)** Farkas recall. On 100,000 static polytopes, feasible timeouts drop from **9.381% to 0.0%**, and all 10,000 pairwise-infeasible cases hit **100.0%** recall. Across 100,000 time-varying corridors, timeouts compress from **4.691%** down to **0.002%** (**2,345.5x**, 16-step) and **0.006%** (**781.83x**, 32-step).

## 5. Hard Scope Limits and What Remains Unchecked

Every soundness and latency claim above sits inside strict boundaries:

- **Static dimension guard:** Our round-to-nearest Higham constant $\bar{\gamma}\_{16} = 1.25 \times 10^{-6}$ and single-wave layout enforce $M \le 16$ active constraints, $d \le 8$ controls, and `allow_tf32 = False`. Supporting higher-dimensional polytopes requires re-deriving $\bar{\gamma}\_{M,d}$ and re-running cancellation mutants.
- **Hardware and deployment coverage:** All ISA audits (`0` division/reciprocal/sqrt ops) and microbenchmarks ran on a local **AMD RX 7800 XT** (`ROCm 6.4`, `Triton 3.5.1`) paired with CPU `HiGHS` FP64 (`1e-10` tolerance). **NVIDIA CUDA PTX (`div.approx`/`rcp.approx == 0`) compilation audits, CUDA division mutants, multi-GPU cloud deployment runs, and unseen held-out splits have not been executed yet.**
