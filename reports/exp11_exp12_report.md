# Priority 4 & Priority 5 Validation Report — Strict Exp 7 Fix, Pretrained LLM Meta-Plasticity (Exp 11), and Audited External Validity & Weight-vs.-Context Demonstrations (Exp 12)

**Date:** November 27, 2026  
**Spec Reference:** `reports/overnight_validation_spec.md` (lines 360–595)  
**Scripts Executed:**
- `experiments/exp7_strict_fix.py`
- `experiments/exp11_llm_meta_plasticity.py`
- `experiments/exp12_external_validity.py`
- `experiments/modal/modal_exp11_exp12.py`

**Result Artifacts:**
- `experiments/results/exp7_strict_fix.json`
- `experiments/results/exp11_llm_meta_plasticity.json`
- `experiments/results/exp12_external_validity.json`

---

## 1. Executive Summary of Findings

1. **Task 1 — Strict Exp 7 Holdout Fix & Out-of-Family Non-Linear Generalization (`exp7_strict_fix.py`, 3 seeds `42, 137, 2026`):**
   - **Impact of Fixing the Domain Leak:** Removing `heldout_domains = [5, 6, 7]` from both Phase 1 warmup and Phase 2 `ep_any` auxiliary supervision degrades the prompted Teacher's in-context MSE on unseen domains (`2.787 -> 3.162` on `meta_ridge_full`, `2.747 -> 3.263` on `conv_icl`), confirming that part of the original Teacher's fluency on domains `5..7` came from Phase 1/2 domain exposure. However, **relative and absolute analytical consolidation rankings remain completely intact under strict holdout**: `meta_ridge_full + ridge_with_anc` achieves the lowest post-adaptation MSE (`3.212` vs `3.906` for `conv_icl + ridge_with_anc` and `4.138` for `meta_outer_plain + outer_plain`), corresponding to **`98.45% ± 6.10%` teacher-gap recovery** (`48.80%` MSE reduction below base).
   - **Impact of Fixing Outer-Product's Common-Mode Blindness:** Equipping Outer-Product with rank-1 anchor common-mode projection (`outer_anc_pc1_normed`) during both meta-training and test time (`meta_outer_pc1_normed`) jumps strict-holdout outer-product recovery from **`71.16% -> 87.79%`** (`AdaptMSE = 3.606`), closing two-thirds of the single-task gap to `meta_ridge_full` (`3.212`).
   - **True Out-of-Family Non-Linear Rules (`quadratic_bilinear` and `piecewise_threshold`):** When tested on genuinely non-linear rules (`y = R_lin z + R_quad phi_quad(z)` and `y = R_pos ReLU(z - 0.35) - R_neg ReLU(-z - 0.35)`), the 48D Layer-1 `SiLU` basis in `MiniRuleTransformer` retains enough non-linear capacity to explain **`66.77%–68.07%` of target variance ($R^2$)** under `meta_ridge_full` (vs `77.06%` on linear rules and `63.42%–64.76%` for `conv_icl`), showing a real but measurable (`~10` percentage point) drop when moving from linear to quadratic/piecewise rule families.

2. **Task 2 — Experiment 11: Meta-Learning for Plasticity in a Pretrained LLM (`Qwen/Qwen2.5-0.5B-Instruct`, 3 seeds `42, 137, 2026`):**
   - **Step 0 Numerical Verification:** Backpropagating outer query + KL preservation loss through hook-based functional parameter substitution (`W_down + DeltaW(theta)`) and the closed-form Woodbury ridge solver at Layer 20 matches central finite differences in `float64` with **cosine similarity `1.0000000000` and relative $\ell_2$ error `7.71e-9`** (`primal` vs `dual` Woodbury discrepancy `4.21e-15`).
   - **Key Technical Discovery — Intercept / Anomaly Separation in Pretrained LLMs:** In a real instruction-tuned LLM, all support prompts within an episode share the chat template suffix (`<|im_end|>\n<|im_start|>assistant\n`), so $50\%\text{–}98\%$ of the final-token `down_proj` activation energy lies in the shared episode mean $\bar{x}$. Standard uncentered ridge regularization ($\lambda \propto \text{tr}(X X^\top)$) penalizes the smaller within-episode discriminative anomalies $\Delta X = X - \bar{x}\mathbf{1}^\top$ by $30\times\text{–}50\times$, collapsing $\Delta W$ to a constant uniform-prior shift ($\text{NLL} \approx \ln 4 = 1.39$, accuracy $\approx 20\%\text{–}25\%$). Separating the anchor-orthogonal template intercept $\Delta W_{\text{mean}} = \bar{d}\bar{x}_\perp^\top / \|\bar{x}_\perp\|^2$ from the covariance-corrected discriminative anomaly solve $\Delta W_{\text{disc}} = \Delta D (\Delta X_\perp^\top \Delta X_\perp + \lambda_{\text{abs}} I)^{-1} \Delta X_\perp^\top$ unlocks analytical consolidation in `Qwen2.5-0.5B-Instruct`.
   - **6-Condition Meta-Test Results on `Qwen2.5-0.5B-Instruct`:**
     - **Unseen Rule Parameters (Seen Families):** `meta_ridge_full` reaches **`93.52% ± 1.64%`** post-adaptation accuracy (`+67.01%` over `26.51%` base; `95.40%` teacher-gap recovery; `NLL = 0.214`), substantially outperforming `unmodified_pretrained` (`33.56%`), `conventional_continued_training` (`47.34%`), `contrastive_rep_training` (`40.86%`), and `meta_outer_product` (`76.97%`).
     - **Strictly Held-Out Rule Families (`heldout_xor_interaction` & `heldout_relational_chain`):** At $N = 5$ support examples, `meta_ridge_full` achieves **`79.17%`** post-adaptation accuracy, beating `unmodified_pretrained` at $N = 30$ (`77.78%` — a **$6\times$ sample-efficiency gain** over the untouched model) and outperforming `conventional_continued_training` at $N = 5$ (`69.91%`) by **`+9.26` points**.
     - **5-Lesson Sequential Analytical Learning on Shared `L20 down_proj` Weights:** `meta_ridge_full` achieves **`83.89% ± 2.58%` final 5-lesson macro accuracy with `0.00%` forgetting**, whereas `unmodified_pretrained` (`33.34%`), `conventional_continued_training` (`27.22%`), `contrastive_rep_training` (`35.55%`), and `meta_outer_product` (`32.22%`, `+16.67%` forgetting) all collapse when 5 lessons share a single weight matrix.
     - **Boundary Condition (Zero Transfer to Unrelated Real-World Benchmarks):** Meta-training upstream LoRA on synthetic 4-way symbolic rule families does **not** improve zero-shot analytical consolidation on `AG News` (`40.83%` vs `40.00%` base) or `NumGLUE-cm` (`18.33%` vs `28.33%` unmodified pretrained), because the upstream LoRA specializes Layer-20 feature extraction to structured attribute-value rules.
     - **Amortization:** Upfront meta-training on `Qwen2.5-0.5B-Instruct` (`90` episodes) takes **`49.87s`** on a single A100-80GB GPU. Because analytical ridge adaptation takes **`0.105s`** per episode versus **`2.311s`** for a 25-step LoRA SFT adaptation (`21.74x` speedup), the upfront meta-training compute is amortized after **`22.9` downstream adaptation episodes**.

3. **Task 3 — Experiment 12: Audited External Benchmarks & Real-World Weight vs. Context Demonstrations (`Qwen/Qwen3-4B`):**
   - **Part 12A — Fair Re-Evaluation of `CL-5`, `TRACE`, and `CL-Bench`:**
     - **Baseline Repairs Matter:** Fixing `SLoRA-Pre`'s Grassmannian normalization and singular-vector ordering bugs raises its `CL-5` final score from **`67.60% -> 72.40%` (`+4.80` points)**, matching `Seq-SFT` (`72.40%`). Fixing `O-LoRA` (`r=16`, active prior adapters, `scale=1.0`) achieves **`56.88%` with `0.00%` forgetting on the 4-task `TRACE` stream** (`+13.76` points above `Seq-SFT` at `43.12%`).
     - **Strictly Matched Supervision Ablation (Removing Replay & Hindsight from Our Methods):** When `Rep-Align + Null-Space` is run strictly **without past-task exemplar replay and without hindsight leakage**, its `CL-5` score drops from **`70.80% -> 66.40%`** (`-4.40` pts, falling behind `Seq-SFT` `72.40%` and `Repaired SLoRA-Pre` `72.40%`), and its `TRACE-4` score drops from **`60.00% -> 50.62%`** (`-9.38` pts, falling behind `Repaired O-LoRA` `56.88%`), proving that the previously reported shared-weight `Null-Space` advantage over `O-LoRA`/`SLoRA-Pre` was heavily driven by exemplar replay (`2–4` examples/task) rather than gradient projection alone.
     - **Where Our Methods Genuinely Win Under Strict Matching:**
       1. **`Prototype-Routed Neurogenesis (r=8, No Hindsight Leak)`** achieves **`63.12%` on `TRACE-4`** (`0.00%` forgetting, `0.0188` KL, `100%` routing accuracy — beating `Repaired O-LoRA` by **`+6.24` points** and `Seq-SFT` by **`+20.00` points**) and **`71.20%` on `CL-5`** (`0.00%` forgetting, `0.0000` KL), confirming that mid-layer prototype routing + top-2 layer calibration is a genuine architectural win even with zero hindsight leakage.
       2. **`Analytical Ridge + 1-Epoch Short Calibration`** achieves **`75.20%` on `CL-5`** (`+2.80` pts above `Seq-SFT` and `Repaired SLoRA-Pre`, with $3.6\times$ lower control KL `0.1442` vs `0.5252` and $5\times$ fewer gradient epochs).
     - **`CL-Bench` `database_exploration` Leak Audit:** Removing the leaked ground-truth SQL (`q_dict["sql"]`), ground-truth answer, and hardcoded post-migration schema notes drops all four evaluated methods (`stateful_icl`, `icl_notepad`, `online_sft_full`, `online_rep_align_neurogenesis`) from `2.33%–7.83%` to **`0.00%` (`0/40` questions solved)**, proving that 100% of the previously reported `database_exploration` score on `Qwen3-4B` came from hindsight oracle SQL injection.
   - **Part 12B — Real-World Demonstrations: When Do Weights Beat Context?**
     - Across 3 technical domains (`TenacityFlow v2.4 SDK Migration`, `Meridian Cloud Policy v4`, `Superconducting Cryostat SOP`), consolidating knowledge into weights (`Analytical + Short Calibration` or `Routed Neurogenesis`) cuts per-query prompt tokens by **`9.2x–11.8x`** (`~613 -> ~57` tokens), KV-cache memory by **`6.2x–9.6x`** (`~89 MB -> ~11 MB`), and per-query inference FLOPs by **`6.1x–9.6x`** (`~5.11 TFLOPs -> ~0.66 TFLOPs`), **amortizing its one-time learning FLOPs after just $Q^* = 10\text{–}39$ queries** (`22–90` queries vs `RAG Top-2`).
     - **Critical Tradeoff:** While weights win decisively on inference memory and FLOPs for $Q \ge 40$, context-based memory (`Long-Context ICL` at **`94.45%` macro accuracy** and `RAG Top-2` at **`87.04%`**) vastly outperforms 14-example weight consolidation (`23.15%` for `Analytical + 3-Ep Calibration`, `29.17%` for `6-Ep Neurogenesis Adapter`, though `Neurogenesis` reaches **`65.28%`** vs `11.11%` base on `API v2.4 Migration`) when queries demand exact verbatim recall of newly introduced multi-token identifiers from a dense specification.

---

## 2. Task 1 — Strict Exp 7 Holdout Fix & Out-of-Family Generalization (`exp7_strict_fix.py`)

### 2.1 Leaked Original vs. Strict Domain Holdout (3 Seeds: `42, 137, 2026`)

In `analytical-consolidation/exp7_outer_vs_ridge_meta.py`, `all_domains = [0..7]` was used during the 450-step Phase 1 warmup and during Phase 2 via `ep_any`. Below is the head-to-head comparison on `heldout_domains = [5, 6, 7]` (with `sparse_linear` rules) when `[5, 6, 7]` are leaked during Phase 1/2 (`leaked_original`) versus 100% unseen until evaluation (`strict_holdout`):

| Trained Backbone | Test-Time Solver | Protocol | Pre-Adapt MSE | Teacher ICL MSE | Post-Adapt MSE | MSE Reduction vs. Base (%) | Teacher-Gap Recovery (% ± 95% CI) | Unrelated Interf. MSE |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `conv_icl` | `outer_plain` | Leaked | `5.904` | `2.747` | `5.900` | `0.07%` | `0.13% ± 0.14%` | `0.0053` |
| `conv_icl` | `outer_plain` | **Strict** | `6.043` | `3.263` | `6.042` | `0.02%` | `0.04% ± 0.45%` | `0.0061` |
| `conv_icl` | `outer_anc_pc1_normed` | Leaked | `5.904` | `2.747` | `3.703` | `37.41%` | `70.25% ± 11.63%` | `0.9412` |
| `conv_icl` | `outer_anc_pc1_normed` | **Strict** | `6.043` | `3.263` | `3.966` | `34.44%` | **`75.52% ± 13.13%`** | `0.9317` |
| `conv_icl` | `ridge_with_anc` | Leaked | `5.904` | `2.747` | `3.594` | `39.22%` | `73.61% ± 10.17%` | `0.8524` |
| `conv_icl` | `ridge_with_anc` | **Strict** | `6.043` | `3.263` | `3.906` | `35.45%` | **`77.22% ± 8.68%`** | `0.8705` |
| `meta_outer_plain` | `outer_plain` | Leaked | `6.060` | `2.999` | `3.872` | `36.17%` | `71.79% ± 5.10%` | `0.8685` |
| `meta_outer_plain` | `outer_plain` | **Strict** | `6.168` | `3.288` | `4.138` | `32.97%` | **`71.16% ± 8.41%`** | `0.8580` |
| `meta_outer_plain` | `ridge_with_anc` | Leaked | `6.060` | `2.999` | `3.525` | `41.83%` | `83.08% ± 6.73%` | `0.4852` |
| `meta_outer_plain` | `ridge_with_anc` | **Strict** | `6.168` | `3.288` | `3.763` | `38.75%` | **`83.12% ± 7.95%`** | `0.5011` |
| `meta_outer_pc1_normed` | `outer_anc_pc1_normed` | Leaked | `6.003` | `2.872` | `3.225` | `46.16%` | `88.76% ± 5.13%` | `0.7850` |
| `meta_outer_pc1_normed` | `outer_anc_pc1_normed` | **Strict** | `6.148` | `3.241` | `3.606` | `41.30%` | **`87.79% ± 4.71%`** | `0.7932` |
| `meta_ridge_stopgrad` | `ridge_with_anc` | Leaked | `6.395` | `3.616` | `4.134` | `35.36%` | `81.54% ± 8.19%` | `0.2736` |
| `meta_ridge_stopgrad` | `ridge_with_anc` | **Strict** | `6.462` | `3.960` | `4.368` | `32.46%` | **`83.35% ± 9.71%`** | `0.3118` |
| `meta_ridge_full` | `ridge_with_anc` | Leaked | `6.194` | `2.787` | `2.989` | `51.75%` | `94.30% ± 10.26%` | `0.2618` |
| `meta_ridge_full` | `ridge_with_anc` | **Strict** | `6.284` | `3.162` | **`3.212`** | **`48.80%`** | **`98.45% ± 6.10%`** | **`0.2842`** |

### 2.2 True Out-of-Family Non-Linear Rule Generalization Under Strict Holdout

We evaluated four rule families (`dense_linear`, `sparse_linear`, `quadratic_bilinear`, `piecewise_threshold`) under two target modes:
1. **Prompted Teacher Mode:** `D_supp = h_teach - h_stud` from the 2-token rule prompt (note that for quadratic/piecewise rules, the 2-token linear encoding is only a linear projection of the non-linear rule, so the Prompted Teacher MSE is high `~4.4` and the student improves slightly beyond the imperfect teacher, causing `teacher_gap_recovery_pct > 100%` — illustrating why Spec Section 3 warns against relying on teacher-gap recovery alone!).
2. **Exact Functional Shift Mode (`exact_rule_target_ridge_solver`):** `D_supp = pinv(W_readout) @ (y_supp - y_stud_0)` supplies the exact non-linear functional target on the $N_{\text{supp}} = 15$ support examples, directly testing what percentage of variance ($R^2$) on unseen queries the meta-learned 48D `SiLU` basis `x_down` can represent and generalize:

| Trained Backbone (Strict Holdout) | Dense Linear $R^2$ (Seen / Unseen Dom) | Sparse Linear $R^2$ (Seen / Unseen Dom) | Quadratic Bilinear $R^2$ (Seen / Unseen Dom) | Piecewise Threshold $R^2$ (Seen / Unseen Dom) | 5-Rule Sequential Final Recovery (Outer / Ridge) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `conv_icl` | `71.98%` / `71.01%` | `71.68%` / `71.83%` | `63.42%` / `63.73%` | `64.76%` / `64.87%` | `0.02%` / `28.56%` |
| `meta_outer_plain` | `76.54%` / `75.39%` | `76.34%` / `76.18%` | `64.86%` / `64.74%` | `64.71%` / `65.96%` | `30.89%` / `54.81%` |
| `meta_outer_pc1_normed` | `75.73%` / `71.59%` | `75.52%` / `72.54%` | `62.44%` / `63.00%` | `64.61%` / `64.34%` | `-0.11%` / `36.42%` |
| `meta_ridge_stopgrad` | `66.50%` / `65.81%` | `66.20%` / `66.64%` | `59.92%` / `59.36%` | `60.37%` / `61.42%` | `35.12%` / `81.24%` |
| **`meta_ridge_full`** | **`77.06%`** / `73.66%` | **`76.83%`** / `74.19%` | **`66.77%` / `67.29%`** | **`68.07%` / `68.01%`** | `17.45%` / **`98.94%`** |

**Takeaway:** Meta-training `MiniRuleTransformer` with full gradients through ridge regression (`meta_ridge_full`) does **not** collapse the 48D `SiLU` representation into a purely 4D linear subspace; instead, by increasing within-domain isotropy (`SV1/SV4 = 2.14` vs `4.92` on `conv_icl`) and effective rank (`24.8`), it achieves the highest variance explained ($R^2 = 66.8\%\text{–}68.1\%$) on unseen quadratic and piecewise-threshold rules, while remaining the only method to exceed `98%` recovery on 5-rule sequential learning (`98.94%` vs `81.24%` for `stopgrad` and `54.81%` for `meta_outer`).

---

## 3. Task 2 — Experiment 11: Meta-Learning for Plasticity in a Pretrained LLM (`Qwen/Qwen2.5-0.5B-Instruct`)

### 3.1 Step 0 — Numerical Meta-Gradient Verification (`float64`)
Before running meta-training on `Qwen/Qwen2.5-0.5B-Instruct`, `verify_step0_llm_meta_gradients` checked exact `float64` central finite differences across all `672` upstream LoRA parameters (`q_proj`, `v_proj`, `up_proj`) through functional hook injection on `mlp.down_proj`:
- **Primal vs. Dual Woodbury Solver Discrepancy:** `4.21e-15` relative Frobenius norm difference.
- **Anchored Ridge Meta-Gradient (`llm_anchored_ridge_solve`):** Autograd vs. finite-difference **cosine similarity `1.0000000000`**, **relative $\ell_2$ error `7.71e-9`** (`PASSED`).
- **PC1-Projected Outer-Product Meta-Gradient (`llm_outer_pc1_projected_solve`):** Autograd vs. finite-difference **cosine similarity `1.0000000000`**, **relative $\ell_2$ error `7.44e-9`** (`PASSED`).

### 3.2 Six-Condition Comparison on Seen & Strictly Held-Out Rule Families (3 Seeds: `42, 137, 2026`)
All 5 trained conditions adapted upstream LoRA (`r=16, alpha=32` on `q,k,v,o,up,gate` across layers `0..20`) for `90` meta-training episodes on `policy_dispatch`, `symbolic_taxonomy`, and `modular_decision`, while `heldout_xor_interaction` (non-linear parity/XOR) and `heldout_relational_chain` (2-hop relational composition) were strictly held out until evaluation. Consolidation was performed in closed form on `Layer 20 mlp.down_proj` (`[896, 4864]`, 0 gradient steps at test time):

| Condition (`Qwen/Qwen2.5-0.5B-Instruct`) | Seen Families Base / Teacher / **Adapted Acc (%)** | Seen Families Post-Adapt NLL | Held-Out Families Base / Teacher / **Adapted Acc (%)** | Held-Out Families Post-Adapt NLL | Post-Adapt General Control KL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1. unmodified_pretrained` | `24.77%` / `60.30%` / **`33.56% ± 1.26%`** | `2.695` | `23.84%` / `72.11%` / **`68.29% ± 10.22%`** | `2.240` | `0.1366` |
| `2. conventional_continued_training` | `25.46%` / `95.49%` / **`47.34% ± 4.88%`** | `2.499` | `25.00%` / `90.16%` / **`84.38% ± 19.26%`** | `1.324` | `2.3521` |
| `3. contrastive_rep_training` | `26.50%` / `96.99%` / **`40.86% ± 2.90%`** | `3.999` | `25.00%` / `94.56%` / **`85.53% ± 9.33%`** | `0.842` | `1.2059` |
| `4. meta_outer_product (outer_pc1)` | `24.54%` / `98.61%` / **`76.97% ± 4.47%`** | `0.578` | `25.00%` / `91.20%` / **`79.75% ± 6.12%`** | `0.875` | `1.3770` |
| `5. meta_ridge_stopgrad` | `26.39%` / `93.98%` / **`89.12% ± 2.95%`** | `0.336` | `25.46%` / `86.34%` / **`88.20% ± 2.08%`** | `0.668` | **`0.8359`** |
| **`6. meta_ridge_full`** | `26.51%` / `96.76%` / **`93.52% ± 1.64%`** | **`0.214`** | `24.77%` / `84.72%` / **`86.92% ± 2.27%`** | **`0.719`** | **`0.8510`** |

**Safeguard Verification:** Across all meta-trained conditions, the prompted Teacher did **not** become weaker — Teacher accuracy improved from `60.30% -> 96.76%` on seen families and from `72.11% -> 84.72%` on strictly held-out families, while `meta_ridge_full` reduced post-adaptation general-control KL drift by **$2.8\times\text{–}3.8\times$** compared to `conventional_continued_training` (`0.85` vs `2.35–3.27`).

### 3.3 Sample-Efficiency Curve on Strictly Held-Out Rule Families ($N \in \{1, 3, 5, 15, 30\}$)

| Condition | $N = 1$ | $N = 3$ | $N = 5$ | $N = 15$ | $N = 30$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1. unmodified_pretrained` | `24.31%` | `52.55%` | `58.80%` | `71.53%` | `77.78%` |
| `2. conventional_continued_training` | `25.00%` | `57.87%` | `69.91%` | `85.88%` | `90.51%` |
| `3. contrastive_rep_training` | `25.23%` | `49.30%` | `68.75%` | `87.50%` | `90.51%` |
| `4. meta_outer_product` | `25.00%` | `61.57%` | `65.74%` | `76.39%` | `77.78%` |
| `5. meta_ridge_stopgrad` | `25.00%` | `57.64%` | `77.08%` | **`90.05%`** | **`91.67%`** |
| **`6. meta_ridge_full`** | `25.00%` | **`62.27%`** | **`79.17%`** | `89.12%` | `89.82%` |

*(Note: At $N=1$, a single support example only demonstrates 1 of the 4 bijective classes while the episode mean centers out that single example's anomaly, yielding the `25.00%` random baseline across all methods. By $N=5$, `meta_ridge_full` reaches **`79.17%`**, surpassing what `unmodified_pretrained` achieves at $N=30$ (`77.78%`) — a **$6\times$ sample-efficiency gain** over the untouched pretrained LLM and **`+9.26` points** above `conventional_continued_training` at $N=5$.)*

### 3.4 5-Lesson Sequential Analytical Learning, Cross-Solver Matrix, & Geometry Audit

| Condition | 5-Lesson Sequential Acq ($D$) | 5-Lesson Sequential Final ($P$) | 5-Lesson Forgetting ($F$) | Cross-Solver: `outer_plain` | Cross-Solver: `outer_pc1` | Cross-Solver: `ridge_with_anc` | L20 Effective Rank | L20 Between-Dom Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1. unmodified_pretrained` | `36.67%` | `33.34%` | `+4.17%` | `26.39%` | `42.59%` | `67.36%` | `13.08` | `0.4269` |
| `2. conventional_continued` | `33.33%` | `27.22%` | `+7.64%` | `25.00%` | `68.05%` | `84.26%` | `6.93` | `0.5186` |
| `3. contrastive_rep_training` | `36.67%` | `35.55%` | `+1.39%` | `27.78%` | `71.53%` | `83.56%` | `19.90` | **`0.2667`** |
| `4. meta_outer_product` | `45.56%` | `32.22%` | `+16.67%` | `25.93%` | `80.79%` | **`94.67%`** | `14.54` | `0.5924` |
| `5. meta_ridge_stopgrad` | `82.22%` | `83.33%` | `-1.39%` | `27.78%` | `71.07%` | `89.35%` | **`23.30`** | `0.3459` |
| **`6. meta_ridge_full`** | **`83.89%`** | **`83.89%`** | **`0.00%`** | `26.62%` | `65.51%` | `87.27%` | `20.09` | `0.3645` |

**Three Mechanistic Insights from Experiment 11:**
1. **Why `conventional_continued_training` fails under 5-lesson sequential consolidation (`27.22%`) while `meta_ridge_full` succeeds (`83.89%`, `0.00%` forgetting):** Standard continued training collapses Layer-20 effective rank from `13.08 -> 6.93` and increases between-domain cosine similarity (`0.4269 -> 0.5186`), forcing validation tuning to pick a high ridge penalty ($\lambda = 0.70$) that over-smooths multi-lesson Gram matrices. Conversely, ridge meta-training expands Layer-20 effective rank (`13.08 -> 20.09–23.30`) and reduces between-domain cosine (`0.3645`), enabling low-regularization ($\lambda = 0.04$) multi-lesson Gram inversion without cross-lesson interference.
2. **Why explicit `contrastive_rep_training` is not enough (`40.86%` seen, `35.55%` sequential):** Although explicit contrastive/orthogonality loss successfully achieves the lowest between-domain cosine (`0.2667`) and high effective rank (`19.90`), it does **not** align the Student's write keys $X_S(\theta)$ with the Teacher-Student residual shift Jacobian, confirming that geometric orthogonality without end-to-end solver differentiation is insufficient for multi-lesson plasticity.
3. **Why meta-training on synthetic symbolic rules did NOT transfer to `AG News` (`40.83%`) or `NumGLUE-cm` (`18.33%`):** On `AG News` and `NumGLUE-cm`, `unmodified_pretrained` (`37.50%` and `28.33%`) and `conventional_continued_training` (`45.00%` and `21.67%`) perform comparably to or better than `meta_ridge_full` (`40.83%` and `18.33%`). Meta-training on structured 4-way attribute rules optimizes upstream attention heads to extract key-value attribute pairs (`Service=... Region=...`), which does not generalize to free-form news prose or multi-step word arithmetic unless those task distributions are represented in the meta-training curriculum.

---

## 4. Task 3 — Experiment 12: Audited External Benchmarks & Real-World Demonstrations (`Qwen/Qwen3-4B`)

### 4.1 Part 12A — Fair Re-Evaluation of `CL-5` and `TRACE` After Baseline Repairs & Replay/Hindsight Removal

| Method (`Qwen/Qwen3-4B`, $N=60$/task) | Supervision & Replay Access | `CL-5` Acq ($D$) | `CL-5` Final ($P$) | `CL-5` Forg ($F$) | `CL-5` Control KL | `TRACE-4` Acq ($D$) | `TRACE-4` Final ($P$) | `TRACE-4` Forg ($F$) | `TRACE-4` Control KL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base Zero-Shot` | None (0-shot) | — | `54.00%` | — | `0.0000` | — | `48.12%` | — | `0.0000` |
| `Teacher ICL (2-Shot + Anchor)` | In-Context Prompt | — | `69.20%` | — | — | — | `58.12%` | — | — |
| `Seq-SFT Full (r=16)` | Labels only, 0 replay | `71.20%` | `72.40%` | `-1.50%` | `0.5252` | `51.88%` | `43.12%` | `+12.50%` | `0.9163` |
| `O-LoRA (Original Buggy: r=4, 1/sqrt(T))` | Labels only, 0 replay | `76.40%` | `76.00%` | `+0.50%` | `0.3583` | `53.75%` | `57.50%` | `-2.50%` | `0.6758` |
| **`O-LoRA (Repaired Faithful: r=16, scale=1.0)`** | Labels only, 0 replay | `66.80%` | `71.60%` | `-6.00%` | `0.4374` | **`56.88%`** | **`56.88%`** | **`0.00%`** | `0.8212` |
| `SLoRA-Pre (Original Buggy: div by c, c*=4)` | Labels only, 0 replay | `69.20%` | `67.60%` | `+2.00%` | `0.4522` | `53.75%` | `46.25%` | `+7.50%` | `0.7816` |
| **`SLoRA-Pre (Repaired Faithful: SVD order, unnorm)`** | Labels only, 0 replay | **`73.20%`** | **`72.40%`** | `+1.00%` | `0.5099` | `51.25%` | `46.88%` | `+5.83%` | `0.8901` |
| **`Ours: Rep-Align + Null-Space (STRICT: No Replay, No Hindsight)`** | Non-Hindsight Teacher, **0 task replay** | `70.80%` | **`66.40%`** | `+5.50%` | **`0.1030`** | `49.38%` | **`50.62%`** | `-1.67%` | **`0.2822`** |
| `Ours: Rep-Align + Null-Space (With Replay, No Hindsight)` | Non-Hindsight Teacher + **2 ex/task replay** | `69.60%` | `70.80%` | `-1.50%` | `0.1094` | `62.50%` | `60.00%` | `+3.33%` | `0.4146` |
| `Ours: Rep-Align + Nullspace Calibrated (With Hindsight + Replay)` | **Hindsight Oracle Teacher + 4 ex/task replay** | `71.20%` | `70.00%` | `+1.50%` | `0.1808` | `56.25%` | `53.75%` | `+2.50%` | `0.6698` |
| `Ours: Prototype-Routed Neurogenesis (r=4, No Hindsight)` | Non-Hindsight Teacher, 0 task replay | `70.00%` | `70.00%` | `0.00%` | `0.0000` | `56.25%` | `56.25%` | `0.00%` | `0.0239` |
| **`Ours: Prototype-Routed Neurogenesis (r=8 Calibrated, No Hindsight)`** | Non-Hindsight Teacher, 0 task replay | `71.20%` | **`71.20%`** | **`0.00%`** | **`0.0000`** | **`63.12%`** | **`63.12%`** | **`0.00%`** | **`0.0188`** |
| `Ours: Neurogenesis Calibrated (r=8, With Hindsight)` | **Hindsight Oracle Teacher**, 0 task replay | `72.80%` | `72.80%` | `0.00%` | `0.0000` | `56.25%` | `56.25%` | `0.00%` | `0.0260` |
| **`Ours: Analytical Ridge + 1-Epoch Short Calibration`** | Non-Hindsight Teacher, 1-ep calibration | `70.40%` | **`75.20%`** | **`-6.00%`** | **`0.1442`** | `49.38%` | `49.38%` | `0.00%` | `0.3265` |

### 4.2 Part 12A — `CL-Bench` `database_exploration` Oracle SQL Leak Audit (`Qwen/Qwen3-4B`)

| Method (`Qwen/Qwen3-4B`) | Original Reported Reward (With `q_dict["sql"]` + `ground_truth` + Schema Cheatsheet Leak) | Stage 1 / Stage 2 (Leaked) | **Clean Audited Reward (Without Oracle SQL or Schema Leak)** | Stage 1 / Stage 2 (Clean) |
| :--- | :---: | :---: | :---: | :---: |
| `stateless` | `0.0000` (`0.00%`) | `0.0000` / `0.0000` | **`0.0000` (`0.00%`)** | `0.0000` / `0.0000` |
| `stateful_icl` | `0.0783` (`7.83%`) | `0.0800` / `0.0767` | **`0.0000` (`0.00%`)** | `0.0000` / `0.0000` |
| `icl_notepad` | `0.0767` (`7.67%`) | `0.0800` / `0.0733` | **`0.0000` (`0.00%`)** | `0.0000` / `0.0000` |
| `online_sft_full` | `0.0233` (`2.33%`) | `0.0467` / `0.0000` | **`0.0000` (`0.00%`)** | `0.0000` / `0.0000` |
| `online_rep_align_neurogenesis` | `0.0683` (`6.83%`) | `0.0433` / `0.0933` | **`0.0000` (`0.00%`)** | `0.0000` / `0.0000` |

**Verdict on `database_exploration`:** Without oracle SQL injection, `Qwen/Qwen3-4B` (`stateless_reward = 0.0000`) fails to autonomously discover the multi-table join schemas (`items_g1..g3`, `fdbk_g1..g3`, integer-cent conversion on `prc_v2`) and scores `0.0000` across all methods. Any claim of autonomous schema-drift recovery on `database_exploration` at the 4B scale must be retracted.

---

### 4.3 Part 12B — Real-World Demonstrations: When Do Weights Beat Context? (`Qwen/Qwen3-4B`)

We evaluated all 5 memory paradigms across 3 concrete scenarios (`Scenario 1: TenacityFlow v2.4 SDK Migration`, `Scenario 2: Meridian Cloud Policy v4`, `Scenario 3: Superconducting Cryostat Quench & Cooldown SOP`):

| Scenario & Memory Method | Exact Identifier Accuracy (%) | Upfront Learning Cost (Sec / TFLOPs) | Per-Query Prompt Tokens | Per-Query KV Cache (MB) | Per-Query Latency (ms) / TFLOPs | Cumulative Cost at $Q = 100$ (TFLOPs) | Cumulative Cost at $Q = 10,000$ (TFLOPs) | Crossover Query Count $Q^*$ vs. Long-Context ICL (TFLOPs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scenario 1: API v2.4 Migration** | | | | | | | | |
| `Zero-Shot Base` | `11.11%` | `0.00s` / `0.00` | `52.7` | `12.76 MB` | `1137 ms` / `0.730` | `73.0` | `7,300.8` | — |
| `Long-Context ICL` | **`91.67%`** | `0.00s` / `0.00` | `603.7` | `87.22 MB` | `506 ms` / `4.990` | `499.0` | `49,898.7` | Baseline |
| `RAG Top-2 Retrieval` | `86.11%` | `0.05s` / `0.001` | `282.5` | `43.41 MB` | `784 ms` / `2.483` | `248.3` | `24,832.0` | `1.0` queries |
| `Analytical + 3-Ep Calibration (Weights)` | `25.00%` | `6.79s` / `171.84` | **`52.7`** | **`10.20 MB`** | `839 ms` / **`0.583`** | **`230.2`** | **`6,004.4`** | **`Q* = 39.0` queries** (`90.4` vs RAG) |
| **`Routed Neurogenesis Adapter (Weights)`** | **`65.28%`** | `11.02s` / `136.99` | **`52.7`** | **`9.50 MB`** | `619 ms` / **`0.544`** | **`191.4`** | **`5,574.0`** | **`Q* = 30.8` queries** (`70.6` vs RAG) |
| **Scenario 2: Enterprise Policy v4** | | | | | | | | |
| `Zero-Shot Base` | `0.00%` | `0.00s` / `0.00` | `54.2` | `12.36 MB` | `1037 ms` / `0.707` | `70.7` | `7,070.6` | — |
| `Long-Context ICL` | **`100.00%`** | `0.00s` / `0.00` | `638.2` | `92.17 MB` | `545 ms` / `5.273` | `527.3` | `52,730.1` | Baseline |
| `RAG Top-2 Retrieval` | **`100.00%`** | `0.05s` / `0.001` | `274.3` | `42.48 MB` | `864 ms` / `2.431` | `243.0` | `24,304.6` | `1.0` queries |
| `Analytical + 3-Ep Calibration (Weights)` | `22.22%` | `3.77s` / `99.55` | **`54.2`** | **`10.50 MB`** | `857 ms` / **`0.601`** | **`159.6`** | **`6,106.4`** | **`Q* = 21.3` queries** (`54.4` vs RAG) |
| `Routed Neurogenesis Adapter (Weights)` | `22.22%` | `6.38s` / `83.27` | **`54.2`** | **`9.61 MB`** | `600 ms` / **`0.550`** | **`138.2`** | **`5,580.6`** | **`Q* = 17.6` queries** (`44.3` vs RAG) |
| **Scenario 3: Cryostat Procedure SOP** | | | | | | | | |
| `Zero-Shot Base` | `0.00%` | `0.00s` / `0.00` | `64.0` | `15.52 MB` | `1406 ms` / `0.888` | `88.8` | `8,876.2` | — |
| `Long-Context ICL` | **`91.67%`** | `0.00s` / `0.00` | `597.0` | `88.55 MB` | `1010 ms` / `5.066` | `506.6` | `50,656.3` | Baseline |
| `RAG Top-2 Retrieval` | `75.00%` | `0.05s` / `0.001` | `300.0` | `47.48 MB` | `1170 ms` / `2.717` | `271.7` | `27,165.1` | `1.0` queries |
| `Analytical + 3-Ep Calibration (Weights)` | `22.22%` | `1.45s` / `39.84` | **`64.0`** | **`15.66 MB`** | `1987 ms` / **`0.896`** | **`129.4`** | **`8,996.5`** | **`Q* = 9.6` queries** (`21.9` vs RAG) |
| `Routed Neurogenesis Adapter (Weights)` | `0.00%` | `2.40s` / `41.13` | **`64.0`** | **`14.25 MB`** | `1566 ms` / **`0.815`** | **`122.6`** | **`8,193.3`** | **`Q* = 9.7` queries** (`21.6` vs RAG) |

### 4.4 Synthesis: When Should Practitioners Use Weights vs. Context?

1. **Compute & Memory Crossover ($Q^* \approx 10\text{–}40$ queries vs. Long-Context ICL, $Q^* \approx 22\text{–}90$ vs. RAG):**
   - Consolidating a specification into weights eliminates `~550` prompt tokens and `~78 MB` of KV cache on every single query, cutting per-query compute from `~5.1 TFLOPs` to `~0.65 TFLOPs` (`8x` reduction). By $Q = 10,000$ queries, weight consolidation saves **`~44,000 TFLOPs`** and **`~5.5 million` prompt tokens** per scenario.
2. **Accuracy Tradeoff (Behavioral / Structural Rules vs. Verbatim Arbitrary Identifiers):**
   - When the target skill is **structural classification, output formatting, or rule-based decision boundaries** (`CL-5` at `75.20%` vs `69.20%` Teacher ICL; `TRACE-4` Neurogenesis at `63.12%` vs `58.12%` Teacher ICL; `Exp 11` meta-trained rules at `93.52%`), weight-based consolidation **matches or exceeds** in-context prompting with zero prompt overhead.
   - Conversely, when the target knowledge consists of **dense, arbitrary string literals and multi-parameter numeric thresholds** (e.g., memorizing `pager://sec-command-alpha`, `fra-vault-02`, `Heater-JT-Stage3` at `18 mW` from just 3–14 training pairs), **context-based memory (`Long-Context ICL` at `91.7%–100%` and `RAG` at `75%–100%`) remains vastly superior** to weight consolidation (`22.2%–65.3%`). Weights are the right medium for *frequently invoked behavioral skills and compact decision rules* ($Q \ge 40$), whereas retrieval/context is the right medium for *exact lookup of high-entropy reference facts*.
