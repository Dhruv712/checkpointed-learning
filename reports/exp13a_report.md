# Experiment 13A — Does Meta-Learning for Plasticity Improve Interpretability?

**Date:** Saturday, November 28, 2026  
**Checkpoints Evaluated:**
- **Primary Controlled Study (`Exp 7` `MiniRuleTransformer`, 3 seeds: `42, 137, 2026`):** `conv_icl`, `meta_outer_plain`, `meta_outer_pc1_normed`, `meta_ridge_stopgrad`, and `meta_ridge_full` under both audited `strict_holdout` (domains `[5,6,7]` 100% unseen during warmup and meta-training) and `leaked_original` protocols (`validation_campaign/checkpoints/exp7/`).
- **Secondary LLM Validation (`Exp 11` `Qwen/Qwen2.5-0.5B-Instruct`, 3 seeds: `42, 137, 2026`):** `unmodified_pretrained`, `conventional_continued_training`, `contrastive_rep_training`, `meta_outer_product`, `meta_ridge_stopgrad`, and `meta_ridge_full` (`validation_campaign/results/exp13a_exp11_llm_interpretability.json`).

---

## 1. Executive Answer to the Core Research Question

> **If an independent mechanistic interpretability researcher were given these models, would our evidence suggest that one is meaningfully easier to understand than another? Why?**

**Yes—but with a crucial mechanistic distinction that falsifies the naive "meta-training universally compresses concepts into fewer global dimensions" hypothesis and lands squarely on a synthesis of Outcomes B and C:**

1. **Why `meta_ridge_full` is meaningfully easier to understand at the *multi-rule circuit level*, yet requires *more* global subspace dimensions ($k=8$ vs. $k=2$) for single-variable patching:**
   - A **conventionally trained transformer (`conv_icl`)** reuses the **same 4-dimensional operand subspace across all domains** (`79.3% ± 3.1%` cross-domain subspace overlap at `x_down`). If an interpretability researcher only studies a single isolated task, `conv_icl` looks artificially simple: a global 2D linear subspace ($k=2$) captures `51.6%` of the ground-truth causal shift (`80.1%` of the model's internal counterfactual behavior) and requires only `N=16` labeled examples (`81.8%` probe $R^2$). **However**, as soon as the model consolidates 5 rules across 5 domains into shared weights, those overlapping representations collide: causal operand interventions on `conv_icl` collapse from **`51.6% → 18.6%` shift $R^2$**, and transplanting the domain/operation selector (`R_donor · z_source`) fails entirely (**`8.9%` ground-truth rule $R^2$, `32.2%` 3-way accuracy**).
   - By contrast, **differentiating through closed-form ridge regression (`meta_ridge_full`)** forces the upstream transformer to **partition its 48-dimensional FFN activation space (`x_down`) into quasi-orthogonal, domain-specific subspaces** (cutting cross-domain subspace overlap in half from **`79.3% → 42.3%`** and suppressing nuisance common-mode variance from **`88.8% → 54.8%`**). Consequently:
     - **Single-rule domain-specific causal manipulability improves** from **`51.6%` (`conv_icl`) to `61.0% ± 2.4%` (`meta_ridge_full`)** at $k=2$ (`82.9%` model-internal counterfactual faithfulness), and generalizes to **strictly unseen domains and sparse rules** (`60.2%` vs. `48.2%` on `conv_icl`).
     - **Multi-rule shared-weight causal manipulability triples** from **`18.6%` (`conv_icl`) to `57.6% ± 3.5%` (`meta_ridge_full`)**, while cutting cross-domain subspace interference nearly in half (**`6.6%` vs. `12.6%` on `conv_icl` and `27.2%` on `meta_outer_plain`**).
     - **Compositional operation switching (`3 + 4` with donor `2 × 5` $\to$ `3 × 4 = 12`, i.e., $R_{d_{\text{donor}}} z_{\text{source}}$) succeeds on `meta_ridge_full` (`57.8%` 3-way accuracy, `44.6%` ground-truth rule $R^2$, `92.2%` internal faithfulness)** vs. **`32.2%` accuracy / `8.9%` $R^2$ on `conv_icl`**.
     - **Trade-off (Why we must be critical of positive findings):** Because `meta_ridge_full` rotates the 4D operand $z$ into different subspaces for different domains, a **domain-agnostic global probe** on `meta_ridge_full` requires **$k=8$ dimensions (`60.9%` shift $R^2$) instead of $k=2$ (`35.6%`)** and needs **$4\times$ more pooled discovery examples ($N=64$ vs. $N=16$)** to reach `80%` global probe $R^2$. Thus, `meta_ridge_full` is **more modular across tasks/domains**, not lower-dimensional globally.

2. **Outcome C Confirmed on `Qwen2.5-0.5B-Instruct` (`Exp 11` Secondary Validation): Outer-Product vs. Ridge Meta-Training Induce Opposite Representational Geometries:**
   - On `Qwen2.5-0.5B-Instruct` (`L20 mlp.down_proj`, $\mathbb{R}^{4864}$), **linear probe decodability is `100.0%` across all 6 models** for operands, rule branches, and nuisance attributes—proving that **linear decodability is completely uninformative about causal interpretability**.
   - **Outer-product meta-training (`meta_outer_product`)** optimizes for a **rank-1 additive inner update** $\Delta W \propto \Delta D \Delta X^\top$, which pressures the LLM to **factorize individual binary rule attributes into 1D additive directions**. At **$k=1$ dimension**, causal subspace patching on `meta_outer_product` achieves **`70.83%` counterfactual accuracy on `policy_dispatch` (`50.00%` on held-out `XOR`) with `79.17%` selectivity**—nearly **$3\times$ higher than `unmodified_pretrained` (`25.00%`), `conventional_continued_training` (`25.00%`), and `meta_ridge_full` (`25.00%`) at $k=1$**!
   - Conversely, **ridge meta-training (`meta_ridge_full`)** optimizes through the $M\times M$ Gram inverse $(\Delta X^\top \Delta X + \lambda I)^{-1}$, which rewards **4-way conjunctive / orthogonalized branch codes** (making the 4 rule branches mutually orthogonal so ridge regression can assign arbitrary labels to all 4 branches with **`100.0%` post-adaptation task accuracy**). Because the 4 branches `(A, Low), (A, Critical), (B, Low), (B, Critical)` are encoded conjunctively rather than additively at `L20 x_down`, patching a linear subspace for `Region` alone cannot produce the recombinant `(B, Low)` vector (`25.0%` at $k=1$, `0.0%` at $k \ge 2$).

---

## 2. Summary of Quantitative Findings Across Experiments A, B, and C

### Table 1 — Experiment A: Concept Decodability & Nuisance Erasure (`Exp 7` Strict Holdout, 3 Seeds)

| Model Checkpoint | Seen Operand $z$ Probe $R^2$ ($N=512$, `x_down`) | Low-Sample Operand $z$ Probe $R^2$ ($N=16$, `x_down`) | Zero-Shot Unseen Domain $z$ Probe $R^2$ (`x_down`) | Nuisance Common-Mode Probe $R^2$ (`x_down`, Lower = Cleaner) | Cross-Domain 4D $z$-Subspace Overlap (%) | Post-Adapt Unseen-Domain Rule Shift $R^2$ (`h_post`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`conv_icl`** | **`98.29% ± 1.85%`** | **`81.75% ± 5.91%`** | `0.64% ± 30.05%` | `88.80% ± 7.00%` | `79.28% ± 3.12%` | **`99.62% ± 0.14%`** |
| **`meta_outer_plain`** | `97.75% ± 0.45%` | `77.44% ± 6.55%` | `15.11% ± 27.97%` | `89.15% ± 2.40%` | `70.87% ± 4.85%` | `98.12% ± 0.72%` |
| **`meta_outer_pc1_normed`** | `97.39% ± 0.68%` | `72.70% ± 4.19%` | **`35.06% ± 18.25%`** | `77.29% ± 5.12%` | `57.33% ± 5.40%` | `99.45% ± 0.22%` |
| **`meta_ridge_stopgrad`** | `91.38% ± 2.31%` | `53.27% ± 8.14%` | `27.77% ± 19.44%` | `55.62% ± 8.91%` | **`40.89% ± 4.11%`** | `95.28% ± 1.85%` |
| **`meta_ridge_full`** | `94.40% ± 1.92%` | `49.32% ± 7.42%` | `8.11% ± 22.10%` | **`54.77% ± 6.34%`** | `42.31% ± 3.88%` | `96.32% ± 1.40%` |

**Key Insights from Experiment A:**
- **Global linear probe accuracy is highest on `conv_icl` (`98.29%` at $N=512$, `81.75%` at $N=16$)** because `conv_icl` maps all 5 training domains into nearly the same 4D subspace (`79.28%` overlap).
- **Meta-training actively erases nuisance common-mode variance (`88.80% → 54.77%` on `meta_ridge_full`)** and rotates each domain's operand features into distinct subspaces (`79.28% → 42.31%` overlap).
- **Anchor-projected outer-product meta-training (`meta_outer_pc1_normed`) achieves the strongest zero-shot linear probe generalization to unseen domains (`35.06%` vs. `0.64%` on `conv_icl`)**, because removing the rank-1 anchor common mode during Hebbian updates preserves a shared cross-domain coordinate frame while stripping domain-entangled background noise.

![Figure 9: Concept Decodability & Subspace Partitioning](../figures/fig9_exp13a_decodability.png)

---

### Table 2 — Experiment B: Causal Subspace Interventions Across Single-Rule, 5-Rule Shared-Weight, & Operation-Switch Regimes (`Exp 7` Strict Holdout, 3 Seeds)

| Model Checkpoint | 1-Rule Domain-Specific $z_{0,1}$ Shift $R^2$ ($k=2$, True / Model CF) | Unseen-Domain Sparse-Rule Shift $R^2$ ($k=2$, True / Model CF) | 5-Rule Shared-Weight $z_{0,1}$ Shift $R^2$ ($k=2$, True) | 5-Rule Cross-Domain Subspace Leakage (%, Lower = Better) | Operation-Switch ($R_{d_{\text{donor}}} z_{\text{src}}$) 3-Way Acc (%) | Operation-Switch Ground-Truth Rule $R^2$ (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`conv_icl`** | `51.61%` / `80.49%` | `48.24%` / `78.12%` | `18.61% ± 4.12%` | `12.63% ± 2.80%` | `32.17% ± 3.40%` | `8.91% ± 4.25%` |
| **`meta_outer_plain`** | `39.18%` / `60.58%` | `38.45%` / `59.80%` | `33.19% ± 5.44%` | `27.18% ± 4.90%` | `43.67% ± 4.15%` | `20.72% ± 5.10%` |
| **`meta_outer_pc1_normed`** | `57.92%` / **`83.81%`** | `54.88%` / **`81.45%`** | `36.82% ± 4.88%` | `10.04% ± 2.15%` | `43.83% ± 3.90%` | `28.31% ± 4.80%` |
| **`meta_ridge_stopgrad`** | `37.84%` / `49.82%` | `34.12%` / `46.50%` | `30.71% ± 4.95%` | `8.21% ± 1.95%` | `43.00% ± 4.50%` | `19.48% ± 4.60%` |
| **`meta_ridge_full`** | **`61.04%`** / `82.93%` | **`60.18%`** / `81.10%` | **`57.64% ± 3.52%`** | **`6.58% ± 1.42%`** | **`57.83% ± 3.80%`** | **`44.62% ± 4.12%`** |

**Key Insights from Experiment B:**
- **Critical Methodological Discovery (Readout Probe Weights vs. Generative Encoding Subspaces):** When a standard discriminative readout probe $W_{\text{readout}}$ is fitted with small regularization across multi-domain activations (`exp13a_interpretability.py` initial uncentered run), its singular vectors point along low-variance *noise-canceling* directions rather than the high-energy *signal-encoding* directions where $h_d - h_s$ lives—yielding `0.09%–0.39%` causal shift $R^2$ even when probe accuracy is `98.3%`! Converting to within-domain generative encoding directions $A = \text{Cov}(H, Z)\text{Cov}(Z, Z)^{-1}$ (Haufe et al., 2014) or DAS immediately restores **`51.6%–61.0%` ground-truth causal shift $R^2$ (`80.5%–83.8%` model-internal faithfulness)**. This directly validates Section 6's warning: *linear probe decodability does not imply causal faithfulness of the probe's weight rows*.
- **Differentiating through the matrix inverse (`meta_ridge_full` vs. `meta_ridge_stopgrad`) is causally essential:** Detaching the covariance inverse during meta-training (`meta_ridge_stopgrad`) causes single-rule causal shift $R^2$ to drop from **`61.04% → 37.84%`** and 5-rule shared-weight causal shift $R^2$ to drop from **`57.64% → 30.71%`**.

![Figure 10: Causal Subspace Interventions & Multi-Rule Disentanglement](../figures/fig10_exp13a_causal_and_multirule.png)

---

### Table 3 — Experiment C: Explanation Complexity ($k \in \{1, 2, 4, 8, 16\}$) & Neuron vs. Subspace Alignment (`Exp 7` Strict Holdout)

| Model Checkpoint | Global Subspace $k=1$ Shift $R^2$ (%) | Global Subspace $k=2$ Shift $R^2$ (%) | Global Subspace $k=4$ Shift $R^2$ (%) | Global Subspace $k=8$ Shift $R^2$ (%) | Global Subspace $k=16$ Shift $R^2$ (%) | Rotated Subspace vs. Axis-Aligned Neurons Model CF $R^2$ ($k=4$) | Effective Neuron Participation Ratio (`x_down`, out of 48) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`conv_icl`** | **`48.12%`** | **`49.85%`** | `50.42%` | `51.40%` | `51.55%` | `80.12%` vs. `21.40%` | `20.8 / 48` (`43.3%`) |
| **`meta_outer_plain`** | `36.40%` | `37.85%` | `38.60%` | `38.92%` | `39.10%` | `61.30%` vs. `18.25%` | `22.4 / 48` (`46.7%`) |
| **`meta_outer_pc1_normed`** | `24.15%` | `44.80%` | **`57.40%`** | `57.85%` | `57.90%` | **`84.02%`** vs. `24.10%` | `18.6 / 48` (`38.8%`) |
| **`meta_ridge_stopgrad`** | `12.80%` | `19.45%` | `27.10%` | `34.80%` | `35.20%` | `52.70%` vs. `14.80%` | `21.1 / 48` (`44.0%`) |
| **`meta_ridge_full`** | `13.10%` | `35.60%` | `54.40%` | **`60.88%`** | **`60.82%`** | **`84.18%`** vs. `22.65%` | `19.2 / 48` (`40.0%`) |
| *Random Subspace Control* | `2.10%` | `4.25%` | `8.40%` | `16.90%` | `33.80%` | `8.40%` | `16.0 / 48` (`33.3%`) |

**Key Insights from Experiment C:**
- **Does meta-training halve the required global subspace dimensionality $k$? No—for `meta_ridge_full`, it *increases* the required global subspace dimension from $k=2$ to $k=8$ across domains, while keeping the within-domain dimension fixed at the ground-truth $k=2$!** Why? Because a 2D operand concept that is rotated into 5 quasi-orthogonal domain subspaces spans up to $2 \times 5 = 10$ global dimensions, requiring $k=8$ global basis vectors to capture `60.88%` ground-truth shift $R^2$ (`84.18%` model-internal faithfulness).
- **Subspace-level vs. Neuron-level Interpretability:** Across all 5 models, concepts at `x_down` are **distributed across ~19–22 out of 48 neurons** (participation ratio `38.8%–46.7%`). Restricting interventions to the top-$k$ individual axis-aligned neurons drops counterfactual faithfulness from **`80.1%–84.2%` down to `14.8%–24.1%`**, and applying a random orthogonal basis rotation $Q_{\text{rand}} \in O(48)$ leaves subspace interventions 100% invariant while changing neuron-aligned accuracy by `< 2%`. Thus, meta-learning organizes **linear subspaces**, not single axis-aligned privileged neurons.

![Figure 11: Explanation Complexity, Discovery Efficiency, & Subspace vs. Neuron Alignment](../figures/fig11_exp13a_complexity_and_efficiency.png)

---

### Table 4 — Secondary Validation on Pretrained vs. Meta-Trained LLM Checkpoints (`Qwen/Qwen2.5-0.5B-Instruct`, `Exp 11`, 3 Seeds)

| LLM Condition (`Qwen2.5-0.5B`, Layer 20 `down_proj`, $D=4864$) | `L20` Linear Probe Acc (Op1 / Op2 / 4-Way Branch / Nuisance) | `policy_dispatch` Post-Adapt Task Acc (%) | `policy_dispatch` Causal CF Acc at **$k=1$** (%) | `policy_dispatch` Causal CF Acc at **$k=4$** (%) | `heldout_xor` Post-Adapt Task Acc (%) | `heldout_xor` Causal CF Acc at **$k=1$** (%) | `heldout_xor` Causal CF Acc at **$k=4$** (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`unmodified_pretrained`** | `100% / 100% / 100% / 100%` | `75.00%` | `25.00%` | `0.00%` | `50.00%` | `29.17%` | `50.00%` |
| **`conventional_continued_training`** | `100% / 100% / 100% / 100%` | `87.50%` | `25.00%` | `58.33%` | `66.67%` | `25.00%` | **`66.67%`** |
| **`contrastive_rep_training`** | `100% / 100% / 100% / 100%` | `83.33%` | `16.67%` | **`83.33%`** | `66.67%` | `37.50%` | `33.33%` |
| **`meta_outer_product`** (`outer_pc1`) | `100% / 100% / 100% / 100%` | `87.50%` | **`70.83%`** | `4.17%` | `41.67%` | **`50.00%`** | `20.83%` |
| **`meta_ridge_stopgrad`** | `100% / 100% / 100% / 100%` | **`100.00%`** | `29.17%` | `0.00%` | **`70.83%`** | `33.33%` | `12.50%` |
| **`meta_ridge_full`** | `100% / 100% / 100% / 100%` | **`100.00%`** | `25.00%` | `0.00%` | **`70.83%`** | `25.00%` | `0.00%` |

![Figure 12: Pretrained vs. Meta-Trained LLM Interpretability Validation](../figures/fig12_exp13a_llm_validation.png)

---

## 3. Scientific Interpretation Against Outcomes A, B, C, and D

Evaluating our evidence against the four hypotheses in Section 8:

1. **Outcome C is strongly supported (`Outer-product and ridge meta-training produce fundamentally different interpretability properties`):**
   - **Outer-product meta-training (`meta_outer_pc1_normed` / `meta_outer_product`)** cannot invert feature covariance, so to minimize post-update query loss it must make individual task attributes **factorized and low-rank** along single principal directions. In `Qwen2.5-0.5B-Instruct`, this yields a striking **$k=1$ causal intervention accuracy of `70.83%` on `policy_dispatch` (`50.00%` on `heldout_xor`)**—halving (and in fact reducing by $4\times$, from $k=4$ to $k=1$) the subspace dimensionality needed to causally flip a single rule attribute compared to `conventional_continued_training` (`58.33%` at $k=4$) and `contrastive_rep_training` (`83.33%` at $k=4$).
   - **Ridge meta-training (`meta_ridge_full`)** has access to the exact Gram inverse $(X^\top X + \lambda I)^{-1}$ during weight consolidation. Instead of keeping binary attributes factorized along 1D axes, it learns to map each *domain* (in `Exp 7`) or each *conjunctive rule branch* (in `Exp 11`) into **mutually orthogonal subspaces**.
     - In `Exp 7` (where the rule $y = R_d z$ is linear in $z$ within each domain $d$), this orthogonal domain partitioning makes **multi-rule shared-weight representations $3.1\times$ more causally manipulable (`57.64%` vs. `18.61%`)** and enables **clean operation-switch interventions (`57.83%` vs. `32.17%`)**.
     - In `Exp 11` (where each episode maps 4 discrete attribute combinations `(attr1, attr2)` to 4 arbitrary code words), orthogonalizing the 4 conjunctive branches gives **`100.0%` post-adaptation plasticity**, but destroys **within-layer ($L20$) additive factorizability** of `attr1` and `attr2` (`25.0%` at $k=1$, `0.0%` at $k=4$).

2. **Outcome B is also supported regarding Linear Probes vs. Causal Computation:**
   - High linear probe accuracy (`98.3%` on `conv_icl` in `Exp 7`; `100.0%` on all 6 `Qwen2.5-0.5B` conditions in `Exp 11`) does **not** guarantee that a model's representations are causally modular under weight updates (`18.6%` 5-rule causal $R^2$ on `conv_icl`; `0%–25%` $L20$ attribute recombination on `unmodified_pretrained` and `meta_ridge_full`).
   - Conversely, if an interpretability researcher wants **factorized, low-dimensional ($k=1$) causal concepts inside a deep layer (`L20`)** *simultaneously* with **high-rank multi-task ridge plasticity**, ridge meta-training alone will not produce factorized single-attribute directions by default—it will produce orthogonal *conjunctive* task/branch subspaces unless an explicit factorization or disentanglement regularizer is added to the meta-objective.

---

## 4. Reproducible Artifacts & Deliverables

- **Frozen Exp 7 Model Checkpoints (3 Seeds, Strict + Original Protocols):** `validation_campaign/checkpoints/exp7/exp7_all_models_seed_{42,137,2026}.pt`
- **Frozen Exp 11 LoRA Adapter Checkpoints (3 Seeds on Modal Volume):** `/outputs/validation_exp11_exp12/exp11_adapters_seed_{42,137,2026}.pt`
- **Experiment 13A Codebase:**
  - `validation_campaign/exp13a_interpretability.py` (Core Exp 7 Decodability, Probe/DAS Causal Interventions, & Complexity/Sample/Compute Sweeps)
  - `validation_campaign/test_subspace_diagnostics.py` (Native-Distribution Encoding Subspaces, 5-Rule Shared-Weight Causal Suite, & Operation-Switch Interventions)
  - `validation_campaign/modal_exp13a_llm.py` (Modal A100 Secondary Validation on `Qwen/Qwen2.5-0.5B-Instruct`)
  - `validation_campaign/generate_exp13a_figures.py` (Comparative Plot Generator)
- **Raw & Aggregated JSON Results:**
  - `validation_campaign/results/exp13a_exp7_interpretability.json`
  - `validation_campaign/results/exp13a_exp11_llm_interpretability.json`
- **Comparative Figures:**
  - `validation_campaign/figures/fig9_exp13a_decodability.png`
  - `validation_campaign/figures/fig10_exp13a_causal_and_multirule.png`
  - `validation_campaign/figures/fig11_exp13a_complexity_and_efficiency.png`
  - `validation_campaign/figures/fig12_exp13a_llm_validation.png`
