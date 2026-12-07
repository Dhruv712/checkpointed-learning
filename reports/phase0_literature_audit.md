# Phase 0.B — Literature and Baseline Audit

**Date:** November 26, 2026  
**Scope:** Independent verification of prior art, mathematical equivalence, novelty claims, and baseline implementation fidelity across `reports/rep_alignment_overview.md`, `src/`, and `experiments/`.

---

## Executive Summary

Acting as a skeptical external reviewer, we audited six families of prior work against the mechanisms proposed in our research program and inspected the exact baseline code in `continual-learning/benchmarks/run_benchmarks.py` and `analytical-consolidation/`.

1. **Major Prior-Art Overlap on Closed-Form ICL Compilation & Knowledge Editing:**  
   - **In-Context Compilation (ICC; Merzin et al., *Findings of EMNLP 2026*)** already demonstrated training-free, closed-form ridge regression compiling few-shot ICL activation deltas into transformer weights (`self_attn.o_proj` and `mlp.down_proj` ablations). Our codebase (`exp3`/`exp4`/`exp5`) **never implemented or ran ICC**, despite `11-26-overnight-spec.md` listing it as a primary competitor.
   - **MEMIT (Meng et al., *ICLR 2023*)** and **AlphaEdit (Fang et al., *ICLR 2025*)** already derived the exact closed-form ridge equations with covariance preservation and null-space projection that we use in `math_solvers.py`. Specifically, our `solve_ridge_primal` ($\Delta W = (D_n X_n^\top + \beta D_p X_p^\top)(X_n X_n^\top + \alpha X_g X_g^\top + \beta X_p X_p^\top + \lambda I)^{-1}$) is **mathematically identical** to MEMIT's normal equation $\Delta W = R K_1^\top (C_0 + K_1 K_1^\top)^{-1}$, and our `solve_nullspace_constrained_ridge` is **mathematically identical** to AlphaEdit's null-space projected update $\Delta W = R K_1^\top P (K_p K_p^\top P + K_1 K_1^\top P + \lambda I)^{-1}$.
2. **Concurrent Overlap on Hidden-State Context Distillation into `mlp.down_proj`:**  
   - **Learning What to Remember: Test-Time Training via Context Distillation (TTCD / IP-TTCD; Wang, Dang et al., *arXiv:2608.01672*, Aug 2026)** explicitly formulates outer-product fast-weight updates on `mlp.down_proj` driven by the hidden-state discrepancy between a long-context teacher and a short-context student ($\Delta W_{\text{down}} = \eta (Y^{(T)} - Y^{(S)}) Z^{(S)\top}$), and meta-trains/continually pretrains transformers through this update.
3. **Critical Baseline Implementation Flaws in `run_benchmarks.py`:**  
   - **`O-LoRA` (Wang et al., *Findings of EMNLP 2023*)** was modified at inference time to scale each task's adapter by $1/\sqrt{T}$ (`scale_w = [1.0 / math.sqrt(len(active_list))]` at lines 711 and 754 of `run_benchmarks.py`) rather than summing them unscaled ($W_0 + \sum_{i=1}^T B_i A_i$) as specified in Eq. 9 of Wang et al. (2023). On 8 tasks (`TRACE-8`), this shrinks Task 1–8 adapter magnitudes by $2.83\times$, artificially depressing O-LoRA's task acquisition and retention.
   - **`SLoRA-Pre` (Yang et al., *ACL 2026*)** was modified in `_denoise_and_fold_slora_pre` (lines 530–545 of `run_benchmarks.py`) in two ways: (i) it divides the Grassmannian similarity $\phi_c = \|U_{0,c}^\top U_c\|_F^2$ by $c$, turning a monotonically increasing score into an average score that biases selection toward rank $c^* = 4$ (pruning $75\%$ of rank-16 components instead of the paper's $\sim 30\%$), and (ii) it re-orders singular vectors of $\Delta W_k$ by alignment with $U_0$ rather than taking the top-$c$ singular vectors by singular value $\Sigma_k$ as specified in Definition 1 of Yang et al. (2026). Furthermore, both `O-LoRA` and `SLoRA-Pre` were restricted to `TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]` at rank $r=4$ (`O-LoRA`) or $r=16$ (`SLoRA-Pre`), whereas SLoRA (ACL 2026) uses $r=64$ across all 7 attention+MLP modules (where `down_proj` has $97\%$ retention).
4. **What Remains Plausibly Novel:**  
   - **Functionally Weighted Reduced-Rank Ridge Regression (`Exp 5`):** Using downstream logit/KL Jacobian sensitivity ($H_{\text{logit}} = \frac{1}{N}\sum J_i^\top J_i$ or $H_{\text{KL}} = \frac{1}{N}\sum J_i^\top F_i J_i$) to whiten the target shift space ($S = (H_{\text{norm}} + \epsilon I)^{1/2}$, $\Delta W_r = S^{-1} \text{RRR}_r(X, S D, \lambda)$) so low-rank analytical updates preserve functionally sensitive readout directions rather than merely high-variance Euclidean directions.
   - **Controlled $2\times 2$ Comparison of Outer-Product (TTCD-style) vs. Ridge (R2-D2/MEMIT-style) Meta-Plasticity (`Exp 7`):** Showing that while R2-D2 (Bertinetto et al., 2019) differentiated through ridge regression for final-layer classification heads and TTCD (Wang et al., 2026) meta-trained outer-product updates on `mlp.down_proj`, meta-training through covariance-corrected ridge consolidation induces both cross-domain orthogonality *and* within-domain feature whitening (isotropy), whereas outer-product meta-training leaves within-domain features anisotropic and fails under multi-rule sequential accumulation.
   - **Empirical Mid-Layer Split-Building & Calibrated vs. Shared Readout Law:** Combining frozen mid-layer activation-centroid routing + out-of-distribution domain gating (`0.0000` control KL) with the architectural finding that unlocking the top 2 readout layers (`L34–35` / `L62–63`) improves routed branches while degrading shared-weight continual learning.

---

## 1. In-Context Compilation (ICC) & Closed-Form ICL-to-Weights Methods

### 1.1 Verification of Published Literature
- **In-Context Compilation (ICC) — Merzin, Elisha, Barkan, Toib, & Koenigstein (*Findings of EMNLP 2026*, pp. 20777–20796; [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.983/), [GitHub](https://github.com/michaelmerzin/in-context-compilation)):**
  - **Core Mechanism:** Compiles the behavioral shift between a no-context forward pass ($n$) and a with-context (few-shot ICL) forward pass ($w$) into model weights without gradients or backpropagation.
  - **Step 1 (Correction Set $G$):** Filters calibration examples to those where ICL corrects the no-context prediction ($G = \{i \mid \hat{y}_i^w = y_i \land \hat{y}_i^n \neq y_i\}$), or unsupervised via 1D 2-means clustering on $D_{\text{KL}}(P_i^w \| P_i^n)$.
  - **Step 2 (Global Row Localization):** Records last-token inputs to `self_attn.o_proj` across all layers $\ell$, scores each output row $(\ell, j)$ by mean absolute shift $s_{\ell,j} = \frac{1}{|G|}\sum_{i \in G} |z_{\ell,i}^w[j] - z_{\ell,i}^n[j]|$, and selects the global top $k = p \cdot L \cdot d$ rows across the entire network (or automatically via cross-fit $R^2 \cdot \text{Var}(\delta)$).
  - **Step 3 (Closed-Form Ridge Solve):** Solves Tikhonov-regularized least squares mapping no-context last-token inputs $H^n \in \mathbb{R}^{|G| \times d_{\text{in}}}$ to with-context outputs $H^w (W_S^o)^\top$:
    $$W_S^* = \arg\min_W \|H^n W^\top - H^w (W_S^o)^\top\|_F^2 + \mu \|W - W_S^o\|_F^2$$
    Writing $W = W_S^o + \Delta W$, this is identically:
    $$\Delta W = \underbrace{\big((W_S^o (H^w)^\top - W_S^o (H^n)^\top)\big)}_{D_{\text{mod}}} H^n \big((H^n)^\top H^n + \mu I\big)^{-1}$$
  - **Ablation on `mlp.down_proj` vs `self_attn.o_proj`:** In Section 4.3 and Appendix A.4 (Table 10), Merzin et al. explicitly compare applying this exact ridge regression equation to `mlp.down_proj` versus `self_attn.o_proj` across 7 tasks on Mistral-7B, finding `o_proj` outperforms `mlp.down_proj` by $+1.92\%$ on average when fitting `module_delta` ($W(H^w - H^n)$).
- **Task Vectors & Function Vectors:**
  - **Hendel, Geva, & Globerson (*Findings of EMNLP 2023*, arXiv:2310.15916), "In-Context Learning Creates Task Vectors":** Shows that ICL compresses demonstrations into a single intermediate-layer residual vector $\theta(S)$ at the final prompt token; patching $\theta(S)$ into a zero-shot prompt at middle layers (`L14–L20`) recovers ICL accuracy.
  - **Todd, Li, Sharma, Mueller, Wallace, & Bau (*ICLR 2024*, arXiv:2310.15213), "Function Vectors in Large Language Models":** Uses causal mediation analysis to identify a sparse set of attention heads whose summed `o_proj` outputs form a static vector $v_t$ added to the residual stream.
  - **Liu, Ye, Xing, & Zou (*ICLR 2024*, arXiv:2311.06668), "In-Context Vectors (ICV)":** Extracts the top principal component of activation shifts $h_{\text{teach}} - h_{\text{base}}$ and steers hidden states at inference.
- **Theoretical Context-to-Weight Equivalence:**
  - **Chen et al. (*ICML 2024*, arXiv:2406.02847), "Exact Conversion of In-Context Learning to Model Weights in Linearized-Attention Transformers":** Proves exact conversion of ICL context into KV bias matrices for linear attention.
  - **Dherin et al. / Google Research (*2025*, arXiv:2507.16003), "Learning without training: The implicit dynamics of in-context learning"** and **arXiv:2511.17864, "Equivalence of Context and Parameter Updates in Modern Transformer Blocks":** Prove that a single self-attention + MLP block with context is mathematically equivalent to a rank-1 weight patch on the MLP for a single token step, while noting that naive single-token patches break during multi-token autoregressive generation.

### 1.2 Audit of Codebase (`exp3`/`exp4`/`exp5`) vs. ICC
- **Was ICC implemented in `analytical-consolidation/`?** **No.** A full grep of `/analytical-consolidation/` shows **zero occurrences** of ICC, Merzin et al., correction-set filtering $G$, or row-sparse global `o_proj` selection.
- **How `exp3_analytical_consolidation.py` relates to ICC:**
  - In `exp3_analytical_consolidation.py` (lines 884–921), our "module_delta" condition solves $\Delta W = (A^* - A) X^\top (X X^\top + \lambda I)^{-1}$ on a single layer's `o_proj` or `down_proj`. Because $A^* - A = W (X^* - X)$ (verified to $0.004$ relative error at line 353), our `module_delta` ridge solve is **algebraically identical to dense single-layer ICC** ($\mu = \lambda$, $p = 1.0$, without correction-set filtering $G$).
  - Crucially, `exp3` discovered why Merzin et al. (2026) found `mlp.down_proj` inferior to `o_proj` under `module_delta`: when editing `mlp.down_proj`, fitting `module_delta` ($a_t - a_s$, the MLP's own shift) ignores the attention shift from the first half of the block and drops AG News accuracy from $60\%$ to $52\%$, whereas fitting `residual_delta` ($h_t^{(L)} - h_s^{(L)}$, the full post-block residual shift) raises `mlp.down_proj` accuracy to **$80\%$** ($83.3\%$ teacher-gap recovery).
  - Furthermore, while ICC only captures the **single final prompt token** (Appendix A.5 of Merzin et al.), `exp3` demonstrated that for open-ended reasoning (`Cryo`), final-prompt-token patching/consolidation yields $0\%$ recovery because generated answer tokens attend back to unshifted prompt keys/values; capturing the **question + answer token trajectory** (`q10_a8` or `all_question_and_answer`) is required for multi-sentence reasoning.

---

## 2. Learning What to Remember / Test-Time Training via Context Distillation

### 2.1 Verification of Published Literature
- **Learning What to Remember: Test-Time Training via Context Distillation (TTCD / IP-TTCD) — Wang, Dang, Zhu, Wen, Fu, Chai, & Lee (*arXiv:2608.01672*, Aug 2026; [GitHub](https://github.com/dangxingyu/ttcd)):**
  - **Architecture & Objective:** Runs two views of the same transformer: a long-window teacher ($w_T$) that sees distant context and a short-window student ($w_S < w_T$) that only sees local tokens. Defines a hidden-state context distillation loss on the MLP output:
    $$\mathcal{L}_t^{\text{CD}} = \frac{1}{2} \big\| y_t^{(S)} - \text{stopgrad}(y_t^{(T)}) \big\|_2^2, \quad y_t^{(r)} = W_{\text{down}} z_t^{(r)}$$
  - **In-Place Fast-Weight Update (`IP-TTCD`, Eq. 6 & Eq. 12):** Uses the MLP down-projection $W_{\text{down}}$ as the fast weight updated online via a single gradient step (outer product) over chunk $\mathcal{C}_i$:
    $$\Delta W_{\text{down}}^{(i)} = \frac{\eta_i}{|\mathcal{C}_i|} \big( Y_i^{(T)} - Y_i^{(S)} \big) \big( Z_i^{(S)} \big)^\top$$
    and in its practical meta-trained form (Eq. 11–12), applies L2-normalization to student MLP activations $K_i = \ell_2\text{-norm}(\bar{Z}_i^{(S)})$ and a learned projection $R_i = W_{\text{down}}^{(0)} W_{\text{proj}}(\bar{Z}_i^{(T)} - \bar{Z}_i^{(S)})$ before computing $\Delta W_{\text{down}}^{(i)} = \beta_i R_i K_i^\top$, training the slow weights end-to-end through this update!
- **Cartridges — Eyuboglu et al. / Hazy Research (*ICLR 2026*; [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/4681359a7b1e94571598ad1adda35e6e-Paper-Conference.pdf), [GitHub](https://github.com/HazyResearch/cartridges/)):**
  - Compresses a large corpus into a small trainable KV cache $Z$ ("Cartridge") offline using **Self-Study** (generating synthetic conversations about the context) + output-level context distillation: $\min_Z \sum D_{\text{KL}}(F(\cdot \mid \tilde{c} \oplus x[:i]) \,\|\, F_Z(\cdot \mid x[:i]))$.
  - Note: Our `Cryo` domain study (`reports/rep_alignment_overview.md` Section 3) uses "Teacher synthetic self-play practice prompts" where the prompted Teacher generates replies on practice questions that are then distilled into Student weights—this is conceptually very close to Cartridges' Self-Study and Padmanabhan et al. (2023)'s transfer set generation, except we distill into mid-layer LoRA/MLP weights rather than a prefix KV cache.
- **Earlier Context Distillation & TTT Prior Art:**
  - **Askell et al. (*arXiv:2112.00861*, 2021)** & **Snell, Klein, & Zhong (*arXiv:2209.15189*, 2022), "Learning by Distilling Context":** Established minimizing output token KL divergence between a prompted teacher $p(y \mid c, x)$ and unprompted student $p_\theta(y \mid x)$ on scratchpad/instruction tasks.
  - **Padmanabhan, Onoe, Zhang, Durrett, & Choi (*NeurIPS 2023*, arXiv:2306.09306), "Propagating Knowledge Updates to LMs Through Distillation":** Generates a synthetic transfer set from a teacher prompted with an entity definition and distills the teacher's output distribution into student weights via gradient descent.
  - **Mu, Li, & Goodman (*NeurIPS 2023*, arXiv:2304.08467), "Learning to Compress Prompts with Gist Tokens":** Meta-trains an LLM with attention masks to compress prompts into a few KV gist tokens.
  - **TTT-Linear / TTT-MLP — Sun et al. (*ICML 2024*, arXiv:2407.04620):** Replaces attention hidden state with a linear/MLP layer updated online via self-supervised reconstruction gradient steps.

### 2.2 Direct Comparison to Our Mechanisms
- **Overlap with IP-TTCD (Wang et al., Aug 2026):** IP-TTCD's Eq. 6/12 ($\Delta W_{\text{down}} = \eta (Y^{(T)} - Y^{(S)}) Z^{(S)\top}$ with $\ell_2$-normalized $Z^{(S)}$) is **mathematically identical** to the "Outer-Product Analytical Consolidation" rule in our **Experiment 7** (`outer_product_update` in `exp7_outer_vs_ridge_meta.py`, lines 46–56: $\Delta W = \frac{\eta}{N d_{\text{in}}} D X^\top$ with RMS-normalized $X$). Furthermore, IP-TTCD already pretrains/continually pretrains transformers by differentiating through this exact outer-product update on `mlp.down_proj`!
- **Our Distinction Relative to IP-TTCD:**
  1. IP-TTCD uses a **First-Order Outer-Product** rule ($\Delta W \propto D X^\top$) without covariance inversion $(X X^\top + \lambda I)^{-1}$ and without general-knowledge anchor covariance $X_g X_g^\top$.
  2. Our **Experiment 7** directly pits IP-TTCD's outer-product rule (Condition A & Condition C) against second-order Ridge Consolidation (Condition B & Condition D), proving that when inputs have correlated features ($\rho = 0.70$) or sequential tasks share weights, outer-product updates suffer severe self-interference unless replaced by ridge covariance inversion $(X X^\top + \lambda I)^{-1}$.

---

## 3. ROME, MEMIT, and AlphaEdit vs. Our Analytical Consolidation & Null-Space SVD

### 3.1 Side-by-Side Mathematical Comparison

| Method | Target Module | Closed-Form Update Equation | How Targets & Keys Are Constructed | Preservation Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **ROME** (Meng et al., *NeurIPS 2022*) | Single mid-layer `mlp.down_proj` ($W_{\text{out}}^\ell$) | $\Delta W = \frac{(v_* - W_0 k_*)(C_0^{-1} k_*)^\top}{(C_0^{-1} k_*)^\top k_*}$ | $k_*$: subject last-token MLP input; $v_*$: optimized via GD to emit target object | $C_0 = \lambda \mathbb{E}[k k^\top]$ estimated over Wikipedia tokens |
| **MEMIT** (Meng et al., *ICLR 2023*) | Range of mid-layer `mlp.down_proj` ($W_0$) | $\Delta W = R K_1^\top (C_0 + K_1 K_1^\top)^{-1}$ where $R = M_1 - W_0 K_1$ | $K_1$: batch of subject keys; $M_1$: GD-optimized residual targets split across layers | $C_0 = K_0 K_0^\top = \lambda \mathbb{E}[k k^\top]$ (uncentered covariance of general text) |
| **AlphaEdit** (Fang et al., *ICLR 2025*) | Range of mid-layer `mlp.down_proj` ($W$) | $\Delta W = R K_1^\top P (K_p K_p^\top P + K_1 K_1^\top P + \lambda I)^{-1}$ | $K_1, R$: same as MEMIT; $K_p$: prior-edit keys | Hard null-space projector $P = \hat{U}\hat{U}^\top = I - U_0 U_0^\top$ of $K_0 K_0^\top$, plus soft prior covariance $K_p K_p^\top$ |
| **Ours: `solve_ridge_primal`** (`math_solvers.py` L54) | Mid-layer `mlp.down_proj` (`L20`/`L24`) | $\Delta W = (D_n X_n^\top + \beta D_p X_p^\top)(X_n X_n^\top + \alpha X_g X_g^\top + \beta X_p X_p^\top + \lambda I)^{-1}$ | $X_n$: unprompted student MLP inputs across trajectory (`q10_a8` / full answer); $D_n = h_{\text{teach}}^{(L)} - h_{\text{stud}}^{(L)}$ from forward pass | Soft covariance $\alpha X_g X_g^\top$ (general controls) + $\beta X_p X_p^\top$ (prior tasks) + $\lambda I$ |
| **Ours: `solve_nullspace_constrained_ridge`** (`math_solvers.py` L258) | Mid-layer `mlp.down_proj` (`L24`) | $\Delta W = D_n X_\perp^\top (X_\perp X_\perp^\top + \lambda I)^{-1} P$ where $X_\perp = P X_n, P = I - Q_p Q_p^\top$ | Same forward-pass teacher-student delta $D_n$ and student trajectory keys $X_n$ | Hard null-space projector $P = I - Q_p Q_p^\top$ on top-$k$ SVD basis of $[X_g, X_p]$ |

### 3.2 Mathematical Identity Assessment
1. **Primal Ridge with Anchors (`solve_ridge_primal`) vs. MEMIT (Meng et al., 2023):**  
   Setting $K_1 = X_n$, $R = D_n$, and $C_0 = \alpha X_g X_g^\top + \beta X_p X_p^\top + \lambda I$, our incremental soft-preservation equation:
   $$\Delta W = D_n X_n^\top \big(X_n X_n^\top + \alpha X_g X_g^\top + \beta X_p X_p^\top + \lambda I\big)^{-1}$$
   is **100% algebraically identical** to MEMIT Eq. 14 ($\Delta = R K_1^\top (C_0 + K_1 K_1^\top)^{-1}$) combined with AlphaEdit Eq. 12's prior-edit term $K_p K_p^\top$. Even our multi-layer residual splitting in `exp3` Phase C (`frac = [0.4, 0.65, 1.0]` at line 1133 of `exp3_analytical_consolidation.py`, recomputing student activations layer-by-layer) is the exact multi-layer residual distribution algorithm of MEMIT Section 4.3!
2. **Null-Space Constrained Ridge (`solve_nullspace_constrained_ridge`) vs. AlphaEdit (Fang et al., 2025):**  
   Because $P = I - Q_p Q_p^\top$ is an orthogonal projector ($P^\top = P = P^2$), solving ridge regression on $X_\perp = P X_n$ yields:
   $$\Delta W = D_n (P X_n)^\top (P X_n X_n^\top P + \lambda I)^{-1} P = D_n X_n^\top P (X_n X_n^\top P + \lambda I)^{-1}$$
   which is **algebraically identical** to AlphaEdit's single-step null-space equation (Eq. 11/14 of Fang et al., ICLR 2025).
3. **What Is Genuinely Different Between Our Method and ROME/MEMIT/AlphaEdit?**  
   - **Target Acquisition (Forward-Pass ICL Teacher vs. Backprop Optimization of $z_i$):** ROME, MEMIT, and AlphaEdit edit isolated `(subject, relation, object)` factual triples by running **iterative gradient descent** on an intervention vector $z_i$ at the subject's last token to maximize $P(\text{object} \mid \text{subject}, \text{relation})$. They do **not** use a prompted ICL teacher. We obtain target shifts $D = h_{\text{teach}}^{(L)} - h_{\text{stud}}^{(L)}$ purely from a **forward pass of the ICL-prompted Teacher** (like ICC), extending MEMIT/AlphaEdit's linear associative memory solver from factual triple overrides to multi-token task rules and reasoning trajectories.
   - **Multi-Token Trajectory Regression (`q10_a8` / `all_question_and_answer`):** ROME/MEMIT/AlphaEdit only constrain a **single key vector per fact** (the last token of the subject entity). We align entire multi-token trajectories across question-tail and answer tokens ($M \approx 400\text{–}3000$ token columns for $N=30$ examples).
   - **Low-Rank Factorization & Functionally Weighted RRR (`Exp 3D` & `Exp 5`):** ROME is rank-1; MEMIT and AlphaEdit apply full-rank dense matrix updates $\Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$. We derive exact Reduced-Rank Ridge Regression ($\Delta W_r = M_r C^{-1/2}$) and functionally weighted RRR ($D' = S D$) to compress the analytical update into a rank-$r$ LoRA adapter.

---

## 4. Continual Learning Baselines Audit: O-LoRA, InfLoRA, and SLoRA-Pre

### 4.1 Verification of Published Papers
- **O-LoRA — Wang et al. (*Findings of EMNLP 2023*, pp. 10658–10671; [Paper](https://aclanthology.org/2023.findings-emnlp.715.pdf), [GitHub](https://github.com/cmnfriend/O-LoRA)):**
  - Freezes prior task LoRA adapters $\{A_i, B_i\}_{i < t}$ and trains a new adapter $\{A_t, B_t\}$ with orthogonality loss $\mathcal{L}_{\text{orth}} = \lambda_1 \sum_{i=1}^{t-1} \|A_i A_t^\top\|_F^2$ (in PEFT notation where $A_t \in \mathbb{R}^{r \times d_{\text{in}}}$).
  - **Inference Rule (Eq. 9):** Accumulates all task updates directly into the weights without scaling down by task count:
    $$W_{\text{final}} = W_{\text{init}} + \sum_{i=1}^T \frac{\alpha}{r} B_i A_i$$
- **InfLoRA — Liang & Li (*CVPR 2024*, pp. 23638–23647; [Paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Liang_InfLoRA_Interference-Free_Low-Rank_Adaptation_for_Continual_Learning_CVPR_2024_paper.pdf)):**
  - Before training task $t$, collects new-task input activations $H_t$, projects them orthogonal to the DualGPM gradient subspace $M_t$ of old tasks ($\hat{H}_t = H_t - M_t M_t^\top H_t$), sets the LoRA down-projection matrix $B_t \in \mathbb{R}^{r \times d_{\text{in}}}$ to the top-$r$ right singular vectors of $\hat{H}_t^\top$, **freezes $B_t$**, and trains **only** the up-projection matrix $A_t \in \mathbb{R}^{d_{\text{out}} \times r}$ before folding $A_t B_t$ into $W_t$.
  - **Comparison to our `Rep-Align + Null-Space SVD`:** Our `_collect_lora_a_subspaces` + `_project_lora_a_gradients` in `run_benchmarks.py` (lines 418–485) is a **post-step gradient projection** (GPM; Saha et al., *ICLR 2021*) applied to `lora_A.weight.grad` on a single shared adapter, whereas InfLoRA pre-designs and freezes the projection matrix $B_t$ per task and folds $A_t B_t$ into the base weights. Note also that our `Rep-Align + Null-Space SVD` includes **exemplar replay** (2–4 examples per prior task, lines 1252–1273 of `run_benchmarks.py`) plus control replay, whereas O-LoRA, InfLoRA, and SLoRA-Pre are **strictly rehearsal-free (0 exemplars)**.
- **SLoRA / SLoRA-Pre — Yang, Liao, Wang, & Wang (*ACL 2026*, Volume 1: Long Papers, pp. 5437–5454; [Paper](https://aclanthology.org/2026.acl-long.247.pdf), [GitHub](https://github.com/alina1031/SLoRA)):**
  - **Algorithm 1 (`SLoRA-Pre`):**
    1. Precompute SVD of frozen base weights: $\theta_0^m = U_0^m \Sigma_0^m (V_0^m)^\top$.
    2. Train task $k$ LoRA update $\Delta \theta_k^m$ on top of $\theta_{k-1}^m$, then compute its SVD ordered by singular values: $\Delta \theta_k^m = U^m \Sigma^m (V^m)^\top$.
    3. For each candidate rank $c \in \mathcal{C}$, compute the **unnormalized** Grassmannian Frobenius overlap between the top-$c$ left singular vectors of $\theta_0^m$ and the top-$c$ left singular vectors of $\Delta \theta_k^m$:
       $$\phi_c^m = \big\| (U_{0,c}^m)^\top U_c^m \big\|_F^2$$
    4. Select $c^* = \arg\max_{c \in \mathcal{C}} \phi_c^m$, reconstruct $\widetilde{\Delta \theta}_k^m = U_{c^*}^m \Sigma_{c^*}^m (V_{c^*}^m)^\top$, and fold into the base weights: $\theta_k^m = \theta_{k-1}^m + \widetilde{\Delta \theta}_k^m$.
  - **Hyperparameters in Yang et al. (2026):** LoRA rank $r = 64$, $\alpha = 128$, applied to all 7 modules (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `up_proj`, `gate_proj`, `down_proj`). On `TRACE-8` with `Qwen2.5-32B`, Yang et al. report `SLoRA-Pre` achieves **`68.61`** average score (vs. `56.51` Seq-LoRA).

### 4.2 Code Audit of `continual-learning/benchmarks/run_benchmarks.py`

Our inspection of `run_benchmarks.py` revealed **three significant fairness and fidelity bugs** that crippled `O-LoRA` and `SLoRA-Pre` in our Table 4A/4B benchmark comparisons (`11-25-project-update.md`):

1. **Bug 1 — Unauthorised $1/\sqrt{T}$ Inference Scaling in `O-LoRA` (`run_benchmarks.py` L710–712 & L754):**
   ```python
   elif method == "o_lora":
       active_list = [f"task_{i + 1}" for i in range(len(observed_tasks))]
       scale_w = [1.0 / math.sqrt(len(active_list)) for _ in active_list]
       _activate_adapters(peft_model, active_list, weights=scale_w, base_r=NEUROGENESIS_R)
   ```
   - **Why this is wrong:** During training of task $t$, `_activate_adapters(peft_model, adapter_name)` activates **only** `task_t` with weight `1.0` (so `task_t` is not even trained on top of $\sum_{i < t} B_i A_i$, violating O-LoRA's progressive composition!). Then at inference time after $T=8$ tasks (`TRACE-8`), all 8 adapters are turned on simultaneously but **multiplied by $1/\sqrt{8} \approx 0.3536$**. Because each task's LoRA was trained to produce the right logit shift at scale $1.0$ in an orthogonal subspace, shrinking its scale to $0.35\times$ severely under-steers the model. Furthermore, `O-LoRA` was given $r=4$ (`NEUROGENESIS_R`) while `Null-Space` and `SLoRA-Pre` received $r=16$ (`FIXED_LORA_R`).

2. **Bug 2 — Inverted Rank Selection & Singular-Vector Reordering in `SLoRA-Pre` (`run_benchmarks.py` L529–551):**
   ```python
   # Rank singular directions of delta_W by their alignment with the base principal subspace U_0
   dir_scores = torch.matmul(u0.T, u_mat).pow(2).sum(dim=0)  # [r]
   sorted_idx = torch.argsort(dir_scores, descending=True)
   ...
   for c in candidate_ranks: # (4, 6, 8, 10, 12)
       u0_c = u0[:, :c]
       u_c = u_mat[:, sorted_idx[:c]]
       # Normalized Grassmannian overlap phi_c = ||(U_{0,c})^T U_c||_F^2 / c
       overlap = torch.matmul(u0_c.T, u_c).pow(2).sum().item() / float(c)
   ```
   - **Why this is wrong:**
     1. In SLoRA (Yang et al., ACL 2026, Eq. 3–5), $U_c$ consists of the **top-$c$ left singular vectors of $\Delta \theta_k$ ordered by singular value $\Sigma_k$**, NOT re-sorted by `dir_scores` (which can pick tiny singular values with high accidental alignment while discarding the dominant singular value $\sigma_1$!).
     2. In SLoRA Eq. 3, $\phi_c = \|U_{0,c}^\top U_c\|_F^2$ is **not divided by $c$**. Because `sorted_idx` sorts `u_mat` in descending order of alignment with `u0`, dividing by $c$ makes the average alignment monotonically *decrease* for larger $c$ almost every time, forcing `best_c` to almost always pick the minimum candidate rank $c^* = 4$ (discarding $75\%$ of the rank-16 update!).
     3. SLoRA-Pre in `run_benchmarks.py` only adapts attention projections (`q, k, v, o`) at $r=16$, whereas Yang et al. (2026) show in Figure 6(a) that `q_proj` and `v_proj` have the lowest signal retention while `down_proj` has $97\%$ retention at $r=64$.

3. **Bug 3 — Asymmetric Supervision and Replay Between Our Methods and Baselines:**
   - In `run_benchmarks.py` (lines 1208–1273), our `seq_rep_align_nullspace` method receives:
     - Privileged Hindsight Teacher hidden-state targets (`teach_targets` computed with `anchor` + 2-shot ICL + `Privileged Reference Target: <expert_reply>`),
     - General control hidden-state replay (`cached_ctrl` at every step, lines 1239–1250), and
     - Episodic exemplar replay of past tasks (`past_task_exemplars`, 2–4 examples per prior task replayed at every step, lines 1252–1273).
   - Meanwhile, `seq_sft_full`, `o_lora`, and `slora_pre` receive **only** bare `(question, expert_reply)` cross-entropy loss with **zero** task instructions (`anchor`), **zero** teacher distillation, **zero** control replay, and **zero** past-task exemplars. Thus, the benchmark table conflates the benefit of mid-layer subspace projection with the benefit of hindsight teacher distillation + exemplar replay.

---

## 5. Differentiable Closed-Form Meta-Learning (R2-D2, MetaOptNet, OML, ANML vs. Exp 6 & 7)

### 5.1 Verification of Published Literature
- **R2-D2 (Ridge Regression Differentiable Discriminator) — Bertinetto, Henriques, Torr, & Vedaldi (*ICLR 2019*, arXiv:1805.08136; [Paper](https://arxiv.org/abs/1805.08136), [GitHub](https://github.com/bertinetto/r2d2)):**
  - **Equations (Eq. 3–5):** Meta-learns a feature extractor $\phi_\omega(x) \in \mathbb{R}^e$ by differentiating the query loss on held-out episode examples through the exact closed-form ridge regression solver:
    $$W = (X^\top X + \lambda I_e)^{-1} X^\top Y = X^\top (X X^\top + \lambda I_n)^{-1} Y \quad \text{(Woodbury identity)}$$
  - **What Bertinetto et al. (2019) Already Proved:**
    1. Standard autograd/linear system solvers can backpropagate outer-loop meta-gradients through primal or dual (Woodbury) ridge regression $(X X^\top + \lambda I)^{-1}$ to train an upstream representation network $\phi_\omega$ end-to-end.
    2. Differentiating through second-order ridge regression consistently outperforms metric/outer-product base learners (Prototypical Networks, Snell et al. 2017, where $W_{\text{proto}} \propto X^\top Y$ without $(X X^\top + \lambda I)^{-1}$) and iterative SGD base learners (MAML, Finn et al. 2017), especially on multi-shot episodes (e.g., 5-shot miniImageNet and CIFAR-FS) where feature correlations must be inverted.
- **MetaOptNet — Lee, Maji, Ravichandran, & Soatto (*CVPR 2019*, arXiv:1904.03758):**
  - Generalizes R2-D2 to convex QP base learners (multi-class SVMs) via implicit differentiation of the KKT conditions.
- **OML (Online-Aware Meta-Learning) — Javed & White (*NeurIPS 2019*, arXiv:1905.12588) & ANML — Beaulieu et al. (*ECAI 2020*, arXiv:2002.09571):**
  - Meta-learn a fixed representation network $\phi_\theta(x)$ (or neuromodulatory gating network in ANML) such that inner-loop online SGD updates on a linear/MLP prediction head $g_W$ learn new tasks while minimizing interference on a remembered/protected query set $\mathcal{L}_{\text{CLP}}$.
  - **Key Finding:** OML and ANML proved that optimizing an outer continual-learning objective (new-task query accuracy + old-task/protected retention) causes emergent **sparse, quasi-orthogonal representations** that resist catastrophic forgetting at test time—even without explicit orthogonality losses.

### 5.2 Audit of Our Experiments 6 & 7 Against R2-D2, OML, and IP-TTCD
- **What Is Already Established Prior Art (Must Not Be Claimed as Novel):**
  1. **Differentiating through primal/dual ridge regression $(X X^\top + \lambda I)^{-1}$ to learn representations:** This is literally **R2-D2 (Bertinetto et al., ICLR 2019)**. Our `differentiable_ridge_solve` in `exp6_meta_plasticity.py` (lines 47–61, switching between $(X^\top X + \lambda I)^{-1}$ and $(X X^\top + \lambda I)^{-1}$ when $M < d_{\text{in}}$) is the exact primal/Woodbury solver of R2-D2 Eq. 4–5.
  2. **Adding a protected-domain retention term $\mathcal{L}_{\text{preserve}}$ to the outer meta-objective so inner-loop updates do not cause interference:** This is the core contribution of **OML (Javed & White, NeurIPS 2019)** (combined with R2-D2's closed-form inner solver instead of OML's inner SGD steps).
  3. **Meta-learning a transformer's internal `mlp.down_proj` fast-weight update using Teacher-Student context distillation residuals $D = h_{\text{teach}} - h_{\text{stud}}$:** As found in Section 2 above, **IP-TTCD (Wang et al., Aug 2026)** already formulated and trained this exact teacher-student self-distillation loop for outer-product updates on `mlp.down_proj`.
- **What Remains Genuinely Novel in Experiments 6 & 7:**
  1. **Synthesizing R2-D2 + OML + IP-TTCD into Covariance-Corrected Context-Distillation Meta-Plasticity:** Replacing IP-TTCD's outer-product rule ($\Delta W \propto D X^\top$) with anchored ridge regression ($\Delta W = D X^\top (X X^\top + \alpha X_g X_g^\top + \lambda I)^{-1}$) inside an intermediate transformer MLP layer (`down_proj`), where both the student write keys $X(\theta)$ and the teacher-student target shifts $D(\theta) = h_{\text{teach}}(\theta) - h_{\text{stud}}(\theta)$ are co-adapted by the outer meta-gradient.
  2. **Mechanistic Geometry Discovery in `Exp 7` (Outer-Product vs. Ridge Meta-Training):** `Exp 7` provides a clean, controlled 3-seed $2\times 2$ comparison showing *why* differentiating through ridge regression beats differentiating through outer-product learning (Condition D vs. Condition C) even after meta-training:
     - Both Meta-Outer (`Condition C`) and Meta-Ridge (`Condition D`) learn to suppress the shared cross-domain common mode (`top1_common_mode_energy_pct` drops from $88.2\%$ to $\sim 21\%$, and `between_domain_abs_cosine` drops to $\sim 0.14$).
     - However, when within-domain features are correlated ($\rho = 0.70$), Meta-Outer (`Condition C`) plateaued at $77.8\%$ single-rule recovery ($63.7\%$ held-out family) and suffered $+17.4\%$ forgetting in 5-rule sequential learning (`Final P = 64.9%`).
     - Meta-Ridge (`Condition D`) achieved **$87.1\%$** single-rule recovery (**$82.3\%$** held-out family) and **`84.2%` Final 5-Rule Sequential Recovery** (with only $+2.6\%$ forgetting), because the $(X X^\top + \lambda I)^{-1}$ solver compensates for within-domain feature collinearity and cross-task overlap without forcing the representation to sacrifice expressivity.
  - **Audit Caveat on `Exp 7` (from `11-26-overnight-spec.md` L117):** In `exp7_outer_vs_ridge_meta.py` (lines 52–53), `outer_product_update` receives zero-target anchor columns $X_{\text{anc}}$ where $D_{\text{anc}} = 0$. Because $D_{\text{anc}} X_{\text{anc}}^\top = 0$, the outer-product rule is mathematically blind to the test-time anchor inputs $X_{\text{anc}}$, whereas `ridge_regression_update` includes $X_{\text{anc}} X_{\text{anc}}^\top$ in its inverted covariance matrix! As noted in `11-26-overnight-spec.md`, `Exp 8` / `Exp 11` must evaluate ridge *with and without* anchors to isolate covariance inversion from anchor access.

---

## 6. Modular Adapter Routing & Sleep Consolidation vs. Arrow, MoLE, LoraHub, Phatgoose, Task Arithmetic, TIES, and KnOTS

### 6.1 Verification of Published Literature
- **Arrow & Phatgoose — Ostapenko et al. (*ICML 2024 / COLM 2024*, arXiv:2402.13116, "Towards Modular LLMs by Building and Reusing a Library of LoRAs") &Colin Raffel's Phatgoose (*ICLR 2024*, arXiv:2402.05859):**
  - **Arrow Routing:** Computes the SVD of each LoRA expert's weight matrix $U_t S_t V_t^\top = B_t A_t$ at each layer $\ell$, takes the top right singular vector $v_t = V_t[:, 0]$ (which maximizes $\|B_t A_t x\|_2$ in parameter space) as the expert prototype, and routes each token $x$ to the top-$k$ experts maximizing $|v_t^\top x|$.
  - **Phatgoose:** Learns a per-adapter sigmoid gate vector $v_t$ trained during adapter training and routes tokens per layer.
- **LoraHub (Huang et al., *COLM 2024*, arXiv:2307.13269) & MoLE (Wu et al., *ICLR 2024*, arXiv:2404.13628):**
  - **LoraHub:** Uses gradient-free black-box optimization (CMA-ES) on a few labeled examples of a new task to find static scalar weights $\sum w_i B_i A_i$. Requires labeled validation examples for every new task.
  - **MoLE:** Trains a parameterized linear gating network per layer using gradient descent (which suffers catastrophic forgetting if experts are added sequentially without joint training).
- **L2P (Wang et al., *CVPR 2022*), DualPrompt (Wang et al., *ECCV 2022*), & S-Prompts (Wang et al., *NeurIPS 2022*):**
  - Use a frozen pretrained backbone (` CLS ` token embedding) to compute cosine similarity to task keys/prototypes ($K$-means centroids in S-Prompts) for selecting task-specific prompts/adapters without training a router.
- **Adapter Merging & Compression (Task Arithmetic, TIES, DARE, KnOTS):**
  - **Task Arithmetic — Ilharco et al. (*ICLR 2023*, arXiv:2212.04089):** Linearly adds weight deltas $\Delta W = \sum \lambda_t \Delta W_t$.
  - **TIES-Merging — Yadav et al. (*NeurIPS 2023*, arXiv:2306.01708):** Trims low-magnitude parameters, elects a consensus sign per coordinate, and averages aligned parameters.
  - **KnOTS (Knowledge Orientation Through SVD) — Stoica et al. (*ICLR 2025*, arXiv:2410.19735):** Concatenates $m$ LoRA weight updates horizontally $[\Delta W_1, \dots, \Delta W_m] \in \mathbb{R}^{d_{\text{out}} \times (m \cdot d_{\text{in}})}$, computes a joint SVD to align their left singular subspace $U$, and merges their right singular representations $V_i^\top$ (via TIES or averaging) in the shared basis.

### 6.2 Direct Comparison to Our Neurogenesis & Sleep Consolidation
1. **Our "Zero-Parameter Mid-Layer Prototype-Routed Neurogenesis" vs. Arrow & S-Prompts:**
   - Unlike **Arrow** (Ostapenko et al., 2024), which extracts prototypes from the *weight SVD* ($V_t[:, 0]$ of $B_t A_t$) and routes per-layer/per-token, our router records **empirical activation centroids** from the frozen base model at a single middle layer (`L20` on 36L, `L26` on 64L), centered by the global benchmark mean and combined with a **Mid-Layer Domain Gate** (`domain_arrow = normalize(center_last - ctrl_mean)`).
   - Conceptually, using frozen backbone activation centroids + cosine similarity to route to isolated PEFT branches is an adaptation of **S-Prompts (Wang et al., NeurIPS 2022)** and **SimpleCIL / RanPAC (McDonnell et al., NeurIPS 2023)** to decoder-only LLMs.
   - **What is genuinely distinct in our routing analysis:**
     1. **All-Layer Routing Separability Scan (`4B -> 32B`):** Discovering that frozen LLM task separability is non-monotonic and peaks sharply at ~40–55% depth (`L20` on 36L, `L26` on 64L with a secondary peak at `L45`), reaching $99.4\%\text{–}100\%$ routing accuracy where input embeddings (`L0`) and final layers (`L30–35` / `L60–63`) fail ($65\%\text{–}70\%$).
     2. **Mid-Layer Out-of-Distribution Domain Gate:** Projecting onto the control-to-domain axis so unrelated general prompts bypass all adapters (`0.0000` KL drift).
2. **Our "Thin-SVD Sleep Consolidation" (`_svd_warmstart_cluster_adapter` + Replay) vs. KnOTS & SVD Merging:**
   - Inspecting `_svd_warmstart_cluster_adapter` in `run_benchmarks.py` (lines 1445–1474):
     ```python
     b_cat = torch.cat([module.lora_B[m].weight.detach().float() * scale for m in valid_members], dim=1)
     a_cat = torch.cat([module.lora_A[m].weight.detach().float() for m in valid_members], dim=0)
     qb, rb = torch.linalg.qr(b_cat)
     qa, ra = torch.linalg.qr(a_cat.T)
     core = torch.matmul(rb, ra.T)
     u_hat, s_vals, vh_hat = torch.linalg.svd(core, full_matrices=False)
     ```
   - Notice what `b_cat @ a_cat` computes mathematically:
     $$B_{\text{cat}} A_{\text{cat}} = \begin{bmatrix} s B_1 & \cdots & s B_m \end{bmatrix} \begin{bmatrix} A_1 \\ \vdots \\ A_m \end{bmatrix} = \sum_{i=1}^m s B_i A_i = \sum_{i=1}^m \Delta W_i$$
   - Thus, `_svd_warmstart_cluster_adapter` is computing the **exact truncated rank-$k$ SVD of the sum of the member LoRA updates** ($\text{SVD}_k(\sum_{i \in \text{cluster}} \Delta W_i)$) using the standard fast QR-SVD trick for sums of low-rank matrices (identical to HuggingFace PEFT's `add_weighted_adapter(..., combination_type="svd")`), **followed by 5 epochs of interleaved episodic replay** (`12` saved examples/task) with hybrid representation-alignment + token loss.
   - **Skeptical Assessment:** Calling this "Thin-SVD Sleep Consolidation" is biologically evocative, but mathematically it is:
     1. **Agglomerative cosine clustering** of task centroids at `L20`/`L26` with threshold $\tau = 0.25$,
     2. **Standard `PEFT` SVD adapter merging** ($\text{SVD}_r(\sum \Delta W_i)$) as an initialization, and
     3. **5 epochs of multi-task replay fine-tuning** on $12$ stored examples per task ($20\%$ of the entire training set!).
   - As `11-26-overnight-spec.md` (lines 315–327) rightly demands, without ablating SVD warm-start alone (0 replay epochs) against replay alone (from average/random init), we cannot claim the accuracy gain (`51.11 -> 53.19`) comes from SVD geometry rather than simply training for 5 extra epochs on multi-task replay buffers.

---

## 7. Claim-by-Claim Novelty & Baseline Audit Matrix

| # | Project Claim / Mechanism | Closest Prior Art | Mathematical / Algorithmic Equivalence | Novelty Verdict | Action Required in Validation Campaign |
| :- | :--- | :--- | :--- | :--- | :--- |
| **C1** | **Closed-form analytical compilation of ICL activation shifts into weights** ($\Delta W = D X^\top (X X^\top + \lambda I)^{-1}$, `Exp 3`) | **ICC** (Merzin et al., *Findings of EMNLP 2026*); **MEMIT** (Meng et al., *ICLR 2023*) | `module_delta` solve is identical to dense single-layer ICC; `residual_delta` solve is identical to MEMIT Eq. 14 using forward-pass ICL teacher residuals instead of GD-optimized fact vectors. | **Partially Prior Art / Incremental Extension.** Applying closed-form ridge to compile ICL into weights is already published in ICC (2026). Our genuine findings are: (1) `residual_delta` on `mlp.down_proj` beats `module_delta` by $+28\%$ on AG News, and (2) multi-token answer-trajectory capture (`q10_a8` / `all_question_and_answer`) is required for open-ended reasoning (`Cryo`). | Implement and run faithful **ICC** (Merzin et al., 2026) in `Exp 8`; position our method as trajectory-level residual consolidation on `down_proj` vs. ICC's last-token `o_proj` compilation. |
| **C2** | **Analytical consolidation with general-knowledge & prior-task covariance anchors** ($\alpha X_g X_g^\top + \beta X_p X_p^\top$) and **Exact Null-Space Ridge** ($\Delta W Q_p = 0$, `Exp 4`) | **MEMIT** (Meng et al., *ICLR 2023*) & **AlphaEdit** (Fang et al., *ICLR 2025*) | 100% mathematically identical to MEMIT Eq. 14 ($C_0 = \lambda \mathbb{E}[kk^\top]$) and AlphaEdit Eq. 11–14 ($\Delta W = R K_1^\top P (K_p K_p^\top P + K_1 K_1^\top P + I)^{-1}$). | **Prior Art Equation, Novel Application Regime.** The linear algebra is identical to MEMIT/AlphaEdit; what is new is applying it to sequential task/rule distillation from an ICL teacher rather than factual triple editing, and diagnosing the associative-memory retrieval kernel $k(z) = (X^\top X + \lambda I)^{-1} X^\top z$. | Cite MEMIT and AlphaEdit explicitly as the exact mathematical foundation of `solve_ridge_primal` and `solve_nullspace_constrained_ridge`. Do not claim the ridge + null-space formula itself as a new mathematical invention. |
| **C3** | **Functionally Weighted Analytical Consolidation (`Exp 5`):** Whitening target shifts by downstream VJP sensitivity $S = (H_{\text{logit}/\text{KL}} + \epsilon I)^{1/2}$ before Reduced-Rank Ridge Regression | Standard RRR (Izenman, 1975); Fisher-weighted model merging (Matena & Raffel, 2022) | Standard RRR truncates SVD in Euclidean residual space $\mathbb{R}^{d_{\text{out}}}$, losing low-magnitude directions that have high downstream logit/KL Jacobian sensitivity. Transforming $D' = S D$ and projecting in functional space recovers $80\%$ accuracy at rank 8 (matching unconstrained rank 264). | **Plausibly Original Contribution.** Combining downstream VJP Fisher/Jacobian sensitivity $H_{\text{KL}} = \frac{1}{N}\sum J_i^\top F_i J_i$ with closed-form Reduced-Rank Ridge Consolidation of teacher-student shifts is not present in ICC, MEMIT, AlphaEdit, or TTCD. | Replicate across multiple tasks and seeds in `Exp 8` (`AG News`, `NumGLUE`, `Cryo`) and report total compute including the VJP backward passes (`240` passes for $N=30, C=8$). |
| **C4** | **Hybrid Mid-Layer Representation Alignment (`L0–24`) + Frozen Upper Bridge (`L25–35`) + $3\times$ Question-Tail Weighting** | **TTCD** (Wang et al., *arXiv:2608.01672*, 2026); **RepE / LAT** (Zou et al., 2023); **Context Distillation** (Snell et al., 2022) | Combine mid-layer hidden-state MSE + shift cosine to prompted Teacher with frozen-readout token loss and $3\times$ question-tail weighting. | **Plausibly Original Recipe Synthesis, Conflated in Current Benchmarks.** The specific split-building recipe (training `L0–cutoff` to match Teacher mid-layer states while keeping `cutoff+1..top` frozen) is well-motivated, but current `TRACE-8`/`CL-5` gains over SFT/O-LoRA/SLoRA-Pre are confounded by **hindsight ground-truth leakage into the Teacher prompt** (`Privileged Reference Target: <reply>`) and **exemplar replay**. | In `Exp 8` and `Exp 10`, strictly separate non-hindsight Teacher distillation from hindsight grounding, and evaluate shared-weight methods under matched exemplar/replay budgets. |
| **C5** | **SOTA Continual Learning Superiority over `O-LoRA` (EMNLP 2023) and `SLoRA-Pre` (ACL 2026) on `TRACE-8` and `CL-5`** | **O-LoRA** (Wang et al., 2023); **SLoRA-Pre** (Yang et al., 2026); **InfLoRA** (Liang & Li, 2024) | `run_benchmarks.py` scaled O-LoRA adapters by $1/\sqrt{T}$ at test time and divided SLoRA-Pre's Grassmannian overlap by $c$ after sorting singular vectors by alignment instead of singular value. | **Compromised Baseline Comparison.** Both `O-LoRA` and `SLoRA-Pre` were crippled by implementation bugs and deprived of the task anchors/exemplars given to our methods. | Fix `_activate_adapters` for `O-LoRA` (weight `1.0`, accumulated across tasks) and fix `_denoise_and_fold_slora_pre` for `SLoRA-Pre` (top-$c$ by singular value, unnormalized $\|U_{0,c}^\top U_c\|_F^2$) before claiming superiority. |
| **C6** | **Zero-Parameter Mid-Layer Prototype-Routed Neurogenesis & Shared vs. Routed Readout Calibration Law** | **S-Prompts** (Wang et al., *NeurIPS 2022*); **Arrow** (Ostapenko et al., *ICML 2024*); **SimpleCIL** (2023) | Centroid cosine routing on frozen backbone features is known (S-Prompts); however, localizing the routing peak to middle layers (`L20`/`L26`), adding the control-midpoint Domain Gate (`0.0000` KL), and proving the **Shared vs. Routed Readout Calibration Law** (unlocking `L34–35`/`L62–63` hurts shared adapters `-4.56` pts but boosts routed adapters `+2.65` pts) are specific to our architecture. | **Plausibly Original Architectural & Empirical Contribution.** Note that parameter isolation (`O(T)` branches) naturally gets `0.00` forgetting whenever routing is $100\%$ accurate; the genuine insight is the mid-layer separability peak (`L20`/`L26`), domain gating, and the readout calibration interaction. | Test whether prototype routing still holds at 25–100 lessons (`Exp 10`) where centroid crowding occurs, and compare against matched-capacity modular baselines. |
| **C7** | **Smart-Cutoff Thin-SVD Sleep Consolidation** (`_svd_warmstart_cluster_adapter` + interleaved replay) | **HuggingFace PEFT `svd` merge**; **KnOTS** (Stoica et al., *ICLR 2025*); **TIES** (Yadav et al., 2023) | `_svd_warmstart_cluster_adapter` is algebraically $\text{SVD}_r(\sum_{i \in C} \Delta W_i)$, followed by 5 epochs of replay fine-tuning on 12 saved examples/task. | **Incremental / Conflated with Replay.** The SVD step is standard low-rank sum truncation; the accuracy gain (`51.11 -> 53.19`) is confounded by 5 epochs of multi-task replay on $20\%$ of the training data. | Run the sleep ablations required by `Exp 10`: SVD merge with **0 replay epochs** vs. simple averaging + replay vs. Task Arithmetic + replay. |
| **C8** | **Meta-Learning Representations for Analytical Consolidation (`Exp 6` & `Exp 7`)** | **R2-D2** (Bertinetto et al., *ICLR 2019*); **OML** (Javed & White, *NeurIPS 2019*); **IP-TTCD** (Wang et al., *arXiv:2608.01672*, 2026) | Differentiating through $(X X^\top + \lambda I)^{-1}$ is R2-D2 (2019); outer preservation loss is OML (2019); outer-product context-distillation fast weights on `down_proj` is IP-TTCD (2026). | **Novel Synthesis & Geometric Discovery (`Exp 7`).** Combining R2-D2's covariance-corrected ridge solver with IP-TTCD's in-place teacher-student context distillation on middle-layer transformer MLPs, and proving that ridge meta-learning induces within-domain isotropy and sequential multi-rule retention where outer-product meta-learning fails. | In `Exp 7`/`Exp 8`/`Exp 11`, add the **no-anchor ridge vs. outer-product control** (so ridge does not win merely by seeing $X_{\text{anc}}$ where $D_{\text{anc}} = 0$) and validate on a pretrained 0.5B–1B LLM (`Exp 11`). |
