# Analytical Continual Learning: Representation Alignment, Closed-Form Weight Updates, and Meta-Plasticity

This repository contains the codebase, mathematical solvers, experimental harnesses, locked JSON artifacts, and technical reports for our research program on **sample-efficient continual learning in language models**:

1. **Mid-Layer Representation Alignment & Prototype-Routed Continual Learning (`src/`)** — Teaching open-weights transformers (`Qwen3-4B → 8B → 14B → 32B` and `SmolLM2-1.7B`) new domain rules and tasks by aligning unprompted Student middle-layer activations to a prompted Teacher, paired with either shared-weight **Null-Space SVD projection** or modular **Mid-Layer Prototype-Routed Neurogenesis**.
2. **Closed-Form Analytical Weight Updates (`src/solvers/` & `experiments/exp1..exp5, exp8..exp10`)** — Replacing iterative gradient descent at localized mid-layer modules (`mlp.down_proj`, `self_attn.o_proj`) with closed-form **Anchored Ridge Regression**, **Reduced-Rank Ridge (RRR)**, **Functionally Weighted Sensitivity ($H_{\text{KL}}$)**, and **Woodbury / Sufficient-Statistics ($C_T, B_T$) Sequential Updates**.
3. **Meta-Learning for Analytical Plasticity & Subspace Interpretability (`experiments/exp6, exp7, exp11, exp13a`)** — Training transformer backbones through differentiable closed-form inner-loop ridge solvers so that mid-layer representations $(X, D)$ become natively plastic under 1-step linear algebra, followed by mechanistic interpretability diagnostics (**Experiment 13A**) comparing representation geometry, concept decodability, and causal subspace interventions (`DAS`).

---

## Repository Structure

```text
checkpointed-learning/
├── README.md                          # Overview, key findings, & reproduction guide
├── pyproject.toml                     # Python dependencies & project metadata
├── src/                               # Shared core modules, solvers, & continual-learning suites
│   ├── core/
│   │   ├── config.py                  # Depth-aware layer specs (36L, 40L, 64L) & model helpers
│   │   ├── runtime.py                 # Model/tokenizer loading, seeding, device/dtype selection
│   │   └── loreft.py                  # Low-Rank Representation Fine-Tuning (LoReFT) wrapper
│   ├── solvers/
│   │   ├── math_solvers.py            # Rank-1, pseudoinverse, primal/dual ridge, Woodbury, & RRR solvers
│   │   └── verify_math.py             # 7-test exactness & optimality verification suite (float64)
│   ├── benchmarks/                    # Discrete-stage SOTA benchmarks (TRACE-8 & O-LoRA CL-5)
│   │   ├── config.py                  # Task specs, anchors, & layer defaults
│   │   ├── metrics.py                 # Task evaluation metrics (accuracy, ROUGE-L, exact match)
│   │   ├── build_benchmarks.py        # Dataset builder
│   │   ├── run_benchmarks.py          # SFT, O-LoRA, SLoRA-Pre, Null-Space, Neurogenesis, & CLS Sleep
│   │   ├── modal_benchmark.py         # Parallel Modal GPU orchestrator (4B -> 32B)
│   │   ├── data/                      # cl_5task & trace_8task datasets
│   │   └── results/                   # Multi-scale benchmark outputs (Qwen3-4B, 8B, 14B, 32B)
│   ├── cl_bench/                      # Online stateful drift benchmark (UC Berkeley CL-Bench)
│   │   ├── run_cl_bench.py            # Online adaptation, DP-Means Neurogenesis, & CLS Notepad
│   │   ├── modal_cl_bench.py          # Parallel Modal GPU orchestrator
│   │   └── results/                   # Online continual learning telemetry across scales
│   ├── domains/
│   │   └── cryo/                      # Organ cryopreservation physics testbed (5 orthogonal principles)
│   └── studio/                        # Interactive Teach & Consolidate Studio (Modal A100 + Web UI)
├── experiments/                       # Experiments 1–13A: Analytical Updates, Meta-Plasticity, & Validation
│   ├── exp1_causal_sufficiency.py     # Exp 1: Causal sufficiency of Teacher hidden-state patching
│   ├── exp2_local_linearity.py        # Exp 2: Local Jacobian linearity across layers
│   ├── exp3_analytical_consolidation.py # Exp 3: Closed-form ridge & reduced-rank consolidation on Qwen3-4B
│   ├── exp4_sequential_continual.py   # Exp 4: Woodbury sequential updates & anchor diversity
│   ├── exp5_functional_sensitivity.py # Exp 5: VJP downstream KL Fisher sensitivity weighting (H_KL)
│   ├── exp6_meta_plasticity.py        # Exp 6: Differentiable ridge meta-learning in MiniRuleTransformer
│   ├── exp7_outer_vs_ridge_meta.py    # Exp 7: Hebbian outer-product vs. Ridge meta-plasticity
│   ├── audit_exp7_confounders.py      # 6x6 factorial confounder isolation (anchor PC1 vs. covariance)
│   ├── exp7_strict_fix.py             # Strict domain holdout & non-linear rule family generalization
│   ├── exp8_efficiency_frontier.py    # Exp 8: Sample & compute efficiency frontier (Qwen3-4B & SmolLM2-1.7B)
│   ├── exp9_novel_benchmark.py        # Exp 9: Counterfactual twin novel-knowledge generator
│   ├── exp9_novel_knowledge.py        # Exp 9: Novel math/physics/symbolic rule acquisition
│   ├── exp10_continual_100.py         # Exp 10: 100-lesson continual learning & sufficient statistics (C_T, B_T)
│   ├── exp11_llm_meta_plasticity.py   # Exp 11: Meta-learning for analytical plasticity in Qwen2.5-0.5B
│   ├── exp12_external_validity.py     # Exp 12: Audited CL-5/TRACE-4 baselines & weight-vs.-context crossover
│   ├── exp13a_interpretability.py     # Exp 13A: Mechanistic interpretability & DAS causal interventions
│   ├── test_subspace_diagnostics.py   # 9-test deterministic mathematical & basis-invariance test suite
│   ├── sevb_e1_harness.py             # Sanitized SkillEvolBench 6-way continual skill evolution harness
│   ├── generate_figures.py            # Generates Figures 1–8 from locked JSON results
│   ├── generate_exp13a_figures.py     # Generates Figures 9–12 from Exp 13A JSON results
│   ├── build_validation_pdf.py        # Compiles Analytical_Continual_Learning_Validation_Campaign.pdf
│   ├── build_exp13a_pdf.py            # Compiles Experiment_13A_Plasticity_vs_Interpretability.pdf
│   ├── modal/                         # Modal A100-80GB orchestrators for Experiments 1–13A
│   ├── checkpoints/                   # Deterministic Exp 7 model checkpoints (Seeds 42, 137, 2026)
│   └── results/                       # Locked JSON experimental outputs for Experiments 1–13A
├── figures/                           # Publication figures (fig1..fig12.png & scaling SVG plots)
└── reports/                           # Technical reports, experiment writeups, audits, & compiled PDFs
    ├── Analytical_Continual_Learning_Validation_Campaign.pdf
    ├── Experiment_13A_Plasticity_vs_Interpretability.pdf
    ├── validation_campaign_report.md  # Full summary of Experiments 1–12 & Phase 0 audits
    ├── exp13a_report.md               # Mechanistic interpretability report (Experiment 13A)
    ├── exp8_report.md                 # Learning efficiency frontier report
    ├── exp9_report.md                 # Counterfactual novel-knowledge acquisition report
    ├── exp10_report.md                # 100-lesson continual learning & sleep consolidation report
    ├── exp11_exp12_report.md          # Pretrained LLM meta-plasticity & external validity report
    ├── phase0_code_audit.md           # Implementation & methodological audit
    ├── phase0_literature_audit.md     # Prior-art & mathematical equivalence audit
    ├── skillevolbench_audit_and_6way_report.md # Multi-turn coding agent skill evolution report
    ├── rep_alignment_overview.md      # Overview of mid-layer representation teaching & CLS
    ├── scaling_report.md              # Multi-scale geometry scan across Qwen3 (4B -> 8B -> 14B -> 32B)
    └── overnight_validation_spec.md   # Validation campaign specification
```

---

## Quick Verification & Reproduction

### 1. Verify Closed-Form Mathematical Solvers (`float64` Exactness Suite)
Validates rank-1 interpolation, pseudoinverse minimum Frobenius norm, primal/dual ridge equivalence, Woodbury sequential step identity, null-space projection, and SVD LoRA factorization to $10^{-11}$–$10^{-16}$ precision:
```bash
python3 src/solvers/verify_math.py
```

### 2. Run Subspace & Basis-Invariance Diagnostics (Experiment 13A)
Runs the 9-test deterministic mathematical and rotational-invariance suite (`Q_rand` invariance of $R^2$, effective rank, CKA, and DAS vs. basis-dependent Hoyer sparsity) and verifies saved checkpoints:
```bash
python3 experiments/test_subspace_diagnostics.py --unit-only
```

### 3. Regenerate Figures & PDF Reports
All figures in `figures/` and PDF reports in `reports/` are built directly from the locked JSON results in `experiments/results/`:
```bash
python3 experiments/generate_figures.py
python3 experiments/generate_exp13a_figures.py
python3 experiments/build_validation_pdf.py
python3 experiments/build_exp13a_pdf.py
```

---

## Key Empirical Highlights

1. **Sample & Compute Efficiency Frontier (`Exp 8`, `reports/exp8_report.md`):**
   - Closed-form **Anchored Ridge (`ridge_with_anchors`)** at a single mid-layer module (`L24 mlp.down_proj` on `Qwen3-4B`, `L16` on `SmolLM2-1.7B`) solves in **0.07s** with **zero backward passes**, reaching **`82.00% ± 0.96%`** on `CL-5 AG News` at $N=60$ (vs. `64.67%` base and `74.44% ± 6.53%` for 8-epoch LoRA SFT taking 78s and 480 backward passes) with **`0.0086` KL drift** and **zero drop (`91.67%`)** on independent general-capability QA.
   - Pairing closed-form analytical initialization with **1 epoch of readout calibration** (`analytical_warmstart_1ep_gd`) reaches **`84.44% ± 1.66%`** on `AG News` and **`60.00% ± 6.29%`** on `NumGLUE-cm` while cutting gradient steps by $8\times$.

2. **Counterfactual Novel Knowledge Acquisition (`Exp 9`, `reports/exp9_report.md`):**
   - Across 36 procedurally generated counterfactual rules (invented math operators, inverted-sign physics laws, and finite-state symbolic transducers where pretrained priors score `0.0%`), **Anchored Ridge + 1-Epoch Calibration** reaches **`72.92%`** at $N=30$ on `Qwen3-4B` (vs. `29.17%` for 1-epoch LoRA SFT) with **`0.0%` baseline contamination**.

3. **Sufficient-Statistics Continual Learning Across 100 Lessons (`Exp 10`, `reports/exp10_report.md`):**
   - Accumulating running sufficient statistics $C_T = \sum_{t=1}^T X_t X_t^\top$ and $B_T = \sum_{t=1}^T D_t X_t^\top$ reproduces joint historical ridge regression to **`4.94e-13` relative Frobenius error** across 100 sequential lessons.
   - Under a fixed **0.375 MB** active weight budget (`r=16` single-module adapter), shared analytical consolidation retains **`80.0%`** ($T=5$), **`63.3%`** ($T=25$), and **`56.4%`** ($T=50$) accuracy before saturating at $T=100$ when 18 collinear lessons per domain collide.

4. **Meta-Learning for Analytical Plasticity (`Exp 7`, `Exp 11`, `reports/exp11_exp12_report.md`):**
   - Differentiating outer-loop meta-gradients through the closed-form matrix inverse $(X X^\top + \lambda I)^{-1}$ shapes mid-layer activations to reduce cross-task feature overlap and boost 5-rule sequential continual recovery to **`99.08%`** in `MiniRuleTransformer` (vs. `80.17%` stop-grad and `30.28%` Hebbian outer-product).
   - Applied to a real pretrained LLM (`Qwen/Qwen2.5-0.5B-Instruct`, `Exp 11`), meta-ridge plasticity training raises 0-gradient-step analytical consolidation on unseen symbolic rule families from **`13.33%` (unmodified pretrained) to `50.28% ± 4.16%`** (`+36.95` percentage points) and 5-episode sequential continual accuracy from **`8.89%` to `34.22% ± 1.66%`**.

5. **Plasticity vs. Interpretability in Meta-Learned Representations (`Exp 13A`, `reports/exp13a_report.md`):**
   - Auditing `Exp 7` and `Exp 11` checkpoints across linear/nonlinear probe decodability, subspace geometry, and **Distributed Alignment Search (`DAS`)** causal interventions reveals a sharp mechanistic dissociation: **meta-learning for analytical weight plasticity organizes the *plastic write site* (`x_down`) and *module output shift* (`down_out`) for low-interference linear updates, but does *not* automatically disentangle upstream token features and actually increases polysemantic superposition when optimizing through matrix inversion.**
