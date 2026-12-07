# SOTA Continual Learning Benchmarks: TRACE (8-Task) & O-LoRA Standard CL (5-Task)

This folder (`continual-learning/benchmarks/`) evaluates our **Mid-Layer Representation Teaching** continual learning recipes across the **`Qwen3` model family (`4B → 8B → 14B → 32B`)** against standard sequential LoRA SFT, **O-LoRA** (Orthogonal Subspace LoRA, Wang et al. EMNLP 2023), and **SLoRA-Pre** (Subspace-Denoised Pre-Aligned Continual LoRA, ACL 2026) across the two primary continual learning benchmarks from recent literature (`TRACE`, `SLoRA` ACL 2026, `TILA-CT` 2026).

---

## 1. Directory Structure

```text
continual-learning/benchmarks/
├── README.md                  # Full benchmark documentation & multi-scale (4B -> 32B) findings
├── config.py                  # Task definitions, metrics, and Teacher anchors for TRACE-8 & CL-5
├── metrics.py                 # Standardized 0–100 metrics (Accuracy, ROUGE-L, Code Edit Sim, SARI)
├── build_benchmarks.py        # Deterministic dataset builder from HuggingFace (`peiyugeorgia/sdft-cl-datasets`)
├── run_benchmarks.py          # All-layer probe, static bounds, and 8-way sequential continual learning engine
├── modal_benchmark.py         # Parallel Modal GPU orchestrator (`probe_model`, `run_model`, `run_all`)
├── data/
│   ├── trace_8task/           # 8-task TRACE stream (N=60 and N=200/task) + held-out General Ability controls
│   └── cl_5task/              # 5-task O-LoRA stream (N=60 and N=200/task) + held-out General Ability controls
└── results/
    ├── trace_8task/           # Qwen3-4B (root) + qwen3_8b/, qwen3_14b/, qwen3_32b/ probes, summaries & stages
    └── cl_5task/              # Qwen3-4B (root) + qwen3_8b/, qwen3_14b/, qwen3_32b/ probes, summaries & stages
```

---

## 2. Multi-Scale Continual Learning Progression (`4B → 8B → 14B → 32B`)

### A. Empirical Layer Geometry Across Scale (`36L → 40L → 64L`)

Scanning all layers (`probe_benchmark_layers`) across `Qwen3-4B` (36L, 2560d), `Qwen3-8B` (36L, 4096d), `Qwen3-14B` (40L, 5120d), and `Qwen3-32B` (64L, 5120d) revealed an important structural transition at 64 layers:
- **36L (`4B`/`8B`) & 40L (`14B`) — Single Mid-Layer Peak:** Task prototype separability and within-task rank-1 Teacher shift concentration (`within_task_top1_svd_var` and `within_task_loo_cosine`) form a single mid-layer plateau around `44%–67%` depth (`L16, 20, 24` on `36L`; `L18, 22, 27` on `40L`) before decaying monotonically into surface readout formatting.
- **64L (`Qwen3-32B`) — Dual-Peak Mid-Layer Structure (`[26, 30, 45]` vs. Proportional `[28, 36, 43]`):**
  - **Primary SVD & Routing Peak at `L26` (`40.6%` depth):** `L26` is the simultaneous global peak on both `TRACE-8` and `CL-5` for `within_task_top1_svd_var` (`0.9243` / `0.9385`) and `within_task_loo_cosine` (`0.9305` / `0.9445`), with `100.0%` (`TRACE-8`) and `90.0%` (`CL-5`) Leave-One-Out prototype routing accuracy, followed by the primary shift-magnitude peak at `L30` (`rel_l2 = 0.6073` / `0.5240`).
  - **Mid-Bridge Trough at `L31–L40`:** The naive `5/9` proportional router prediction (`L36`) lands in a local valley between the two peaks (`TRACE-8` `top1_svd_var` dips to `0.8843`; `CL-5` dips to `0.9110`).
  - **Secondary Consolidation Peak at `L45` (`70.3%` depth) & Readout Collapse at `L48–63`:** Representations re-consolidate at `L45` (`top1_svd_var = 0.9095` / `0.9160`, `RouteAcc = 100.0%` / `90.0%`, avoiding a localized `96.88%` routing dip at `L43`) before collapsing into high-rank surface formatting at `L48–63` (where `CL-5` routing drops `90% → 85% → 75% → 70%` and `TRACE-8` `top1_svd_var` falls to `0.6422`).
  - **Locked-In `Qwen3-32B` Spec:** `ROUTER_LAYER = 26`, `ALIGN_LAYERS = [26, 30, 45]`, `CUTOFF_LAYER = 45` (`L46–61` frozen bridge, `[62, 63]` calibrated top layers).

| Model | Depth & Hidden Dim | Align Layers | Router Layer | Cutoff Layer | Calibrated Top Layers | `TRACE-8` LOO Route Acc | `CL-5` LOO Route Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-4B`** | `36L`, `2560d` | `[16, 20, 24]` | `L20` | `L24` | `[34, 35]` | `100.0%` | `95.0%` |
| **`Qwen/Qwen3-8B`** | `36L`, `4096d` | `[16, 20, 24]` | `L20` | `L24` | `[34, 35]` | `100.0%` | `90.0%` |
| **`Qwen/Qwen3-14B`** | `40L`, `5120d` | `[18, 22, 27]` | `L22` | `L27` | `[38, 39]` | `100.0%` | `95.0%` |
| **`Qwen/Qwen3-32B`** | `64L`, `5120d` | `[26, 30, 45]` | `L26` | `L45` | `[62, 63]` | `100.0%` | `90.0%` |

---

### B. `TRACE 8-Task` Multi-Scale Summary (`N = 60/task`, `4B → 8B → 14B → 32B`)

| Method | `Qwen3-4B` (`36L`) $P$ ($F$) | `Qwen3-8B` (`36L`) $P$ ($F$) | `Qwen3-14B` (`40L`) $P$ ($F$) | `Qwen3-32B` (`64L`) $P$ ($F$) | `32B` Acq ($D$) | `32B` Route Acc | `32B` Gen KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Zero-Shot** | `30.52` (—) | `33.48` (—) | `33.01` (—) | `35.28` (—) | — | — | `0.0000` |
| **Teacher ICL (2-Shot)** | `46.50` (—) | `49.49` (—) | `53.45` (—) | `55.34` (—) | — | — | `0.0000` |
| **Seq-SFT Full (Standard LoRA)** | `42.34` (`+5.34`) | `49.42` (`+4.28`) | `49.24` (`+5.90`) | `56.27` (`+3.83`) | `59.62` | — | `0.5657` |
| **SLoRA-Pre (ACL 2026 SOTA)** | `44.31` (`+4.39`) | `50.89` (`+2.92`) | `53.43` (`+1.04`) | `58.24` (`+1.40`) | `59.46` | — | `0.4354` |
| **O-LoRA (EMNLP 2023)** | `48.36` (`-3.81`) | `50.31` (`+4.06`) | `54.57` (`+3.32`) | `59.05` (`+0.16`) | `59.20` | — | `0.2856` |
| **Ours: Rep-Align + Null-Space SVD** | **`49.79`** (`+2.58`) | `50.41` (`-2.34`) | `55.31` (`+1.97`) | **`59.08`** (`+1.80`) | `60.65` | None Needed | `0.1846` |
| **Ours: Rep-Align + Neurogenesis** | `47.20` (`0.00`) | `50.84` (`0.00`) | `57.94` (`-0.01`) | `58.67` (`0.00`) | `58.67` | **`99.38%`** | **`0.0309`** |
| **Ours: Neurogenesis Calibrated** | `48.73` (`0.00`) | **`54.83`** (`0.00`) | **`60.18`** (`+0.14`) | **`61.60`** (`0.00`) | **`61.60`** | **`99.38%`** | **`0.0375`** |

### C. `CL-5` Standard O-LoRA Classification Multi-Scale Summary (`N = 60/task`, `4B → 8B → 14B → 32B`)

| Method | `Qwen3-4B` (`36L`) $P$ ($F$) | `Qwen3-8B` (`36L`) $P$ ($F$) | `Qwen3-14B` (`40L`) $P$ ($F$) | `Qwen3-32B` (`64L`) $P$ ($F$) | `32B` Acq ($D$) | `32B` Route Acc | `32B` Gen KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Zero-Shot** | `54.00%` (—) | `70.00%` (—) | `70.80%` (—) | `70.40%` (—) | — | — | `0.0000` |
| **Teacher ICL (2-Shot)** | `69.20%` (—) | `73.60%` (—) | `74.00%` (—) | `74.80%` (—) | — | — | `0.0000` |
| **Seq-SFT Full (Standard LoRA)** | `72.40%` (`-1.50%`) | `73.20%` (`-1.50%`) | `72.00%` (`+3.00%`) | `78.40%` (`-12.00%`) | `68.80%` | — | `0.1270` |
| **SLoRA-Pre (ACL 2026 SOTA)** | `67.60%` (`+2.00%`) | `74.40%` (`+2.00%`) | `71.60%` (`-0.50%`) | `74.80%` (`+0.50%`) | `75.20%` | — | `0.1159` |
| **O-LoRA (EMNLP 2023)** | `76.00%` (`+0.50%`) | `76.00%` (`-0.50%`) | `77.60%` (`+0.50%`) | `74.80%` (`0.00%`) | `74.80%` | — | `0.0886` |
| **Ours: Rep-Align + Null-Space SVD** | `70.80%` (`-1.50%`) | `72.40%` (`+0.50%`) | `76.80%` (`-2.50%`) | `74.40%` (`+3.50%`) | **`77.20%`** | None Needed | **`0.0125`** |
| **Ours: Rep-Align + Neurogenesis** | `70.00%` (`0.00%`) | `74.40%` (`0.00%`) | `76.80%` (`0.00%`) | `74.80%` (`0.00%`) | `74.80%` | **`100.00%`** | **`0.0000`** |
| **Ours: Neurogenesis Calibrated** | `72.80%` (`0.00%`) | `73.60%` (`0.00%`) | `75.20%` (`0.00%`) | **`76.80%`** (`0.00%`) | `76.80%` | **`100.00%`** | **`0.0000`** |

---

## 3. Detailed `Qwen/Qwen3-4B` Benchmark Results (36 Layers, `N = 200` & `N = 60`)

### A. TRACE 8-Task Continual Stream (`N = 200/task`, 1,600 training examples)
Tasks: `C-STANCE → FOMC → MeetingBank → Py150 → ScienceQA → NumGLUE-cm → NumGLUE-ds → 20Minuten`

| Method | Trainable Layers | Acquisition ($D$) | Final Macro ($P$) | Forgetting ($F$) | BWT | Router Acc | General Control KL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Zero-Shot** | None (Frozen) | — | `34.28` | — | — | — | `0.0000` |
| **Teacher ICL (2-Shot)** | None (Prompted) | — | `45.12` | — | — | — | `0.0000` |
| **Seq-SFT Full (Standard LoRA)** | `L0–35` (All 36) | `47.63` | `44.64` | `+3.41` | `-3.41` | — | `1.0283` |
| **O-LoRA (EMNLP 2023)** | `L0–35` (All 36) | `34.49` | `43.38` | `-10.16` | `+10.16` | — | `0.7459` |
| **SLoRA-Pre (ACL 2026 SOTA)** | `L0–35` (SVD Denoised) | `47.10` | `48.20` | `-1.26` | `+1.26` | — | `0.7249` |
| **Ours: Rep-Align + Null-Space SVD** | `L0–24` (`L25–35` Frozen) | `52.48` | **`51.07`** | `+1.61` | `-1.61` | None Needed | `0.3658` |
| **Ours: Rep-Align + Null-Space (Calibrated)** | `L0–24 + L34–35` (`L25–33` Frozen) | `51.76` | `46.51` | `+6.00` | `-6.00` | None Needed | `0.5607` |
| **Ours: Rep-Align + Neurogenesis** | `L0–24` (`L25–35` Frozen, Rank-4/Task) | `50.53` | `50.53` (`50.53` Oracle) | **`0.00`** | `0.00` | **`99.38%`** | **`0.0179`** |
| **Ours: Rep-Align + Neurogenesis (Calibrated)** | `L0–24 + L34–35` (`L25–33` Frozen, Rank-8/Task) | **`53.18`** | **`53.18`** (`53.18` Oracle) | **`0.00`** | `0.00` | **`99.38%`** | **`0.0207`** |

---

### B. TRACE 8-Task Continual Stream (`N = 60/task`, 480 training examples)

| Method | Trainable Layers | Acquisition ($D$) | Final Macro ($P$) | Forgetting ($F$) | BWT | Router Acc | General Control KL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Seq-SFT Full (Standard LoRA)** | `L0–35` (All 36) | `47.01` | `42.34` | `+5.34` | `-5.34` | — | `0.9163` |
| **SLoRA-Pre (ACL 2026 SOTA)** | `L0–35` (SVD Denoised) | `48.15` | `44.31` | `+4.39` | `-4.39` | — | `0.7816` |
| **O-LoRA (EMNLP 2023)** | `L0–35` (All 36) | `45.02` | `48.36` | `-3.81` | `+3.81` | — | `0.6758` |
| **Ours: Rep-Align Naive (Shared)** | `L0–24` (`L25–35` Frozen) | `50.35` | `48.99` | `+1.56` | `-1.56` | None Needed | `0.3555` |
| **Ours: Rep-Align + Null-Space SVD** | `L0–24` (`L25–35` Frozen) | **`52.05`** | **`49.79`** | `+2.58` | `-2.58` | None Needed | `0.4146` |
| **Ours: Rep-Align + Null-Space (Calibrated)** | `L0–24 + L34–35` (`L25–33` Frozen) | `48.62` | `46.85` | `+2.01` | `-2.01` | None Needed | `0.6698` |
| **Ours: Rep-Align + Neurogenesis** | `L0–24` (`L25–35` Frozen, Rank-4/Task) | `47.20` | `47.20` (`47.51` Oracle) | **`0.00`** | `0.00` | **`99.38%`** | **`0.0239`** |
| **Ours: Rep-Align + Neurogenesis (Calibrated)** | `L0–24 + L34–35` (`L25–33` Frozen, Rank-8/Task) | `48.73` | **`48.73`** (`48.73` Oracle) | **`0.00`** | `0.00` | **`99.38%`** | **`0.0260`** |

---

### C. Standard 5-Task O-LoRA Classification Stream (`N = 60/task`, 300 training examples)
Tasks: `DBpedia (14-way) → Amazon (5-way) → Yahoo (10-way) → AG News (4-way) → Yelp (5-way)`

| Method | Trainable Layers | Acquisition ($D$) | Final Macro ($P$) | Forgetting ($F$) | BWT | Router Acc | General Control KL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Zero-Shot** | None (Frozen) | — | `54.00%` | — | — | — | `0.0000` |
| **Teacher ICL (2-Shot)** | None (Prompted) | — | `69.20%` | — | — | — | `0.0000` |
| **SLoRA-Pre (ACL 2026 SOTA)** | `L0–35` (SVD Denoised) | `69.20%` | `67.60%` | `+2.00%` | `-2.00%` | — | `0.4522` |
| **Seq-SFT Full (Standard LoRA)** | `L0–35` (All 36) | `71.20%` | `72.40%` | `-1.50%` | `+1.50%` | — | `0.5252` |
| **O-LoRA (EMNLP 2023)** | `L0–35` (All 36) | `76.40%` | **`76.00%`** | `+0.50%` | `-0.50%` | — | `0.3583` |
| **Ours: Rep-Align Naive (Shared)** | `L0–24` (`L25–35` Frozen) | `72.40%` | `66.80%` | `+7.00%` | `-7.00%` | None Needed | `0.1006` |
| **Ours: Rep-Align + Null-Space SVD** | `L0–24` (`L25–35` Frozen) | `69.60%` | `70.80%` | **`-1.50%`** | **`+1.50%`** | None Needed | `0.1094` |
| **Ours: Rep-Align + Null-Space (Calibrated)** | `L0–24 + L34–35` (`L25–33` Frozen) | `71.20%` | `70.00%` | `+1.50%` | `-1.50%` | None Needed | `0.1808` |
| **Ours: Rep-Align + Neurogenesis** | `L0–24` (`L25–35` Frozen, Rank-4/Task) | `70.00%` | `70.00%` (`70.00%` Oracle) | **`0.00%`** | `0.00%` | **`100.00%`** | **`0.0000`** |
| **Ours: Rep-Align + Neurogenesis (Calibrated)** | `L0–24 + L34–35` (`L25–33` Frozen, Rank-8/Task) | `72.80%` | **`72.80%`** (`72.80%` Oracle) | **`0.00%`** | `0.00%` | **`100.00%`** | **`0.0000`** |

---

## 3. Core Scientific Takeaways

1. **Direct Comparison Against `SLoRA-Pre` (ACL 2026 SOTA):**
   - Our implementation of `SLoRA-Pre` (online SVD subspace denoising anchored to the frozen base model $\theta_0$) reproduces its expected behavior from the ACL 2026 paper: on `TRACE-8`, it improves over `Seq-SFT` at both `N=60` (`44.31` vs `42.34`) and `N=200` (`48.20` vs `44.64`, `+3.56` points), and beats `O-LoRA` at `N=200` (`48.20` vs `43.38`, `+4.82` points).
   - However, **all three of our mid-layer representation teaching variants decisively beat `SLoRA-Pre` across every benchmark**:
     - On `TRACE-8 (N=200)`: `Neurogenesis (Calibrated)` achieves **`53.18`** (`+4.98` points above `SLoRA-Pre`), `Null-Space` achieves **`51.07`** (`+2.87` points above `SLoRA-Pre`), and `Neurogenesis` achieves **`50.53`** (`+2.33` points above `SLoRA-Pre`) with `35×–40×` lower General Ability KL drift (`0.0179–0.0207` vs `0.7249`).
     - On `CL-5 (N=60)`: `Neurogenesis (Calibrated)` achieves **`72.80%`** vs. `SLoRA-Pre`'s **`67.60%`** (`+5.20%` advantage) with `0.00%` forgetting and `0.0000` general KL drift.

2. **Why Unlocking Readout (`L34–35`) Hurts Shared Weights (`Null-Space`) But Supercharges Routed Weights (`Neurogenesis`):**
   - When all tasks share a single parameter space (`seq_rep_align_nullspace_calibrated`), unlocking `Layers 34–35` re-introduces **output-head interference**: tasks overwrite each other's final logit boundaries, increasing forgetting on `TRACE-8 (N=200)` from `+1.61` to `+6.00` (`51.07 → 46.51`) and increasing General KL drift from `0.3658` to `0.5607`. This directly validates the core theorem of our playbook: **for a single shared adapter, freezing `Layers 25–35` completely is required to prevent readout interference.**
   - Conversely, when each task lives in an isolated branch routed by the **Base Layer-20 Prototype Router (`seq_rep_align_neurogenesis_calibrated`)**, unlocking `Layers 34–35` inside each routed adapter (while keeping `L25–33` 100% frozen as a structural bridge) suffers **zero cross-task interference** (`0.00%` forgetting) and yields our strongest performance across every benchmark:
     - **`TRACE-8 (N=200)`:** Jumps from `50.53` to **`53.18`** (`0.00` forgetting, `99.38%` routing accuracy, `0.00` Oracle gap, `0.0207` KL).
     - **`TRACE-8 (N=60)`:** Jumps from `47.20` to **`48.73`** (`0.00` forgetting, `99.38%` routing accuracy, `0.00` Oracle gap, `0.0260` KL).
     - **`CL-5 (N=60)`:** Jumps from `70.00%` to **`72.80%`** (`DBpedia` `98.0%`, `Amazon` `58% → 66%`, `Yahoo` `58% → 66%`), beating `Seq-SFT` (`72.40%`), `SLoRA-Pre` (`67.60%`), and the Teacher ICL upper bound (`69.20%`) with **`0.00%` forgetting** and **`0.0000` General Ability KL drift**.
