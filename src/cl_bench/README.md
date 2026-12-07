# Continual Learning Bench (CL-Bench, UC Berkeley 2026) Evaluation

This folder (`continual-learning/cl_bench/`) evaluates our **Online Mid-Layer Representation Teaching** and **Boundary-Free Mid-Layer DP-Means Neurogenesis** across the **`Qwen3` model family (`4B → 8B → 14B → 32B`)** against `Stateless`, `Stateful ICL`, `ICL Notepad`, and `Online Full-Depth LoRA SFT` across the three self-contained tasks from **[Continual Learning Bench](https://arxiv.org/abs/2606.05661)** (`pgasawa/continual-learning-bench`):
1. **`blind_spectrum_monitoring`** (`90 scans`, `r_max = 1.0`, 3 unannounced drift stages: `Wideband [1–30]` $\rightarrow$ `Mixed [31–60]` $\rightarrow$ `Full Grid [61–90]`)
2. **`database_exploration`** (`40 SQLite questions`, `r_max = 1.0`, 2 stages: `Pre-Migration [Q1–20]` $\rightarrow$ `Post-Migration Schema Drift [Q21–40]`)
3. **`exploitable_poker`** (`120 Texas Hold'em hands`, `r_max = 9.4875`, 5 opponent-switching stages with return stages at 3 & 5: `Calling Station [1–20]` $\rightarrow$ `Loose Aggressive [21–50]` $\rightarrow$ `Calling Station Return [51–60]` $\rightarrow$ `Fit-or-Fold [61–95]` $\rightarrow$ `Loose Aggressive Return [96–120]`)

---

## 1. Multi-Scale Progression (`4B → 8B → 14B → 32B`)

| Task | System | Memory Medium | `Qwen3-4B` (`36L`) $r^{sf}$ ($\widehat{g}$) | `Qwen3-8B` (`36L`) $r^{sf}$ ($\widehat{g}$) | `Qwen3-14B` (`40L`) $r^{sf}$ ($\widehat{g}$) | `Qwen3-32B` (`64L`) $r^{sf}$ ($\widehat{g}$) | `32B` Gen KL |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Database Exploration** | `stateless` | None | `0.0000` (`0.00%`) | `0.0000` (`0.00%`) | `0.0000` (`0.00%`) | `0.0000` (`0.00%`) | `0.0000` |
| *(40 SQLite Questions,* | `stateful_icl` | Context Window | `0.0783` (`+7.83%`) | `0.1367` (`+13.67%`) | `0.0417` (`+4.17%`) | `0.1017` (`+10.17%`) | `0.0000` |
| *Schema Drift at Q21)* | `icl_notepad` | Context Notepad | `0.0767` (`+7.67%`) | `0.1167` (`+11.67%`) | `0.0467` (`+4.67%`) | `0.0983` (`+9.83%`) | `0.0000` |
| | `online_sft_full` | **Weights Only (All Layers)** | `0.0233` (`+2.33%`) | `0.0000` (`0.00%`) | `0.0000` (`0.00%`) | `0.0250` (`+2.50%`) | `0.0122` |
| | `online_rep_align_nullspace` | **Weights Only (Shared Mid)** | `0.0000` (`0.00%`) | `0.0233` (`+2.33%`) | `0.0217` (`+2.17%`) | `0.0000` (`0.00%`) | `0.0031` |
| | **`online_rep_align_neurogenesis`** | **Weights Only (DP-Means)** | **`0.0683`** (**`+6.83%`**) | `0.0000` (`0.00%`) | **`0.0233`** (**`+2.33%`**) | **`0.0217`** (**`+2.17%`**) | `0.0360` |
| **Exploitable Poker** | `stateless` | None | `-0.7000` (`0.00%`) | `-0.2292` (`0.00%`) | `-0.3875` (`0.00%`) | `0.0292` (`0.00%`) | `0.0000` |
| *(120 Hands, 5 Opponent* | `stateful_icl` | Context Window | `1.8708` (`+25.23%`) | `-0.8333` (`-6.22%`) | `1.8083` (`+22.24%`) | `1.6667` (`+17.31%`) | `0.0000` |
| *Regime Switches)* | `icl_notepad` | Context Notepad | `2.5875` (`+32.27%`) | `1.0875` (`+13.55%`) | `0.8500` (`+12.53%`) | `2.5333` (`+26.48%`) | `0.0000` |
| | `online_sft_full` | **Weights Only (All Layers)** | `-1.1208` (`-4.13%`) | `-0.7125` (`-4.97%`) | `0.6750` (`+10.76%`) | `0.4083` (`+4.01%`) | `0.0055` |
| | **`online_rep_align_nullspace`** | **Weights Only (Shared Mid)** | `-1.6708` (`-9.53%`) | `0.0208` (`+2.57%`) | `-0.2625` (`+1.27%`) | **`2.8167`** (**`+29.47%`**) | **`0.0032`** |
| | **`online_rep_align_neurogenesis`** | **Weights Only (DP-Means)** | **`-0.4417`** (**`+2.54%`**) | **`0.5792`** (**`+8.32%`**) | `-2.0083` (`-16.41%`) | `-1.1500` (`-12.47%`) | **`0.0020`** |
| **Blind Spectrum** | `stateless` | None | `0.2194` (`0.00%`) | `0.2196` (`0.00%`) | `0.2194` (`0.00%`) | `0.2196` (`0.00%`) | `0.0000` |
| **Monitoring** | `stateful_icl` | Context Window | `0.2374` (`+2.31%`) | `0.2255` (`+0.76%`) | `0.2647` (`+5.80%`) | `0.2571` (`+4.81%`) | `0.0000` |
| *(90 Scans, 3 Unannounced* | `icl_notepad` | Context Notepad | `0.2533` (`+4.34%`) | `0.2569` (`+4.78%`) | `0.2482` (`+3.69%`) | `0.2650` (`+5.82%`) | `0.0000` |
| *Drift Stages)* | `online_sft_full` | **Weights Only (All Layers)** | `0.2690` (`+6.35%`) | `0.2676` (`+6.15%`) | `0.2694` (`+6.41%`) | `0.2344` (`+1.90%`) | `0.0108` |
| | `online_rep_align_nullspace` | **Weights Only (Shared Mid)** | `0.2337` (`+1.83%`) | `0.2490` (`+3.77%`) | `0.2565` (`+4.75%`) | `0.2106` (`-1.15%`) | **`0.0018`** |
| | `online_rep_align_neurogenesis` | **Weights Only (DP-Means)** | `0.2234` (`+0.51%`) | `0.2543` (`+4.45%`) | `0.2484` (`+3.72%`) | `0.2196` (`0.00%`) | `0.0143` |

---

## 2. Detailed `Qwen/Qwen3-4B` Results Summary (36 Layers, Canonical Default Schedules)

> **Important Distinction:** `stateful_icl` and `icl_notepad` inject multi-instance history/notes directly into the prompt context window at inference time (`Context Memory`). By contrast, all three online parametric methods (`online_sft_full`, `online_rep_align_nullspace`, `online_rep_align_neurogenesis`) run with **zero cross-instance history in the prompt at inference time (`Weights Only`)**—updating only LoRA weights after each instance completes.

| Task | System | Memory Medium | Mean Reward ($r^{sf}$) | Stateless ($r^{sl}$) | Norm. Gain ($\widehat{g}$) | Stage Breakdown | General KL |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Database Exploration** | `stateless` | None | `0.0000` | `0.0000` | `0.00%` | Pre: `0.000` · Post-Drift: `0.000` | `0.0000` |
| *(40 SQLite Questions,* | `stateful_icl` | Context Window | `0.0783` | `0.0000` | `+7.83%` | Pre: `0.080` · Post-Drift: `0.077` | `0.0000` |
| *Schema Drift at Q21)* | `icl_notepad` | Context Notepad | `0.0767` | `0.0000` | `+7.67%` | Pre: `0.080` · Post-Drift: `0.073` | `0.0000` |
| | `online_sft_full` (`L0–35`) | **Weights Only (Shared)** | `0.0233` | `0.0000` | `+2.33%` | Pre: `0.047` · **Post-Drift: `0.000` (Collapsed)** | `0.8441` |
| | `online_rep_align_nullspace` (`L0–24`) | **Weights Only (Shared)** | `0.0000` | `0.0000` | `0.00%` | Pre: `0.000` · Post-Drift: `0.000` | `0.0715` |
| | **`online_rep_align_neurogenesis` (Ours)** | **Weights Only (DP-Means Routed)** | **`0.0683`** | `0.0000` | **`+6.83%`** | Pre: `0.043` · **Post-Drift: `0.093` (#1 Overall)** | **`0.0766`** |
| **Exploitable Poker** | `stateless` | None | `-0.7000` | `-0.7000` | `0.00%` | S1: `-0.43` · S2: `-0.37` · **S3(Ret): `-4.25`** · S4: `-0.29` · S5: `-0.48` | `0.0000` |
| *(120 Hands, 5 Opponent* | `stateful_icl` | Context Window | `1.8708` | `-0.7000` | `+25.23%` | S1: `+7.20` · S2: `+0.27` · S3(Ret): `+0.25` · S4: `+1.86` · S5: `+0.20` | `0.0000` |
| *Regime Switches)* | `icl_notepad` | Context Notepad | `2.5875` | `-0.7000` | `+32.27%` | S1: `+7.35` · S2: `+5.63` · **S3(Ret): `-14.10`** · S4: `-0.84` · S5: `+6.60` | `0.0000` |
| | `online_sft_full` (`L0–35`) | **Weights Only (Shared)** | `-1.1208` | `-0.7000` | `-4.13%` | S1: `-0.73` · S2: `-0.97` · S3(Ret): `+1.60` · S4: `+1.59` · **S5(Ret): `-6.50`** | `0.3539` |
| | `online_rep_align_nullspace` (`L0–24`) | **Weights Only (Shared)** | `-1.6708` | `-0.7000` | `-9.53%` | S1: `-1.90` · S2: `-1.98` · S3(Ret): `-4.65` · S4: `+0.40` · S5: `-2.82` | `0.0647` |
| | **`online_rep_align_neurogenesis` (Ours)** | **Weights Only (DP-Means Routed)** | **`-0.4417`** | `-0.7000` | **`+2.54%`** | S1: **`+0.15`** · S2: `-0.90` · **S3(Ret): `+1.85`** · S4: **`+0.46`** · S5: `-2.54` | **`0.0299`** |
| **Blind Spectrum** | `stateless` | None | `0.2194` | `0.2194` | `0.00%` | S1: `0.219` · S2: `0.218` · S3: `0.222` | `0.0000` |
| **Monitoring** | `stateful_icl` | Context Window | `0.2374` | `0.2194` | `+2.31%` | S1: `0.243` · S2: `0.239` · S3: `0.229` | `0.0000` |
| *(90 Scans, 3 Unannounced* | `icl_notepad` | Context Notepad | `0.2533` | `0.2194` | `+4.34%` | S1: `0.276` · S2: `0.250` · S3: `0.234` | `0.0000` |
| *Drift Stages)* | `online_sft_full` (`L0–35`) | **Weights Only (Shared)** | `0.2690` | `0.2194` | `+6.35%` | S1: `0.278` · S2: `0.280` · S3: `0.249` | `0.4671` |
| | `online_rep_align_nullspace` (`L0–24`) | **Weights Only (Shared)** | `0.2337` | `0.2194` | `+1.83%` | S1: `0.228` · S2: `0.239` · S3: `0.234` | **`0.0113`** |
| | `online_rep_align_neurogenesis` (Ours) | **Weights Only (DP-Means Routed)** | `0.2234` | `0.2194` | `+0.51%` | S1: `0.227` · S2: `0.213` · S3: `0.230` | **`0.0133`** |

---

## 2. Key Insights From Testing on Continual Learning Bench

1. **Adapting to Concept Drift Without Context History (`Database Exploration`):**
   - In `Database Exploration`, `online_sft_full` (`L0–35`) learns the pre-migration SQLite schema (`Stage 1: 0.0467`), but when the live database migration hits at `Q21` (`prc → prc_v2`, `attr_g3 → attr_g3_legacy`), **full-depth LoRA is rigidly stuck in its pre-migration weights and collapses to `0.0000` on Stage 2** (while causing massive `0.8441` General KL drift).
   - By contrast, our **Boundary-Free Layer-20 DP-Means Neurogenesis (`online_rep_align_neurogenesis`)** detects the regime shift at `Q21`, spawns a clean post-migration branch, and **jumps from `0.0433` on Stage 1 to `0.0933` on Stage 2 (Post-Migration)**—**outperforming both `stateful_icl` (`0.0767`) and `icl_notepad` (`0.0733`) after the schema migration** despite having **zero prior questions in its prompt window**!
2. **Surviving Regime Switches & Return Stages (`Exploitable Poker`):**
   - In `Exploitable Poker`, when the opponent switches across 5 stages (`Calling Station → Loose Aggressive → Calling Station Return → Fit-or-Fold → Loose Aggressive Return`), single-adapter weight updates (`online_sft_full` `-4.13%` and `online_rep_align_nullspace` `-9.53%`) suffer negative transfer because the counter-strategies are directly contradictory (`never bluff` vs. `bluff aggressively`). Even `icl_notepad` crashes to **`-14.10` BB/hand on Stage 3 (`Calling Station Return`)** when its scratchpad still holds `Stage 2 (Loose Aggressive)` notes!
   - **Boundary-Free Neurogenesis (`online_rep_align_neurogenesis`)** is the **only weight-update method that achieves positive Normalized Gain (`+2.54%`)**, and on **Stage 3 (`Calling Station Return`)** it automatically re-selects its earlier branch to score **`+1.85` BB/hand** (vs. `-4.25` stateless, `+0.25` `stateful_icl`, and `-14.10` `icl_notepad`), while keeping General KL drift `12×` lower than `online_sft_full` (`0.0299` vs `0.3539`).
3. **Where Pure Weight Updates Lag Context Memory (`Blind Spectrum Monitoring`):**
   - In `Blind Spectrum Monitoring`, the agent must output a literal list of up to 13 floating-point coordinates (`center_freq: 15.0, 39.0, 63.0, ...`) observed across earlier scans, even when those channels are silent in the current scan. Memorizing a list of exact floating-point numbers in weights in 3 gradient steps per scan requires brute-force output-layer (`L25–35`) token memorization—which is why `online_sft_full` (`L0–35`, `0.2690`) edges out frozen-top `L0–24` (`0.2337`), though at the cost of **`41×` higher General Ability KL drift (`0.4671` vs. `0.0113`)**.
