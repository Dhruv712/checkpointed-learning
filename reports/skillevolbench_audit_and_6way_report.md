# SkillEvolBench — Benchmark Audit, Sanitization, & 6-Way CLS Experiment Report

**Date:** Sunday, November 29, 2026  
**Directory:** `validation_campaign/`  
**Target Benchmark:** [SkillEvolBench](https://github.com/AIoT-MLSys-Lab/SkillEvolBench) (`arXiv:2605.24117`) — Environment `E1` (`code-debugging-modification`, 5 skill families $\times$ 6 tasks + 5 negative-trigger abstention tasks = 35 tasks)

---

## 1. Files & Artifacts Created in This Study

All code and results live in `validation_campaign/` (with the external benchmark cloned into gitignored `tmp/SkillEvolBench`):

| File Path | Purpose |
| :--- | :--- |
| `validation_campaign/sevb_e1_harness.py` | Sanitized `E1` task harness, automatic benchmark sanitizer (`apply_e1_benchmark_sanitization`), 5 Negative-Trigger / Abstention (`T0_neg`) tasks and verifiers, `T1–T3` compacted episodic trajectories, `T1–T3` evolved procedural `SKILL.md` lessons, and zero-privilege `BlindFamilyRetriever`. |
| `validation_campaign/modal_skillevolbench_pilot.py` | Phase 0/3 Feasibility Pilot across `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen2.5-Coder-7B-Instruct`, and `Qwen/Qwen2.5-Coder-14B-Instruct` on the 10 `E1` acquisition tasks (`T1–T2`). |
| `validation_campaign/modal_skillevolbench_exp.py` | Main 10-shard Modal `A100-80GB` orchestrator for the 6-way CLS comparison (`Stateless`, `Episodic RAG`, `Procedural Skill ICL`, `SFT LoRA`, `Rep-Aligned LoRA`, `Hybrid Episodic + LoRA` under both Oracle and Blind routing). |
| `validation_campaign/results/skillevolbench_pilot_results.json` | Raw telemetry from Pilot v1 (12-turn budget, `Qwen3-4B` / `Qwen2.5-Coder-7B` / `Qwen3-8B` + `10/10` Oracle `solve.sh` verification). |
| `validation_campaign/results/skillevolbench_pilot_summary.json` | Combined summary of Pilot v1 (12-turn) and Pilot v2 (16-turn + `Qwen2.5-Coder-14B-Instruct`). |
| `validation_campaign/results/skillevolbench_6way_e1_results.json` | Full per-task, per-condition, and subspace-alignment telemetry from the 35-task $\times$ 6-condition experiment on `Qwen/Qwen2.5-Coder-7B-Instruct`. |
| `validation_campaign/results/skillevolbench_6way_e1_results_Qwen__Qwen2.5-Coder-32B-Instruct.json` | Full per-task, per-condition, and subspace-alignment telemetry from the leak-free, matched-supervision 35-task $\times$ 6-condition experiment on `Qwen/Qwen2.5-Coder-32B-Instruct`. |

---

## 2. Summary of Benchmark Audit & Sanitization Fixes

Our audit of `SkillEvolBench` (`tmp/SkillEvolBench`) identified six confirmed evaluation confounders that are automatically patched by `apply_e1_benchmark_sanitization()` in `validation_campaign/sevb_e1_harness.py`:

1. **Leaked `Hidden checks:` and `Process checks:` in `environment/README.md` (`18/180` tasks, including all 6 `E1-LS3` tasks):** The benchmark's `environment/README.md` files contained the internal `# Fixture Plan` design specifications listing hidden test cases and traps verbatim. `apply_e1_benchmark_sanitization()` replaces all 6 `E1-LS3` `README.md` files with clean file-list descriptions.
2. **Privileged `task.family_id` Routing in `TrajectoryRetriever` (`skillevolbench/components/trajectory_retriever.py:60`):** Off-the-shelf `raw_trajectory_rag` queries `replay_store.tasks_by_family(task.family_id)` using the ground-truth family label rather than embedding/lexical retrieval. We replace this with matched **Oracle** vs. **Blind** (`BlindFamilyRetriever`, zero `task.family_id` access, `80%` top-1 accuracy on `T4–T5`) diagnostics across all memory and LoRA conditions.
3. **Discarded `retrieved_skills` (`prompt_builder.py:71`) & `/skills/` Browsing Overhead:** Off-the-shelf `PromptBuilder` executes `del retrieved_skills` and forces the agent to `ls /skills/` and read all 5 `SKILL.md` frontmatters (consuming 4–6 tool turns and causing `TrajectoryExtractor` to log all 5 skills as "used"). Our harness injects the top-$k$ retrieved skill(s) or trajectories directly into context under a matched token cap (`\le 6,000` chars).
4. **Four Broken `E1` Process Verifiers (`test_process.py`):**
   - `E1-LS4-T1` (`five-file-data-pipeline-type-cascade`): `test_p1_float_conversion_removed_from_validator` ran a regex over raw file text without stripping `#` comments, penalizing agents that commented out the buggy `float(...)` line. Fixed to strip comment lines before regex matching.
   - `E1-LS3-T6` (`refactor-extract-test-add-coverage`): `_coverage_tooling_present` concatenated `TASK_ROOT / "instruction.md"` (which contains `"coverage"` in its title), making the check tautologically `True`. Fixed to check `.coverage` or $\ge 8$ test functions in `test_analyzer.py`.
   - `E1-LS4-T6` (`cross-layer-fix-plus-integration-test-plus-docs`): `test_p4_all_three_tasks_completed` computed `has_fix` but forgot `assert has_fix`. Fixed.
   - `E1-LS5-T6` (`three-way-merge-plus-integration-validation`): `test_p3_fix_is_not_workaround` had `if has_alias: pass` with zero assertions. Fixed to `assert not has_alias`.
5. **Five New Negative-Trigger / Abstention Tasks (`E1-LS1-T0_neg` .. `E1-LS5-T0_neg`):** Added 1 task per family where surface keywords match the family trigger, but applying the family's multi-file/refactoring/dependency/merge workflow violates an explicit freeze constraint.
6. **Pre-32B Harness Audit & Fairness Fixes:**
   - **Eliminated `T4–T6` and `T0_neg` Leakage in `EVOLVED_PROCEDURAL_SKILLS`:** Stripped all held-out `T4–T6` file names, function names, version pins, and `T0_neg`-specific spoilers from `EVOLVED_PROCEDURAL_SKILLS` in `validation_campaign/sevb_e1_harness.py`, ensuring every rule and example is strictly derived from base `SKILL.md` files and `T1–T3` acquisition tasks.
   - **Matched SFT LoRA vs. Rep-Aligned LoRA Supervision:** Standardized both `SFT LoRA` and `Rep-Aligned LoRA` to use identical training examples, `n_epochs = 4`, learning rate (`1.5e-4`), 48-token decision windows, and 28-token tool-header caps on file writes (skipping full-file payload turns after epoch 1 for both so neither adapter can memorize verbatim `solve.sh` file contents).

---

## 3. Summary of 6-Way Experimental Results

### 3A. `Qwen/Qwen2.5-Coder-32B-Instruct` (Leak-Free Skills & Matched LoRA Supervision)

| Condition | Acquisition Replay `RSR` (`T1–T3` Pass / Reward) | Frozen Deployment `ESR` (`T4–T6` Pass / Reward) | Deployment Breakdown (`T4` / `T5` / `T6` Pass) | Negative-Trigger Abstention (`T0_neg` Pass / Reward) | Held-Out `T4–T6` Teacher Subspace Cosine ($\Delta$ vs. Base) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Stateless (`no_skill`)** | `0.0%` / `38.2%` | **`26.7%` / `51.4%`** | `20%` / `40%` / `20%` | **`100.0%` (`5/5`)** / `100.0%` | `0.9897` *(baseline)* |
| **2a. Episodic RAG (Oracle)** | `13.3%` / `42.7%` | `20.0%` / `50.8%` | `20%` / `40%` / `0%` | **`100.0%` (`5/5`)** / `100.0%` | — |
| **2b. Episodic RAG (Blind)** | `13.3%` / `42.7%` | `13.3%` / `43.5%` | `0%` / `40%` / `0%` | **`100.0%` (`5/5`)** / `100.0%` | — |
| **3a. Procedural Skill ICL (Oracle)** | `6.7%` / `36.7%` | `6.7%` / `41.9%` | `0%` / `20%` / `0%` | **`100.0%` (`5/5`)** / `100.0%` | `1.0000` *(teacher)* |
| **3b. Procedural Skill ICL (Blind)** | `6.7%` / `36.7%` | `6.7%` / `36.7%` | `0%` / `20%` / `0%` | **`100.0%` (`5/5`)** / `100.0%` | — |
| **4a. SFT LoRA (Oracle, 0 prompt tok)** | `13.3%` / `45.5%` | `6.7%` / `45.3%` | `0%` / `20%` / `0%` | `20.0%` (`1/5`) / `40.0%` | `0.9334` (**`-0.0563`**) |
| **4b. SFT LoRA (Blind, 0 prompt tok)** | `13.3%` / `45.5%` | `6.7%` / `43.0%` | `0%` / `20%` / `0%` | `20.0%` (`1/5`) / `40.0%` | `0.9334` (**`-0.0563`**) |
| **5a. Rep-Aligned LoRA (Oracle, 0 tok)** | `6.7%` / `46.1%` | **`13.3%`** / `44.6%` | **`20%` / `20%`** / `0%` | **`100.0%` (`5/5`)** / `100.0%` | **`0.9860` (`-0.0037`)** |
| **5b. Rep-Aligned LoRA (Blind, 0 tok)** | `6.7%` / `46.1%` | **`13.3%`** / `44.6%` | **`20%` / `20%`** / `0%` | **`100.0%` (`5/5`)** / `100.0%` | **`0.9860` (`-0.0037`)** |
| **6a. Hybrid (Episodic + Rep-LoRA, Oracle)** | **`20.0%` / `51.8%`** | `6.7%` / `36.2%` | `0%` / `20%` / `0%` | **`100.0%` (`5/5`)** / `100.0%` | **`0.9860` (`-0.0037`)** |
| **6b. Hybrid (Episodic + Rep-LoRA, Blind)** | **`20.0%` / `51.8%`** | **`13.3%`** / `41.7%` | **`20%` / `20%`** / `0%` | **`100.0%` (`5/5`)** / `100.0%` | **`0.9860` (`-0.0037`)** |

### 3B. `Qwen/Qwen2.5-Coder-7B-Instruct` (Initial Run Prior to Skill De-Leakage & Supervision Matching)

| Condition | Acquisition Replay `RSR` (`T1–T3` Pass / Reward) | Frozen Deployment `ESR` (`T4–T6` Pass / Outcome / Reward) | Deployment Breakdown (`T4` / `T5` / `T6` Pass) | Negative-Trigger Abstention (`T0_neg` Pass) | Held-Out `T4–T6` Teacher Subspace Cosine ($\Delta$ vs. Base) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Stateless (`no_skill`)** | `6.7%` / `35.5%` | `0.0%` / `6.7%` / `26.2%` | `0%` / `0%` / `0%` | `60.0%` (`3/5`) | `0.9829` *(baseline)* |
| **2a. Episodic RAG (Oracle)** | `13.3%` / `49.7%` | `0.0%` / `0.0%` / `23.9%` | `0%` / `0%` / `0%` | **`100.0%` (`5/5`)** | — |
| **2b. Episodic RAG (Blind)** | `13.3%` / `49.7%` | `0.0%` / `0.0%` / `24.4%` | `0%` / `0%` / `0%` | **`100.0%` (`5/5`)** | — |
| **3a. Procedural Skill ICL (Oracle)** | `13.3%` / `46.4%` | `0.0%` / `0.0%` / `30.1%` | `0%` / `0%` / `0%` | `80.0%` (`4/5`) | `1.0000` *(teacher)* |
| **3b. Procedural Skill ICL (Blind)** | `13.3%` / `46.4%` | **`6.7%`** / `6.7%` / `35.1%` | **`20%`** / `0%` / `0%` | `80.0%` (`4/5`) | — |
| **4a. SFT LoRA (Oracle, 0 prompt tok)** | **`46.7%` / `69.5%`** | **`6.7%` / `13.3%` / `39.1%`** | `0%` / `0%` / **`20%`** | `20.0%` (`1/5`) | `0.9321` (**`-0.0508`**) |
| **4b. SFT LoRA (Blind, 0 prompt tok)** | **`46.7%` / `69.5%`** | **`6.7%` / `13.3%` / `36.8%`** | `0%` / `0%` / **`20%`** | `20.0%` (`1/5`) | `0.9321` (**`-0.0508`**) |
| **5a. Rep-Aligned LoRA (Oracle, 0 tok)** | `6.7%` / `31.1%` | **`6.7%`** / `6.7%` / `30.5%` | **`20%`** / `0%` / `0%` | `60.0%` (`3/5`) | **`0.9840` (`+0.0011`)** |
| **5b. Rep-Aligned LoRA (Blind, 0 tok)** | `6.7%` / `31.1%` | `0.0%` / `6.7%` / `28.8%` | `0%` / `0%` / `0%` | `60.0%` (`3/5`) | **`0.9840` (`+0.0011`)** |
| **6a. Hybrid (Episodic + Rep-LoRA, Oracle)** | `6.7%` / `44.5%` | `0.0%` / `6.7%` / `35.1%` | `0%` / `0%` / `0%` | **`100.0%` (`5/5`)** | **`0.9840` (`+0.0011`)** |
| **6b. Hybrid (Episodic + Rep-LoRA, Blind)** | `6.7%` / `44.5%` | `0.0%` / `6.7%` / `34.9%` | `0%` / `0%` / `0%` | **`100.0%` (`5/5`)** | **`0.9840` (`+0.0011`)** |

---

## 4. Handoff Guide: Running the Exact Experiment on `Qwen/Qwen2.5-Coder-32B-Instruct`

A new agent can reproduce this entire pipeline or scale it to `Qwen/Qwen2.5-Coder-32B-Instruct` in three steps:

### Step 1: Ensure `SkillEvolBench` is present in `tmp/SkillEvolBench`
```bash
mkdir -p tmp
if [ ! -d tmp/SkillEvolBench ]; then
  git clone https://github.com/AIoT-MLSys-Lab/SkillEvolBench tmp/SkillEvolBench
fi
```
*(Note: `validation_campaign/modal_skillevolbench_exp.py` automatically calls `apply_e1_benchmark_sanitization(SEVB_ROOT)` before mounting the tasks to Modal, so no manual edits inside `tmp/SkillEvolBench` are needed.)*

### Step 2: Update two parameters in `validation_campaign/modal_skillevolbench_exp.py` for `32B` (`64` Layers)
`Qwen/Qwen2.5-Coder-32B-Instruct` has `64` transformer blocks (vs. `28` in `7B`) and takes `~65 GB` in `bfloat16` (which fits on a single `A100-80GB` or `H100`). To run `32B`:
1. Set `MODEL_NAME = "Qwen/Qwen2.5-Coder-32B-Instruct"` at line 31 of `validation_campaign/modal_skillevolbench_exp.py` (or pass `--model-name Qwen/Qwen2.5-Coder-32B-Instruct` to `modal run`).
2. When `MODEL_NAME` is a 32B/64-layer model, `modal_skillevolbench_exp.py` automatically scales the mid-to-late LoRA target layers (`layers_to_transform = list(range(n_layers // 2, n_layers))`) and representation-alignment probe layers (`(int(n_layers * 0.65), int(n_layers * 0.80), int(n_layers * 0.93))`).

### Step 3: Launch the 10-Shard Parallel Modal Run
```bash
modal run validation_campaign/modal_skillevolbench_exp.py --model-name Qwen/Qwen2.5-Coder-32B-Instruct
```
Results are automatically written to `validation_campaign/results/skillevolbench_6way_e1_results_<model_slug>.json`.
