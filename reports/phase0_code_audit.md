# Phase 0.A — Scientific and Implementation Audit Report

**Campaign:** Research Validation Campaign (`11-26-overnight-spec.md`)  
**Role:** Skeptical External Reviewer & Implementation Auditor  
**Scope:** Full codebase and empirical results across `experiments/` (Experiments 1–7, `src/solvers/math_solvers.py`, `src/solvers/verify_math.py`, `experiments/results/*.json`), `src/` (`core/`, `benchmarks/`, `cl_bench/`, `domains/cryo/`, `reports/scaling_report.md`), and `reports/rep_alignment_overview.md`.

---

## 1. Executive Summary of Audit Findings (Skeptical Verdict)

Acting as an external reviewer attempting to falsify the claims in `11-25-project-update.md` and Experiments 1–7, we found **zero fabricated numbers or silent runtime bugs**, and verified that the mathematical solvers (`math_solvers.py`) and meta-gradients (`exp6_meta_plasticity.py`, `exp7_outer_vs_ridge_meta.py`) are numerically exact to $10^{-10}$–$10^{-12}$.

However, we uncovered **seven major methodological confounders, evaluation leaks, and overstated claims** that must be corrected or explicitly qualified before making external scientific claims:

1. **Test-Set Model Selection & Zero Validation Splits Across `src/` and Exp 1–5:** None of Cryo, TRACE-8, CL-5, or Experiments 1–5 have a dedicated validation split. Layer cutoffs (`L6, L12, L18, L24, L30`), token collection spans (`all_question`, `q10_a8`, `answer_only`), ridge penalties ($\lambda \in [10^{-3}, 20]$), anchor weights ($\beta$), and sensitivity damping ($\epsilon \in [10^{-3}, 10]$ in Exp 5) were swept and selected directly on the held-out `test.json` sets. Only Experiment 7 (`exp7_outer_vs_ridge_meta.py`, lines 356–398) implemented a dedicated 30-episode validation split for tuning $\eta$ and $\lambda$.
2. **Severe Under-Powering of Held-Out Evaluations ($N_{\text{eval}} = 2$ to $10$):** In Exp 1 and Exp 3 (`cryo_s2`), $N_{\text{eval}} = 2$ test questions (12 total keyword markers), where a single keyword match shifts accuracy by $8.33\%$ and Teacher-gap recovery by $13.7\%$–$31.6\%$. In Exp 3 (`cryo_all5`), `test_raw["examples"][::2]` slices the 10-item test set down to **$N_{\text{eval}} = 5$**. In Exp 4 (`phase_d_sequential_cl5`), CL-5 is evaluated on only **$N_{\text{eval}} = 10$ examples per task** ($10\%$ per item), and Cryo-5 is evaluated on **$N_{\text{eval}} = 2$ examples per stage**.
3. **Privileged Reference Target Train/Test Mismatch & CL-Bench Oracle SQL Leakage:**
   - In `run_benchmarks.py` (lines 967–970), calibrated methods inject `Privileged Reference Target: <ground_truth_reply>` into the Teacher's system prompt during training. While this is never leaked into test-time student prompts, it means the training Teacher is a **Hindsight Oracle** while the reported `Teacher ICL` upper bound is a **Non-Hindsight Teacher**, explaining why students frequently "exceed 100% of the Teacher" (e.g., $61.60$ vs $55.34$ on TRACE-8 32B).
   - **Critical Leak in CL-Bench (`database_exploration`):** In `continual-learning/cl_bench/run_cl_bench.py` (lines 1102–1137), immediately after completing question $t$, `q_dict = task.instances[q_idx]` extracts the **unobserved ground-truth SQL query** (`q_dict.get("sql")`) and **ground-truth answer** (`last_q["ground_truth"]`) from the task's private evaluation metadata and injects them directly into `icl_history`, `notepad_text` (for `icl_notepad` and `cls_notepad_*`), and `target_json` (for `online_sft_full` and `online_rep_align_*`)! Moreover, lines 1109–1123 inject a hardcoded natural-language explanation of the exact post-migration schema changes (`prc_v2 in integer cents, divide by 100.0; rev_yr and rev_mo`).
4. **Analytical Consolidation Fails on Open-Ended Generation (Readout Bottleneck):** While closed-form ridge regression on a single module (`L24 mlp.down_proj`) achieves $80.0\%$ on 4-way classification (`agnews`, matching 8-epoch Hybrid GD), it **completely fails on open-ended multi-sentence generation (`Cryo`)**: $16.67\%$–$25.0\%$ on `Cryo S2` (vs $23.81\%$ untouched base and $46.43\%$ Teacher) and $16.17\%$–$22.83\%$ on 5-stage `Cryo-5` (vs $53.12\%$ Teacher). Even online step-by-step Teacher activation patching across all generated tokens (`L24_full_trajectory_all_steps` in Exp 3) recovers $0\%$ on `Cryo S2` ($16.67\%$) and only $52.98\%$ on multi-principle Cryo.
5. **Unfair Baseline Comparisons (`O-LoRA`, Replay, and Multi-Module Asymmetry):**
   - In `run_benchmarks.py` (lines 408–414, 1088–1095, 1204), `O-LoRA` is assigned rank $r=4$ (`NEUROGENESIS_R = 4`) whereas `Seq-SFT` and `Null-Space` get $r=16$ (`FIXED_LORA_R = 16`), and `Neurogenesis Calibrated` gets $r=8$. Worse, at inference time (lines 710–713), `O-LoRA` scales every task adapter by $1/\sqrt{T}$ instead of the standard $1.0$ additive sum in Wang et al. (2023), attenuating Task 1's adapter by $1/\sqrt{8} = 0.35\times$ after 8 tasks!
   - Our `Rep-Align + Null-Space` methods receive both **control-prompt replay** (`cached_ctrl` every step) and **past-task exemplar replay** (`past_task_exemplars`, 2–4 examples/task), whereas `Seq-SFT`, `O-LoRA`, and `SLoRA-Pre` receive **zero replay** and **zero control regularization**.
6. **Zero Forgetting ($F = 0.00$) Masks Routing Isolation or Weak Acquisition ($D$):**
   - In `Neurogenesis`, $F = 0.00$ is a trivial algebraic consequence of freezing prior task branches (`task_1..t-1`) once trained and achieving $99.38\%$–$100\%$ task-ID routing accuracy on highly distinct datasets (`Py150` Python code vs `C-STANCE` Chinese Weibo vs `20Minuten` German news).
   - In shared-weight analytical sequential learning (`Exp 4 Phase D`), `5_analytical_plus_short_calibration` on `Cryo-5` reports $F = 0.00\%$, but its diagonal acquisition $D = 15.93\%$ is barely above the untouched base model ($14.26\%$, Teacher $= 53.12\%$)—it "forgot nothing" because it **learned almost nothing** (+1.67 points over base).
7. **Experiment 7 Confounder Isolation (`audit_exp7_confounders.py`):**
   - We proved mathematically and empirically that Exp 7's plain outer-product rule (`outer_product_update`) is **identically blind to zero-target anchors** ($\|\Delta W_{\text{with\_anc}} - \Delta W_{\text{no\_anc}}\|_F = 0.0$), because $D_{\text{anc}} = 0$ contributes $0$ to $D X^\top$.
   - Why did Condition A (`conv_icl` + `outer_plain`) get $0.08\%$ recovery in Exp 7? Because $98.35\%$ of $X_{\text{supp}}$'s energy sits in a single shared common-mode direction (`PC1`) across all domains! Consequently, $\Delta W_{\text{outer}} \propto D_{\text{supp}} X_{\text{supp}}^\top$ writes almost entirely into the common mode, causing catastrophic cross-domain interference unless $\eta$ is tuned near zero ($\eta = 0.05$).
   - **Striking Discovery:** Simply projecting out the **1D anchor common mode (`PC1` of $X_{\text{anc}}$)** and renormalizing by residual energy (`outer_anc_pc1_normed`) causes **Condition A (`conv_icl` + outer product) to jump from $0.08\%$ to $73.47\%$ recovery on seen domains and from $0.13\%$ to $70.84\%$ on held-out families**—nearly matching Condition B (`conv_icl` + `ridge_with_anc` at $75.96\%$ / $74.30\%$)!
   - However, on **5-rule sequential continual learning** (where all 5 tasks have non-zero targets $D_t \neq 0$ and must share weights), outer-product methods collapse ($-0.14\%$ to $30.28\%$), whereas **Full Meta-Ridge (`Condition D`) achieves $99.08\%$ final recovery** (vs $80.17\%$ for `Meta-Ridge Stop-Grad` and $63.85\%$ for `Meta-Ridge No-Anchors`), confirming that differentiating through $(X X^\top + \lambda I)^{-1}$ is genuinely critical for multi-task sequential weight sharing.

---

## 2. Detailed Audit by Investigation Topic

### 2.1 Training/Test Contamination & Duplicate Examples

We executed an automated exact-match and token-Jaccard audit across every JSON dataset in `continual-learning/`:

| Dataset | $N_{\text{train}}$ (Unique) | $N_{\text{test}}$ (Unique) | Exact Train–Test Overlap | Stripped-Prompt Jaccard $\ge 0.7$ | Audit Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `domains/cryo` (`train.json` / `train_sleep60.json`) | $15$ ($15$) / $60$ ($60$) | $10$ ($10$) | $0$ | $0 / 10$ (max $0.370$) | No text overlap, but **all 12 train & 2 test items per scenario share the exact same 1-paragraph physical principle (`anchor`)** and test the same 5–7 keyword markers. |
| `benchmarks/trace_8task` (`train_60` / `train_200`) | $480$ ($470$) / $1600$ ($1517$) | $320$ ($320$) | $0$ | $55 / 320$ (`tr60`), $77 / 320$ (`tr200`) | **Contains within-train exact duplicates** (`numglue_cm` has $7$ duplicates in `train_60` and **$62$ duplicates out of $200$** in `train_200`; `numglue_ds` has $12$ duplicates in `train_200`) and **near-duplicate template clones** in `scienceqa` and `numglue_ds`. |
| `benchmarks/cl_5task` (`train_60` / `train_200`) | $300$ ($294$) / $1000$ ($980$) | $250$ ($245$) | $0$ | $1 / 250$ (`tr60`), $2 / 250$ (`tr200`) | **Contains within-train and within-test exact duplicates in `yahoo`** ($6$ duplicate train items in `train_60`, $20$ in `train_200`, and $5$ duplicate test items in `test.json`). |

**Key Evidence & Citations:**
- In `continual-learning/benchmarks/build_benchmarks.py` (lines 129–139 and 215–218), raw HuggingFace splits from `peiyugeorgia/sdft-cl-datasets` are shuffled and sliced without deduplicating `prompt` strings.
- In `TRACE-8` `scienceqa`, `scienceqa_test_004` (*`"Speak of the devil!" Becky declared when Dirk strolled into the room.`*) is an identical template clone of `scienceqa_train_005` (*`"Speak of the devil!" Rachel declared when Felix strolled into the room.`*), differing only in proper names and swapped A/B option order, with the **exact same multi-sentence explanation target**.
- In `TRACE-8` `numglue_ds`, $33 / 40$ test questions have Jaccard $\ge 0.7$ with `train_60` because the dataset consists of narrow stoichiometric templates (*`"What is the molecular weight of a compound having 1 Ba and 2 I"`* vs *`"1 Ca and 2 H"`*).

---

### 2.2 Hindsight Teacher Information (`Privileged Reference Target`) & Evaluation Leakage

We traced every occurrence of hindsight grounding and teacher target construction across both repositories:

1. **Hindsight Grounding in `src/benchmarks/run_benchmarks.py` (lines 967–970):**
   ```967:970:continual-learning/benchmarks/run_benchmarks.py
            teacher_anchor = (
                f"{ex['anchor']}\nPrivileged Reference Target: {ex['expert_reply'][:120]}"
                if is_calibrated
                else ex["anchor"]
            )
   ```
   - **Does it leak into test prompts?** No. At evaluation time (`_evaluate_stage`, lines 625–725), `peft_model` generates autonomously from `ex["question"]` alone (`anchor=None`).
   - **What confounder does it create?**
     1. **Asymmetry between `uncalibrated` and `calibrated` methods:** In `run_benchmarks.py` (line 969), `Privileged Reference Target` is ONLY given to `is_calibrated` methods (`seq_rep_align_nullspace_calibrated`, `seq_rep_align_neurogenesis_calibrated`, and `cls_sleep_consolidation`), NOT to `seq_rep_align_nullspace` or `seq_rep_align_neurogenesis`! Thus, the reported gain of "Calibrated Readout" (`47.20 -> 48.73` on 4B, `50.84 -> 54.83` on 8B, `58.67 -> 61.60` on 32B) confounds **two changes made simultaneously**: (a) unlocking the top 2 layers (`L34–35` / `L62–63`) + a 2-stage loss weight curriculum (lines 1211–1215), and (b) giving the Teacher the ground-truth answer `ex['expert_reply'][:120]` in its system prompt!
     2. **Inconsistency of `Teacher ICL` Upper Bound:** `evaluate_static_baselines` (`run_benchmarks.py`, lines 827–834) evaluates the Teacher *without* `Privileged Reference Target`. Thus, the Student is aligned toward a Hindsight Oracle Teacher that knows the exact ground-truth label on every training example, while `Teacher ICL` is evaluated without hindsight—explaining why Student accuracy exceeds `Teacher ICL` (calling this $>100\%$ "teacher-gap recovery" is misleading when the training teacher had privileged label access that the test-time teacher lacked).

2. **Severe Evaluation Leakage in `continual-learning/cl_bench/run_cl_bench.py` (`database_exploration`, lines 1100–1205):**
   ```1100:1136:continual-learning/cl_bench/run_cl_bench.py
        elif task_name == "database_exploration":
            last_q = task._question_history[-1]
            q_idx = len(task._question_history) - 1
            q_dict = task.instances[q_idx]
            if "NOTICE: The live database schema" in query.prompt or q_idx >= 20:
                db_post_drift_detected = True

            # Record empirical schema discoveries from the completed question
            direct_sql = " ".join(str(q_dict.get("sql", "")).split())
            tables_used = ", ".join(q_dict.get("tables_involved", []))
   ...
            db_discovered_notes.append(
                f"Q{instance_counter} ({tables_used}): SQL=`{direct_sql}` -> Answer=`{last_q['ground_truth']}`"
            )
            icl_history.append(f"{schema_note}\nRecent Solved Examples:\n" + "\n".join(db_discovered_notes[-5:]))
            if uses_notepad:
                notepad_text = schema_note + "\n" + "\n".join(db_discovered_notes[-3:])

            target_json = json.dumps({"action": "QUERY", "content": direct_sql})
   ```
   - **What is wrong here?** In the official `Continual Learning Bench` (`DatabaseExploration`), when an agent finishes question $t$ (whether it got the answer right or wrong, or failed to find the right table), the environment **does NOT reveal the ground-truth SQL query `q_dict["sql"]` or `last_q["ground_truth"]`**, nor does it hand the agent a human-authored `schema_note` explaining that `items_g2` uses `prc_v2` in integer cents!
   - By reading `task.instances[q_idx]["sql"]` and `last_q["ground_truth"]` after each instance and stuffing them into `icl_history`, `notepad_text`, and `target_json` (plus forcing a hard-coded branch spawn `force_drift_spawn = (task_name == "database_exploration" and db_post_drift_detected and len(neuro_branches) == 1)` at line 948), **all adaptive methods in `run_cl_bench.py` on `database_exploration` receive privileged oracle hindsight supervision and hand-coded schema cheatsheets after every question**.
   - Furthermore, at inference time on `database_exploration` (lines 1034–1051), a hard-coded regex wrapper intercepts the model's output: if a previous SQL query returned a table cell and the model tries to `QUERY` again, the wrapper overrides the model's action to `ANSWER` with the extracted cell (`cell_val = obs_lines[-1].split("|")[-1].strip()`).

3. **Hand-Crafted Heuristics in `exploitable_poker` and `blind_spectrum_monitoring` (`run_cl_bench.py`):**
   - In `blind_spectrum_monitoring` (`EmpiricalBSMTracker`, lines 208–290), a hand-written Python clustering algorithm tracks peaks across scans, snaps bandwidths (`15.0 if c["mean_width"] >= 10.0 else 5.0`), filters single-hit false alarms, and formats the complete transmitter table into `notepad_text` and `target_json`. Moreover, if the LLM's JSON output fails to parse (`_parse_bsm_action`, lines 196–205), the parser falls back to returning `current_peaks` directly (`r = 0.2194` stateless baseline).
   - In `exploitable_poker` (`EmpiricalPokerTracker`, lines 348–472), a Python state tracker counts opponent fold/call/raise frequencies over a 6-hand window, classifies the opponent into `fit_or_fold`, `loose_aggressive`, or `calling_station`, and injects explicit hand-written poker strategy instructions (`advice`) into `notepad_text` and `teacher_train_prompt`.
   - **Implication:** The CL-Bench results measure how well Qwen3 follows/distills **hand-engineered Python domain trackers** (and oracle SQL in `database_exploration`), *not* autonomous continual discovery by the LLM alone.

---

### 2.3 Hyperparameter, Layer, and Checkpoint Selection on Test Sets

We checked every script in both directories for validation splits:

- **Zero validation sets exist in `src/` or `experiments/exp1..exp5`:**
  - `domains/cryo/data/` has only `train.json` ($15$), `train_sleep60.json` ($60$), and `test.json` ($10$).
  - `benchmarks/data/trace_8task/` and `cl_5task/` have only `train_60.json`, `train_200.json`, and `test.json`.
- **Direct tuning and selection on `test.json`:**
  1. **Layer Split Sweeps (`L6, L12, L18, L24, L30`):** In `domains/cryo/verify_suite.py`, the 5 cutoff layers are evaluated directly on `test.json` ($N=10$), and the best test layer (`L24` for Cryo) is reported as the "Optimal Uncalibrated Split Depth" in `reports/rep_alignment_overview.md` (Section 3).
  2. **Exp 3 & Exp 5 Hyperparameter Sweeps on Test Set:**
     - In `exp3_analytical_consolidation.py` (lines 971–1025), the ridge penalty $\lambda_{\text{rel}} \in \{10^{-3}, 10^{-2}, 10^{-1}, 1.0, 5.0, 20.0\}$ and general-anchor weight $\beta \in \{0, 0.25, 1.0, 5.0, 20.0\}$ are swept directly on `test_examples`.
     - In `exp5_functional_sensitivity.py` (lines 345–441), `epsilon` is swept across $\{10^{-3}, 10^{-2}, 0.05, 0.1, 0.5, 1.0, 10.0\}$ directly on the 25 held-out `agnews` test examples, and lines 432–441 explicitly pick the maximum test score:
       ```432:441:analytical-consolidation/exp5_functional_sensitivity.py
       best_kl_q = max(epsilon_sweep_kl_q10_a8.values(), key=lambda r: (r["heldout_score"], -r["general_control_kl_drift"]))
       ```

---

### 2.4 Evaluation Set Sizes ($N_{\text{eval}}$) and Granularity Noise

Small evaluation sets create severe quantization noise across multiple experiments:

| Experiment / Benchmark | Task / Testbed | $N_{\text{eval}}$ | Single-Item Granularity ($\Delta\%$) | Impact on Reported Claims |
| :--- | :--- | :---: | :---: | :--- |
| **Exp 1, 3, 4** | `Cryo S2` (or per-stage `Cryo-5`) | **$2$ questions** ($12$ markers) | **$8.33\%$ score** ($13.7\%$–$31.6\%$ recovery) | In Exp 3 (`cryo_s2`), `answer_only` gets $30.95\%$ vs `base` $23.81\%$ — a difference of **less than 1 keyword marker** across 2 questions! |
| **Exp 3** | `cryo_all5` (`exp3_analytical_consolidation.py`, line 756) | **$5$ questions** (`test[::2]`) | **$3.33\%$ score** | Downsampled from 10 to 5 questions (1 per principle). |
| **Exp 1, 2, 4, Cryo Verify** | `Cryo All-5` | **$10$ questions** ($2$/principle) | **$1.67\%$–$2.0\%$ score** | Only 2 test items per physical principle. |
| **Exp 2** | `cl5_agnews` (`exp2_local_linearity.py`, line 372) | **$12$ questions** | **$8.33\%$ agreement** | 12 items used for top-1 linear agreement. |
| **Exp 4 Phase D** | `CL-5` sequential stream (`exp4_sequential_continual.py`, line 492) | **$10$ questions/task** ($50$ total) | **$10.0\%$ per task** ($2.0\%$ macro) | A single flipped prediction changes task accuracy by $10\%$ and forgetting by $10\%$! |
| **Exp 1, 3, 4B/C, 5** | `cl5_agnews` / `trace_numglue_cm` / `trace_c_stance` | **$20$–$25$ questions** | **$4.0\%$–$5.0\%$ accuracy** | In Exp 5 (`agnews`, $N_{\text{eval}}=25$, gap $= 24\%$), 1 item $= 4.0\%$ accuracy $= 16.67\%$ teacher-gap recovery! The difference between $76\%$ (`H_KL`) and $80\%$ (`H_logit`) is **1 test example**. |
| **Suite 1 (`run_benchmarks.py`)** | `TRACE-8` ($40$/task) & `CL-5` ($50$/task) | **$320$ & $250$ questions** | **$2.5\%$ & $2.0\%$ per task** ($0.31\%$ & $0.40\%$ macro) | Reasonably powered at the macro level, though single-seed. |

---

### 2.5 Supervision, Parameter Count, Layer Access, and Compute Budget Asymmetries

Comparing our methods against baselines in `continual-learning/benchmarks/run_benchmarks.py` and `exp3`/`exp4`/`exp5` reveals substantial asymmetries:

| Method | Supervision Signal | Trainable Modules & Layers (`36L` / `64L`) | LoRA Rank ($r$) & Total Adapter Params (`4B`) | Replay / Control Regularization | Backward Passes / Task ($N=60$, $6$ ep) |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`Seq-SFT Full`** | Ground-truth tokens $y$ | `q,k,v,o_proj` on `L0–35` (`36` layers) | $r=16$ ($1\times$ shared adapter) | **None** ($0$ exemplars, $0$ controls) | $360$ ($1$ pass/step) |
| **`SLoRA-Pre`** | Ground-truth tokens $y$ + $\theta_0$ SVD | `q,k,v,o_proj` on `L0–35` (`36` layers, folded into $W_0$) | $r=16$ folded into $W_0$ | **None** ($0$ exemplars, $0$ controls) | $360$ + SVD fold |
| **`O-LoRA`** | Ground-truth tokens $y$ + $\sum \|A_i A_t^\top\|_F^2$ | `q,k,v,o_proj` on `L0–35` (`36` layers $\times T$ adapters) | **$r=4$ per task** ($4\times$ smaller rank than `Seq-SFT`!), scaled by $1/\sqrt{T}$ at test | **None** ($0$ exemplars, $0$ controls) | $360$ |
| **`Ours: Rep-Align + Null-Space SVD`** | Ground-truth tokens $y$ **+ Prompted Teacher states $h_{16,20,24}$** | `q,k,v,o_proj` on `L0–24` (`25` layers) | $r=16$ ($1\times$ shared adapter) + **saved SVD bases ($36$ cols/layer)** | **$10$ control prompts (every step) + $2$ past exemplars/task (every step)** | **$1,080$** ($3$ forward/backward passes per step: main + control + exemplar!) |
| **`Ours: Rep-Align + Neurogenesis`** | Ground-truth tokens $y$ **+ Prompted Teacher states $h_{16,20,24}$** | `q,k,v,o_proj` on `L0–24` (`25` layers $\times T$ branches) | $r=4$ per task ($T$ isolated branches) + router prototypes | **$10$ control prompts (every step)** | **$720$** ($2$ forward/backward passes per step: main + control) |
| **`Ours: Neurogenesis Calibrated`** | Ground-truth tokens $y$ **+ Hindsight Oracle Teacher states $h_{16,20,24}$** | `q,k,v,o_proj` on `L0–24 + L34–35` (`27` layers $\times T$ branches) | **$r=8$ per task** ($2\times$ rank of `O-LoRA`, $T$ isolated branches) | **$10$ control prompts (every step)** | **$720$** ($2$ forward/backward passes per step) + Teacher caching |

**Critical Fairness Takeaways:**
1. **`Rep-Align + Null-Space` uses $3\times$ the gradient compute per step** ($3$ forward-backward passes: task example + control replay + past-task exemplar replay) plus Teacher hidden-state pre-caching, and stores raw past-task exemplars (`past_task_exemplars`), whereas `Seq-SFT`, `SLoRA-Pre`, and `O-LoRA` are run strictly exemplar-free and control-free.
2. **`O-LoRA` was handicapped in three ways:** (a) rank $r=4$ instead of $r=8$ or $r=16$, (b) non-standard $1/\sqrt{T}$ inference attenuation (`run_benchmarks.py`, line 711) which shrinks earlier task adapters as $T$ grows, and (c) no control replay.
3. **In `Exp 5` (`exp5_functional_sensitivity.py`), "0 optimizer steps" $\neq$ "0 backward passes":** Estimating $H_{\text{KL}}$ and $H_{\text{logit}}$ on $N=30$ examples requires **$240$ Vector-Jacobian Product (`torch.autograd.grad`) backward passes** through upper layers `L25–35` (`6.38s`), which is identical in backward-pass count to 8 epochs of gradient descent (`240` backward passes)!

---

### 2.6 Activation Alignment & Analytical Weight Application Mechanics

We verified the exact mechanics of activation alignment and weight injection in `exp1`–`exp5`:

1. **Right-Aligned Token Correspondence (`exp1_causal_sufficiency.py`, lines 43–142):**
   - `build_aligned_chat_pair` formats the Student prompt (`system_base` + user `question`) and Teacher prompt (`system_base + anchor + fewshot` + user `question`).
   - Because chat templates are identical on the final user turn + assistant header, the last `question_turn_len` tokens of `s_pack["prompt_ids"]` and `t_pack["prompt_ids"]` are **token-for-token identical** (verified by `assert s_pack["prompt_ids"][-q_len:] == t_pack["prompt_ids"][-q_len:]` at line 350).
2. **Residual Stream vs. Module Output Target (`D_res` vs `D_mod` in `exp3_analytical_consolidation.py`, lines 274–375):**
   - At layer $L$ (e.g., `L20` or `L24`), the transformer block computes:
     $$h_{\text{mid}}^{(L)} = h^{(L-1)} + \text{Attn}^{(L)}(\text{LN}_1(h^{(L-1)})), \quad h^{(L)} = h_{\text{mid}}^{(L)} + W_{\text{down}}^{(L)} x_{\text{mlp}}^{(L)}$$
   - When collecting activations on `block.mlp.down_proj`, `x_s` is the Student's MLP intermediate activation $x_{\text{mlp}, S}^{(L)} \in \mathbb{R}^{9728}$ (`d_in = 9728` on Qwen3-4B), `a_s = W_down x_s` is the MLP output (`d_out = 2560`), and `h_s` is the post-block residual state $h_S^{(L)}$.
   - **Why does `D_res = h_t - h_s` vastly outperform `D_mod = a_t - a_s` (`80.0%` vs `64.0%` on AG News, `40.0%` vs `10.0%` on NumGLUE-cm at `L20 o_proj`)?**
     Because the Teacher's shift $h_T^{(L)} - h_S^{(L)}$ has accumulated across all layers $0 \dots L$ in the residual stream (`h_mid`), whereas `a_t - a_s` is only the single-layer MLP increment at layer $L$! When we modify *only* a single module (`L24 down_proj`) in the unprompted Student (whose $h_{\text{mid}, S}^{(L)} = h_{\text{mid}, \text{base}}^{(L)}$ lacks the upstream shifts from layers $0 \dots L-1$), setting the target of `L24 down_proj` to `D_res = h_t - h_s` forces that single linear module to **supply the entire cumulative multi-layer residual shift $h_T^{(L)} - h_S^{(L)}$ in one shot**.
   - **Injecting $\Delta W$ into weights (`AnalyticalWeightContext`, lines 413–439):**
     `mod.weight.data.add_(dw)` directly adds $\Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ to `model.model.layers[l_idx].mlp.down_proj.weight` (or `self_attn.o_proj.weight`).

---

### 2.7 Generalization vs. Interpolation in Analytical Solutions (Exp 3–7)

Does analytical ridge regression generalize to unseen inputs or merely interpolate training activations?

1. **Geometric Generalization vs. Functional Readout:**
   - On **training activations** (`AG News`, $N=30, M=410$, $\lambda_{\text{rel}}=1.0$), unconstrained ridge achieves relative Frobenius error $0.2408$ and shift cosine **$0.9743$**.
   - On **unseen held-out test activations**, it achieves relative Frobenius error $0.3619$ and shift cosine **$0.9373$** (`exp3_analytical_consolidation.json`, line 174), and raises AG News accuracy from $60.0\% \to 80.0\%$ (Teacher $= 84.0\%$). Thus, for short-output classification where the class decision is linearly separable from the final prompt token's mid-layer shift, the linear mapping $\Delta W x_{\text{test}} \approx d_{\text{test}}$ **genuinely generalizes to unseen test prompts**.
2. **Where Analytical Consolidation Fails (and Why):**
   - **Failure 1 — Low-Rank Compression Without Functional Weighting:** Truncating $\Delta W$ to rank $r=8$ via standard Reduced-Rank Ridge Regression (`rank_8_rrr`) drops held-out shift cosine to $0.3874$ (full trajectory) / $0.7260$ (`q10_a8`) and drops AG News accuracy to **$56.0\%$–$64.0\%$** (near base $60.0\%$). Why? Because the teacher shift matrix $D$ has effective rank $870.6$ (`top-8` energy is only $50.5\%$), and standard Euclidean RRR wastes its 8 directions on high-variance nuisance directions in $\mathbb{R}^{2560}$ that have only **$0.83\%$–$0.94\%$ overlap** with the top-16 functional sensitivity eigenvectors of $H_{\text{KL}}$ (`exp5_functional_sensitivity.json`, line 58)!
   - **Failure 2 — Open-Ended Multi-Sentence Generation (`Cryo`):** On `Cryo S2` and `Cryo All-5`, even unconstrained full-rank analytical ridge (`rank = 1802`) achieves **$0.0\%$ to $5.26\%$ recovery** ($23.81\% \to 25.0\%$ vs Teacher $46.43\%$). Why?
     1. In `Cryo S2`, held-out geometric reconstruction error is **$0.7581$–$0.8963$** (shift cosine $0.58$–$0.68$), because open-ended physical reasoning across diverse sentence positions does not lie in a low-dimensional linear subspace of a single layer's `down_proj` inputs.
     2. Worse, during autoregressive decoding of a 100-token explanation, adding a static linear map $\Delta W x_t$ with Frobenius norm $\|\Delta W\|_F = 50.97$ at `L24` perturbs every generated token, causing target NLL (`5.80`) and answer KL (`1.49`) to remain far from the Teacher (`4.98`).
   - **Failure 3 — Severe Regularization Sensitivity on `NumGLUE-cm`:** In `Exp 3` (`trace_numglue_cm`, `all_question`, line 2605), the heuristic $\lambda = 1.0 \cdot \text{tr}(X X^\top)/d_{\text{in}}$ yields $\|\Delta W\|_F = 207.89$ and spectral norm $203.74$, achieving $35.0\%$ score (matching Teacher $35.0\%$, Base $0.0\%$) but causing **severe collateral damage (`general_control_kl_drift = 0.3081`)** and held-out relative Frobenius error $1.0371$. Under `q10_a8`, `NumGLUE-cm` only reaches $10.0\%$ ($15.0\%$ at `L20 down_proj`, $40.0\%$ at `L20 o_proj` with KL drift $0.3008$).

---

### 2.8 General-Control KL Drift vs. Actual Preserved General Intelligence

Across the entire repository, "general capability preservation" is measured solely by `general_control_kl_div` — the token-level KL divergence $\text{KL}(P_{\text{base}} \,\|\, P_{\text{model}})$ on a tiny set of control prompts:
- In `TRACE-8` and `CL-5` (`build_benchmarks.py`, lines 42–84): **only $8$ short prompts** (`2` grade-school math word problems, `2` short science/econ questions, `1` valid-parentheses Python function, `3` short LIMA prompts). In `Exp 4 Phase D`, this is sliced further to **only $6$ prompts** (`test_raw.get("heldout_controls", [])[:6]`, line 500).
- In `CL-Bench` (`run_cl_bench.py`, lines 47–52): **only $4$ one-line prompts** (Earth seasons, `3x + 7 = 22`, reverse a list in Python, TCP vs UDP).
- In `Cryo` (`build_data.py`): **$5$ near-domain + $5$ far-domain prompts**.

**Two Major Flaws with Overstating Control KL:**
1. **In Routed Methods (`Neurogenesis`), `0.0000` KL is an Artifact of the Domain Gate Bypass:**
   In `run_benchmarks.py` (lines 594–601, 746–748) and `continual_5night.py` (lines 163–171, 323–326), before evaluating a control prompt, `route_benchmark_question(..., check_domain_gate=True)` checks if `domain_proj < domain_midpoint`. Because `domain_arrow = normalize(center_last - ctrl_mean)` is explicitly constructed using the control prompts' mean vector `ctrl_mean`, held-out control prompts fall on the `ctrl_mean` side of the hyperplane, causing `selected_adapter = None` and **completely disabling all LoRA adapters (`with peft_model.disable_adapter()`)**!
   - When adapters are disabled, $P_{\text{model}} \equiv P_{\text{base}}$ by identity, so $\text{KL}(P_{\text{base}} \,\|\, P_{\text{base}}) = 0.0000$!
   - Crucially, during **task evaluation** (`run_benchmarks.py`, line 675), the domain gate is **turned off (`check_domain_gate=False`)**! And if a general prompt ever crosses the 1D hyperplane (e.g., on `TRACE-8`, where `general_domain_gate_bypass_pct` is $<100\%$, giving KL $= 0.0309$–$0.0375$), the adapter fires and alters behavior.
2. **Low KL on 6–8 Teacher-Forced Prompts Does Not Measure Multi-Step Reasoning Accuracy:**
   Computing mean token KL under teacher forcing on the base model's greedy continuation of `"Solve for x: 3x + 7 = 22"` does not test whether autoregressive generation on MMLU, GSM8K, HumanEval, or IFEval remains intact.

---

## 3. Deep-Dive Audit of Experiment 7 (`exp7_outer_vs_ridge_meta.py`)

### 3.1 Mathematical Proof: Plain Outer-Product is Blind to Zero-Target Anchors

In `analytical-consolidation/exp7_outer_vs_ridge_meta.py` (lines 304–312, 370–376, 442–450), both the Outer-Product and Ridge solvers are called with the concatenated support + anchor matrices:
$$X_c = \begin{bmatrix} X_{\text{supp}} & X_{\text{anc}} \end{bmatrix} \in \mathbb{R}^{d_{\text{in}} \times (n_{\text{supp}} + n_{\text{anc}})}, \quad D_c = \begin{bmatrix} D_{\text{supp}} & \mathbf{0} \end{bmatrix} \in \mathbb{R}^{d_{\text{out}} \times (n_{\text{supp}} + n_{\text{anc}})}$$

Let us compare what the two solvers actually compute:
1. **Plain Outer-Product (`outer_product_update`, lines 46–56):**
   $$\Delta W_{\text{outer}} = \frac{\eta}{n_{\text{supp}} d_{\text{in}}} D_c X_c^\top = \frac{\eta}{n_{\text{supp}} d_{\text{in}}} \left( D_{\text{supp}} X_{\text{supp}}^\top + \mathbf{0} \cdot X_{\text{anc}}^\top \right) = \frac{\eta}{n_{\text{supp}} d_{\text{in}}} D_{\text{supp}} X_{\text{supp}}^\top$$
   **The anchor activations $X_{\text{anc}}$ are multiplied by $\mathbf{0}$ and vanish identically!** Even the denominator uses `n_supp` (not `X_c.shape[1]`). Thus:
   - At test time, `outer_product_update` has **zero mathematical access to $X_{\text{anc}}$**.
   - During meta-training (`Condition C`, lines 304–312), $\nabla_{X_{\text{anc}}} \Delta W_{\text{outer}} = \mathbf{0}$, so `student_anchor_seq` receives **zero gradient**!
2. **Ridge Regression (`ridge_regression_update`, lines 59–73):**
   $$\Delta W_{\text{ridge}} = \left( D_{\text{supp}} X_{\text{supp}}^\top + \mathbf{0} \cdot X_{\text{anc}}^\top \right) \left( X_{\text{supp}} X_{\text{supp}}^\top + X_{\text{anc}} X_{\text{anc}}^\top + \lambda_{\text{abs}} I \right)^{-1}$$
   Here, $X_{\text{anc}} X_{\text{anc}}^\top$ sits inside the inverted covariance matrix, actively suppressing weight updates in the subspace spanned by $X_{\text{anc}}$!

In `validation_campaign/audit_exp7_confounders.py`, we verified this numerically:
- $\|\Delta W_{\text{outer}}([X_{\text{supp}}, X_{\text{anc}}], [D_{\text{supp}}, 0]) - \Delta W_{\text{outer}}(X_{\text{supp}}, D_{\text{supp}})\|_F = \mathbf{0.000000 \times 10^0}$.
- By contrast, for Ridge, $\|\Delta W_{\text{ridge\_with\_anc}} - \Delta W_{\text{ridge\_no\_anc}}\|_F = \mathbf{0.971828}$, and adding $X_{\text{anc}}$ cuts anchor output drift $\|\Delta W X_{\text{anc}}\|_F$ by more than half ($3.872 \to 1.787$).

---

### 3.2 Confounder Isolation Results (`validation_campaign/results/phase0_exp7_audit.json`)

To determine quantitatively how much of Experiment 7's reported advantage comes from **(1) anchor preservation information ($X_{\text{anc}}$)**, **(2) support-example covariance/overlap correction ($(X_{\text{supp}} X_{\text{supp}}^\top + \lambda I)^{-1}$)**, and **(3) meta-training vs. test-time solver choice**, we ran a 6 (Trained Backbones) $\times$ 6 (Test-Time Solvers) factorial audit across all 3 seeds (`42, 137, 2026`).

#### A. Why Did Condition A (`conv_icl` + `outer_plain`) Score $0.08\%$ in Exp 7? (Subspace Energy Audit)
In `TransformerRuleTaskDistribution` (`exp7_outer_vs_ridge_meta.py`, line 160), raw tokens across all domains share a huge common-mode bias (`raw[:, 4:8] = 2.5`). Our subspace energy audit on `conv_icl` revealed:
- **$98.35\%$ ($\pm 0.65\%$) of $X_{\text{supp}}$'s Frobenius energy lies in the single rank-1 principal component (`PC1`) of $X_{\text{anc}}$**!
- **$99.79\%$ ($\pm 0.09\%$) of $X_{\text{supp}}$'s energy lies in the 8D span of $X_{\text{anc}}$**, leaving only **$0.21\%$ residual task-specific energy** orthogonal to $X_{\text{anc}}$.

This explains two critical phenomena:
1. Why `outer_plain` failed completely on `conv_icl` ($0.08\%$ recovery): $D_{\text{supp}} X_{\text{supp}}^\top$ is $98.35\%$ rank-1 common mode, which blasts unrelated domains (`student_prot_seq`) with huge interference unless $\eta$ is shrunk to $0.05$.
2. Why **unrescaled** full null-space projection $\Delta W_{\text{outer}}(I - P_{\text{anc}})$ (`outer_anc_proj_raw`) only gets $0.29\%$: because $I - P_{\text{anc}}$ removes $99.79\%$ of $X_{\text{supp}}$'s norm, shrinking $\Delta W$ by $500\times$!
3. **What happens when we renormalize by the residual energy $\|(I - P_{\text{anc}}) X_{\text{supp}}\|_F^2$?**
   - Projecting out the full 8D anchor span (`outer_anc_proj_normed`) raises `conv_icl` outer-product recovery from **$0.08\% \to 30.03\%$** (because 8 random anchors also accidentally overlap with 4 dimensions of the 8-domain space).
   - Projecting out the **rank-1 anchor common mode (`PC1` of $X_{\text{anc}}$, `outer_anc_pc1_normed`)** raises `conv_icl` outer-product recovery from **$0.08\% \to 73.47\%$ on seen domains and $0.13\% \to 70.84\%$ on held-out families**—closing **96.7%** of the gap to Condition B (`conv_icl` + `ridge_with_anc` at $75.96\%$ / $74.30\%$)!

#### B. Complete 6 $\times$ 6 Factorial Table (3-Seed Mean $\pm$ 95% CI)

| Trained Backbone \ Test Solver | `(a) outer_plain` (No $X_{\text{anc}}$) | `(b1) outer_anc_proj_raw` ($k=8$ unscaled) | `(b2) outer_anc_proj_normed` ($k=8$ normed) | `(b3) outer_anc_pc1_normed` ($k=1$ PC1 normed) | `(c) ridge_no_anc` (Support cov only) | `(d) ridge_with_anc` (Supp + Anchor cov) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `conv_icl` (Cond A / B)**<br>*Seen Domains Rec %*<br>*Held-Out Rec %*<br>*Seen Interf MSE* | `0.08%` ($\pm 0.26$)<br>`0.13%` ($\pm 0.24$)<br>`0.0056` | `0.29%` ($\pm 0.14$)<br>`0.23%` ($\pm 0.08$)<br>`0.0000` | `30.03%` ($\pm 14.07$)<br>`25.43%` ($\pm 6.46$)<br>`0.3490` | **`73.47%`** ($\pm 5.29$)<br>**`70.84%`** ($\pm 7.83$)<br>`1.0111` | **`88.38%`** ($\pm 1.24$)<br>**`87.25%`** ($\pm 1.72$)<br>`1.6403` | **`75.96%`** ($\pm 7.89$)<br>**`74.30%`** ($\pm 8.76$)<br>`0.9205` |
| **2. `meta_outer_plain` (Cond C)**<br>*Seen Domains Rec %*<br>*Held-Out Rec %*<br>*Seen Interf MSE* | **`77.83%`** ($\pm 3.89$)<br>**`72.98%`** ($\pm 6.68$)<br>`0.9005` | `6.39%` ($\pm 4.30$)<br>`4.35%` ($\pm 3.31$)<br>`0.0080` | `44.53%` ($\pm 3.63$)<br>`42.96%` ($\pm 4.91$)<br>`0.3751` | `21.10%` ($\pm 7.86$)<br>`25.33%` ($\pm 8.81$)<br>`1.2587` | **`94.86%`** ($\pm 1.66$)<br>**`91.84%`** ($\pm 1.77$)<br>`1.1763` | **`84.88%`** ($\pm 1.48$)<br>**`84.94%`** ($\pm 3.55$)<br>`0.7562` |
| **3. `meta_outer_proj` ($k=8$ normed)**<br>*Seen Domains Rec %*<br>*Held-Out Rec %*<br>*Seen Interf MSE* | `0.07%` ($\pm 0.16$)<br>`0.06%` ($\pm 0.13$)<br>`0.0061` | `2.60%` ($\pm 1.15$)<br>`0.95%` ($\pm 0.72$)<br>`0.0005` | **`104.93%`** ($\pm 2.49$)<br>`61.52%` ($\pm 4.86$)<br>`0.2339` | `83.97%` ($\pm 7.21$)<br>`74.47%` ($\pm 7.50$)<br>`0.8753` | `104.14%` ($\pm 1.88$)<br>`99.93%` ($\pm 5.20$)<br>`1.5269` | **`108.44%`** ($\pm 3.92$)<br>**`98.34%`** ($\pm 6.46$)<br>`0.4136` |
| **4. `meta_ridge_no_anc`**<br>*Seen Domains Rec %*<br>*Held-Out Rec %*<br>*Seen Interf MSE* | `1.12%` ($\pm 1.69$)<br>`0.67%` ($\pm 1.14$)<br>`0.0155` | `1.59%` ($\pm 2.13$)<br>`0.58%` ($\pm 0.87$)<br>`0.0003` | `51.68%` ($\pm 13.71$)<br>`38.12%` ($\pm 5.14$)<br>`0.3435` | `83.34%` ($\pm 4.54$)<br>`75.23%` ($\pm 4.30$)<br>`0.9035` | **`102.29%`** ($\pm 0.50$)<br>**`101.52%`** ($\pm 2.86$)<br>`0.8661` | `93.91%` ($\pm 2.27$)<br>`89.94%` ($\pm 1.97$)<br>`0.4140` |
| **5. `meta_ridge_stopgrad` (Stop Inv)**<br>*Seen Domains Rec %*<br>*Held-Out Rec %*<br>*Seen Interf MSE* | `56.08%` ($\pm 12.16$)<br>`52.71%` ($\pm 17.85$)<br>`0.7817` | `25.81%` ($\pm 9.95$)<br>`19.99%` ($\pm 9.15$)<br>`0.0320` | `78.57%` ($\pm 5.01$)<br>`68.76%` ($\pm 6.13$)<br>`0.1932` | `66.13%` ($\pm 15.16$)<br>`64.32%` ($\pm 14.37$)<br>`0.6257` | `93.58%` ($\pm 2.09$)<br>`91.68%` ($\pm 2.91$)<br>`0.5764` | `90.05%` ($\pm 3.31$)<br>`84.66%` ($\pm 4.90$)<br>`0.2714` |
| **6. `meta_ridge_full` (Cond D)**<br>*Seen Domains Rec %*<br>*Held-Out Rec %*<br>*Seen Interf MSE* | `18.16%` ($\pm 10.13$)<br>`16.19%` ($\pm 9.75$)<br>`0.1798` | `17.03%` ($\pm 12.01$)<br>`5.22%` ($\pm 4.74$)<br>`0.0091` | `80.12%` ($\pm 6.89$)<br>`68.13%` ($\pm 11.49$)<br>`0.1653` | `47.18%` ($\pm 20.69$)<br>`54.48%` ($\pm 20.24$)<br>`0.5204` | **`102.55%`** ($\pm 0.56$)<br>**`100.63%`** ($\pm 1.38$)<br>`0.7501` | **`102.27%`** ($\pm 0.49$)<br>**`95.81%`** ($\pm 5.15$)<br>**`0.2413`** |

#### C. Quantitative Attribution of the Reported Advantage in Exp 7

1. **Why did Condition B (`conv_icl` + `ridge_with_anc`, $75.96\%$) beat Condition A (`conv_icl` + `outer_plain`, $0.08\%$) by $+75.88\%$?**
   - **Common-mode suppression accounts for $96.7\%$ of the gain ($+73.39\%$ out of $+75.88\%$):** Removing just the 1D common-mode direction (`outer_anc_pc1_normed`) without any within-task covariance inversion jumps `conv_icl` from $0.08\% \to 73.47\%$!
   - **Within-task support covariance inversion $(X_{\text{supp}} X_{\text{supp}}^\top + \lambda I)^{-1}$ without anchors (`ridge_no_anc`) achieves $88.38\%$** (an additional $+14.91\%$ over `outer_anc_pc1_normed` by whitening the $\rho=0.70$ correlated latent features $z$, plus automatic common-mode downweighting via the leading eigenvalue of $X_{\text{supp}} X_{\text{supp}}^\top$).
   - **Adding $X_{\text{anc}}$ to Ridge (`ridge_with_anc` vs `ridge_no_anc`) actually trades $-12.42\%$ query recovery ($88.38\% \to 75.96\%$) in exchange for cutting unrelated-domain interference by $43.9\%$ ($1.6403 \to 0.9205$ MSE)!**

2. **Why did Condition D (`meta_ridge_full` + `ridge_with_anc`, $102.27\%$ seen / $95.81\%$ held-out) beat Condition C (`meta_outer_plain` + `outer_plain`, $77.83\%$ seen / $72.98\%$ held-out) by $+24.44\%$ seen / $+22.83\%$ held-out?**
   - **Step 1 — Test-Time Solver Upgrade (`Cross_C` vs `Cond_C`):** Keeping the exact `meta_outer_plain` backbone and simply switching the test-time solver from `outer_plain` to `ridge_with_anc` (`Cross_C`) jumps recovery by **$+7.05\%$ on seen domains ($77.83\% \to 84.88\%$) and $+11.96\%$ on held-out families ($72.98\% \to 84.94\%$)** while simultaneously reducing interference ($0.9005 \to 0.7562$ seen, $0.8685 \to 0.5407$ held-out). Thus, **30% to 52% of the `Cond D - Cond C` gap is purely the test-time ridge solver**, not meta-training!
   - **Step 2 — Meta-Training With Ridge Stop-Grad vs. Meta-Outer ($+5.17\%$ seen, $-0.28\%$ held-out):** Training with `meta_ridge_stopgrad` (where gradients only flow through $D X^\top$ while $(X X^\top + \lambda I)^{-1}$ is detached) reaches $90.05\%$ seen / $84.66\%$ held-out and cuts interference nearly in half ($0.7562 \to 0.2714$).
   - **Step 3 — Differentiating Through the Matrix Inverse $(X X^\top + \lambda I)^{-1}$ (`meta_ridge_full` vs `meta_ridge_stopgrad`):** Unfreezing the meta-gradient through the matrix inverse adds **`+12.22%` on seen domains ($90.05\% \to 102.27\%$) and `+11.15%` on held-out families ($84.66\% \to 95.81\%$)** while achieving the lowest interference ($0.2413$).
   - **Step 4 — Role of Anchors During Ridge Meta-Training (`meta_ridge_full` vs `meta_ridge_no_anc`):** If `meta_ridge` is trained *without* $X_{\text{anc}}$ in the inner solver (`meta_ridge_no_anc`), it achieves $102.29\%$ when tested without anchors (`ridge_no_anc`, but with $3.6\times$ higher interference $0.8661$), and drops to $93.91\%$ seen / $89.94\%$ held-out when tested with `ridge_with_anc` (a **$-8.36\%$ seen / $-5.87\%$ held-out penalty** compared to `meta_ridge_full`).
   - **Step 5 — What if `meta_outer` is given Energy-Normalized Anchor Projection during Meta-Training (`meta_outer_proj`)?**
     When `meta_outer` is meta-trained through `outer_anc_proj_normed` ($k=8$ QR projection), it learns to place $D_{\text{supp}}$ and $X_{\text{perp}}$ in the orthogonal complement on *seen* domains ($104.93\%$ recovery, $0.2339$ interference), **but overfits to the seen domain subspace and drops to $61.52\%$ on held-out domains** (whereas `meta_ridge_full` generalizes to $95.81\%$ on held-out domains)!

3. **5-Rule Sequential Continual Learning (`Section 4D`, No Extra Anchor Tokens Passed):**
   In `evaluate_sequential_5rule_continual` (`exp7_outer_vs_ridge_meta.py`, lines 605–618), only the support activations $(X_1 \dots X_5, D_1 \dots D_5)$ of the 5 tasks are accumulated—**no zero-target anchor tokens $X_{\text{anc}}$ are passed at all**. Here every column has a non-zero target $D_t \neq 0$, so there is zero "anchor blindness" confounder:
   - `conv_icl` + Outer: **$-0.14\%$** | `conv_icl` + Ridge: **$25.18\%$**
   - `meta_outer_plain` + Outer: **$30.28\%$** ($F = +23.23\%$) | `meta_outer_plain` + Ridge: **$53.47\%$** ($F = +14.19\%$)
   - `meta_ridge_no_anc` + Ridge: **$63.85\%$** ($F = +17.68\%$)
   - `meta_ridge_stopgrad` + Ridge: **$80.17\%$** ($F = +5.44\%$)
   - `meta_ridge_full` + Ridge: **`99.08%` ($F = +3.52\%$)**
   This is the cleanest result in Experiment 7: when 5 tasks with non-zero targets must share a single weight matrix, Hebbian outer-product fails ($30.28\%$) because it cannot invert cross-task and within-task feature overlap, whereas full meta-ridge ($99.08\%$) outperforms both stop-grad meta-ridge ($80.17\%$) and no-anchor meta-ridge ($63.85\%$).

---

### 3.3 Are Meta-Training and Evaluation Rule Families in Exp 6 & Exp 7 Genuinely Disjoint?

We inspected `EntangledTaskEnvironment` (`exp6_meta_plasticity.py`, lines 171–254) and `TransformerRuleTaskDistribution` (`exp7_outer_vs_ridge_meta.py`, lines 134–244):

1. **What IS disjoint:**
   - In **Exp 6 (Phase B/C)**: `train_concepts = [0..9]` and `heldout_concepts = [10..14]` use strictly orthogonal 2D subspaces `q[:, 2 + c*2 : 2 + (c+1)*2]` of the $32\times 32$ QR matrix. In **Exp 6 (Phase D)**: `train_domains = [0,1,2,3]` and `heldout_domains = [4,5]` activate disjoint domain-indicator coordinates `q_tok[:, 8 + (dom_idx % 8)]` and `rule_tok[:, 16 + (d_id % 6)]`.
   - In **Exp 7**: `train_domains = [0,1,2,3,4]` and `heldout_domains = [5,6,7]` activate disjoint coordinates `raw[:, 8 + (dom_id % 8)]` (scrambled by `self.scramble`) and `rule_tok[:, 16 + (d_id % 8)]`.
2. **What is NOT disjoint (Shared Structural Template & Pre-Warmup Exposure):**
   - **Pre-Warmup Exposure in Exp 6D and Exp 7:** In `exp6_meta_plasticity.py` (line 609, `domain_pool=[0,1,2,3,4,5]`) and `exp7_outer_vs_ridge_meta.py` (line 259, `all_domains = env.train_domains + env.heldout_domains`), **Phase 1 ICL warmup (450 steps) trains the Transformer on ALL domains (`0..7`), including the held-out domains (`5,6,7`)**, and during Phase 2 meta-training (`exp7_outer_vs_ridge_meta.py`, lines 287, 316, 344), the auxiliary teacher loss `0.4 * F.mse_loss(tq["y_out"], ep_any["y_query"])` **continues to train on `ep_any` sampled from `all_domains` (`0..7`)**! Only the inner consolidation step `ep` is restricted to `train_domains` (`0..4`).
   - **Shared Linear Functional Form:** In both Exp 6D and Exp 7, *every* rule—both seen and held-out—is a linear mapping $y = R z + W_{\text{base}} q$ acting on the **exact same 4 latent feature channels `raw[:, 0:4] = 0.45 * z_corr.T`** with the **exact same $16$ flattening positions `rule_tok1[:16] = R[:, :2].reshape(-1)` and `rule_tok2[:16] = R[:, 2:4].reshape(-1)`**!
   - The "held-out rule structure" in Exp 7 (`heldout_rule_structure=True`, lines 188–190) is simply a **special case (a subset)** of the training rule space where half the entries of $R \in \mathbb{R}^{8 \times 4}$ are masked to zero (`mask = [[1,1,0,0],[0,0,1,1]]`) and the remaining entries are scaled by $1.75\times$. Because a sparse $8 \times 4$ matrix is still an $8 \times 4$ linear matrix encoded in the exact same token slots `0..15`, any linear mechanism that consolidates general dense $R \in \mathbb{R}^{8 \times 4}$ matrices automatically consolidates sparse $R$ matrices! It does **not** test a genuinely novel functional form (e.g., nonlinear, compositional, or differently encoded rules).

---

## 4. Compute & Environment Readiness Audit

We audited the local machine and remote compute environment for Phase 1+ execution:

| Resource | Status & Specification | Notes for Campaign Execution |
| :--- | :--- | :--- |
| **Local Hardware** | Apple M1 (8 cores, 16 GB Unified RAM), macOS `darwin 25.4.0` | Suitable for synthetic/small-model scripts (`Exp 6`, `Exp 7`, `audit_exp7_confounders.py` ran in `128s`–`172s` on CPU), data building, and orchestration. |
| **Local Python Venv** | `.venv/bin/python` (Python `3.12`) | Has `torch==2.15.0` (with **MPS enabled**: `torch.backends.mps.is_available() == True`), `transformers==5.22.1`, `peft==0.21.2`, `accelerate==1.15.0`, `datasets==5.1.0`, `trl==1.17.0`, `numpy==2.5.4`. Managed via `uv`. |
| **Modal GPU CLI** | Authenticated (`~/.modal.toml` present); `modal` (`v1.6.3`) | Configured for `A100-80GB` with persistent volumes `analytical-consolidation-outputs`, `qwen-cl-bench-outputs`, and `qwen-benchmark-outputs`. |

---

## 5. Summary of Required Corrections for Experiments 8–12

1. **Create Strict Validation Splits Before Running Exp 8–12:** Never select $\lambda$, $\eta$, $\beta$, $\epsilon$, layer cutoffs, or token spans on `test.json`. Carve out a dedicated validation split from training/eval pools and freeze all hyperparameters before touching held-out test sets.
2. **Report Fairly Matched Baselines in Exp 8:**
   - Include **Normalized Anchor-Projected Outer-Product** (`outer_anc_proj_normed` and `outer_anc_pc1_normed`) alongside plain outer-product and ridge With/Without anchors.
   - Give gradient-based continual learning baselines (`Seq-SFT`, `O-LoRA`, `SLoRA-Pre`) the **exact same rank $r$, trainable modules, control prompts, and exemplar budget** as our methods, and fix `O-LoRA`'s inference scaling to standard $1.0$ sum.
   - Separate **Hindsight Oracle Teacher** (`Privileged Reference Target` included) from **True In-Context Teacher** (`anchor` + few-shot demonstrations only), and always compute Teacher-gap recovery relative to the *same* Teacher used to generate training targets.
3. **Scale Up $N_{\text{eval}}$:** Use at least $N_{\text{eval}} \ge 100$ examples per task on classification/math benchmarks so single-example quantization noise is $\le 1.0\%$ instead of $8.33\%$–$10.0\%$.
4. **Fix CL-Bench Oracle Leaks Before Citing `database_exploration`:** Remove `q_dict.get("sql")`, `last_q["ground_truth"]`, and hardcoded post-migration schema strings from `run_cl_bench.py`.
5. **Enforce True Holdout in Meta-Learning (Exp 11):** Do not expose held-out domains or rule families during Phase 1 warmup or via auxiliary `ep_any` losses during meta-training, and test genuinely distinct rule structures rather than masked subsets of the same linear matrix slot.
