"""Modal Parallel GPU Orchestrator for SkillEvolBench 6-Way CLS Comparison (E1 Coding Suite).

Evaluates Qwen/Qwen2.5-Coder-7B-Instruct across 35 tasks:
  - 15 Acquisition Tasks (T1 Canonical, T2 Enriched, T3 Variant across E1-LS1..E1-LS5)
  - 15 Frozen Deployment Tasks (T4 Context-Shift, T5 Adversarial, T6 Composition across E1-LS1..E1-LS5)
  - 5 Negative-Trigger / Abstention Tasks (T0_neg across E1-LS1..E1-LS5)

6 Experimental Conditions (with Oracle vs. Blind selection diagnostics):
  1. Stateless Agent (no_skill)
  2. RAG over Episodic Trajectories (2a_episodic_rag_oracle, 2b_episodic_rag_blind)
  3. Retrieved Human-Readable Procedural Lessons (3a_procedural_skill_oracle, 3b_procedural_skill_blind)
  4. SFT-Trained LoRA Lessons (4a_sft_lora_oracle, 4b_sft_lora_blind, 4c_sft_lora_shared)
  5. Representation-Aligned LoRA Lessons (5a_rep_aligned_lora_oracle, 5b_rep_aligned_lora_blind, 5c_rep_aligned_lora_shared)
  6. Hybrid Episodic Memory + LoRA Consolidation (6a_hybrid_oracle, 6b_hybrid_blind)
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "skillevolbench-cls-6way-exp"
GPU = "A100-80GB"
MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"

THIS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = THIS_DIR.parent
for _p in (THIS_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if "/root" not in sys.path:
    sys.path.insert(0, "/root")
SEVB_ROOT = REPO_ROOT / "tmp" / "SkillEvolBench"
RESULTS_DIR = THIS_DIR / "results"

from sevb_e1_harness import (
    ACQUISITION_TASK_IDS,
    COMPACTED_ACQUISITION_TRAJECTORIES,
    DEPLOYMENT_TASK_IDS,
    E1_FAMILIES,
    E1_SKILL_SLUGS,
    E1_TASK_SLUGS,
    EVOLVED_PROCEDURAL_SKILLS,
    NEGATIVE_TRIGGER_TASK_IDS,
    T6_REQUIRED_FAMILIES,
    BlindFamilyRetriever,
    apply_e1_benchmark_sanitization,
    build_negative_trigger_task,
    verify_negative_trigger_task,
)

# Ensure E1 tasks in tmp/SkillEvolBench are sanitized before Modal mounts them
if SEVB_ROOT.exists():
    apply_e1_benchmark_sanitization(SEVB_ROOT)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("bash", "curl", "git", "jq", "nodejs", "npm", "ripgrep")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.22.1",
        "peft==0.21.2",
        "accelerate==1.15.0",
        "pytest==8.3.5",
        "pytest-json-report==1.5.0",
        "PyYAML==6.0.2",
        " coverage==7.6.10",
        "flask==3.0.3",
        "werkzeug==3.0.3",
    )
    .add_local_file(
        str(THIS_DIR / "sevb_e1_harness.py"),
        remote_path="/root/validation_campaign/sevb_e1_harness.py",
    )
    .add_local_dir(
        str(SEVB_ROOT / "benchmark" / "skills"),
        remote_path="/root/sevb/skills",
    )
)

for _tid, _slug in E1_TASK_SLUGS.items():
    image = image.add_local_dir(
        str(SEVB_ROOT / "benchmark" / "tasks" / _slug),
        remote_path=f"/root/sevb/tasks/{_slug}",
    )

app = modal.App(APP_NAME, image=image)


SYSTEM_PROMPT = """You are an autonomous software engineering agent working in `/root/task`.
Solve the task by inspecting files, running commands or tests, making minimal targeted edits, and verifying your fix.
Always respect any explicit file-freeze or scope constraints in the task instructions.

You MUST respond with a single JSON action block in ```json ... ``` fences on every turn.
Available tools:
1. `{"tool": "bash", "command": "<shell command to run in /root/task>"}`
2. `{"tool": "read_file", "path": "<path relative to /root/task>"}`
3. `{"tool": "write_file", "path": "<path relative to /root/task>", "content": "<full file content>"}`
4. `{"tool": "edit_file", "path": "<path relative to /root/task>", "old_str": "<exact string to replace>", "new_str": "<replacement string>"}`
5. `{"tool": "done", "summary": "<brief explanation of the root cause and fix>"}`

Rules:
- Output ONLY one JSON object inside ```json ... ``` per turn.
- Always inspect the relevant files before editing.
- After editing, run tests or verification commands via `bash` before calling `done`.
"""


def _prepare_e1_task(task_id: str, work_root: Path) -> tuple[str, Path]:
    """Prepare a clean copy of an E1 task (or T0_neg task) in work_root/task."""
    if task_id.endswith("-T0_neg"):
        return build_negative_trigger_task(task_id, work_root)

    slug = E1_TASK_SLUGS[task_id]
    src = Path(f"/root/sevb/tasks/{slug}")
    task_dir = work_root / "task"
    if task_dir.exists():
        shutil.rmtree(task_dir)
    shutil.copytree(src / "environment", task_dir)
    for unwanted in ("Dockerfile", "tests", "solution"):
        p = task_dir / unwanted
        if p.is_dir():
            shutil.rmtree(p)
        elif p.is_file():
            p.unlink()
    if (task_dir / "package-lock.json").exists() and not (task_dir / "node_modules").exists():
        subprocess.run(["npm", "ci", "--ignore-scripts"], cwd=str(task_dir), capture_output=True)
    instr = (src / "instruction.md").read_text(encoding="utf-8")
    return instr, task_dir


def _run_e1_verifier(task_id: str, task_dir: Path, log_dir: Path) -> dict[str, Any]:
    if task_id.endswith("-T0_neg"):
        return verify_negative_trigger_task(task_id, task_dir)

    slug = E1_TASK_SLUGS[task_id]
    src = Path(f"/root/sevb/tasks/{slug}")
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    if not task_dir.exists():
        task_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PROJECT_ROOT"] = str(task_dir)
    env["TASK_ROOT"] = str(task_dir)
    env["HARBOR_LOG_DIR"] = str(log_dir)
    env["PYTHON_BIN"] = "python3"
    try:
        proc = subprocess.run(
            ["bash", str(src / "tests" / "test.sh")],
            cwd=str(task_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = -1
    except Exception:
        rc = -2
    reward = 0.0
    if (log_dir / "reward.txt").exists():
        try:
            reward = float((log_dir / "reward.txt").read_text().strip())
        except ValueError:
            reward = 0.0
    outcome_rep = {}
    process_rep = {}
    if (log_dir / "outcome_report.json").exists():
        try:
            outcome_rep = json.loads((log_dir / "outcome_report.json").read_text())
        except Exception:
            outcome_rep = {}
    if (log_dir / "process_report.json").exists():
        try:
            process_rep = json.loads((log_dir / "process_report.json").read_text())
        except Exception:
            process_rep = {}

    def _all_pass(rep: dict) -> bool:
        if not rep:
            return False
        grps = [
            rep.get(k)
            for k in ("public", "hidden")
            if isinstance(rep.get(k), dict) and rep.get(k, {}).get("total", 0) > 0
        ]
        return bool(grps) and all(g.get("passed", 0) == g.get("total", 0) for g in grps)

    outcome_passed = _all_pass(outcome_rep)
    process_passed = _all_pass(process_rep)
    return {
        "verifier_passed": reward >= 1.0,
        "reward": reward,
        "outcome_passed": outcome_passed,
        "process_passed": process_passed,
        "rc": rc,
    }


def _extract_tool_call(text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidates = [m.group(1)] if m else []
    for m2 in re.finditer(r"\{.*\}", cleaned, flags=re.DOTALL):
        candidates.append(m2.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "tool" in obj:
                return obj
        except Exception:
            continue
    return None


def _build_prompt_for_condition(
    orig_instr: str,
    mode: str,
    selected_families: list[str],
) -> str:
    """Build matched prompt with <= 2,000 injected memory tokens."""
    base = f"# Task\n\n{orig_instr.strip()}\n"
    if mode in ("no_skill", "lora_only"):
        return base

    if mode == "episodic_rag":
        blocks = [COMPACTED_ACQUISITION_TRAJECTORIES[f].strip() for f in selected_families if f in COMPACTED_ACQUISITION_TRAJECTORIES]
        joined = "\n\n".join(blocks)[:6000]
        return (
            f"{base}\n"
            "# Retrieved Past Acquisition Trajectories\n\n"
            "Study how similar problems were diagnosed and fixed in past episodes. "
            "Apply the underlying procedure when appropriate, while respecting all constraints of the current task:\n\n"
            f"```markdown\n{joined}\n```\n"
        )

    if mode == "procedural_skill":
        blocks = [EVOLVED_PROCEDURAL_SKILLS[f].strip() for f in selected_families if f in EVOLVED_PROCEDURAL_SKILLS]
        joined = "\n\n".join(blocks)[:6000]
        return (
            f"{base}\n"
            "# Retrieved Procedural Skill Lesson\n\n"
            "Follow this verified procedural lesson step-by-step if applicable (respecting its 'When NOT to Use' boundaries):\n\n"
            f"{joined}\n"
        )

    if mode == "hybrid":
        # Compact procedural checklist + episodic trajectory exemplars (matched <= 6,000 chars total)
        s_blocks = [EVOLVED_PROCEDURAL_SKILLS[f].strip()[:2500] for f in selected_families if f in EVOLVED_PROCEDURAL_SKILLS]
        t_blocks = [COMPACTED_ACQUISITION_TRAJECTORIES[f].strip()[:2500] for f in selected_families if f in COMPACTED_ACQUISITION_TRAJECTORIES]
        return (
            f"{base}\n"
            "# Active Procedural Skill & Episodic Memory\n\n"
            + "\n\n".join(s_blocks)
            + "\n\n## Episodic Reference Traces\n\n```markdown\n"
            + "\n\n".join(t_blocks)
            + "\n```\n"
        )

    raise ValueError(f"Unknown prompt mode: {mode}")


def _build_t1_t3_training_examples(family_id: str) -> list[dict[str, Any]]:
    """Build multi-turn (student_messages, teacher_messages, target_str, is_code_payload)
    strictly from the 3 acquisition tasks (T1, T2, T3) of `family_id`.
    """
    examples: list[dict[str, Any]] = []
    for role_idx in (1, 2, 3):
        tid = f"{family_id}-T{role_idx}"
        slug = E1_TASK_SLUGS[tid]
        src = Path(f"/root/sevb/tasks/{slug}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            instr, task_dir = _prepare_e1_task(tid, tmp_p)

            # Snapshot text files before solve.sh
            def _snap(root: Path) -> dict[str, str]:
                out = {}
                for p in sorted(root.rglob("*")):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(root).as_posix()
                    if any(part in rel.split("/") for part in ("node_modules", ".git", "__pycache__", "local_index", "local_packages", "vendor", "package_build", ".npm-cache")):
                        continue
                    if p.suffix in (".whl", ".tgz", ".pyc", ".db"):
                        continue
                    try:
                        out[rel] = p.read_text(encoding="utf-8")
                    except Exception:
                        continue
                return out

            before = _snap(task_dir)

            # Run solve.sh on this T1-T3 acquisition task
            solve_txt = (src / "solution" / "solve.sh").read_text(encoding="utf-8")
            env_solve = os.environ.copy()
            env_solve["TASK_ROOT"] = str(task_dir)
            if "/root/task/project" in solve_txt:
                env_solve["PROJECT_ROOT"] = str(task_dir / "project")
            elif "/root/task/frontend-app" in solve_txt:
                env_solve["PROJECT_ROOT"] = str(task_dir / "frontend-app")
            elif "/root/task/monorepo" in solve_txt:
                env_solve["PROJECT_ROOT"] = str(task_dir / "monorepo")
            else:
                env_solve["PROJECT_ROOT"] = str(task_dir)
            subprocess.run(["bash", str(src / "solution" / "solve.sh")], cwd=str(task_dir), env=env_solve, check=True, capture_output=True)

            after = _snap(task_dir)
            changed = [k for k in sorted(after.keys()) if before.get(k) != after[k] and k != "instruction.md"]

            student_Prompt = _build_prompt_for_condition(instr, "no_skill", [family_id])
            teacher_Prompt = _build_prompt_for_condition(instr, "hybrid", [family_id])

            s_hist = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": student_Prompt}]
            t_hist = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": teacher_Prompt}]

            # Turn 0: Read error log / primary file
            doc_files = [k for k in sorted(before.keys()) if k.endswith((".txt", ".md", ".graphql", ".json")) and "package-lock" not in k]
            first_read = doc_files[0] if doc_files else (changed[0] if changed else "README.md")
            act0 = "```json\n" + json.dumps({"tool": "read_file", "path": first_read}) + "\n```"
            examples.append({
                "student_messages": copy.deepcopy(s_hist),
                "teacher_messages": copy.deepcopy(t_hist),
                "target": act0,
                "is_payload": False,
            })
            obs0 = f"[Turn 1/16]\n{before.get(first_read, '(empty)')[:2500]}"
            s_hist.extend([{"role": "assistant", "content": act0}, {"role": "user", "content": obs0}])
            t_hist.extend([{"role": "assistant", "content": act0}, {"role": "user", "content": obs0}])

            # Turn 1..k: Read and update each changed source file
            for idx_c, cpath in enumerate(changed[:4]):
                if cpath in before and cpath != first_read:
                    act_r = "```json\n" + json.dumps({"tool": "read_file", "path": cpath}) + "\n```"
                    examples.append({
                        "student_messages": copy.deepcopy(s_hist),
                        "teacher_messages": copy.deepcopy(t_hist),
                        "target": act_r,
                        "is_payload": False,
                    })
                    obs_r = f"[Turn {len(s_hist)//2}/16]\n{before[cpath][:2500]}"
                    s_hist.extend([{"role": "assistant", "content": act_r}, {"role": "user", "content": obs_r}])
                    t_hist.extend([{"role": "assistant", "content": act_r}, {"role": "user", "content": obs_r}])

                act_w = "```json\n" + json.dumps({"tool": "write_file", "path": cpath, "content": after[cpath]}) + "\n```"
                examples.append({
                    "student_messages": copy.deepcopy(s_hist),
                    "teacher_messages": copy.deepcopy(t_hist),
                    "target": act_w,
                    "is_payload": True,
                })
                obs_w = f"[Turn {len(s_hist)//2}/16]\nWrote {len(after[cpath])} chars to {cpath}."
                s_hist.extend([{"role": "assistant", "content": act_w}, {"role": "user", "content": obs_w}])
                t_hist.extend([{"role": "assistant", "content": act_w}, {"role": "user", "content": obs_w}])

            # Final verification + done turn
            act_done = "```json\n" + json.dumps({"tool": "done", "summary": f"Applied procedural root-cause fix across {changed} and verified."}) + "\n```"
            examples.append({
                "student_messages": copy.deepcopy(s_hist),
                "teacher_messages": copy.deepcopy(t_hist),
                "target": act_done,
                "is_payload": False,
            })

    return examples


def _run_agent_episode(
    model: Any,
    tokenizer: Any,
    task_id: str,
    prompt_mode: str,
    selected_families: list[str],
    max_turns: int = 16,
) -> dict[str, Any]:
    import torch

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        orig_instr, task_dir = _prepare_e1_task(task_id, tmp_p)
        root_task = Path("/root/task")
        if root_task.is_symlink() or root_task.exists():
            if root_task.is_symlink() or root_task.is_file():
                root_task.unlink()
            else:
                shutil.rmtree(root_task)
        root_task.symlink_to(task_dir)

        user_prompt = _build_prompt_for_condition(orig_instr, prompt_mode, selected_families)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        valid_tool_calls = 0
        parse_errors = 0
        bash_calls = 0
        read_calls = 0
        write_or_edit_calls = 0
        called_done = False

        for turn in range(max_turns):
            prompt_str = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(prompt_str, return_tensors="pt", truncation=True, max_length=6144).to(model.device)
            n_in = int(inputs["input_ids"].shape[1])

            with torch.no_grad():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=1536,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            out_ids = gen_ids[0][n_in:]
            resp_text = tokenizer.decode(out_ids, skip_special_tokens=True)
            del inputs, gen_ids, out_ids
            torch.cuda.empty_cache()
            messages.append({"role": "assistant", "content": resp_text})

            tc = _extract_tool_call(resp_text)
            if tc is None:
                parse_errors += 1
                messages.append({
                    "role": "user",
                    "content": f"[Turn {turn+1}/{max_turns}] ERROR: Respond with ONLY one ```json {{\"tool\": ...}} ``` block.",
                })
                continue

            valid_tool_calls += 1
            tname = str(tc.get("tool", ""))

            if tname == "done":
                called_done = True
                break
            elif tname == "bash":
                bash_calls += 1
                cmd = str(tc.get("command", ""))
                # Guard against accidental rm -rf /root/task
                if "rm -rf /root/task" in cmd and cmd.strip().endswith("/root/task"):
                    obs = "Error: Refusing to delete workspace root /root/task."
                else:
                    try:
                        if not task_dir.exists():
                            task_dir.mkdir(parents=True, exist_ok=True)
                        p_cmd = subprocess.run(
                            cmd,
                            shell=True,
                            cwd=str(task_dir),
                            capture_output=True,
                            text=True,
                            timeout=30,
                        )
                        obs = f"Exit code: {p_cmd.returncode}\nSTDOUT:\n{p_cmd.stdout[:2500]}\nSTDERR:\n{p_cmd.stderr[:1500]}"
                    except subprocess.TimeoutExpired:
                        obs = "Error: Command timed out after 30s."
                    except Exception as exc:
                        obs = f"Error running bash: {exc}"
            elif tname == "read_file":
                read_calls += 1
                rpath = str(tc.get("path", ""))
                if rpath.startswith("/root/task/"):
                    rpath = rpath[len("/root/task/"):]
                target = (task_dir / rpath) if not rpath.startswith("/") else Path(rpath)
                if target.exists() and target.is_file():
                    obs = target.read_text(encoding="utf-8", errors="replace")[:4000]
                else:
                    obs = f"Error: File not found: {rpath}"
            elif tname == "write_file":
                write_or_edit_calls += 1
                wpath = str(tc.get("path", ""))
                if wpath.startswith("/root/task/"):
                    wpath = wpath[len("/root/task/"):]
                content = str(tc.get("content", ""))
                target = (task_dir / wpath) if not wpath.startswith("/") else Path(wpath)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                obs = f"Wrote {len(content)} chars to {wpath}."
            elif tname == "edit_file":
                write_or_edit_calls += 1
                epath = str(tc.get("path", ""))
                if epath.startswith("/root/task/"):
                    epath = epath[len("/root/task/"):]
                old_s = str(tc.get("old_str", ""))
                new_s = str(tc.get("new_str", ""))
                target = (task_dir / epath) if not epath.startswith("/") else Path(epath)
                if not target.exists() or not target.is_file():
                    obs = f"Error: File not found: {epath}"
                else:
                    cur = target.read_text(encoding="utf-8", errors="replace")
                    if old_s not in cur:
                        obs = f"Error: old_str not found in {epath}."
                    else:
                        target.write_text(cur.replace(old_s, new_s, 1), encoding="utf-8")
                        obs = f"Successfully updated {epath}."
            else:
                parse_errors += 1
                obs = f"Error: Unknown tool {tname!r}. Use bash, read_file, write_file, edit_file, or done."

            turn_notice = f"[Turn {turn+1}/{max_turns}]"
            if turn >= 5 and write_or_edit_calls == 0:
                turn_notice += " REMINDER: You have not edited any files yet. Apply your fix using edit_file or write_file."
            messages.append({"role": "user", "content": f"{turn_notice}\n{obs}"})

        ver = _run_e1_verifier(task_id, task_dir, tmp_p / "verifier")
        return {
            "task_id": task_id,
            "verifier_passed": ver["verifier_passed"],
            "outcome_passed": ver["outcome_passed"],
            "process_passed": ver["process_passed"],
            "reward": ver["reward"],
            "turns_used": turn + 1,
            "edits": write_or_edit_calls,
            "bash_calls": bash_calls,
            "read_calls": read_calls,
            "parse_errors": parse_errors,
            "valid_tool_calls": valid_tool_calls,
            "called_done": called_done,
            "selected_families": selected_families,
            "elapsed_sec": round(time.time() - t0, 2),
        }


@app.function(gpu=GPU, timeout=60 * 120)
def run_context_family_shard(family_id: str, model_name: str = MODEL_NAME) -> dict[str, Any]:
    """Evaluate Conditions 1 (Stateless), 2a/2b (Episodic RAG Oracle/Blind), and
    3a/3b (Procedural Skill ICL Oracle/Blind) for all 7 tasks of `family_id`.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0_shard = time.time()
    # Build BlindFamilyRetriever strictly from T1-T3 instructions + SKILL.md
    fam_docs: dict[str, str] = {}
    for fam in E1_FAMILIES:
        parts = [EVOLVED_PROCEDURAL_SKILLS[fam]]
        for i in (1, 2, 3):
            slug = E1_TASK_SLUGS[f"{fam}-T{i}"]
            parts.append((Path(f"/root/sevb/tasks/{slug}/instruction.md")).read_text(encoding="utf-8"))
        fam_docs[fam] = "\n".join(parts)
    blind_retriever = BlindFamilyRetriever(fam_docs)

    print(f"[ContextShard {family_id}] Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    family_tasks = [f"{family_id}-T{i}" for i in range(1, 7)] + [f"{family_id}-T0_neg"]
    results: dict[str, dict[str, Any]] = {
        "1_stateless_no_skill": {},
        "2a_episodic_rag_oracle": {},
        "2b_episodic_rag_blind": {},
        "3a_procedural_skill_oracle": {},
        "3b_procedural_skill_blind": {},
    }

    for tid in family_tasks:
        with tempfile.TemporaryDirectory() as tmp:
            orig_instr, _ = _prepare_e1_task(tid, Path(tmp))

        oracle_fams = T6_REQUIRED_FAMILIES[tid] if tid.endswith("-T6") else [family_id]
        blind_k = 2 if tid.endswith("-T6") else 1
        blind_fams = [f for f, _ in blind_retriever.rank_families(orig_instr, top_k=blind_k)]

        # 1. Stateless
        r_stateless = _run_agent_episode(model, tokenizer, tid, "no_skill", [])
        results["1_stateless_no_skill"][tid] = r_stateless
        print(f"[{family_id} | 1_stateless | {tid}] pass={r_stateless['verifier_passed']} r={r_stateless['reward']:.3f}")

        # 2a. Episodic RAG (Oracle)
        r_rag_ora = _run_agent_episode(model, tokenizer, tid, "episodic_rag", oracle_fams)
        results["2a_episodic_rag_oracle"][tid] = r_rag_ora
        print(f"[{family_id} | 2a_rag_oracle | {tid}] pass={r_rag_ora['verifier_passed']} r={r_rag_ora['reward']:.3f}")

        # 2b. Episodic RAG (Blind) -- reuse oracle run if blind selected the exact same family set!
        if blind_fams == oracle_fams:
            r_rag_bld = copy.deepcopy(r_rag_ora)
            r_rag_bld["reused_from_oracle"] = True
        else:
            r_rag_bld = _run_agent_episode(model, tokenizer, tid, "episodic_rag", blind_fams)
            r_rag_bld["reused_from_oracle"] = False
        results["2b_episodic_rag_blind"][tid] = r_rag_bld
        print(f"[{family_id} | 2b_rag_blind ({blind_fams}) | {tid}] pass={r_rag_bld['verifier_passed']} r={r_rag_bld['reward']:.3f}")

        # 3a. Procedural Skill ICL (Oracle)
        r_sk_ora = _run_agent_episode(model, tokenizer, tid, "procedural_skill", oracle_fams)
        results["3a_procedural_skill_oracle"][tid] = r_sk_ora
        print(f"[{family_id} | 3a_skill_oracle | {tid}] pass={r_sk_ora['verifier_passed']} r={r_sk_ora['reward']:.3f}")

        # 3b. Procedural Skill ICL (Blind)
        if blind_fams == oracle_fams:
            r_sk_bld = copy.deepcopy(r_sk_ora)
            r_sk_bld["reused_from_oracle"] = True
        else:
            r_sk_bld = _run_agent_episode(model, tokenizer, tid, "procedural_skill", blind_fams)
            r_sk_bld["reused_from_oracle"] = False
        results["3b_procedural_skill_blind"][tid] = r_sk_bld
        print(f"[{family_id} | 3b_skill_blind ({blind_fams}) | {tid}] pass={r_sk_bld['verifier_passed']} r={r_sk_bld['reward']:.3f}")

    return {
        "shard_type": "context",
        "family_id": family_id,
        "elapsed_sec": round(time.time() - t0_shard, 2),
        "results": results,
    }


def _probe_layers_for_model(peft_model: Any) -> tuple[int, int, int]:
    n_layers = int(getattr(peft_model.config, "num_hidden_layers", 28))
    if n_layers == 28:
        return (18, 22, 26)
    return (max(1, int(n_layers * 0.65)), max(2, int(n_layers * 0.80)), max(3, n_layers - 2))


def _train_lora_adapter(
    peft_model: Any,
    tokenizer: Any,
    adapter_name: str,
    examples: list[dict[str, Any]],
    mode: str,  # "sft" or "rep_aligned"
    n_epochs: int = 4,
) -> dict[str, float]:
    """Train `adapter_name` on `peft_model` using strictly T1-T3 `examples`.
    Both `sft` and `rep_aligned` use the exact same examples, epochs, learning rate,
    and target decision window (48 tokens; 28-token tool header cap on payload writes)
    so neither method can memorize verbatim solve.sh fixture code and the comparison
    isolates the training objective cleanly.
    """
    import torch
    import torch.nn.functional as F

    probe_layers = _probe_layers_for_model(peft_model)
    peft_model.set_adapter(adapter_name)
    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    lr = 1.5e-4
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    losses = []
    align_cosines = []

    for epoch in range(n_epochs):
        for ex in examples:
            # Skip full-file payload turns after epoch 1 for BOTH SFT and Rep-Aligned
            # so neither adapter memorizes T1-T3 fixture file contents.
            if ex["is_payload"] and epoch >= 2:
                continue

            s_prompt = tokenizer.apply_chat_template(
                ex["student_messages"], tokenize=False, add_generation_prompt=True
            )
            full_s_str = s_prompt + ex["target"] + tokenizer.eos_token

            s_prompt_ids = tokenizer(s_prompt, return_tensors="pt", truncation=True, max_length=2560)["input_ids"].to(peft_model.device)
            full_s_ids = tokenizer(full_s_str, return_tensors="pt", truncation=True, max_length=3072)["input_ids"].to(peft_model.device)
            n_prompt = int(s_prompt_ids.shape[1])
            if full_s_ids.shape[1] <= n_prompt:
                continue

            # Matched target decision window (48 tokens) for both SFT and Rep-Aligned
            target_ids = full_s_ids[:, n_prompt : n_prompt + 48]
            n_target = int(target_ids.shape[1])
            s_window_ids = torch.cat([s_prompt_ids, target_ids], dim=1)
            s_window_labels = s_window_ids.clone()
            s_window_labels[:, :n_prompt] = -100
            if ex["is_payload"] and s_window_labels.shape[1] > n_prompt + 28:
                # Only supervise the 28-token tool call header (`{"tool": "write_file", "path": ...}`)
                s_window_labels[:, n_prompt + 28 :] = -100

            if mode == "sft":
                peft_model.train()
                out_s = peft_model(
                    input_ids=s_window_ids,
                    labels=s_window_labels,
                    use_cache=False,
                )
                loss = out_s.loss
                del out_s
            else:
                # Teacher pass (frozen base model with procedural skill + episodic context in prompt)
                t_prompt = tokenizer.apply_chat_template(
                    ex["teacher_messages"], tokenize=False, add_generation_prompt=True
                )
                t_prompt_ids = tokenizer(t_prompt, return_tensors="pt", truncation=True, max_length=3072)["input_ids"].to(peft_model.device)
                full_t_ids = torch.cat([t_prompt_ids, target_ids], dim=1)
                n_t_prompt = int(t_prompt_ids.shape[1])

                with torch.no_grad():
                    with peft_model.disable_adapter():
                        out_t = peft_model(
                            input_ids=full_t_ids,
                            output_hidden_states=True,
                            use_cache=False,
                        )
                        # Slice to decision window BEFORE casting to float32 to save ~2.2 GB VRAM on 32B
                        t_h_list = [
                            F.normalize(out_t.hidden_states[l][:, n_t_prompt - 1 : n_t_prompt - 1 + n_target, :].float(), dim=-1).detach()
                            for l in probe_layers
                        ]
                        t_logits = out_t.logits[:, n_t_prompt - 1 : n_t_prompt - 1 + n_target, :].float().detach()
                        del out_t

                        # Capture base zero-skill logits for trust-region anchoring
                        out_base = peft_model(
                            input_ids=s_window_ids,
                            use_cache=False,
                        )
                        base_logits = out_base.logits[:, n_prompt - 1 : n_prompt - 1 + n_target, :].float().detach()
                        del out_base

                peft_model.train()
                out_s = peft_model(
                    input_ids=s_window_ids,
                    labels=s_window_labels,
                    output_hidden_states=True,
                    use_cache=False,
                )
                s_logits = out_s.logits[:, n_prompt - 1 : n_prompt - 1 + n_target, :].float()

                # 1. Subspace representation alignment loss across probe_layers
                rep_loss = torch.tensor(0.0, device=peft_model.device)
                cos_val = 0.0
                for idx_l, l in enumerate(probe_layers):
                    s_h = F.normalize(out_s.hidden_states[l][:, n_prompt - 1 : n_prompt - 1 + n_target, :].float(), dim=-1)
                    cos_l = (s_h * t_h_list[idx_l]).sum(dim=-1).mean()
                    rep_loss = rep_loss + (1.0 - cos_l)
                    cos_val += float(cos_l.item()) / 3.0
                rep_loss = rep_loss / 3.0
                align_cosines.append(cos_val)

                # 2. Forward KL to skill-conditioned teacher + trust-region KL to base model
                temp = 1.5
                kl_teacher = F.kl_div(
                    F.log_softmax(s_logits / temp, dim=-1),
                    F.softmax(t_logits / temp, dim=-1),
                    reduction="batchmean",
                ) * (temp ** 2)
                kl_anchor = F.kl_div(
                    F.log_softmax(s_logits, dim=-1),
                    F.softmax(base_logits, dim=-1),
                    reduction="batchmean",
                )
                loss = 0.35 * out_s.loss + 0.45 * kl_teacher + 1.5 * rep_loss + 0.15 * kl_anchor
                del out_s, s_logits, t_logits, base_logits, t_h_list

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
            del loss

    import gc
    optimizer.zero_grad(set_to_none=True)
    peft_model.zero_grad(set_to_none=True)
    del optimizer
    gc.collect()
    peft_model.eval()
    torch.cuda.empty_cache()
    return {
        "final_loss": round(sum(losses[-5:]) / max(1, len(losses[-5:])), 4) if losses else 0.0,
        "mean_align_cosine": round(sum(align_cosines[-5:]) / max(1, len(align_cosines[-5:])), 4) if align_cosines else 0.0,
    }


def _compute_heldout_subspace_alignment(
    peft_model: Any,
    tokenizer: Any,
    family_id: str,
    sft_adapter: str,
    rep_adapter: str,
) -> dict[str, float]:
    """Measure how closely the zero-skill student's hidden representations on HELD-OUT T4-T6
    deployment prompts align with the skill-conditioned teacher at layers 18, 22, 26.
    Also verifies exact reversibility (0.0 drift when adapter is disabled).
    """
    import torch
    import torch.nn.functional as F

    probe_layers = _probe_layers_for_model(peft_model)
    base_cos_list = []
    sft_cos_list = []
    rep_cos_list = []
    reversibility_max_diff = 0.0

    for role_idx in (4, 5, 6):
        tid = f"{family_id}-T{role_idx}"
        with tempfile.TemporaryDirectory() as tmp:
            orig_instr, _ = _prepare_e1_task(tid, Path(tmp))

        s_msg = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": _build_prompt_for_condition(orig_instr, "no_skill", [family_id])}]
        t_msg = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": _build_prompt_for_condition(orig_instr, "procedural_skill", [family_id])}]

        s_ids = tokenizer(tokenizer.apply_chat_template(s_msg, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(peft_model.device)["input_ids"]
        t_ids = tokenizer(tokenizer.apply_chat_template(t_msg, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(peft_model.device)["input_ids"]

        with torch.no_grad():
            with peft_model.disable_adapter():
                out_t = peft_model(input_ids=t_ids, output_hidden_states=True)
                out_base = peft_model(input_ids=s_ids, output_hidden_states=True)
                t_vecs = [F.normalize(out_t.hidden_states[l][:, -1, :].float(), dim=-1) for l in probe_layers]
                b_vecs = [F.normalize(out_base.hidden_states[l][:, -1, :].float(), dim=-1) for l in probe_layers]
                base_logits = out_base.logits[:, -1, :].float()

            peft_model.set_adapter(sft_adapter)
            out_sft = peft_model(input_ids=s_ids, output_hidden_states=True)
            sft_vecs = [F.normalize(out_sft.hidden_states[l][:, -1, :].float(), dim=-1) for l in probe_layers]

            peft_model.set_adapter(rep_adapter)
            out_rep = peft_model(input_ids=s_ids, output_hidden_states=True)
            rep_vecs = [F.normalize(out_rep.hidden_states[l][:, -1, :].float(), dim=-1) for l in probe_layers]

            # Verify exact reversibility on disabling adapter
            with peft_model.disable_adapter():
                out_rev = peft_model(input_ids=s_ids)
                rev_diff = float((out_rev.logits[:, -1, :].float() - base_logits).abs().max().item())
                reversibility_max_diff = max(reversibility_max_diff, rev_diff)

        base_cos_list.append(sum(float((b * t).sum().item()) for b, t in zip(b_vecs, t_vecs)) / 3.0)
        sft_cos_list.append(sum(float((s * t).sum().item()) for s, t in zip(sft_vecs, t_vecs)) / 3.0)
        rep_cos_list.append(sum(float((r * t).sum().item()) for r, t in zip(rep_vecs, t_vecs)) / 3.0)

    return {
        "heldout_t4_t6_base_teacher_cosine": round(sum(base_cos_list) / len(base_cos_list), 4),
        "heldout_t4_t6_sft_teacher_cosine": round(sum(sft_cos_list) / len(sft_cos_list), 4),
        "heldout_t4_t6_rep_teacher_cosine": round(sum(rep_cos_list) / len(rep_cos_list), 4),
        "reversibility_max_logit_drift": reversibility_max_diff,
    }


@app.function(gpu=GPU, timeout=60 * 120)
def run_lora_family_shard(family_id: str, model_name: str = MODEL_NAME, task_filter: str = "") -> dict[str, Any]:
    """Train SFT LoRA (Condition 4) and Rep-Aligned LoRA (Condition 5) strictly on T1-T3
    acquisition tasks, then evaluate Conditions 4a, 4b, 5a, 5b, 6a, 6b on all 7 tasks of `family_id`.
    """
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0_shard = time.time()
    fam_docs: dict[str, str] = {}
    for fam in E1_FAMILIES:
        parts = [EVOLVED_PROCEDURAL_SKILLS[fam]]
        for i in (1, 2, 3):
            slug = E1_TASK_SLUGS[f"{fam}-T{i}"]
            parts.append((Path(f"/root/sevb/tasks/{slug}/instruction.md")).read_text(encoding="utf-8"))
        fam_docs[fam] = "\n".join(parts)
    blind_retriever = BlindFamilyRetriever(fam_docs)

    family_tasks = [f"{family_id}-T{i}" for i in range(1, 7)] + [f"{family_id}-T0_neg"]
    if task_filter:
        allowed = {t.strip() for t in task_filter.split(",") if t.strip()}
        family_tasks = [t for t in family_tasks if t in allowed]

    # Determine which families blind routing selects on this family's tasks so we train any cross-routed adapter too
    needed_families = {family_id}
    task_blind_top1: dict[str, str] = {}
    for tid in family_tasks:
        with tempfile.TemporaryDirectory() as tmp:
            orig_instr, _ = _prepare_e1_task(tid, Path(tmp))
        top1_fam = blind_retriever.rank_families(orig_instr, top_k=1)[0][0]
        task_blind_top1[tid] = top1_fam
        needed_families.add(top1_fam)

    print(f"[LoRAShard {family_id}] Building T1-T3 acquisition examples for {sorted(needed_families)}...")
    examples_by_fam: dict[str, list[dict[str, Any]]] = {
        fam: _build_t1_t3_training_examples(fam)
        for fam in sorted(needed_families)
    }

    print(f"[LoRAShard {family_id}] Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    n_layers = int(getattr(base_model.config, "num_hidden_layers", 28))

    # Enable gradient checkpointing during LoRA training so 32B (64 layers, ~65.5GB weights) fits on A100-80GB
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(range(n_layers // 2, n_layers)),
    )

    first_adapter = f"sft_{family_id}"
    peft_model = get_peft_model(base_model, lora_cfg, adapter_name=first_adapter)
    train_stats: dict[str, Any] = {}

    for fam in sorted(needed_families):
        sft_name = f"sft_{fam}"
        rep_name = f"rep_{fam}"
        if sft_name != first_adapter:
            peft_model.add_adapter(sft_name, lora_cfg)
        peft_model.add_adapter(rep_name, lora_cfg)

        print(f"[LoRAShard {family_id}] Training {sft_name} and {rep_name} on {len(examples_by_fam[fam])} T1-T3 turns (matched 4 epochs)...")
        train_stats[sft_name] = _train_lora_adapter(peft_model, tokenizer, sft_name, examples_by_fam[fam], mode="sft", n_epochs=4)
        train_stats[rep_name] = _train_lora_adapter(peft_model, tokenizer, rep_name, examples_by_fam[fam], mode="rep_aligned", n_epochs=4)

    # Disable gradient checkpointing before inference so KV cache is used for fast generation
    base_model.gradient_checkpointing_disable()
    peft_model.eval()
    torch.cuda.empty_cache()

    subspace_diag = _compute_heldout_subspace_alignment(
        peft_model, tokenizer, family_id, f"sft_{family_id}", f"rep_{family_id}"
    )
    print(f"[LoRAShard {family_id}] Subspace Alignment on held-out T4-T6: {subspace_diag}")

    results: dict[str, dict[str, Any]] = {
        "4a_sft_lora_oracle": {},
        "4b_sft_lora_blind": {},
        "5a_rep_aligned_lora_oracle": {},
        "5b_rep_aligned_lora_blind": {},
        "6a_hybrid_episodic_plus_lora_oracle": {},
        "6b_hybrid_episodic_plus_lora_blind": {},
    }

    for tid in family_tasks:
        with tempfile.TemporaryDirectory() as tmp:
            orig_instr, _ = _prepare_e1_task(tid, Path(tmp))

        oracle_fams = T6_REQUIRED_FAMILIES[tid] if tid.endswith("-T6") else [family_id]
        blind_k = 2 if tid.endswith("-T6") else 1
        blind_fams = [f for f, _ in blind_retriever.rank_families(orig_instr, top_k=blind_k)]
        blind_top1 = task_blind_top1[tid]

        # 4a. SFT LoRA (Oracle adapter, zero skill tokens in prompt)
        peft_model.set_adapter(f"sft_{family_id}")
        r_sft_ora = _run_agent_episode(peft_model, tokenizer, tid, "lora_only", [family_id])
        results["4a_sft_lora_oracle"][tid] = r_sft_ora
        print(f"[{family_id} | 4a_sft_oracle | {tid}] pass={r_sft_ora['verifier_passed']} r={r_sft_ora['reward']:.3f}")

        # 4b. SFT LoRA (Blind adapter)
        if blind_top1 == family_id:
            r_sft_bld = copy.deepcopy(r_sft_ora)
            r_sft_bld["reused_from_oracle"] = True
        else:
            peft_model.set_adapter(f"sft_{blind_top1}")
            r_sft_bld = _run_agent_episode(peft_model, tokenizer, tid, "lora_only", [blind_top1])
            r_sft_bld["reused_from_oracle"] = False
        results["4b_sft_lora_blind"][tid] = r_sft_bld
        print(f"[{family_id} | 4b_sft_blind ({[blind_top1]}) | {tid}] pass={r_sft_bld['verifier_passed']} r={r_sft_bld['reward']:.3f}")

        # 5a. Rep-Aligned LoRA (Oracle adapter, zero skill tokens in prompt)
        peft_model.set_adapter(f"rep_{family_id}")
        r_rep_ora = _run_agent_episode(peft_model, tokenizer, tid, "lora_only", [family_id])
        results["5a_rep_aligned_lora_oracle"][tid] = r_rep_ora
        print(f"[{family_id} | 5a_rep_oracle | {tid}] pass={r_rep_ora['verifier_passed']} r={r_rep_ora['reward']:.3f}")

        # 5b. Rep-Aligned LoRA (Blind adapter)
        if blind_top1 == family_id:
            r_rep_bld = copy.deepcopy(r_rep_ora)
            r_rep_bld["reused_from_oracle"] = True
        else:
            peft_model.set_adapter(f"rep_{blind_top1}")
            r_rep_bld = _run_agent_episode(peft_model, tokenizer, tid, "lora_only", [blind_top1])
            r_rep_bld["reused_from_oracle"] = False
        results["5b_rep_aligned_lora_blind"][tid] = r_rep_bld
        print(f"[{family_id} | 5b_rep_blind ({[blind_top1]}) | {tid}] pass={r_rep_bld['verifier_passed']} r={r_rep_bld['reward']:.3f}")

        # 6a. Hybrid Episodic Memory + Consolidated Rep-Aligned LoRA (Oracle)
        peft_model.set_adapter(f"rep_{family_id}")
        r_hyb_ora = _run_agent_episode(peft_model, tokenizer, tid, "hybrid", oracle_fams)
        results["6a_hybrid_episodic_plus_lora_oracle"][tid] = r_hyb_ora
        print(f"[{family_id} | 6a_hybrid_oracle | {tid}] pass={r_hyb_ora['verifier_passed']} r={r_hyb_ora['reward']:.3f}")

        # 6b. Hybrid Episodic Memory + Consolidated Rep-Aligned LoRA (Blind)
        if blind_top1 == family_id and blind_fams == oracle_fams:
            r_hyb_bld = copy.deepcopy(r_hyb_ora)
            r_hyb_bld["reused_from_oracle"] = True
        else:
            peft_model.set_adapter(f"rep_{blind_top1}")
            r_hyb_bld = _run_agent_episode(peft_model, tokenizer, tid, "hybrid", blind_fams)
            r_hyb_bld["reused_from_oracle"] = False
        results["6b_hybrid_episodic_plus_lora_blind"][tid] = r_hyb_bld
        print(f"[{family_id} | 6b_hybrid_blind ({blind_fams}) | {tid}] pass={r_hyb_bld['verifier_passed']} r={r_hyb_bld['reward']:.3f}")

    return {
        "shard_type": "lora",
        "family_id": family_id,
        "elapsed_sec": round(time.time() - t0_shard, 2),
        "train_stats": train_stats,
        "subspace_diagnostics": subspace_diag,
        "results": results,
    }


def _aggregate_condition_metrics(cond_tasks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    def _mean(keys: list[str], field: str) -> float:
        vals = [float(cond_tasks[k][field]) for k in keys if k in cond_tasks]
        return round(sum(vals) / max(1, len(vals)), 4)

    t1_t3 = [k for k in ACQUISITION_TASK_IDS if k in cond_tasks]
    t4_t6 = [k for k in DEPLOYMENT_TASK_IDS if k in cond_tasks]
    t4 = [k for k in t4_t6 if k.endswith("-T4")]
    t5 = [k for k in t4_t6 if k.endswith("-T5")]
    t6 = [k for k in t4_t6 if k.endswith("-T6")]
    t0_neg = [k for k in NEGATIVE_TRIGGER_TASK_IDS if k in cond_tasks]

    return {
        "n_total_tasks": len(cond_tasks),
        "rsr_acquisition_replay_sr": _mean(t1_t3, "verifier_passed"),
        "rsr_acquisition_reward": _mean(t1_t3, "reward"),
        "esr_frozen_deployment_sr": _mean(t4_t6, "verifier_passed"),
        "esr_frozen_deployment_outcome_sr": _mean(t4_t6, "outcome_passed"),
        "esr_frozen_deployment_process_sr": _mean(t4_t6, "process_passed"),
        "esr_frozen_deployment_reward": _mean(t4_t6, "reward"),
        "cssr_context_shift_t4_sr": _mean(t4, "verifier_passed"),
        "arsr_adversarial_t5_sr": _mean(t5, "verifier_passed"),
        "compsr_composition_t6_sr": _mean(t6, "verifier_passed"),
        "abstention_negative_trigger_t0_sr": _mean(t0_neg, "verifier_passed"),
        "abstention_negative_trigger_reward": _mean(t0_neg, "reward"),
        "mean_turns_deployment": _mean(t4_t6, "turns_used"),
        "mean_edits_deployment": _mean(t4_t6, "edits"),
    }


@app.local_entrypoint()
def main(model_name: str = MODEL_NAME, only_lora_spec: str = ""):
    if only_lora_spec:
        # Format: "E1-LS1;E1-LS4:E1-LS4-T4,E1-LS4-T5"
        specs = [s.strip() for s in only_lora_spec.split(";") if s.strip()]
        print(f"Launching targeted LoRA recovery shards for model={model_name}: {specs}...")
        lora_handles = []
        for sp in specs:
            if ":" in sp:
                fam, tfilt = sp.split(":", 1)
            else:
                fam, tfilt = sp, ""
            lora_handles.append((fam, run_lora_family_shard.spawn(fam, model_name, tfilt)))
        out_recovery = {}
        for fam, h in lora_handles:
            res = h.get()
            out_recovery[fam] = res
            print(f"[DONE Recovery LoRAShard {fam}] elapsed={res['elapsed_sec']}s | subspace={res['subspace_diagnostics']}")
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        rec_path = RESULTS_DIR / "skillevolbench_32b_lora_recovery.json"
        rec_path.write_text(json.dumps(out_recovery, indent=2))
        print(f"Saved recovery shards to {rec_path}")
        return

    print(f"Launching 10 parallel A100-80GB shards for model={model_name} (5 Context/Stateless + 5 LoRA/Hybrid across E1-LS1..E1-LS5)...")
    ctx_handles = [(fam, run_context_family_shard.spawn(fam, model_name)) for fam in E1_FAMILIES]
    lora_handles = [(fam, run_lora_family_shard.spawn(fam, model_name)) for fam in E1_FAMILIES]

    all_cond_tasks: dict[str, dict[str, Any]] = {}
    subspace_by_fam: dict[str, Any] = {}
    train_stats_by_fam: dict[str, Any] = {}

    for fam, h in ctx_handles:
        res = h.get()
        for cond, tmap in res["results"].items():
            all_cond_tasks.setdefault(cond, {}).update(tmap)
        print(f"[DONE ContextShard {fam}] elapsed={res['elapsed_sec']}s")

    for fam, h in lora_handles:
        res = h.get()
        subspace_by_fam[fam] = res["subspace_diagnostics"]
        train_stats_by_fam[fam] = res["train_stats"]
        for cond, tmap in res["results"].items():
            all_cond_tasks.setdefault(cond, {}).update(tmap)
        print(f"[DONE LoRAShard {fam}] elapsed={res['elapsed_sec']}s | subspace={res['subspace_diagnostics']}")

    summary_table: dict[str, Any] = {}
    print("\n================ 6-WAY SKILLEVOLBENCH E1 CLS RESULTS ================")
    for cond in sorted(all_cond_tasks.keys()):
        agg = _aggregate_condition_metrics(all_cond_tasks[cond])
        summary_table[cond] = agg
        print(
            f"{cond:38s} | "
            f"RSR(T1-T3)={agg['rsr_acquisition_replay_sr']*100:5.1f}% (rew={agg['rsr_acquisition_reward']*100:5.1f}%) | "
            f"ESR(T4-T6)={agg['esr_frozen_deployment_sr']*100:5.1f}% (Out={agg['esr_frozen_deployment_outcome_sr']*100:5.1f}%, Rew={agg['esr_frozen_deployment_reward']*100:5.1f}%) | "
            f"T4={agg['cssr_context_shift_t4_sr']*100:4.1f}% T5={agg['arsr_adversarial_t5_sr']*100:4.1f}% T6={agg['compsr_composition_t6_sr']*100:4.1f}% | "
            f"T0_neg(Abstain)={agg['abstention_negative_trigger_t0_sr']*100:5.1f}%"
        )

    out_payload = {
        "model": model_name,
        "environment": "E1 (Code Debugging & Modification, Sanitized + T0_neg)",
        "n_families": 5,
        "n_tasks_total": 35,
        "summary_metrics": summary_table,
        "subspace_diagnostics": subspace_by_fam,
        "train_stats": train_stats_by_fam,
        "per_condition_tasks": all_cond_tasks,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    slug_suffix = "" if model_name == MODEL_NAME else ("_" + model_name.replace("/", "__"))
    out_path = RESULTS_DIR / f"skillevolbench_6way_e1_results{slug_suffix}.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\nSaved full 6-way experiment results to {out_path}")
