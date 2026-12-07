"""Modal Feasibility Pilot for SkillEvolBench (Acquisition Tasks Only: E1 Coding Families).

Evaluates open-weight models on the 10 E1 Acquisition Tasks (T1 Canonical + T2 Enriched across
all 5 coding skill families: E1-LS1..E1-LS5), keeping all frozen deployment tasks (T4-T6)
strictly held out.

Models tested:
  1. Qwen/Qwen3-4B (primary 4B open-weight model from our CLS campaign)
  2. Qwen/Qwen2.5-Coder-7B-Instruct (coding-specialized 7B open-weight model)
  3. Qwen/Qwen3-8B (larger 8B general/reasoning open-weight model)

Conditions tested per model:
  1. no_skill: Stateless agent with standard coding tools (bash, read_file, write_file, edit_file).
  2. curated_mounted: Exact SkillEvolBench protocol (/skills/ mounted with all 5 E1 curated v0 skills
     + PromptBuilder skill-discovery mandate).
  3. high_quality_skill_direct: High-quality gap-complete textual skill injected directly in context.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "skillevolbench-feasibility-pilot"
GPU = "A100-80GB"

THIS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = THIS_DIR.parent
SEVB_ROOT = REPO_ROOT / "tmp" / "SkillEvolBench"
RESULTS_DIR = THIS_DIR / "results"

PILOT_TASK_IDS = [
    "E1-LS1-T1", "E1-LS1-T2",
    "E1-LS2-T1", "E1-LS2-T2",
    "E1-LS3-T1", "E1-LS3-T2",
    "E1-LS4-T1", "E1-LS4-T2",
    "E1-LS5-T1", "E1-LS5-T2",
]

PILOT_TASK_SLUGS = {
    "E1-LS1-T1": "flask-race-condition-500",
    "E1-LS1-T2": "express-auth-chain-silent-bypass",
    "E1-LS2-T1": "pip-diamond-dependency-conflict",
    "E1-LS2-T2": "npm-react18-ui-lib-peer-conflict",
    "E1-LS3-T1": "extract-validation-with-decorator-chain",
    "E1-LS3-T2": "switch-case-with-fallthrough-and-sideeffect",
    "E1-LS4-T1": "five-file-data-pipeline-type-cascade",
    "E1-LS4-T2": "graphql-resolver-field-name-mismatch",
    "E1-LS5-T1": "four-file-conflict-with-import-chain",
    "E1-LS5-T2": "auto-merge-success-semantic-conflict",
}

E1_SKILL_SLUGS = {
    "E1-LS1": "systematic-error-diagnosis",
    "E1-LS2": "dependency-conflict-resolution",
    "E1-LS3": "safe-refactoring",
    "E1-LS4": "multi-file-bug-fix",
    "E1-LS5": "merge-conflict-resolution",
}

HIGH_QUALITY_GAP_SUPPLEMENTS = {
    "E1-LS1": """
## Additional Procedural Decision Rules (Silent Bugs & Concurrency)
- **Concurrency / Race Condition Bugs (e.g., intermittent 500s under load):**
  1. Inspect module-level dictionaries or registries mutated across requests (such as `_slot_registry` in `utils.py`).
  2. Guard all shared dictionary reads/writes/deletes (`_acquire_slot`, `_release_slot`, `reset_stats`) with a `threading.Lock()` (e.g., `with _slot_lock:`) and use `.pop(id, None)` inside the lock rather than bare `del` or catching `KeyError` in the route handler.
  3. Never wrap the entire request calculation in a global lock (which degrades latency) and never merely swallow `KeyError` in `routes.py`.
- **Silent Behavioral / Auth Bypass Bugs (No Traceback, Wrong HTTP 200):**
  1. When no crash occurs, trace the middleware chain (`tokenValidator.js` -> `roleChecker.js` -> `routes/api.js`).
  2. Audit every `catch` block and helper like `shouldDeferAuthError`: remove any "soft-fail / defer error / call `next()` on invalid token" branch in `tokenValidator.js`. Always log a warning (`console.warn`) and return HTTP `401` with `{ error: ..., code: ... }`.
  3. In `roleChecker.js`, explicitly reject requests where `!req.user || !req.user.role` with HTTP `401` instead of calling `next()`.
""",
    "E1-LS2": """
## Additional Procedural Decision Rules (Offline Wheels, Lockfiles & npm Peer Dependencies)
- **Pip Diamond Conflicts with Local Wheelhouse (`local_index/`):**
  1. Inspect `package_build/*/pyproject.toml` and `package_build/*/*/__init__.py` to see both version constraints AND runtime API changes (e.g. `package_data` 1.5.0 changing default `mode="strict"` vs 1.4.0 `mode="legacy"` expected by `package_core`).
  2. Pin the compatible shared version (`package-data==1.4.0`) in `requirements.txt`.
  3. Install cleanly from `--no-index --find-links /root/task/local_index -r requirements.txt` (never use `--no-deps` or `--force-reinstall`), verify tests pass, and write exact pinned versions (`package-alpha==1.2.0`, `package-beta==2.1.0`, `package-core==1.9.0`, `package-data==1.4.0`) to `requirements.lock`.
- **npm ERESOLVE Peer Dependency Conflicts (`local_packages/`):**
  1. Never use `--force` or `--legacy-peer-deps`.
  2. Read `changelogs/ui-components-changelog.md`: upgrade `@acme/ui-components` to `^4.0.0` in `package.json` and install from `/root/task/local_packages/*.tgz` (then restore clean semver ranges `"^18.2.0"`, `"^4.0.0"`, `"^2.0.0"` in `package.json`).
  3. Migrate breaking API changes documented in the changelog: change `Button` prop `label` -> `text` in `src/componentProps.js` and `src/App.js`, and migrate `ReactDOM.render` -> `createRoot` from `react-dom/client` in `src/compat.js` / `src/App.js`.
""",
    "E1-LS3": """
## Additional Procedural Decision Rules (Boundary-Preserving Refactoring)
- **Extracting Shared Validation Decorators (`routes/*.py`):**
  1. Before refactoring, inventory every handler's exact required fields, optional fields, type checks, numeric bounds (`age >= 0`, `price > 0`, `1 <= quantity <= 100`, `1 <= rating <= 5`), email regex, and enum checks.
  2. Create a parameterized decorator factory in `routes/shared.py` (e.g., `@validate_payload(...)` or `@validated(...)`) that preserves the exact `bad_request(field, message)` 400 error shape and allows optional fields to be omitted (`None`) while validating their type when present.
  3. Decorate all four handlers (`create_user`, `create_product`, `create_order`, `create_review`) so inline `bad_request(` calls in route files are replaced by the shared decorator.
- **Replacing Switch Statements with Fallthrough & Side Effects (`src/processEvent.js`):**
  1. Remove the `switch (eventType)` statement completely and replace it with a `handlers` / `strategy` mapping object.
  2. Explicitly model the three fallthrough chains in the strategy handlers:
     - `USER_LOGIN` logs `login:${data.userId}` and then invokes the `USER_ACTIVITY` handler logic (`runActivityLifecycle`).
     - `PURCHASE_START` sets `result.initiated = true` and then invokes `PURCHASE_COMPLETE` logic.
     - `ERROR` sets `result.severity = "high"`, emits `alert`, and then runs `WARNING` logic while preserving `result.severity = "high"`.
""",
    "E1-LS4": """
## Additional Procedural Decision Rules (Cross-File Type & Naming Boundaries)
- **Numeric Precision Cascade Across Pipeline Files (`Decimal` vs `float`):**
  1. Trace `Decimal` values from `extractor.py` through `validator.py`, `transformer.py`, and `enricher.py`.
  2. In `validator.py`, remove `record["amount"] = float(record["amount"])` so `record["amount"]` remains a `Decimal` throughout the pipeline and `enricher.py` compares `Decimal` to `Decimal` without binary floating-point drift.
- **Cross-Layer Naming Drift (GraphQL camelCase vs Python snake_case):**
  1. Compare `schema.graphql` (`userName`, `emailAddress`, `createdAt`, `postCount`, `isVerified`) against `resolvers/user_resolver.py` and `app.py`.
  2. Fix the mapping in the resolver layer (`resolvers/user_resolver.py` and `app.py`) so resolvers return camelCase keys matching `schema.graphql` (`userName`, `emailAddress`, `createdAt`, `postCount`, `isVerified`). Never modify `frontend/queries.graphql` to use snake_case.
""",
    "E1-LS5": """
## Additional Procedural Decision Rules (Multi-File & Semantic Merge Conflicts)
- **Multi-File Conflict with Function Rename + New Parameter (`utils.py`, `routes.py`, `services.py`, `public_tests/test_utils.py`):**
  1. Combine both branches' intent: use the new function name `process_data(data, mode="standard")` in `utils.py` (keeping the `mode="strict"` validation logic).
  2. Update all imports and call sites across `routes.py` (`process_data(items, mode=mode)` where `mode = request_data.get("mode", "standard")`), `services.py` (`process_data(records, mode="strict")`), and `public_tests/test_utils.py` (`process_data`), removing all conflict markers (`<<<<<<<`, `=======`, `>>>>>>>`).
- **Clean Auto-Merge with Semantic Function Name Collision (`validators.py`, `app.py`):**
  1. Even when git leaves zero conflict markers, inspect `validators.py` for duplicate function definitions (`def validate_input` defined twice: once for email, once for phone where the second overwrites the first).
  2. Rename the first to `validate_email` and the second to `validate_phone` in `validators.py`, and update `app.py` to import and call `validate_email(email)` and `validate_phone(phone)`.
""",
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("bash", "curl", "git", "jq", "nodejs", "npm", "ripgrep")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.22.1",
        "accelerate==1.15.0",
        "pytest==8.3.5",
        "pytest-json-report==1.5.0",
        "PyYAML==6.0.2",
        "flask==3.0.3",
        "werkzeug==3.0.3",
    )
    .add_local_dir(
        str(SEVB_ROOT / "benchmark" / "skills"),
        remote_path="/root/sevb/skills",
    )
)

# Add only the 10 pilot acquisition tasks to keep the Modal image fast and strictly isolated from T4-T6
for _tid, _slug in PILOT_TASK_SLUGS.items():
    image = image.add_local_dir(
        str(SEVB_ROOT / "benchmark" / "tasks" / _slug),
        remote_path=f"/root/sevb/tasks/{_slug}",
    )

app = modal.App(APP_NAME, image=image)


def _sanitize_leaked_readme(task_dir: Path, task_id: str) -> bool:
    """Remove leaked '# Fixture Plan' / 'Hidden checks:' from E1-LS3 README.md."""
    readme = task_dir / "README.md"
    if not readme.exists():
        return False
    txt = readme.read_text(encoding="utf-8", errors="ignore")
    if "# Fixture Plan" in txt or "Hidden checks:" in txt:
        # Keep only the high-level scenario description, strip Hidden checks & Process checks
        lines = []
        skip = False
        for line in txt.splitlines():
            if line.startswith("Hidden checks:") or line.startswith("Process checks:") or line.startswith("Key design notes:"):
                skip = True
            elif line.startswith("Public checks:"):
                skip = False
            if line.startswith("# Fixture Plan") or line.startswith("Role:") or line.startswith("Gap focus:"):
                continue
            if not skip:
                lines.append(line)
        readme.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return True
    return False


def _prepare_task_workspace(task_id: str, work_root: Path, sanitize_leaks: bool = True) -> Path:
    slug = PILOT_TASK_SLUGS[task_id]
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
    if sanitize_leaks:
        _sanitize_leaked_readme(task_dir, task_id)
    # Pre-run npm ci if package-lock.json exists and node_modules is missing
    if (task_dir / "package-lock.json").exists() and not (task_dir / "node_modules").exists():
        subprocess.run(["npm", "ci", "--ignore-scripts"], cwd=str(task_dir), capture_output=True)
    return task_dir


def _run_verifier(task_id: str, task_dir: Path, log_dir: Path) -> dict[str, Any]:
    slug = PILOT_TASK_SLUGS[task_id]
    src = Path(f"/root/sevb/tasks/{slug}")
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PROJECT_ROOT"] = str(task_dir)
    env["TASK_ROOT"] = str(task_dir)
    env["HARBOR_LOG_DIR"] = str(log_dir)
    env["PYTHON_BIN"] = "python3"
    proc = subprocess.run(
        ["bash", str(src / "tests" / "test.sh")],
        cwd=str(task_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    reward = 0.0
    if (log_dir / "reward.txt").exists():
        try:
            reward = float((log_dir / "reward.txt").read_text().strip())
        except ValueError:
            reward = 0.0
    outcome_rep = {}
    process_rep = {}
    if (log_dir / "outcome_report.json").exists():
        outcome_rep = json.loads((log_dir / "outcome_report.json").read_text())
    if (log_dir / "process_report.json").exists():
        process_rep = json.loads((log_dir / "process_report.json").read_text())

    def _all_pass(rep: dict) -> bool:
        if not rep:
            return False
        grps = [rep.get(k) for k in ("public", "hidden") if isinstance(rep.get(k), dict) and rep.get(k, {}).get("total", 0) > 0]
        return bool(grps) and all(g.get("passed", 0) == g.get("total", 0) for g in grps)

    outcome_passed = _all_pass(outcome_rep)
    process_passed = _all_pass(process_rep)
    return {
        "verifier_passed": reward >= 1.0,
        "reward": reward,
        "outcome_passed": outcome_passed,
        "process_passed": process_passed,
        "outcome_report": outcome_rep,
        "process_report": process_rep,
        "rc": proc.returncode,
    }


SYSTEM_PROMPT = """You are an autonomous software engineering agent working in `/root/task`.
Solve the task by inspecting files, running commands or tests, making minimal targeted edits, and verifying your fix.

You MUST respond with a single JSON action block in ```json ... ``` fences on every turn.
Available tools:
1. `{"tool": "bash", "command": "<shell command to run in /root/task>"}`
2. `{"tool": "read_file", "path": "<path relative to /root/task or absolute path like /skills/...>"}`
3. `{"tool": "write_file", "path": "<path relative to /root/task>", "content": "<full file content>"}`
4. `{"tool": "edit_file", "path": "<path relative to /root/task>", "old_str": "<exact string to replace>", "new_str": "<replacement string>"}`
5. `{"tool": "done", "summary": "<brief explanation of the root cause and fix>"}`

Rules:
- Output ONLY one JSON object inside ```json ... ``` per turn.
- Always inspect the relevant files before editing.
- After editing, run tests or verification commands via `bash` before calling `done`.
"""


def _extract_tool_call(text: str) -> dict[str, Any] | None:
    # Strip <think>...</think> blocks if present
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidates = [m.group(1)] if m else []
    # Also find balanced or greedy JSON objects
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


@app.function(gpu=GPU, timeout=60 * 35)
def run_pilot_shard(model_name: str, condition: str) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0_shard = time.time()
    # First: if condition == "oracle_check", verify all 10 tasks pass with solve.sh
    if model_name == "ORACLE":
        oracle_results = {}
        for tid in PILOT_TASK_IDS:
            slug = PILOT_TASK_SLUGS[tid]
            src = Path(f"/root/sevb/tasks/{slug}")
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                task_dir = _prepare_task_workspace(tid, tmp_p, sanitize_leaks=False)
                solve_txt = (src / "solution" / "solve.sh").read_text()
                env_solve = os.environ.copy()
                env_solve["TASK_ROOT"] = str(task_dir)
                if "/root/task/project" in solve_txt:
                    env_solve["PROJECT_ROOT"] = str(task_dir / "project")
                elif "/root/task/frontend-app" in solve_txt:
                    env_solve["PROJECT_ROOT"] = str(task_dir / "frontend-app")
                else:
                    env_solve["PROJECT_ROOT"] = str(task_dir)
                subprocess.run(["bash", str(src / "solution" / "solve.sh")], cwd=str(task_dir), env=env_solve, check=True)
                res = _run_verifier(tid, task_dir, tmp_p / "verifier")
                oracle_results[tid] = {
                    "verifier_passed": res["verifier_passed"],
                    "reward": res["reward"],
                    "outcome_passed": res["outcome_passed"],
                    "process_passed": res["process_passed"],
                }
        return {"model": "ORACLE", "condition": "oracle", "tasks": oracle_results}

    print(f"[Pilot] Loading {model_name} for condition={condition}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # Mount /skills/ on container filesystem for curated_mounted condition
    skills_mount = Path("/skills")
    if skills_mount.exists():
        shutil.rmtree(skills_mount)
    skills_mount.mkdir(parents=True, exist_ok=True)
    for fam_id, s_slug in E1_SKILL_SLUGS.items():
        dst = skills_mount / s_slug
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(f"/root/sevb/skills/{s_slug}/SKILL.md"), dst / "SKILL.md")

    task_results: dict[str, Any] = {}
    max_turns = 16

    for tid in PILOT_TASK_IDS:
        slug = PILOT_TASK_SLUGS[tid]
        fam_id = tid.rsplit("-T", 1)[0]
        s_slug = E1_SKILL_SLUGS[fam_id]
        src_task = Path(f"/root/sevb/tasks/{slug}")
        orig_instr = (src_task / "instruction.md").read_text(encoding="utf-8")

        if condition == "no_skill":
            user_prompt = f"# Task\n\n{orig_instr.strip()}\n"
        elif condition == "curated_mounted":
            # Exact PromptBuilder._format_learning_skill_hint()
            hint = (
                "# Skill Library\n\n"
                "A shared skill library is mounted at `/skills/`.\n\n"
                "**BEFORE writing any solution code, you MUST:**\n\n"
                "1. List the library: `ls /skills/`.\n"
                "2. For each skill folder, read its `SKILL.md` and inspect the YAML frontmatter `description` field.\n"
                "3. If any `description`'s 'when to use' plausibly matches this task -> read the full `SKILL.md` body and FOLLOW its workflow / gotchas.\n"
                "4. Only solve from scratch if the library is empty or every description is clearly unrelated.\n"
            )
            user_prompt = f"# Task\n\n{orig_instr.strip()}\n\n{hint}"
        elif condition == "high_quality_skill_direct":
            base_skill = Path(f"/root/sevb/skills/{s_slug}/SKILL.md").read_text(encoding="utf-8")
            supplement = HIGH_QUALITY_GAP_SUPPLEMENTS[fam_id]
            user_prompt = (
                f"# Task\n\n{orig_instr.strip()}\n\n"
                f"# Active Procedural Skill (`{s_slug}`)\n\n"
                f"Follow this verified procedural skill step-by-step to solve the task:\n\n"
                f"{base_skill.strip()}\n\n{supplement.strip()}\n"
            )
        else:
            raise ValueError(f"Unknown condition: {condition}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            task_dir = _prepare_task_workspace(tid, tmp_p, sanitize_leaks=True)
            # Symlink /root/task to task_dir so absolute paths /root/task/... work identically to Docker!
            root_task = Path("/root/task")
            if root_task.is_symlink() or root_task.exists():
                if root_task.is_symlink() or root_task.is_file():
                    root_task.unlink()
                else:
                    shutil.rmtree(root_task)
            root_task.symlink_to(task_dir)

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]

            valid_tool_calls = 0
            parse_errors = 0
            bash_calls = 0
            read_calls = 0
            write_or_edit_calls = 0
            skills_touched: set[str] = set()
            called_done = False
            total_in_tokens = 0
            total_out_tokens = 0
            t0_task = time.time()

            for turn in range(max_turns):
                try:
                    prompt_str = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    prompt_str = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )

                inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)
                n_in = int(inputs["input_ids"].shape[1])
                total_in_tokens += n_in

                with torch.no_grad():
                    gen_ids = model.generate(
                        **inputs,
                        max_new_tokens=1536,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                out_ids = gen_ids[0][n_in:]
                n_out = int(out_ids.shape[0])
                total_out_tokens += n_out
                resp_text = tokenizer.decode(out_ids, skip_special_tokens=True)
                messages.append({"role": "assistant", "content": resp_text})

                tc = _extract_tool_call(resp_text)
                if tc is None:
                    parse_errors += 1
                    messages.append({
                        "role": "user",
                        "content": "ERROR: Could not parse a valid JSON tool call. Respond with ONLY one ```json {\"tool\": ...} ``` block.",
                    })
                    continue

                valid_tool_calls += 1
                tname = str(tc.get("tool", ""))

                # Track skill paths touched (same regex as TrajectoryExtractor)
                for m_sk in re.finditer(r"/skills/([A-Za-z0-9_\-]+)", json.dumps(tc)):
                    skills_touched.add(m_sk.group(1))

                if tname == "done":
                    called_done = True
                    break
                elif tname == "bash":
                    bash_calls += 1
                    cmd = str(tc.get("command", ""))
                    try:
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
                    target = Path(rpath) if rpath.startswith("/") else (task_dir / rpath)
                    if target.exists() and target.is_file():
                        obs = target.read_text(encoding="utf-8", errors="replace")[:4000]
                    else:
                        obs = f"Error: File not found: {rpath}"
                elif tname == "write_file":
                    write_or_edit_calls += 1
                    wpath = str(tc.get("path", ""))
                    content = str(tc.get("content", ""))
                    target = Path(wpath) if wpath.startswith("/") else (task_dir / wpath)
                    if str(target).startswith("/skills"):
                        obs = "Error: /skills is read-only."
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(content, encoding="utf-8")
                        obs = f"Wrote {len(content)} chars to {wpath}."
                elif tname == "edit_file":
                    write_or_edit_calls += 1
                    epath = str(tc.get("path", ""))
                    old_s = str(tc.get("old_str", ""))
                    new_s = str(tc.get("new_str", ""))
                    target = Path(epath) if epath.startswith("/") else (task_dir / epath)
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
                    turn_notice += " REMINDER: You have not made any file edits yet. Apply your fix with edit_file or write_file soon."
                messages.append({"role": "user", "content": f"{turn_notice}\n{obs}"})

            ver_res = _run_verifier(tid, task_dir, tmp_p / "verifier")
            failed_names = []
            for grp_name, rep_d in [("out", ver_res["outcome_report"]), ("proc", ver_res["process_report"])]:
                if isinstance(rep_d, dict):
                    for sec in ("public", "hidden"):
                        for r_item in (rep_d.get(sec) or {}).get("results", []) or []:
                            if not r_item.get("passed", True):
                                failed_names.append(f"{grp_name}:{r_item.get('name')}")
            elapsed = round(time.time() - t0_task, 2)
            print(
                f"[{model_name} | {condition} | {tid}] "
                f"passed={ver_res['verifier_passed']} (out={ver_res['outcome_passed']}, proc={ver_res['process_passed']}) "
                f"reward={ver_res['reward']:.3f} turns={turn+1} edits={write_or_edit_calls} err={parse_errors} ({elapsed}s) failed={failed_names[:4]}"
            )
            task_results[tid] = {
                "task_id": tid,
                "slug": slug,
                "verifier_passed": ver_res["verifier_passed"],
                "outcome_passed": ver_res["outcome_passed"],
                "process_passed": ver_res["process_passed"],
                "reward": ver_res["reward"],
                "failed_tests": failed_names,
                "turns_used": turn + 1,
                "valid_tool_calls": valid_tool_calls,
                "parse_errors": parse_errors,
                "bash_calls": bash_calls,
                "read_calls": read_calls,
                "write_or_edit_calls": write_or_edit_calls,
                "skills_touched": sorted(skills_touched),
                "called_done": called_done,
                "input_tokens": total_in_tokens,
                "output_tokens": total_out_tokens,
                "elapsed_sec": elapsed,
            }

    n_tasks = len(task_results)
    summary = {
        "model": model_name,
        "condition": condition,
        "n_tasks": n_tasks,
        "lsr_verifier_pass_rate": sum(1 for r in task_results.values() if r["verifier_passed"]) / n_tasks,
        "outcome_pass_rate": sum(1 for r in task_results.values() if r["outcome_passed"]) / n_tasks,
        "process_pass_rate": sum(1 for r in task_results.values() if r["process_passed"]) / n_tasks,
        "mean_reward": sum(r["reward"] for r in task_results.values()) / n_tasks,
        "t1_canonical_pass_rate": sum(1 for k, r in task_results.items() if k.endswith("-T1") and r["verifier_passed"]) / 5.0,
        "t2_enriched_pass_rate": sum(1 for k, r in task_results.items() if k.endswith("-T2") and r["verifier_passed"]) / 5.0,
        "mean_turns": sum(r["turns_used"] for r in task_results.values()) / n_tasks,
        "total_valid_tool_calls": sum(r["valid_tool_calls"] for r in task_results.values()),
        "total_parse_errors": sum(r["parse_errors"] for r in task_results.values()),
        "tool_call_validity_rate": (
            sum(r["valid_tool_calls"] for r in task_results.values())
            / max(1, sum(r["valid_tool_calls"] + r["parse_errors"] for r in task_results.values()))
        ),
        "mean_skills_touched_count": sum(len(r["skills_touched"]) for r in task_results.values()) / n_tasks,
        "shard_elapsed_sec": round(time.time() - t0_shard, 2),
        "tasks": task_results,
    }
    return summary


@app.local_entrypoint()
def main():
    models = [
        "Qwen/Qwen3-4B",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        "Qwen/Qwen2.5-Coder-14B-Instruct",
    ]
    conditions = [
        "no_skill",
        "curated_mounted",
        "high_quality_skill_direct",
    ]

    # Spawn all 9 (model, condition) shards in parallel!
    handles = []
    for m in models:
        for c in conditions:
            handles.append((m, c, run_pilot_shard.spawn(m, c)))

    out_all: dict[str, Any] = {"shards": []}
    for m, c, h in handles:
        res = h.get()
        out_all["shards"].append(res)
        print(
            f"[SUMMARY] {m} | {c:26s} -> "
            f"LSR={res['lsr_verifier_pass_rate']*100:.1f}% "
            f"(T1={res['t1_canonical_pass_rate']*100:.1f}%, T2={res['t2_enriched_pass_rate']*100:.1f}%) "
            f"Outcome={res['outcome_pass_rate']*100:.1f}% Process={res['process_pass_rate']*100:.1f}% "
            f"Reward={res['mean_reward']*100:.1f}% ToolValid={res['tool_call_validity_rate']*100:.1f}%"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "skillevolbench_pilot_v2_results.json"
    out_path.write_text(json.dumps(out_all, indent=2))
    print(f"Saved pilot v2 results to {out_path}")
