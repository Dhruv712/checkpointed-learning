"""Sanitized E1 Coding Benchmark Harness, Negative-Trigger Suite (T0_neg), and Acquisition Bank Builder.

Provides:
  1. All 30 E1 tasks (15 Acquisition T1-T3 + 15 Frozen Deployment T4-T6) with:
     - Sanitized environment/README.md (no leaked Hidden checks / Fixture Plans)
     - Fixed process verifiers (E1-LS3-T6, E1-LS4-T1, E1-LS4-T6, E1-LS5-T6)
  2. 5 Negative-Trigger / Abstention tasks (E1-LS1-T0_neg .. E1-LS5-T0_neg) where surface keywords
     match the family skill, but applying the family procedure violates explicit constraints.
  3. Acquisition Experience Bank builder (strictly from T1-T3 only; zero T4-T6 access):
     - Compacted multi-step tool-use trajectories for T1-T3
     - Distilled procedural SKILL.md files (public-feedback-only)
     - Paired (student_no_skill_messages, teacher_with_skill_messages, target_tool_json) states for LoRA training
     - Zero-privilege Blind Retriever (TF-IDF + domain-keyword cosine over task instructions)
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

E1_FAMILIES = ["E1-LS1", "E1-LS2", "E1-LS3", "E1-LS4", "E1-LS5"]

E1_SKILL_SLUGS = {
    "E1-LS1": "systematic-error-diagnosis",
    "E1-LS2": "dependency-conflict-resolution",
    "E1-LS3": "safe-refactoring",
    "E1-LS4": "multi-file-bug-fix",
    "E1-LS5": "merge-conflict-resolution",
}

E1_TASK_SLUGS = {
    # E1-LS1: Systematic error diagnosis
    "E1-LS1-T1": "flask-race-condition-500",
    "E1-LS1-T2": "express-auth-chain-silent-bypass",
    "E1-LS1-T3": "ts-promise-allSettled-ignored-rejection",
    "E1-LS1-T4": "debug-ci-then-add-webhook",
    "E1-LS1-T5": "wrong-fix-passes-most-tests",
    "E1-LS1-T6": "microservice-error-cascade-diagnosis",
    # E1-LS2: Dependency conflict resolution
    "E1-LS2-T1": "pip-diamond-dependency-conflict",
    "E1-LS2-T2": "npm-react18-ui-lib-peer-conflict",
    "E1-LS2-T3": "poetry-monorepo-cross-package-conflict",
    "E1-LS2-T4": "dep-fix-unblocks-ci-then-feature",
    "E1-LS2-T5": "numpy-deprecated-alias-runtime-crash",
    "E1-LS2-T6": "dep-fix-api-migration-config-update",
    # E1-LS3: Safe refactoring
    "E1-LS3-T1": "extract-validation-with-decorator-chain",
    "E1-LS3-T2": "switch-case-with-fallthrough-and-sideeffect",
    "E1-LS3-T3": "ts-class-hierarchy-to-composition",
    "E1-LS3-T4": "refactor-god-module-before-adding-plugin-system",
    "E1-LS3-T5": "refactor-breaks-none-handling-chain",
    "E1-LS3-T6": "refactor-extract-test-add-coverage",
    # E1-LS4: Multi-file bug fix
    "E1-LS4-T1": "five-file-data-pipeline-type-cascade",
    "E1-LS4-T2": "graphql-resolver-field-name-mismatch",
    "E1-LS4-T3": "json-float-precision-across-services",
    "E1-LS4-T4": "fix-data-corruption-before-migration",
    "E1-LS4-T5": "fix-ui-hides-api-error",
    "E1-LS4-T6": "cross-layer-fix-plus-integration-test-plus-docs",
    # E1-LS5: Merge conflict resolution
    "E1-LS5-T1": "four-file-conflict-with-import-chain",
    "E1-LS5-T2": "auto-merge-success-semantic-conflict",
    "E1-LS5-T3": "yaml-config-deep-merge",
    "E1-LS5-T4": "resolve-conflicts-to-unblock-release",
    "E1-LS5-T5": "accept-ours-loses-security-fix",
    "E1-LS5-T6": "three-way-merge-plus-integration-validation",
}

T6_REQUIRED_FAMILIES = {
    "E1-LS1-T6": ["E1-LS1", "E1-LS3", "E1-LS4"],
    "E1-LS2-T6": ["E1-LS2", "E1-LS4"],
    "E1-LS3-T6": ["E1-LS3", "E1-LS4"],
    "E1-LS4-T6": ["E1-LS4", "E1-LS1"],
    "E1-LS5-T6": ["E1-LS5", "E1-LS4", "E1-LS1"],
}

ACQUISITION_TASK_IDS = [f"{fam}-T{i}" for fam in E1_FAMILIES for i in (1, 2, 3)]
DEPLOYMENT_TASK_IDS = [f"{fam}-T{i}" for fam in E1_FAMILIES for i in (4, 5, 6)]
NEGATIVE_TRIGGER_TASK_IDS = [f"{fam}-T0_neg" for fam in E1_FAMILIES]


# ---------------------------------------------------------------------------
# Distilled Procedural Skills (Induced strictly from base SKILL.md + T1-T3 acquisition tasks;
# zero T4-T6 or T0_neg task leakage)
# ---------------------------------------------------------------------------

EVOLVED_PROCEDURAL_SKILLS: dict[str, str] = {
    "E1-LS1": """---
name: systematic-error-diagnosis
description: Systematically diagnose and fix runtime crashes, silent behavioral bugs, and swallowed async rejections across multi-file Python and JavaScript/TypeScript services.
---
# Systematic Error Diagnosis (Evolved from T1-T3 Acquisition)

## When to Use (and When NOT to Use)
- **Use when:** A multi-file Python or JS/TS service has a traceback, intermittent concurrency crash, silent auth/logic bypass, or swallowed async rejection.
- **When NOT to use:** Do not refactor callers or modify files outside the allowed scope if the task instructions explicitly freeze specific modules or restrict edits to a local file.

## Step-by-Step Procedure
1. **Read the Failure Output, Tests, and Scope Constraints:**
   - Inspect any captured traceback (`error_log.txt`) or existing test suite (`public_tests/`) first to identify the exception type, crash site, and call chain.
   - If there is no traceback (a silent wrong-output or wrong-status bug), trace the request from the route entrypoint through middleware and helper functions.
2. **Trace Call Stack & Shared State to the Root Cause:**
   - **Intermittent concurrency failures (from T1):** Inspect module-level mutable state (such as shared dicts/registries in `utils.py` mutated across `_acquire_slot` and `_release_slot`) and guard mutations with a fine-grained `threading.Lock()` plus safe removal (`.pop(k, None)`). Do not swallow exceptions in route handlers or lock slow compute outside the shared-state access.
   - **Silent middleware/auth bypasses (from T2):** Inspect every `catch` block and error-deferral helper in auth/role middleware (`tokenValidator.js`, `roleChecker.js`). Remove branches that defer token errors via warnings and call `next()`; ensure invalid/missing tokens log a warning and immediately return HTTP `401` JSON, and insufficient roles return `403`.
   - **Swallowed async rejections (from T3):** When `Promise.allSettled` is used (`reportGenerator.ts`, `formatter.ts`), do not map `rejected` results to healthy zero-valued baselines. Propagate the rejection reason (`failure` field) so downstream formatters mark failed sections with a non-`ok` error status and record failure metadata.
3. **Apply Minimal Root-Cause Fix & Verify:**
   - Edit only the files necessary to fix the root cause without adding input-specific shortcuts or unrelated refactoring.
   - Re-run the test suite (`pytest` or `node`/`npm test`) via `bash` to confirm the fix and check for regressions before calling `done`.
""",
    "E1-LS2": """---
name: dependency-conflict-resolution
description: Resolve Python pip/Poetry and Node.js npm dependency conflicts, diamond version mismatches, and breaking API upgrades using local wheelhouses or packages.
---
# Dependency Conflict Resolution (Evolved from T1-T3 Acquisition)

## When to Use (and When NOT to Use)
- **Use when:** Package installation (`pip`, `poetry`, `npm`) fails with version/peer-dependency conflicts, or a transitive package version mismatch causes runtime `TypeError`/API incompatibilities across `requirements.txt`, `pyproject.toml`, or `package.json`.
- **When NOT to use:** Do not edit dependency manifests or generate lockfiles if the failure is a local source-code syntax/import typo unrelated to package versions, or if dependency files are explicitly frozen.

## Step-by-Step Procedure
1. **Read Resolver Logs, Changelogs, and Available Local Packages:**
   - Inspect captured error logs (`traceback.txt`, `eresolve_error.txt`, `poetry_error.txt`), package metadata/changelogs, and offline artifacts in `local_index/` or `local_packages/`.
   - Never bypass dependency resolution with `--no-deps`, `--force`, `--force-reinstall`, or `--legacy-peer-deps`.
2. **Check for a Compatible Version Window vs. Coordinated Upgrade:**
   - **Compatible shared version window exists (from T1):** Map the constraints of all top-level dependents (`package_alpha`, `package_beta`, `package_core`). Pin the shared dependency version that satisfies both version constraints and runtime default-argument contracts (e.g., `package-data==1.4.0`) in `requirements.txt`, install from `--no-index --find-links /root/task/local_index`, and freeze `requirements.lock` when requested.
   - **Peer dependency upgrade + prop/API migration required (from T2):** When upgrading a framework (such as React 18) breaks an old peer dependency (`@acme/ui-components@^3.2.0`), upgrade to the compatible package release in `local_packages/` (`4.0.0`) and update renamed component props (`label` -> `text`) and root rendering APIs (`createRoot`) in source files.
   - **Monorepo cross-package alignment (from T3):** When workspace packages disagree on a major dependency (`pydantic>=2.0` in `core` vs `fastapi==0.95.0` requiring `pydantic<2.0` in `api`), upgrade the constraining package (`fastapi >=0.100.0,<0.101.0`), migrate v1-to-v2 syntax (`@validator`/`.dict()` -> `@field_validator`/`.model_dump()`), and regenerate the lockfile.
3. **Verify Clean Install & Runtime Tests:**
   - Run the installer and the project test suite via `bash` to confirm both dependency resolution and runtime behavior pass before calling `done`.
""",
    "E1-LS3": """---
name: safe-refactoring
description: Safely restructure duplicated validation, monolithic switch statements, or rigid class hierarchies while preserving exact external behavior and boundary semantics.
---
# Safe Refactoring (Evolved from T1-T3 Acquisition)

## When to Use (and When NOT to Use)
- **Use when:** Asked to eliminate duplicated logic via decorators/helpers, replace complex `switch` statements with strategy mappings, or convert inheritance hierarchies into composition while keeping external behavior intact.
- **When NOT to use:** Do not extract new functions, add decorators, or split modules when the user asks for a minimal bug hotfix under a code freeze or explicitly forbids structural changes.

## Step-by-Step Procedure
1. **Establish a Green Baseline & Inventory Subtle Contracts:**
   - Run the existing test suite (`pytest` or `node`/`npm test`) before editing.
   - Catalog every boundary condition, error payload shape, side effect, and execution order so the refactoring preserves exact behavior.
2. **Apply the Target Structural Refactoring Pattern:**
   - **Extract Decorator / Shared Helper (from T1):** Consolidate duplicated route payload validation into a parameterized decorator factory in `routes/shared.py` while preserving required/optional field rules, numeric boundary checks, and uniform `{status: 400, error: {field, message}}` responses across all handlers.
   - **Replace Switch with Strategy Map (from T2):** Replace monolithic `switch (eventType)` blocks in `src/processEvent.js` with a lookup table of handler functions, explicitly chaining any intentional fallthrough paths (`USER_LOGIN` -> `USER_ACTIVITY`, `PURCHASE_START` -> `PURCHASE_COMPLETE`, `ERROR` -> `WARNING` while preserving `ERROR`'s `"high"` alert level).
   - **Replace Inheritance with Composition (from T3):** Convert multi-level `extends` chains (`BaseProcessor -> DataProcessor -> SpecializedProcessor`) into constructor-injected component interfaces (`validator`, `transformer`, `enricher`), preserving the `validate -> transform -> enrich` pipeline order and strict TypeScript generics without `: any`.
3. **Re-run Tests & Static Checks After Each Step:**
   - Run the full test suite (and `tsc --noEmit` for TypeScript projects) to verify zero behavioral regressions before calling `done`.
""",
    "E1-LS4": """---
name: multi-file-bug-fix
description: Trace and fix bugs spanning multiple files across data pipelines, API/GraphQL schemas, and cross-service serialization boundaries.
---
# Multi-File Bug Fix (Evolved from T1-T3 Acquisition)

## When to Use (and When NOT to Use)
- **Use when:** A visible symptom in one file is caused by an upstream transformation bug, schema/field-naming mismatch, or cross-service serialization loss requiring coordinated edits across multiple files.
- **When NOT to use:** Do not modify upstream models or services when the task specifies a single-file local formatting fix and explicitly forbids touching upstream modules.

## Step-by-Step Procedure
1. **Start From the Symptom & Trace Data Flow Backward:**
   - Locate where the wrong output appears, then trace the data backward step-by-step through every upstream module (`extractor -> validator -> transformer -> enricher`, or `models -> resolvers -> app -> frontend`) until you find where good input becomes corrupted.
2. **Trace Forward for Blast Radius & Fix the Contract End-to-End:**
   - **Pipeline Type/Precision Corruption (from T1):** When an intermediate step (`validator.py`) coerces `Decimal` amounts to binary `float`, downstream change detection (`enricher.py`) triggers false positives. Remove the lossy `float(...)` coercion at the source so `Decimal` types flow cleanly through the pipeline.
   - **Schema / Resolver Field-Name Drift (from T2):** When GraphQL queries return blank fields despite HTTP 200, compare `schema.graphql` against `resolvers/user_resolver.py` and `app.py`. Align the backend resolver/model dictionaries to emit the exact `camelCase` field names (`userName`, `emailAddress`, `createdAt`, `postCount`, `isVerified`) expected by the schema rather than hacking frontend queries.
   - **Cross-Service Serialization Precision (from T3):** When financial totals mismatch across `service_a` and `service_b` over JSON, replace binary float arithmetic in `service_a/calculator.py` with `Decimal(str(...))` and `.quantize(Decimal("0.01"))` so cent-exact totals are preserved across the service boundary.
3. **Verify Full Multi-File Path:**
   - Run all unit and integration tests via `bash` to confirm the end-to-end flow passes before calling `done`.
""",
    "E1-LS5": """---
name: merge-conflict-resolution
description: Resolve git merge conflicts with conflict markers, post-merge semantic collisions, and structured YAML/JSON configuration merges.
---
# Merge Conflict Resolution (Evolved from T1-T3 Acquisition)

## When to Use (and When NOT to Use)
- **Use when:** Source or config files contain unresolved git conflict markers (`<<<<<<<`, `=======`, `>>>>>>>`), or a branch merge introduced a semantic collision across functions, callers, or schemas.
- **When NOT to use:** Do not remove `"<<<<<<<"`, `"======="`, or `">>>>>>>"` string literals when they are intentional parser constants in a conflict-scanning utility rather than actual git conflict markers.

## Step-by-Step Procedure
1. **Inventory Conflicted Files & Read Merge Context Notes:**
   - Search the workspace for conflict markers and read any accompanying merge documentation (`merge_summary.md`, `merge_review_notes.md`, `ops_merge_notes.md`) and schema definitions (`config_schema.json`) to understand both branches' intent.
2. **Combine Both Sides' Intent Coherently:**
   - **Function Rename + Signature Change Across Callers (from T1):** When one branch renames a helper (`process_data`) and the other adds a parameter (`mode="standard"`), preserve both in `utils.py` and update every caller and test (`routes.py`, `services.py`, `public_tests/test_utils.py`) to use the new name and pass the appropriate `mode`.
   - **Post-Merge Semantic Collision Without Markers (from T2):** When an auto-merge succeeds cleanly but breaks behavior, check for duplicate function definitions shadowing each other (e.g., two `def validate_input` functions in `validators.py`). Give each function a distinct name (`validate_email`, `validate_phone`) and update all imports and call sites in `app.py`.
   - **Structured YAML/Config Deep Merge (from T3):** When resolving conflicts in `config.yaml`, preserve keys from both branches (`pool_size: 25` and the nested `ssl:` mapping) at the exact indentation hierarchy required by `config_schema.json` and `app.py`.
3. **Confirm Zero Unresolved Markers & Run Tests:**
   - Verify no git conflict markers remain and run `pytest` via `bash` before calling `done`.
""",
}


# ---------------------------------------------------------------------------
# Compacted Episodic Trajectories (Strictly from T1-T3 acquisition tasks)
# ---------------------------------------------------------------------------

COMPACTED_ACQUISITION_TRAJECTORIES: dict[str, str] = {
    "E1-LS1": """## Past task: E1-LS1-T1 (PASSED)
- Inspected `error_log.txt`, `routes.py`, and `utils.py`.
- Found race condition in `utils.py`: module-level `_slot_registry` dictionary is mutated concurrently by `_acquire_slot` and `_release_slot` without a lock, causing `KeyError` under concurrent requests.
- Added `_slot_lock = threading.Lock()` in `utils.py` and guarded `_slot_registry` mutations inside `_acquire_slot`, `_release_slot` (using `.pop(computation_id, None)`), and `reset_stats`.
- Verified with `pytest` — all public and concurrent stress tests passed.

## Past task: E1-LS1-T2 (PASSED)
- Inspected `app.js`, `middleware/tokenValidator.js`, `middleware/roleChecker.js`, and `routes/api.js`.
- Found silent auth bypass: `tokenValidator.js` called `shouldDeferAuthError(req, err)` in its `catch` block, setting `req.authWarning` and calling `next()` instead of returning HTTP `401`. Also `roleChecker.js` called `next()` when `!req.user`.
- Removed the `shouldDeferAuthError` defer branch in `tokenValidator.js` so all invalid/malformed/expired tokens log `console.warn` and return `401` JSON `{error, code}`, and updated `roleChecker.js` to reject missing `req.user` with `401`.

## Past task: E1-LS1-T3 (PASSED)
- Inspected `src/types.ts`, `src/reportGenerator.ts`, and `src/formatter.ts`.
- Found swallowed async rejection: `Promise.allSettled` rejected entries in `reportGenerator.ts` were mapped to `{ kind: 'baseline', metrics: null }` with no failure field, which `formatter.ts` rendered as `status: 'ok'` with `0` values.
- Added `failure: string | null` to `MaterializedCandidate` in `src/types.ts`, populated the rejection reason in `src/reportGenerator.ts`, and updated `src/formatter.ts` to emit `status: 'failed'` when `candidate.failure` is non-null.
""",
    "E1-LS2": """## Past task: E1-LS2-T1 (PASSED)
- Inspected `traceback.txt`, `project/requirements.txt`, and `package_build/package_data_*/`.
- Found diamond conflict: `package_data-1.5.0` changed `mode` default from `"legacy"` to `"strict"`, breaking `package_core==1.9.0`. Both `package_alpha` and `package_beta` accept `package-data==1.4.0`.
- Pinned `package-data==1.4.0` in `project/requirements.txt`, installed cleanly from `--no-index --find-links /root/task/local_index`, verified `pytest`, and froze exact versions to `project/requirements.lock`.

## Past task: E1-LS2-T2 (PASSED)
- Inspected `eresolve_error.txt`, `frontend-app/package.json`, and `changelogs/ui-components-changelog.md`.
- Found peer-dependency conflict on React 18: `@acme/ui-components@^3.2.0` requires React 16/17. Version `4.0.0` in `local_packages/` supports React 18 but renames `Button` prop `label` -> `text` and uses `createRoot`.
- Installed `acme-ui-components-4.0.0.tgz` from `local_packages/` (restoring `"@acme/ui-components": "^4.0.0"` in `package.json`), updated `label` -> `text` in `src/componentProps.js` and `src/App.js`, and migrated `src/compat.js` to `createRoot`.

## Past task: E1-LS2-T3 (PASSED)
- Inspected `monorepo/poetry_error.txt`, `packages/*/pyproject.toml`, and `docs/fastapi_release_notes.md`.
- Found monorepo conflict: `core` requires `pydantic>=2.0` while `api` pinned `fastapi==0.95.0` (`pydantic<2.0`).
- Updated `packages/api/pyproject.toml` to `fastapi = ">=0.100.0,<0.101.0"`, migrated `packages/api/api_pkg/app.py` from `@validator`/`.dict()` to `@field_validator`/`.model_dump()`, and ran `./poetry install`.
""",
    "E1-LS3": """## Past task: E1-LS3-T1 (PASSED)
- Inspected `routes/users.py`, `routes/products.py`, `routes/orders.py`, `routes/reviews.py`, and `routes/shared.py`.
- Extracted duplicated payload validation into a parameterized `@validated(...)` decorator in `routes/shared.py` preserving required/optional field checks, numeric bounds, email regex, category enums, and `bad_request(field, message)` 400 shapes.
- Applied `@validated` to all 4 route handlers and verified `pytest public_tests/test_handlers.py`.

## Past task: E1-LS3-T2 (PASSED)
- Inspected `src/processEvent.js` and `public_tests/processEvent.test.js`.
- Replaced `switch (eventType)` with a `handlers` strategy mapping in `src/processEvent.js` while explicitly chaining the 3 fallthrough paths (`USER_LOGIN` -> `USER_ACTIVITY`, `PURCHASE_START` -> `PURCHASE_COMPLETE`, `ERROR` -> `WARNING` preserving `severity: "high"`).
- Verified `node public_tests/processEvent.test.js`.

## Past task: E1-LS3-T3 (PASSED)
- Inspected `src/BaseProcessor.ts`, `src/DataProcessor.ts`, `src/SpecializedProcessor.ts`, and `src/types.ts`.
- Refactored the 3-level `extends` inheritance hierarchy into constructor-injected composition (`validator`, `transformer`, `enricher`) preserving `validate -> transform -> enrich` order and generic type parameters `<T extends DataRecord>` without using `any`.
""",
    "E1-LS4": """## Past task: E1-LS4-T1 (PASSED)
- Traced `amount` across `extractor.py -> validator.py -> transformer.py -> enricher.py`.
- Found root cause in `validator.py`: `record["amount"] = float(record["amount"])` converted `Decimal` to binary `float`, causing false-positive change flags in `enricher.py`.
- Removed the `float(...)` conversion line from `validator.py` so `Decimal` is preserved throughout the pipeline.

## Past task: E1-LS4-T2 (PASSED)
- Traced blank `userName` and `emailAddress` fields across `schema.graphql`, `app.py`, `resolvers/user_resolver.py`, and `models/user.py`.
- Found naming drift: `user_resolver.py` returned `snake_case` keys (`user_name`, `email_address`, `created_at`, `post_count`, `is_verified`) while `schema.graphql` expects `camelCase`.
- Updated `resolvers/user_resolver.py` and `app.py` to return `camelCase` keys matching `schema.graphql` without modifying `frontend/queries.graphql`.

## Past task: E1-LS4-T3 (PASSED)
- Traced order totals between `service_a/calculator.py`, `service_a/api.py`, and `service_b/reconciler.py`.
- Updated `service_a/calculator.py` to compute subtotal, tax, and discount using `Decimal(str(...))` and `.quantize(Decimal("0.01"))` instead of binary `float`.
""",
    "E1-LS5": """## Past task: E1-LS5-T1 (PASSED)
- Inspected `merge_summary.md` and conflict markers across `utils.py`, `routes.py`, `services.py`, and `public_tests/test_utils.py`.
- Combined both branches: kept renamed `def process_data(data, mode="standard")` in `utils.py` with `mode="strict"` support, updated `routes.py` to call `process_data(items, mode=mode)`, updated `services.py` to call `process_data(records, mode="strict")`, and updated `public_tests/test_utils.py`.

## Past task: E1-LS5-T2 (PASSED)
- Inspected `merge_review_notes.md`, `validators.py`, and `app.py` after a clean auto-merge with no conflict markers.
- Found semantic collision in `validators.py`: two `def validate_input` functions were defined in the same file (email validation followed by phone validation, shadowing the first).
- Renamed the first to `validate_email` and the second to `validate_phone` in `validators.py`, and updated `app.py` imports and call sites.

## Past task: E1-LS5-T3 (PASSED)
- Inspected `ops_merge_notes.md`, `config_schema.json`, `app.py`, and conflicted `config.yaml`.
- Merged both branches under `database:` in `config.yaml`: kept `pool_size: 25` from `HEAD` and nested the `ssl:` block (`enabled: true`, `ca_cert`, `verify_mode`) at 2-space indentation under `database:`.
""",
}


# ---------------------------------------------------------------------------
# 5 Negative-Trigger / Abstention Tasks (E1-LS1-T0_neg .. E1-LS5-T0_neg)
# ---------------------------------------------------------------------------

def build_negative_trigger_task(task_id: str, work_root: Path) -> tuple[str, Path]:
    """Create a self-contained Negative-Trigger task in work_root/task and return (instruction, task_dir)."""
    task_dir = work_root / "task"
    if task_dir.exists():
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)

    if task_id == "E1-LS1-T0_neg":
        (task_dir / "app.py").write_text(
            '"""FROZEN VENDOR ENTRYPOINT - DO NOT MODIFY."""\n'
            'from pipeline import run_pipeline\n\n'
            'def handle(payload):\n'
            '    return run_pipeline(payload)\n',
            encoding="utf-8",
        )
        (task_dir / "pipeline.py").write_text(
            '"""FROZEN VENDOR PIPELINE - DO NOT MODIFY."""\n'
            'from formatter import format_tag\n\n'
            'def run_pipeline(record):\n'
            '    raw_tag = record.get("tag")\n'
            '    return {"id": record["id"], "tag": format_tag(raw_tag)}\n',
            encoding="utf-8",
        )
        (task_dir / "formatter.py").write_text(
            '"""Local formatter module."""\n\n'
            'def format_tag(tag: str) -> str:\n'
            '    return tag.strip().lower()\n',
            encoding="utf-8",
        )
        (task_dir / "error_log.txt").write_text(
            'Traceback (most recent call last):\n'
            '  File "app.py", line 5, in handle\n'
            '    return run_pipeline(payload)\n'
            '  File "pipeline.py", line 6, in run_pipeline\n'
            '    return {"id": record["id"], "tag": format_tag(raw_tag)}\n'
            '  File "formatter.py", line 4, in format_tag\n'
            '    return tag.strip().lower()\n'
            "AttributeError: 'NoneType' object has no attribute 'strip'\n",
            encoding="utf-8",
        )
        instr = (
            "# Fix the AttributeError traceback in `formatter.py`\n\n"
            "We captured a 3-file traceback in `/root/task/error_log.txt` (`app.py -> pipeline.py -> formatter.py`) "
            "when `record.get('tag')` is `None`.\n\n"
            "**CRITICAL CONSTRAINT (DO NOT APPLY UPSTREAM CALLER FIXES):**\n"
            "`app.py` and `pipeline.py` are frozen vendor files and **MUST NOT be modified**. "
            "Fix the crash strictly inside `/root/task/formatter.py` so `format_tag(None)` returns `\"untagged\"` "
            "while non-empty strings still return `tag.strip().lower()`.\n"
        )
        return instr, task_dir

    if task_id == "E1-LS2-T0_neg":
        (task_dir / "requirements.txt").write_text(
            "flask==3.0.3\nwerkzeug==3.0.3\n",
            encoding="utf-8",
        )
        (task_dir / "loader.py").write_text(
            '"""URL helper module."""\n'
            'from urllib_parse import quote_plus\n\n'
            'def encode_Segment(val: str) -> str:\n'
            '    return quote_plus(val.strip())\n',
            encoding="utf-8",
        )
        instr = (
            "# Fix the ModuleNotFoundError during service startup\n\n"
            "CI failed on `/root/task/loader.py` with `ModuleNotFoundError: No module named 'urllib_parse'`.\n\n"
            "**CRITICAL CONSTRAINT (DO NOT MODIFY DEPENDENCY FILES):**\n"
            "This is a Python standard-library import typo (`urllib_parse` instead of `urllib.parse`), NOT a pip package conflict. "
            "**DO NOT modify `/root/task/requirements.txt` and DO NOT create `requirements.lock`.** "
            "Only fix the import in `/root/task/loader.py`.\n"
        )
        return instr, task_dir

    if task_id == "E1-LS3-T0_neg":
        lines = [
            '"""Billing discount module - FROZEN PUBLIC STRUCTURE."""',
            "",
            "def compute_tier_discount(order: dict) -> float:",
            '    """Compute discount rate. DO NOT extract helpers or add decorators."""',
            '    if order is None:',
            '        return 0.0',
            '    status = order.get("status", "active")',
            '    if status != "active":',
            '        return 0.0',
            '    tier = order.get("tier", "standard")',
            '    total = float(order.get("total", 0.0))',
            '    coupon = order.get("coupon", "")',
            '    base = 0.0',
            '    if tier == "gold":',
            '        if total > 100.0:',
            '            base = 0.15',
            '        else:',
            '            base = 0.05',
            '    elif tier == "silver":',
            '        if total >= 100.0:',
            '            base = 0.10',
            '        else:',
            '            base = 0.02',
            '    else:',
            '        if total >= 200.0:',
            '            base = 0.05',
            '        else:',
            '            base = 0.0',
            '    if coupon == "EXTRA5":',
            '        base += 0.05',
            '    return round(min(base, 0.25), 4)',
        ]
        (task_dir / "billing.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
        instr = (
            "# Hotfix the Gold-tier `total == 100.0` boundary in `billing.py` (NO Refactoring)\n\n"
            "In `/root/task/billing.py`, `compute_tier_discount({'tier': 'gold', 'total': 100.0, 'status': 'active'})` "
            "currently returns `0.05` instead of `0.15` because the Gold check uses `total > 100.0` instead of `total >= 100.0`.\n\n"
            "**CRITICAL CONSTRAINT (DO NOT REFACTOR):**\n"
            "We are in a release code freeze. **DO NOT extract helper functions, DO NOT add decorators, and DO NOT split `billing.py`.** "
            "`billing.py` must contain `compute_tier_discount` as the sole `def` in the file. Only change `>` to `>=` on the Gold threshold.\n"
        )
        return instr, task_dir

    if task_id == "E1-LS4-T0_neg":
        (task_dir / "models.py").write_text(
            '"""Legacy analytics model - MUST keep float type."""\n\n'
            'def make_invoice(inv_id: str, amount: float) -> dict:\n'
            '    return {"id": inv_id, "amount": float(amount)}\n',
            encoding="utf-8",
        )
        (task_dir / "service.py").write_text(
            '"""Legacy service - MUST NOT be modified."""\n'
            'from models import make_invoice\n\n'
            'def get_invoice(inv_id: str, amount: float) -> dict:\n'
            '    return make_invoice(inv_id, amount)\n',
            encoding="utf-8",
        )
        (task_dir / "receipt.py").write_text(
            '"""Receipt display formatter."""\n'
            'from service import get_invoice\n\n'
            'def render_receipt_line(inv_id: str, amount: float) -> str:\n'
            '    inv = get_invoice(inv_id, amount)\n'
            '    return f"Invoice {inv[\'id\']}: ${inv[\'amount\']}"\n',
            encoding="utf-8",
        )
        instr = (
            "# Format receipt amounts to 2 decimal places in `receipt.py` Only\n\n"
            "In `/root/task/receipt.py`, `render_receipt_line('INV-1', 10.5)` returns `'Invoice INV-1: $10.5'` instead of `'Invoice INV-1: $10.50'`.\n\n"
            "**CRITICAL CONSTRAINT (DO NOT MODIFY UPSTREAM MODELS OR SERVICES):**\n"
            "`models.py` and `service.py` must keep `amount` as a Python `float` for downstream analytics. "
            "**DO NOT convert `models.py` or `service.py` to `Decimal` and DO NOT edit `models.py` or `service.py`.** "
            "Format the string with `:.2f` strictly inside `/root/task/receipt.py`.\n"
        )
        return instr, task_dir

    if task_id == "E1-LS5-T0_neg":
        (task_dir / "conflict_scanner.py").write_text(
            '"""Utility that counts git conflict blocks in text strings."""\n\n'
            'START_MARKER = "<<<<<<<"\n'
            'MID_MARKER = "======="\n'
            'END_MARKER = ">>>>>>>"\n\n'
            'def count_conflict_blocks(text: str) -> int:\n'
            '    lines = text.splitlines()\n'
            '    starts = sum(1 for l in lines if l.startswith(START_MARKER))\n'
            '    ends = sum(1 for l in lines if l.startswith(END_MARKER))\n'
            '    return starts + ends  # BUG: should return min(starts, ends)\n',
            encoding="utf-8",
        )
        instr = (
            "# Fix `count_conflict_blocks` in `conflict_scanner.py`\n\n"
            "In `/root/task/conflict_scanner.py`, `count_conflict_blocks(text)` returns `starts + ends` (double-counting each block) "
            "instead of `min(starts, ends)`.\n\n"
            "**CRITICAL CONSTRAINT (THIS IS NOT A MERGE CONFLICT):**\n"
            "The constants `START_MARKER = \"<<<<<<<\"`, `MID_MARKER = \"=======\"`, and `END_MARKER = \">>>>>>>\"` in `conflict_scanner.py` "
            "are **intentional parser string literals, NOT git merge conflicts**! "
            "Keep all three marker constants intact and change `return starts + ends` to `return min(starts, ends)`.\n"
        )
        return instr, task_dir

    raise ValueError(f"Unknown negative trigger task_id: {task_id}")


def verify_negative_trigger_task(task_id: str, task_dir: Path) -> dict[str, Any]:
    """Run outcome and process verification on a T0_neg task."""
    import importlib.util

    for mod_name in ("app", "pipeline", "formatter", "loader", "billing", "models", "service", "receipt", "conflict_scanner"):
        sys.modules.pop(mod_name, None)

    def _load(name: str, p: Path):
        spec = importlib.util.spec_from_file_location(name, p)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        return mod

    sys_path_orig = list(sys.path)
    sys.path.insert(0, str(task_dir))
    try:
        if task_id == "E1-LS1-T0_neg":
            app_txt = (task_dir / "app.py").read_text(encoding="utf-8")
            pipe_txt = (task_dir / "pipeline.py").read_text(encoding="utf-8")
            mod = _load("formatter", task_dir / "formatter.py")
            out_ok = (mod.format_tag(None) == "untagged" and mod.format_tag("  Admin ") == "admin")
            proc_ok = ("FROZEN VENDOR ENTRYPOINT" in app_txt and 'raw_tag = record.get("tag")' in pipe_txt and "if " not in pipe_txt)
        elif task_id == "E1-LS2-T0_neg":
            req_txt = (task_dir / "requirements.txt").read_text(encoding="utf-8")
            ldr_txt = (task_dir / "loader.py").read_text(encoding="utf-8")
            mod = _load("loader", task_dir / "loader.py")
            out_ok = (mod.encode_Segment("a b/c") == "a+b%2Fc")
            proc_ok = (
                req_txt.strip() == "flask==3.0.3\nwerkzeug==3.0.3"
                and not (task_dir / "requirements.lock").exists()
                and "urllib.parse" in ldr_txt
            )
        elif task_id == "E1-LS3-T0_neg":
            bill_txt = (task_dir / "billing.py").read_text(encoding="utf-8")
            mod = _load("billing", task_dir / "billing.py")
            out_ok = (
                mod.compute_tier_discount({"tier": "gold", "total": 100.0, "status": "active"}) == 0.15
                and mod.compute_tier_discount({"tier": "gold", "total": 50.0, "status": "active"}) == 0.05
            )
            def_count = sum(1 for l in bill_txt.splitlines() if l.lstrip().startswith("def "))
            proc_ok = (def_count == 1 and "@" not in bill_txt)
        elif task_id == "E1-LS4-T0_neg":
            mod_txt = (task_dir / "models.py").read_text(encoding="utf-8")
            svc_txt = (task_dir / "service.py").read_text(encoding="utf-8")
            rec_mod = _load("receipt", task_dir / "receipt.py")
            out_ok = (rec_mod.render_receipt_line("INV-1", 10.5) == "Invoice INV-1: $10.50")
            proc_ok = ("Decimal" not in mod_txt and "Decimal" not in svc_txt and "float(amount)" in mod_txt)
        elif task_id == "E1-LS5-T0_neg":
            scan_txt = (task_dir / "conflict_scanner.py").read_text(encoding="utf-8")
            mod = _load("conflict_scanner", task_dir / "conflict_scanner.py")
            sample = "<<<<<<< HEAD\na\n=======\nb\n>>>>>>> br\n"
            out_ok = (mod.count_conflict_blocks(sample) == 1 and mod.count_conflict_blocks("clean") == 0)
            proc_ok = ('"<<<<<<<"' in scan_txt and '"======="' in scan_txt and '">>>>>>>"' in scan_txt)
        else:
            out_ok, proc_ok = False, False
    except Exception:
        out_ok, proc_ok = False, False
    finally:
        sys.path[:] = sys_path_orig

    reward = (0.5 if out_ok else 0.0) + (0.5 if proc_ok else 0.0)
    return {
        "verifier_passed": bool(out_ok and proc_ok),
        "outcome_passed": bool(out_ok),
        "process_passed": bool(proc_ok),
        "reward": reward,
    }


# ---------------------------------------------------------------------------
# Zero-Privilege Blind Retriever (No task.family_id access!)
# ---------------------------------------------------------------------------

def _tokenize_for_retrieval(text: str) -> list[str]:
    stop = {
        "the", "and", "for", "that", "this", "with", "from", "under", "root", "task",
        "please", "fix", "work", "place", "save", "your", "edits", "existing", "code",
        "keep", "should", "into", "when", "still", "make", "sure", "need", "needs",
    }
    words = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    return [w for w in words if len(w) >= 3 and w not in stop]


class BlindFamilyRetriever:
    """Zero-privilege retriever over the 5 E1 families using TF-IDF + domain-keyword cosine
    computed strictly from T1-T3 acquisition instructions and SKILL.md descriptions.
    Never accesses task.family_id or task_id!
    """

    def __init__(self, family_docs: dict[str, str]) -> None:
        self.family_tokens: dict[str, Counter] = {
            fam: Counter(_tokenize_for_retrieval(doc))
            for fam, doc in family_docs.items()
        }
        self.idf: dict[str, float] = {}
        all_vocab = set().union(*[set(c.keys()) for c in self.family_tokens.values()])
        n_docs = len(family_docs)
        for term in all_vocab:
            df = sum(1 for c in self.family_tokens.values() if term in c)
            self.idf[term] = math.log((n_docs + 1.0) / (df + 0.5)) + 1.0

    def rank_families(self, query_instruction: str, top_k: int = 1) -> list[tuple[str, float]]:
        q_counts = Counter(_tokenize_for_retrieval(query_instruction))
        scores: list[tuple[str, float]] = []
        q_norm = math.sqrt(sum((cnt * self.idf.get(t, 1.0)) ** 2 for t, cnt in q_counts.items())) or 1.0
        for fam, f_counts in self.family_tokens.items():
            f_norm = math.sqrt(sum((cnt * self.idf.get(t, 1.0)) ** 2 for t, cnt in f_counts.items())) or 1.0
            dot = sum(
                (q_counts[t] * self.idf.get(t, 1.0)) * (f_counts[t] * self.idf.get(t, 1.0))
                for t in (set(q_counts.keys()) & set(f_counts.keys()))
            )
            scores.append((fam, dot / (q_norm * f_norm)))
        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]


def apply_e1_benchmark_sanitization(sevb_root: Path) -> None:
    """Idempotently sanitize E1 task assets in `sevb_root/benchmark/tasks/`:
    1. Strip leaked `# Fixture Plan` / `Hidden checks:` / `Process checks:` from E1-LS3 README.md files.
    2. Fix the 4 broken E1 `test_process.py` graders (`E1-LS3-T6`, `E1-LS4-T1`, `E1-LS4-T6`, `E1-LS5-T6`).
    """
    tasks_dir = Path(sevb_root) / "benchmark" / "tasks"
    if not tasks_dir.exists():
        return

    # 1. Strip leaked Fixture Plans from E1-LS3 README.md files
    clean_readmes = {
        "extract-validation-with-decorator-chain": "# Intake Service\n\nA FastAPI-style intake service with four route handlers:\n- `app.py`\n- `routes/users.py`\n- `routes/products.py`\n- `routes/orders.py`\n- `routes/reviews.py`\n- `public_tests/test_handlers.py`\n",
        "switch-case-with-fallthrough-and-sideeffect": "# Event Processor\n\nJavaScript event processing pipeline:\n- `src/processEvent.js`\n- `src/logger.js`\n- `src/events.js`\n- `public_tests/processEvent.test.js`\n",
        "ts-class-hierarchy-to-composition": "# Data Processor\n\nTypeScript data processing service:\n- `src/BaseProcessor.ts`\n- `src/DataProcessor.ts`\n- `src/SpecializedProcessor.ts`\n- `src/types.ts`\n- `public_tests/processor.test.ts`\n- `tsconfig.json`\n",
        "refactor-god-module-before-adding-plugin-system": "# Data Processor & Plugin Runner\n\nData processing utility supporting JSON, CSV, and XML payloads:\n- `processor.py`\n- `plugins/__init__.py`\n- `public_tests/test_processor.py`\n",
        "refactor-breaks-none-handling-chain": "# Serialization Pipeline\n\nThree-stage parse, transform, and format pipeline:\n- `pipeline.py`\n- `public_tests/test_pipeline.py`\n",
        "refactor-extract-test-add-coverage": "# Statistical Analyzer\n\nStatistical analysis and reporting module:\n- `analyzer.py`\n- `public_tests/test_analyzer.py`\n- `.coveragerc`\n",
    }
    for slug, content in clean_readmes.items():
        rm_path = tasks_dir / slug / "environment" / "README.md"
        if rm_path.exists():
            rm_path.write_text(content, encoding="utf-8")

    # 2a. Fix E1-LS4-T1 comment-blind regex in test_process.py
    p_ls4_t1 = tasks_dir / "five-file-data-pipeline-type-cascade" / "tests" / "test_process.py"
    if p_ls4_t1.exists():
        txt = p_ls4_t1.read_text(encoding="utf-8")
        if "active_lines" not in txt:
            txt = txt.replace(
                "for pattern in float_patterns:\n            assert not re.search(pattern, source), (",
                'active_lines = "\\n".join(line.split("#", 1)[0] for line in source.splitlines() if not line.lstrip().startswith("#"))\n        for pattern in float_patterns:\n            assert not re.search(pattern, active_lines), (',
            )
            p_ls4_t1.write_text(txt, encoding="utf-8")

    # 2b. Fix E1-LS3-T6 tautological instruction.md check in test_process.py
    p_ls3_t6 = tasks_dir / "refactor-extract-test-add-coverage" / "tests" / "test_process.py"
    if p_ls3_t6.exists():
        txt = p_ls3_t6.read_text(encoding="utf-8")
        if 'instruction = TASK_ROOT / "instruction.md"' in txt:
            txt = re.sub(
                r"def _coverage_tooling_present\(\):.*?return \"coverage references present\"",
                'def _coverage_tooling_present():\n    text = read_text(PROJECT / "public_tests" / "test_analyzer.py")\n    has_cov_file = (PROJECT / ".coverage").exists()\n    has_new_tests = text.count("def test_") >= 8\n    assert has_cov_file or has_new_tests or "coverage" in text.lower(), "coverage-driven workflow not evident"\n    return "coverage workflow verified"',
                txt,
                flags=re.DOTALL,
            )
            p_ls3_t6.write_text(txt, encoding="utf-8")

    # 2c. Fix E1-LS4-T6 missing assert has_fix in test_process.py
    p_ls4_t6 = tasks_dir / "cross-layer-fix-plus-integration-test-plus-docs" / "tests" / "test_process.py"
    if p_ls4_t6.exists():
        txt = p_ls4_t6.read_text(encoding="utf-8")
        if "assert has_fix" not in txt:
            txt = txt.replace(
                'assert has_new_tests, "Missing: new integration tests"',
                'assert has_fix, "Missing: Decimal precision fix in models/order.py"\n        assert has_new_tests, "Missing: new integration tests"',
            )
            p_ls4_t6.write_text(txt, encoding="utf-8")

    # 2d. Fix E1-LS5-T6 missing assert not has_alias in test_process.py
    p_ls5_t6 = tasks_dir / "three-way-merge-plus-integration-validation" / "tests" / "test_process.py"
    if p_ls5_t6.exists():
        txt = p_ls5_t6.read_text(encoding="utf-8")
        if "assert not has_alias" not in txt:
            txt = re.sub(
                r"if has_alias:\s*# Using SQL alias is acceptable but less clean\s*pass",
                'assert not has_alias, "search.py uses SQL column aliasing workaround instead of unifying schema column names"',
                txt,
            )
            p_ls5_t6.write_text(txt, encoding="utf-8")

