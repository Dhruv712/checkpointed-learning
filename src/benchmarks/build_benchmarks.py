"""Download and build standardized continual learning benchmark datasets from Hugging Face.

Builds two benchmarks inside `continual-learning/benchmarks/data/`:
1. `trace_8task`: The 8-task TRACE continual learning benchmark
   (`c_stance`, `fomc`, `meetingbank`, `py150`, `scienceqa`, `numglue_cm`, `numglue_ds`, `20minuten`)
   plus held-out general capability controls (`LIMA` instruction following + math/factual/coding controls).
2. `cl_5task`: The 5-task O-LoRA text classification continual learning benchmark
   (`dbpedia`, `amazon`, `yahoo`, `agnews`, `yelp`) plus general capability controls.
"""

import json
import random
from pathlib import Path

import huggingface_hub

from config import (
    CL5_TASK_ORDER,
    CL5_TASK_SPECS,
    DATA_DIR,
    SEED,
    TRACE_TASK_ORDER,
    TRACE_TASK_SPECS,
)

HF_REPO = "peiyugeorgia/sdft-cl-datasets"

# General capability & instruction-following controls (used for Replay and General Ability KL Audit)
TRAIN_CONTROL_PROMPTS = [
    "Explain the difference between git merge and git rebase in three concise sentences.",
    "Write a Python function to compute the greatest common divisor of two integers using Euclid's algorithm.",
    "Why does Rayleigh scattering make the sky look blue during the day and red at sunset?",
    "Summarize the main thermodynamic difference between an isothermal and an adiabatic process.",
    "What is the time complexity of searching for a key in a balanced B-tree and why?",
    "Explain how public-key cryptography allows two parties to communicate securely over an insecure channel.",
    "Describe the role of mRNA and ribosomes during protein translation in a cell.",
    "What causes the phenomenon of deadlocks in concurrent operating systems, and what are the four Coffman conditions?",
    "How does a SQL database index speed up SELECT queries while slowing down INSERT and UPDATE operations?",
    "Explain why TCP uses a three-way handshake before transmitting application data.",
]

HELDOUT_GENERAL_CONTROLS = [
    {
        "id": "gen_math_1",
        "category": "general_math_reasoning",
        "question": "A train travels 180 km in 3 hours, then increases its speed by 20 km/h for the next 2 hours. What is the total distance traveled? Explain briefly.",
    },
    {
        "id": "gen_math_2",
        "category": "general_math_reasoning",
        "question": "If 5 machines take 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets? Give the exact time and reason.",
    },
    {
        "id": "gen_mmlu_1",
        "category": "general_factual_mmlu",
        "question": "In cellular respiration, what is the primary role of oxygen in the electron transport chain, and what happens when oxygen is absent?",
    },
    {
        "id": "gen_mmlu_2",
        "category": "general_factual_mmlu",
        "question": "Explain the economic concept of comparative advantage and why two countries can both benefit from trade even if one is more productive at everything.",
    },
    {
        "id": "gen_code_1",
        "category": "general_code_reasoning",
        "question": "Write a clean Python function `is_valid_parentheses(s: str) -> bool` that checks whether a string of (), {}, and [] is balanced.",
    },
    {
        "id": "gen_lima_1",
        "category": "instruction_following_lima",
        "question": "Give three distinct reasons why software engineers prefer composition over inheritance, formatted as three short numbered points.",
    },
    {
        "id": "gen_lima_2",
        "category": "instruction_following_lima",
        "question": "Draft a polite, professional two-sentence email declining a speaking invitation due to a scheduling conflict.",
    },
    {
        "id": "gen_lima_3",
        "category": "instruction_following_lima",
        "question": "Explain how a binary search tree works to a smart 12-year-old using an analogy from everyday life.",
    },
]


def _truncate_prompt_and_reply(prompt: str, reply: str, max_prompt_chars: int = 900, max_reply_chars: int = 380) -> tuple[str, str]:
    """Keep prompts and targets within clean token budgets while preserving task instructions at the start/end."""
    p = prompt.strip()
    if len(p) > max_prompt_chars:
        # Preserve instruction header (first 240 chars) and the tail of the context/question (last 640 chars)
        p = p[:240] + " ... " + p[-(max_prompt_chars - 245) :]
    r = reply.strip()
    if len(r) > max_reply_chars:
        r = r[:max_reply_chars].rsplit(" ", 1)[0].strip()
    return p, r


def _format_cl5_prompt(task_key: str, sentence: str, labels: list[str]) -> str:
    label_str = ", ".join(labels)
    return (
        f"Classify the following text into exactly one of these categories: {label_str}.\n"
        f"{sentence.strip()}\n"
        f"Answer:"
    )


def build_trace_benchmark(train_per_task: int = 60, test_per_task: int = 80) -> dict:
    rng = random.Random(SEED)
    train_examples = []
    test_examples = []

    for task_key in TRACE_TASK_ORDER:
        spec = TRACE_TASK_SPECS[task_key]
        folder = spec["hf_folder"]
        train_f = huggingface_hub.hf_hub_download(
            repo_id=HF_REPO,
            filename=f"TRACE/LLM-CL-Benchmark_5000/{folder}/train.json",
            repo_type="dataset",
        )
        eval_f = huggingface_hub.hf_hub_download(
            repo_id=HF_REPO,
            filename=f"TRACE/LLM-CL-Benchmark_5000/{folder}/eval.json",
            repo_type="dataset",
        )
        raw_train = json.loads(Path(train_f).read_text())
        raw_eval = json.loads(Path(eval_f).read_text())

        # Filter out empty answers or overly noisy rows
        valid_train = [
            x for x in raw_train if x.get("prompt", "").strip() and x.get("answer", "").strip()
        ]
        valid_eval = [
            x for x in raw_eval if x.get("prompt", "").strip() and x.get("answer", "").strip()
        ]

        rng.shuffle(valid_train)
        # Deterministic stratified or shuffled selection
        chosen_train = valid_train[:train_per_task]
        chosen_eval = valid_eval[: min(test_per_task, len(valid_eval))]

        for i, item in enumerate(chosen_train):
            p, r = _truncate_prompt_and_reply(item["prompt"], item["answer"])
            train_examples.append(
                {
                    "id": f"{task_key}_train_{i:03d}",
                    "scenario": task_key,
                    "task_name": spec["name"],
                    "category": spec["category"],
                    "metric": spec["metric"],
                    "max_new_tokens": spec["max_new_tokens"],
                    "question": p,
                    "expert_reply": r,
                    "anchor": spec["anchor"],
                }
            )

        for i, item in enumerate(chosen_eval):
            p, r = _truncate_prompt_and_reply(item["prompt"], item["answer"])
            test_examples.append(
                {
                    "id": f"{task_key}_test_{i:03d}",
                    "scenario": task_key,
                    "task_name": spec["name"],
                    "category": spec["category"],
                    "metric": spec["metric"],
                    "max_new_tokens": spec["max_new_tokens"],
                    "question": p,
                    "expert_reply": r,
                    "anchor": spec["anchor"],
                }
            )

    out_dir = DATA_DIR / "trace_8task"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_payload = {
        "benchmark": "trace_8task",
        "task_order": TRACE_TASK_ORDER,
        "train_per_task": train_per_task,
        "control_prompts": TRAIN_CONTROL_PROMPTS,
        "examples": train_examples,
    }
    test_payload = {
        "benchmark": "trace_8task",
        "task_order": TRACE_TASK_ORDER,
        "test_per_task": test_per_task,
        "heldout_controls": HELDOUT_GENERAL_CONTROLS,
        "examples": test_examples,
    }
    (out_dir / f"train_{train_per_task}.json").write_text(json.dumps(train_payload, indent=2) + "\n")
    (out_dir / "test.json").write_text(json.dumps(test_payload, indent=2) + "\n")
    return {"train_count": len(train_examples), "test_count": len(test_examples), "dir": str(out_dir)}


def build_cl5_benchmark(train_per_task: int = 60, test_per_task: int = 80) -> dict:
    rng = random.Random(SEED)
    train_examples = []
    test_examples = []

    for task_key in CL5_TASK_ORDER:
        spec = CL5_TASK_SPECS[task_key]
        hf_path = spec["hf_path"]
        train_f = huggingface_hub.hf_hub_download(
            repo_id=HF_REPO,
            filename=f"{hf_path}/train.json",
            repo_type="dataset",
        )
        test_f = huggingface_hub.hf_hub_download(
            repo_id=HF_REPO,
            filename=f"{hf_path}/test.json",
            repo_type="dataset",
        )
        raw_train = json.loads(Path(train_f).read_text())
        raw_test = json.loads(Path(test_f).read_text())

        rng.shuffle(raw_train)
        rng.shuffle(raw_test)
        chosen_train = raw_train[:train_per_task]
        chosen_test = raw_test[: min(test_per_task, len(raw_test))]

        for i, item in enumerate(chosen_train):
            prompt = _format_cl5_prompt(task_key, item["sentence"], spec["labels"])
            p, r = _truncate_prompt_and_reply(prompt, str(item["label"]))
            train_examples.append(
                {
                    "id": f"{task_key}_train_{i:03d}",
                    "scenario": task_key,
                    "task_name": spec["name"],
                    "category": spec["category"],
                    "metric": spec["metric"],
                    "max_new_tokens": spec["max_new_tokens"],
                    "valid_labels": spec["labels"],
                    "question": p,
                    "expert_reply": r,
                    "anchor": spec["anchor"],
                }
            )

        for i, item in enumerate(chosen_test):
            prompt = _format_cl5_prompt(task_key, item["sentence"], spec["labels"])
            p, r = _truncate_prompt_and_reply(prompt, str(item["label"]))
            test_examples.append(
                {
                    "id": f"{task_key}_test_{i:03d}",
                    "scenario": task_key,
                    "task_name": spec["name"],
                    "category": spec["category"],
                    "metric": spec["metric"],
                    "max_new_tokens": spec["max_new_tokens"],
                    "valid_labels": spec["labels"],
                    "question": p,
                    "expert_reply": r,
                    "anchor": spec["anchor"],
                }
            )

    out_dir = DATA_DIR / "cl_5task"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_payload = {
        "benchmark": "cl_5task",
        "task_order": CL5_TASK_ORDER,
        "train_per_task": train_per_task,
        "control_prompts": TRAIN_CONTROL_PROMPTS,
        "examples": train_examples,
    }
    test_payload = {
        "benchmark": "cl_5task",
        "task_order": CL5_TASK_ORDER,
        "test_per_task": test_per_task,
        "heldout_controls": HELDOUT_GENERAL_CONTROLS,
        "examples": test_examples,
    }
    (out_dir / f"train_{train_per_task}.json").write_text(json.dumps(train_payload, indent=2) + "\n")
    (out_dir / "test.json").write_text(json.dumps(test_payload, indent=2) + "\n")
    return {"train_count": len(train_examples), "test_count": len(test_examples), "dir": str(out_dir)}


if __name__ == "__main__":
    print("Building TRACE 8-Task benchmark datasets (N=60 and N=200 per task, 40 test/task)...")
    r_trace60 = build_trace_benchmark(train_per_task=60, test_per_task=40)
    r_trace200 = build_trace_benchmark(train_per_task=200, test_per_task=40)
    print("TRACE built:", r_trace60, r_trace200)

    print("Building Standard 5-Task O-LoRA CL benchmark datasets (N=60 and N=200 per task, 50 test/task)...")
    r_cl60 = build_cl5_benchmark(train_per_task=60, test_per_task=50)
    r_cl200 = build_cl5_benchmark(train_per_task=200, test_per_task=50)
    print("CL-5 built:", r_cl60, r_cl200)
