"""Shared model loading, seeding, and device/dtype helpers for continual-learning."""

import random
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def load_tokenizer(model_name: str):
    import time

    for attempt in range(4):
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(model_name: str, device: torch.device, dtype: torch.dtype):
    import gc
    import time

    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()

    for attempt in range(4):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=dtype, low_cpu_mem_usage=True
            )
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(4 * (attempt + 1))
    model.to(device)
    return model
