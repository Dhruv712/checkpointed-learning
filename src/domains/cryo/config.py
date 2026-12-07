"""Shared configuration for the cryopreservation representation-teaching experiment."""

from pathlib import Path

MODEL_NAME = "Qwen/Qwen3-4B"
SEED = 42

CRYO_DIR = Path(__file__).resolve().parent
DATA_DIR = CRYO_DIR / "data"
ADAPTERS_DIR = CRYO_DIR / "adapters"
RESULTS_DIR = CRYO_DIR / "results"

# Qwen/Qwen3-4B has 36 transformer blocks (layers 0..35).
# Rather than hardcoding a single layer, every script accepts `--layers` (e.g., "18" or "14,18,22")
# and `probe_layers.py` measures across all layers where the expert anchor shifts representations most.
DEFAULT_TARGET_LAYERS = [18]

# Standard LoRA settings
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

# LoReFT (Low-Rank Linear Subspace Intervention) rank
LOREFT_RANK = 4

BASE_SYSTEM_PROMPT = (
    "You are a technical assistant answering questions about cryopreservation, "
    "vitrification, and biobanking. Be concise and direct."
)


def parse_layers(layers_spec: str | list[int] | None) -> list[int]:
    """Parse a comma-separated layer specification like '18' or '12,18,24' into sorted ints."""
    if layers_spec is None:
        return list(DEFAULT_TARGET_LAYERS)
    if isinstance(layers_spec, list):
        return sorted(int(x) for x in layers_spec)
    return sorted(int(part.strip()) for part in str(layers_spec).split(",") if part.strip())
