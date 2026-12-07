"""Domain-agnostic configuration loader for the continual-learning engine."""

import importlib.util
from dataclasses import dataclass
from pathlib import Path

CL_ROOT = Path(__file__).resolve().parent.parent
DOMAINS_DIR = CL_ROOT / "domains"

MODEL_NAME = "Qwen/Qwen3-4B"
SEED = 42
DEFAULT_TARGET_LAYERS = [16, 20, 24]
CUTOFF_LAYER = 24

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
LOREFT_RANK = 4


def model_slug(model_name: str) -> str:
    """Convert HuggingFace model id (e.g. 'Qwen/Qwen3-8B') into a filesystem-safe slug ('qwen3_8b')."""
    short = model_name.split("/")[-1].strip().lower()
    return short.replace("-", "_").replace(".", "_")


def resolve_layer_spec(num_layers: int) -> dict:
    """Compute mid-layer alignment, router, cutoff, and calibrated readout layers for any depth."""
    if num_layers == 36:
        align_layers = [16, 20, 24]
        router_layer = 20
        cutoff_layer = 24
    elif num_layers == 64:
        # Empirically grounded 64-layer spec from Qwen3-32B all-layer representation & routing scan:
        # L26 = global within-task SVD / LOO cosine peak; L30 = primary shift magnitude peak;
        # L45 = secondary consolidation peak right before the L48-63 surface-readout collapse.
        align_layers = [26, 30, 45]
        router_layer = 26
        cutoff_layer = 45
    else:
        l_low = round(num_layers * 16 / 36)
        router_layer = round(num_layers * 20 / 36)
        cutoff_layer = round(num_layers * 24 / 36)
        align_layers = [l_low, router_layer, cutoff_layer]

    calibrated_top_layers = [num_layers - 2, num_layers - 1]
    calibrated_layers = list(range(cutoff_layer + 1)) + calibrated_top_layers
    frozen_bridge_layers = list(range(cutoff_layer + 1, num_layers - 2))
    return {
        "num_layers": num_layers,
        "align_layers": align_layers,
        "router_layer": router_layer,
        "cutoff_layer": cutoff_layer,
        "calibrated_top_layers": calibrated_top_layers,
        "calibrated_layers": calibrated_layers,
        "frozen_bridge_layers": frozen_bridge_layers,
    }


@dataclass
class DomainConfig:
    name: str
    domain_dir: Path
    data_dir: Path
    adapters_dir: Path
    results_dir: Path
    model_name: str
    base_system_prompt: str
    scenario_order: list[str]
    default_target_layers: list[int]
    cutoff_layer: int


def parse_layers(layers_spec: str | list[int] | None) -> list[int]:
    if layers_spec is None:
        return list(DEFAULT_TARGET_LAYERS)
    if isinstance(layers_spec, list):
        return sorted(int(x) for x in layers_spec)
    return sorted(int(part.strip()) for part in str(layers_spec).split(",") if part.strip())


def load_domain_config(domain: str) -> DomainConfig:
    domain_dir = DOMAINS_DIR / domain
    if not domain_dir.exists():
        raise ValueError(f"Domain folder not found: {domain_dir}")
    cfg_path = domain_dir / "config.py"
    spec = importlib.util.spec_from_file_location(f"domain_{domain}_config", cfg_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    scenario_order = getattr(mod, "SCENARIO_ORDER", [])
    if not scenario_order and (domain_dir / "build_data.py").exists():
        bd_spec = importlib.util.spec_from_file_location(f"domain_{domain}_build_data", domain_dir / "build_data.py")
        bd_mod = importlib.util.module_from_spec(bd_spec)
        bd_spec.loader.exec_module(bd_mod)
        scenario_order = getattr(bd_mod, "SCENARIO_ORDER", [])

    return DomainConfig(
        name=domain,
        domain_dir=domain_dir,
        data_dir=domain_dir / "data",
        adapters_dir=domain_dir / "adapters",
        results_dir=domain_dir / "results",
        model_name=getattr(mod, "MODEL_NAME", MODEL_NAME),
        base_system_prompt=getattr(mod, "BASE_SYSTEM_PROMPT", ""),
        scenario_order=scenario_order,
        default_target_layers=getattr(mod, "DEFAULT_TARGET_LAYERS", list(DEFAULT_TARGET_LAYERS)),
        cutoff_layer=getattr(mod, "CUTOFF_LAYER", CUTOFF_LAYER),
    )
