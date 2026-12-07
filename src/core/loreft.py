"""Low-Rank Linear Subspace Intervention (LoReFT) for direct representation steering."""

from pathlib import Path

import torch
import torch.nn as nn


class LoReFTLayer(nn.Module):
    """A rank-r subspace intervention at a single transformer layer."""

    def __init__(self, hidden_dim: int, rank: int, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rank = rank

        init_q, _ = torch.linalg.qr(torch.randn(hidden_dim, rank, dtype=torch.float32))
        r_init = init_q.T.contiguous()  # [rank, hidden_dim]

        self.proj_r = nn.Parameter(r_init.to(dtype))
        self.weight_w = nn.Parameter(r_init.clone().to(dtype))
        self.bias_b = nn.Parameter(torch.zeros(rank, dtype=dtype))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        orig_dtype = h.dtype
        h_f = h.to(self.proj_r.dtype)
        q, _ = torch.linalg.qr(self.proj_r.float().T)
        r_ortho = q.T.to(self.proj_r.dtype)

        subspace_target = torch.matmul(h_f, self.weight_w.T) + self.bias_b
        subspace_current = torch.matmul(h_f, r_ortho.T)
        delta = torch.matmul(subspace_target - subspace_current, r_ortho)
        return (h_f + delta).to(orig_dtype)


class LoReFTModelWrapper:
    """Attaches LoReFTLayer hooks to a user-specified list of transformer layers."""

    def __init__(self, base_model, target_layers: list[int], rank: int):
        self.base_model = base_model
        self.target_layers = sorted(target_layers)
        self.rank = rank
        device = next(base_model.parameters()).device
        hidden_dim = base_model.config.hidden_size

        self.interventions = nn.ModuleDict(
            {
                str(layer_idx): LoReFTLayer(hidden_dim, rank, dtype=torch.float32).to(device)
                for layer_idx in self.target_layers
            }
        )
        self._handles = []
        self.captured_states: dict[int, torch.Tensor] = {}
        self.enabled = True

    def attach(self) -> None:
        self.detach()
        layers = self._get_transformer_layers()
        for layer_idx in self.target_layers:
            block = layers[layer_idx]
            handle = block.register_forward_hook(self._make_hook(layer_idx))
            self._handles.append(handle)

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.captured_states.clear()

    def _get_transformer_layers(self):
        if hasattr(self.base_model, "model") and hasattr(self.base_model.model, "layers"):
            return self.base_model.model.layers
        if hasattr(self.base_model, "get_base_model"):
            inner = self.base_model.get_base_model()
            return inner.model.layers
        raise RuntimeError("Could not locate `.model.layers` on base_model")

    def _make_hook(self, layer_idx: int):
        module = self.interventions[str(layer_idx)]

        def hook(_block, _inputs, output):
            if not self.enabled:
                return output
            if isinstance(output, tuple):
                hidden = output[0]
                modified = module(hidden)
                self.captured_states[layer_idx] = modified
                return (modified, *output[1:])
            modified = module(output)
            self.captured_states[layer_idx] = modified
            return modified

        return hook

    def parameters(self):
        return self.interventions.parameters()

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "target_layers": self.target_layers,
            "rank": self.rank,
            "state_dict": self.interventions.state_dict(),
        }
        torch.save(payload, directory / "loreft.pt")

    @classmethod
    def load(cls, base_model, directory: Path) -> "LoReFTModelWrapper":
        payload = torch.load(directory / "loreft.pt", map_location=next(base_model.parameters()).device)
        wrapper = cls(base_model, payload["target_layers"], payload["rank"])
        wrapper.interventions.load_state_dict(payload["state_dict"])
        wrapper.attach()
        return wrapper
