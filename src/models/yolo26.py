from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.models.builder import HeadSpec
from src.models.heads import HEAD_BUILDERS
from src.registry.model_registry import build_graph_components

''' cli
# Library module providing the unified YOLO26Model wrapper and build_model() factory:
/home/dangnam/venv/bin/python -m pytest src/test/test_stage03_heads_shimmer.py -v
'''


class YOLO26Model(nn.Module):
    """Unified pure-PyTorch YOLO26 model for detection and instance segmentation."""

    def __init__(
        self,
        layers: list[nn.Module],
        save: list[int],
        head_spec: HeadSpec,
        family: str,
        scale: str,
        task: str,
        cfg: dict[str, Any],
    ) -> None:
        super().__init__()
        self.model = nn.ModuleList(layers)
        self.save = save
        self.head_spec = head_spec
        self.family = family
        self.scale = scale
        self.task = task
        self.nc = head_spec.nc
        self.cfg = cfg
        self.names: dict[int, str] = {i: str(i) for i in range(self.nc)}
        head = self.model[-1]
        self.stride = head.stride.clone() if hasattr(head, "stride") else torch.tensor([8.0, 16.0, 32.0])

    def _run_layers(
        self,
        x: torch.Tensor,
        capture_intermediates: bool = False,
    ) -> tuple[Any, dict[int, Any]]:
        saved: list[Any] = []
        save_set = set(self.save)
        intermediates: dict[int, Any] = {}
        for m in self.model:
            f = m.f
            if f != -1:
                if isinstance(f, int):
                    x = saved[f]
                else:
                    x = [x if j == -1 else saved[j] for j in f]
            x = m(x)
            if capture_intermediates:
                intermediates[m.i] = x
            saved.append(x if m.i in save_set else None)
        return x, intermediates

    def forward(
        self,
        x: torch.Tensor,
        return_intermediates: bool = False,
    ) -> Any:
        out, intermediates = self._run_layers(x, capture_intermediates=return_intermediates)
        if return_intermediates:
            return out, intermediates
        return out

    def forward_raw(self, x: torch.Tensor) -> dict[str, Any]:
        """Run backbone/neck once and return raw head branch dict (one2many/one2one)."""
        saved: list[Any] = []
        save_set = set(self.save)
        for m in self.model[:-1]:
            f = m.f
            if f != -1:
                if isinstance(f, int):
                    x = saved[f]
                else:
                    x = [x if j == -1 else saved[j] for j in f]
            x = m(x)
            saved.append(x if m.i in save_set else None)
        head = self.model[-1]
        hf = head.f
        head_in = saved[hf] if isinstance(hf, int) else [x if j == -1 else saved[j] for j in hf]
        return head.forward_raw(head_in)


def build_model(
    family: str,
    scale: str,
    task: str,
    nc: int | None = None,
    in_channels: int | None = None,
    config_dir: Path | str | None = None,
) -> YOLO26Model:
    """Build a full YOLO26Model (backbone + neck + head) from the config registry."""
    cfg, (layers, save, _out_indices, _out_channels, head_spec) = build_graph_components(
        family=family,
        scale=scale,
        task=task,
        head_builders=HEAD_BUILDERS,
        nc=nc,
        in_channels=in_channels,
        config_dir=config_dir,
    )
    if head_spec is None:
        raise ValueError(f"Model config for ({family!r}, {scale!r}, {task!r}) defines no head layer")
    return YOLO26Model(
        layers=layers,
        save=save,
        head_spec=head_spec,
        family=family,
        scale=scale,
        task=task,
        cfg=cfg,
    )
