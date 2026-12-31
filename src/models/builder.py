import copy
import math
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn

from src.models.blocks import C2PSA, C3k2, SPPF, Concat, Conv

''' cli
# Library module for building YAML-defined YOLO26 graphs; verified via Stage 2 tests:
/home/dangnam/venv/bin/python -m pytest src/test/test_stage02_blocks_registry.py -v
'''

HeadBuilder = Callable[["HeadSpec"], nn.Module]

_HEAD_NAMES = {"Detect", "Segment", "Segment26"}


def make_divisible(x: float, divisor: int = 8) -> int:
    """Round channel count up to the nearest multiple of divisor."""
    return math.ceil(x / divisor) * divisor


@dataclass(frozen=True)
class HeadSpec:
    """Resolved specification for a model head layer deferred to Stage 3."""

    index: int
    from_indices: list[int]
    name: str
    raw_args: list[Any]
    in_channels: list[int]
    nc: int
    reg_max: int
    end2end: bool
    bn_eps: float
    bn_momentum: float
    width: float = 1.0
    max_channels: int = 1024


def _normalize_from(from_val: int | list[int]) -> list[int]:
    return [from_val] if isinstance(from_val, int) else [int(x) for x in from_val]


def _resolve_arg(arg: Any, nc: int) -> Any:
    if isinstance(arg, str):
        if arg == "nc":
            return nc
        if arg == "None":
            return None
    return arg


def _attach_layer_meta(module: nn.Module, idx: int, from_val: int | list[int], name: str) -> nn.Module:
    module.i = idx
    module.f = from_val
    module.type = name
    return module


def _build_backbone_neck_layer(
    name: str,
    args: list[Any],
    n: int,
    ch: list[int],
    from_val: int | list[int],
    width: float,
    max_channels: int,
    scale: str,
    override_scales: set[str],
    bn_eps: float,
    bn_momentum: float,
) -> tuple[nn.Module, int]:
    """Instantiate a single backbone/neck layer and return (module, out_channels)."""
    if name == "Conv":
        c1 = ch[from_val] if isinstance(from_val, int) else ch[-1]
        c2_raw = args[0]
        c2 = make_divisible(min(c2_raw, max_channels) * width, 8)
        k = args[1] if len(args) > 1 else 1
        s = args[2] if len(args) > 2 else 1
        p = args[3] if len(args) > 3 else None
        g = args[4] if len(args) > 4 else 1
        d = args[5] if len(args) > 5 else 1
        act = args[6] if len(args) > 6 else True
        mod = Conv(c1, c2, k=k, s=s, p=p, g=g, d=d, act=act, bn_eps=bn_eps, bn_momentum=bn_momentum)
        return mod, c2

    if name == "C3k2":
        c1 = ch[from_val] if isinstance(from_val, int) else ch[-1]
        c2_raw = args[0]
        c2 = make_divisible(min(c2_raw, max_channels) * width, 8)
        c3k = bool(args[1]) if len(args) > 1 else False
        e = float(args[2]) if len(args) > 2 else 0.5
        attn = bool(args[3]) if len(args) > 3 else False
        if scale in override_scales:
            c3k = True
        mod = C3k2(
            c1,
            c2,
            n=n,
            c3k=c3k,
            e=e,
            attn=attn,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )
        return mod, c2

    if name == "SPPF":
        c1 = ch[from_val] if isinstance(from_val, int) else ch[-1]
        c2_raw = args[0]
        c2 = make_divisible(min(c2_raw, max_channels) * width, 8)
        k = int(args[1]) if len(args) > 1 else 5
        sppf_n = int(args[2]) if len(args) > 2 else 3
        shortcut = bool(args[3]) if len(args) > 3 else False
        mod = SPPF(c1, c2, k=k, n=sppf_n, shortcut=shortcut, bn_eps=bn_eps, bn_momentum=bn_momentum)
        return mod, c2

    if name == "C2PSA":
        c1 = ch[from_val] if isinstance(from_val, int) else ch[-1]
        c2_raw = args[0]
        c2 = make_divisible(min(c2_raw, max_channels) * width, 8)
        mod = C2PSA(c1, c2, n=n, bn_eps=bn_eps, bn_momentum=bn_momentum)
        return mod, c2

    if name == "nn.Upsample":
        size = args[0] if len(args) > 0 else None
        scale_factor = args[1] if len(args) > 1 else 2
        mode = args[2] if len(args) > 2 else "nearest"
        c2 = ch[from_val] if isinstance(from_val, int) else ch[-1]
        mod = nn.Upsample(size=size, scale_factor=scale_factor, mode=mode)
        return mod, c2

    if name == "Concat":
        dim = int(args[0]) if len(args) > 0 else 1
        indices = _normalize_from(from_val)
        c2 = sum(ch[x] for x in indices)
        mod = Concat(dimension=dim)
        return mod, c2

    raise ValueError(f"Unsupported layer type in YAML graph: {name!r}")


class GraphBackboneNeck(nn.Module):
    """YAML-built backbone and neck producing multi-scale feature maps for a head."""

    def __init__(
        self,
        layers: list[nn.Module],
        save: list[int],
        out_indices: list[int],
        out_channels: list[int],
        head_spec: HeadSpec | None,
        scale: str,
        cfg: dict[str, Any],
    ) -> None:
        super().__init__()
        self.model = nn.ModuleList(layers)
        self.save = save
        self.out_indices = out_indices
        self.out_channels = out_channels
        self.head_spec = head_spec
        self.scale = scale
        self.cfg = cfg

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        saved: list[torch.Tensor | None] = []
        save_set = set(self.save)
        for m in self.model:
            f = m.f
            if f != -1:
                if isinstance(f, int):
                    x = saved[f]
                else:
                    x = [x if j == -1 else saved[j] for j in f]
            x = m(x)
            saved.append(x if m.i in save_set else None)
        return [saved[i] for i in self.out_indices]


def parse_model_graph(
    cfg: dict[str, Any],
    scale: str,
    nc: int | None = None,
    in_channels: int | None = None,
    head_builders: dict[str, HeadBuilder] | None = None,
) -> tuple[list[nn.Module], list[int], list[int], list[int], HeadSpec | None]:
    """Parse a model YAML dict into ordered layers, routing metadata, and head spec."""
    scales = cfg.get("scales", {})
    if scale not in scales:
        raise KeyError(f"Scale {scale!r} not found in config scales: {list(scales.keys())}")
    depth, width, max_channels = scales[scale]

    resolved_nc = int(cfg["nc"] if nc is None else nc)
    resolved_in = int(cfg.get("channels", 3) if in_channels is None else in_channels)
    end2end = bool(cfg.get("end2end", False))
    reg_max = int(cfg.get("reg_max", 1))

    bn_cfg = cfg.get("bn", {})
    bn_eps = float(bn_cfg.get("eps", 1e-3))
    bn_momentum = float(bn_cfg.get("momentum", 0.03))
    override_scales = set(cfg.get("c3k2_override_scales", []))

    raw_layers = list(cfg.get("backbone", [])) + list(cfg.get("head", []))
    ch: list[int] = [resolved_in]
    layers: list[nn.Module] = []
    save: list[int] = []
    head_spec: HeadSpec | None = None
    out_indices: list[int] = []
    out_channels: list[int] = []

    for idx, entry in enumerate(raw_layers):
        from_val, n_raw, name, args = entry
        resolved_args = [_resolve_arg(a, resolved_nc) for a in args]
        n = max(round(n_raw * depth), 1) if n_raw > 1 else n_raw

        if name in _HEAD_NAMES:
            indices = _normalize_from(from_val)
            in_ch = [ch[x] for x in indices]
            head_spec = HeadSpec(
                index=idx,
                from_indices=indices,
                name=name,
                raw_args=resolved_args,
                in_channels=in_ch,
                nc=resolved_nc,
                reg_max=reg_max,
                end2end=end2end,
                bn_eps=bn_eps,
                bn_momentum=bn_momentum,
                width=float(width),
                max_channels=int(max_channels),
            )
            out_indices = indices
            out_channels = in_ch
            save.extend(x % idx for x in indices if x != -1)
            if head_builders and name in head_builders:
                head_mod = head_builders[name](head_spec)
                _attach_layer_meta(head_mod, idx, from_val, name)
                layers.append(head_mod)
            break

        mod, c2 = _build_backbone_neck_layer(
            name=name,
            args=resolved_args,
            n=n,
            ch=ch,
            from_val=from_val,
            width=float(width),
            max_channels=int(max_channels),
            scale=scale,
            override_scales=override_scales,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )
        _attach_layer_meta(mod, idx, from_val, name)
        save.extend(x % idx for x in _normalize_from(from_val) if x != -1)
        layers.append(mod)
        if idx == 0:
            ch = []
        ch.append(c2)

    if not out_indices and layers:
        last_idx = len(layers) - 1
        out_indices = [last_idx]
        out_channels = [ch[last_idx]]
        save.append(last_idx)

    return layers, sorted(set(save)), out_indices, out_channels, head_spec


def build_backbone_neck(
    cfg: dict[str, Any],
    scale: str,
    nc: int | None = None,
    in_channels: int | None = None,
) -> GraphBackboneNeck:
    """Build only the backbone and neck graph from a model YAML config."""
    cfg_copy = copy.deepcopy(cfg)
    layers, save, out_indices, out_channels, head_spec = parse_model_graph(
        cfg_copy,
        scale=scale,
        nc=nc,
        in_channels=in_channels,
        head_builders=None,
    )
    return GraphBackboneNeck(
        layers=layers,
        save=save,
        out_indices=out_indices,
        out_channels=out_channels,
        head_spec=head_spec,
        scale=scale,
        cfg=cfg_copy,
    )
