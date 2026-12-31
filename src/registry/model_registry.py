from pathlib import Path
from typing import Any

from src.config.loader import get_workspace_root, load_yaml
from src.models.builder import GraphBackboneNeck, HeadBuilder, build_backbone_neck, parse_model_graph

''' cli
# List registered (family, task, scales) entries discovered from src/config/models:
/home/dangnam/venv/bin/python -m src.registry.model_registry
'''

_DEFAULT_CONFIG_DIR = "src/config/models"


def _discover_configs(config_dir: Path | str | None = None) -> dict[tuple[str, str], Path]:
    base = Path(config_dir) if config_dir is not None else get_workspace_root() / _DEFAULT_CONFIG_DIR
    if not base.is_dir():
        raise FileNotFoundError(f"Model config directory not found: {base}")

    registry: dict[tuple[str, str], Path] = {}
    for path in sorted(base.glob("*.yaml")):
        cfg = load_yaml(path)
        family = cfg.get("family")
        task = cfg.get("task")
        if not family or not task:
            continue
        key = (str(family), str(task))
        if key in registry:
            raise ValueError(f"Duplicate model config for {key}: {registry[key]} and {path}")
        registry[key] = path
    return registry


def list_registered_models(config_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Return discovered model configs with their supported scales."""
    discovered = _discover_configs(config_dir)
    entries: list[dict[str, Any]] = []
    for (family, task), path in discovered.items():
        cfg = load_yaml(path)
        entries.append(
            {
                "family": family,
                "task": task,
                "scales": list(cfg.get("scales", {}).keys()),
                "config_path": str(path),
            }
        )
    return entries


def get_model_config(
    family: str,
    scale: str,
    task: str,
    config_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Load and validate a model YAML config for (family, scale, task)."""
    discovered = _discover_configs(config_dir)
    key = (family, task)
    if key not in discovered:
        raise KeyError(
            f"Model ({family!r}, {task!r}) not registered. Available: {list(discovered.keys())}"
        )
    cfg = load_yaml(discovered[key])
    scales = cfg.get("scales", {})
    if scale not in scales:
        raise KeyError(
            f"Scale {scale!r} not available for ({family!r}, {task!r}). "
            f"Available: {list(scales.keys())}"
        )
    return cfg


def build_backbone_neck_from_registry(
    family: str,
    scale: str,
    task: str,
    nc: int | None = None,
    in_channels: int | None = None,
    config_dir: Path | str | None = None,
) -> GraphBackboneNeck:
    """Instantiate a backbone+neck graph using only registry lookup and YAML config."""
    cfg = get_model_config(family=family, scale=scale, task=task, config_dir=config_dir)
    return build_backbone_neck(cfg=cfg, scale=scale, nc=nc, in_channels=in_channels)


def build_graph_components(
    family: str,
    scale: str,
    task: str,
    head_builders: dict[str, HeadBuilder] | None = None,
    nc: int | None = None,
    in_channels: int | None = None,
    config_dir: Path | str | None = None,
) -> tuple[dict[str, Any], Any]:
    """Return (config, parsed_graph_tuple) for downstream full-model wrappers."""
    cfg = get_model_config(family=family, scale=scale, task=task, config_dir=config_dir)
    parsed = parse_model_graph(
        cfg=cfg,
        scale=scale,
        nc=nc,
        in_channels=in_channels,
        head_builders=head_builders,
    )
    return cfg, parsed


def _main() -> None:
    import json

    print(json.dumps(list_registered_models(), indent=2))


if __name__ == "__main__":
    _main()
