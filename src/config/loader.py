from pathlib import Path
from typing import Any

import yaml

''' cli
# Used as a library module; run quick config smoke check:
/home/dangnam/venv/bin/python -m src.config.loader --config src/config/paths.yaml
'''


def get_workspace_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    root = base_dir if base_dir is not None else get_workspace_root()
    return (root / path).resolve()


def load_yaml(config_path: str | Path) -> dict[str, Any]:
    path = resolve_path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def _main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Validate and print a YAML config file.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    args = parser.parse_args()
    print(json.dumps(load_yaml(args.config), indent=2))


if __name__ == "__main__":
    _main()
