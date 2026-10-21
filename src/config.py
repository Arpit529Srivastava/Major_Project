"""Load YAML configs with single-level inheritance and command-line overrides."""
import argparse
import copy
import os

import yaml


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _parse_value(text):
    # Reuse YAML so "1e-4", "true", "[a, b]" become the right types.
    return yaml.safe_load(text)


def apply_overrides(cfg, overrides):
    """Apply overrides like ["train.epochs=1", "data.root=/mnt/data"]."""
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_value(value)
    return cfg


def load_config(path, overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        base = load_config(os.path.join(os.path.dirname(path), parent))
        cfg = _merge(base, cfg)
    cfg["config_name"] = os.path.splitext(os.path.basename(path))[0]
    return apply_overrides(cfg, overrides)


def base_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="YAML config file in configs/")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. train.epochs=1")
    return parser
