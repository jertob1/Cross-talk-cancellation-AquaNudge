"""Load config.yaml and merge the per-machine section chosen by CTC_MACHINE."""
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None, machine=None):
    """Return the config dict with cfg['machine'] = the selected machine's settings.

    machine: 'mac' or 'pi'. Defaults to the CTC_MACHINE env var, else 'mac'.
    """
    path = Path(path) if path else REPO_ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    machine = machine or os.environ.get("CTC_MACHINE", "mac")
    if machine not in cfg["machines"]:
        raise KeyError(f"Unknown machine '{machine}'; options: {list(cfg['machines'])}")
    cfg["machine_name"] = machine
    cfg["machine"] = cfg["machines"][machine]
    return cfg
