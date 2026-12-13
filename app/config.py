"""Stage 16: versioned configuration.

config/vNNN.json holds every value the improvement loop may change (EDITABLE below).
config/ACTIVE names the version the app uses. Tool code, allowlists and guard rules are
NOT here: they live in code and change only through a human commit.

CURRENT is read by the nodes at call time. build_graph(config=...) switches it, so one
process evaluates one config at a time (the improvement loop runs them one after another).
"""
import json
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
ACTIVE_FILE = CONFIG_DIR / "ACTIVE"
EDITABLE = {"agent_prompt", "router_descriptions", "retrieval_k", "max_retries"}
LIMITS = {"retrieval_k": (1, 10), "max_retries": (0, 3)}


def active_version() -> str:
    return ACTIVE_FILE.read_text().strip() if ACTIVE_FILE.exists() else "v001"


def load(version: str | None = None) -> dict:
    return json.loads((CONFIG_DIR / f"{version or active_version()}.json").read_text())


def set_active(version: str) -> None:
    if not (CONFIG_DIR / f"{version}.json").exists():
        raise FileNotFoundError(f"config/{version}.json does not exist")
    ACTIVE_FILE.write_text(version + "\n")


def versions() -> list[str]:
    return sorted(p.stem for p in CONFIG_DIR.glob("v*.json"))


CURRENT: dict = load()


def use(config) -> dict:
    """Make a config current: a version name, a dict, or None for the active version."""
    cfg = load(config) if isinstance(config, str) or config is None else dict(config)
    CURRENT.clear()
    CURRENT.update(cfg)
    return CURRENT


def get(key):
    return CURRENT[key]
