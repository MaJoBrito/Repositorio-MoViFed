"""Rutas configurables de datos externos y cachés."""

import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_config_file = Path(os.environ.get("MOVIFED_CONFIG", ROOT / "configs/paths.toml"))
if not _config_file.is_absolute():
    _config_file = ROOT / _config_file
_config = tomllib.loads(_config_file.read_text(encoding="utf8")) if _config_file.exists() else {}


def _path(variable, key, default):
    value = Path(os.environ.get(variable, _config.get("paths", {}).get(key, default))).expanduser()
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


DATA_ROOT = _path("MOVIFED_DATA_ROOT", "data_root", "data")
CACHE_ROOT = _path("MOVIFED_CACHE_ROOT", "cache_root", ".cache")
SECOND_CASE_ROOT = _path("MOVIFED_SECOND_CASE_ROOT", "second_case_root", "data/second_case")
