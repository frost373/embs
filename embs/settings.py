from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

StorageBackend = Literal["file", "sqlite"]
EmbeddingBackend = Literal["local", "remote"]
CONFIG_FILE_NAME = "config.json"


def _get_value(config: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in config:
            return config[key]
    return default


def _parse_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    return default


def _parse_float(value: Any, default: float) -> float:
    try:
        result = float(value) if value is not None else float(default)
    except (TypeError, ValueError):
        return float(default)
    return result if result > 0 else float(default)


def _read_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    try:
        body = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Config file is not valid JSON: {config_path}") from exc
    if not isinstance(body, dict):
        raise ValueError(f"Config file root must be a JSON object: {config_path}")
    return body


def _resolve_path(base_dir: Path, value: Any, default: str | Path) -> Path:
    raw = default if value is None or str(value).strip() == "" else str(value).strip()
    path = Path(raw)
    if not path.is_absolute():
        path = base_dir / path
    return path


@dataclass(frozen=True)
class Settings:
    model_name: str
    device: str
    storage_backend: StorageBackend
    data_dir: Path
    items_path: Path
    sqlite_path: Path
    admin_api_key: str | None
    pos_backend_default: Literal["jieba", "hanlp"]
    enable_bm25_default: bool
    auto_rebuild_on_startup: bool
    embedding_backend: EmbeddingBackend = "local"
    embedding_api_url: str | None = None
    embedding_timeout_s: float = 30.0
    product_score_cache_enabled: bool = True
    product_score_cache_ttl_s: float = 300.0
    product_score_cache_max_entries: int = 20000

    @staticmethod
    def from_file(config_path: Path | None = None, base_dir: Path | None = None) -> "Settings":
        if base_dir is None:
            if config_path is not None:
                candidate = Path(config_path)
                base_dir = candidate.parent if candidate.is_absolute() else Path(__file__).resolve().parents[1]
            else:
                base_dir = Path(__file__).resolve().parents[1]

        config_path = config_path or (base_dir / CONFIG_FILE_NAME)
        if not config_path.is_absolute():
            config_path = base_dir / config_path
        config = _read_config(config_path)

        model_name = str(_get_value(config, "model_name", default="BAAI/bge-small-zh-v1.5")).strip()
        if not model_name:
            model_name = "BAAI/bge-small-zh-v1.5"
        device = str(_get_value(config, "device", default="cpu")).strip() or "cpu"

        storage_backend = str(_get_value(config, "storage_backend", default="file")).strip().lower()
        if storage_backend not in ("file", "sqlite"):
            storage_backend = "file"

        data_dir = _resolve_path(base_dir, _get_value(config, "data_dir", default="data"), "data")

        items_path = _resolve_path(
            base_dir,
            _get_value(config, "items_path"),
            data_dir / "items.json",
        )

        sqlite_path = _resolve_path(
            base_dir,
            _get_value(config, "sqlite_path"),
            data_dir / "embs.db",
        )

        admin_api_key_raw = _get_value(config, "admin_api_key")
        admin_api_key = str(admin_api_key_raw).strip() if admin_api_key_raw else None

        pos_backend_default = str(_get_value(config, "pos_backend_default", default="jieba")).strip().lower()
        if pos_backend_default not in ("jieba", "hanlp"):
            pos_backend_default = "jieba"

        enable_bm25_default = _parse_bool(_get_value(config, "enable_bm25_default"), default=True)
        auto_rebuild_on_startup = _parse_bool(_get_value(config, "auto_rebuild_on_startup"), default=True)
        embedding_backend = str(_get_value(config, "embedding_backend", default="local")).strip().lower()
        if embedding_backend not in ("local", "remote"):
            embedding_backend = "local"

        embedding_api_url_raw = _get_value(config, "embedding_api_url")
        embedding_api_url = str(embedding_api_url_raw).strip() if embedding_api_url_raw else None

        embedding_timeout_s = _parse_float(_get_value(config, "embedding_timeout_s"), default=30.0)
        product_score_cache_enabled = _parse_bool(_get_value(config, "product_score_cache_enabled"), default=True)
        product_score_cache_ttl_s = _parse_float(_get_value(config, "product_score_cache_ttl_s"), default=300.0)
        try:
            product_score_cache_max_entries = int(_get_value(config, "product_score_cache_max_entries", default=20000))
        except (TypeError, ValueError):
            product_score_cache_max_entries = 20000
        if product_score_cache_max_entries <= 0:
            product_score_cache_max_entries = 20000

        return Settings(
            model_name=model_name,
            device=device,
            storage_backend=storage_backend,  # type: ignore[arg-type]
            data_dir=data_dir,
            items_path=items_path,
            sqlite_path=sqlite_path,
            admin_api_key=admin_api_key,
            pos_backend_default=pos_backend_default,  # type: ignore[arg-type]
            enable_bm25_default=enable_bm25_default,
            auto_rebuild_on_startup=auto_rebuild_on_startup,
            embedding_backend=embedding_backend,  # type: ignore[arg-type]
            embedding_api_url=embedding_api_url,
            embedding_timeout_s=embedding_timeout_s,
            product_score_cache_enabled=product_score_cache_enabled,
            product_score_cache_ttl_s=product_score_cache_ttl_s,
            product_score_cache_max_entries=product_score_cache_max_entries,
        )
