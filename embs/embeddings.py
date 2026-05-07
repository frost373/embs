from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np


@dataclass(frozen=True)
class RemoteEmbeddingClient:
    api_url: str
    model_name: str
    timeout_s: float = 30.0

    def encode(self, texts, normalize_embeddings: bool = True) -> np.ndarray:
        values = [str(t) for t in list(texts or [])]
        if not values:
            return np.zeros((0, 0), dtype=np.float32)

        payload = {"model": self.model_name, "input": values}
        req = Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )

        try:
            with urlopen(req, timeout=float(self.timeout_s)) as resp:
                raw = resp.read().decode("utf-8")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else str(exc)
            raise RuntimeError(f"Remote embedding request failed with HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Remote embedding request failed: {exc.reason}") from exc

        try:
            body = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Remote embedding response is not valid JSON") from exc

        rows = body.get("data")
        if not isinstance(rows, list) or len(rows) != len(values):
            raise RuntimeError("Remote embedding response returned an unexpected number of vectors")

        ordered = rows
        if all(isinstance(r, dict) and isinstance(r.get("index"), int) for r in rows):
            ordered = sorted(rows, key=lambda r: int(r.get("index", 0)))

        vectors: list[list[float]] = []
        for row in ordered:
            emb = row.get("embedding") if isinstance(row, dict) else None
            if not isinstance(emb, list):
                raise RuntimeError("Remote embedding response is missing embedding vectors")
            vectors.append(emb)

        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim != 2:
            raise RuntimeError("Remote embedding response has invalid shape")

        if normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            vecs = vecs / norms

        return vecs.astype(np.float32, copy=False)
