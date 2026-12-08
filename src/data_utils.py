"""Dataset loading and prompt-formatting utilities for User Attention Prediction."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

OFFICIAL_EVAL_PROMPT_SHA256 = (
    "1d4f2b526aef7d5b0cbbf5708d0ba51885a8025b547d259ec609b7151b1df0ab"
)
DEFAULT_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "prompts" / "eval_attention_prediction.txt"
)


def dump_compact(value: Any) -> str:
    """Serialize JSON without extra whitespace, matching official packet formatting."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def load_official_prompt(prompt_path: Path | str | None = None, verify_hash: bool = True) -> str:
    """Load the official closed-book evaluation prompt (Prompt C.1)."""
    path = Path(prompt_path) if prompt_path is not None else DEFAULT_PROMPT_PATH
    raw_bytes = path.read_bytes()
    if verify_hash and prompt_path is None:
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest != OFFICIAL_EVAL_PROMPT_SHA256:
            raise ValueError(
                f"Official prompt SHA256 mismatch: expected {OFFICIAL_EVAL_PROMPT_SHA256}, got {digest}"
            )
    return raw_bytes.decode("utf-8")


def normalize_assistant_lines(raw_lines: list[Any]) -> list[list[Any]]:
    """Normalize assistant lines from dict items or [line_id, text] pairs."""
    normalized: list[list[Any]] = []
    for item in raw_lines:
        if isinstance(item, dict):
            normalized.append([int(item["line_id"]), str(item["text"])])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            normalized.append([int(item[0]), str(item[1])])
        else:
            raise ValueError(f"Unsupported assistant_lines element: {item!r}")
    return normalized


def normalize_record(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize a benchmark record loaded from JSONL(.gz) or Parquet."""
    lines = normalize_assistant_lines(row["assistant_lines"])
    focus = [int(x) for x in row["focus_lines"]]
    nonempty = [ln for ln, txt in lines if txt.strip()]
    is_terminal = (
        bool(row["is_terminal"])
        if "is_terminal" in row and row["is_terminal"] is not None
        else (max(focus) >= nonempty[-1] if (focus and nonempty) else True)
    )
    is_multi = (
        bool(row["is_multi"])
        if "is_multi" in row and row["is_multi"] is not None
        else (len(focus) > 1)
    )
    history = [{"role": str(ev["role"]), "text": str(ev["text"])} for ev in row["history"]]
    return {
        "id": str(row["id"]),
        "source_repo": str(row.get("source_repo", "unknown")),
        "session_id": str(row.get("session_id", "")),
        "history": history,
        "assistant_lines": lines,
        "focus_lines": focus,
        "is_terminal": is_terminal,
        "is_multi": is_multi,
    }


def build_eval_messages(
    row: dict[str, Any],
    prompt_text: str,
    sample_key: str | None = None,
) -> list[dict[str, str]]:
    """Build closed-book system + user chat messages for a single benchmark turn."""
    key = str(row["id"]) if sample_key is None else sample_key
    lines = normalize_assistant_lines(row["assistant_lines"])
    packet = {
        key: {
            "history": row["history"],
            "assistant_lines": lines,
        }
    }
    return [
        {"role": "system", "content": prompt_text},
        {"role": "user", "content": dump_compact(packet)},
    ]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [normalize_record(json.loads(line)) for line in f if line.strip()]


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    return [normalize_record(r) for r in table.to_pylist()]


def load_benchmark_split(source: str | Path, split: str = "test") -> list[dict[str, Any]]:
    """Load a benchmark split (`train`, `validation`, or `test`) from a file or directory."""
    path = Path(source)
    if path.is_file():
        name = path.name.lower()
        if name.endswith(".parquet"):
            return _read_parquet(path)
        if name.endswith(".jsonl") or name.endswith(".jsonl.gz"):
            return _read_jsonl(path)
        raise ValueError(f"Unsupported benchmark file format: {path}")

    if path.is_dir():
        search_dirs = [path, path / "data"] if (path / "data").is_dir() else [path]
        for sdir in search_dirs:
            # Single-file match
            for fname in (f"{split}.jsonl.gz", f"{split}.jsonl", f"{split}.parquet"):
                cand = sdir / fname
                if cand.is_file():
                    return load_benchmark_split(cand, split=split)
            # Multi-part shard match (e.g., train_part1.jsonl.gz, train_part2.jsonl.gz)
            for pattern, reader in (
                (f"{split}_part*.jsonl.gz", _read_jsonl),
                (f"{split}-*.jsonl.gz", _read_jsonl),
                (f"{split}_part*.jsonl", _read_jsonl),
                (f"{split}-*.parquet", _read_parquet),
            ):
                shards = sorted(sdir.glob(pattern))
                if shards:
                    rows: list[dict[str, Any]] = []
                    for shard in shards:
                        rows.extend(reader(shard))
                    return rows
        raise FileNotFoundError(f"Could not find split '{split}' inside directory {path}")

    raise FileNotFoundError(f"Benchmark path not found: {source}")
