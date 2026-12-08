"""Closed-book API / OpenAI-compatible inference runner for User Attention Prediction.

Supports:
  - `openai`: Any OpenAI-compatible `/v1/chat/completions` endpoint (OpenAI, DeepSeek,
    Qwen/DashScope, Zhipu GLM, OpenRouter, or local vLLM / SGLang servers).
    Reads API key from `OPENAI_API_KEY` (default `"EMPTY"` for local vLLM servers).
  - `anthropic`: Anthropic `/v1/messages` endpoint (`ANTHROPIC_API_KEY`).
  - `gemini`: Google Gemini `generateContent` endpoint (`GEMINI_API_KEY`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import httpx

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_utils import build_eval_messages, load_benchmark_split, load_official_prompt
from src.evaluate import evaluate_all_slices, format_summary_line, parse_groups

DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}


def resolve_api_key(provider: str, explicit_key: str | None) -> str:
    if explicit_key:
        return explicit_key
    env_map = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    val = os.environ.get(env_map[provider], "")
    if val:
        return val
    if provider == "openai":
        return "EMPTY"
    raise RuntimeError(f"Missing API key: please set ${env_map[provider]} or pass --api-key.")


def request_completion(
    client: httpx.Client,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> tuple[str, dict[str, Any] | None]:
    system_prompt = messages[0]["content"]
    user_payload = messages[1]["content"]

    if provider == "openai":
        url = f"{base_url.rstrip('/')}/chat/completions"
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {"Authorization": f"Bearer {api_key}"}
        resp = client.post(url, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        text = (data["choices"][0]["message"].get("content") or "").strip()
        return text, data.get("usage")

    if provider == "anthropic":
        url = f"{base_url.rstrip('/')}/messages"
        body = {
            "model": model,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_payload}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        resp = client.post(url, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content", [])
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
        return text, data.get("usage")

    if provider == "gemini":
        url = f"{base_url.rstrip('/')}/models/{model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        headers = {"x-goog-api-key": api_key}
        resp = client.post(url, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        return text, data.get("usageMetadata")

    raise ValueError(f"Unsupported provider: {provider}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run closed-book LLM inference on the User Attention Prediction benchmark."
    )
    parser.add_argument(
        "--data",
        default="data",
        help="Path to benchmark directory (default: data) or a split file (.jsonl.gz/.parquet).",
    )
    parser.add_argument("--split", default="test", help="Split to run (default: test).")
    parser.add_argument(
        "--provider",
        choices=("openai", "anthropic", "gemini"),
        default="openai",
        help="API protocol (`openai` also supports local vLLM / SGLang servers).",
    )
    parser.add_argument("--model", required=True, help="Model identifier.")
    parser.add_argument("--base-url", help="Optional API base URL override.")
    parser.add_argument("--api-key", help="Optional API key (defaults to provider env var).")
    parser.add_argument("--prompt", type=Path, help="Optional custom system prompt path.")
    parser.add_argument("--output", type=Path, required=True, help="Output `.jsonl` predictions path.")
    parser.add_argument("--eval-output", type=Path, help="Optional path to save evaluation JSON report.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent request workers (default: 8).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max output tokens (default: 4096).")
    parser.add_argument("--retries", type=int, default=5, help="Max retries per instance (default: 5).")
    parser.add_argument("--limit", type=int, help="Optional max number of instances for smoke tests.")
    args = parser.parse_args()

    base_url = args.base_url or DEFAULT_BASE_URLS[args.provider]
    api_key = resolve_api_key(args.provider, args.api_key)
    prompt_text = load_official_prompt(args.prompt)

    rows = load_benchmark_split(args.data, split=args.split)
    if args.limit is not None:
        rows = rows[: args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict[str, Any]] = {}
    if args.output.is_file():
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("valid"):
                        done[str(rec["id"])] = rec

    todo = [r for r in rows if r["id"] not in done]
    print(
        f"[run_inference] model={args.model} provider={args.provider} "
        f"total={len(rows)} cached_valid={len(done)} remaining={len(todo)}",
        flush=True,
    )

    client = httpx.Client(
        timeout=httpx.Timeout(180.0, connect=20.0),
        limits=httpx.Limits(max_connections=args.workers + 8),
    )
    lock = threading.Lock()

    def infer_one(row: dict[str, Any]) -> dict[str, Any]:
        tid = row["id"]
        messages = build_eval_messages(row, prompt_text, sample_key=tid)
        allowed = {ln for ln, txt in row["assistant_lines"] if txt.strip()}
        last_err = None
        for attempt in range(args.retries):
            try:
                raw_text, usage = request_completion(
                    client=client,
                    provider=args.provider,
                    base_url=base_url,
                    api_key=api_key,
                    model=args.model,
                    messages=messages,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                groups = parse_groups(raw_text, allowed)
                if groups is not None:
                    out: dict[str, Any] = {"id": tid, "groups": groups, "raw": raw_text, "valid": True}
                    if usage:
                        out["usage"] = usage
                    return out
                last_err = f"parse_failed: {raw_text[:120]}"
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                last_err = f"HTTP {code}: {exc.response.text[:140]}"
                backoff = min(30, (2**attempt) * (2 if code in (429, 500, 502, 503, 504) else 1))
                time.sleep(backoff)
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(min(20, 2 * (attempt + 1)))
        return {"id": tid, "groups": [], "valid": False, "error": last_err}

    completed = len(done)
    valid_count = len(done)
    if todo:
        with args.output.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(infer_one, r) for r in todo]
                for fut in as_completed(futures):
                    rec = fut.result()
                    with lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done[str(rec["id"])] = rec
                        completed += 1
                        if rec.get("valid"):
                            valid_count += 1
                        if completed % 100 == 0 or completed == len(rows):
                            print(
                                f"[run_inference] {completed}/{len(rows)} valid={valid_count}",
                                flush=True,
                            )
    client.close()

    pred_map = {
        r["id"]: (done[r["id"]]["groups"] if done.get(r["id"], {}).get("valid") else None)
        for r in rows
    }
    report = evaluate_all_slices(rows, pred_map)
    print(format_summary_line(args.model, report))
    if args.eval_output:
        args.eval_output.parent.mkdir(parents=True, exist_ok=True)
        args.eval_output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
