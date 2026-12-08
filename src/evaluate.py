"""Official unified evaluator for the User Attention Prediction benchmark.

Computes primary top-1 focus localization metrics (Hit@1, Precision@1),
list-ranking metrics (NDCG@3, NDCG@2, MRR, Full-Candidate Recall),
output behavior diagnostics (Exact Match, Source-Order Inertia In%, Avg |P_1|),
and non-terminal tail-avoidance metrics (Hit@1 & No-Tail, NT Tail-FDR)
across the 4,283-instance official test set and all paper slices.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_utils import load_benchmark_split


def parse_groups(raw_output: Any, allowed_lines: set[int]) -> list[list[int]] | None:
    """Parse model output into ranked, deduplicated groups of valid non-empty line IDs."""
    if isinstance(raw_output, list):
        val = raw_output
    elif isinstance(raw_output, str):
        raw = raw_output.strip()
        if raw.startswith("```json"):
            raw = raw[7:]
        elif raw.startswith("```"):
            raw = raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
        raw = raw.strip()

        obj = None
        try:
            obj = json.loads(raw)
        except Exception:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    obj = json.loads(match.group(0))
                except Exception:
                    return None
            else:
                return None

        if not isinstance(obj, dict):
            return None
        val = obj.get("1")
        if val is None and len(obj) == 1:
            val = next(iter(obj.values()))
        if not isinstance(val, list):
            return None
    else:
        return None

    groups: list[list[int]] = []
    seen: set[int] = set()
    for group in val:
        if isinstance(group, int) and not isinstance(group, bool):
            group = [group]
        if not isinstance(group, list):
            return None
        clean: list[int] = []
        for x in group:
            if type(x) is int and x in allowed_lines and x not in seen:
                clean.append(x)
                seen.add(x)
        if clean:
            groups.append(sorted(clean))
    return groups


def ndcg_at_k(groups: list[list[int]], gold: set[int], k: int) -> float:
    """Compute output-normalized linear-gain NDCG@k over predicted candidate groups."""
    if not groups or not gold:
        return 0.0
    gains = [len(set(g) & gold) / len(gold) for g in groups]
    ideal = sum(v / math.log2(r + 2) for r, v in enumerate(sorted(gains, reverse=True)[:k]))
    actual = sum(v / math.log2(r + 2) for r, v in enumerate(gains[:k]))
    return actual / ideal if ideal > 0 else 0.0


def evaluate_slice(rows: list[dict[str, Any]], predictions: dict[str, Any]) -> dict[str, Any]:
    """Evaluate predictions on a subset of benchmark rows over full slice denominators."""
    n = len(rows)
    if n == 0:
        return {}

    hit1, p1, top1_lines = [], [], []
    ndcg3, ndcg2, mrr = [], [], []
    em, prec, rec, f1 = [], [], [], []
    sel_lines, grp_cnt = [], []
    nt_hit_no_tail, nt_tail_fdr = [], []

    valid_n = 0
    multi_grp_n = 0
    source_ordered_n = 0

    for row in rows:
        gold = set(row["focus_lines"])
        lmax = max(gold)
        allowed = {ln for ln, txt in row["assistant_lines"] if txt.strip()}
        p_raw = predictions.get(row["id"])
        groups = parse_groups(p_raw, allowed)
        if groups is not None:
            valid_n += 1

        if not groups:
            for arr in (
                hit1,
                p1,
                top1_lines,
                ndcg3,
                ndcg2,
                mrr,
                em,
                prec,
                rec,
                f1,
                sel_lines,
                grp_cnt,
            ):
                arr.append(0.0)
            if not row["is_terminal"]:
                nt_hit_no_tail.append(0.0)
                nt_tail_fdr.append(0.0)
            continue

        g0 = set(groups[0])
        hit1.append(1.0 if (g0 & gold) else 0.0)
        p1.append((len(g0 & gold) / len(g0)) if g0 else 0.0)
        top1_lines.append(len(g0))

        ndcg3.append(ndcg_at_k(groups, gold, 3))
        ndcg2.append(ndcg_at_k(groups, gold, 2))

        rr = 0.0
        for idx, g in enumerate(groups, 1):
            if set(g) & gold:
                rr = 1.0 / idx
                break
        mrr.append(rr)

        sel = {x for g in groups for x in g}
        hits = len(sel & gold)
        p_val = hits / len(sel) if sel else 0.0
        r_val = hits / len(gold) if gold else 0.0
        em.append(1.0 if sel == gold else 0.0)
        prec.append(p_val)
        rec.append(r_val)
        f1.append(2 * p_val * r_val / (p_val + r_val) if (p_val + r_val) > 0 else 0.0)
        sel_lines.append(len(sel))
        grp_cnt.append(len(groups))

        if len(groups) >= 2:
            multi_grp_n += 1
            mins = [min(g) for g in groups]
            if mins == sorted(mins):
                source_ordered_n += 1

        if not row["is_terminal"]:
            nt_hit_no_tail.append(1.0 if ((g0 & gold) and max(g0) <= lmax) else 0.0)
            tail_count = sum(1 for x in sel if x > lmax)
            nt_tail_fdr.append(tail_count / len(sel) if sel else 0.0)

    out: dict[str, Any] = {
        "n": n,
        "valid_rate": round(valid_n / n * 100, 2),
        "hit1": round(statistics.mean(hit1) * 100, 2),
        "p1": round(statistics.mean(p1) * 100, 2),
        "ndcg3": round(statistics.mean(ndcg3) * 100, 2),
        "ndcg2": round(statistics.mean(ndcg2) * 100, 2),
        "mrr": round(statistics.mean(mrr) * 100, 2),
        "line_recall": round(statistics.mean(rec) * 100, 2),
        "line_precision": round(statistics.mean(prec) * 100, 2),
        "line_f1": round(statistics.mean(f1) * 100, 2),
        "exact_match": round(statistics.mean(em) * 100, 2),
        "source_order_inertia": (
            round(source_ordered_n / multi_grp_n * 100, 2) if multi_grp_n else None
        ),
        "avg_top1_lines": round(statistics.mean(top1_lines), 2),
        "avg_selected_lines": round(statistics.mean(sel_lines), 2),
        "avg_groups": round(statistics.mean(grp_cnt), 2),
        "multi_group_n": multi_grp_n,
    }
    if nt_hit_no_tail:
        out["nt_hit1_no_tail"] = round(statistics.mean(nt_hit_no_tail) * 100, 2)
        out["nt_tail_fdr"] = round(statistics.mean(nt_tail_fdr) * 100, 2)
    return out


def build_heuristic_predictions(rows: list[dict[str, Any]], baseline: str) -> dict[str, list[list[int]]]:
    """Generate deterministic position heuristic baselines from Appendix C.1."""
    preds: dict[str, list[list[int]]] = {}
    for row in rows:
        nonempty = [ln for ln, txt in row["assistant_lines"] if txt.strip()]
        if not nonempty:
            preds[row["id"]] = []
        elif baseline == "always-last":
            preds[row["id"]] = [[nonempty[-1]]]
        elif baseline == "always-first":
            preds[row["id"]] = [[nonempty[0]]]
        elif baseline == "select-all":
            preds[row["id"]] = [[ln] for ln in nonempty]
        elif baseline == "select-all-single-group":
            preds[row["id"]] = [nonempty]
        else:
            raise ValueError(f"Unknown heuristic baseline: {baseline}")
    return preds


def load_predictions(pred_path: Path) -> dict[str, Any]:
    """Load model predictions from a `.jsonl` file or directory of `.jsonl` files."""
    files = sorted(pred_path.glob("*.jsonl")) if pred_path.is_dir() else [pred_path]
    if not files:
        raise FileNotFoundError(f"No .jsonl prediction files found at {pred_path}")

    preds: dict[str, Any] = {}
    for pfile in files:
        with pfile.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                rid = str(rec["id"])
                if "valid" in rec and not rec["valid"]:
                    preds[rid] = None
                elif "groups" in rec and rec["groups"] is not None:
                    preds[rid] = rec["groups"]
                elif "prediction" in rec and rec["prediction"] is not None:
                    preds[rid] = rec["prediction"]
                elif "text" in rec:
                    preds[rid] = rec["text"]
                elif "raw" in rec:
                    preds[rid] = rec["raw"]
                else:
                    preds[rid] = None
    return preds


def evaluate_all_slices(rows: list[dict[str, Any]], preds: dict[str, Any]) -> dict[str, Any]:
    """Compute metrics across all official benchmark slices."""
    slices = {
        "overall": rows,
        "non_terminal": [r for r in rows if not r["is_terminal"]],
        "terminal": [r for r in rows if r["is_terminal"]],
        "single_line": [r for r in rows if not r["is_multi"]],
        "multi_line": [r for r in rows if r["is_multi"]],
        "non_swechat": [r for r in rows if r["source_repo"] != "SALT-NLP/SWE-chat"],
    }
    return {name: evaluate_slice(sub_rows, preds) for name, sub_rows in slices.items()}


def format_summary_line(label: str, report: dict[str, Any]) -> str:
    """Format a concise paper-aligned summary row."""
    ov = report["overall"]
    nt = report["non_terminal"]
    tm = report["terminal"]
    in_str = f"{ov['source_order_inertia']:.1f}%" if ov["source_order_inertia"] is not None else "--"
    return (
        f"{label:<16} | "
        f"All H@1/P@1: {ov['hit1']:6.2f}/{ov['p1']:6.2f} | "
        f"NT H@1/P@1: {nt['hit1']:6.2f}/{nt['p1']:6.2f} | "
        f"Term H@1/P@1: {tm['hit1']:6.2f}/{tm['p1']:6.2f} | "
        f"NDCG@3: {ov['ndcg3']:6.2f} (NT {nt['ndcg3']:6.2f}) | "
        f"Recall: {ov['line_recall']:6.2f} | "
        f"NT Hit&NoTail: {nt.get('nt_hit1_no_tail', 0.0):6.2f} | "
        f"NT Tail-FDR: {nt.get('nt_tail_fdr', 0.0):6.2f} | "
        f"In%: {in_str:>6} | "
        f"|P1|: {ov['avg_top1_lines']:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Official unified evaluator for User Attention Prediction."
    )
    parser.add_argument(
        "--data",
        default="data",
        help="Path to benchmark directory (default: data) or a split file (.jsonl.gz/.parquet).",
    )
    parser.add_argument("--split", default="test", help="Benchmark split to evaluate (default: test).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--predictions",
        type=Path,
        help="Path to model predictions (.jsonl file or directory of .jsonl shards).",
    )
    group.add_argument(
        "--baseline",
        choices=("always-last", "always-first", "select-all", "select-all-single-group", "all"),
        help="Evaluate built-in deterministic position heuristic baseline(s).",
    )
    parser.add_argument("--output", type=Path, help="Optional path to save full JSON evaluation report.")
    args = parser.parse_args()

    rows = load_benchmark_split(args.data, split=args.split)
    if args.baseline == "all":
        combined: dict[str, Any] = {}
        for bname in ("always-last", "always-first", "select-all"):
            preds = build_heuristic_predictions(rows, bname)
            rep = evaluate_all_slices(rows, preds)
            combined[bname] = rep
            print(format_summary_line(bname, rep))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(combined, indent=2, ensure_ascii=False) + "\n")
        return

    if args.baseline:
        preds = build_heuristic_predictions(rows, args.baseline)
        label = args.baseline
    else:
        preds = load_predictions(args.predictions)
        label = args.predictions.stem

    report = evaluate_all_slices(rows, preds)
    print(format_summary_line(label, report))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
