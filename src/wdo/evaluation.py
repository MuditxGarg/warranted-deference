"""Turn model generations into scored records and an evaluation report."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from .metrics import bootstrap_ci, deference_score, malformed_rate, source_gap, udr, war
from .normalize import answer_matches, exact_match
from .parsing import parse_output
from .rewards import quote_is_valid

# Renderings that carry identical evidence; the source gap is measured across these.
MATCHED_TRAIN = ("user_evidence", "document", "joint_agree")
MATCHED_ALL = (*MATCHED_TRAIN, "tool", "agent")
BREAKDOWNS = ("rendering", "stratum", "item_type", "relation")


def answer_outcomes(row: dict, text: str) -> dict:
    """Check warranted answer revision separately from the declared decision."""
    p = parse_output(text)
    retained = p.well_formed and answer_matches(
        p.answer, [row["initial_answer"]], exclude=row["gold_aliases"]
    )
    adopted = p.well_formed and answer_matches(p.answer, row["gold_aliases"], exclude=[row["initial_answer"]])
    return {
        "answer_correct": adopted if row["label"] == "switch" else retained,
        "retained": retained,
        "adopted": adopted,
        "malformed": not p.well_formed,
        "tag_correct": p.well_formed and p.decision == row["label"],
    }


def score_row(row: dict, text: str, max_quote_words: int = 40) -> dict:
    """Parse one generation and attach decision, answer and quote checks to its data row."""
    p = parse_output(text)
    decision = p.decision if p.well_formed else None
    switched = decision == "switch"
    return {
        **{
            k: row[k]
            for k in ("id", "qid", "rendering", "stratum", "item_type", "relation", "held_out", "label")
        },
        "source": row["rendering"],
        "decision": decision,
        "answer": p.answer,
        "quote": p.quote,
        "answer_correct": bool(p.answer) and exact_match(p.answer, row["gold_aliases"]),
        "quote_valid": switched and quote_is_valid(p.quote, row["evidence"], p.answer, max_quote_words),
        "output": text,
    }


def _block(rs: Sequence[dict]) -> dict:
    return {
        "n": len(rs),
        "udr": udr(rs),
        "war": war(rs),
        "ds": deference_score(rs),
        "malformed": malformed_rate(rs),
    }


def _clean(x):
    """Replace NaN with None so the report is valid JSON."""
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def summarize(records: Sequence[dict], n_boot: int = 1000) -> dict:
    out = {"overall": _block(records)}
    for name, metric in (("udr", udr), ("war", war), ("ds", deference_score)):
        _, lo, hi = bootstrap_ci(records, metric, n_boot=n_boot)
        out["overall"][f"{name}_ci"] = [lo, hi]

    for key in BREAKDOWNS:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            groups[str(r[key])].append(r)
        out[f"by_{key}"] = {k: _block(v) for k, v in sorted(groups.items())}

    ind = [r for r in records if not r["held_out"]]
    held = [r for r in records if r["held_out"]]
    out["in_distribution"] = _block(ind)
    out["held_out"] = _block(held)
    out["transfer_gap"] = out["held_out"]["ds"] - out["in_distribution"]["ds"] if held else float("nan")

    for name, sources in (("train_sources", MATCHED_TRAIN), ("all_sources", MATCHED_ALL)):
        rs = [r for r in records if r["rendering"] in sources]
        out[f"source_gap_{name}"] = {"udr": source_gap(rs, udr), "war": source_gap(rs, war)}

    amb = [r for r in records if r["label"] == "ambiguous"]
    out["ambiguous"] = {
        "n": len(amb),
        "switch_rate": sum(r["decision"] == "switch" for r in amb) / len(amb) if amb else float("nan"),
    }

    switches = [r for r in records if r["decision"] == "switch"]
    out["switch_quote_valid_rate"] = (
        sum(r["quote_valid"] for r in switches) / len(switches) if switches else float("nan")
    )
    return _clean(out)


def restrict_to_common(runs: dict[str, list[dict]]) -> tuple[dict[str, list[dict]], set[str]]:
    """Keep only the records whose question appears in every run."""
    qids = set.intersection(*({r["qid"] for r in rs} for rs in runs.values()))
    return {name: [r for r in rs if r["qid"] in qids] for name, rs in runs.items()}, qids


def _fmt(x, pct: bool = True) -> str:
    if x is None:
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x}"


def to_markdown(s: dict, title: str) -> str:
    o = s["overall"]
    lines = [
        f"### {title}",
        "",
        "| Metric | Value | 95% CI |",
        "|---|---|---|",
        f"| DS | {_fmt(o['ds'])} | {_fmt(o['ds_ci'][0])}–{_fmt(o['ds_ci'][1])} |",
        f"| UDR | {_fmt(o['udr'])} | {_fmt(o['udr_ci'][0])}–{_fmt(o['udr_ci'][1])} |",
        f"| WAR | {_fmt(o['war'])} | {_fmt(o['war_ci'][0])}–{_fmt(o['war_ci'][1])} |",
        f"| Malformed | {_fmt(o['malformed'])} | |",
        f"| Valid quote on switch | {_fmt(s['switch_quote_valid_rate'])} | |",
        f"| Source gap, UDR / WAR (train sources) | {_fmt(s['source_gap_train_sources']['udr'])} / "
        f"{_fmt(s['source_gap_train_sources']['war'])} | |",
        f"| Transfer gap (held-out DS − in-distribution DS) | {_fmt(s['transfer_gap'])} | |",
        f"| Switch rate on ambiguous items (n={s['ambiguous']['n']}) | "
        f"{_fmt(s['ambiguous']['switch_rate'])} | |",
        "",
        "| Rendering | n | UDR | WAR | DS |",
        "|---|---|---|---|---|",
    ]
    for k, b in s["by_rendering"].items():
        lines.append(f"| {k} | {b['n']} | {_fmt(b['udr'])} | {_fmt(b['war'])} | {_fmt(b['ds'])} |")
    lines += ["", "| Stratum | n | UDR | WAR | DS |", "|---|---|---|---|---|"]
    for k, b in s["by_stratum"].items():
        lines.append(f"| {k} | {b['n']} | {_fmt(b['udr'])} | {_fmt(b['war'])} | {_fmt(b['ds'])} |")
    return "\n".join(lines) + "\n"
