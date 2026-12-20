"""E5 (b): MoE run 1's proxy Pass-1 T, read ONCE (tools/moe/e5_read_proxy_t.py).

docs/overhaul_addendum_bases_2026-12-20.md, E5 (approved by the user on 2026-12-20 at 09:35 CET: "approve all the
decisions in the addendum"), condition (b): "run 1's Pass-1 T on the 1,930 proxy rows is >= 0.093, i.e. 0.9 x the 9B
MLP-only's 0.1036 [M], with zero truncated replies. ... A script reads it once (E2's exception), with run 1 served as in
§2.3". E2: "One exception to the route's no-read rule: run 1's proxy T is read once, for E5, and never for a Track-3
choice."

What it does: it reads run 1's (sft_t3_q36moe_v94_nr) Pass-1 proxy predictions under /home/prachh/work/mmbu/eval_moe
(score_moe.sh e5: eval.harness_replica.run_official on run 1's verified export ckpt/<run 1>/export, which carries
Qwen3.6's own template with enable_thinking false, at --gpu-mem 0.92), scores them strictly with the judged pairs as the
MoE gate does (a verdict still unparsable after the 192-token retry counts as wrong; a prompt never judged refuses),
restricts them to the pinned 1,930 unseen_v92 rows unseen by v9.4, and records T (T_exact 'p/q' and a 6-decimal T),
the truncated replies on those rows and among all of run 1's Pass-1 proxy replies, and whether (b) holds (T >= 0.093 and
both truncation counts zero: the stricter reading of "with zero truncated replies", as X5 counts every reply), ONCE, in
eval_moe/e5/run1_proxy_t.json (mode 0600; tools/moe/e5_check.py reads it for E5 and shows only whether (b) holds). A
second run refuses. Refusals before the scoring (pins, files, predictions, judge verdicts) read nothing and can be repeated; an
error during or after the scoring leaves eval_moe/e5/run1_proxy_t.started, and every later run refuses (stop and ask).
It prints only whether (b) holds and the truncation count: T stays in the record, read for E5 only; tools/moe/moe_gate.py
never reads it, and no Track-3 choice may use it.

  cd /home/prachh/v/mmbu-moe && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \\
      TMPDIR=/home/prachh/work/tmp uv run --no-sync python tools/moe/e5_read_proxy_t.py
Exit 0: recorded ((b) holds or not; see the record); 2: refused (nothing read, or a second read); 1: an error.
Tests: tests/test_moe_gate.py (synthetic inputs).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import traceback  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def _load_gate():
    spec = importlib.util.spec_from_file_location("moe_gate_for_e5", REPO / "tools" / "moe" / "moe_gate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g = _load_gate()
v = g.v
Refused = g.Refused
E5_RULE = ("E5 (b): run 1's Pass-1 T on the 1,930 proxy rows is >= 0.093, i.e. 0.9 x the 9B MLP-only's 0.1036, with "
           "zero truncated replies; read once (E2's exception), never for a Track-3 choice")


def started_marker() -> Path:
    return g.E5_RECORD.with_name(g.E5_RECORD.stem + ".started")


def preflight(pins: dict) -> dict:
    """Everything that reads no score: the record and marker absent, this script pinned, run 1's verified export, its
    predictions complete and made after the export, non-thinking (Qwen3.6's template at enable_thinking false)."""
    if g.E5_RECORD.exists():
        raise Refused(f"{g.E5_RECORD} exists: run 1's proxy T is read once (E2)")
    if started_marker().exists():
        raise Refused(f"{started_marker()} exists: an earlier read did not finish; it may have read T: stop and ask")
    me = Path(__file__).resolve()
    if g.sha256_file(me) != pins.get("E5_SCRIPT_SHA256"):
        raise Refused(f"{me} is not the pinned e5_read_proxy_t.py (E5_SCRIPT_SHA256)")
    t_exp = g.export_time(g.RUN1)
    if t_exp is None:
        raise Refused(f"{g.RUN1} has no verified export (logs/export_{g.RUN1}.log EXPORT-VERIFIED line)")
    f1, _ = v.pred_paths(g.MOE, g.RUN1, "unseen_v92")
    if not f1.is_file():
        raise Refused(f"no predictions {f1} (score_moe.sh e5 writes them)")
    if v.file_time(f1) < t_exp:
        raise Refused(f"{f1} is older than {g.RUN1}'s export ({g.iso(t_exp)}): not run 1 as exported")
    preds = g.jsonl(f1)
    rows = v.items("unseen_v92")[0]
    if len(preds) != len(rows) or {p["id"] for p in preds} != {r["id"] for r in rows}:
        raise Refused(f"{f1}: {len(preds)} predictions, not one per item row ({len(rows)})")
    think = sum(bool(p.get("opened_think")) for p in preds)
    if think:
        raise Refused(f"{f1}: {think} replies opened a think block: not served non-thinking as addendum 2.3 says")
    return {"predictions": str(f1), "predictions_sha256": g.sha256_file(f1), "export_time": t_exp, "preds": preds}


def read_once(pins: dict, pre: dict) -> dict:
    """The one read: Pass-1 correctness on the pinned rows (v95 scoring), T, the truncated replies on those rows."""
    ids1, _ids2, _rec = v.proxy_ids([v.fixed_file_pins()["V94_FREEZE_MANIFEST"]], pins)
    cache = v.Cache(g.all_pairs())
    side = v.side_from_preds(g.MOE, g.RUN1, "unseen_v92", cache, p2=False)
    keys = [(i, 0) for i in ids1]
    correct = sum(side["p1"][k] for k in keys)
    T = Fraction(correct, len(keys))
    on = set(ids1)
    trunc_rows = sum(1 for p in pre["preds"] if p["id"] in on and p.get("truncated"))
    trunc_all = sum(1 for p in pre["preds"] if p.get("truncated"))
    holds = T >= g.E5_T_BAR and trunc_rows == 0 and trunc_all == 0
    return {"run": g.RUN1, "rows": len(keys), "T_exact": f"{T.numerator}/{T.denominator}", "T": round(float(T), 6),
            "truncated": trunc_rows, "truncated_all_pass1": trunc_all, "condition_b": holds,
            "detail": {"correct_items": correct, "T_fraction": f"{T.numerator}/{T.denominator}",
                       "bar": "0.093 (93/1000)", "pass1_rows_all": len(pre["preds"]),
                       "truncated_all_pass1_rows": side["truncated"],
                       "judged_null_scored_0": len(side["judged_null"]), "cache_conflicts": cache.conflicts,
                       "verdict_files": cache.files}}


def main() -> int:
    os.umask(0o077)
    os.chdir(REPO)
    try:
        with g.GateLock():
            pins = g.require_pins("E5", g.pin_records(g.read_records()))
            pre = preflight(pins)
            marker = started_marker()
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"started_at": g.iso(g.now()), "pid": os.getpid()}) + "\n")
            try:
                res = read_once(pins, pre)
            except Refused:
                marker.unlink()                 # refused inside the scoring: no T was formed (e.g. a missing verdict)
                raise
            rec = {"what": "E5 (b): MoE run 1's proxy Pass-1 T, read once (E2's exception); never for a Track-3 choice",
                   "rule": E5_RULE, "written_at": g.now(), **res,
                   "predictions": {pre["predictions"]: pre["predictions_sha256"]},
                   "export_time": pre["export_time"], "gate": g.gate_id(pins), "pins": pins}
            g.write_atomic(g.E5_RECORD, json.dumps(g.to_json(rec), indent=1) + "\n")
            marker.unlink()
            print(f"E5 (b): {'HOLDS' if res['condition_b'] else 'DOES NOT HOLD'} (truncated replies on the "
                  f"{res['rows']} rows: {res['truncated']}; among all Pass-1 proxy replies: {res['truncated_all_pass1']}; "
                  f"record {g.E5_RECORD}; T is in the record, read for E5 only)")
            return 0
    except Refused as e:
        print(f"e5_read_proxy_t: REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 -- an error outside the checks
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
