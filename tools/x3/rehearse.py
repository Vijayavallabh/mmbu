"""Rehearsal of x3_gate.py on stored own-set predictions. CPU only; reads no dev number, decides nothing, writes nothing.

  x2       X2 as the candidate against X2: every own-set bar must pass with a difference of exactly 0, and the pinned record of X2, the proxy
           rows (1,930, and 1,232 without the two chance-level datasets) and the 14,204 replies must come out
  standin  X3's start model as scored for rule X3-2 (scratch/xp_t3/x3/design/eval/x2_k4s), in U's place, with the pairs that judged its
           replies: the differences must be those of the table in X3-2, last row. This is a test of the code, never U's record

  uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/x3/rehearse.py x2|standin      (environment as in x3_gate.py)
"""
import os
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x3_gate as g  # noqa: E402

DESIGN = g.DESIGN / "design"
TABLE = {"base": -0.39, "MSV-new": 0.05, "proxy": 0.32, "counting": -1.44}      # X3-2: 4, factor


def main(what: str) -> int:
    os.chdir(g.REPO)
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as t:
        root, name = Path(t), g.U_RUN if what == "standin" else "rehearsal_x2"
        g.ROOT = g.mg.MOE = root
        g.JUDGE_DIR = g.mg.JUDGE_DIR = root / "judge"
        src = g.X2_ROOT / g.X2
        (root / name).mkdir()
        for f in (DESIGN / "eval" / "x2_k4s" if what == "standin" else src).glob("official_*"):
            (root / name / f.name).symlink_to(f)
        g.JUDGE_DIR.mkdir()
        if what == "standin":
            for f in [f for d in (g.DESIGN.parent / "topk", g.W / "scratch/larger_models/judge27", DESIGN) for f in (d / "judge").glob("S_*")]:
                if (f / "pending.jsonl").is_file() and (f / "verdicts.jsonl").is_file():
                    (g.JUDGE_DIR / f.name).symlink_to(f)
        pins = g.mg.require_pins(g.VARIANT, g.mg.pin_records(g.x2.moe_records()), job_copy=True)
        S = g.Sides(pins, name)
        bars, more = g.own_bars("U", S, name, g.x2_record(), pins)
        for k, b in bars.items():
            print(k, "PASS" if b["passed"] else "FAIL")
            for n, c in [*b.items(), *b.get("reported_only", {}).items()]:
                if isinstance(c, dict) and "diff" in c:
                    print(f"  {n}: n {c['n']}, {float(c['diff'] * 100):+.3f} points (95% {float(c['ci95'][0] * 100):+.2f} to {float(c['ci95'][1] * 100):+.2f})")
        f = bars["FORMAT"]
        print(f"  replies {f['replies']}, cut off {f['cut_off']['total']}, parsed {f['pass1_parsed']} {f['pass2_not_cut_off_parsed']}")
        print(f"  base points on MSV-ID {bars['U_BASE']['base_diff_points']:+.4f}; judge pairs {len(more['verdict_files'])}, conflicts {more['cache_conflicts']}")
        print("  new datasets:", more["new_datasets_reported"].get("error", "scored"))
        if what == "x2":
            cells = [bars["MSV_ID"]["pass1"], bars["MSV_ID"]["pass2"], bars["MSV_NEW"]["cell"], bars["PROXY"]["cell"], bars["COUNTING"]["cell"],
                     *bars["PROXY"]["reported_only"].values()]
            ok = all(b["passed"] for b in bars.values()) and all(c["diff"] == 0 and c["ci95"][0] == c["ci95"][1] == 0 for c in cells)
            print("REHEARSAL", "OK: zero differences" if ok else "FAILED")
        else:
            got = {"base": bars["U_BASE"]["base_diff_points"], **{n: float(bars[k]["cell"]["diff"] * 100) for n, k in
                                                                  (("MSV-new", "MSV_NEW"), ("proxy", "PROXY"), ("counting", "COUNTING"))}}
            ok = all(abs(got[n] - x) < 0.006 for n, x in TABLE.items())
            print("REHEARSAL", "OK: the row of X3-2" if ok else f"FAILED: {got}, not {TABLE}")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
