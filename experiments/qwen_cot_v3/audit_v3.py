#!/usr/bin/env python3
"""Read-only input auditing of frozen Pilot candidates or matched V3 runs."""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import sys

from data_v3 import COUNTS, HERE, OUTSIDE_SITE, load_cohorts, sha
from evaluate_v3 import patient_ci, shape_distortion
from run_v3 import atomic, digest, read_json, readl, safe_output


def pilot_audit(rows, records, lock, audited=None):
    sys.path.insert(0, str(HERE.parent / "qwen_cot_v3_pilot"))
    import pilot_core as q
    if lock.get("digest") != q.digest(records) or lock.get("rows") != len(records):
        raise ValueError("Pilot raw candidate lock does not match file")
    expected = {(r["case_id"], i) for r in rows for i in range(1, 9)}
    actual = {(r.get("case_id"), r.get("ordinal")) for r in records}
    if expected != actual or len(expected) != len(records):
        raise ValueError("requires the original eight candidates per train exam")
    if audited is not None and set(audited) != {r["case_id"] for r in rows}:
        raise ValueError("frozen audit is missing or contains unknown cases")
    by_case = {}
    for rec in records:
        by_case.setdefault(rec["case_id"], []).append(rec)
    details, totals = [], Counter()
    cross_site_ids = set()
    for row in rows:
        cid = row["case_id"]
        original = sorted(by_case[cid], key=lambda x: x["ordinal"])
        reparsed = []
        for r in original:
            finish = r.get("finish_reason") or r.get("finish")
            status, visual = q.parse_visual(r["raw_generation"], finish)
            reparsed.append({**r, "status": status, "visual": visual})
        refs, _ = q.references(row)
        mask = audited[cid] if audited is not None else q.mask_for(row)[0]
        k, h, g = q.evaluate_candidates(reparsed, mask)
        safe_h = [r for r in h if not any(OUTSIDE_SITE.search(x) for fields in r["visual"].values() for x in fields.values())]
        n_complete = sum(r["status"] == "valid" for r in reparsed)
        invalid = Counter(r["status"] for r in reparsed if r["status"] != "valid")
        outside = [r for r in reparsed if r["status"] == "valid" and
                   any(OUTSIDE_SITE.search(x) for fields in r["visual"].values() for x in fields.values())]
        if outside:
            cross_site_ids.add(cid)
        shape = [{"ordinal": r["ordinal"], "distortion": d} for r in reparsed if r["status"] == "valid"
                 if (d := shape_distortion(r["visual"]["bmode"]["shape"], refs["bmode"].get("shape"))) is not None]
        count = dict(V=n_complete, K=len(k), H=len(h), G=len(g), invalid=dict(invalid),
                     H_without_flagged_cross_anatomy=len(safe_h),
                     # Diagnostic counts only: do not turn distinct full inputs
                     # into nominal B pairs or overwrite the Pilot scorer lock.
                     distinct_unmodified_visuals_among_unflagged_H=len({q.digest(r["visual"]) for r in safe_h}),
                     shape_compared=len(shape), cross_anatomy_candidates=len(outside))
        details.append(dict(case_id=cid, **count, shape_sensitivity=shape,
                            flagged_ordinals=[r["ordinal"] for r in outside]))
        totals.update({k: v for k, v in count.items() if isinstance(v, int)})
    return dict(train_exams=len(rows), candidates=len(records), original_rules_recomputed=dict(totals),
                original_frozen_exclusions_used=audited is not None,
                cross_anatomy_exams=len(cross_site_ids), preference_training=False,
                caveat="Original report proxies are not independent image truth; no preference labels were assigned."), details


def read_completed(run):
    identity = read_json(run / "run.json")
    p = readl(run / "parsed.jsonl")
    g = readl(run / "generations.jsonl")
    lock = read_json(run / "generation_lock.json")
    if (lock["records"] != len(g) or len(g) != len(p) or
        lock["parsed_digest"] != digest(p) or lock["generation_digest"] != digest(g)):
        raise ValueError("locked V3 response changed")
    return identity, g, p


def effect(cohort, formal, direct):
    f, d = [{x["case_id"]: x for x in rs} for rs in (formal, direct)]
    if len(f) != len(formal) or len(d) != len(direct) or f.keys() != d.keys() or f.keys() != {r["case_id"] for r in cohort}:
        raise ValueError("paired classification requires identical fully represented cases")
    data, transitions = [], Counter()
    for r in cohort:
        a, b = f[r["case_id"]], d[r["case_id"]]
        aa = a["answer_ok"] and a["answer"] == r["subtype"]
        bb = b["answer_ok"] and b["answer"] == r["subtype"]
        transitions[f"direct_{'right' if bb else 'wrong'}_formal_{'right' if aa else 'wrong'}"] += 1
        data.append((r["patient_id"], int(aa) - int(bb)))
    n = len(data)
    return dict(n=n, accuracy_delta_formal_minus_direct=sum(v for _, v in data) / n,
                delta_patient_bootstrap_95=patient_ci(data, lambda xs: sum(xs)/len(xs)),
                paired_transitions=dict(transitions),
                caveat="Same total generation budget; required evidence writing consumes tokens.")


def main(argv=None):
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="cmd", required=True)
    for sub in (subs.add_parser("pilot"), subs.add_parser("paired")):
        sub.add_argument("--manifest", type=Path, required=True)
        sub.add_argument("--splits", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        if sub.prog.endswith("pilot"):
            sub.add_argument("--pilot-dir", type=Path, required=True)
        else:
            sub.add_argument("--formal-run", type=Path, required=True)
            sub.add_argument("--direct-run", type=Path, required=True)
    args = p.parse_args(argv)
    cohorts = load_cohorts(args.manifest, args.splits)
    out = safe_output(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("audit output must be a new directory")
    if args.cmd == "pilot":
        raw = readl(args.pilot_dir / "raw_candidates.jsonl")
        lock = read_json(args.pilot_dir / "candidates_lock.json")
        table = None
        if (args.pilot_dir / "audited.json").is_file():
            sys.path.insert(0, str(HERE.parent / "qwen_cot_v3_pilot"))
            import pilot_core as q
            audit_rows = read_json(args.pilot_dir / "audited.json")
            audit_lock = read_json(args.pilot_dir / "audit_lock.json")
            if q.digest(audit_rows) != audit_lock.get("digest") or audit_lock.get("candidates") != lock.get("digest"):
                raise ValueError("Pilot audit sidecar does not match its lock")
            table = {x["case_id"]: x["mask"] for x in audit_rows}
        s, d = pilot_audit(cohorts["train"], raw, lock, table)
        atomic(out / "pilot_audit.json", s)
        atomic(out / "pilot_cases.jsonl", d, ndjson=True)
    else:
        f, _, ff = read_completed(args.formal_run)
        d, _, dd = read_completed(args.direct_run)
        if f["split"] != d["split"] or f["split"] not in ("validation", "test") or (
                f["config"]["arm"] != "formal" or d["config"]["arm"] != "direct"
                or {k: v for k, v in f["config"].items() if k != "arm"} !=
                {k: v for k, v in d["config"].items() if k != "arm"}):
            raise ValueError("paired experiment requires matched model, data, decoding and split")
        if f["config"]["data"]["manifest_sha256"] != sha(args.manifest) or (
            f["config"]["data"]["splits_sha256"] != sha(args.splits)):
            raise ValueError("evaluation data differs from generation data")
        s = effect(cohorts[f["split"]], ff, dd)
        atomic(out / "paired_classification.json", s)


if __name__ == "__main__":
    main()
