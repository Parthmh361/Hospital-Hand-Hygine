"""Aggregate per-video records into stats + findings; write dataset_validation.json / .md."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from handwash.labels import CLASSES
from . import checks

KEYS = [str(i) for i in range(8)] + ["100", "-1"]
KEY_NAME = {**{str(i): CLASSES[i] for i in range(8)}, "100": "rubbing, no step (other-or-wrists)", "-1": "ignored (no consensus / margin)"}


def _secs(rec):
    fps = rec["video"].get("fps") or 30.0
    return {k: v / fps for k, v in rec.get("train_counts", {}).items()}


def aggregate(recs, missing, orphans, full_decode):
    A = {"not_available": missing, "orphans": {k: {a: len(b) for a, b in v.items()} for k, v in orphans.items()},
         "orphan_examples": {k: {a: b[:5] for a, b in v.items()} for k, v in orphans.items()},
         "full_decode": full_decode, "sources": {}, "findings": []}
    F = A["findings"]

    def add(sev, msg, n, ex=()):
        F.append({"severity": sev, "message": msg, "count": n, "examples": list(ex)[:5]})

    by_src = defaultdict(list)
    for r in recs:
        by_src[r["source"]].append(r)
    pair_conf = defaultdict(lambda: np.zeros((8, 8)))
    for src, rs in by_src.items():
        S = {"videos": len(rs)}
        vids = [r["video"] for r in rs]
        S["unopenable"] = [r["name"] for r in rs if not r["video"].get("opened")]
        S["resolutions"] = dict(Counter(f'{v.get("width")}x{v.get("height")}' for v in vids if v.get("opened")))
        S["fps"] = dict(Counter(round(v.get("fps", 0), 2) for v in vids if v.get("opened")))
        S["hours"] = round(sum((v.get("duration_s") or 0) for v in vids) / 3600, 2)
        bad_dec = [r["name"] for r in rs if r["video"].get("opened") and not all(r["video"]["decode_ok"].values())]
        S["decode_failures"] = bad_dec
        decl = [r for r in rs if "decoded_frames" in r["video"]]
        mism = [r["name"] for r in decl if r["video"]["decoded_frames"] != r["video"]["declared_frames"]]
        S["declared_vs_decoded_mismatch"] = {"checked": len(decl), "mismatch": len(mism), "examples": mism[:5]}
        # label length vs frames
        ann = [(r, a) for r in rs for a in r.get("annotators", [])]
        parse_err = [(r, a) for r, a in ann if not a["ok"]]
        ok = [(r, a) for r, a in ann if a["ok"]]
        lenbad = [(r, a) for r, a in ok if not a["len_matches_video"]]
        diffs = [a["len_diff"] for r, a in lenbad]
        S["labels"] = {"annotation_files": len(ann), "parse_errors": len(parse_err),
                       "length_mismatch": len(lenbad), "length_diff_hist": dict(Counter(diffs).most_common(8)),
                       "bad_codes": sum(a["bad_codes"] > 0 for r, a in ok),
                       "csv_json_inconsistent": sum(a["csv_consistent"] is False for r, a in ok),
                       "csv_checked": sum(a["csv_consistent"] is not None for r, a in ok),
                       "videos_all_annotators_dropped": [r["name"] for r in rs if r.get("annotators") and r.get("n_annotators_used") == 0],
                       "videos_some_annotators_dropped": sum(1 for r in rs if r.get("annotators") and 0 < r.get("n_annotators_used", 0) < len(r["annotators"])),
                       "frames_are_decoded": bool(decl)}
        if parse_err:
            add("BLOCKER", f"{src}: annotation JSON parse errors", len(parse_err), [r["name"] for r, a in parse_err])
        if S["labels"]["videos_all_annotators_dropped"]:
            add("BLOCKER", f"{src}: videos where every annotator's label length != frame count (training gets IGNORE for the whole video)",
                len(S["labels"]["videos_all_annotators_dropped"]), S["labels"]["videos_all_annotators_dropped"])
        if lenbad:
            add("WARNING", f"{src}: annotator label length != {'decoded' if decl else 'declared'} frame count (annotator silently dropped by handwash.sources.frame_labels); diff histogram {S['labels']['length_diff_hist']}",
                len(lenbad), [f'{r["name"]}/{a["name"]}' for r, a in lenbad])
        if S["unopenable"]:
            add("BLOCKER", f"{src}: video cannot be opened", len(S["unopenable"]), S["unopenable"])
        if bad_dec:
            add("WARNING", f"{src}: first/middle/last frame failed to decode", len(bad_dec), bad_dec)
        if mism:
            add("WARNING", f"{src}: CAP_PROP_FRAME_COUNT != actually decoded frames", len(mism), mism)
        if S["labels"]["bad_codes"]:
            add("WARNING", f"{src}: annotation codes outside 0-7", S["labels"]["bad_codes"], [])
        if S["labels"]["csv_json_inconsistent"]:
            add("WARNING", f"{src}: CSV and JSON annotations disagree for the same annotator", S["labels"]["csv_json_inconsistent"],
                [f'{r["name"]}/{a["name"]}' for r, a in ok if a["csv_consistent"] is False])
        o = A["orphans"].get(src, {})
        if o.get("videos_without_annotations"):
            add("INFO", f"{src}: videos without any annotation (excluded by handwash.sources)", o["videos_without_annotations"], orphans[src]["videos_without_annotations"])
        if o.get("annotations_without_video"):
            add("WARNING", f"{src}: annotation files without a video", o["annotations_without_video"], orphans[src]["annotations_without_video"])
        # agreement
        ag = [r["agreement"] for r in rs if "agreement" in r]
        if ag:
            wash_frames = sum(a["all_washing_frames"] for a in ag)
            exact = sum(a["exact_agree_frames"] for a in ag)
            tot = sum(a["frames"] for a in ag)
            c2 = np.zeros((2, 2)); call = np.zeros((8, 8)); cw = np.zeros((8, 8))
            pairs = defaultdict(lambda: [np.zeros((8, 8)), np.zeros((8, 8))])
            for a in ag:
                names = a["names"]
                for key, d in a["pairs"].items():
                    i, j = map(int, key.split("-"))
                    c2 += np.array(d["is_washing"]); call += np.array(d["all"]); cw += np.array(d["wash"])
                    pk = "-".join(sorted([names[i], names[j]]))
                    pairs[pk][0] += np.array(d["all"]); pairs[pk][1] += np.array(d["wash"])
            pair_k = {k: {"kappa_all_frames": checks.kappa_from_confusion(v[0]), "kappa_washing_frames": checks.kappa_from_confusion(v[1]),
                          "frames": int(v[0].sum())} for k, v in pairs.items()}
            fl = defaultdict(lambda: [0, 0.0, np.zeros(8)])
            for a in ag:
                if "fleiss" in a:
                    f = a["fleiss"]; e = fl[f["n_raters"]]
                    e[0] += a["frames"]; e[1] += f["sum_p"]; e[2] += np.array(f["cat_totals"])
            S["agreement"] = {
                "videos_multi_annotator": len(ag), "frames": tot,
                "exact_agreement_on_all_washing_frames": exact / wash_frames if wash_frames else None,
                "all_washing_frames": wash_frames,
                "is_washing_agreement": float(np.trace(c2) / c2.sum()), "is_washing_kappa": checks.kappa_from_confusion(c2),
                "kappa_8class_all_frames_pooled": checks.kappa_from_confusion(call),
                "kappa_washing_frames_pooled": checks.kappa_from_confusion(cw),
                "kappa_pair_macro_all_frames": float(np.nanmean([v["kappa_all_frames"] for v in pair_k.values()])),
                "kappa_pair_macro_washing_frames": float(np.nanmean([v["kappa_washing_frames"] for v in pair_k.values()])),
                "pair_kappas": pair_k,
                "fleiss_by_n_raters": {str(n): checks.fleiss_from_pooled(e[0], e[1], e[2], n) for n, e in fl.items()},
                "confusion_washing_frames_ours8": cw.tolist(),
                "majority_kept_frames": sum(a["majority_kept"] for a in ag), "lost_to_margin15": sum(a["lost_to_margin"] for a in ag),
                "margin_kept_frames": sum(a["margin_kept"] for a in ag)}
            pair_conf[src] += cw
        # class seconds
        sec = defaultdict(float)
        for r in rs:
            for k, v in _secs(r).items():
                sec[k] += v
        S["train_label_seconds"] = {KEY_NAME[k]: round(sec.get(k, 0.0), 1) for k in KEYS}
        S["mean_annotator_zenodo_seconds"] = None
        washes = [np.mean([a["washing_s"] for a in r["annotators"] if a["ok"]]) for r in rs if any(a["ok"] for a in r.get("annotators", []))]
        if washes:
            S["washing_s_mean_per_video"] = float(np.mean(washes))
            S["washing_outliers"] = [{"name": r["name"], "washing_s": round(w, 1)} for r, w in
                                     zip([r for r in rs if any(a["ok"] for a in r.get("annotators", []))], washes) if w > 300 or w < 3][:20]
        A["sources"][src] = S
    # splits
    split = defaultdict(lambda: defaultdict(float))
    for r in recs:
        for k, v in _secs(r).items():
            split[r["split"]][k] += v
    A["split_seconds"] = {s: {KEY_NAME[k]: round(d.get(k, 0.0), 1) for k in KEYS} for s, d in split.items()}
    A["split_videos"] = dict(Counter(r["split"] for r in recs))
    A["split_missing_classes"] = {s: [CLASSES[i] for i in range(1, 8) if d.get(str(i), 0) <= 0] for s, d in split.items()}
    split_src = defaultdict(lambda: defaultdict(float))
    for r in recs:
        for k, v in _secs(r).items():
            split_src[f'{r["split"]}/{r["source"]}'][k] += v
    A["split_source_seconds"] = {s: {KEY_NAME[k]: round(d.get(k, 0.0), 1) for k in KEYS} for s, d in split_src.items()}
    for s, miss in A["split_missing_classes"].items():
        if s != "skip" and miss:
            add("WARNING" if s != "train" else "BLOCKER", f"split '{s}' has no frames for classes: {', '.join(miss)} (all sources pooled)", len(miss), miss)
    for s_, d_ in split.items():
        if s_ in ("val", "test") and d_.get("0", 0) <= 0:
            add("WARNING", f"split '{s_}' has 0 s of class 'other' (non-rubbing): the held-out set cannot measure false alarms", 0)
    present_pskus = {r["group"] for r in recs if r["source"] == "pskus"}
    for d_ in ("Reanimācija", "32.intensīvā"):
        if recs and any(r["source"] == "pskus" for r in recs) and d_ not in present_pskus:
            add("BLOCKER" if d_ == "Reanimācija" else "WARNING", f"PSKUS department '{d_}' (designated {'test' if d_ == 'Reanimācija' else 'val'}) has 0 extracted labelled videos yet (DataSets not extracted)", 0)
    wr = [r["name"] for r in recs if r["source"] == "metc" and re.search(r"-\d+\+-\d", r["name"])]
    if wr:
        add("WARNING", "handwash.sources.metc_participant mis-parses names with a '+' in the participant field (e.g. '...-64+-2' -> participant 6, val) so participant 64 leaks across train/val",
            len(wr), [f'{r["name"]}->{r["group"]}/{r["split"]}' for r in recs if r["name"] in wr])
    kag = [r for r in recs if r["source"] == "kaggle"]
    if kag:
        res = Counter(f'{r["video"].get("width")}x{r["video"].get("height")}' for r in kag)
        if len(res) > 1:
            add("INFO", f"kaggle: mixed resolutions {dict(res)} (all other sources are 320x240 or 640x480)", len(kag))
    dept = defaultdict(lambda: defaultdict(float)); dept_n = Counter(); dept_multi = Counter()
    for r in recs:
        if r["source"] == "pskus":
            dept_n[r["group"]] += 1
            dept_multi[r["group"]] += int(r.get("n_annotators_used", 0) >= 2)
            for k, v in _secs(r).items():
                dept[r["group"]][k] += v
    A["pskus_departments"] = {d: {"videos": dept_n[d], "multi_annotator_videos": dept_multi[d], "split": next((r["split"] for r in recs if r["source"] == "pskus" and r["group"] == d), None),
                                  "consensus_seconds": {CLASSES[i]: round(x.get(str(i), 0.0), 1) for i in range(8)} | {"rubbing no step": round(x.get("100", 0.0), 1)}}
                              for d, x in dept.items()}
    # class weights (train split, seconds, inverse-sqrt, mean 1 over present classes)
    tr = split.get("train", {})
    present = [i for i in range(8) if tr.get(str(i), 0) > 0]
    w = {i: 1 / np.sqrt(tr[str(i)]) for i in present}
    m = np.mean(list(w.values())) if w else 1
    A["class_weights_train_inv_sqrt"] = {CLASSES[i]: round(float(w[i] / m), 3) for i in present}
    return A


def write_reports(out: Path, recs, agg):
    out.mkdir(parents=True, exist_ok=True)
    for d in agg.get("duplicates", []):
        agg["findings"].append({"severity": "BLOCKER" if d["cross_split"] else "WARNING",
                                "message": ("duplicate file (identical bytes) across splits " if d["cross_split"] else "duplicate file (identical bytes) within one split ") + str(d["splits"]),
                                "count": len(d["files"]), "examples": d["files"][:5]})
    order = {"BLOCKER": 0, "WARNING": 1, "INFO": 2}
    agg["findings"].sort(key=lambda f: order[f["severity"]])
    (out / "dataset_validation.json").write_text(json.dumps({"summary": agg, "videos": recs}, indent=1, default=float))
    L = ["# Dataset validation", "",
         f"Videos validated: {len(recs)}. Frame counts are {'ACTUALLY DECODED' if agg['full_decode'] else 'the declared CAP_PROP_FRAME_COUNT (not decoded; run with --full-decode)'}.",
         f"Not yet available: {agg['not_available'] or 'none'}.", "", "## Findings (ranked)", ""]
    for f in agg["findings"]:
        L.append(f"- **{f['severity']}** {f['message']}: {f['count']} (e.g. {', '.join(map(str, f['examples'])) or '-'})")
    L += ["", "## Per source", ""]
    for s, S in agg["sources"].items():
        L += [f"### {s}", f"- videos {S['videos']}, hours {S['hours']}, resolutions {S['resolutions']}, fps {S['fps']}",
              f"- labels: {S['labels']}"]
        if "agreement" in S:
            a = S["agreement"]
            L += [f"- agreement ({a['videos_multi_annotator']} multi-annotator videos): exact {a['exact_agreement_on_all_washing_frames']:.3f} on frames all annotators mark washing; "
                  f"is_washing agreement {a['is_washing_agreement']:.3f} (kappa {a['is_washing_kappa']:.3f}); kappa 8-class all frames pooled {a['kappa_8class_all_frames_pooled']:.3f}, "
                  f"washing frames pooled {a['kappa_washing_frames_pooled']:.3f}; pair-macro {a['kappa_pair_macro_all_frames']:.3f} / {a['kappa_pair_macro_washing_frames']:.3f}; Fleiss {a['fleiss_by_n_raters']}",
                  f"- strict majority kept {a['majority_kept_frames']} of {a['frames']} frames; lost to +-15 frame margin {a['lost_to_margin15']} (kept {a['margin_kept_frames']})"]
        L += ["- training-label seconds (consensus, ours8): " + str(S["train_label_seconds"]), ""]
    L += ["## Class seconds per split", ""]
    for s, d in agg["split_seconds"].items():
        L.append(f"- **{s}** ({agg['split_videos'].get(s)} videos): {d}")
    L += ["", f"Missing classes per split: {agg['split_missing_classes']}", "", "### Per split and source", ""]
    for s, d in agg["split_source_seconds"].items():
        L.append(f"- {s}: {d}")
    L += ["", "## PSKUS departments (consensus seconds)", ""]
    for d, x in agg["pskus_departments"].items():
        L.append(f"- {d} [{x['split']}]: {x['videos']} videos, {x['multi_annotator_videos']} multi-annotator; {x['consensus_seconds']}")
    L += ["", f"## Suggested class weights (train split, inverse-sqrt seconds, mean 1)", f"{agg['class_weights_train_inv_sqrt']}", ""]
    (out / "dataset_validation.md").write_text("\n".join(L))
