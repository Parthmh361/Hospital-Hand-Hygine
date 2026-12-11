"""Keep track of every trained model: list them, check they load, switch the one the app uses, back them up.

    python -m tools.models list                 # writes runs/MODELS.md and runs/registry.json
    python -m tools.models use final_20261211-0021
    python -m tools.models backup ~/Documents   # one zip with every model, its card and its report

runs/final/ is the model the app loads. Every model also keeps its own folder, runs/<name>/, so switching
back and forth never loses one.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
KEEP = ("model.pt", "card.json", "rules.json", "calibration.json", "report.md", "replay.npz", "history.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def describe(folder: Path) -> dict:
    sys.path.insert(0, str(ROOT))
    from handwash.train import load_model, members
    card = json.loads((folder / "card.json").read_text()) if (folder / "card.json").exists() else {}
    hist = json.loads((folder / "history.json").read_text()) if (folder / "history.json").exists() else []
    try:
        net, _ = load_model(folder / "model.pt", "cpu")
        loads, networks, config = True, len(members(net)), members(net)[0].config
    except Exception as e:                 # a damaged file must show up here, not in the app
        loads, networks, config = f"no: {e}", 0, {}
    best = max(hist, key=lambda r: sum(r["val"].values())) if hist else None
    kind = "app model" if card else "experiment (one network)" if hist else "unknown"
    return dict(
        name=folder.name, folder=str(folder.relative_to(ROOT)), kind=kind, loads=loads, networks=networks,
        sees_s=round(sum(config.get("dilations", [])) / 10, 1) if config else None,     # seconds either side, at 10 fps
        setting=card.get("setting", "base" if card else None), created=card.get("created"),
        trained_on=card.get("train_videos"), val=card.get("val_per_source") or (best and {k: round(v, 3) for k, v in best["val"].items()}),
        val_mean=card.get("val_macro_f1") or (best and round(sum(best["val"].values()) / len(best["val"]), 4)),
        test={k: v.get("macro_f1") for k, v in card.get("test", {}).items()} or None,
        files={f: (folder / f).stat().st_size for f in KEEP if (folder / f).exists()},
        sha256=sha256(folder / "model.pt"))


def in_use() -> str | None:
    card = RUNS / "final" / "card.json"
    return json.loads(card.read_text()).get("name") if card.exists() else None


def list_models() -> list[dict]:
    rows = [describe(f) for f in sorted(RUNS.iterdir()) if f.is_dir() and f.name != "final" and (f / "model.pt").exists()]
    live = in_use()
    for r in rows:
        r["in_use"] = r["name"] == live
    (RUNS / "registry.json").write_text(json.dumps(dict(updated=datetime.now().astimezone().isoformat(timespec="seconds"),
                                                         in_use=live, models=rows), indent=1))
    fmt = lambda d: ", ".join(f"{k} {v:.2f}" for k, v in d.items() if v is not None) if d else "-"
    L = ["# Trained models", "", f"The app loads `runs/final/`, a copy of **{live}**. Scores are macro-F1, 0 to 1:",
         "validation decides which model is used; test is held-out people and departments, looked at once.", "",
         "| Model | Kind | In use | Loads | Validation | Test | Trained on |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| `{r['name']}` | {r['kind']}{', ' + r['setting'] if r['setting'] else ''} | {'**yes**' if r['in_use'] else ''} | "
                 f"{'yes' if r['loads'] is True else r['loads']} | {fmt(r['val'])} (mean {r['val_mean']}) | {fmt(r['test'])} | "
                 f"{', '.join(f'{k} {v}' for k, v in (r['trained_on'] or {}).items()) or '-'} |")
    L += ["", "Switch the app to another model: `python -m tools.models use <name>`, then reload the page.",
          "Back up every model: `python -m tools.models backup <folder>`.",
          "Each folder holds model.pt (weights), card.json (data and scores), rules.json (tuned smoothing),",
          "report.md (test report) and replay.npz (examples used when teaching new hands)."]
    (RUNS / "MODELS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return rows


def use(name: str) -> None:
    src = RUNS / name
    if not (src / "card.json").exists():
        raise SystemExit(f"{name} is not an app model (it needs card.json). See runs/MODELS.md.")
    live = in_use()
    if live and not (RUNS / live).exists():          # never lose the model being replaced
        shutil.copytree(RUNS / "final", RUNS / live)
    tmp = RUNS / ".final_new"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    shutil.rmtree(RUNS / "final", ignore_errors=True)
    tmp.rename(RUNS / "final")
    print(f"The app now uses {name} (was {live}). Reload the app page to load it.")
    list_models()


def backup(dest: str) -> None:
    out = Path(dest).expanduser() / f"hand-rub-models-{datetime.now():%Y%m%d-%H%M}.zip"
    list_models()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(RUNS.glob("*/*")) + [RUNS / "MODELS.md", RUNS / "registry.json"]:
            if f.is_file() and (f.name in KEEP or f.parent == RUNS):
                z.write(f, f.relative_to(RUNS.parent))
    print(f"saved {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    {"list": lambda: list_models(), "use": lambda: use(sys.argv[2]), "backup": lambda: backup(sys.argv[2])}[cmd]()
