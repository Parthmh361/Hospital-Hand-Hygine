"""How a saved film scene is replayed as if one fixed ward camera had filmed it.

Close-ups from another camera are cut out and time is closed up, so whatever was going on is taken to continue behind them.
"""
import json
import pickle
from pathlib import Path

from paths import DATA
from recognise import Memory, settled

HERE = Path(__file__).resolve().parent
SPLIT = json.loads((HERE / "split.json").read_text())
SETTLED = {}


def usable(zones):
    """Practice zones were drawn for the first tests. The sharps bin was a mistake, and a supplies table is surroundings:
    auditors mark the procedure at the patient, not the reach for supplies."""
    return [{**z, "type": "surroundings"} if z["name"] == "Supplies" else z for z in zones if z["name"] != "Sharps bin"]


def views(scene):
    """[(from, to, zones)] in film seconds."""
    if scene in SPLIT["practice"]:
        from scenes_practice import VIEWS
    elif scene in SPLIT["final"]:
        from scenes_final import VIEWS
    else:
        from scenes_unseen import VIEWS
    return [(a, b, usable(z)) for a, b, z in VIEWS[scene]]


def replay(scene):
    """The pictures a fixed camera would have seen: rows with "t" (closed-up time), "film" (film time) and "zones"."""
    rows, skipped, last = [], 0.0, None
    plan = views(scene)
    for row in pickle.loads((DATA / "activity" / f"{scene}.pkl").read_bytes()):
        film = row["t"]
        zones = next((z for a, b, z in plan if a <= film <= b), [])
        if not zones:
            continue
        if last is not None and film - last > 1:
            skipped += film - last - .1
        last = film
        people = [{"id": p["id"], "kp": p["kp"], "clothes": p["look"], "items": []} for p in row["people"]]
        rows.append({"t": round(film - skipped, 2), "film": film, "zones": zones, "people": people,
                     "depth": row["depth"], "who": row["who"]})
    return rows


def film_time(t, rows):
    """Closed-up time back to film time. Something last seen right before a cut went on behind it, so it ended after it."""
    after = [r for r in rows if r["t"] >= t - .05]
    if not after:
        return rows[-1]["film"]
    here = after[0]
    following = after[1] if len(after) > 1 else here
    return following["film"] if following["film"] - here["film"] > 1 else here["film"]


def settle_all(scene):
    """Everyone's final number, role and hand measurements for the whole scene, as the live recogniser settles them."""
    if scene not in SETTLED:
        memory, waiting, out = Memory(), [], []
        for row in replay(scene):
            waiting.append({**row, "people": memory(row["t"], row["people"], row["zones"])})
            while row["t"] - waiting[0]["t"] >= memory.wait:
                out.append(settled(memory, waiting.pop(0)))
        out += [settled(memory, row) for row in waiting]
        for row in out:
            row.pop("depth"), row.pop("who")
        seen, asked = (pickle.loads(path.read_bytes()) if path.exists() else {} for path in (
            DATA / "activity" / f"{scene}.look", DATA / "activity" / f"{scene}.vlm"))
        for row in out:                 # kept by film time and the tracker's number
            row["seen"] = {(row["t"], p["raw"]): seen[row["film"], p["raw"]] for p in row["people"] if (row["film"], p["raw"]) in seen}
            row["asked"] = {(row["t"], p["raw"]): asked[row["film"], p["raw"]] for p in row["people"] if (row["film"], p["raw"]) in asked}
        SETTLED[scene] = out
    return SETTLED[scene]
