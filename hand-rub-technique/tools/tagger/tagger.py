"""OpenCV video tagging tool for hand-rub steps.

    python -m tools.tagger.tagger <video_or_folder> --annotator NAME [--annotator-index K]
        [--review PRED.json] [--headless-script KEYS.txt] [--allow-partial] [--redo]

State transitions live in TaggerState (pure). Session adds file I/O. The GUI and the headless
runner both just feed key names to Session.press() and call Session.advance().
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from handwash.labels import CLASSES, NUM_CLASSES

from . import label_io as lio

UNL = lio.UNLABELLED
SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0]
MAX_UNDO = 200
AUTOSAVE_SECONDS = 30.0
# BGR colours, index = class code; grey for unlabelled.
COLORS = [(150, 150, 150), (60, 60, 230), (60, 160, 240), (60, 200, 60), (200, 200, 40),
          (230, 100, 40), (200, 60, 200), (40, 220, 220)]
UNLABELLED_COLOR = (90, 90, 90)


class TaggerState:
    """Pure editing state: playhead, current label, paint, segments, undo/redo, flags."""

    def __init__(self, num_frames: int, fps: float = 30.0, data: lio.LabelData | None = None,
                 predictions: np.ndarray | None = None, prompted_step: str | None = None,
                 annotator: str = "", video_name: str = ""):
        self.num_frames = int(num_frames)
        self.fps = float(fps) or 30.0
        if data is not None:
            self.codes = data.codes.astype(int).copy()
            self.washing = data.washing.astype(int).copy()
            self.flags = [data.ring, data.armband, data.long_nails]
        else:
            self.codes = np.full(self.num_frames, UNL, dtype=int)
            self.washing = np.zeros(self.num_frames, dtype=int)
            self.flags = [0, 0, 0]
        self.predictions = predictions
        self.prompted_step = prompted_step
        self.annotator = annotator
        self.video_name = video_name
        self.pos = 0
        self.playing = False
        self.speed_idx = 2
        self.current_code = 0
        self.current_washing = 0
        self.paint = False
        self.seg_start: int | None = None
        self.seg_end: int | None = None
        self.dirty = False
        self.message = ""
        self.quit_requested = False
        self.next_requested = False
        self._undo: list[tuple] = []
        self._redo: list[tuple] = []
        self._group: str | None = None  # open undo group (a paint stroke)

    # ---- helpers
    @property
    def speed(self) -> float:
        return SPEEDS[self.speed_idx]

    def num_unlabelled(self) -> int:
        return int((self.codes == UNL).sum())

    def to_label_data(self, fps: float | None = None) -> lio.LabelData:
        return lio.LabelData(codes=self.codes.copy(), washing=self.washing.copy(),
                             fps=fps or self.fps, ring=self.flags[0], armband=self.flags[1],
                             long_nails=self.flags[2], annotator=self.annotator,
                             video=self.video_name)

    def _snapshot(self) -> tuple:
        return (self.codes.copy(), self.washing.copy(), tuple(self.flags))

    def _restore(self, snap: tuple) -> None:
        self.codes, self.washing = snap[0].copy(), snap[1].copy()
        self.flags = list(snap[2])

    def _begin_edit(self, group: str | None = None) -> None:
        """Push an undo snapshot unless we are continuing an open paint stroke."""
        if group is not None and group == self._group:
            return
        self._undo.append(self._snapshot())
        del self._undo[:-MAX_UNDO]
        self._redo.clear()
        self._group = group

    def _clamp(self, f: int) -> int:
        return int(min(max(f, 0), self.num_frames - 1))

    def _fill(self, a: int, b: int) -> None:
        """Label frames a..b inclusive with the current label."""
        a, b = self._clamp(min(a, b)), self._clamp(max(a, b))
        self.codes[a:b + 1] = self.current_code
        self.washing[a:b + 1] = self.current_washing
        self.dirty = True

    # ---- movement
    def seek(self, frame: int) -> None:
        """Jump without painting (timeline click, disagreement jump)."""
        self._group = None
        self.pos = self._clamp(frame)

    def move(self, new: int) -> None:
        """Move the playhead; while paint is on, label every frame passed (inclusive)."""
        new = self._clamp(new)
        if self.paint and new != self.pos:
            self._begin_edit("paint")
            self._fill(self.pos, new)
        self.pos = new

    def advance(self, n: int = 1) -> None:
        if n <= 0:
            return
        target = self.pos + n
        if target >= self.num_frames - 1:
            self.move(self.num_frames - 1)
            self.playing = False
            self._group = None
        else:
            self.move(target)

    # ---- keys
    def press(self, key: str) -> None:
        """Apply one key (names: '0'-'7', space, ',', '.', '[', ']', '-', '=', p s e w l u r g a n j f q)."""
        self.message = ""
        if len(key) == 1 and key in "01234567":
            self._group = None
            self.current_code = int(key)
            self.current_washing = lio.default_washing(self.current_code)
            if self.paint:
                self._begin_edit("paint")
                self._fill(self.pos, self.pos)
        elif key == "space":
            self.playing = not self.playing
            if not self.playing:
                self._group = None
        elif key == ",":
            self.playing = False
            self.move(self.pos - 1)
        elif key == ".":
            self.playing = False
            self.move(self.pos + 1)
        elif key == "[":
            self.move(self.pos - int(round(self.fps)))
        elif key == "]":
            self.move(self.pos + int(round(self.fps)))
        elif key == "-":
            self.speed_idx = max(0, self.speed_idx - 1)
        elif key == "=":
            self.speed_idx = min(len(SPEEDS) - 1, self.speed_idx + 1)
        elif key == "p":
            self.paint = not self.paint
            self._group = None
            if self.paint:
                self._begin_edit("paint")
                self._fill(self.pos, self.pos)
        elif key == "l":  # label only the frame under the playhead
            self._group = None
            self._begin_edit()
            self._fill(self.pos, self.pos)
        elif key == "s":
            self.seg_start = self.pos
            self.message = f"segment start {self.pos}"
        elif key == "e":
            self._mark_end()
        elif key == "w":
            self.current_washing = 1 - self.current_washing
            self.message = f"is_washing={self.current_washing}"
            if self.paint:
                self._begin_edit("paint")
                self._fill(self.pos, self.pos)
        elif key == "u":
            self._do_undo()
        elif key == "r":
            self._do_redo()
        elif key in ("g", "a", "n"):
            self._group = None
            self._begin_edit()
            i = "gan".index(key)
            self.flags[i] = 1 - self.flags[i]
            self.dirty = True
        elif key == "j":
            self._jump_disagreement()
        elif key == "f":
            self.next_requested = True
        elif key == "q":
            self.quit_requested = True

    def _mark_end(self) -> None:
        if self.seg_start is None:
            self.message = "press s first"
            return
        self.seg_end = self.pos
        self._group = None
        self._begin_edit()
        self._fill(self.seg_start, self.seg_end)
        self.message = f"filled {min(self.seg_start, self.seg_end)}-{max(self.seg_start, self.seg_end)}"
        self.seg_start = self.seg_end = None

    def _do_undo(self) -> None:
        self._group = None
        if not self._undo:
            self.message = "nothing to undo"
            return
        self._redo.append(self._snapshot())
        self._restore(self._undo.pop())
        self.dirty = True

    def _do_redo(self) -> None:
        self._group = None
        if not self._redo:
            self.message = "nothing to redo"
            return
        self._undo.append(self._snapshot())
        self._restore(self._redo.pop())
        self.dirty = True

    # ---- review
    def disagreement_mask(self) -> np.ndarray:
        if self.predictions is None:
            return np.zeros(self.num_frames, dtype=bool)
        return lio.disagreement_mask(self.codes, self.predictions)

    def _jump_disagreement(self) -> None:
        if self.predictions is None:
            self.message = "no --review file"
            return
        m = self.disagreement_mask()
        starts = np.flatnonzero(m & ~np.concatenate([[False], m[:-1]]))
        if len(starts) == 0:
            self.message = "no disagreements"
            return
        later = starts[starts > self.pos]
        self.seek(int(later[0] if len(later) else starts[0]))


class Session:
    """TaggerState + files for one clip."""

    def __init__(self, video: Path, annotator: str, annotator_index: int = 2,
                 review: Path | None = None, allow_partial: bool = False):
        import cv2
        self.video = Path(video)
        self.annotator = annotator
        self.allow_partial = allow_partial
        cap = cv2.VideoCapture(str(self.video))
        if not cap.isOpened():
            raise SystemExit(f"cannot open video {self.video}")
        n = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        self.json_path = lio.annotation_path(self.video, annotator_index)
        data = self._resume(n)
        preds = lio.load_predictions(review, n) if review else None
        self.state = TaggerState(n, fps, data, preds, lio.read_prompted_step(self.video),
                                 annotator, self.video.name)
        self.state.dirty = False
        self.last_save = time.monotonic()
        self.saved_ok: bool | None = None

    def _resume(self, n: int) -> lio.LabelData | None:
        draft, final = lio.draft_path(self.json_path), self.json_path
        for p, unl in ((draft, True), (final, False)):
            if p.exists() and (p is final or not final.exists()
                               or p.stat().st_mtime >= final.stat().st_mtime):
                try:
                    return lio.load_labels(p, num_frames=n, allow_unlabelled=unl)
                except lio.LabelError as e:
                    print(f"warning: ignoring {p}: {e}", file=sys.stderr)
        auto = self.video.parent.parent / "Annotations" / "Annotator1" / f"{self.video.stem}.json"
        if auto.exists() and auto != final and json.loads(auto.read_text()).get("weak"):
            print("starting from the recorder's automatic labels: correct the step boundaries, then save")
            data = lio.load_labels(auto, num_frames=n)
            for a, b in data.extra.get("uncertain_frames", []):
                data.codes[a:b] = UNL          # left for the person to decide
            return data
        return None

    def save(self, final: bool = True) -> bool:
        """Final save refuses unlabelled frames (unless allow_partial); otherwise writes a draft."""
        st = self.state
        data = st.to_label_data()
        try:
            lio.save_labels(self.json_path, data, allow_partial=self.allow_partial)
            st.message = f"saved {self.json_path.name}"
            ok = True
        except lio.PartialLabelError:
            lio.save_draft(self.json_path, data)
            st.message = f"{st.num_unlabelled()} unlabelled frames: draft saved, final NOT written"
            ok = False
        st.dirty = False if ok else st.dirty
        self.last_save = time.monotonic()
        self.saved_ok = ok
        return ok

    def maybe_autosave(self) -> None:
        if self.state.dirty and time.monotonic() - self.last_save >= AUTOSAVE_SECONDS:
            self.save()

    def press(self, key: str) -> None:
        if key == "save":
            self.save()
        elif key in ("quit", "next"):
            self.save()
            self.state.quit_requested = key == "quit"
            self.state.next_requested = key == "next"
        else:
            self.state.press(key)


# ----------------------------------------------------------------------------- headless

def parse_script(text: str) -> list[str]:
    """One token per line; blank lines and '#' comments ignored. 'wait N' -> advance N frames."""
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def run_script(session: Session, tokens: list[str]) -> None:
    """Feed tokens into the session with no window. `wait N` plays N frames forward."""
    st = session.state
    for tok in tokens:
        if tok.startswith("wait"):
            n = int(tok.split()[1])
            st.advance(n)
        elif tok.startswith("seek"):
            st.seek(int(tok.split()[1]))
        else:
            session.press(tok)
        if st.quit_requested or st.next_requested:
            return
    if st.dirty:
        session.save()


# ----------------------------------------------------------------------------- GUI

KEYMAP = {ord(" "): "space", ord(","): ",", ord("."): ".", ord("["): "[", ord("]"): "]",
          ord("-"): "-", ord("="): "=", ord("+"): "=", ord("p"): "p", ord("s"): "s",
          ord("e"): "e", ord("w"): "w", ord("u"): "u", ord("r"): "r", ord("g"): "g",
          ord("a"): "a", ord("n"): "n", ord("j"): "j", ord("l"): "l", ord("f"): "f",
          ord("q"): "q", ord("S"): "save", 19: "save", 27: "q"}
KEYMAP.update({ord(str(i)): str(i) for i in range(8)})
WINDOW = "tagger"
TARGET_W = 1280
BAR_H = 22


def draw_bar(img, y: int, codes: np.ndarray, x0: int, width: int, height: int, mark=None) -> None:
    import cv2
    n = len(codes)
    xs = np.linspace(0, n, width + 1).astype(int)
    for i in range(width):
        seg = codes[xs[i]:max(xs[i + 1], xs[i] + 1)]
        c = int(seg[0]) if len(seg) else UNL
        col = UNLABELLED_COLOR if c < 0 else COLORS[c]
        img[y:y + height, x0 + i] = col
    if mark is not None:
        m = np.asarray(mark)
        for i in range(width):
            if m[xs[i]:max(xs[i + 1], xs[i] + 1)].any():
                cv2.line(img, (x0 + i, y), (x0 + i, y + 4), (255, 255, 255), 1)


def render(session: Session, frame: np.ndarray) -> tuple[np.ndarray, dict]:
    import cv2
    st = session.state
    h, w = frame.shape[:2]
    scale = TARGET_W / w if w != TARGET_W else 1.0
    if scale != 1.0:
        frame = cv2.resize(frame, (TARGET_W, int(h * scale)), interpolation=cv2.INTER_LINEAR)
    h, w = frame.shape[:2]
    rows = 2 if st.predictions is not None else 1
    panel_h = 3 * 20 + rows * (BAR_H + 4) + 70
    canvas = np.zeros((h + panel_h, w, 3), np.uint8)
    canvas[:h] = frame
    t = st.pos / st.fps
    hud = [
        f"frame {st.pos}/{st.num_frames - 1}  t={t:7.2f}s  speed {st.speed}x  "
        f"{'PLAY' if st.playing else 'pause'}  annotator {st.annotator}"
        f"{'  *UNSAVED*' if st.dirty else ''}",
        f"label {st.current_code} {CLASSES[st.current_code]}  washing={st.current_washing}  "
        f"paint {'ON' if st.paint else 'off'}  ring={st.flags[0]} armband={st.flags[1]} nails={st.flags[2]}"
        + (f"  seg_start={st.seg_start}" if st.seg_start is not None else ""),
        (f"prompted: {st.prompted_step}  " if st.prompted_step else "")
        + f"at playhead: {CLASSES[st.codes[st.pos]] if st.codes[st.pos] >= 0 else 'unlabelled'}"
        + (f"   | {st.message}" if st.message else ""),
    ]
    for i, line in enumerate(hud):
        cv2.putText(canvas, line, (8, h + 16 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    x0, bw = 8, w - 16
    y = h + 66
    bars = {"y": y, "x0": x0, "w": bw, "h": BAR_H}
    draw_bar(canvas, y, st.codes, x0, bw, BAR_H)
    if st.predictions is not None:
        draw_bar(canvas, y + BAR_H + 4, st.predictions, x0, bw, BAR_H, mark=st.disagreement_mask())
        cv2.putText(canvas, "pred", (x0, y + 2 * BAR_H + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (200, 200, 200), 1, cv2.LINE_AA)
    px = x0 + int(st.pos / max(st.num_frames - 1, 1) * (bw - 1))
    cv2.line(canvas, (px, y - 3), (px, y + rows * (BAR_H + 4)), (255, 255, 255), 2)
    ly = y + rows * (BAR_H + 4) + 14
    lx = x0
    for c in range(NUM_CLASSES):
        cv2.rectangle(canvas, (lx, ly - 10), (lx + 12, ly + 2), COLORS[c], -1)
        cv2.putText(canvas, f"{c} {CLASSES[c]}", (lx + 16, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (230, 230, 230), 1, cv2.LINE_AA)
        lx += 16 + 8 * len(f"{c} {CLASSES[c]}") + 12
    return canvas, bars


class FrameReader:
    """Sequential-friendly random access over cv2.VideoCapture."""

    def __init__(self, path: Path):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(str(path))
        self.next_idx = 0
        self.last = np.zeros((240, 320, 3), np.uint8)

    def get(self, idx: int) -> np.ndarray:
        if idx != self.next_idx:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, idx)
            self.next_idx = idx
        ok, fr = self.cap.read()
        if ok:
            self.last = fr
            self.next_idx = idx + 1
        return self.last

    def close(self) -> None:
        self.cap.release()


def run_gui(session: Session) -> None:
    import cv2
    st = session.state
    reader = FrameReader(session.video)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    bars: dict = {}

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and bars and bars["y"] - 3 <= y <= bars["y"] + 2 * BAR_H + 8:
            frac = min(max((x - bars["x0"]) / max(bars["w"] - 1, 1), 0.0), 1.0)
            st.seek(int(round(frac * (st.num_frames - 1))))

    cv2.setMouseCallback(WINDOW, on_mouse)
    acc, last_t = 0.0, time.monotonic()
    quit_warned = False
    while True:
        now = time.monotonic()
        if st.playing:
            acc += (now - last_t) * st.fps * st.speed
            n = int(acc)
            acc -= n
            st.advance(n)
        last_t = now
        canvas, bars = render(session, reader.get(st.pos))
        cv2.imshow(WINDOW, canvas)
        k = cv2.waitKey(15)
        if k != -1:
            name = KEYMAP.get(k & 0xFF) if (k & 0xFF) != 255 else None
            if name:
                if name == "q" and not quit_warned and st.num_unlabelled() and not session.allow_partial:
                    st.message = f"{st.num_unlabelled()} unlabelled frames. Press q again to quit (draft is kept)"
                    session.save()
                    quit_warned = True
                    continue
                session.press("save" if name == "save" else ("quit" if name == "q" else
                                                             "next" if name == "f" else name))
        session.maybe_autosave()
        if st.quit_requested or st.next_requested:
            break
    reader.close()
    cv2.destroyAllWindows()


# ----------------------------------------------------------------------------- CLI

def find_videos(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    folder = target / "Videos" if (target / "Videos").is_dir() else target
    return sorted(folder.glob("*.mp4"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.tagger.tagger")
    ap.add_argument("target", type=Path, help="a video file or a folder of mp4s")
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--annotator-index", type=int, default=2,
                    help="folder number; 1 is reserved for the recorder's automatic labels")
    ap.add_argument("--review", type=Path, help="model predictions JSON to compare against")
    ap.add_argument("--headless-script", type=Path, help="run key tokens from a file, no window")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--redo", action="store_true", help="also open clips already fully labelled")
    args = ap.parse_args(argv)

    videos = find_videos(args.target)
    if not videos:
        print(f"no mp4 files under {args.target}", file=sys.stderr)
        return 1
    tokens = parse_script(args.headless_script.read_text()) if args.headless_script else None
    for video in videos:
        out = lio.annotation_path(video, args.annotator_index)
        if not args.redo and lio.is_fully_labelled(out):
            print(f"skip (already labelled): {video.name}")
            continue
        session = Session(video, args.annotator, args.annotator_index, args.review, args.allow_partial)
        print(f"tagging {video.name}  ({session.state.num_frames} frames)")
        if tokens is not None:
            run_script(session, tokens)
        else:
            run_gui(session)
            if session.state.dirty:
                session.save()
        if session.state.quit_requested and tokens is None:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
