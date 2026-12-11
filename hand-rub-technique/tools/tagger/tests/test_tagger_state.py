import numpy as np

from tools.tagger.tagger import TaggerState


def press(st, *keys):
    for k in keys:
        st.press(k)


def test_number_key_sets_label_and_default_washing():
    st = TaggerState(100)
    press(st, "3")
    assert (st.current_code, st.current_washing) == (3, 1)
    press(st, "0")
    assert (st.current_code, st.current_washing) == (0, 0)
    press(st, "w")
    assert st.current_washing == 1  # class 0 marked as rubbing
    assert st.num_unlabelled() == 100  # no painting yet


def test_segment_fill_inclusive():
    st = TaggerState(100)
    press(st, "4")
    st.seek(10)
    press(st, "s")
    st.seek(19)
    press(st, "e")
    assert (st.codes[10:20] == 4).all() and st.codes[9] == -1 and st.codes[20] == -1
    assert (st.washing[10:20] == 1).all()
    assert st.dirty


def test_segment_end_before_start_and_missing_start():
    st = TaggerState(50)
    press(st, "2", "e")
    assert st.num_unlabelled() == 50 and "press s" in st.message
    st.seek(20)
    press(st, "s")
    st.seek(15)
    press(st, "e")
    assert (st.codes[15:21] == 2).all() and st.num_unlabelled() == 44


def test_paint_mode_labels_frames_passed():
    st = TaggerState(100)
    press(st, "5", "p")
    st.advance(40)
    press(st, "p")
    st.advance(10)  # paint off: no labelling
    assert (st.codes[:41] == 5).all() and (st.codes[41:] == -1).all()
    assert st.pos == 50


def test_paint_covers_steps_and_jumps_and_backwards():
    st = TaggerState(200, fps=30)
    press(st, "1", "p", ".", ".", "]")
    assert (st.codes[:33] == 1).all() and st.codes[33] == -1 and st.pos == 32
    press(st, ",")  # backwards labels the frame we land on
    assert st.pos == 31


def test_seek_does_not_paint():
    st = TaggerState(100)
    press(st, "1", "p")
    st.seek(60)
    press(st, "p")
    assert st.codes[0] == 1 and (st.codes[1:] == -1).all()


def test_undo_redo_multi_level():
    st = TaggerState(100)
    press(st, "1", "p")
    st.advance(10)
    press(st, "p", "2")
    st.seek(50)
    press(st, "l")
    st.seek(60)
    press(st, "s")
    st.seek(69)
    press(st, "e")
    assert st.codes[60:70].tolist() == [2] * 10
    press(st, "u")
    assert (st.codes[60:70] == -1).all() and st.codes[50] == 2
    press(st, "u")
    assert st.codes[50] == -1 and (st.codes[:11] == 1).all()
    press(st, "u")  # whole paint stroke is one undo step
    assert st.num_unlabelled() == 100
    press(st, "u")
    assert "nothing to undo" in st.message
    press(st, "r", "r", "r")
    assert (st.codes[:11] == 1).all() and st.codes[50] == 2 and st.codes[60] == 2
    press(st, "r")
    assert "nothing to redo" in st.message
    press(st, "u", "2")  # a new edit clears redo
    st.seek(5)
    press(st, "l", "r")
    assert "nothing to redo" in st.message


def test_flags_toggle_and_undo():
    st = TaggerState(10)
    press(st, "g", "a", "n")
    assert st.flags == [1, 1, 1]
    press(st, "u")
    assert st.flags == [1, 1, 0]
    assert st.to_label_data().ring == 1


def test_play_speed_and_end_of_clip_stops():
    st = TaggerState(30)
    press(st, "space")
    assert st.playing
    st.advance(100)
    assert st.pos == 29 and not st.playing
    assert st.speed == 1.0
    press(st, "=", "=", "=")
    assert st.speed == 4.0
    press(st, "-", "-", "-", "-", "-")
    assert st.speed == 0.25


def test_step_and_jump_clamp():
    st = TaggerState(100, fps=30)
    press(st, ",")
    assert st.pos == 0
    press(st, "]", "]")
    assert st.pos == 60
    press(st, "[")
    assert st.pos == 30
    press(st, "[", "[")
    assert st.pos == 0


def test_review_jump_to_next_disagreement():
    pred = np.zeros(100, dtype=int)
    st = TaggerState(100, predictions=pred)
    st.codes[:] = 0
    st.codes[20:25] = 1
    st.codes[70:72] = 3
    press(st, "j")
    assert st.pos == 20
    press(st, "j")
    assert st.pos == 70
    press(st, "j")  # wraps
    assert st.pos == 20
    assert st.disagreement_mask().sum() == 7
    st2 = TaggerState(10)
    press(st2, "j")
    assert "no --review" in st2.message


def test_person_starts_from_recorder_labels(tmp_path):
    import json

    import cv2
    from tools.tagger.tagger import Session
    (tmp_path / "p01" / "Videos").mkdir(parents=True)
    (tmp_path / "p01" / "Annotations" / "Annotator1").mkdir(parents=True)
    video = tmp_path / "p01" / "Videos" / "c.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for _ in range(20):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    auto = {"labels": [{"code": 5, "is_washing": 1}] * 20, "is_ring_present": 0, "is_armband_present": 0,
            "is_long_nails_present": 0, "schema": "handwash-own-v1", "class_scheme": "ours8", "fps": 30.0,
            "num_frames": 20, "annotator": "auto-guided", "video": "c.mp4", "weak": True, "uncertain_frames": [[0, 5]]}
    (tmp_path / "p01" / "Annotations" / "Annotator1" / "c.json").write_text(json.dumps(auto))
    s = Session(video, "me", annotator_index=2)
    assert (s.state.codes[5:] == 5).all() and s.state.num_unlabelled() == 5
