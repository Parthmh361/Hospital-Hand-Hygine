# Tagging tool

Mark which step is happening on every frame of your own clips.

    .venv/bin/python -m tools.tagger.tagger data/own/p01 --annotator yourname

Clips made with the guided recorder open with their automatic labels already filled in. The grey parts
around each step change were left for you: fill them, then save. A clip needs every frame labelled
before it counts as finished (a draft is kept until then).

1. Press `space` to play, `,` and `.` to step one frame, `[` and `]` to jump one second, or click the timeline.
2. Press `0`-`7` to choose the label: 0 other, 1 palm to palm, 2 back of hands, 3 between fingers,
   4 backs of fingers, 5 thumbs, 6 fingertips, 7 wrists.
3. Either press `p` to paint while the video plays, or `s` at the start and `e` at the end to fill a segment.
4. `u` undo, `r` redo. `w` switches "rubbing" on or off for label 0.
5. `S` (capital) saves, `f` saves and opens the next clip, `q` quits.

`--review predictions.json` shows the model's labels under yours; `j` jumps to the next disagreement.
