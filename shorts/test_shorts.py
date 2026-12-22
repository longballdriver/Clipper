import json

import numpy as np

import shorts


def test_seconds():
    assert [shorts.seconds(t) for t in ("90", "1:30", "1:02:03")] == [90, 90, 3723]


def test_json3_words(tmp_path):
    f = tmp_path / "c.json3"
    f.write_text(json.dumps({"events": [
        {"tStartMs": 1000, "dDurationMs": 900, "segs": [{"utf8": "hi"}, {"utf8": " there", "tOffsetMs": 400}]},
        {"tStartMs": 1500, "segs": [{"utf8": "\n"}]},
        {"tStartMs": 5000, "dDurationMs": 1000, "segs": [{"utf8": "two words"}]}]}))
    words = shorts.words_from_json3(f)
    assert [(w["text"], w["start"]) for w in words] == [("hi", 1), ("there", 1.4), ("two", 5), ("words", 5.5)]
    assert words[1]["end"] < 5  # clears during the silence


def test_picks_heated_window_and_opens_on_a_sentence():
    words = [{"start": s + i * 0.3, "end": s + i * 0.3 + 0.3, "text": w} for s in range(0, 600, 3)
             for i, w in enumerate(("you are a liar" if 300 <= s < 450 else "we are walking around").split())]
    levels = np.where((np.arange(600) >= 300) & (np.arange(600) < 450), 60.0, 30.0)
    found = shorts.find_moments(words, levels, None, 600, 150, 3)
    assert abs(found[0]["start"] - 300) < 1
    assert found[0]["text"].startswith("you are a liar")
    spans = sorted(f["window"] for f in found)
    assert all(b - a >= 150 for a, b in zip(spans, spans[1:]))


def test_captions_never_overlap():
    words = shorts.finish([(i * 0.3, f"w{i}") for i in range(20)])
    rows = [l.split(",") for l in shorts.make_ass(words, 0, 6).splitlines() if l.startswith("Dialogue")]
    assert len(rows) == 20
    assert all(a[2] <= b[1] for a, b in zip(rows, rows[1:]))
