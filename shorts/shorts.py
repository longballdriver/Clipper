"""Turn long videos into 2-4 minute vertical clips: source on top, immersive loop below, captions between.

  python shorts.py fetch URL                     download video, captions and "most replayed" data
  python shorts.py moments work/ID/video.mp4     rank candidate moments
  python shorts.py render work/ID/video.mp4 --start 12:30 --end 15:10    save the clip in clips/
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W, H, TOP_H, FPS = 1080, 1920, 810, 30  # the bottom is taller because TikTok's own UI covers part of it
MIN_LEN, MAX_LEN = 120, 240
RATE = 16000

# Words that tend to mark arguments and strong opinions. Only a hint: read the transcript before choosing.
HOT_WORDS = set("""wrong lie lies lying liar hate disgusting insane crazy ridiculous stupid idiot fraud scam
fake cancel cancelled canceled controversial drama beef exposed expose disagree argue argument unfair racist
sexist toxic banned ban lawsuit sued apologize apology blame fault embarrassing pathetic trash worst never
overrated unpopular opinion honestly literally shut bullshit fuck fucking shit hell delusional hypocrite
hypocritical disrespect disrespectful quit fired betrayed politics money millionaire""".split())


def run(cmd):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"{cmd[0]} failed:\n{p.stderr[-2000:]}")
    return p.stdout


def seconds(text):
    """'90', '1:30' or '1:02:03' -> seconds."""
    total = 0.0
    for part in str(text).split(":"):
        total = total * 60 + float(part)
    return total


def clock(t):
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02}:{t % 60:02}"


def duration(video):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video]))


# ---------- words ----------

def finish(raw):
    """[(start, text)] -> words whose end is the next word's start, capped so captions clear in silences."""
    raw = sorted(raw, key=lambda w: w[0])
    return [{"start": s, "end": min(raw[i + 1][0] if i + 1 < len(raw) else s + 0.6, s + 1.2), "text": t}
            for i, (s, t) in enumerate(raw)]


def words_from_json3(path):
    """Word timings from YouTube's json3 captions."""
    raw = []
    for event in json.loads(Path(path).read_text(encoding="utf-8")).get("events", []):
        base = event.get("tStartMs", 0)
        segs = [s for s in event.get("segs", []) if s.get("utf8", "").strip()]
        for i, seg in enumerate(segs):
            parts = seg["utf8"].split()
            start = base + seg.get("tOffsetMs", 0)
            # Hand-written captions hold a whole line in one segment, so spread its words over the line.
            stop = base + (segs[i + 1].get("tOffsetMs", 0) if i + 1 < len(segs) else event.get("dDurationMs", 0))
            step = max(stop - start, 0) / len(parts)
            raw += [((start + k * step) / 1000, p) for k, p in enumerate(parts)]
    return finish(raw)


def get_words(video, model="small"):
    """Cached words, else YouTube captions, else Whisper."""
    cache = video.with_suffix(".words.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    captions = sorted(video.parent.glob(video.stem + "*.json3"))
    if captions:
        words = words_from_json3(captions[0])
    else:
        from faster_whisper import WhisperModel
        segments, _ = WhisperModel(model, compute_type="int8").transcribe(str(video), word_timestamps=True, vad_filter=True)
        words = [{"start": w.start, "end": w.end, "text": w.word.strip()} for s in segments for w in s.words]
    cache.write_text(json.dumps(words), encoding="utf-8")
    return words


# ---------- finding moments ----------

def loudness(video):
    """RMS level in dB for each second, read as a stream so multi-hour videos fit in memory."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(RATE),
                          "-f", "s16le", "-"], stdout=subprocess.PIPE)
    levels = []
    while chunk := p.stdout.read(RATE * 2):
        x = np.frombuffer(chunk[:len(chunk) // 2 * 2], np.int16).astype(np.float32)
        levels.append(20 * np.log10(np.sqrt(np.mean(x * x)) + 1))
    p.wait()
    return np.array(levels)


def zscore(x):
    return (x - x.mean()) / x.std() if x.std() > 1e-6 else np.zeros_like(x)


def find_moments(words, levels, heatmap, total, length=150, count=5):
    """Rank non-overlapping windows by replays, loudness and heated language."""
    n = int(np.ceil(total))
    loud = np.zeros(n)
    loud[:min(n, len(levels))] = levels[:n]
    hot = np.zeros(n)
    for w in words:
        if w["text"].lower().strip(".,!?\"'") in HOT_WORDS and w["start"] < n:
            hot[int(w["start"])] += 1
    heat = np.zeros(n)
    for h in heatmap or []:
        heat[int(h["start_time"]):int(np.ceil(h["end_time"]))] = h["value"]
    hot = np.convolve(hot, np.ones(15) / 15, "same") if n >= 15 else hot
    score = 2 * zscore(heat) + zscore(loud) + 1.5 * zscore(hot)
    length = min(length, n)
    means = np.convolve(score, np.ones(length) / length, "valid")

    found = []
    for start in np.argsort(-means):
        if len(found) == count:
            break
        if all(abs(start - f["window"]) >= length for f in found):
            # Open on the nearest word after a pause so the clip doesn't start mid-sentence.
            openings = [w["start"] for i, w in enumerate(words)
                        if i == 0 or w["start"] - words[i - 1]["start"] > 0.5]
            nearest = min(openings, key=lambda t: abs(t - start), default=float(start))
            begin = max(nearest - 0.15, 0) if abs(nearest - start) <= 10 else float(start)
            end = min(begin + length, total)
            found.append({"window": int(start), "start": round(begin, 2), "end": round(end, 2),
                          "score": round(float(means[start]), 3),
                          "text": " ".join(w["text"] for w in words if begin <= w["start"] < end)})
    return found


# ---------- captions ----------

def ass_time(t):
    cs = round(max(t, 0) * 100)
    return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def ass_text(text):
    return text.replace("\\", "").replace("{", "(").replace("}", ")").upper()


def make_ass(words, start, end, hook=None):
    """Captions of up to three words, with the word being spoken in yellow."""
    out = [f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV
Style: Cap,Inter,84,&H00FFFFFF,&H00000000,&H80000000,-1,1,7,2,5,60,60,0
Style: Hook,Inter,56,&H00000000,&H00FFFFFF,&H00FFFFFF,-1,3,18,0,8,90,90,170

[Events]
Format: Layer, Start, End, Style, Text"""]
    if hook:
        out.append(f"Dialogue: 1,{ass_time(0)},{ass_time(5)},Hook,{ass_text(hook)}")
    groups = []
    for w in (w for w in words if start <= w["start"] < end):
        group = groups[-1] if groups else None
        if (group and len(group) < 3 and w["start"] - group[-1]["start"] < 1.2
                and group[-1]["text"][-1] not in ".?!" and sum(len(g["text"]) + 1 for g in group + [w]) <= 20):
            group.append(w)
        else:
            groups.append([w])
    for g, group in enumerate(groups):
        for i, w in enumerate(group):
            stop = group[i + 1]["start"] if i + 1 < len(group) else w["end"]
            if i + 1 == len(group) and g + 1 < len(groups):
                stop = min(stop, groups[g + 1][0]["start"])
            text = " ".join(("{\\c&H00E5FF&}%s{\\c&HFFFFFF&}" if k == i else "%s") % ass_text(v["text"])
                            for k, v in enumerate(group))
            out.append(f"Dialogue: 0,{ass_time(w['start'] - start)},{ass_time(min(stop, end) - start)},Cap,"
                       f"{{\\pos({W // 2},{TOP_H})}}{text}")
    return "\n".join(out) + "\n"


# ---------- video ----------

def make_loop(path, secs=20):
    """Draw a seamless neon tunnel fly-through, so the bottom half needs nobody else's footage."""
    w, h, rings, sides = W // 2, (H - TOP_H) // 2, 48, 14
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(7)
    palette = np.array([[255, 40, 150], [30, 210, 255], [140, 70, 255], [255, 170, 40]], np.float32)
    tiles = palette[rng.integers(0, 4, (rings, sides))]
    lit = rng.random((rings, sides)) ** 3
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(FPS), "-i", "-", "-vf", f"scale={W}:{H - TOP_H}:flags=bicubic", "-c:v", "libx264",
                          "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    frames = secs * FPS
    for f in range(frames):
        t = 2 * np.pi * f / frames  # everything below repeats after one turn
        dx = x - w * (0.5 + 0.16 * np.sin(2 * t))
        dy = y - h * (0.5 + 0.12 * np.sin(3 * t))
        r = np.hypot(dx, dy) + 1
        depth = 0.9 * w / r
        z = depth * 1.6 + rings * 2 * f / frames
        a = ((np.arctan2(dy, dx) + 0.12 * depth * np.sin(t)) / (2 * np.pi) + f / frames) * sides
        zi, ai = np.floor(z).astype(int) % rings, np.floor(a).astype(int) % sides
        edge = np.minimum(np.minimum(z % 1, 1 - z % 1), np.minimum(a % 1, 1 - a % 1))
        glow = np.exp(-edge * 16) * 1.1 + lit[zi, ai] * 0.75 + 0.07
        fog = np.exp(-depth * 0.16)
        img = tiles[zi, ai] * (glow * fog)[..., None] + (255 * np.exp(-r / 22))[..., None]
        p.stdin.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit("ffmpeg failed while drawing the background loop")


def render(video, start, end, out, words, bottom=None, hook=None, focus=0.5):
    if not MIN_LEN <= end - start <= MAX_LEN:
        sys.exit(f"Clip is {end - start:.0f}s; it must be {MIN_LEN}-{MAX_LEN}s.")
    if end > duration(video) + 0.5:
        sys.exit("Clip ends after the video does.")
    if bottom is None:
        bottom = HERE / "work" / "tunnel.mp4"
        if not bottom.exists():
            bottom.parent.mkdir(exist_ok=True)
            make_loop(bottom)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        ass = Path(tmp) / "captions.ass"
        ass.write_text(make_ass(words, start, end, hook), encoding="utf-8")
        cover = "scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}:(iw-ow)*{x}:(ih-oh)/2,setsar=1,fps={f}"
        graph = (f"[0:v]{cover.format(w=W, h=TOP_H, x=focus, f=FPS)}[a];"
                 f"[1:v]{cover.format(w=W, h=H - TOP_H, x=0.5, f=FPS)}[b];"
                 f"[a][b]vstack=shortest=1,subtitles={ass}[v]")
        run(["ffmpeg", "-v", "error", "-y", "-ss", start, "-t", end - start, "-i", video, "-stream_loop", "-1",
             "-i", bottom, "-filter_complex", graph, "-map", "[v]", "-map", "0:a?", "-t", end - start,
             "-af", "loudnorm=I=-14:TP=-1.5", "-ar", "48000", "-c:v", "libx264", "-crf", "22", "-preset", "veryfast",
             "-maxrate", "8M", "-bufsize", "16M",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out])


# ---------- commands ----------

def fetch(url):
    out = run([sys.executable, "-m", "yt_dlp", "--no-playlist", "--js-runtimes", "node", "-f", "bv*[height<=1080]+ba/b[height<=1080]",
               "--merge-output-format", "mp4", "--write-info-json", "--write-subs", "--write-auto-subs",
               "--sub-langs", "en,en-orig", "--sub-format", "json3", "--no-simulate", "--print", "after_move:filepath",
               "-o", HERE / "work" / "%(id)s" / "video.%(ext)s", "--", url])
    print(out.strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").add_argument("url")
    m = sub.add_parser("moments")
    m.add_argument("--length", type=int, default=150)
    m.add_argument("--count", type=int, default=5)
    r = sub.add_parser("render")
    r.add_argument("--start", type=seconds, required=True)
    r.add_argument("--end", type=seconds, required=True)
    r.add_argument("-o", "--out", type=Path, help="default: clips/ in this folder, named after the video and start time")
    r.add_argument("--bottom", type=Path, help="your own gameplay/background video (default: generated tunnel)")
    r.add_argument("--hook", help="title shown for the first five seconds")
    r.add_argument("--focus", type=float, default=0.5, help="which part of a wide video to keep: 0 left, 1 right")
    for p in (m, r):
        p.add_argument("video", type=Path)
        p.add_argument("--whisper", default="small", help="Whisper model used when there are no captions")
    a = ap.parse_args()
    if a.cmd == "fetch":
        return fetch(a.url)
    words = get_words(a.video, a.whisper)
    if a.cmd == "render":
        if a.out is None:
            name = a.video.resolve().parent.name if a.video.stem == "video" else a.video.stem
            a.out = HERE / "clips" / f"{name}_{clock(a.start).replace(':', '-')}.mp4"
        render(a.video, a.start, a.end, a.out, words, a.bottom, a.hook, a.focus)
        return print(a.out)
    if not MIN_LEN <= a.length <= MAX_LEN:
        ap.error(f"--length must be {MIN_LEN}-{MAX_LEN}")
    info = a.video.with_suffix(".info.json")
    heatmap = json.loads(info.read_text(encoding="utf-8")).get("heatmap") if info.exists() else None
    found = find_moments(words, loudness(a.video), heatmap, duration(a.video), a.length, a.count)
    for f in found:
        print(f"\n{clock(f['start'])} - {clock(f['end'])}  score {f['score']}\n{f['text']}")
    a.video.with_suffix(".moments.json").write_text(json.dumps(found, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
