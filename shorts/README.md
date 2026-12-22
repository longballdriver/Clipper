# Shorts

Turns long videos into 2-4 minute vertical clips (1080x1920): the source on top, an immersive loop below,
and word-by-word captions on the seam. Needs FFmpeg, Python 3.10+ and
either Deno or Node 22+ (yt-dlp uses it for YouTube).

```
pip install -r requirements.txt
python shorts.py fetch "https://www.youtube.com/watch?v=..."
python shorts.py moments work/ID/video.mp4 --length 150
python shorts.py render work/ID/video.mp4 --start 12:30 --end 15:10 --hook "He said WHAT?"
```

- `moments` ranks sections by YouTube's "most replayed" graph, loudness and heated language. The ranking is a
  shortlist: read the printed transcripts, then choose the start and end yourself.
- Any local video works too; skip `fetch`. Without YouTube captions, Whisper transcribes it (downloads a model once).
- Clips are saved in `shorts/clips/` and downloads in `shorts/work/`. Git ignores both; use `-o` to save elsewhere.
- `--bottom gameplay.mp4` replaces the generated tunnel with your own footage. `--focus 0` keeps the left of the
  frame and `--focus 1` the right, for streamers with a corner camera.

`fetch` has to run on your own computer: YouTube refuses downloads from cloud servers.

Post only videos you have permission to reuse. Many creators run clipping programs that grant it.
