import os
import json
import tempfile
from pathlib import Path
import subprocess
import gradio as gr

from funasr import AutoModel

model = AutoModel(
    model="funasr/paraformer-zh",
    hub="hf",
    vad_model="funasr/fsmn-vad",
    vad_kwargs={"hub": "hf", "max_single_segment_time": 60000},
    punc_model="funasr/ct-punc",
    punc_kwargs={"hub": "hf"},
    device="cpu",
    disable_update=True,
)


def load_sample():
    return str(Path(__file__).with_name("chapters.mp4"))


def reset_selection():
    return "", None, None, gr.update(choices=[], value=[]), None, ""


def extract_audio(video_path):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        audio_path = tmp.name
    cmd = [
        "ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
        "-ar", "16000", "-ac", "1", "-y", audio_path
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        Path(audio_path).unlink(missing_ok=True)
        return None
    return audio_path


def transcribe_video(video_path, progress=gr.Progress()):
    if video_path is None:
        return "Please upload a video file.", None, None

    progress(0.1, desc="Extracting audio...")
    audio_path = extract_audio(video_path)

    if not audio_path:
        return "Failed to extract audio from video. Make sure it contains an audio track.", None, None

    progress(0.3, desc="Transcribing speech...")
    try:
        res = model.generate(
            input=audio_path,
            batch_size_s=300,
            pred_timestamp=True,
            sentence_timestamp=True,
        )
    except Exception as e:
        return f"Transcription error: {str(e)}", None, None
    finally:
        if os.path.exists(audio_path):
            os.unlink(audio_path)

    if not res or not res[0].get("sentence_info"):
        text = res[0].get("text", "") if res else ""
        return text, None, None

    progress(0.8, desc="Processing timestamps...")
    sentences = []
    for sent in res[0]["sentence_info"]:
        start_ms = sent["start"]
        end_ms = sent["end"]
        text = sent["text"]
        sentences.append({
            "start": start_ms / 1000.0,
            "end": end_ms / 1000.0,
            "text": text,
        })

    full_text = "\n".join(
        [f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text']}" for s in sentences]
    )

    progress(1.0, desc="Done!")
    return full_text, video_path, json.dumps(sentences, ensure_ascii=False)


def clip_current(video_path, sentences_json, selected_indices, source):
    # The user can change videos while a transcription job is still running.
    if source != video_path:
        return None, "Please transcribe the current video before clipping."
    return clip_video(video_path, sentences_json, selected_indices)


def clip_video(video_path, sentences_json, selected_indices):
    if not video_path or not sentences_json or not selected_indices:
        return None, "Please transcribe a video first, then select segments to clip."

    sentences = json.loads(sentences_json)

    indices = [int(str(i).split(":", 1)[0]) for i in selected_indices]
    if not indices:
        return None, "No segments selected."

    clips = []
    for idx in sorted(indices):
        if 0 <= idx < len(sentences):
            clips.append((sentences[idx]["start"], sentences[idx]["end"]))

    if not clips:
        return None, "Invalid selection."

    merged = [clips[0]]
    for start, end in clips[1:]:
        if start - merged[-1][1] < 0.5:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        output_path = tmp.name

    filter_parts = []
    for i, (start, end) in enumerate(merged):
        filter_parts.append(
            f"[0:v]trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS[v{i}];"
            f"[0:a]atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS[a{i}];"
        )

    concat_inputs = "".join(f"[v{i}][a{i}]" for i in range(len(merged)))
    filter_parts.append(f"{concat_inputs}concat=n={len(merged)}:v=1:a=1[outv][outa]")

    filter_complex = "".join(filter_parts)

    cmd = [
        "ffmpeg", "-i", video_path, "-filter_complex", filter_complex,
        "-map", "[outv]", "-map", "[outa]", "-y", output_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        Path(output_path).unlink(missing_ok=True)
        return None, f"FFmpeg error: {result.stderr[-500:]}"

    total_duration = sum(end - start for start, end in merged)
    return output_path, f"Clipped {len(merged)} segment(s), total {total_duration:.1f}s"


description_html = """
<div style="text-align: center; max-width: 850px; margin: 0 auto;">
    <h1 style="font-size: 2.2em; margin-bottom: 0.1em;">✂️ FunClip</h1>
    <p style="font-size: 1.3em; color: #444;">Chinese Video Clipping with FunASR</p>
    <p style="font-size: 1em; color: #666;">
        Load the Mandarin sample or upload a video. Select the lines you want to keep.
    </p>
    <p style="font-size: 0.9em; margin-top: 0.8em;">
        <a href="https://github.com/modelscope/FunClip" target="_blank">⭐ Star FunClip on GitHub</a> ·
        <a href="https://github.com/modelscope/FunASR" target="_blank">🛠️ FunASR</a> ·
        <a href="https://github.com/QwenAudio/Fun-ASR" target="_blank">🚀 Fun-ASR</a>
    </p>
</div>
"""

how_it_works = """
### How It Works
1. **Load the sample** or upload a Chinese-language video with an audio track.
2. **Transcribe** — Chinese Paraformer ASR adds sentence-level timestamps
3. **Select** the sentences you want to keep (by index)
4. **Clip** — FFmpeg cuts and concatenates the selected segments

For multilingual ASR and LLM-assisted smart clipping, install the full [FunClip](https://github.com/modelscope/FunClip) app locally.
"""


def build_selector(sentences_json):
    if not sentences_json:
        return gr.update(choices=[], value=[])
    sentences = json.loads(sentences_json)
    choices = [f"{i}: [{s['start']:.1f}s-{s['end']:.1f}s] {s['text']}" for i, s in enumerate(sentences)]
    return gr.update(choices=choices, value=[])


def build_demo():
    with gr.Blocks(theme=gr.themes.Soft(), title="FunClip - AI Video Clipping") as demo:
        gr.HTML(description_html)

        sentences_state = gr.State("")
        source_state = gr.State(None)

        with gr.Tab("1. Transcribe"):
            sample_btn = gr.Button("Load the 9-second sample")
            gr.Markdown(
                "Select **Transcribe Speech**, then open **2. Clip**. "
                "Check the first and last lines and select **Generate Clip**. "
                "You should see cards 01 and 03.\n\n"
                "Audio adapted from [FLEURS](https://huggingface.co/datasets/google/fleurs) "
                "by Google and the FLEURS authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · "
                "[Original recording and edits](https://huggingface.co/spaces/FunAudioLLM/FunClip/blob/main/README.md#sample-video)"
            )
            with gr.Row():
                video_input = gr.Video(label="Input video", interactive=True, height=320)
            transcribe_btn = gr.Button("🎙️ Transcribe Speech", variant="primary", size="lg")
            transcript_output = gr.Textbox(label="Transcription with Timestamps", lines=4, show_copy_button=True)

        with gr.Tab("2. Clip"):
            segment_selector = gr.CheckboxGroup(
                label="Select segments to clip",
                choices=[],
            )
            clip_btn = gr.Button("✂️ Generate Clip", variant="primary", size="lg")
            with gr.Row():
                clip_output = gr.Video(label="Output Clip")
                clip_info = gr.Textbox(label="Info", lines=2)

        sample_btn.click(load_sample, outputs=video_input, queue=False, api_name=False)
        video_input.change(
            reset_selection,
            outputs=[transcript_output, source_state, sentences_state, segment_selector, clip_output, clip_info],
            queue=False,
            api_name=False,
        )

        transcribe_btn.click(
            transcribe_video,
            inputs=[video_input],
            outputs=[transcript_output, source_state, sentences_state],
        ).then(
            build_selector,
            inputs=[sentences_state],
            outputs=[segment_selector],
        )

        clip_btn.click(
            clip_current,
            inputs=[video_input, sentences_state, segment_selector, source_state],
            api_name="clip_video",
            outputs=[clip_output, clip_info],
        )

        gr.Markdown(how_it_works)

    return demo


if __name__ == "__main__":
    build_demo().launch()
