---
title: FunClip
emoji: ✂️
colorFrom: red
colorTo: yellow
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
pinned: true
license: mit
short_description: "Chinese sentence-based video clipping with FunASR"
---

# FunClip

Keep the opening and closing lines of a Mandarin video without uploading a file of your own.

1. In **1. Transcribe**, select **Load the 9-second sample**, then **Transcribe Speech**.
2. In **2. Clip**, select **这并不是告别** and **也是新篇章的开始**. Leave the middle line unchecked.
3. Select **Generate Clip**. Play the result and check that card 01 cuts to 03. To keep only the middle line, select just **这是一个篇章的结束** and generate another clip.

To try another video, upload a short recording with Chinese speech and transcribe it again. The shared CPU runs FunASR 1.4.29 with Paraformer, voice activity detection and punctuation. FFmpeg cuts the selected time ranges in source order. Timestamps are estimates, so review the cut before sharing.

## Sample video

[Download the MP4](./chapters.mp4). The narration comes from [FLEURS](https://huggingface.co/datasets/google/fleurs) by Google and the FLEURS authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Mandarin Chinese, `cmn_hans_cn`, test split, row 1 of `0000.parquet` at revision `168de341b3db6859a9bac1c50a2ef5e3b47647e0`. The [original WAV](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/81a243e5750121b557b38aa12695d47154dfdae8/examples/audios/tasks/601158e75e991eeff3dface8.wav) is also used in the [Jev dialect example](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/main/examples/tasks/dialect).

We trimmed the recording, adjusted the pauses between phrases and added three bilingual title cards and a waveform. The sample video is available under CC BY 4.0.

## Run locally

Use [FunClip on GitHub](https://github.com/modelscope/FunClip) to clip by phrase or speaker, work with private video on your own machine, or export subtitles. See the [latest published release](https://github.com/modelscope/FunClip/releases/latest) for source archives and checksums.

[FunASR speech recognition](https://github.com/modelscope/FunASR) · [Fun-ASR](https://github.com/QwenAudio/Fun-ASR)
