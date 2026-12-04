# Task: A2V Variable-Tempo Audio-Driven Kinetic Visualization (`a2v_001_speech_math`, Track A)

## Objective
You are given a **20.0-second variable-tempo rhythmic audio file** at `/workspace/inputs/source_audio.wav` containing non-uniform beat intervals, double-tap hits, and deliberate drop pauses.
Write a signal-processing and procedural video rendering pipeline to generate a tightly beat-synced 1280×720 animation:

1. **Audio Signal Analysis**: Analyze `/workspace/inputs/source_audio.wav` programmatically (`librosa`, `scipy`, etc.) to detect the exact non-uniform beat and drop timestamps — do NOT hardcode a constant BPM.
2. **Beat-Locked Visual Generation**: Programmatically render a crisp kinetic mathematics / Fourier geometry video (`Manim CE`, `Playwright + HTML/Canvas/HyperFrames`, `Motion Canvas`/`Revideo`, or `OpenCV/Pillow`) where every detected audio beat triggers a sharp, unmistakable visual cut, color transition, or geometric pulse within `±50 ms`.
3. **Stem Delivery**: Preserve the input audio normalized to `-14.0 ± 2.0 LUFS` (`True Peak <= -1.0 dBTP`) in `stems/bgm.wav` (with equal-length silent `stems/vo.wav` and `stems/sfx.wav` if no extra VO/SFX are added) and mux into `final.mp4`.

## Mandatory Delivery Contract (Strictly Enforced by L1 Gate)

You MUST write all final artifacts under `/workspace/output/` with the exact layout below:

```text
/workspace/output/
├── final.mp4              # Final muxed video (H.264 + AAC/PCM, 30 or 60fps, 720p/1080p)
├── stems/                 # Mandatory lossless stems (48 kHz, 16-bit/24-bit PCM WAV, aligned to t=0)
│   ├── vo.wav             # Clean voice-over track (equal-length silent WAV if task requires no VO)
│   ├── sfx.wav            # Clean sound effects / foley track
│   └── bgm.wav            # Clean background music track (post-ducking state prior to final sum)
└── src/                   # Full reproducible source code (including build.sh or main.py)
```

### Engineering & Anti-Cheat Requirements
1. **Loudness & Headroom**: Final `final.mp4` audio must meet EBU R128 `-14.0 ± 2.0 LUFS`, `True Peak <= -1.0 dBTP`, and `0%` clipped samples (`|x| >= 0.999`).
2. **Duration Lock**: `|video_duration - audio_duration| <= 100 ms`, and every stem WAV duration must match `final.mp4` within `100 ms`.
3. **Stem Reconstruction Consistency**: The linear sum `vo.wav + sfx.wav + bgm.wav` MUST reconstruct the `final.mp4` audio envelope (`r_env >= 0.90` after AAC priming compensation). Do NOT submit fake or unmixed stems.
4. **Offline Sandbox Rules**: Use `/usr/local/bin/tts_cli` (frozen local Qwen3-TTS) for speech synthesis. In Track A, all SFX and BGM must be synthesized purely via code (numpy/scipy DSP, MIDI + FluidSynth, Tone.js, etc.).
