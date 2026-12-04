# Task: V2A Multi-Track Audio Design for UI Latency Dashboard (`v2a_001_ui_demo`, Track A)

## Objective
You are given a **20.0-second silent UI motion demo video** at `/workspace/inputs/source_video.mp4`.
Your task is to programmatically analyze the video to locate every non-uniform visual UI interaction event (clicks, modal popups, latency counter jump, double-tap alerts, throughput panel switch, and completion badge), and produce a fully synchronized, broadcast-compliant multi-track soundtrack:

1. **Voice-Over (`stems/vo.wav`)**: Write a concise technical narration explaining the unified cache activation and 30% P95 latency reduction. Synthesize speech using the frozen local Qwen3-TTS tool (`/usr/local/bin/tts_cli`). Leave natural intro/outro and mid-clip breathing room so BGM ducking is clearly audible.
2. **UI Sound Effects (`stems/sfx.wav`)**: Write pure-code DSP synthesis (Track A — no external SFX files) placing crisp UI transients aligned within `±50 ms` of EVERY visual interaction event detected from `source_video.mp4`.
3. **Background Music (`stems/bgm.wav`)**: Synthesize a subtle modern electronic BGM bed in pure code and apply smooth **voice-over ducking (target 6–18 dB attenuation during active VO speech)** without harsh pumping.
4. **Master Mix (`final.mp4`)**: Sum the three stems cleanly, normalize to `-14.0 ± 2.0 LUFS` with `True Peak <= -1.0 dBTP` (zero clipping), and mux with the original video stream without altering video duration.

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
