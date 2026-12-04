# Task: T2AV Audio-First Algorithm Micro-Lesson (`t2av_001_algo`, Track A)

## Objective
Generate a **20.0-second** tightly coupled audio-visual micro-lesson explaining **Bubble Sort** on `[7, 2, 5, 1, 6] -> [1, 2, 5, 6, 7]` using an **Audio-First / Unified Timeline** architecture:

### Required Synchronized Event Timeline (Visual State + Pure-Code SFX within ±50 ms)
- `2.00s` (`2000 ms`): **algo_step** — Initial unsorted array [7, 2, 5, 1, 6] highlights pivot pair (7, 2)
- `4.20s` (`4200 ms`): **algo_swap** — Swap 7 and 2 with crisp metallic swap click
- `7.10s` (`7100 ms`): **algo_swap** — Swap 7 and 5 during first pass
- `7.46s` (`7460 ms`): **algo_swap** — Rapid follow-up swap 7 and 1 (360ms double-tap)
- `11.20s` (`11200 ms`): **algo_swap** — Swap 5 and 1 after narrative pause
- `15.60s` (`15600 ms`): **algo_done** — Sorted array [1, 2, 5, 6, 7] locks green with completion chime

### Audio & Visual Requirements
1. **Voice-Over (`stems/vo.wav`)**: Use `/usr/local/bin/tts_cli` (frozen local Qwen3-TTS) to synthesize concise narration covering adjacent comparison, the rapid double-tap swap, and final ascending completion. Measure real TTS clip durations before finalizing layout/mixing.
2. **Algorithm SFX (`stems/sfx.wav`)**: Pure-code DSP synthesis producing crisp transient clicks/ticks aligned to EVERY milestone timestamp above, finishing with a warm completion chord at `15.60s`.
3. **Ducked BGM (`stems/bgm.wav`)**: Pure-code ambient synth bed smoothly ducked by **6–18 dB** whenever voice-over is active.
4. **Visuals (`final.mp4`)**: Programmatically render crisp 1280×720 30fps animated bars, numeric labels, and stage captions (`Manim CE`, `Playwright + HTML/Canvas/HyperFrames`, or `OpenCV/Pillow`) locked to the exact same timeline, then mix and normalize to `-14.0 ± 2.0 LUFS` (`True Peak <= -1.0 dBTP`).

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
