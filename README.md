# AI Video to Text Translation System

A Streamlit app that converts spoken language in videos into accurate text
transcripts, subtitles (.srt), and translations — built for accessibility
and documentation use cases (lectures, meetings, social media videos, etc.).

## Features

| Requirement | Status |
|---|---|
| Upload Video | ✅ |
| Extract Audio (ffmpeg) | ✅ |
| Speech-to-Text (Faster-Whisper) | ✅ |
| Display Transcript | ✅ |
| Export Transcript (.txt) | ✅ |
| Subtitle Generation (.srt) | ✅ |
| Timestamp Generation | ✅ |
| Translation to other languages | ✅ (deep-translator + Whisper's built-in translate task) |
| WER / Accuracy evaluation | ✅ (upload a reference .txt) |
| Inference time | ✅ (shown as a metric) |
| Speaker Identification | 🔲 Roadmap (see "Extending" below) |
| Real-time Live Transcription | 🔲 Roadmap (see "Extending" below) |

## How it works

1. **Upload** — user uploads a video file (mp4/mov/mkv/avi/webm/m4v).
2. **Extract audio** — `ffmpeg` pulls out a mono 16kHz WAV track.
3. **Transcribe** — [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)
   (a CTranslate2 reimplementation of OpenAI Whisper, ~4x faster on the same
   accuracy) runs speech recognition with VAD filtering and returns
   timestamped segments.
4. **Display** — transcript shown as plain text and as timestamped segments.
5. **Export** — download `.txt` transcript and `.srt` subtitles.
6. **Translate (optional)** — either use Whisper's built-in "translate to
   English" task, or translate the transcript into any of ~14 languages via
   Google Translate (`deep-translator`).
7. **Evaluate (optional)** — upload a ground-truth transcript to compute
   Word Error Rate (WER), accuracy, and error breakdown (substitutions /
   deletions / insertions) via `jiwer`.

## Local setup

```bash
# 1. Install ffmpeg (required for audio extraction)
#    macOS:   brew install ffmpeg
#    Ubuntu:  sudo apt-get install ffmpeg
#    Windows: choco install ffmpeg   (or download from ffmpeg.org)

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # venv\Scripts\activate on Windows

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Deployment (Streamlit Community Cloud)

1. Push this folder (`app.py`, `requirements.txt`, `packages.txt`) to a
   GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your repo,
   and set the main file to `app.py`.
3. `packages.txt` tells Streamlit Cloud to install `ffmpeg` via apt — this is
   required since the extraction step shells out to the `ffmpeg` binary.
4. Deploy. Note: on the free tier's CPU-only environment, stick to the
   `tiny` or `base` model sizes for reasonable speed on longer videos.

## Choosing a model size

| Model | Relative speed | Accuracy | Good for |
|---|---|---|---|
| `tiny` | Fastest | Lowest | Quick drafts, live demos |
| `base` | Fast | Good | Default recommendation on CPU |
| `small` | Moderate | Better | Short/medium clips, better accents |
| `medium` | Slow | High | When accuracy matters more than speed |
| `large-v3` | Slowest | Highest | GPU recommended, best accuracy |

## Datasets for testing / benchmarking

- **TED Talks** — clean studio audio, single speaker, good baseline.
- **Mozilla Common Voice** — crowd-sourced multilingual speech, useful for
  testing language coverage and noisy conditions.
- **YouTube videos** — real-world test of background noise, music, accents.
- **Custom recordings** — record your own short clips with a known
  ground-truth script to compute WER directly.

## Extending with bonus features

- **Speaker Identification**: integrate
  [`pyannote.audio`](https://github.com/pyannote/pyannote-audio) speaker
  diarization (needs a free Hugging Face token). Run diarization on the
  extracted audio, then align speaker turns with Whisper's timestamped
  segments (e.g., assign each segment the speaker whose turn overlaps it
  most) and prefix each transcript line with `Speaker 1:`, `Speaker 2:`, etc.
- **Real-time Live Transcription**: Streamlit's execution model is
  request/response, not a persistent stream, so true live transcription
  needs either
  [`streamlit-webrtc`](https://github.com/whitphx/streamlit-webrtc) to
  capture short microphone chunks and feed them to Faster-Whisper
  continuously, or a separate WebSocket backend (e.g., FastAPI) that the
  Streamlit UI polls/streams from.
- **More languages / dialects**: swap in a larger Whisper checkpoint, or
  fine-tune `Wav2Vec2` on domain-specific audio (e.g., call-center audio,
  regional accents) if Whisper's out-of-the-box accuracy isn't sufficient
  for a specific language.

## Notes

- Whisper's `task="translate"` only translates **into English**. For
  translating into other target languages, this app uses `deep-translator`
  (Google Translate) as a second step after transcription.
- `deep-translator` calls a public translation endpoint and requires
  internet access; for offline/air-gapped deployments, swap in a local
  MT model (e.g., `facebook/nllb-200` via `transformers`).
