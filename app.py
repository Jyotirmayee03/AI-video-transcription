"""
AI Video to Text Translation System
------------------------------------
Upload a video -> extract audio -> transcribe with Faster-Whisper ->
display transcript with timestamps -> export as TXT/SRT -> optional translation
-> optional WER evaluation against a reference transcript.

Run with:
    streamlit run app.py
"""

import os
import io
import time
import tempfile
import subprocess
import datetime

import streamlit as st

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Video to Text Translation System",
    page_icon="🎬",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Lazy / cached imports (heavy libraries only loaded when actually needed)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model(model_size: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def get_translator(target_lang_code: str):
    from deep_translator import GoogleTranslator
    return GoogleTranslator(source="auto", target=target_lang_code)


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
def extract_audio(video_path: str, audio_path: str) -> tuple[bool, str]:
    """Extract mono 16kHz WAV audio from a video file using ffmpeg."""
    ffmpeg_exe = "ffmpeg"
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass

    cmd = [
        ffmpeg_exe, "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        audio_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if result.returncode != 0:
            return False, result.stderr[-2000:]
        return True, ""
    except FileNotFoundError:
        return False, "ffmpeg not found. Please install ffmpeg or imageio-ffmpeg."
    except subprocess.TimeoutExpired:
        return False, "Audio extraction timed out."



def format_timestamp_srt(seconds: float) -> str:
    """Convert seconds -> SRT timestamp format HH:MM:SS,mmm"""
    td = datetime.timedelta(seconds=max(0, seconds))
    total_seconds = int(td.total_seconds())
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp_readable(seconds: float) -> str:
    """Convert seconds -> readable [HH:MM:SS] or [MM:SS]"""
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def generate_srt(segments: list) -> str:
    """Build an .srt subtitle file string from a list of segment dicts."""
    lines = []
    for i, seg in enumerate(segments, start=1):
        start = format_timestamp_srt(seg["start"])
        end = format_timestamp_srt(seg["end"])
        text = seg["text"].strip()
        lines.append(f"{i}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines)


def translate_segments(segments: list, target_lang_code: str) -> list:
    """Translate each segment's text using deep_translator. Returns new list."""
    translator = get_translator(target_lang_code)
    translated = []
    for seg in segments:
        try:
            translated_text = translator.translate(seg["text"])
        except Exception as e:
            translated_text = f"[translation error: {e}]"
        new_seg = dict(seg)
        new_seg["text"] = translated_text
        translated.append(new_seg)
    return translated


def compute_wer(reference: str, hypothesis: str):
    """Compute Word Error Rate and related metrics using jiwer."""
    import jiwer
    transform = jiwer.Compose([
        jiwer.ToLowerCase(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.RemovePunctuation(),
        jiwer.ReduceToListOfListOfWords(),
    ])
    measures = jiwer.compute_measures(
        reference, hypothesis,
        truth_transform=transform, hypothesis_transform=transform,
    )
    return measures


# Common language options for translation (ISO codes used by Google Translate)
LANGUAGES = {
    "English": "en", "Hindi": "hi", "Spanish": "es", "French": "fr",
    "German": "de", "Chinese (Simplified)": "zh-CN", "Japanese": "ja",
    "Korean": "ko", "Arabic": "ar", "Portuguese": "pt", "Russian": "ru",
    "Italian": "it", "Punjabi": "pa", "Bengali": "bn", "Urdu": "ur",
}

WHISPER_MODEL_SIZES = ["tiny", "base", "small", "medium", "large-v3"]

# ----------------------------------------------------------------------------
# Session state init
# ----------------------------------------------------------------------------
for key, default in {
    "segments": None,
    "full_text": None,
    "detected_language": None,
    "inference_time": None,
    "translated_segments": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ----------------------------------------------------------------------------
# Sidebar - configuration
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    model_size = st.selectbox(
        "Whisper model size",
        WHISPER_MODEL_SIZES,
        index=1,
        help="Larger models are more accurate but slower. 'base' is a good default for CPU.",
    )

    device = st.selectbox("Device", ["cpu", "cuda"], index=0)
    compute_type = st.selectbox(
        "Compute type",
        ["int8", "float16", "float32"],
        index=0,
        help="int8 is fastest on CPU. Use float16 if running on a GPU.",
    )

    st.divider()

    task = st.radio(
        "Task",
        ["Transcribe (original language)", "Translate to English (Whisper built-in)"],
        index=0,
    )
    whisper_task = "translate" if "Translate to English" in task else "transcribe"

    forced_language = st.text_input(
        "Force source language (optional, e.g. 'en', 'hi'). Leave blank for auto-detect.",
        value="",
    )

    st.divider()
    st.subheader("🌐 Extra translation (optional)")
    do_extra_translation = st.checkbox("Translate transcript to another language")
    target_lang_name = None
    if do_extra_translation:
        target_lang_name = st.selectbox("Target language", list(LANGUAGES.keys()))

    st.divider()
    st.subheader("📊 Evaluation (optional)")
    reference_file = st.file_uploader(
        "Upload reference transcript (.txt) to compute WER", type=["txt"]
    )

# ----------------------------------------------------------------------------
# Main UI
# ----------------------------------------------------------------------------
st.title("🎬 AI Video to Text Translation System")
st.caption(
    "Upload a video → extract audio → transcribe with Faster-Whisper → "
    "get transcript, subtitles, and translations."
)

uploaded_video = st.file_uploader(
    "Upload Video", type=["mp4", "mov", "mkv", "avi", "webm", "m4v"]
)

if uploaded_video is not None:
    st.video(uploaded_video)

    col1, col2 = st.columns([1, 3])
    with col1:
        run_button = st.button("🚀 Transcribe Video", type="primary", use_container_width=True)

    if run_button:
        with tempfile.TemporaryDirectory() as tmp_dir:
            video_path = os.path.join(tmp_dir, uploaded_video.name)
            with open(video_path, "wb") as f:
                f.write(uploaded_video.getbuffer())

            audio_path = os.path.join(tmp_dir, "audio.wav")

            with st.status("Processing video...", expanded=True) as status:
                st.write("🔊 Extracting audio with ffmpeg...")
                ok, err = extract_audio(video_path, audio_path)
                if not ok:
                    status.update(label="Audio extraction failed", state="error")
                    st.error(err)
                    st.stop()

                st.write(f"🧠 Loading Whisper model ({model_size}, {device}/{compute_type})...")
                model = load_model(model_size, device, compute_type)

                st.write("📝 Running speech-to-text inference...")
                start_time = time.time()
                lang_arg = forced_language.strip() or None
                segments_gen, info = model.transcribe(
                    audio_path,
                    language=lang_arg,
                    task=whisper_task,
                    word_timestamps=False,
                    vad_filter=True,
                )
                segments = [
                    {"start": seg.start, "end": seg.end, "text": seg.text.strip()}
                    for seg in segments_gen
                ]
                if not segments:
                    # Retry without VAD filter in case VAD filtered out audio
                    segments_gen, info = model.transcribe(
                        audio_path,
                        language=lang_arg,
                        task=whisper_task,
                        word_timestamps=False,
                        vad_filter=False,
                    )
                    segments = [
                        {"start": seg.start, "end": seg.end, "text": seg.text.strip()}
                        for seg in segments_gen
                    ]
                elapsed = time.time() - start_time

                st.session_state.segments = segments
                st.session_state.full_text = " ".join(s["text"] for s in segments).strip()
                st.session_state.detected_language = getattr(info, "language", lang_arg or "unknown")
                st.session_state.inference_time = elapsed
                st.session_state.translated_segments = None  # reset

                if do_extra_translation and target_lang_name:
                    st.write(f"🌐 Translating transcript to {target_lang_name}...")
                    st.session_state.translated_segments = translate_segments(
                        segments, LANGUAGES[target_lang_name]
                    )

                status.update(label="Done!", state="complete")

# ----------------------------------------------------------------------------
# Results display
# ----------------------------------------------------------------------------
if st.session_state.segments is not None:
    segments = st.session_state.segments
    full_text = st.session_state.full_text

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Detected Language", st.session_state.detected_language)
    m2.metric("Inference Time", f"{st.session_state.inference_time:.2f} s")
    m3.metric("Segments", len(segments))

    tabs = st.tabs(["📄 Transcript", "⏱ Timestamped Segments", "🌐 Translation", "📈 WER Evaluation"])

    # --- Transcript tab ---
    with tabs[0]:
        st.subheader("Full Transcript")
        st.text_area("Transcript", full_text, height=250, label_visibility="collapsed")
        st.download_button(
            "⬇️ Download Transcript (.txt)",
            data=full_text,
            file_name="transcript.txt",
            mime="text/plain",
        )

    # --- Timestamped segments tab ---
    with tabs[1]:
        st.subheader("Segments with Timestamps")
        for seg in segments:
            st.markdown(
                f"**[{format_timestamp_readable(seg['start'])} - "
                f"{format_timestamp_readable(seg['end'])}]**  {seg['text']}"
            )

        srt_content = generate_srt(segments)
        st.download_button(
            "⬇️ Download Subtitles (.srt)",
            data=srt_content,
            file_name="subtitles.srt",
            mime="text/plain",
        )

    # --- Translation tab ---
    with tabs[2]:
        st.subheader("Translation")
        if st.session_state.translated_segments:
            translated_text = " ".join(
                s["text"] for s in st.session_state.translated_segments
            ).strip()
            st.text_area("Translated transcript", translated_text, height=250)
            st.download_button(
                "⬇️ Download Translated Transcript (.txt)",
                data=translated_text,
                file_name="transcript_translated.txt",
                mime="text/plain",
            )
            translated_srt = generate_srt(st.session_state.translated_segments)
            st.download_button(
                "⬇️ Download Translated Subtitles (.srt)",
                data=translated_srt,
                file_name="subtitles_translated.srt",
                mime="text/plain",
            )
        else:
            st.info(
                "Enable 'Translate transcript to another language' in the sidebar "
                "before running transcription, or use the 'Translate to English' "
                "task option for Whisper's built-in translation."
            )

    # --- WER tab ---
    with tabs[3]:
        st.subheader("Word Error Rate (WER)")
        if reference_file is not None:
            reference_text = reference_file.read().decode("utf-8", errors="ignore")
            try:
                measures = compute_wer(reference_text, full_text)
                c1, c2, c3 = st.columns(3)
                c1.metric("WER", f"{measures['wer']*100:.2f}%")
                c2.metric("Accuracy", f"{(1 - measures['wer'])*100:.2f}%")
                c3.metric("Word Info Lost", f"{measures.get('wil', 0)*100:.2f}%")
                st.caption(
                    f"Substitutions: {measures['substitutions']}  |  "
                    f"Deletions: {measures['deletions']}  |  "
                    f"Insertions: {measures['insertions']}  |  "
                    f"Hits: {measures['hits']}"
                )
            except Exception as e:
                st.error(f"Could not compute WER: {e}")
        else:
            st.info("Upload a reference transcript (.txt) in the sidebar to compute WER.")

else:
    st.info("👆 Upload a video and click 'Transcribe Video' to get started.")

st.divider()
with st.expander("ℹ️ About this app / Bonus features roadmap"):
    st.markdown(
        """
- **Speaker Identification**: can be added with `pyannote.audio` speaker
  diarization (requires a free Hugging Face access token) and merged with
  Whisper's timestamped segments to label each line with a speaker.
- **Real-time Live Transcription**: Streamlit is request/response based, so
  true streaming needs `streamlit-webrtc` (or a websocket backend) feeding
  short audio chunks into Faster-Whisper continuously.
- **Multi-language Translation**: already supported above via
  `deep-translator` (Google Translate) for any target language, in addition
  to Whisper's built-in translate-to-English task.
        """
    )


