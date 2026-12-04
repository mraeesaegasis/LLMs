import logging
import os
import shutil
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from faster_whisper import WhisperModel
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError

logger = logging.getLogger("uvicorn.error")
app = FastAPI(title="Audio Transcription Service")

ALLOWED_EXTENSIONS = {
    ".wav", ".mp3", ".m4a", ".ogg", ".flac",
    ".aac", ".wma", ".opus", ".webm", ".mp4", ".amr",
}
# pydub needs both programs; fail at startup with a clear message if missing.
missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
if missing:
    raise RuntimeError(
        f"Not found on PATH: {', '.join(missing)}. Install FFmpeg and restart the terminal or IDE."
    )

model = WhisperModel("base", device="cpu", compute_type="int8")


def format_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS.mmm."""
    total_ms = round(seconds * 1000)
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def convert_to_wav(source_path: str) -> str:
    """Convert any FFmpeg-readable file to 16 kHz, mono, 16-bit WAV."""
    audio = AudioSegment.from_file(source_path)
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)

    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        audio.export(wav_path, format="wav").close()
    except Exception:
        os.remove(wav_path)
        raise
    return wav_path


# A plain "def" lets FastAPI run this CPU-heavy work in a thread pool.
@app.post("/transcribe/")
def transcribe_audio(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",)

    temp_path = None
    wav_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_audio:
            temp_path = temp_audio.name
            shutil.copyfileobj(file.file, temp_audio)

        if os.path.getsize(temp_path) == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")

        try:
            wav_path = convert_to_wav(temp_path)
        except CouldntDecodeError:
            raise HTTPException(status_code=422, detail="Could not decode the audio file.")

        try:
            segments, info = model.transcribe(wav_path, beam_size=5, vad_filter=True)

            # "segments" is a generator: transcription happens while we iterate.
            results = [
                {
                    "id": index,
                    "start": round(segment.start, 3),
                    "end": round(segment.end, 3),
                    "start_time": format_timestamp(segment.start),
                    "end_time": format_timestamp(segment.end),
                    "text": segment.text.strip(),
                }
                for index, segment in enumerate(segments, start=1)
            ]
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=f"Could not process the audio: {exc}")

        return {
            "filename": file.filename,
            "detected_language": info.language,
            "language_probability": round(info.language_probability, 2),
            "duration": round(info.duration, 3),
            "transcription": " ".join(item["text"] for item in results),
            "segments": results,
        }
    finally:
        for path in (temp_path, wav_path):
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError as exc:
                    # On Windows a file still held open cannot be deleted.
                    # Log it rather than hiding the original error.
                    logger.warning("Could not delete %s: %s", path, exc)
