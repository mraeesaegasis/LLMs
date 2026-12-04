# Audio Transcription Service

A FastAPI service that accepts an audio file, transcribes the speech with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), and returns the text with timestamps per segment.

## Project Structure

```
.
├── main.py
├── requirements.txt
├── sample_files/
├── .gitignore
└── README.md

```

## Prerequisites

- Python 3.10 or later (3.12 recommended)
- FFmpeg (both `ffmpeg` and `ffprobe` must be on your PATH)
- An internet connection on the first run, to download the Whisper `base` model

## Install FFmpeg

**Windows (PowerShell)**

```powershell
winget install ffmpeg
```

**Linux (Ubuntu / Debian)**

```bash
sudo apt update
sudo apt install ffmpeg
```

**Linux (Fedora)**

```bash
sudo dnf install ffmpeg-free
```

**macOS ([Homebrew](https://brew.sh))**

```bash
brew install ffmpeg
```

Restart your terminal or IDE, then verify:

```bash
ffmpeg -version
ffprobe -version
```

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

On Linux or macOS, use `python3` if `python` is not found.

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt`:

```text
fastapi
uvicorn
python-multipart
faster-whisper==1.2.1
av==18.1.0
pydub
audioop-lts; python_version >= "3.13"
```

## Run

```bash
uvicorn main:app --reload
```

Open the interactive docs at http://127.0.0.1:8000/docs, or use curl (`curl.exe` in PowerShell):

```bash
curl -X POST http://127.0.0.1:8000/transcribe/ -F "file=@sample.mp3"
```

---

## 1. Accepting an Audio File

`POST /transcribe/` takes a multipart upload in the `file` field. The extension is validated, the upload is saved to a temporary file, and empty files are rejected.

```python
@app.post("/transcribe/")
def transcribe_audio(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file type.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_audio:
        temp_path = temp_audio.name
        shutil.copyfileobj(file.file, temp_audio)
```

The snippets in this README are shortened. See `main.py` for the full code.

## 2. Transcribing Speech to Text

The Whisper model is loaded once at startup and reused for every request. The language is detected automatically.

```python
model = WhisperModel("base", device="cpu", compute_type="int8")

segments, info = model.transcribe(wav_path, beam_size=5, vad_filter=True)
```

## 3. Timestamps per Segment

Each segment includes start and end times in seconds and in `HH:MM:SS.mmm` format.

```python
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
```

Example response (illustrative values):

```json
{
  "filename": "sample.mp3",
  "detected_language": "en",
  "language_probability": 0.99,
  "duration": 6.4,
  "transcription": "Hello everyone. Welcome to the meeting.",
  "segments": [
    {"id": 1, "start": 0.0, "end": 2.1, "start_time": "00:00:00.000", "end_time": "00:00:02.100", "text": "Hello everyone."},
    {"id": 2, "start": 2.6, "end": 5.8, "start_time": "00:00:02.600", "end_time": "00:00:05.800", "text": "Welcome to the meeting."}
  ]
}
```

## 4. Handling Different Audio Formats

Supported extensions: `.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, `.aac`, `.wma`, `.opus`, `.webm`, `.mp4`, `.amr`

Every upload is converted to 16 kHz, mono, 16-bit WAV with pydub (which uses FFmpeg) to give the model a consistent input.

```python
audio = AudioSegment.from_file(source_path)
audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
audio.export(wav_path, format="wav").close()
```

faster-whisper can decode many of these formats itself. Pre-conversion does not guarantee that corrupt or protected files will decode.

## 5. Dealing with Long Audio Files

**Currently implemented**

- Whisper processes audio in 30-second windows, handled by faster-whisper.
- `vad_filter=True` skips long silent parts.
- The endpoint is a plain `def`, so FastAPI runs it in a thread pool without blocking the event loop.

**Current limitations**

- The request stays open until transcription finishes, so clients or proxies may time out.
- pydub loads the whole decoded file into memory (about 115 MB per hour at 16 kHz mono 16-bit, and more during conversion).
- There is no upload size or duration limit.

**Planned improvements (not yet implemented)**

- Background jobs that return a job ID, using Celery or RQ with Redis in production
- Direct FFmpeg conversion on disk:
  ```bash
  ffmpeg -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le output.wav
  ```
- Splitting very long recordings at silences and offsetting the timestamps
- Batched inference with `BatchedInferencePipeline`, or a GPU

---

## Error Responses

| Status | Reason |
|---|---|
| 400 | Unsupported extension or empty file |
| 422 | Missing `file` field, or audio that cannot be decoded or processed |

## Troubleshooting

| Error | Fix |
|---|---|
| `Not found on PATH: ffmpeg, ffprobe` | Install FFmpeg and restart the terminal or IDE |
| `unexpected keyword argument 'metadata_errors'` | `python -m pip install "av==18.1.0"` |
| `No module named 'audioop'` or `'pyaudioop'` | On Python 3.13+, `python -m pip install audioop-lts` |
