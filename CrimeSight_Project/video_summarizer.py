import os
import subprocess
import tempfile

def extract_audio(video_path, out_path):
    # Requires ffmpeg in PATH
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        out_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_path

def simple_extractive_summary(text, max_sentences=3):
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return " ".join(sentences[:max_sentences]).strip()

def transcribe_and_summarize(video_path, whisper_model="small"):
    """
    Returns: {"transcript": str, "summary": str}
    """
    # 1) extract audio
    with tempfile.TemporaryDirectory() as tmp:
        audio_path = os.path.join(tmp, "audio.wav")
        extract_audio(video_path, audio_path)

        # 2) transcribe with whisper (local)
        transcript = ""
        try:
            import whisper
            model = whisper.load_model(whisper_model)
            result = model.transcribe(audio_path)
            transcript = result.get("text", "").strip()
        except Exception as e:
            transcript = ""
            print("Whisper transcription failed:", e)

        if not transcript:
            return {"transcript": "", "summary": "Transcription failed or empty."}

        # 3) summarize using transformers if available
        summary = ""
        try:
            from transformers import pipeline
            summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
            # transformers summarizer may require chunking for long transcripts
            max_chunk = 800
            chunks = [transcript[i:i+max_chunk] for i in range(0, len(transcript), max_chunk)]
            summaries = []
            for c in chunks:
                out = summarizer(c, max_length=150, min_length=40, do_sample=False)
                summaries.append(out[0]["summary_text"].strip())
            summary = " ".join(summaries)
        except Exception:
            # fallback: simple extractive
            summary = simple_extractive_summary(transcript, max_sentences=3)

        return {"transcript": transcript, "summary": summary}

