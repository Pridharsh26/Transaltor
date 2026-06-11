import sys
import io
import warnings

# Force UTF-8 encoding for terminal output to support Tamil and other Unicode scripts
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Suppress system/HuggingFace warning messages
warnings.filterwarnings("ignore")

# Mapping of ISO 639-1 language codes to full names
LANG_MAP = {
    "ta": "Tamil",
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam"
}

from faster_whisper import WhisperModel


class SpeechToText:

    def __init__(self, model_size="medium"):
        print(f"Loading Whisper '{model_size}' model...", flush=True)
        # Detect GPU availability for faster processing (5-10x speedup)
        device = "cuda" if self._has_cuda() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        print(f"Device: {device.upper()} | Compute: {compute_type}", flush=True)
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type
        )
    
    @staticmethod
    def _has_cuda():
        """Check if CUDA/GPU is available"""
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False

    def transcribe_audio(self, audio_file, language="ta"):
        segments, info = self.model.transcribe(
            audio_file,
            beam_size=5,  # Reduced from 10 for faster processing
            language=language,
            vad_filter=False  # Disabled for speed (keeps all audio)
        )

        full_lang = LANG_MAP.get(info.language, info.language).capitalize()

        print(f"\n--- Metadata ---", flush=True)
        print(f"Detected Language: {full_lang} ({info.language})", flush=True)
        print(f"Language Probability: {info.language_probability:.2f}", flush=True)
        print(f"----------------\n", flush=True)


        full_text = ""
        for segment in segments:
            full_text += segment.text + " "

        return full_text.strip()


