"""
Centralized configuration loaded from environment variables (.env supported).
Optimizes defaults for cross-platform performance (CPU/GPU/MPS) and exposes
knobs for Whisper transcription and pyannote diarization.
"""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

# Load .env from project root (this file's directory)
load_dotenv(dotenv_path=Path(__file__).with_name('.env'))


def _parse_int(value: Optional[str]) -> Optional[int]:
    try:
        return int(value) if value not in (None, "", "none", "None") else None
    except Exception:
        return None


def _parse_float(value: Optional[str]) -> Optional[float]:
    try:
        return float(value) if value not in (None, "", "none", "None") else None
    except Exception:
        return None


@dataclass
class WhisperConfig:
    model_name: str = os.getenv("WHISPER_MODEL", "openai/whisper-large-v3-turbo")
    device_policy: str = os.getenv("WHISPER_DEVICE", "auto")  # auto|cpu|cuda|mps
    dtype_policy: str = os.getenv("WHISPER_DTYPE", "auto")     # auto|float16|bfloat16|float32
    chunk_length_s: int = int(os.getenv("WHISPER_CHUNK_LENGTH_S", "30"))
    stride_length_s: int = int(os.getenv("WHISPER_STRIDE_LENGTH_S", "5"))
    batch_size: int = int(os.getenv("WHISPER_BATCH_SIZE", "1"))
    num_threads: Optional[int] = _parse_int(os.getenv("WHISPER_NUM_THREADS"))


@dataclass
class DiarizationConfig:
    model_name: str = os.getenv("DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")
    device_policy: str = os.getenv("DIARIZATION_DEVICE", "auto")  # auto|cpu|cuda|mps
    min_speakers: int = int(os.getenv("DIARIZATION_MIN_SPEAKERS", "2"))
    max_speakers: Optional[int] = _parse_int(os.getenv("DIARIZATION_MAX_SPEAKERS"))  # None -> uncapped
    chunk_duration_s: int = int(os.getenv("DIARIZATION_CHUNK_DURATION_S", "900"))
    overlap_s: int = int(os.getenv("DIARIZATION_OVERLAP_S", "30"))


@dataclass
class SystemConfig:
    max_ram_gb: float = float(os.getenv("MAX_RAM_GB", "12"))
    hf_token: Optional[str] = os.getenv("HF_TOKEN")


@dataclass
class SweepConfig:
    test_data_dir: Path = Path(os.getenv("TEST_DATA_DIR", "./test_data"))
    output_dir: Path = Path(os.getenv("SWEEP_OUTPUT_DIR", "./diarization_sweep_results"))
    max_files: int = int(os.getenv("SWEEP_MAX_FILES", "10"))
    audio_glob: str = os.getenv("SWEEP_AUDIO_GLOB", "**/*.{wav,flac,mp3,m4a,ogg}")
    max_combinations: int = int(os.getenv("SWEEP_MAX_COMBINATIONS", "50"))
    clustering_thresholds: str = os.getenv("SWEEP_CLUSTERING_THRESHOLDS", "0.5,0.6,0.65,0.7,0.75,0.8,0.85")
    min_speakers_range: str = os.getenv("SWEEP_MIN_SPEAKERS", "2,3")
    max_speakers_range: str = os.getenv("SWEEP_MAX_SPEAKERS", "6,8,10")


@dataclass
class Config:
    whisper: WhisperConfig = None
    diarization: DiarizationConfig = None
    system: SystemConfig = None
    sweep: SweepConfig = None

    def __post_init__(self):
        if self.whisper is None:
            self.whisper = WhisperConfig()
        if self.diarization is None:
            self.diarization = DiarizationConfig()
        if self.system is None:
            self.system = SystemConfig()
        if self.sweep is None:
            self.sweep = SweepConfig()


CONFIG = Config()


def resolve_device(policy: str) -> str:
    """Resolve device string from policy: auto|cpu|cuda|mps.
    Returns values suitable for Hugging Face pipelines and torch .to().
    """
    import torch

    policy = (policy or "auto").lower()
    if policy == "cpu":
        return "cpu"
    if policy == "cuda":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if policy == "mps":
        return "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"

    # auto
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(policy: str, device: str):
    """Resolve torch dtype from policy and device."""
    import torch

    policy = (policy or "auto").lower()
    if policy == "float16":
        return torch.float16
    if policy == "bfloat16":
        return torch.bfloat16
    if policy == "float32":
        return torch.float32

    # auto
    if device.startswith("cuda"):
        return torch.float16
    # mps prefers float32 currently
    if device == "mps":
        return torch.float32
    # cpu: prefer bfloat16 if available, else float32
    try:
        if torch.cuda.is_available():
            return torch.float16
    except Exception:
        pass
    return torch.bfloat16 if hasattr(torch, "bfloat16") else torch.float32


