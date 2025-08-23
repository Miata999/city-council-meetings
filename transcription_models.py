"""
Transcription models for city council meeting pipeline.
Supports NVIDIA Parakeet and OpenAI Whisper with memory monitoring and chunking.
"""

import os
import time
import logging
import gc
from pathlib import Path
from typing import List, Dict, Optional, Union, Tuple
import json

import torch
import torchaudio
import numpy as np
import librosa
import soundfile as sf
from transformers import (
    AutoModelForSpeechSeq2Seq, 
    AutoProcessor, 
    AutoTokenizer,
    pipeline
)
import psutil
from dataclasses import dataclass

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TranscriptionSegment:
    """Represents a segment of transcribed audio with timing information."""
    start: float
    end: float
    text: str
    confidence: Optional[float] = None


@dataclass
class TranscriptionResult:
    """Complete transcription result with metadata."""
    segments: List[TranscriptionSegment]
    full_text: str
    model_name: str
    processing_time: float
    audio_duration: float
    memory_peak: float
    chunked: bool = False
    chunk_count: int = 1


class ResourceMonitor:
    """Monitor system resources during transcription."""
    
    def __init__(self, max_ram_gb: float = 12.0):
        self.max_ram_gb = max_ram_gb
        self.max_ram_bytes = max_ram_gb * 1024**3
        self.peak_memory = 0
        
    def get_memory_usage(self) -> float:
        """Get current memory usage in GB."""
        process = psutil.Process()
        memory_gb = process.memory_info().rss / 1024**3
        self.peak_memory = max(self.peak_memory, memory_gb)
        return memory_gb
    
    def should_chunk(self) -> bool:
        """Check if we should use chunking based on memory usage."""
        current_memory = self.get_memory_usage()
        return current_memory > self.max_ram_gb * 0.8  # 80% threshold
    
    def log_memory_status(self):
        """Log current memory status."""
        memory_gb = self.get_memory_usage()
        cpu_percent = psutil.cpu_percent()
        logger.info(f"Memory: {memory_gb:.2f}GB / {self.max_ram_gb}GB, CPU: {cpu_percent:.1f}%")


class AudioProcessor:
    """Handle audio loading and chunking for transcription."""
    
    @staticmethod
    def load_audio(file_path: str, sample_rate: int = 16000) -> Tuple[np.ndarray, int]:
        """Load audio file and resample to target rate."""
        audio, sr = librosa.load(file_path, sr=sample_rate, mono=True)
        return audio, sr
    
    @staticmethod
    def chunk_audio(audio: np.ndarray, sample_rate: int, chunk_duration: int = 300) -> List[np.ndarray]:
        """Split audio into chunks of specified duration (seconds)."""
        chunk_samples = chunk_duration * sample_rate
        chunks = []
        
        for i in range(0, len(audio), chunk_samples):
            chunk = audio[i:i + chunk_samples]
            if len(chunk) > sample_rate:  # Minimum 1 second
                chunks.append(chunk)
        
        logger.info(f"Split audio into {len(chunks)} chunks of ~{chunk_duration}s each")
        return chunks
    
    @staticmethod
    def save_audio_chunk(audio: np.ndarray, sample_rate: int, output_path: str):
        """Save audio chunk to file."""
        sf.write(output_path, audio, sample_rate)


class NVIDIAParakeetTranscriber:
    """NVIDIA Parakeet transcription model."""
    
    def __init__(self, model_name: str = "nvidia/parakeet-tdt-0.6b-v2"):
        self.model_name = model_name
        self.model = None
        self.processor = None
        self.device = "cpu"  # Force CPU as specified
        
    def load_model(self):
        """Load the Parakeet model and processor."""
        if self.model is not None:
            return
            
        logger.info(f"Loading NVIDIA Parakeet model: {self.model_name}")
        
        try:
            # Load model and processor
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
                use_safetensors=True,
                trust_remote_code=True
            )
            
            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            
            # Move to CPU
            self.model = self.model.to(self.device)
            
            logger.info("NVIDIA Parakeet model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading Parakeet model: {e}")
            raise
    
    def transcribe_chunk(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe a single audio chunk."""
        if self.model is None:
            self.load_model()
        
        try:
            # Prepare inputs
            inputs = self.processor(
                audio, 
                sampling_rate=sample_rate, 
                return_tensors="pt"
            ).to(self.device)
            
            # Generate transcription
            with torch.no_grad():
                generated_ids = self.model.generate(**inputs)
            
            # Decode the results
            transcription = self.processor.batch_decode(
                generated_ids, 
                skip_special_tokens=True
            )[0]
            
            return transcription.strip()
            
        except Exception as e:
            logger.error(f"Error transcribing chunk: {e}")
            return ""
    
    def transcribe(self, audio_path: str, monitor: ResourceMonitor) -> TranscriptionResult:
        """Transcribe audio file with automatic chunking if needed."""
        start_time = time.time()
        
        # Load audio
        audio, sample_rate = AudioProcessor.load_audio(audio_path)
        audio_duration = len(audio) / sample_rate
        
        # Check if we should chunk based on memory
        should_chunk = monitor.should_chunk() or audio_duration > 600  # 10 minutes
        
        if should_chunk:
            logger.info("Using chunked transcription for Parakeet")
            return self._transcribe_chunked(audio, sample_rate, audio_duration, start_time, monitor)
        else:
            logger.info("Using full transcription for Parakeet")
            return self._transcribe_full(audio, sample_rate, audio_duration, start_time, monitor)
    
    def _transcribe_full(self, audio: np.ndarray, sample_rate: int, audio_duration: float, 
                        start_time: float, monitor: ResourceMonitor) -> TranscriptionResult:
        """Transcribe full audio without chunking."""
        monitor.log_memory_status()
        
        text = self.transcribe_chunk(audio, sample_rate)
        
        processing_time = time.time() - start_time
        
        # Create single segment for full transcription
        segment = TranscriptionSegment(
            start=0.0,
            end=audio_duration,
            text=text
        )
        
        return TranscriptionResult(
            segments=[segment],
            full_text=text,
            model_name=self.model_name,
            processing_time=processing_time,
            audio_duration=audio_duration,
            memory_peak=monitor.peak_memory,
            chunked=False,
            chunk_count=1
        )
    
    def _transcribe_chunked(self, audio: np.ndarray, sample_rate: int, audio_duration: float,
                           start_time: float, monitor: ResourceMonitor) -> TranscriptionResult:
        """Transcribe audio using chunking."""
        chunk_duration = 300  # 5 minutes per chunk
        chunks = AudioProcessor.chunk_audio(audio, sample_rate, chunk_duration)
        
        segments = []
        full_text_parts = []
        
        for i, chunk in enumerate(chunks):
            monitor.log_memory_status()
            
            # Calculate timing for this chunk
            chunk_start = i * chunk_duration
            chunk_end = min(chunk_start + len(chunk) / sample_rate, audio_duration)
            
            logger.info(f"Transcribing chunk {i+1}/{len(chunks)} ({chunk_start:.1f}s - {chunk_end:.1f}s)")
            
            # Transcribe chunk
            chunk_text = self.transcribe_chunk(chunk, sample_rate)
            
            if chunk_text.strip():
                segment = TranscriptionSegment(
                    start=chunk_start,
                    end=chunk_end,
                    text=chunk_text
                )
                segments.append(segment)
                full_text_parts.append(chunk_text)
            
            # Force garbage collection between chunks
            gc.collect()
        
        full_text = " ".join(full_text_parts)
        processing_time = time.time() - start_time
        
        return TranscriptionResult(
            segments=segments,
            full_text=full_text,
            model_name=self.model_name,
            processing_time=processing_time,
            audio_duration=audio_duration,
            memory_peak=monitor.peak_memory,
            chunked=True,
            chunk_count=len(chunks)
        )


class WhisperTranscriber:
    """OpenAI Whisper transcription model."""
    
    def __init__(self, model_name: str = "openai/whisper-large-v3-turbo"):
        # Defer import to avoid circular when packaging
        from config import CONFIG, resolve_device, resolve_dtype

        # Load from env-driven config if available
        self.model_name = CONFIG.whisper.model_name or model_name
        self.pipe = None
        self.device = resolve_device(CONFIG.whisper.device_policy)
        self.dtype = resolve_dtype(CONFIG.whisper.dtype_policy, self.device)
        self.chunk_length_s = CONFIG.whisper.chunk_length_s
        self.stride_length_s = CONFIG.whisper.stride_length_s
        self.batch_size = CONFIG.whisper.batch_size
        self.num_threads = CONFIG.whisper.num_threads
        
    def load_model(self):
        """Load the Whisper model."""
        if self.pipe is not None:
            return
            
        logger.info(f"Loading OpenAI Whisper model: {self.model_name}")
        
        try:
            # Optionally tune thread count for CPU
            if (self.device == "cpu" or self.device == "mps") and self.num_threads:
                try:
                    torch.set_num_threads(max(1, int(self.num_threads)))
                    torch.set_num_interop_threads(max(1, int(self.num_threads)))
                except Exception:
                    pass

            self.pipe = pipeline(
                task="automatic-speech-recognition",
                model=self.model_name,
                torch_dtype=self.dtype,
                device=self.device,
                model_kwargs={"low_cpu_mem_usage": True, "use_safetensors": True}
            )
            
            logger.info("OpenAI Whisper model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading Whisper model: {e}")
            raise
    
    def transcribe(self, audio_path: str, monitor: ResourceMonitor) -> TranscriptionResult:
        """Transcribe audio file using Whisper."""
        if self.pipe is None:
            self.load_model()
        
        start_time = time.time()
        monitor.log_memory_status()
        
        # Load audio
        audio, sample_rate = AudioProcessor.load_audio(audio_path)
        audio_duration = len(audio) / sample_rate
        
        logger.info(f"Transcribing {audio_duration:.1f}s audio with Whisper on {self.device} ({str(self.dtype).split('.')[-1]})")
        
        try:
            # Whisper handles chunking internally
            # Pass the audio array instead of path
            result = self.pipe(
                audio,
                return_timestamps=True,
                chunk_length_s=self.chunk_length_s,
                stride_length_s=self.stride_length_s,
                batch_size=self.batch_size
            )
            
            # Process results
            segments = []
            if "chunks" in result:
                for chunk in result["chunks"]:
                    segment = TranscriptionSegment(
                        start=chunk["timestamp"][0] or 0,
                        end=chunk["timestamp"][1] or audio_duration,
                        text=chunk["text"]
                    )
                    segments.append(segment)
            else:
                # Single segment
                segment = TranscriptionSegment(
                    start=0.0,
                    end=audio_duration,
                    text=result["text"]
                )
                segments = [segment]
            
            full_text = result["text"]
            processing_time = time.time() - start_time
            
            return TranscriptionResult(
                segments=segments,
                full_text=full_text,
                model_name=self.model_name,
                processing_time=processing_time,
                audio_duration=audio_duration,
                memory_peak=monitor.peak_memory,
                chunked=len(segments) > 1,
                chunk_count=len(segments)
            )
            
        except Exception as e:
            logger.error(f"Error during Whisper transcription: {e}")
            raise


class TranscriptionPipeline:
    """Main transcription pipeline supporting multiple models."""
    
    def __init__(self, max_ram_gb: float = 12.0):
        self.monitor = ResourceMonitor(max_ram_gb)
        self.parakeet = NVIDIAParakeetTranscriber()
        self.whisper = WhisperTranscriber()
        
    def transcribe(self, audio_path: str, model: str = "whisper") -> TranscriptionResult:
        """
        Transcribe audio using specified model.
        
        Args:
            audio_path: Path to audio file
            model: "whisper" or "parakeet"
        """
        logger.info(f"Starting transcription with {model} model")
        logger.info(f"Audio file: {audio_path}")
        
        if not Path(audio_path).exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        if model.lower() == "parakeet":
            return self.parakeet.transcribe(audio_path, self.monitor)
        elif model.lower() == "whisper":
            return self.whisper.transcribe(audio_path, self.monitor)
        else:
            raise ValueError(f"Unknown model: {model}. Use 'whisper' or 'parakeet'")
    
    def compare_models(self, audio_path: str) -> Dict[str, TranscriptionResult]:
        """Compare both models on the same audio file."""
        logger.info("Comparing Parakeet and Whisper models")
        
        results = {}
        
        # Test Whisper first (usually faster)
        logger.info("Testing Whisper model...")
        gc.collect()  # Clean memory before test
        results["whisper"] = self.transcribe(audio_path, "whisper")
        
        # Clear memory between tests
        if hasattr(self.whisper, 'pipe') and self.whisper.pipe is not None:
            del self.whisper.pipe
            self.whisper.pipe = None
        gc.collect()
        
        # Test Parakeet
        logger.info("Testing Parakeet model...")
        results["parakeet"] = self.transcribe(audio_path, "parakeet")
        
        return results
    
    def save_results(self, results: Union[TranscriptionResult, Dict[str, TranscriptionResult]], 
                    output_dir: str):
        """Save transcription results to files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if isinstance(results, TranscriptionResult):
            # Single result
            self._save_single_result(results, output_dir)
        else:
            # Multiple results (comparison)
            for model_name, result in results.items():
                model_dir = output_dir / model_name
                model_dir.mkdir(exist_ok=True)
                self._save_single_result(result, model_dir)
    
    def _save_single_result(self, result: TranscriptionResult, output_dir: Path):
        """Save a single transcription result."""
        # Save full transcript
        transcript_path = output_dir / "transcript.txt"
        with open(transcript_path, 'w', encoding='utf-8') as f:
            f.write(result.full_text)
        
        # Save detailed results with timestamps
        detailed_path = output_dir / "detailed_transcript.json"
        detailed_data = {
            "model_name": result.model_name,
            "processing_time": result.processing_time,
            "audio_duration": result.audio_duration,
            "memory_peak_gb": result.memory_peak,
            "chunked": result.chunked,
            "chunk_count": result.chunk_count,
            "segments": [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "confidence": seg.confidence
                }
                for seg in result.segments
            ]
        }
        
        with open(detailed_path, 'w', encoding='utf-8') as f:
            json.dump(detailed_data, f, indent=2, ensure_ascii=False)
        
        # Save performance summary
        summary_path = output_dir / "performance_summary.txt"
        with open(summary_path, 'w') as f:
            f.write(f"Model: {result.model_name}\n")
            f.write(f"Audio Duration: {result.audio_duration:.1f}s\n")
            f.write(f"Processing Time: {result.processing_time:.1f}s\n")
            f.write(f"Speed Factor: {result.audio_duration / result.processing_time:.2f}x\n")
            f.write(f"Peak Memory: {result.memory_peak:.2f}GB\n")
            f.write(f"Chunked: {result.chunked}\n")
            f.write(f"Chunk Count: {result.chunk_count}\n")
            
        logger.info(f"Results saved to {output_dir}")


def main():
    """CLI interface for transcription testing."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test transcription models')
    parser.add_argument('--audio', required=True, help='Path to audio file')
    parser.add_argument('--model', choices=['whisper', 'parakeet', 'both'], 
                       default='both', help='Model to use')
    parser.add_argument('--output-dir', default='./transcription_results', 
                       help='Output directory')
    parser.add_argument('--max-ram', type=float, default=12.0, 
                       help='Maximum RAM usage in GB')
    
    args = parser.parse_args()
    
    pipeline = TranscriptionPipeline(max_ram_gb=args.max_ram)
    
    try:
        if args.model == 'both':
            results = pipeline.compare_models(args.audio)
        else:
            results = pipeline.transcribe(args.audio, args.model)
        
        pipeline.save_results(results, args.output_dir)
        
        print(f"Transcription completed. Results saved to: {args.output_dir}")
        
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
