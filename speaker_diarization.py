"""
Speaker diarization module for city council meeting transcription pipeline.
Uses pyannote/speaker-diarization-3.1 with memory monitoring and optimization.
"""

import os
import time
import logging
import gc
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import json
from dataclasses import dataclass

import torch
import torchaudio
import numpy as np
import pandas as pd
from pyannote.audio import Pipeline
from pyannote.core import Annotation, Segment
import psutil

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SpeakerSegment:
    """Represents a segment where a specific speaker is talking."""
    start: float
    end: float
    speaker: str
    confidence: Optional[float] = None


@dataclass
class DiarizationResult:
    """Complete speaker diarization result with metadata."""
    segments: List[SpeakerSegment]
    speakers: List[str]
    total_speech_time: float
    num_speaker_changes: int
    model_name: str
    processing_time: float
    audio_duration: float
    memory_peak: float


class SpeakerDiarizationPipeline:
    """Speaker diarization using pyannote.audio with memory optimization."""
    
    def __init__(self, model_name: str = "pyannote/speaker-diarization-3.1", 
                 max_ram_gb: float = 12.0, hf_token: Optional[str] = None):
        from config import CONFIG, resolve_device

        # Pull defaults from env-driven config
        self.model_name = CONFIG.diarization.model_name or model_name
        self.max_ram_gb = max_ram_gb
        self.max_ram_bytes = max_ram_gb * 1024**3
        self.peak_memory = 0
        self.pipeline = None
        self.device = resolve_device(CONFIG.diarization.device_policy)
        self.chunk_duration = CONFIG.diarization.chunk_duration_s
        self.overlap_duration = CONFIG.diarization.overlap_s
        
        # Get HF token from environment if not provided
        from dotenv import load_dotenv
        load_dotenv()  # Ensure .env is loaded
        from config import CONFIG as _CFG
        self.hf_token = hf_token or os.getenv("HF_TOKEN") or _CFG.system.hf_token
        if not self.hf_token:
            logger.warning("No HF_TOKEN found. You may need to accept license terms for pyannote models.")
        else:
            logger.info(f"Using HF token: {self.hf_token[:10]}...")
        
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
    
    def load_pipeline(self):
        """Load the pyannote diarization pipeline."""
        if self.pipeline is not None:
            return
        
        logger.info(f"Loading pyannote speaker diarization model: {self.model_name}")
        
        try:
            # Load the pipeline with authentication if token is available
            if self.hf_token:
                self.pipeline = Pipeline.from_pretrained(
                    self.model_name,
                    token=self.hf_token
                )
            else:
                self.pipeline = Pipeline.from_pretrained(self.model_name)
            
            # Move to resolved device (cpu|cuda|mps)
            if hasattr(self.pipeline, 'to'):
                try:
                    self.pipeline = self.pipeline.to(torch.device(self.device))
                except Exception:
                    self.pipeline = self.pipeline.to(torch.device("cpu"))
            
            logger.info("Pyannote diarization pipeline loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading pyannote pipeline: {e}")
            logger.error("Make sure you have accepted the license terms at:")
            logger.error("https://huggingface.co/pyannote/speaker-diarization-3.1")
            raise
    
    def diarize_audio(self, audio_path: str, num_speakers: Optional[int] = None,
                     min_speakers: int = 2, max_speakers: Optional[int] = None) -> DiarizationResult:
        """
        Perform speaker diarization on audio file.
        
        Args:
            audio_path: Path to audio file
            num_speakers: Fixed number of speakers (if known)
            min_speakers: Minimum number of speakers to detect
            max_speakers: Maximum number of speakers to detect
        """
        if self.pipeline is None:
            self.load_pipeline()
        
        start_time = time.time()
        self.log_memory_status()
        
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        logger.info(f"Starting speaker diarization on: {audio_path.name}")
        
        # Get audio duration for metrics
        audio_info = torchaudio.info(str(audio_path))
        audio_duration = audio_info.num_frames / audio_info.sample_rate
        
        logger.info(f"Audio duration: {audio_duration:.1f}s")
        
        try:
            # Check if we should use chunking
            if self.should_chunk() or audio_duration > 1800:  # 30 minutes
                logger.info("Using chunked diarization due to memory constraints or long audio")
                return self._diarize_chunked(audio_path, audio_duration, start_time,
                                           num_speakers, min_speakers, max_speakers)
            else:
                logger.info("Using full diarization")
                return self._diarize_full(audio_path, audio_duration, start_time,
                                        num_speakers, min_speakers, max_speakers)
                
        except Exception as e:
            logger.error(f"Error during diarization: {e}")
            raise
    
    def _diarize_full(self, audio_path: Path, audio_duration: float, start_time: float,
                     num_speakers: Optional[int], min_speakers: int, max_speakers: Optional[int]) -> DiarizationResult:
        """Perform full diarization without chunking."""
        
        # Set up diarization parameters
        params = {}
        if num_speakers is not None:
            params["num_speakers"] = num_speakers
        else:
            params["min_speakers"] = min_speakers
            if max_speakers is not None:
                params["max_speakers"] = max_speakers
        
        logger.info(f"Diarization parameters: {params}")
        
        # Run diarization
        self.log_memory_status()
        diarization = self.pipeline(str(audio_path), **params)
        
        # Process results
        return self._process_diarization_result(diarization, audio_duration, start_time)
    
    def _diarize_chunked(self, audio_path: Path, audio_duration: float, start_time: float,
                        num_speakers: Optional[int], min_speakers: int, max_speakers: Optional[int]) -> DiarizationResult:
        """Perform diarization with chunking for memory efficiency."""
        
        chunk_duration = self.chunk_duration  # from env/config
        overlap_duration = self.overlap_duration
        
        # Load audio for chunking
        waveform, sample_rate = torchaudio.load(str(audio_path))
        
        chunks = []
        chunk_results = []
        
        # Create chunks with overlap
        chunk_samples = int(chunk_duration * sample_rate)
        overlap_samples = int(overlap_duration * sample_rate)
        
        for i in range(0, waveform.size(1), chunk_samples - overlap_samples):
            chunk_start = i
            chunk_end = min(i + chunk_samples, waveform.size(1))
            
            if chunk_end - chunk_start < sample_rate:  # Skip chunks smaller than 1 second
                break
                
            chunk_start_time = chunk_start / sample_rate
            chunk_end_time = chunk_end / sample_rate
            
            chunks.append((chunk_start_time, chunk_end_time, chunk_start, chunk_end))
        
        logger.info(f"Processing {len(chunks)} chunks of ~{chunk_duration/60:.1f} minutes each")
        
        # Process each chunk
        for i, (chunk_start_time, chunk_end_time, chunk_start_sample, chunk_end_sample) in enumerate(chunks):
            self.log_memory_status()
            
            logger.info(f"Processing chunk {i+1}/{len(chunks)} ({chunk_start_time:.1f}s - {chunk_end_time:.1f}s)")
            
            # Extract chunk
            chunk_waveform = waveform[:, chunk_start_sample:chunk_end_sample]
            
            # Save temporary chunk file
            temp_chunk_path = audio_path.parent / f"temp_chunk_{i}.wav"
            try:
                torchaudio.save(str(temp_chunk_path), chunk_waveform, sample_rate)
                
                # Diarize chunk
                params = {}
                if num_speakers is not None:
                    params["num_speakers"] = min(num_speakers, 5)  # Limit for chunks
                else:
                    params["min_speakers"] = min_speakers
                    if max_speakers is not None:
                        params["max_speakers"] = min(max_speakers, 5)
                
                chunk_diarization = self.pipeline(str(temp_chunk_path), **params)
                
                # Adjust timestamps to global timeline
                adjusted_segments = []
                for segment, _, speaker in chunk_diarization.itertracks(yield_label=True):
                    adjusted_start = segment.start + chunk_start_time
                    adjusted_end = segment.end + chunk_start_time
                    adjusted_segments.append(SpeakerSegment(
                        start=adjusted_start,
                        end=adjusted_end,
                        speaker=f"SPEAKER_{speaker}",
                        confidence=None
                    ))
                
                chunk_results.extend(adjusted_segments)
                
            finally:
                # Clean up temporary file
                if temp_chunk_path.exists():
                    temp_chunk_path.unlink()
            
            # Force garbage collection between chunks
            gc.collect()
        
        # Merge and clean up overlapping segments
        merged_segments = self._merge_overlapping_segments(chunk_results)
        
        # Calculate metrics
        speakers = list(set(seg.speaker for seg in merged_segments))
        total_speech_time = sum(seg.end - seg.start for seg in merged_segments)
        num_speaker_changes = self._count_speaker_changes(merged_segments)
        processing_time = time.time() - start_time
        
        return DiarizationResult(
            segments=merged_segments,
            speakers=sorted(speakers),
            total_speech_time=total_speech_time,
            num_speaker_changes=num_speaker_changes,
            model_name=self.model_name,
            processing_time=processing_time,
            audio_duration=audio_duration,
            memory_peak=self.peak_memory
        )
    
    def _merge_overlapping_segments(self, segments: List[SpeakerSegment]) -> List[SpeakerSegment]:
        """Merge overlapping segments from chunked processing."""
        if not segments:
            return []
        
        # Sort by start time
        segments = sorted(segments, key=lambda x: x.start)
        
        merged = []
        current = segments[0]
        
        for next_seg in segments[1:]:
            # If segments overlap and have the same speaker, merge them
            if (current.speaker == next_seg.speaker and 
                next_seg.start <= current.end + 1.0):  # 1 second tolerance
                current = SpeakerSegment(
                    start=current.start,
                    end=max(current.end, next_seg.end),
                    speaker=current.speaker,
                    confidence=current.confidence
                )
            else:
                merged.append(current)
                current = next_seg
        
        merged.append(current)
        return merged
    
    def _process_diarization_result(self, diarization: Annotation, audio_duration: float, 
                                  start_time: float) -> DiarizationResult:
        """Process pyannote diarization result into our format."""
        
        segments = []
        for segment, _, speaker in diarization.itertracks(yield_label=True):
            segments.append(SpeakerSegment(
                start=segment.start,
                end=segment.end,
                speaker=f"SPEAKER_{speaker}",
                confidence=None
            ))
        
        # Calculate metrics
        speakers = list(set(seg.speaker for seg in segments))
        total_speech_time = sum(seg.end - seg.start for seg in segments)
        num_speaker_changes = self._count_speaker_changes(segments)
        processing_time = time.time() - start_time
        
        logger.info(f"Diarization completed: {len(speakers)} speakers, {len(segments)} segments")
        logger.info(f"Processing time: {processing_time:.1f}s, Speed factor: {audio_duration/processing_time:.2f}x")
        
        return DiarizationResult(
            segments=segments,
            speakers=sorted(speakers),
            total_speech_time=total_speech_time,
            num_speaker_changes=num_speaker_changes,
            model_name=self.model_name,
            processing_time=processing_time,
            audio_duration=audio_duration,
            memory_peak=self.peak_memory
        )
    
    def _count_speaker_changes(self, segments: List[SpeakerSegment]) -> int:
        """Count the number of speaker changes."""
        if len(segments) <= 1:
            return 0
        
        changes = 0
        current_speaker = segments[0].speaker
        
        for segment in segments[1:]:
            if segment.speaker != current_speaker:
                changes += 1
                current_speaker = segment.speaker
        
        return changes
    
    def save_diarization_result(self, result: DiarizationResult, output_dir: str):
        """Save diarization results to files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save segments in RTTM format (standard for diarization)
        rttm_path = output_dir / "diarization.rttm"
        with open(rttm_path, 'w') as f:
            for i, segment in enumerate(result.segments):
                # RTTM format: SPEAKER <filename> <channel> <start> <duration> <NA> <NA> <speaker> <NA> <NA>
                duration = segment.end - segment.start
                f.write(f"SPEAKER audio 1 {segment.start:.3f} {duration:.3f} <NA> <NA> {segment.speaker} <NA> <NA>\n")
        
        # Save detailed JSON format
        json_path = output_dir / "diarization_detailed.json"
        detailed_data = {
            "model_name": result.model_name,
            "processing_time": result.processing_time,
            "audio_duration": result.audio_duration,
            "memory_peak_gb": result.memory_peak,
            "speakers": result.speakers,
            "total_speech_time": result.total_speech_time,
            "num_speaker_changes": result.num_speaker_changes,
            "segments": [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "speaker": seg.speaker,
                    "confidence": seg.confidence
                }
                for seg in result.segments
            ]
        }
        
        with open(json_path, 'w') as f:
            json.dump(detailed_data, f, indent=2)
        
        # Save human-readable summary
        summary_path = output_dir / "diarization_summary.txt"
        with open(summary_path, 'w') as f:
            f.write(f"Speaker Diarization Results\n")
            f.write(f"==========================\n\n")
            f.write(f"Model: {result.model_name}\n")
            f.write(f"Audio Duration: {result.audio_duration:.1f}s\n")
            f.write(f"Processing Time: {result.processing_time:.1f}s\n")
            f.write(f"Speed Factor: {result.audio_duration / result.processing_time:.2f}x\n")
            f.write(f"Peak Memory: {result.memory_peak:.2f}GB\n\n")
            
            f.write(f"Speakers Detected: {len(result.speakers)}\n")
            f.write(f"Speaker Changes: {result.num_speaker_changes}\n")
            f.write(f"Total Speech Time: {result.total_speech_time:.1f}s\n")
            f.write(f"Speech Ratio: {result.total_speech_time / result.audio_duration:.2%}\n\n")
            
            f.write("Speaker Timeline:\n")
            f.write("----------------\n")
            for segment in result.segments:
                f.write(f"{segment.start:7.1f}s - {segment.end:7.1f}s: {segment.speaker}\n")
        
        logger.info(f"Diarization results saved to {output_dir}")


def main():
    """CLI interface for speaker diarization testing."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test speaker diarization')
    parser.add_argument('--audio', required=True, help='Path to audio file')
    parser.add_argument('--output-dir', default='./diarization_results', 
                       help='Output directory')
    parser.add_argument('--max-ram', type=float, default=12.0, 
                       help='Maximum RAM usage in GB')
    parser.add_argument('--num-speakers', type=int, help='Fixed number of speakers')
    parser.add_argument('--min-speakers', type=int, default=1, 
                       help='Minimum number of speakers')
    parser.add_argument('--max-speakers', type=int, default=10, 
                       help='Maximum number of speakers')
    parser.add_argument('--hf-token', help='Hugging Face token')
    
    args = parser.parse_args()
    
    pipeline = SpeakerDiarizationPipeline(
        max_ram_gb=args.max_ram,
        hf_token=args.hf_token
    )
    
    try:
        result = pipeline.diarize_audio(
            args.audio,
            num_speakers=args.num_speakers,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers
        )
        
        pipeline.save_diarization_result(result, args.output_dir)
        
        print(f"Speaker diarization completed. Results saved to: {args.output_dir}")
        print(f"Detected {len(result.speakers)} speakers in {len(result.segments)} segments")
        
    except Exception as e:
        logger.error(f"Diarization failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
