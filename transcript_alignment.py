"""
Transcript alignment module for combining transcription and speaker diarization.
Similar approach to pyannote-whisper but adapted for our pipeline.
"""

import logging
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
import json
from dataclasses import dataclass, asdict
import re

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from transcription_models import TranscriptionResult, TranscriptionSegment
from speaker_diarization import DiarizationResult, SpeakerSegment

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class AlignedSegment:
    """Represents an aligned segment with both speaker and transcription information."""
    start: float
    end: float
    text: str
    speaker: str
    confidence: Optional[float] = None
    transcription_confidence: Optional[float] = None
    alignment_quality: Optional[float] = None


@dataclass
class AlignmentResult:
    """Complete alignment result combining transcription and diarization."""
    segments: List[AlignedSegment]
    speakers: List[str]
    total_aligned_time: float
    alignment_accuracy: float
    unaligned_transcription_time: float
    unaligned_diarization_time: float
    processing_time: float
    alignment_method: str


class TranscriptAligner:
    """Aligns transcription results with speaker diarization."""
    
    def __init__(self, method: str = "overlap_weighted"):
        """
        Initialize the aligner.
        
        Args:
            method: Alignment method ("overlap_weighted", "temporal_proximity", "hybrid")
        """
        self.method = method
        
    def align(self, transcription: TranscriptionResult, 
              diarization: DiarizationResult) -> AlignmentResult:
        """
        Align transcription segments with speaker diarization segments.
        
        Args:
            transcription: Transcription result with timestamped text
            diarization: Speaker diarization result with speaker segments
            
        Returns:
            AlignmentResult with aligned segments
        """
        start_time = time.time()
        
        logger.info(f"Starting alignment using {self.method} method")
        logger.info(f"Transcription: {len(transcription.segments)} segments")
        logger.info(f"Diarization: {len(diarization.segments)} segments")
        
        if self.method == "overlap_weighted":
            aligned_segments = self._align_overlap_weighted(
                transcription.segments, diarization.segments
            )
        elif self.method == "temporal_proximity":
            aligned_segments = self._align_temporal_proximity(
                transcription.segments, diarization.segments
            )
        elif self.method == "hybrid":
            aligned_segments = self._align_hybrid(
                transcription.segments, diarization.segments
            )
        else:
            raise ValueError(f"Unknown alignment method: {self.method}")
        
        # Calculate alignment metrics
        processing_time = time.time() - start_time
        metrics = self._calculate_alignment_metrics(
            aligned_segments, transcription.segments, diarization.segments
        )
        
        speakers = sorted(list(set(seg.speaker for seg in aligned_segments)))
        
        logger.info(f"Alignment completed in {processing_time:.2f}s")
        logger.info(f"Created {len(aligned_segments)} aligned segments")
        logger.info(f"Alignment accuracy: {metrics['accuracy']:.2%}")
        
        return AlignmentResult(
            segments=aligned_segments,
            speakers=speakers,
            total_aligned_time=metrics['total_aligned_time'],
            alignment_accuracy=metrics['accuracy'],
            unaligned_transcription_time=metrics['unaligned_transcription_time'],
            unaligned_diarization_time=metrics['unaligned_diarization_time'],
            processing_time=processing_time,
            alignment_method=self.method
        )
    
    def _align_overlap_weighted(self, transcription_segments: List[TranscriptionSegment],
                               diarization_segments: List[SpeakerSegment]) -> List[AlignedSegment]:
        """
        Align based on temporal overlap between segments.
        Each transcription segment is assigned to the speaker with maximum overlap.
        """
        aligned_segments = []
        
        for trans_seg in transcription_segments:
            best_speaker = None
            best_overlap = 0
            best_diar_seg = None
            
            # Find speaker segment with maximum overlap
            for diar_seg in diarization_segments:
                overlap = self._calculate_overlap(
                    (trans_seg.start, trans_seg.end),
                    (diar_seg.start, diar_seg.end)
                )
                
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = diar_seg.speaker
                    best_diar_seg = diar_seg
            
            # Calculate alignment quality based on overlap ratio
            trans_duration = trans_seg.end - trans_seg.start
            alignment_quality = best_overlap / trans_duration if trans_duration > 0 else 0
            
            # Use speaker if we have reasonable overlap, otherwise mark as unknown
            speaker = best_speaker if alignment_quality > 0.1 else "SPEAKER_UNKNOWN"
            
            aligned_segments.append(AlignedSegment(
                start=trans_seg.start,
                end=trans_seg.end,
                text=trans_seg.text,
                speaker=speaker,
                confidence=best_diar_seg.confidence if best_diar_seg else None,
                transcription_confidence=trans_seg.confidence,
                alignment_quality=alignment_quality
            ))
        
        return aligned_segments
    
    def _align_temporal_proximity(self, transcription_segments: List[TranscriptionSegment],
                                 diarization_segments: List[SpeakerSegment]) -> List[AlignedSegment]:
        """
        Align based on temporal proximity between segment centers.
        Each transcription segment is assigned to the speaker segment with the closest center.
        """
        aligned_segments = []
        
        for trans_seg in transcription_segments:
            trans_center = (trans_seg.start + trans_seg.end) / 2
            best_speaker = None
            best_distance = float('inf')
            best_diar_seg = None
            
            # Find speaker segment with closest center
            for diar_seg in diarization_segments:
                diar_center = (diar_seg.start + diar_seg.end) / 2
                distance = abs(trans_center - diar_center)
                
                if distance < best_distance:
                    best_distance = distance
                    best_speaker = diar_seg.speaker
                    best_diar_seg = diar_seg
            
            # Calculate alignment quality based on temporal distance
            trans_duration = trans_seg.end - trans_seg.start
            alignment_quality = max(0, 1 - best_distance / (trans_duration + 1))
            
            # Use speaker if distance is reasonable
            speaker = best_speaker if best_distance < 30.0 else "SPEAKER_UNKNOWN"
            
            aligned_segments.append(AlignedSegment(
                start=trans_seg.start,
                end=trans_seg.end,
                text=trans_seg.text,
                speaker=speaker,
                confidence=best_diar_seg.confidence if best_diar_seg else None,
                transcription_confidence=trans_seg.confidence,
                alignment_quality=alignment_quality
            ))
        
        return aligned_segments
    
    def _align_hybrid(self, transcription_segments: List[TranscriptionSegment],
                     diarization_segments: List[SpeakerSegment]) -> List[AlignedSegment]:
        """
        Hybrid approach combining overlap and proximity with optimization.
        Uses Hungarian algorithm for optimal assignment.
        """
        if not transcription_segments or not diarization_segments:
            return []
        
        # Create cost matrix
        cost_matrix = np.zeros((len(transcription_segments), len(diarization_segments)))
        
        for i, trans_seg in enumerate(transcription_segments):
            for j, diar_seg in enumerate(diarization_segments):
                # Calculate overlap-based score
                overlap = self._calculate_overlap(
                    (trans_seg.start, trans_seg.end),
                    (diar_seg.start, diar_seg.end)
                )
                overlap_score = overlap / (trans_seg.end - trans_seg.start)
                
                # Calculate proximity-based score
                trans_center = (trans_seg.start + trans_seg.end) / 2
                diar_center = (diar_seg.start + diar_seg.end) / 2
                distance = abs(trans_center - diar_center)
                proximity_score = max(0, 1 - distance / 30.0)
                
                # Combine scores (lower cost = better match)
                combined_score = 0.7 * overlap_score + 0.3 * proximity_score
                cost_matrix[i, j] = 1 - combined_score  # Convert to cost
        
        # Apply Hungarian algorithm for optimal assignment
        trans_indices, diar_indices = linear_sum_assignment(cost_matrix)
        
        aligned_segments = []
        
        for i, trans_seg in enumerate(transcription_segments):
            # Check if this transcription segment was assigned
            if i in trans_indices:
                assignment_idx = np.where(trans_indices == i)[0][0]
                diar_idx = diar_indices[assignment_idx]
                diar_seg = diarization_segments[diar_idx]
                
                # Check if assignment quality is acceptable
                assignment_cost = cost_matrix[i, diar_idx]
                alignment_quality = 1 - assignment_cost
                
                if alignment_quality > 0.1:  # Threshold for acceptable alignment
                    speaker = diar_seg.speaker
                    confidence = diar_seg.confidence
                else:
                    speaker = "SPEAKER_UNKNOWN"
                    confidence = None
                    alignment_quality = 0
            else:
                speaker = "SPEAKER_UNKNOWN"
                confidence = None
                alignment_quality = 0
            
            aligned_segments.append(AlignedSegment(
                start=trans_seg.start,
                end=trans_seg.end,
                text=trans_seg.text,
                speaker=speaker,
                confidence=confidence,
                transcription_confidence=trans_seg.confidence,
                alignment_quality=alignment_quality
            ))
        
        return aligned_segments
    
    def _calculate_overlap(self, interval1: Tuple[float, float], 
                          interval2: Tuple[float, float]) -> float:
        """Calculate temporal overlap between two intervals."""
        start = max(interval1[0], interval2[0])
        end = min(interval1[1], interval2[1])
        return max(0, end - start)
    
    def _calculate_alignment_metrics(self, aligned_segments: List[AlignedSegment],
                                   transcription_segments: List[TranscriptionSegment],
                                   diarization_segments: List[SpeakerSegment]) -> Dict[str, float]:
        """Calculate alignment quality metrics."""
        
        # Total aligned time
        total_aligned_time = sum(
            seg.end - seg.start for seg in aligned_segments 
            if seg.speaker != "SPEAKER_UNKNOWN"
        )
        
        # Total transcription time
        total_transcription_time = sum(
            seg.end - seg.start for seg in transcription_segments
        )
        
        # Total diarization time
        total_diarization_time = sum(
            seg.end - seg.start for seg in diarization_segments
        )
        
        # Unaligned times
        unaligned_transcription_time = total_transcription_time - total_aligned_time
        unaligned_diarization_time = total_diarization_time - total_aligned_time
        
        # Alignment accuracy
        accuracy = total_aligned_time / total_transcription_time if total_transcription_time > 0 else 0
        
        return {
            'total_aligned_time': total_aligned_time,
            'accuracy': accuracy,
            'unaligned_transcription_time': unaligned_transcription_time,
            'unaligned_diarization_time': unaligned_diarization_time
        }


class ScriptGenerator:
    """Generate readable scripts from aligned transcription and diarization."""
    
    def __init__(self, merge_same_speaker: bool = True, min_segment_duration: float = 0.5):
        """
        Initialize script generator.
        
        Args:
            merge_same_speaker: Whether to merge consecutive segments from same speaker
            min_segment_duration: Minimum duration for a segment to be included
        """
        self.merge_same_speaker = merge_same_speaker
        self.min_segment_duration = min_segment_duration
    
    def generate_script(self, alignment_result: AlignmentResult) -> str:
        """Generate a readable script from alignment results."""
        
        # Filter and optionally merge segments
        segments = self._process_segments(alignment_result.segments)
        
        # Generate script content
        script_lines = []
        script_lines.append("CITY COUNCIL MEETING TRANSCRIPT")
        script_lines.append("=" * 50)
        script_lines.append("")
        
        # Add metadata
        script_lines.append(f"Total Duration: {self._format_time(max(seg.end for seg in segments))} minutes")
        script_lines.append(f"Speakers Detected: {len(alignment_result.speakers)}")
        script_lines.append(f"Alignment Accuracy: {alignment_result.alignment_accuracy:.1%}")
        script_lines.append("")
        script_lines.append("-" * 50)
        script_lines.append("")
        
        # Add transcript
        for segment in segments:
            timestamp = self._format_timestamp(segment.start)
            speaker = self._format_speaker_name(segment.speaker)
            text = self._clean_text(segment.text)
            
            script_lines.append(f"[{timestamp}] {speaker}: {text}")
            script_lines.append("")
        
        return "\n".join(script_lines)
    
    def generate_detailed_script(self, alignment_result: AlignmentResult) -> str:
        """Generate a detailed script with additional metadata."""
        
        segments = self._process_segments(alignment_result.segments)
        
        script_lines = []
        script_lines.append("CITY COUNCIL MEETING TRANSCRIPT (DETAILED)")
        script_lines.append("=" * 60)
        script_lines.append("")
        
        # Add detailed metadata
        script_lines.append("METADATA:")
        script_lines.append(f"  Total Duration: {self._format_time(max(seg.end for seg in segments))}")
        script_lines.append(f"  Total Speakers: {len(alignment_result.speakers)}")
        script_lines.append(f"  Total Segments: {len(segments)}")
        script_lines.append(f"  Alignment Method: {alignment_result.alignment_method}")
        script_lines.append(f"  Alignment Accuracy: {alignment_result.alignment_accuracy:.2%}")
        script_lines.append(f"  Processing Time: {alignment_result.processing_time:.1f}s")
        script_lines.append("")
        
        # Speaker summary
        script_lines.append("SPEAKERS:")
        speaker_times = self._calculate_speaker_times(segments)
        for speaker, duration in speaker_times.items():
            percentage = (duration / max(seg.end for seg in segments)) * 100
            script_lines.append(f"  {self._format_speaker_name(speaker)}: {self._format_time(duration)} ({percentage:.1f}%)")
        script_lines.append("")
        script_lines.append("-" * 60)
        script_lines.append("")
        
        # Add detailed transcript
        for segment in segments:
            timestamp = self._format_timestamp(segment.start)
            duration = segment.end - segment.start
            speaker = self._format_speaker_name(segment.speaker)
            text = self._clean_text(segment.text)
            
            quality_info = ""
            if segment.alignment_quality is not None:
                quality_info = f" (Q: {segment.alignment_quality:.2f})"
            
            script_lines.append(f"[{timestamp}] {speaker}{quality_info}:")
            script_lines.append(f"  Duration: {duration:.1f}s")
            script_lines.append(f"  Text: {text}")
            script_lines.append("")
        
        return "\n".join(script_lines)
    
    def save_script(self, alignment_result: AlignmentResult, output_dir: str, 
                   filename_prefix: str = "transcript"):
        """Save script in multiple formats."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Basic script
        basic_script = self.generate_script(alignment_result)
        basic_path = output_dir / f"{filename_prefix}.txt"
        with open(basic_path, 'w', encoding='utf-8') as f:
            f.write(basic_script)
        
        # Detailed script
        detailed_script = self.generate_detailed_script(alignment_result)
        detailed_path = output_dir / f"{filename_prefix}_detailed.txt"
        with open(detailed_path, 'w', encoding='utf-8') as f:
            f.write(detailed_script)
        
        # JSON format
        json_path = output_dir / f"{filename_prefix}.json"
        json_data = {
            "metadata": {
                "alignment_method": alignment_result.alignment_method,
                "alignment_accuracy": alignment_result.alignment_accuracy,
                "processing_time": alignment_result.processing_time,
                "speakers": alignment_result.speakers,
                "total_segments": len(alignment_result.segments)
            },
            "segments": [asdict(seg) for seg in alignment_result.segments]
        }
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        # CSV format for analysis
        csv_path = output_dir / f"{filename_prefix}.csv"
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write("start,end,duration,speaker,text,alignment_quality\n")
            for seg in alignment_result.segments:
                duration = seg.end - seg.start
                text = seg.text.replace('"', '""')  # Escape quotes
                quality = seg.alignment_quality or 0
                f.write(f"{seg.start:.3f},{seg.end:.3f},{duration:.3f},{seg.speaker},\"{text}\",{quality:.3f}\n")
        
        logger.info(f"Scripts saved to {output_dir}")
    
    def _process_segments(self, segments: List[AlignedSegment]) -> List[AlignedSegment]:
        """Process segments by filtering and optionally merging."""
        
        # Filter by minimum duration
        filtered_segments = [
            seg for seg in segments 
            if (seg.end - seg.start) >= self.min_segment_duration
        ]
        
        if not self.merge_same_speaker:
            return sorted(filtered_segments, key=lambda x: x.start)
        
        # Merge consecutive segments from same speaker
        if not filtered_segments:
            return []
        
        merged_segments = []
        sorted_segments = sorted(filtered_segments, key=lambda x: x.start)
        current = sorted_segments[0]
        
        for next_seg in sorted_segments[1:]:
            # Merge if same speaker and segments are close (within 2 seconds)
            if (current.speaker == next_seg.speaker and 
                next_seg.start - current.end <= 2.0):
                
                # Merge segments
                merged_text = current.text.strip()
                if merged_text and not merged_text.endswith('.'):
                    merged_text += "."
                merged_text += " " + next_seg.text.strip()
                
                current = AlignedSegment(
                    start=current.start,
                    end=next_seg.end,
                    text=merged_text,
                    speaker=current.speaker,
                    confidence=current.confidence,
                    transcription_confidence=current.transcription_confidence,
                    alignment_quality=min(current.alignment_quality or 0, 
                                        next_seg.alignment_quality or 0)
                )
            else:
                merged_segments.append(current)
                current = next_seg
        
        merged_segments.append(current)
        return merged_segments
    
    def _calculate_speaker_times(self, segments: List[AlignedSegment]) -> Dict[str, float]:
        """Calculate total speaking time for each speaker."""
        speaker_times = {}
        for segment in segments:
            duration = segment.end - segment.start
            if segment.speaker not in speaker_times:
                speaker_times[segment.speaker] = 0
            speaker_times[segment.speaker] += duration
        return speaker_times
    
    def _format_time(self, seconds: float) -> str:
        """Format seconds as MM:SS."""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format timestamp as HH:MM:SS."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    
    def _format_speaker_name(self, speaker: str) -> str:
        """Format speaker name for display."""
        if speaker == "SPEAKER_UNKNOWN":
            return "Unknown Speaker"
        return speaker.replace("SPEAKER_", "Speaker ")
    
    def _clean_text(self, text: str) -> str:
        """Clean transcription text for better readability."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Ensure sentence endings
        if text and not text.endswith(('.', '!', '?')):
            text += '.'
        
        return text


def main():
    """CLI interface for transcript alignment."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Align transcription with speaker diarization')
    parser.add_argument('--transcription', required=True, 
                       help='Path to transcription JSON file')
    parser.add_argument('--diarization', required=True, 
                       help='Path to diarization JSON file')
    parser.add_argument('--output-dir', default='./alignment_results', 
                       help='Output directory')
    parser.add_argument('--method', choices=['overlap_weighted', 'temporal_proximity', 'hybrid'],
                       default='hybrid', help='Alignment method')
    parser.add_argument('--merge-speakers', action='store_true',
                       help='Merge consecutive segments from same speaker')
    
    args = parser.parse_args()
    
    # Load transcription results
    with open(args.transcription, 'r') as f:
        trans_data = json.load(f)
    
    # Load diarization results  
    with open(args.diarization, 'r') as f:
        diar_data = json.load(f)
    
    # TODO: Convert loaded data back to TranscriptionResult and DiarizationResult objects
    # This would require implementing deserialization methods
    
    logger.info("Transcript alignment CLI not fully implemented - use as module")
    return 0


if __name__ == "__main__":
    exit(main())
