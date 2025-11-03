"""
Integrated pipeline for city council meeting transcription with speaker diarization.
Orchestrates: audio extraction, transcription, diarization, and alignment.
"""

import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
import time
from dataclasses import dataclass
import json

# Import our modules
from local_whisper_transcriber import LocalWhisperTranscriber
from speaker_diarization import SpeakerDiarizationPipeline, DiarizationResult
from transcription_alignment import TranscriptionAligner, AlignedSegment

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Complete pipeline result with all outputs."""
    success: bool
    audio_file: str
    transcription_text: str
    aligned_segments: List[AlignedSegment]
    diarization_result: Optional[DiarizationResult]
    num_speakers: int
    num_segments: int
    total_duration: float
    processing_time: float
    output_files: Dict[str, str]
    error: Optional[str] = None


class IntegratedTranscriptionPipeline:
    """
    Complete pipeline for transcribing city council meetings with speaker identification.

    Pipeline stages:
    1. Audio transcription with word-level timestamps (Local Whisper via faster-whisper)
    2. Speaker diarization (pyannote)
    3. Alignment of transcription with speakers
    4. Text formatting and sectioning
    """

    def __init__(
        self,
        hf_token: Optional[str] = None,
        output_dir: str = "./transcription_output",
        alignment_tolerance: float = 0.3,
        whisper_model: str = "medium"
    ):
        """
        Initialize the pipeline.

        Args:
            hf_token: Hugging Face token for pyannote models
            output_dir: Directory for output files
            alignment_tolerance: Time tolerance for aligning words to speakers
            whisper_model: Whisper model size - "tiny", "base", "small", "medium", "large-v2", "large-v3"
                          Recommended for 9th gen i7: "medium" (best balance)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        logger.info("Initializing pipeline components...")

        self.transcriber = LocalWhisperTranscriber(
            model_size=whisper_model,
            device='cpu',
            compute_type='int8',  # Fastest on CPU
            num_workers=4  # Good for i7
        )
        self.diarizer = SpeakerDiarizationPipeline(hf_token=hf_token)
        self.aligner = TranscriptionAligner(tolerance=alignment_tolerance)

        logger.info(f"Pipeline initialized successfully (Whisper model: {whisper_model})")

    def process_audio(
        self,
        audio_file: str,
        num_speakers: Optional[int] = None,
        min_speakers: int = 2,
        max_speakers: Optional[int] = None,
        language: str = "en",
        section_duration: Optional[float] = None
    ) -> PipelineResult:
        """
        Process an audio file through the complete pipeline.

        Args:
            audio_file: Path to audio file
            num_speakers: Fixed number of speakers (if known)
            min_speakers: Minimum number of speakers to detect
            max_speakers: Maximum number of speakers to detect
            language: Language code for transcription
            section_duration: Optional duration in seconds for sectioning the output

        Returns:
            PipelineResult with all outputs and metadata
        """
        start_time = time.time()
        audio_path = Path(audio_file)

        if not audio_path.exists():
            return PipelineResult(
                success=False,
                audio_file=audio_file,
                transcription_text="",
                aligned_segments=[],
                diarization_result=None,
                num_speakers=0,
                num_segments=0,
                total_duration=0,
                processing_time=0,
                output_files={},
                error=f"Audio file not found: {audio_file}"
            )

        logger.info(f"Starting integrated pipeline for: {audio_path.name}")

        try:
            # Stage 1: Transcription with word-level timestamps
            logger.info("Stage 1: Transcribing audio with word-level timestamps...")
            transcription_result = self._transcribe(audio_path, language)

            # Stage 2: Speaker diarization
            logger.info("Stage 2: Performing speaker diarization...")
            diarization_result = self._diarize(
                audio_path,
                num_speakers=num_speakers,
                min_speakers=min_speakers,
                max_speakers=max_speakers
            )

            # Stage 3: Align transcription with speakers
            logger.info("Stage 3: Aligning transcription with speaker segments...")
            aligned_segments = self._align(
                transcription_result["transcription_data"],
                diarization_result
            )

            # Stage 4: Format and section the output
            logger.info("Stage 4: Formatting and sectioning output...")
            output_files = self._save_outputs(
                audio_path,
                transcription_result,
                diarization_result,
                aligned_segments,
                section_duration
            )

            processing_time = time.time() - start_time

            result = PipelineResult(
                success=True,
                audio_file=str(audio_path),
                transcription_text=transcription_result["transcription"],
                aligned_segments=aligned_segments,
                diarization_result=diarization_result,
                num_speakers=len(diarization_result.speakers),
                num_segments=len(aligned_segments),
                total_duration=diarization_result.audio_duration,
                processing_time=processing_time,
                output_files=output_files
            )

            logger.info(f"Pipeline completed successfully in {processing_time:.1f}s")
            logger.info(f"Detected {result.num_speakers} speakers in {result.num_segments} segments")

            return result

        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            return PipelineResult(
                success=False,
                audio_file=str(audio_path),
                transcription_text="",
                aligned_segments=[],
                diarization_result=None,
                num_speakers=0,
                num_segments=0,
                total_duration=0,
                processing_time=time.time() - start_time,
                output_files={},
                error=str(e)
            )

    def _transcribe(self, audio_path: Path, language: str) -> Dict[str, Any]:
        """Run local Whisper transcription with word-level timestamps."""
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        logger.info(f"File is {file_size_mb:.1f}MB - using local Whisper (no rate limits!)")

        result = self.transcriber.transcribe(
            str(audio_path),
            language=language
        )

        if not result["success"]:
            raise RuntimeError(f"Transcription failed: {result.get('error', 'Unknown error')}")

        logger.info(f"Transcription completed: {len(result['transcription'])} characters")
        return result

    def _diarize(
        self,
        audio_path: Path,
        num_speakers: Optional[int],
        min_speakers: int,
        max_speakers: Optional[int]
    ) -> DiarizationResult:
        """Run speaker diarization."""
        result = self.diarizer.diarize_audio(
            str(audio_path),
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers
        )

        logger.info(f"Diarization completed: {len(result.speakers)} speakers, {len(result.segments)} segments")
        return result

    def _align(
        self,
        transcription_data: Dict[str, Any],
        diarization_result: DiarizationResult
    ) -> List[AlignedSegment]:
        """Align transcription with speaker segments."""
        # Convert diarization segments to dict format for aligner
        speaker_segments = [
            {
                "start": seg.start,
                "end": seg.end,
                "speaker": seg.speaker,
                "confidence": seg.confidence
            }
            for seg in diarization_result.segments
        ]

        aligned_segments = self.aligner.align(transcription_data, speaker_segments)

        # Merge short segments for better readability
        aligned_segments = self.aligner.merge_short_segments(aligned_segments, min_duration=1.0)

        logger.info(f"Alignment completed: {len(aligned_segments)} aligned segments")
        return aligned_segments

    def _save_outputs(
        self,
        audio_path: Path,
        transcription_result: Dict[str, Any],
        diarization_result: DiarizationResult,
        aligned_segments: List[AlignedSegment],
        section_duration: Optional[float] = None
    ) -> Dict[str, str]:
        """Save all outputs to files."""
        base_name = audio_path.stem
        output_files = {}

        # Create output directory for this file
        file_output_dir = self.output_dir / base_name
        file_output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Save aligned transcript (main output)
        transcript_path = file_output_dir / f"{base_name}_aligned_transcript.txt"
        formatted_transcript = self.aligner.format_transcript(
            aligned_segments,
            include_timestamps=True,
            timestamp_format="timecode"
        )
        with open(transcript_path, 'w', encoding='utf-8') as f:
            f.write(formatted_transcript)
        output_files["aligned_transcript"] = str(transcript_path)
        logger.info(f"Saved aligned transcript to: {transcript_path}")

        # 2. Save sectioned transcript if requested
        if section_duration:
            sectioned_path = file_output_dir / f"{base_name}_sectioned_transcript.txt"
            sectioned_transcript = self._create_sectioned_transcript(
                aligned_segments,
                section_duration
            )
            with open(sectioned_path, 'w', encoding='utf-8') as f:
                f.write(sectioned_transcript)
            output_files["sectioned_transcript"] = str(sectioned_path)
            logger.info(f"Saved sectioned transcript to: {sectioned_path}")

        # 3. Save detailed JSON
        json_path = file_output_dir / f"{base_name}_complete_data.json"
        complete_data = {
            "audio_file": str(audio_path),
            "transcription": {
                "text": transcription_result["transcription"],
                "model": transcription_result["model"]
            },
            "diarization": {
                "speakers": diarization_result.speakers,
                "num_speaker_changes": diarization_result.num_speaker_changes,
                "total_speech_time": diarization_result.total_speech_time,
                "model": diarization_result.model_name
            },
            "aligned_segments": [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "speaker": seg.speaker,
                    "text": seg.text,
                    "duration": seg.end - seg.start,
                    "word_count": len(seg.words)
                }
                for seg in aligned_segments
            ],
            "metadata": {
                "num_speakers": len(diarization_result.speakers),
                "num_segments": len(aligned_segments),
                "audio_duration": diarization_result.audio_duration,
                "processing_time": diarization_result.processing_time
            }
        }
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(complete_data, f, indent=2)
        output_files["complete_data"] = str(json_path)
        logger.info(f"Saved complete data to: {json_path}")

        # 4. Save summary
        summary_path = file_output_dir / f"{base_name}_summary.txt"
        summary = self._create_summary(
            audio_path,
            transcription_result,
            diarization_result,
            aligned_segments
        )
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(summary)
        output_files["summary"] = str(summary_path)
        logger.info(f"Saved summary to: {summary_path}")

        return output_files

    def _create_sectioned_transcript(
        self,
        aligned_segments: List[AlignedSegment],
        section_duration: float
    ) -> str:
        """
        Create a transcript divided into time-based sections.

        Args:
            aligned_segments: List of aligned segments
            section_duration: Duration of each section in seconds

        Returns:
            Formatted sectioned transcript
        """
        if not aligned_segments:
            return ""

        sections = []
        current_section_start = 0
        current_section_segments = []

        for segment in aligned_segments:
            # Check if we should start a new section
            if segment.start >= current_section_start + section_duration:
                # Save current section
                if current_section_segments:
                    section_text = self._format_section(
                        current_section_start,
                        current_section_start + section_duration,
                        current_section_segments
                    )
                    sections.append(section_text)

                # Start new section
                current_section_start = int(segment.start // section_duration) * section_duration
                current_section_segments = [segment]
            else:
                current_section_segments.append(segment)

        # Don't forget the last section
        if current_section_segments:
            section_text = self._format_section(
                current_section_start,
                current_section_start + section_duration,
                current_section_segments
            )
            sections.append(section_text)

        return "\n\n" + "="*80 + "\n\n".join(sections)

    def _format_section(
        self,
        start_time: float,
        end_time: float,
        segments: List[AlignedSegment]
    ) -> str:
        """Format a single section with header."""
        start_tc = self.aligner._seconds_to_timecode(start_time)
        end_tc = self.aligner._seconds_to_timecode(end_time)

        lines = [
            f"SECTION: {start_tc} - {end_tc}",
            "="*80,
            ""
        ]

        for seg in segments:
            seg_start = self.aligner._seconds_to_timecode(seg.start)
            seg_end = self.aligner._seconds_to_timecode(seg.end)
            lines.append(f"[{seg_start} - {seg_end}] {seg.speaker}: {seg.text}")

        return "\n".join(lines)

    def _create_summary(
        self,
        audio_path: Path,
        transcription_result: Dict[str, Any],
        diarization_result: DiarizationResult,
        aligned_segments: List[AlignedSegment]
    ) -> str:
        """Create a summary of the processing results."""
        # Calculate speaker statistics
        speaker_stats = {}
        for seg in aligned_segments:
            if seg.speaker not in speaker_stats:
                speaker_stats[seg.speaker] = {
                    "total_time": 0,
                    "num_segments": 0,
                    "word_count": 0
                }
            speaker_stats[seg.speaker]["total_time"] += seg.end - seg.start
            speaker_stats[seg.speaker]["num_segments"] += 1
            speaker_stats[seg.speaker]["word_count"] += len(seg.words)

        lines = [
            "TRANSCRIPTION PROCESSING SUMMARY",
            "="*80,
            "",
            f"Audio File: {audio_path.name}",
            f"Duration: {diarization_result.audio_duration:.1f}s ({diarization_result.audio_duration/60:.1f} minutes)",
            f"Processing Time: {diarization_result.processing_time:.1f}s",
            "",
            "TRANSCRIPTION:",
            f"  Model: {transcription_result['model']}",
            f"  Total Characters: {len(transcription_result['transcription'])}",
            f"  Total Words: {len(transcription_result['transcription'].split())}",
            "",
            "DIARIZATION:",
            f"  Model: {diarization_result.model_name}",
            f"  Speakers Detected: {len(diarization_result.speakers)}",
            f"  Speaker Changes: {diarization_result.num_speaker_changes}",
            f"  Total Speech Time: {diarization_result.total_speech_time:.1f}s",
            f"  Speech Ratio: {diarization_result.total_speech_time / diarization_result.audio_duration:.1%}",
            "",
            "ALIGNMENT:",
            f"  Total Segments: {len(aligned_segments)}",
            f"  Alignment Quality: Word-level timestamps available",
            "",
            "SPEAKER STATISTICS:",
        ]

        for speaker in sorted(speaker_stats.keys()):
            stats = speaker_stats[speaker]
            lines.append(f"  {speaker}:")
            lines.append(f"    Speaking Time: {stats['total_time']:.1f}s ({stats['total_time']/diarization_result.audio_duration:.1%})")
            lines.append(f"    Segments: {stats['num_segments']}")
            lines.append(f"    Words: {stats['word_count']}")
            lines.append("")

        return "\n".join(lines)


def main():
    """CLI interface for the integrated pipeline."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Integrated transcription and diarization pipeline for city council meetings'
    )
    parser.add_argument(
        '--audio',
        required=True,
        help='Path to audio file'
    )
    parser.add_argument(
        '--output-dir',
        default='./transcription_output',
        help='Output directory for results'
    )
    parser.add_argument(
        '--num-speakers',
        type=int,
        help='Fixed number of speakers (if known)'
    )
    parser.add_argument(
        '--min-speakers',
        type=int,
        default=2,
        help='Minimum number of speakers'
    )
    parser.add_argument(
        '--max-speakers',
        type=int,
        help='Maximum number of speakers'
    )
    parser.add_argument(
        '--language',
        default='en',
        help='Language code for transcription'
    )
    parser.add_argument(
        '--section-duration',
        type=float,
        help='Duration in seconds for sectioning the transcript (e.g., 300 for 5-minute sections)'
    )
    parser.add_argument(
        '--hf-token',
        help='Hugging Face token (optional, will use HF_TOKEN env var if not provided)'
    )
    parser.add_argument(
        '--whisper-model',
        default='medium',
        choices=['tiny', 'base', 'small', 'medium', 'large-v2', 'large-v3'],
        help='Whisper model size (default: medium, recommended for 9th gen i7)'
    )

    args = parser.parse_args()

    try:
        # Initialize pipeline
        pipeline = IntegratedTranscriptionPipeline(
            hf_token=args.hf_token,
            output_dir=args.output_dir,
            whisper_model=args.whisper_model
        )

        # Process audio
        result = pipeline.process_audio(
            args.audio,
            num_speakers=args.num_speakers,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
            language=args.language,
            section_duration=args.section_duration
        )

        if result.success:
            print("\n" + "="*80)
            print("PIPELINE COMPLETED SUCCESSFULLY")
            print("="*80)
            print(f"Audio: {result.audio_file}")
            print(f"Duration: {result.total_duration:.1f}s")
            print(f"Processing Time: {result.processing_time:.1f}s")
            print(f"Speakers: {result.num_speakers}")
            print(f"Segments: {result.num_segments}")
            print("\nOutput Files:")
            for file_type, file_path in result.output_files.items():
                print(f"  {file_type}: {file_path}")
            print("="*80)
            return 0
        else:
            print(f"\nPipeline failed: {result.error}")
            return 1

    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())
