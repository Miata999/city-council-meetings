"""
Transcription alignment module for aligning word-level transcriptions with speaker segments.
Combines Groq Whisper word-level timestamps with pyannote speaker diarization results.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import json

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Word:
    """Represents a single word with timestamp information."""
    word: str
    start: float
    end: float


@dataclass
class AlignedSegment:
    """Represents a segment of speech aligned with a speaker."""
    start: float
    end: float
    speaker: str
    text: str
    words: List[Word]
    confidence: Optional[float] = None


class TranscriptionAligner:
    """Aligns word-level transcription data with speaker diarization segments."""

    def __init__(self, tolerance: float = 0.3):
        """
        Initialize the aligner.

        Args:
            tolerance: Time tolerance in seconds for matching words to speaker segments
        """
        self.tolerance = tolerance

    def align(
        self,
        transcription_data: Dict[str, Any],
        speaker_segments: List[Dict[str, Any]]
    ) -> List[AlignedSegment]:
        """
        Align word-level transcription with speaker segments.

        Args:
            transcription_data: Dict with 'words' key containing word-level timestamps
                               Format: [{"word": "hello", "start": 0.0, "end": 0.5}, ...]
            speaker_segments: List of speaker segments from diarization
                            Format: [{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_0"}, ...]

        Returns:
            List of AlignedSegment objects with speaker labels and text
        """
        # Extract words from transcription data
        words_data = transcription_data.get("words", [])

        if not words_data:
            logger.warning("No word-level timestamps found in transcription data")
            return self._fallback_alignment(transcription_data, speaker_segments)

        # Convert to Word objects
        words = [
            Word(
                word=w.get("word", ""),
                start=w.get("start", 0.0),
                end=w.get("end", 0.0)
            )
            for w in words_data
        ]

        logger.info(f"Aligning {len(words)} words with {len(speaker_segments)} speaker segments")

        # Sort segments by start time
        sorted_segments = sorted(speaker_segments, key=lambda x: x["start"])

        # Align words to speaker segments
        aligned_segments = []
        current_segment = None
        current_words = []

        for word in words:
            # Find the speaker segment this word belongs to
            speaker = self._find_speaker_for_word(word, sorted_segments)

            if current_segment is None:
                # Start new segment
                current_segment = speaker
                current_words = [word]
            elif current_segment == speaker:
                # Continue current segment
                current_words.append(word)
            else:
                # Speaker changed - save current segment and start new one
                if current_words:
                    aligned_segments.append(self._create_aligned_segment(
                        current_words, current_segment
                    ))
                current_segment = speaker
                current_words = [word]

        # Don't forget the last segment
        if current_words and current_segment:
            aligned_segments.append(self._create_aligned_segment(
                current_words, current_segment
            ))

        logger.info(f"Created {len(aligned_segments)} aligned segments")
        return aligned_segments

    def _find_speaker_for_word(
        self,
        word: Word,
        speaker_segments: List[Dict[str, Any]]
    ) -> str:
        """
        Find which speaker segment a word belongs to.

        Args:
            word: Word object with start/end times
            speaker_segments: Sorted list of speaker segments

        Returns:
            Speaker label (e.g., "SPEAKER_0")
        """
        word_center = (word.start + word.end) / 2

        # Find the segment that contains this word's center point
        for segment in speaker_segments:
            seg_start = segment["start"] - self.tolerance
            seg_end = segment["end"] + self.tolerance

            if seg_start <= word_center <= seg_end:
                return segment["speaker"]

        # If no exact match, find the closest segment
        closest_segment = min(
            speaker_segments,
            key=lambda s: min(
                abs(word_center - s["start"]),
                abs(word_center - s["end"])
            )
        )
        return closest_segment["speaker"]

    def _create_aligned_segment(
        self,
        words: List[Word],
        speaker: str
    ) -> AlignedSegment:
        """Create an AlignedSegment from a list of words."""
        if not words:
            raise ValueError("Cannot create segment from empty word list")

        text = " ".join(w.word for w in words).strip()
        start = words[0].start
        end = words[-1].end

        return AlignedSegment(
            start=start,
            end=end,
            speaker=speaker,
            text=text,
            words=words
        )

    def _fallback_alignment(
        self,
        transcription_data: Dict[str, Any],
        speaker_segments: List[Dict[str, Any]]
    ) -> List[AlignedSegment]:
        """
        Fallback alignment when word-level timestamps are not available.
        Simply assigns the full text to speaker segments proportionally.
        """
        logger.warning("Using fallback alignment without word-level timestamps")

        full_text = transcription_data.get("text", "")
        if not full_text or not speaker_segments:
            return []

        # For now, just create segments with the speaker info but generic text
        # This is a simple fallback - ideally you'd split the text more intelligently
        aligned_segments = []
        for segment in speaker_segments:
            aligned_segments.append(AlignedSegment(
                start=segment["start"],
                end=segment["end"],
                speaker=segment["speaker"],
                text="[Text alignment unavailable without word timestamps]",
                words=[]
            ))

        return aligned_segments

    def merge_short_segments(
        self,
        segments: List[AlignedSegment],
        min_duration: float = 1.0
    ) -> List[AlignedSegment]:
        """
        Merge very short segments from the same speaker.

        Args:
            segments: List of aligned segments
            min_duration: Minimum duration in seconds before merging

        Returns:
            List of merged segments
        """
        if not segments:
            return []

        merged = []
        current = segments[0]

        for next_seg in segments[1:]:
            duration = current.end - current.start

            # Merge if same speaker and current segment is short and they're close
            if (current.speaker == next_seg.speaker and
                duration < min_duration and
                next_seg.start - current.end < 1.0):  # Less than 1 second gap

                # Merge segments
                current = AlignedSegment(
                    start=current.start,
                    end=next_seg.end,
                    speaker=current.speaker,
                    text=f"{current.text} {next_seg.text}",
                    words=current.words + next_seg.words,
                    confidence=current.confidence
                )
            else:
                merged.append(current)
                current = next_seg

        merged.append(current)
        return merged

    def format_transcript(
        self,
        aligned_segments: List[AlignedSegment],
        include_timestamps: bool = True,
        timestamp_format: str = "seconds"
    ) -> str:
        """
        Format aligned segments into a readable transcript.

        Args:
            aligned_segments: List of aligned segments
            include_timestamps: Whether to include timestamps
            timestamp_format: "seconds" or "timecode" (HH:MM:SS)

        Returns:
            Formatted transcript string
        """
        lines = []

        for segment in aligned_segments:
            if include_timestamps:
                if timestamp_format == "timecode":
                    start_ts = self._seconds_to_timecode(segment.start)
                    end_ts = self._seconds_to_timecode(segment.end)
                    timestamp = f"[{start_ts} - {end_ts}]"
                else:
                    timestamp = f"[{segment.start:.2f}s - {segment.end:.2f}s]"

                line = f"{timestamp} {segment.speaker}: {segment.text}"
            else:
                line = f"{segment.speaker}: {segment.text}"

            lines.append(line)

        return "\n".join(lines)

    def _seconds_to_timecode(self, seconds: float) -> str:
        """Convert seconds to HH:MM:SS.mmm format."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"

    def save_alignment(
        self,
        aligned_segments: List[AlignedSegment],
        output_path: str,
        format: str = "text"
    ):
        """
        Save aligned segments to file.

        Args:
            aligned_segments: List of aligned segments
            output_path: Path to save output
            format: "text", "json", or "both"
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format in ["text", "both"]:
            text_path = output_path.with_suffix(".txt")
            transcript = self.format_transcript(aligned_segments, include_timestamps=True)
            with open(text_path, 'w', encoding='utf-8') as f:
                f.write(transcript)
            logger.info(f"Saved text transcript to: {text_path}")

        if format in ["json", "both"]:
            json_path = output_path.with_suffix(".json")
            data = {
                "segments": [
                    {
                        "start": seg.start,
                        "end": seg.end,
                        "speaker": seg.speaker,
                        "text": seg.text,
                        "words": [
                            {"word": w.word, "start": w.start, "end": w.end}
                            for w in seg.words
                        ]
                    }
                    for seg in aligned_segments
                ]
            }
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            logger.info(f"Saved JSON data to: {json_path}")


def main():
    """Example usage and CLI interface."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Align transcription with speaker diarization'
    )
    parser.add_argument(
        '--transcription',
        required=True,
        help='Path to verbose transcription JSON file'
    )
    parser.add_argument(
        '--diarization',
        required=True,
        help='Path to diarization JSON file'
    )
    parser.add_argument(
        '--output',
        required=True,
        help='Path for output file'
    )
    parser.add_argument(
        '--format',
        choices=['text', 'json', 'both'],
        default='both',
        help='Output format'
    )
    parser.add_argument(
        '--tolerance',
        type=float,
        default=0.3,
        help='Time tolerance in seconds for alignment'
    )

    args = parser.parse_args()

    try:
        # Load transcription data
        with open(args.transcription, 'r') as f:
            transcription_data = json.load(f)

        # Load diarization data
        with open(args.diarization, 'r') as f:
            diarization_data = json.load(f)
            speaker_segments = diarization_data.get("segments", [])

        # Align
        aligner = TranscriptionAligner(tolerance=args.tolerance)
        aligned_segments = aligner.align(transcription_data, speaker_segments)

        # Merge short segments
        aligned_segments = aligner.merge_short_segments(aligned_segments)

        # Save
        aligner.save_alignment(aligned_segments, args.output, format=args.format)

        print(f"Alignment completed. Created {len(aligned_segments)} segments.")
        print(f"Output saved to: {args.output}")

    except Exception as e:
        logger.error(f"Alignment failed: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
