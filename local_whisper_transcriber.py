#!/usr/bin/env python3
"""
Local Whisper transcription using faster-whisper.
Optimized for CPU processing on 9th gen i7 laptops.
"""

import os
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import json
from faster_whisper import WhisperModel
import time

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LocalWhisperTranscriber:
    """
    Local Whisper transcription using faster-whisper.

    Optimized for CPU processing with these benefits:
    - No rate limits
    - No API costs
    - 4x faster than original Whisper
    - Lower memory usage
    - Word-level timestamps
    """

    def __init__(
        self,
        model_size: str = "medium",
        device: str = "cpu",
        compute_type: str = "int8",
        num_workers: int = 4
    ):
        """
        Initialize local Whisper transcriber.

        Args:
            model_size: Model size - "tiny", "base", "small", "medium", "large-v2", "large-v3"
                       For 9th gen i7: "medium" is recommended (balance of speed/accuracy)
            device: "cpu" or "cuda"
            compute_type: "int8" (fastest on CPU), "float16", "float32"
            num_workers: Number of CPU threads (4 is good for i7)
        """
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.num_workers = num_workers
        self.model = None

        logger.info(f"Initializing faster-whisper with model={model_size}, device={device}, compute_type={compute_type}")

    def load_model(self):
        """Load the Whisper model (lazy loading)."""
        if self.model is None:
            logger.info(f"Loading Whisper {self.model_size} model...")
            start_time = time.time()

            self.model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                num_workers=self.num_workers,
                download_root=None  # Uses default cache directory
            )

            load_time = time.time() - start_time
            logger.info(f"Model loaded in {load_time:.1f}s")

    def transcribe(
        self,
        audio_path: str,
        language: str = "en",
        output_path: Optional[str] = None,
        beam_size: int = 5,
        vad_filter: bool = True,
        vad_parameters: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Transcribe audio file locally.

        Args:
            audio_path: Path to audio file
            language: Language code (e.g., "en" for English)
            output_path: Optional output path for transcript
            beam_size: Beam size for decoding (5 is good balance)
            vad_filter: Use Voice Activity Detection to filter silence
            vad_parameters: Custom VAD parameters

        Returns:
            Dictionary with transcription results
        """
        audio_path = Path(audio_path)

        if not audio_path.exists():
            return {
                'success': False,
                'error': f'Audio file not found: {audio_path}'
            }

        # Load model if not already loaded
        self.load_model()

        logger.info(f"Transcribing: {audio_path.name}")
        start_time = time.time()

        # Default VAD parameters optimized for clear speech
        if vad_parameters is None:
            vad_parameters = {
                'threshold': 0.5,  # Probability threshold for speech detection
                'min_speech_duration_ms': 250,  # Minimum speech chunk
                'min_silence_duration_ms': 2000  # Minimum silence to split
            }

        try:
            # Transcribe with word-level timestamps
            segments, info = self.model.transcribe(
                str(audio_path),
                language=language,
                beam_size=beam_size,
                word_timestamps=True,  # Enable word-level timestamps
                vad_filter=vad_filter,
                vad_parameters=vad_parameters if vad_filter else None,
                condition_on_previous_text=True  # Better context
            )

            # Convert generator to list and extract data
            segments_list = list(segments)

            # Build word-level data
            words = []
            full_text = []
            segments_data = []

            for segment in segments_list:
                segment_text = segment.text.strip()
                full_text.append(segment_text)

                # Store segment info
                segments_data.append({
                    'start': segment.start,
                    'end': segment.end,
                    'text': segment_text,
                    'avg_logprob': segment.avg_logprob,
                    'no_speech_prob': segment.no_speech_prob
                })

                # Extract word-level timestamps
                if hasattr(segment, 'words') and segment.words:
                    for word in segment.words:
                        words.append({
                            'word': word.word,
                            'start': word.start,
                            'end': word.end,
                            'probability': word.probability
                        })

            full_text_str = " ".join(full_text)
            processing_time = time.time() - start_time

            # Calculate real-time factor
            audio_duration = info.duration
            rtf = processing_time / audio_duration if audio_duration > 0 else 0

            logger.info(f"Transcription completed in {processing_time:.1f}s")
            logger.info(f"Audio duration: {audio_duration:.1f}s, Real-time factor: {rtf:.2f}x")
            logger.info(f"Detected language: {info.language} (probability: {info.language_probability:.2f})")
            logger.info(f"Words: {len(words)}, Segments: {len(segments_data)}")

            # Save outputs
            if output_path is None:
                output_path = audio_path.parent / f"{audio_path.stem}_transcript.txt"
            else:
                output_path = Path(output_path)

            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Save text
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(full_text_str)

            # Save verbose JSON with all data
            json_path = output_path.parent / f"{audio_path.stem}_transcript_verbose.json"
            verbose_data = {
                'text': full_text_str,
                'words': words,
                'segments': segments_data,
                'language': info.language,
                'language_probability': info.language_probability,
                'duration': info.duration,
                'processing_time': processing_time,
                'real_time_factor': rtf,
                'model': self.model_size
            }

            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(verbose_data, f, indent=2)

            logger.info(f"Transcript saved to: {output_path}")
            logger.info(f"Verbose data saved to: {json_path}")

            return {
                'success': True,
                'transcription': full_text_str,
                'transcription_data': {
                    'text': full_text_str,
                    'words': words,
                    'segments': segments_data
                },
                'output_file': str(output_path),
                'processing_time': processing_time,
                'audio_duration': audio_duration,
                'real_time_factor': rtf,
                'model': self.model_size,
                'language': info.language,
                'language_probability': info.language_probability
            }

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }


def main():
    """CLI interface for local transcription."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Transcribe audio locally using faster-whisper'
    )
    parser.add_argument(
        '--audio',
        required=True,
        help='Path to audio file'
    )
    parser.add_argument(
        '--output',
        help='Output path for transcript'
    )
    parser.add_argument(
        '--model',
        default='medium',
        choices=['tiny', 'base', 'small', 'medium', 'large-v2', 'large-v3'],
        help='Whisper model size (default: medium for 9th gen i7)'
    )
    parser.add_argument(
        '--language',
        default='en',
        help='Language code (default: en)'
    )
    parser.add_argument(
        '--beam-size',
        type=int,
        default=5,
        help='Beam size for decoding (default: 5)'
    )
    parser.add_argument(
        '--no-vad',
        action='store_true',
        help='Disable Voice Activity Detection'
    )

    args = parser.parse_args()

    transcriber = LocalWhisperTranscriber(
        model_size=args.model,
        device='cpu',
        compute_type='int8'
    )

    result = transcriber.transcribe(
        args.audio,
        language=args.language,
        output_path=args.output,
        beam_size=args.beam_size,
        vad_filter=not args.no_vad
    )

    if result['success']:
        print(f"\n✓ Transcription successful!")
        print(f"  Output: {result['output_file']}")
        print(f"  Duration: {result['audio_duration']:.1f}s")
        print(f"  Processing time: {result['processing_time']:.1f}s")
        print(f"  Real-time factor: {result['real_time_factor']:.2f}x")
        print(f"  Language: {result['language']} ({result['language_probability']:.1%})")
        print(f"  Words: {len(result['transcription_data']['words'])}")
        return 0
    else:
        print(f"\n✗ Transcription failed: {result['error']}")
        return 1


if __name__ == "__main__":
    exit(main())
