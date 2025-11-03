#!/usr/bin/env python3
"""
Batch transcription with automatic chunking for large files.
Processes chunks with rate limiting using Groq API.
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Dict, Any
import json
import time
import hashlib
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pydub import AudioSegment
from groq_transcription import GroqTranscriber
from groq_rate_limiter import get_rate_limiter

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ChunkedGroqTranscriber:
    """Handles large file transcription by chunking."""

    def __init__(
        self,
        chunk_duration_minutes: int = 10,
        max_workers: int = 1,
        overlap_seconds: int = 10
    ):
        """
        Initialize chunked transcriber.

        Args:
            chunk_duration_minutes: Duration of each chunk in minutes
            max_workers: Number of parallel transcription workers (recommend 1 to avoid rate limits)
            overlap_seconds: Overlap between chunks to avoid word cuts
        """
        self.chunk_duration_ms = chunk_duration_minutes * 60 * 1000
        self.overlap_ms = overlap_seconds * 1000
        self.max_workers = max_workers
        self.transcriber = GroqTranscriber()
        self.rate_limiter = get_rate_limiter()

    def chunk_audio(self, audio_path: Path, output_dir: Path) -> List[tuple[Path, float]]:
        """
        Split audio into chunks with unique naming.

        Args:
            audio_path: Path to audio file
            output_dir: Directory to save chunks

        Returns:
            List of (chunk_path, duration_seconds) tuples
        """
        logger.info(f"Loading audio file: {audio_path.name}")
        audio = AudioSegment.from_file(str(audio_path))

        duration_ms = len(audio)
        duration_minutes = duration_ms / 60000

        logger.info(f"Audio duration: {duration_minutes:.1f} minutes ({duration_ms/1000:.1f}s)")

        # Calculate number of chunks needed
        num_chunks = max(1, int(duration_ms / self.chunk_duration_ms) + 1)

        logger.info(f"Splitting into {num_chunks} chunks of ~{self.chunk_duration_ms/60000:.1f} minutes each")

        # Create unique session ID to avoid name collisions
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_hash = hashlib.md5(str(audio_path).encode()).hexdigest()[:8]
        session_id = f"{timestamp}_{file_hash}"

        output_dir.mkdir(parents=True, exist_ok=True)
        chunk_info = []

        for i in range(num_chunks):
            start_ms = i * self.chunk_duration_ms
            # Add overlap except for first chunk
            if i > 0:
                start_ms -= self.overlap_ms

            end_ms = min((i + 1) * self.chunk_duration_ms, duration_ms)

            chunk = audio[start_ms:end_ms]
            chunk_duration_s = (end_ms - start_ms) / 1000

            # Unique naming: sessionid_filename_chunk_NNN.mp3
            chunk_path = output_dir / f"{session_id}_{audio_path.stem}_chunk_{i:03d}.mp3"

            # Export as compressed MP3
            chunk.export(
                str(chunk_path),
                format="mp3",
                bitrate="32k",  # Lower bitrate for smaller files
                parameters=["-ar", "16000", "-ac", "1"]  # 16kHz mono
            )

            chunk_size_mb = chunk_path.stat().st_size / (1024 * 1024)
            logger.info(f"  Chunk {i+1}/{num_chunks}: {start_ms/60000:.1f}-{end_ms/60000:.1f} min ({chunk_duration_s:.1f}s, {chunk_size_mb:.1f} MB)")

            chunk_info.append((chunk_path, chunk_duration_s))

        return chunk_info

    def transcribe_chunk(self, chunk_path: Path, chunk_index: int, chunk_duration_s: float) -> Dict[str, Any]:
        """Transcribe a single chunk with rate limiting."""
        logger.info(f"Transcribing chunk {chunk_index}: {chunk_path.name} ({chunk_duration_s:.1f}s)")

        try:
            # Wait for rate limit if needed
            self.rate_limiter.log_status()

            can_proceed = self.rate_limiter.wait_if_needed(
                audio_duration_seconds=chunk_duration_s,
                max_wait=3600  # Wait up to 1 hour
            )

            if not can_proceed:
                logger.error(f"✗ Chunk {chunk_index} skipped: Rate limit wait exceeded")
                return {
                    'index': chunk_index,
                    'success': False,
                    'error': 'Rate limit wait timeout'
                }

            # Make the API request
            result = self.transcriber.transcribe(
                str(chunk_path),
                response_format="verbose_json",
                cleanup_compressed=True
            )

            # Record the request
            if result['success']:
                self.rate_limiter.record_request(chunk_duration_s)
                logger.info(f"✓ Chunk {chunk_index} completed")
                return {
                    'index': chunk_index,
                    'success': True,
                    'data': result['transcription_data'],
                    'text': result['transcription']
                }
            else:
                logger.error(f"✗ Chunk {chunk_index} failed: {result.get('error')}")
                return {
                    'index': chunk_index,
                    'success': False,
                    'error': result.get('error')
                }

        except Exception as e:
            logger.error(f"✗ Chunk {chunk_index} error: {e}")
            return {
                'index': chunk_index,
                'success': False,
                'error': str(e)
            }

    def merge_transcriptions(
        self,
        chunk_results: List[Dict[str, Any]],
        chunk_duration_ms: int
    ) -> Dict[str, Any]:
        """
        Merge chunk transcriptions into single result.

        Args:
            chunk_results: List of transcription results from chunks
            chunk_duration_ms: Duration of each chunk in milliseconds

        Returns:
            Merged transcription data
        """
        # Sort by chunk index
        chunk_results = sorted(chunk_results, key=lambda x: x['index'])

        # Combine text
        full_text = " ".join(r['text'] for r in chunk_results if r['success'])

        # Combine words with adjusted timestamps
        all_words = []
        for result in chunk_results:
            if not result['success']:
                continue

            chunk_idx = result['index']
            time_offset = chunk_idx * (chunk_duration_ms / 1000)

            words = result['data'].get('words', [])
            for word in words:
                # Adjust timestamps
                adjusted_word = word.copy()
                adjusted_word['start'] = word['start'] + time_offset
                adjusted_word['end'] = word['end'] + time_offset
                all_words.append(adjusted_word)

        return {
            'text': full_text,
            'words': all_words,
            'segments': []  # Could merge segments too if needed
        }

    def transcribe_large_file(
        self,
        audio_path: str,
        output_path: str = None,
        cleanup_chunks: bool = True
    ) -> Dict[str, Any]:
        """
        Transcribe large audio file by chunking.

        Args:
            audio_path: Path to audio file
            output_path: Optional output path for transcript
            cleanup_chunks: Whether to delete chunk files after processing

        Returns:
            Transcription result dictionary
        """
        audio_path = Path(audio_path)
        start_time = time.time()

        logger.info(f"Starting chunked transcription for: {audio_path.name}")

        # Create chunks directory
        chunks_dir = audio_path.parent / "chunks" / audio_path.stem

        # Chunk audio
        chunk_info = self.chunk_audio(audio_path, chunks_dir)

        # Transcribe chunks (sequential for max_workers=1, parallel otherwise)
        logger.info(f"Transcribing {len(chunk_info)} chunks (max {self.max_workers} workers)...")

        chunk_results = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self.transcribe_chunk, chunk_path, i, duration_s): i
                for i, (chunk_path, duration_s) in enumerate(chunk_info)
            }

            for future in as_completed(futures):
                result = future.result()
                chunk_results.append(result)

        # Check if all succeeded
        failed_chunks = [r for r in chunk_results if not r['success']]
        if failed_chunks:
            logger.error(f"Failed to transcribe {len(failed_chunks)} chunks")
            return {
                'success': False,
                'error': f"Failed to transcribe {len(failed_chunks)}/{len(chunk_info)} chunks"
            }

        # Merge results
        logger.info("Merging chunk transcriptions...")
        merged_data = self.merge_transcriptions(chunk_results, self.chunk_duration_ms)

        # Save output
        if output_path is None:
            output_path = audio_path.parent / f"{audio_path.stem}_transcript.txt"
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save text
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(merged_data['text'])

        # Save JSON
        json_path = output_path.parent / f"{audio_path.stem}_transcript_verbose.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(merged_data, f, indent=2)

        # Cleanup chunks
        if cleanup_chunks:
            logger.info("Cleaning up chunk files...")
            for chunk_path, _ in chunk_info:
                try:
                    chunk_path.unlink()
                except Exception as e:
                    logger.warning(f"Failed to delete chunk: {e}")

            # Try to remove chunks directory if empty
            try:
                chunks_dir.rmdir()
            except:
                pass

        processing_time = time.time() - start_time

        logger.info(f"✓ Transcription completed in {processing_time:.1f}s")
        logger.info(f"  Output: {output_path}")
        logger.info(f"  Words: {len(merged_data['words'])}")

        # Log final rate limiter status
        self.rate_limiter.log_status()

        return {
            'success': True,
            'transcription': merged_data['text'],
            'transcription_data': merged_data,
            'output_file': str(output_path),
            'processing_time': processing_time,
            'num_chunks': len(chunk_info),
            'model': 'whisper-large-v3'
        }


def main():
    """CLI interface."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Transcribe large audio files using chunking'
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
        '--chunk-minutes',
        type=int,
        default=10,
        help='Chunk duration in minutes (default: 10)'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=3,
        help='Number of parallel workers (default: 3)'
    )
    parser.add_argument(
        '--keep-chunks',
        action='store_true',
        help='Keep chunk files after processing'
    )

    args = parser.parse_args()

    transcriber = ChunkedGroqTranscriber(
        chunk_duration_minutes=args.chunk_minutes,
        max_workers=args.workers
    )

    result = transcriber.transcribe_large_file(
        args.audio,
        output_path=args.output,
        cleanup_chunks=not args.keep_chunks
    )

    if result['success']:
        print("\n✓ Transcription successful!")
        print(f"  Output: {result['output_file']}")
        print(f"  Chunks processed: {result['num_chunks']}")
        print(f"  Processing time: {result['processing_time']:.1f}s")
        return 0
    else:
        print(f"\n✗ Transcription failed: {result['error']}")
        return 1


if __name__ == "__main__":
    exit(main())
