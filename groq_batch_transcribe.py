#!/usr/bin/env python3
"""
Batch transcription script for large audio files using Groq API.
Automatically chunks audio files to stay under the 25MB limit.
"""

import os
import sys
import time
import logging
from pathlib import Path
from typing import List
from pydub import AudioSegment
from groq_transcription import GroqTranscriber

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_audio_duration(audio_file: Path) -> float:
    """Get audio duration in seconds."""
    audio = AudioSegment.from_file(str(audio_file))
    return len(audio) / 1000.0  # Convert ms to seconds


def chunk_audio_file(audio_file: Path, chunk_duration_minutes: int = 10,
                     output_dir: Path = None) -> List[Path]:
    """
    Split audio file into chunks of specified duration.

    Args:
        audio_file: Path to audio file to chunk
        chunk_duration_minutes: Duration of each chunk in minutes
        output_dir: Directory to save chunks (default: same as input file)

    Returns:
        List of paths to chunk files
    """
    if output_dir is None:
        output_dir = audio_file.parent / "chunks"

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading audio file: {audio_file.name}")
    audio = AudioSegment.from_file(str(audio_file))

    chunk_duration_ms = chunk_duration_minutes * 60 * 1000
    total_duration_ms = len(audio)
    num_chunks = (total_duration_ms + chunk_duration_ms - 1) // chunk_duration_ms

    logger.info(f"Splitting {audio_file.name} into {num_chunks} chunks of ~{chunk_duration_minutes} minutes each")

    chunk_files = []
    for i in range(num_chunks):
        start_ms = i * chunk_duration_ms
        end_ms = min((i + 1) * chunk_duration_ms, total_duration_ms)

        chunk = audio[start_ms:end_ms]
        chunk_file = output_dir / f"{audio_file.stem}_chunk_{i+1:03d}.mp3"

        logger.info(f"Exporting chunk {i+1}/{num_chunks}: {chunk_file.name}")
        chunk.export(
            str(chunk_file),
            format="mp3",
            bitrate="64k"
        )
        chunk_files.append(chunk_file)

    return chunk_files


def transcribe_audio_file_with_chunking(audio_file: Path, output_file: Path,
                                        chunk_duration_minutes: int = 10,
                                        cleanup_chunks: bool = True) -> bool:
    """
    Transcribe a large audio file by chunking it first.

    Args:
        audio_file: Path to audio file
        output_file: Path for output transcript
        chunk_duration_minutes: Duration of each chunk in minutes
        cleanup_chunks: Whether to delete chunks after transcription

    Returns:
        True if successful, False otherwise
    """
    transcriber = GroqTranscriber()

    # Check file size
    file_size_mb = audio_file.stat().st_size / (1024 * 1024)
    logger.info(f"Processing {audio_file.name} ({file_size_mb:.1f} MB)")

    # If file is small enough, transcribe directly
    if file_size_mb < 20:  # Leave some margin
        logger.info("File is small enough, transcribing directly...")
        result = transcriber.transcribe(str(audio_file), str(output_file))
        return result['success']

    # Otherwise, chunk and transcribe
    logger.info(f"File is too large, chunking into {chunk_duration_minutes}-minute segments...")
    chunk_dir = audio_file.parent / "chunks" / audio_file.stem

    try:
        # Create chunks
        chunk_files = chunk_audio_file(audio_file, chunk_duration_minutes, chunk_dir)

        # Transcribe each chunk
        all_transcripts = []
        for i, chunk_file in enumerate(chunk_files, 1):
            logger.info(f"Transcribing chunk {i}/{len(chunk_files)}: {chunk_file.name}")

            chunk_output = chunk_file.parent / f"{chunk_file.stem}_transcript.txt"
            result = transcriber.transcribe(
                str(chunk_file),
                str(chunk_output),
                cleanup_compressed=True
            )

            if result['success']:
                all_transcripts.append(result['transcription'])
                logger.info(f"✓ Chunk {i}/{len(chunk_files)} completed")
            else:
                logger.error(f"✗ Failed to transcribe chunk {i}")
                return False

            # Delay to respect rate limits:
            # Groq limits: 7,200 seconds per hour, 28,800 seconds per day
            # For a 10-minute chunk (600 seconds), wait 30 seconds to stay well under limits
            # This gives us ~20 chunks per hour, or ~2 hours of audio per hour of processing
            if i < len(chunk_files):
                delay = 30
                logger.info(f"Waiting {delay} seconds before next chunk (rate limit protection)...")
                time.sleep(delay)

        # Combine all transcripts
        logger.info(f"Combining {len(all_transcripts)} transcripts...")
        combined_transcript = "\n\n".join(all_transcripts)

        # Save combined transcript
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(combined_transcript)

        logger.info(f"✓ Complete transcript saved to: {output_file}")

        # Cleanup chunks if requested
        if cleanup_chunks:
            logger.info("Cleaning up chunk files...")
            for chunk_file in chunk_files:
                chunk_file.unlink(missing_ok=True)
                # Also delete chunk transcripts
                chunk_transcript = chunk_file.parent / f"{chunk_file.stem}_transcript.txt"
                chunk_transcript.unlink(missing_ok=True)

            # Try to remove chunk directory if empty
            try:
                chunk_dir.rmdir()
            except:
                pass

        return True

    except Exception as e:
        logger.error(f"Error during chunked transcription: {e}")
        return False


def batch_transcribe_directory(input_dir: Path, output_dir: Path,
                               pattern: str = "*.flac",
                               chunk_duration_minutes: int = 10):
    """
    Transcribe all audio files in a directory.

    Args:
        input_dir: Directory containing audio files
        output_dir: Directory for output transcripts
        pattern: Glob pattern for audio files
        chunk_duration_minutes: Duration of each chunk in minutes
    """
    audio_files = sorted(input_dir.glob(pattern))

    if not audio_files:
        logger.error(f"No files matching '{pattern}' found in {input_dir}")
        return

    logger.info(f"Found {len(audio_files)} audio files to process")

    output_dir.mkdir(parents=True, exist_ok=True)

    successful = 0
    failed = 0

    for audio_file in audio_files:
        output_file = output_dir / f"{audio_file.stem}_transcript.txt"

        logger.info(f"\n{'='*60}")
        logger.info(f"Processing: {audio_file.name}")
        logger.info(f"{'='*60}")

        success = transcribe_audio_file_with_chunking(
            audio_file,
            output_file,
            chunk_duration_minutes=chunk_duration_minutes
        )

        if success:
            successful += 1
            logger.info(f"✓ Successfully transcribed {audio_file.name}")
        else:
            failed += 1
            logger.error(f"✗ Failed to transcribe {audio_file.name}")

    logger.info(f"\n{'='*60}")
    logger.info(f"Batch transcription complete!")
    logger.info(f"Successful: {successful}, Failed: {failed}")
    logger.info(f"{'='*60}")


def main():
    """Main entry point for batch transcription."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Batch transcribe audio files using Groq API with automatic chunking'
    )
    parser.add_argument(
        '--input-dir',
        required=True,
        help='Directory containing audio files'
    )
    parser.add_argument(
        '--output-dir',
        required=True,
        help='Directory for output transcripts'
    )
    parser.add_argument(
        '--pattern',
        default='*.flac',
        help='Glob pattern for audio files (default: *.flac)'
    )
    parser.add_argument(
        '--chunk-minutes',
        type=int,
        default=10,
        help='Duration of each chunk in minutes (default: 10)'
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return 1

    batch_transcribe_directory(
        input_dir,
        output_dir,
        pattern=args.pattern,
        chunk_duration_minutes=args.chunk_minutes
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
