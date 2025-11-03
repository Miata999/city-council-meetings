#!/usr/bin/env python3
"""
Process all videos in data_videos folder through the complete integrated pipeline.
Extracts audio, transcribes, diarizes, and aligns speakers.
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime
import json

# Import modules
from audio_extraction import extract_audio_from_video
from integrated_pipeline import IntegratedTranscriptionPipeline

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline_processing.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def process_video(
    video_path: Path,
    pipeline: IntegratedTranscriptionPipeline,
    audio_output_dir: Path,
    min_speakers: int = 2,
    max_speakers: int = 10,
    section_duration: float = 300
):
    """
    Process a single video through the complete pipeline.

    Args:
        video_path: Path to video file
        pipeline: Initialized IntegratedTranscriptionPipeline
        audio_output_dir: Directory to save extracted audio
        min_speakers: Minimum number of speakers
        max_speakers: Maximum number of speakers
        section_duration: Duration for sectioning transcript (seconds)
    """
    logger.info("="*80)
    logger.info(f"Processing: {video_path.name}")
    logger.info("="*80)

    try:
        # Step 1: Extract audio
        logger.info(f"Step 1: Extracting audio from video...")
        audio_output_dir.mkdir(parents=True, exist_ok=True)
        audio_path = audio_output_dir / f"{video_path.stem}.wav"

        if audio_path.exists():
            logger.info(f"Audio already exists: {audio_path}")
        else:
            success = extract_audio_from_video(
                str(video_path),
                str(audio_path)
            )
            if not success:
                logger.error(f"Failed to extract audio from {video_path.name}")
                return None
            logger.info(f"Audio extracted to: {audio_path}")

        # Step 2: Run integrated pipeline
        logger.info(f"Step 2: Running integrated transcription & diarization pipeline...")
        result = pipeline.process_audio(
            str(audio_path),
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            language="en",
            section_duration=section_duration
        )

        if result.success:
            logger.info("✓ Pipeline completed successfully!")
            logger.info(f"  Duration: {result.total_duration:.1f}s ({result.total_duration/60:.1f} minutes)")
            logger.info(f"  Processing Time: {result.processing_time:.1f}s")
            logger.info(f"  Speakers Detected: {result.num_speakers}")
            logger.info(f"  Aligned Segments: {result.num_segments}")
            logger.info(f"  Output Directory: {Path(result.output_files['summary']).parent}")

            return {
                "video": str(video_path),
                "audio": str(audio_path),
                "success": True,
                "duration": result.total_duration,
                "processing_time": result.processing_time,
                "num_speakers": result.num_speakers,
                "num_segments": result.num_segments,
                "output_files": result.output_files
            }
        else:
            logger.error(f"✗ Pipeline failed: {result.error}")
            return {
                "video": str(video_path),
                "audio": str(audio_path),
                "success": False,
                "error": result.error
            }

    except Exception as e:
        logger.error(f"✗ Error processing {video_path.name}: {e}", exc_info=True)
        return {
            "video": str(video_path),
            "success": False,
            "error": str(e)
        }


def main():
    """Process all videos in data_videos folder."""
    print("="*80)
    print("INTEGRATED VIDEO PROCESSING PIPELINE")
    print("="*80)
    print()

    # Configuration
    video_dir = Path("data_videos")
    audio_output_dir = Path("data_audio/extracted")
    pipeline_output_dir = Path("transcription_output")

    if not video_dir.exists():
        print(f"Error: Video directory not found: {video_dir}")
        return 1

    # Find all video files
    video_files = sorted(video_dir.glob("*.mp4")) + sorted(video_dir.glob("*.mkv"))

    if not video_files:
        print(f"No video files found in {video_dir}")
        return 1

    print(f"Found {len(video_files)} video files to process:")
    for i, vf in enumerate(video_files, 1):
        print(f"  {i}. {vf.name}")
    print()

    # Initialize pipeline
    print("Initializing pipeline components...")
    pipeline = IntegratedTranscriptionPipeline(
        output_dir=str(pipeline_output_dir),
        alignment_tolerance=0.3
    )
    print("Pipeline ready!\n")

    # Process each video
    results = []
    start_time = datetime.now()

    for i, video_path in enumerate(video_files, 1):
        print(f"\n{'='*80}")
        print(f"Processing video {i}/{len(video_files)}: {video_path.name}")
        print(f"{'='*80}\n")

        result = process_video(
            video_path,
            pipeline,
            audio_output_dir,
            min_speakers=2,
            max_speakers=10,
            section_duration=300  # 5-minute sections
        )

        if result:
            results.append(result)

        print()

    # Summary
    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds()

    print("\n" + "="*80)
    print("PROCESSING COMPLETE")
    print("="*80)
    print(f"Total videos processed: {len(results)}")
    print(f"Successful: {sum(1 for r in results if r['success'])}")
    print(f"Failed: {sum(1 for r in results if not r['success'])}")
    print(f"Total processing time: {total_time/60:.1f} minutes")
    print()

    # Show results
    print("Results Summary:")
    print("-"*80)
    for result in results:
        video_name = Path(result['video']).name
        if result['success']:
            print(f"✓ {video_name}")
            print(f"    Duration: {result['duration']/60:.1f} min")
            print(f"    Speakers: {result['num_speakers']}")
            print(f"    Segments: {result['num_segments']}")
            print(f"    Output: {Path(result['output_files']['summary']).parent}")
        else:
            print(f"✗ {video_name}")
            print(f"    Error: {result.get('error', 'Unknown error')}")
        print()

    # Save results to JSON
    results_file = Path("pipeline_results.json")
    with open(results_file, 'w') as f:
        json.dump({
            "timestamp": start_time.isoformat(),
            "total_time_seconds": total_time,
            "results": results
        }, f, indent=2)
    print(f"Detailed results saved to: {results_file}")

    return 0 if all(r['success'] for r in results) else 1


if __name__ == "__main__":
    exit(main())
