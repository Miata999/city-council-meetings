"""
Audio extraction utility for city council meeting transcription pipeline.
Extracts audio from videos and creates test clips for benchmarking.
"""

import os
import subprocess
import argparse
from pathlib import Path
import tempfile
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_video_duration(video_path):
    """Get the duration of a video file in seconds."""
    try:
        cmd = [
            'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1', str(video_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except subprocess.CalledProcessError as e:
        logger.error(f"Error getting video duration: {e}")
        return None


def extract_audio_from_video(video_path, output_path, start_time=0, duration=None):
    """
    Extract audio from video file using FFmpeg.
    
    Args:
        video_path (str): Path to input video file
        output_path (str): Path for output audio file
        start_time (int): Start time in seconds (default: 0)
        duration (int): Duration in seconds (default: None for full video)
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    # Create output directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Build FFmpeg command
    cmd = [
        'ffmpeg', '-y',  # Overwrite output file
        '-i', str(video_path),
        '-ss', str(start_time),  # Start time
    ]
    
    if duration:
        cmd.extend(['-t', str(duration)])  # Duration
    
    # Audio settings for transcription: 16kHz mono FLAC
    cmd.extend([
        '-vn',  # No video
        '-acodec', 'flac',
        '-ar', '16000',  # Sample rate 16kHz
        '-ac', '1',  # Mono
        str(output_path)
    ])
    
    logger.info(f"Extracting audio from {video_path.name}")
    logger.info(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logger.info(f"Audio extracted successfully to {output_path}")
        return str(output_path)
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg error: {e.stderr}")
        raise


def create_test_clip(video_path, output_dir, duration_minutes=15, start_minute=5):
    """
    Create a test clip from a video for benchmarking.
    
    Args:
        video_path (str): Path to input video
        output_dir (str): Directory for output files
        duration_minutes (int): Duration of test clip in minutes
        start_minute (int): Start time in minutes (to skip intro/setup)
    
    Returns:
        dict: Paths to created video and audio files
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    # Check video duration
    total_duration = get_video_duration(video_path)
    if not total_duration:
        raise ValueError("Could not determine video duration")
    
    start_seconds = start_minute * 60
    duration_seconds = duration_minutes * 60
    
    if start_seconds + duration_seconds > total_duration:
        logger.warning(f"Requested clip duration exceeds video length. Adjusting...")
        duration_seconds = max(300, total_duration - start_seconds)  # Minimum 5 minutes
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate output filenames
    base_name = video_path.stem
    test_video_path = output_dir / f"{base_name}_test_{duration_minutes}min.mp4"
    test_audio_path = output_dir / f"{base_name}_test_{duration_minutes}min.flac"
    
    # Extract video clip
    logger.info(f"Creating {duration_minutes}-minute test clip starting at minute {start_minute}")
    
    video_cmd = [
        'ffmpeg', '-y',
        '-i', str(video_path),
        '-ss', str(start_seconds),
        '-t', str(duration_seconds),
        '-c', 'copy',  # Copy streams without re-encoding for speed
        str(test_video_path)
    ]
    
    logger.info("Extracting video clip...")
    subprocess.run(video_cmd, capture_output=True, check=True)
    
    # Extract audio from the clip
    logger.info("Extracting audio from clip...")
    extract_audio_from_video(test_video_path, test_audio_path)
    
    return {
        'video_path': str(test_video_path),
        'audio_path': str(test_audio_path),
        'duration_seconds': duration_seconds,
        'start_seconds': start_seconds
    }


def main():
    parser = argparse.ArgumentParser(description='Extract audio and create test clips from city council videos')
    parser.add_argument('--video', required=True, help='Path to input video file')
    parser.add_argument('--output-dir', default='./test_clips', help='Output directory for test clips')
    parser.add_argument('--duration', type=int, default=15, help='Duration in minutes for test clip')
    parser.add_argument('--start', type=int, default=5, help='Start time in minutes')
    parser.add_argument('--audio-only', action='store_true', help='Extract audio only (full video)')
    
    args = parser.parse_args()
    
    try:
        if args.audio_only:
            # Extract full audio
            video_path = Path(args.video)
            output_path = Path(args.output_dir) / f"{video_path.stem}_full.flac"
            extract_audio_from_video(args.video, output_path)
            print(f"Full audio extracted to: {output_path}")
        else:
            # Create test clip
            result = create_test_clip(
                args.video,
                args.output_dir,
                duration_minutes=args.duration,
                start_minute=args.start
            )
            print(f"Test clip created:")
            print(f"  Video: {result['video_path']}")
            print(f"  Audio: {result['audio_path']}")
            print(f"  Duration: {result['duration_seconds']:.1f} seconds")
            
    except Exception as e:
        logger.error(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
