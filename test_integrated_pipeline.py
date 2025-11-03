#!/usr/bin/env python3
"""
Quick test script for the integrated pipeline.
Tests with a small audio file to verify the pipeline works.
"""

import logging
from integrated_pipeline import IntegratedTranscriptionPipeline

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def main():
    print("="*80)
    print("TESTING INTEGRATED TRANSCRIPTION PIPELINE")
    print("="*80)
    print()

    # Initialize pipeline
    print("Initializing pipeline...")
    pipeline = IntegratedTranscriptionPipeline(
        output_dir="./test_output",
        alignment_tolerance=0.3
    )

    # Test with small audio file
    audio_file = "test_audio.wav"

    print(f"\nProcessing: {audio_file}")
    print("-"*80)

    result = pipeline.process_audio(
        audio_file,
        min_speakers=2,
        max_speakers=5,
        language="en",
        section_duration=60  # 1-minute sections
    )

    print("\n" + "="*80)
    if result.success:
        print("SUCCESS!")
        print("="*80)
        print(f"Audio: {result.audio_file}")
        print(f"Duration: {result.total_duration:.1f}s")
        print(f"Processing Time: {result.processing_time:.1f}s")
        print(f"Speakers Detected: {result.num_speakers}")
        print(f"Aligned Segments: {result.num_segments}")
        print("\nOutput Files:")
        for file_type, file_path in result.output_files.items():
            print(f"  {file_type}: {file_path}")

        # Show first few segments
        print("\nFirst 3 aligned segments:")
        print("-"*80)
        for i, seg in enumerate(result.aligned_segments[:3]):
            print(f"[{seg.start:.2f}s - {seg.end:.2f}s] {seg.speaker}:")
            print(f"  {seg.text}")
            print()

    else:
        print("FAILED")
        print("="*80)
        print(f"Error: {result.error}")

    return 0 if result.success else 1

if __name__ == "__main__":
    exit(main())
