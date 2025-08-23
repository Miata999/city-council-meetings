"""
Comprehensive video processing pipeline with diarization parameter sweep.

This script:
1. Finds video files in the data directory
2. Extracts audio from each video
3. Transcribes audio using Whisper
4. Runs diarization with multiple parameter combinations
5. Aligns transcription with diarization results
6. Generates comprehensive reports and comparisons
"""

import os
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse
from dataclasses import dataclass, asdict
import pandas as pd

from audio_extraction import extract_audio_from_video
from transcription_models import TranscriptionPipeline
from speaker_diarization import SpeakerDiarizationPipeline
from transcript_alignment import TranscriptAligner, ScriptGenerator
from diarization_parameter_sweep import DiarizationParameterSweep, DiarizationParameters
from config import CONFIG

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Complete pipeline result for a video with multiple diarization parameters."""
    video_path: str
    audio_path: str
    transcription_result: Dict
    diarization_results: Dict[str, Dict]  # param_key -> result
    alignment_results: Dict[str, Dict]    # param_key -> result
    processing_time: float
    audio_duration: float


class VideoPipelineSweep:
    """Complete video processing pipeline with diarization parameter sweep."""
    
    def __init__(self, max_ram_gb: float = None, hf_token: Optional[str] = None):
        self.max_ram_gb = max_ram_gb or CONFIG.system.max_ram_gb
        self.hf_token = hf_token or CONFIG.system.hf_token
        
        # Initialize components
        self.transcription_pipeline = TranscriptionPipeline(self.max_ram_gb)
        self.diarization_sweep = DiarizationParameterSweep(
            hf_token=self.hf_token,
            max_ram_gb=self.max_ram_gb
        )
        self.aligner = TranscriptAligner(method="hybrid")
        self.script_generator = ScriptGenerator(merge_same_speaker=True)
        
    def find_video_files(self, data_dir: str) -> List[Path]:
        """Find video files in the data directory."""
        data_path = Path(data_dir)
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v']
        
        video_files = []
        for ext in video_extensions:
            video_files.extend(data_path.rglob(f"*{ext}"))
            video_files.extend(data_path.rglob(f"*{ext.upper()}"))
        
        logger.info(f"Found {len(video_files)} video files in {data_dir}")
        return sorted(video_files)
    
    def extract_audio(self, video_path: Path, output_dir: Path) -> Path:
        """Extract audio from video file."""
        audio_path = output_dir / f"{video_path.stem}_audio.flac"
        
        if audio_path.exists():
            logger.info(f"Audio already exists: {audio_path}")
            return audio_path
        
        logger.info(f"Extracting audio from {video_path.name}")
        extract_audio_from_video(str(video_path), str(audio_path))
        return audio_path
    
    def transcribe_audio(self, audio_path: Path) -> Dict:
        """Transcribe audio using Whisper."""
        logger.info(f"Transcribing audio: {audio_path.name}")
        
        result = self.transcription_pipeline.transcribe(str(audio_path), "whisper")
        
        # Convert to dict for serialization
        return {
            "segments": [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "confidence": seg.confidence
                }
                for seg in result.segments
            ],
            "full_text": result.full_text,
            "model_name": result.model_name,
            "processing_time": result.processing_time,
            "audio_duration": result.audio_duration,
            "memory_peak": result.memory_peak,
            "chunked": result.chunked,
            "chunk_count": result.chunk_count
        }
    
    def run_diarization_sweep(self, audio_path: Path, max_combinations: int = None) -> Dict[str, Dict]:
        """Run diarization with multiple parameter combinations."""
        logger.info(f"Running diarization sweep on {audio_path.name}")
        
        # Create parameter grid
        param_grid = self.diarization_sweep.create_parameter_grid()
        
        if max_combinations and len(param_grid) > max_combinations:
            logger.info(f"Limiting to {max_combinations} parameter combinations")
            param_grid = param_grid[:max_combinations]
        
        results = {}
        
        for i, params in enumerate(param_grid):
            try:
                logger.info(f"Testing diarization parameters {i+1}/{len(param_grid)}")
                
                # Create parameter key for identification
                param_key = f"param_{i:03d}"
                
                # Run diarization with these parameters
                sweep_result = self.diarization_sweep.evaluate_parameters(str(audio_path), params)
                
                # Convert to dict for serialization
                results[param_key] = {
                    "parameters": asdict(params),
                    "diarization": {
                        "segments": [
                            {
                                "start": seg.start,
                                "end": seg.end,
                                "speaker": seg.speaker,
                                "confidence": seg.confidence
                            }
                            for seg in sweep_result.diarization_result.segments
                        ],
                        "speakers": sweep_result.diarization_result.speakers,
                        "total_speech_time": sweep_result.diarization_result.total_speech_time,
                        "num_speaker_changes": sweep_result.diarization_result.num_speaker_changes,
                        "processing_time": sweep_result.diarization_result.processing_time,
                        "audio_duration": sweep_result.diarization_result.audio_duration,
                        "memory_peak": sweep_result.diarization_result.memory_peak
                    },
                    "quality_metrics": sweep_result.quality_metrics
                }
                
            except Exception as e:
                logger.error(f"Error with diarization parameters {i}: {e}")
                continue
        
        logger.info(f"Completed diarization sweep with {len(results)} successful combinations")
        return results
    
    def align_transcription_diarization(self, transcription_result: Dict, 
                                      diarization_results: Dict[str, Dict]) -> Dict[str, Dict]:
        """Align transcription with each diarization result."""
        logger.info("Aligning transcription with diarization results")
        
        alignment_results = {}
        
        for param_key, diarization_result in diarization_results.items():
            try:
                # Create alignment result
                alignment_result = self.aligner.align(
                    transcription_result, 
                    diarization_result["diarization"]
                )
                
                # Convert to dict for serialization
                alignment_results[param_key] = {
                    "segments": [
                        {
                            "start": seg.start,
                            "end": seg.end,
                            "speaker": seg.speaker,
                            "text": seg.text,
                            "confidence": seg.confidence
                        }
                        for seg in alignment_result.segments
                    ],
                    "alignment_accuracy": alignment_result.alignment_accuracy,
                    "aligned_segments": len(alignment_result.segments)
                }
                
            except Exception as e:
                logger.error(f"Error aligning {param_key}: {e}")
                continue
        
        return alignment_results
    
    def process_video(self, video_path: Path, output_dir: Path, 
                     max_diarization_combinations: int = None) -> PipelineResult:
        """Process a single video through the complete pipeline."""
        start_time = time.time()
        
        logger.info(f"Processing video: {video_path.name}")
        
        # Create output subdirectories
        video_output_dir = output_dir / video_path.stem
        video_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Step 1: Extract audio
        audio_path = self.extract_audio(video_path, video_output_dir)
        
        # Step 2: Transcribe audio
        transcription_result = self.transcribe_audio(audio_path)
        
        # Step 3: Run diarization sweep
        diarization_results = self.run_diarization_sweep(
            audio_path, 
            max_combinations=max_diarization_combinations
        )
        
        # Step 4: Align transcription with diarization
        alignment_results = self.align_transcription_diarization(
            transcription_result, 
            diarization_results
        )
        
        # Calculate total processing time
        total_time = time.time() - start_time
        
        # Create pipeline result
        pipeline_result = PipelineResult(
            video_path=str(video_path),
            audio_path=str(audio_path),
            transcription_result=transcription_result,
            diarization_results=diarization_results,
            alignment_results=alignment_results,
            processing_time=total_time,
            audio_duration=transcription_result["audio_duration"]
        )
        
        # Save results
        self.save_pipeline_results(pipeline_result, video_output_dir)
        
        return pipeline_result
    
    def save_pipeline_results(self, result: PipelineResult, output_dir: Path):
        """Save all pipeline results to files."""
        logger.info(f"Saving results to {output_dir}")
        
        # Save transcription
        with open(output_dir / "transcription.json", 'w') as f:
            json.dump(result.transcription_result, f, indent=2)
        
        # Save diarization results
        with open(output_dir / "diarization_results.json", 'w') as f:
            json.dump(result.diarization_results, f, indent=2)
        
        # Save alignment results
        with open(output_dir / "alignment_results.json", 'w') as f:
            json.dump(result.alignment_results, f, indent=2)
        
        # Generate scripts for each parameter combination
        scripts_dir = output_dir / "scripts"
        scripts_dir.mkdir(exist_ok=True)
        
        for param_key, alignment_result in result.alignment_results.items():
            script_dir = scripts_dir / param_key
            script_dir.mkdir(exist_ok=True)
            
            # Generate script
            self.script_generator.save_script(
                alignment_result,
                str(script_dir),
                filename_prefix=f"transcript_{param_key}"
            )
        
        # Generate summary report
        self.generate_video_summary(result, output_dir)
    
    def generate_video_summary(self, result: PipelineResult, output_dir: Path):
        """Generate summary report for a single video."""
        summary_path = output_dir / "pipeline_summary.txt"
        
        with open(summary_path, 'w') as f:
            f.write(f"VIDEO PIPELINE SUMMARY\n")
            f.write(f"====================\n\n")
            f.write(f"Video: {Path(result.video_path).name}\n")
            f.write(f"Audio Duration: {result.audio_duration:.1f}s\n")
            f.write(f"Total Processing Time: {result.processing_time:.1f}s\n")
            f.write(f"Speed Factor: {result.audio_duration / result.processing_time:.2f}x\n\n")
            
            # Transcription info
            f.write(f"TRANSCRIPTION:\n")
            f.write(f"  Model: {result.transcription_result['model_name']}\n")
            f.write(f"  Processing Time: {result.transcription_result['processing_time']:.1f}s\n")
            f.write(f"  Segments: {len(result.transcription_result['segments'])}\n")
            f.write(f"  Memory Peak: {result.transcription_result['memory_peak']:.2f}GB\n\n")
            
            # Diarization results
            f.write(f"DIARIZATION PARAMETER SWEEP:\n")
            f.write(f"  Combinations Tested: {len(result.diarization_results)}\n")
            
            # Find best diarization by quality score
            best_quality = 0
            best_param_key = None
            
            for param_key, diarization_result in result.diarization_results.items():
                quality_score = diarization_result["quality_metrics"]["quality_score"]
                if quality_score > best_quality:
                    best_quality = quality_score
                    best_param_key = param_key
            
            if best_param_key:
                best_result = result.diarization_results[best_param_key]
                f.write(f"  Best Quality Score: {best_quality:.3f} ({best_param_key})\n")
                f.write(f"  Best Speakers: {len(best_result['diarization']['speakers'])}\n")
                f.write(f"  Best Segments: {len(best_result['diarization']['segments'])}\n\n")
            
            # Alignment results
            f.write(f"ALIGNMENT RESULTS:\n")
            f.write(f"  Successful Alignments: {len(result.alignment_results)}\n")
            
            if result.alignment_results:
                avg_accuracy = sum(
                    result.alignment_results[param_key]["alignment_accuracy"]
                    for param_key in result.alignment_results
                ) / len(result.alignment_results)
                f.write(f"  Average Alignment Accuracy: {avg_accuracy:.2%}\n")
    
    def run_pipeline_sweep(self, data_dir: str, output_dir: str, 
                          max_videos: int = None, max_diarization_combinations: int = None) -> pd.DataFrame:
        """Run the complete pipeline sweep on multiple videos."""
        logger.info(f"Starting pipeline sweep on {data_dir}")
        
        # Find video files
        video_files = self.find_video_files(data_dir)
        
        if max_videos:
            video_files = video_files[:max_videos]
        
        if not video_files:
            raise ValueError(f"No video files found in {data_dir}")
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        all_results = []
        
        for i, video_path in enumerate(video_files):
            logger.info(f"Processing video {i+1}/{len(video_files)}: {video_path.name}")
            
            try:
                # Process video
                result = self.process_video(
                    video_path, 
                    output_path, 
                    max_diarization_combinations
                )
                
                # Add to results
                all_results.append(result)
                
            except Exception as e:
                logger.error(f"Error processing {video_path.name}: {e}")
                continue
        
        # Generate combined summary
        self.generate_combined_summary(all_results, output_path)
        
        logger.info(f"Pipeline sweep completed. Processed {len(all_results)} videos.")
        return all_results
    
    def generate_combined_summary(self, results: List[PipelineResult], output_dir: Path):
        """Generate combined summary report for all videos."""
        summary_path = output_dir / "combined_summary.txt"
        
        with open(summary_path, 'w') as f:
            f.write(f"COMBINED PIPELINE SWEEP SUMMARY\n")
            f.write(f"==============================\n\n")
            f.write(f"Videos Processed: {len(results)}\n")
            
            if not results:
                return
            
            # Overall statistics
            total_processing_time = sum(r.processing_time for r in results)
            total_audio_duration = sum(r.audio_duration for r in results)
            
            f.write(f"Total Audio Duration: {total_audio_duration:.1f}s\n")
            f.write(f"Total Processing Time: {total_processing_time:.1f}s\n")
            f.write(f"Overall Speed Factor: {total_audio_duration / total_processing_time:.2f}x\n\n")
            
            # Best parameters across all videos
            f.write(f"BEST DIARIZATION PARAMETERS (across all videos):\n")
            
            # Collect all quality scores
            all_quality_scores = []
            for result in results:
                for param_key, diarization_result in result.diarization_results.items():
                    quality_score = diarization_result["quality_metrics"]["quality_score"]
                    all_quality_scores.append({
                        "video": Path(result.video_path).name,
                        "param_key": param_key,
                        "quality_score": quality_score,
                        "parameters": diarization_result["parameters"]
                    })
            
            if all_quality_scores:
                # Find best overall
                best_overall = max(all_quality_scores, key=lambda x: x["quality_score"])
                f.write(f"  Best Overall: {best_overall['param_key']} (score: {best_overall['quality_score']:.3f})\n")
                f.write(f"  Video: {best_overall['video']}\n")
                f.write(f"  Clustering Threshold: {best_overall['parameters']['clustering_threshold']:.3f}\n")
                f.write(f"  Min Speakers: {best_overall['parameters']['min_speakers']}\n")
                f.write(f"  Max Speakers: {best_overall['parameters']['max_speakers']}\n\n")
            
            # Recommendations
            f.write(f"RECOMMENDATIONS:\n")
            f.write(f"1. Use the best parameter combination for your specific use case\n")
            f.write(f"2. Consider video-specific characteristics (speaker count, audio quality)\n")
            f.write(f"3. Balance quality vs processing time based on your requirements\n")


def main():
    """CLI for running the complete video pipeline sweep."""
    parser = argparse.ArgumentParser(description='Run complete video pipeline with diarization sweep')
    parser.add_argument('--data-dir', default='./data', help='Directory containing video files')
    parser.add_argument('--output-dir', default='./pipeline_sweep_results', help='Output directory')
    parser.add_argument('--max-videos', type=int, help='Maximum number of videos to process')
    parser.add_argument('--max-diarization-combinations', type=int, default=20, 
                       help='Maximum diarization parameter combinations to test')
    parser.add_argument('--hf-token', help='Hugging Face token')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = VideoPipelineSweep(hf_token=args.hf_token)
    
    try:
        # Run pipeline sweep
        results = pipeline.run_pipeline_sweep(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            max_videos=args.max_videos,
            max_diarization_combinations=args.max_diarization_combinations
        )
        
        print(f"Pipeline sweep completed!")
        print(f"Results saved to: {args.output_dir}")
        print(f"Processed {len(results)} videos")
        
    except Exception as e:
        logger.error(f"Pipeline sweep failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
