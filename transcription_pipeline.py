"""
Complete transcription pipeline for city council meetings.
Combines audio extraction, transcription, speaker diarization, and alignment.
"""

import os
import time
import logging
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple
import json
import gc

# Import our modules
from audio_extraction import create_test_clip, extract_audio_from_video
from transcription_models import TranscriptionPipeline, ResourceMonitor
from speaker_diarization import SpeakerDiarizationPipeline
from transcript_alignment import TranscriptAligner, ScriptGenerator
from config import CONFIG

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FullPipeline:
    """Complete pipeline for transcription and speaker diarization."""
    
    def __init__(self, max_ram_gb: float = 12.0, hf_token: Optional[str] = None):
        """
        Initialize the complete pipeline.
        
        Args:
            max_ram_gb: Maximum RAM usage before chunking
            hf_token: Hugging Face token for model access
        """
        # Pull defaults from env-driven config
        self.max_ram_gb = max_ram_gb if max_ram_gb is not None else CONFIG.system.max_ram_gb
        self.hf_token = hf_token or CONFIG.system.hf_token or os.getenv("HF_TOKEN")
        
        # Initialize components
        self.transcription_pipeline = TranscriptionPipeline(max_ram_gb)
        self.diarization_pipeline = SpeakerDiarizationPipeline(
            max_ram_gb=max_ram_gb, 
            hf_token=self.hf_token
        )
        self.aligner = TranscriptAligner(method="hybrid")
        self.script_generator = ScriptGenerator(merge_same_speaker=True)
        
        # Performance tracking
        self.performance_metrics = {}
    
    def process_video(self, video_path: str, output_dir: str, 
                     models: list = None, extract_clip: bool = False,
                     clip_duration: int = 15, clip_start: int = 5) -> Dict:
        """
        Process a complete video through the pipeline.
        
        Args:
            video_path: Path to input video
            output_dir: Directory for all outputs
            models: List of transcription models to use ['whisper', 'parakeet']
            extract_clip: Whether to extract a test clip first
            clip_duration: Duration of test clip in minutes
            clip_start: Start time for test clip in minutes
            
        Returns:
            Dictionary with results and performance metrics
        """
        if models is None:
            models = ['whisper', 'parakeet']
        
        start_time = time.time()
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Starting pipeline processing for: {video_path.name}")
        logger.info(f"Models to test: {models}")
        
        # Step 1: Extract audio (and optionally create test clip)
        logger.info("Step 1: Audio extraction")
        step1_start = time.time()
        
        if extract_clip:
            logger.info(f"Extracting {clip_duration}-minute test clip starting at minute {clip_start}")
            clip_result = create_test_clip(
                video_path, 
                output_dir / "clips",
                duration_minutes=clip_duration,
                start_minute=clip_start
            )
            audio_path = clip_result['audio_path']
            actual_duration = clip_result['duration_seconds']
        else:
            logger.info("Extracting full audio")
            audio_path = output_dir / f"{video_path.stem}_audio.flac"
            extract_audio_from_video(video_path, audio_path)
            
            # Get duration for metrics
            import torchaudio
            audio_info = torchaudio.info(str(audio_path))
            actual_duration = audio_info.num_frames / audio_info.sample_rate
        
        step1_time = time.time() - step1_start
        logger.info(f"Audio extraction completed in {step1_time:.1f}s")
        
        # Step 2: Speaker diarization (run once, use for all transcription models)
        logger.info("Step 2: Speaker diarization")
        step2_start = time.time()
        
        diarization_result = self.diarization_pipeline.diarize_audio(
            audio_path,
            min_speakers=CONFIG.diarization.min_speakers,
            max_speakers=CONFIG.diarization.max_speakers
        )
        
        # Save diarization results
        diarization_dir = output_dir / "diarization"
        self.diarization_pipeline.save_diarization_result(diarization_result, diarization_dir)
        
        step2_time = time.time() - step2_start
        logger.info(f"Speaker diarization completed in {step2_time:.1f}s")
        
        # Step 3: Transcription with each model
        logger.info("Step 3: Transcription")
        transcription_results = {}
        
        for model in models:
            logger.info(f"Testing {model} model...")
            step3_start = time.time()
            
            # Clear memory before each model
            gc.collect()
            
            try:
                transcription_result = self.transcription_pipeline.transcribe(audio_path, model)
                transcription_results[model] = transcription_result
                
                # Save transcription results
                model_dir = output_dir / "transcription" / model
                self.transcription_pipeline.save_results(transcription_result, model_dir)
                
                step3_time = time.time() - step3_start
                logger.info(f"{model} transcription completed in {step3_time:.1f}s")
                
            except Exception as e:
                logger.error(f"Error with {model} model: {e}")
                step3_time = 0
            
            # Store individual timing
            self.performance_metrics[f"{model}_transcription_time"] = step3_time
        
        # Step 4: Alignment and script generation
        logger.info("Step 4: Alignment and script generation")
        step4_start = time.time()
        
        alignment_results = {}
        for model, transcription_result in transcription_results.items():
            logger.info(f"Aligning {model} transcription with diarization...")
            
            try:
                alignment_result = self.aligner.align(transcription_result, diarization_result)
                alignment_results[model] = alignment_result
                
                # Generate and save scripts
                script_dir = output_dir / "scripts" / model
                self.script_generator.save_script(
                    alignment_result, 
                    script_dir,
                    filename_prefix=f"{video_path.stem}_{model}_transcript"
                )
                
                logger.info(f"{model} alignment completed - accuracy: {alignment_result.alignment_accuracy:.2%}")
                
            except Exception as e:
                logger.error(f"Error aligning {model} results: {e}")
        
        step4_time = time.time() - step4_start
        logger.info(f"Alignment and script generation completed in {step4_time:.1f}s")
        
        # Calculate total processing time
        total_time = time.time() - start_time
        
        # Compile performance metrics
        self.performance_metrics.update({
            'audio_extraction_time': step1_time,
            'diarization_time': step2_time,
            'alignment_time': step4_time,
            'total_processing_time': total_time,
            'audio_duration': actual_duration,
            'speed_factor_overall': actual_duration / total_time,
            'diarization_speakers': len(diarization_result.speakers),
            'diarization_segments': len(diarization_result.segments)
        })
        
        # Add transcription metrics
        for model, result in transcription_results.items():
            self.performance_metrics.update({
                f'{model}_memory_peak': result.memory_peak,
                f'{model}_chunked': result.chunked,
                f'{model}_chunk_count': result.chunk_count,
                f'{model}_speed_factor': result.audio_duration / result.processing_time
            })
        
        # Add alignment metrics
        for model, result in alignment_results.items():
            self.performance_metrics.update({
                f'{model}_alignment_accuracy': result.alignment_accuracy,
                f'{model}_aligned_segments': len(result.segments)
            })
        
        # Save performance report
        self._save_performance_report(output_dir, video_path.stem)
        
        logger.info(f"Pipeline completed in {total_time:.1f}s (speed factor: {actual_duration/total_time:.2f}x)")
        
        return {
            'transcription_results': transcription_results,
            'diarization_result': diarization_result,
            'alignment_results': alignment_results,
            'performance_metrics': self.performance_metrics,
            'audio_path': str(audio_path),
            'output_dir': str(output_dir)
        }
    
    def compare_models(self, video_path: str, output_dir: str,
                      extract_clip: bool = True, clip_duration: int = 15,
                      clip_start: int = 5) -> Dict:
        """
        Compare transcription models on the same audio.
        
        Args:
            video_path: Path to input video
            output_dir: Directory for outputs
            extract_clip: Whether to use a test clip
            clip_duration: Duration of test clip in minutes
            clip_start: Start time for test clip in minutes
        """
        logger.info("Starting model comparison")
        
        results = self.process_video(
            video_path=video_path,
            output_dir=output_dir,
            models=['whisper', 'parakeet'],
            extract_clip=extract_clip,
            clip_duration=clip_duration,
            clip_start=clip_start
        )
        
        # Generate comparison report
        self._generate_comparison_report(results, output_dir)
        
        return results
    
    def _save_performance_report(self, output_dir: Path, video_name: str):
        """Save detailed performance report."""
        report_path = output_dir / "performance_report.json"
        
        with open(report_path, 'w') as f:
            json.dump(self.performance_metrics, f, indent=2)
        
        # Human-readable report
        report_txt_path = output_dir / "performance_report.txt"
        with open(report_txt_path, 'w') as f:
            f.write(f"TRANSCRIPTION PIPELINE PERFORMANCE REPORT\n")
            f.write(f"Video: {video_name}\n")
            f.write("=" * 50 + "\n\n")
            
            # Overall metrics
            f.write("OVERALL PERFORMANCE:\n")
            f.write(f"Audio Duration: {self.performance_metrics['audio_duration']:.1f}s\n")
            f.write(f"Total Processing Time: {self.performance_metrics['total_processing_time']:.1f}s\n")
            f.write(f"Overall Speed Factor: {self.performance_metrics['speed_factor_overall']:.2f}x\n\n")
            
            # Step-by-step timing
            f.write("STEP TIMING:\n")
            f.write(f"1. Audio Extraction: {self.performance_metrics['audio_extraction_time']:.1f}s\n")
            f.write(f"2. Speaker Diarization: {self.performance_metrics['diarization_time']:.1f}s\n")
            
            # Transcription timing
            for model in ['whisper', 'parakeet']:
                if f'{model}_transcription_time' in self.performance_metrics:
                    f.write(f"3. {model.title()} Transcription: {self.performance_metrics[f'{model}_transcription_time']:.1f}s\n")
            
            f.write(f"4. Alignment: {self.performance_metrics['alignment_time']:.1f}s\n\n")
            
            # Diarization results
            f.write("SPEAKER DIARIZATION:\n")
            f.write(f"Speakers Detected: {self.performance_metrics['diarization_speakers']}\n")
            f.write(f"Speaker Segments: {self.performance_metrics['diarization_segments']}\n\n")
            
            # Model comparison
            f.write("MODEL COMPARISON:\n")
            for model in ['whisper', 'parakeet']:
                if f'{model}_speed_factor' in self.performance_metrics:
                    f.write(f"\n{model.upper()}:\n")
                    f.write(f"  Speed Factor: {self.performance_metrics[f'{model}_speed_factor']:.2f}x\n")
                    f.write(f"  Peak Memory: {self.performance_metrics[f'{model}_memory_peak']:.2f}GB\n")
                    f.write(f"  Used Chunking: {self.performance_metrics[f'{model}_chunked']}\n")
                    f.write(f"  Chunks: {self.performance_metrics[f'{model}_chunk_count']}\n")
                    if f'{model}_alignment_accuracy' in self.performance_metrics:
                        f.write(f"  Alignment Accuracy: {self.performance_metrics[f'{model}_alignment_accuracy']:.2%}\n")
        
        logger.info(f"Performance report saved to {output_dir}")
    
    def _generate_comparison_report(self, results: Dict, output_dir: Path):
        """Generate detailed comparison report between models."""
        comparison_path = output_dir / "model_comparison.txt"
        
        with open(comparison_path, 'w') as f:
            f.write("TRANSCRIPTION MODEL COMPARISON REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            metrics = self.performance_metrics
            
            # Performance comparison
            f.write("PERFORMANCE COMPARISON:\n")
            f.write("-" * 30 + "\n")
            
            models = ['whisper', 'parakeet']
            for metric in ['speed_factor', 'memory_peak', 'alignment_accuracy']:
                f.write(f"\n{metric.replace('_', ' ').title()}:\n")
                for model in models:
                    key = f'{model}_{metric}'
                    if key in metrics:
                        value = metrics[key]
                        if 'factor' in metric:
                            f.write(f"  {model.title()}: {value:.2f}x\n")
                        elif 'memory' in metric:
                            f.write(f"  {model.title()}: {value:.2f}GB\n")
                        elif 'accuracy' in metric:
                            f.write(f"  {model.title()}: {value:.2%}\n")
            
            # Recommendations
            f.write(f"\nRECOMMENDATIONS:\n")
            f.write("-" * 20 + "\n")
            
            # Speed comparison
            whisper_speed = metrics.get('whisper_speed_factor', 0)
            parakeet_speed = metrics.get('parakeet_speed_factor', 0)
            
            if whisper_speed > parakeet_speed:
                f.write("• Whisper is faster for processing\n")
            else:
                f.write("• Parakeet is faster for processing\n")
            
            # Memory comparison
            whisper_memory = metrics.get('whisper_memory_peak', 0)
            parakeet_memory = metrics.get('parakeet_memory_peak', 0)
            
            if whisper_memory < parakeet_memory:
                f.write("• Whisper uses less memory\n")
            else:
                f.write("• Parakeet uses less memory\n")
            
            # Accuracy comparison
            whisper_accuracy = metrics.get('whisper_alignment_accuracy', 0)
            parakeet_accuracy = metrics.get('parakeet_alignment_accuracy', 0)
            
            if whisper_accuracy > parakeet_accuracy:
                f.write("• Whisper has better alignment accuracy\n")
            else:
                f.write("• Parakeet has better alignment accuracy\n")
            
            # Overall recommendation
            f.write(f"\nOVERALL RECOMMENDATION:\n")
            if whisper_speed > parakeet_speed and whisper_accuracy > parakeet_accuracy:
                f.write("• Use Whisper for production (faster and more accurate)\n")
            elif parakeet_speed > whisper_speed and parakeet_accuracy > whisper_accuracy:
                f.write("• Use Parakeet for production (faster and more accurate)\n")
            else:
                f.write("• Models show mixed performance - choose based on priority:\n")
                f.write("  - For speed: Use the faster model\n")
                f.write("  - For accuracy: Use the more accurate model\n")
                f.write("  - For memory efficiency: Use the lower memory model\n")
        
        logger.info(f"Comparison report saved to {comparison_path}")


def main():
    """Command-line interface for the transcription pipeline."""
    parser = argparse.ArgumentParser(
        description='Complete transcription pipeline for city council meetings'
    )
    
    # Input/output options
    parser.add_argument('--video', required=True, help='Path to input video file')
    parser.add_argument('--output-dir', default='./pipeline_results', help='Output directory')
    
    # Processing options
    parser.add_argument('--models', nargs='+', choices=['whisper', 'parakeet'], 
                       default=['whisper', 'parakeet'], help='Models to test')
    parser.add_argument('--extract-clip', action='store_true', 
                       help='Extract test clip instead of processing full video')
    parser.add_argument('--clip-duration', type=int, default=15, 
                       help='Test clip duration in minutes')
    parser.add_argument('--clip-start', type=int, default=5, 
                       help='Test clip start time in minutes')
    
    # System options
    parser.add_argument('--max-ram', type=float, default=12.0, 
                       help='Maximum RAM usage in GB')
    parser.add_argument('--hf-token', help='Hugging Face token')
    
    # Mode options
    parser.add_argument('--compare', action='store_true', 
                       help='Run model comparison')
    
    args = parser.parse_args()
    
    # Validate video file
    video_path = Path(args.video)
    if not video_path.exists():
        logger.error(f"Video file not found: {video_path}")
        return 1
    
    # Initialize pipeline
    try:
        pipeline = FullPipeline(
            max_ram_gb=args.max_ram,
            hf_token=args.hf_token
        )
        
        # Create output directory with video name
        output_base = Path(args.output_dir) / video_path.stem
        
        if args.compare:
            logger.info("Running model comparison mode")
            results = pipeline.compare_models(
                video_path=str(video_path),
                output_dir=str(output_base),
                extract_clip=args.extract_clip,
                clip_duration=args.clip_duration,
                clip_start=args.clip_start
            )
        else:
            logger.info("Running standard processing mode")
            results = pipeline.process_video(
                video_path=str(video_path),
                output_dir=str(output_base),
                models=args.models,
                extract_clip=args.extract_clip,
                clip_duration=args.clip_duration,
                clip_start=args.clip_start
            )
        
        print(f"\nPipeline completed successfully!")
        print(f"Results saved to: {output_base}")
        print(f"Total processing time: {results['performance_metrics']['total_processing_time']:.1f}s")
        
        # Print quick summary
        if 'whisper' in results['transcription_results']:
            whisper_accuracy = results['performance_metrics'].get('whisper_alignment_accuracy', 0)
            print(f"Whisper alignment accuracy: {whisper_accuracy:.2%}")
        
        if 'parakeet' in results['transcription_results']:
            parakeet_accuracy = results['performance_metrics'].get('parakeet_alignment_accuracy', 0)
            print(f"Parakeet alignment accuracy: {parakeet_accuracy:.2%}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
