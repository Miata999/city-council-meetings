"""
Parameter sweep for optimizing pyannote speaker diarization accuracy.
Extends the existing speaker_diarization.py with systematic parameter testing.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import itertools
import pandas as pd

from speaker_diarization import SpeakerDiarizationPipeline, DiarizationResult
from config import CONFIG

logger = logging.getLogger(__name__)


@dataclass
class DiarizationParameters:
    """Parameter set for diarization testing."""
    clustering_threshold: float
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    num_speakers: Optional[int] = None
    min_duration_on: float = 0.0
    min_duration_off: float = 0.0
    segmentation_threshold: float = 0.5


@dataclass
class SweepResult:
    """Results from parameter sweep testing."""
    parameters: DiarizationParameters
    diarization_result: DiarizationResult
    quality_metrics: Dict[str, float]


class DiarizationParameterSweep:
    """Systematic parameter testing for diarization optimization."""
    
    def __init__(self, hf_token: Optional[str] = None, max_ram_gb: float = 12.0):
        self.hf_token = hf_token or CONFIG.system.hf_token
        self.max_ram_gb = max_ram_gb
        self.pipeline = None
        
    def create_parameter_grid(self, 
                            clustering_thresholds: List[float] = None,
                            speaker_configs: List[Dict] = None,
                            segmentation_params: List[Dict] = None) -> List[DiarizationParameters]:
        """
        Create a grid of parameters to test.
        
        Args:
            clustering_thresholds: List of clustering threshold values to test
            speaker_configs: List of speaker count configurations
            segmentation_params: List of segmentation parameter combinations
        """
        
        # Default parameter ranges optimized for city council meetings
        if clustering_thresholds is None:
            clustering_thresholds = [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]
        
        if speaker_configs is None:
            speaker_configs = [
                {"min_speakers": 2, "max_speakers": 6},   # Small council
                {"min_speakers": 3, "max_speakers": 8},   # Medium council
                {"min_speakers": 2, "max_speakers": 10},  # Large council
                {"num_speakers": 4},                      # If you know exact count
                {"num_speakers": 5},
                {"num_speakers": 6},
            ]
        
        if segmentation_params is None:
            segmentation_params = [
                {"min_duration_on": 0.0, "min_duration_off": 0.0, "segmentation_threshold": 0.5},
                {"min_duration_on": 0.1, "min_duration_off": 0.1, "segmentation_threshold": 0.5},
                {"min_duration_on": 0.2, "min_duration_off": 0.2, "segmentation_threshold": 0.5},
                {"min_duration_on": 0.0, "min_duration_off": 0.0, "segmentation_threshold": 0.6},
            ]
        
        # Create parameter combinations
        param_grid = []
        
        for clustering_thresh in clustering_thresholds:
            for speaker_config in speaker_configs:
                for seg_params in segmentation_params:
                    param_set = DiarizationParameters(
                        clustering_threshold=clustering_thresh,
                        min_speakers=speaker_config.get("min_speakers"),
                        max_speakers=speaker_config.get("max_speakers"),
                        num_speakers=speaker_config.get("num_speakers"),
                        min_duration_on=seg_params["min_duration_on"],
                        min_duration_off=seg_params["min_duration_off"],
                        segmentation_threshold=seg_params["segmentation_threshold"]
                    )
                    param_grid.append(param_set)
        
        logger.info(f"Created parameter grid with {len(param_grid)} combinations")
        return param_grid
    
    def apply_parameters(self, params: DiarizationParameters):
        """Apply parameter set to the diarization pipeline."""
        if self.pipeline is None:
            self.pipeline = SpeakerDiarizationPipeline(
                max_ram_gb=self.max_ram_gb,
                hf_token=self.hf_token
            )
            self.pipeline.load_pipeline()
        
        # Apply clustering threshold
        self.pipeline.pipeline._clustering.threshold = params.clustering_threshold
        
        # Apply segmentation parameters
        self.pipeline.pipeline._segmentation.min_duration_on = params.min_duration_on
        self.pipeline.pipeline._segmentation.min_duration_off = params.min_duration_off
        self.pipeline.pipeline._segmentation.threshold = params.segmentation_threshold
    
    def evaluate_parameters(self, audio_path: str, params: DiarizationParameters) -> SweepResult:
        """
        Test a single parameter combination.
        
        Args:
            audio_path: Path to test audio file
            params: Parameter set to test
            
        Returns:
            SweepResult with diarization results and quality metrics
        """
        logger.info(f"Testing parameters: clustering={params.clustering_threshold:.3f}, "
                   f"speakers={params.num_speakers or f'{params.min_speakers}-{params.max_speakers}'}")
        
        # Apply parameters
        self.apply_parameters(params)
        
        # Run diarization
        diarization_kwargs = {}
        if params.num_speakers is not None:
            diarization_kwargs["num_speakers"] = params.num_speakers
        else:
            diarization_kwargs["min_speakers"] = params.min_speakers or 2
            if params.max_speakers is not None:
                diarization_kwargs["max_speakers"] = params.max_speakers
        
        diarization_result = self.pipeline.diarize_audio(audio_path, **diarization_kwargs)
        
        # Calculate quality metrics
        quality_metrics = self.calculate_quality_metrics(diarization_result)
        
        return SweepResult(
            parameters=params,
            diarization_result=diarization_result,
            quality_metrics=quality_metrics
        )
    
    def calculate_quality_metrics(self, result: DiarizationResult) -> Dict[str, float]:
        """
        Calculate quality metrics for diarization results.
        Without ground truth, we use heuristic quality measures.
        """
        metrics = {}
        
        # Basic statistics
        metrics["num_speakers"] = len(result.speakers)
        metrics["num_segments"] = len(result.segments)
        metrics["total_speech_time"] = result.total_speech_time
        metrics["speech_ratio"] = result.total_speech_time / result.audio_duration
        metrics["speaker_changes"] = result.num_speaker_changes
        
        # Heuristic quality measures
        
        # 1. Average segment duration (longer segments often indicate better clustering)
        avg_segment_duration = result.total_speech_time / len(result.segments) if result.segments else 0
        
        # 2. Speaker balance (more balanced speaking time = better for meetings)
        speaker_times = {}
        for segment in result.segments:
            duration = segment.end - segment.start
            speaker_times[segment.speaker] = speaker_times.get(segment.speaker, 0) + duration
        
        if speaker_times:
            speaking_times = list(speaker_times.values())
            speaker_balance = min(speaking_times) / max(speaking_times) if max(speaking_times) > 0 else 0
            metrics["speaker_balance"] = speaker_balance
        else:
            metrics["speaker_balance"] = 0
        
        # 3. Segment consistency (fewer very short segments = better)
        short_segments = sum(1 for seg in result.segments if (seg.end - seg.start) < 2.0)
        metrics["short_segment_ratio"] = short_segments / len(result.segments) if result.segments else 0
        
        # 4. Processing efficiency
        metrics["processing_time"] = result.processing_time
        metrics["speed_factor"] = result.audio_duration / result.processing_time
        metrics["memory_peak"] = result.memory_peak
        
        # 5. Composite quality score (heuristic)
        # Higher = better, combines multiple factors
        quality_score = (
            min(avg_segment_duration / 10.0, 1.0) * 0.3 +      # Prefer longer segments
            speaker_balance * 0.3 +                             # Prefer balanced speakers
            (1 - metrics["short_segment_ratio"]) * 0.2 +        # Penalize short segments
            min(metrics["speech_ratio"] / 0.8, 1.0) * 0.2       # Expect ~80% speech
        )
        metrics["quality_score"] = quality_score
        
        return metrics
    
    def run_sweep(self, audio_files: List[str], output_dir: str,
                  max_combinations: int = 50) -> pd.DataFrame:
        """
        Run parameter sweep on multiple audio files.
        
        Args:
            audio_files: List of audio file paths to test
            output_dir: Directory to save results
            max_combinations: Maximum parameter combinations to test
            
        Returns:
            DataFrame with all results
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create parameter grid
        param_grid = self.create_parameter_grid()
        
        # Limit combinations if requested
        if max_combinations and len(param_grid) > max_combinations:
            logger.info(f"Limiting parameter combinations to {max_combinations}")
            param_grid = param_grid[:max_combinations]
        
        all_results = []
        
        for audio_file in audio_files:
            audio_path = Path(audio_file)
            logger.info(f"Processing audio file: {audio_path.name}")
            
            file_results = []
            
            for i, params in enumerate(param_grid):
                try:
                    logger.info(f"Testing combination {i+1}/{len(param_grid)}")
                    
                    result = self.evaluate_parameters(str(audio_path), params)
                    
                    # Add file info to result
                    result_dict = {
                        "audio_file": audio_path.name,
                        "audio_duration": result.diarization_result.audio_duration,
                        **asdict(result.parameters),
                        **result.quality_metrics
                    }
                    
                    file_results.append(result_dict)
                    all_results.append(result_dict)
                    
                    # Save individual result
                    result_file = output_dir / f"{audio_path.stem}_param_{i:03d}.json"
                    with open(result_file, 'w') as f:
                        json.dump(result_dict, f, indent=2)
                    
                except Exception as e:
                    logger.error(f"Error with parameter combination {i}: {e}")
                    continue
            
            # Save file-specific results
            file_df = pd.DataFrame(file_results)
            file_csv = output_dir / f"{audio_path.stem}_results.csv"
            file_df.to_csv(file_csv, index=False)
            
            logger.info(f"Completed {len(file_results)} parameter tests for {audio_path.name}")
        
        # Create combined results
        results_df = pd.DataFrame(all_results)
        
        # Save combined results
        combined_csv = output_dir / "parameter_sweep_results.csv"
        results_df.to_csv(combined_csv, index=False)
        
        # Generate summary report
        self.generate_summary_report(results_df, output_dir)
        
        logger.info(f"Parameter sweep completed. Results saved to {output_dir}")
        return results_df
    
    def generate_summary_report(self, results_df: pd.DataFrame, output_dir: Path):
        """Generate summary report of parameter sweep results."""
        
        report_path = output_dir / "parameter_sweep_summary.txt"
        
        with open(report_path, 'w') as f:
            f.write("DIARIZATION PARAMETER SWEEP SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            
            # Overall statistics
            f.write(f"Total parameter combinations tested: {len(results_df)}\n")
            f.write(f"Audio files processed: {results_df['audio_file'].nunique()}\n\n")
            
            # Best parameters by quality score
            best_result = results_df.loc[results_df['quality_score'].idxmax()]
            f.write("BEST PARAMETERS (by quality score):\n")
            f.write(f"  Clustering Threshold: {best_result['clustering_threshold']:.3f}\n")
            speakers_str = f"{best_result['min_speakers']}-{best_result['max_speakers']}" if best_result['num_speakers'] is None else str(best_result['num_speakers'])
            f.write(f"  Speakers: {speakers_str}\n")
            f.write(f"  Min Duration On: {best_result['min_duration_on']:.1f}s\n")
            f.write(f"  Segmentation Threshold: {best_result['segmentation_threshold']:.2f}\n")
            f.write(f"  Quality Score: {best_result['quality_score']:.3f}\n\n")
            
            # Parameter impact analysis
            f.write("PARAMETER IMPACT ANALYSIS:\n")
            
            # Clustering threshold impact
            clustering_impact = results_df.groupby('clustering_threshold')['quality_score'].mean().sort_values(ascending=False)
            f.write(f"\nBest Clustering Thresholds (top 3):\n")
            for thresh, score in clustering_impact.head(3).items():
                f.write(f"  {thresh:.3f}: {score:.3f}\n")
            
            # Speaker count impact (if varied)
            if results_df['num_speakers'].notna().any():
                speaker_impact = results_df.groupby('num_speakers')['quality_score'].mean().sort_values(ascending=False)
                f.write(f"\nBest Speaker Counts (top 3):\n")
                for count, score in speaker_impact.head(3).items():
                    f.write(f"  {int(count)} speakers: {score:.3f}\n")
            
            # Recommendations
            f.write(f"\nRECOMMENDATIONS:\n")
            f.write(f"1. Use clustering_threshold = {best_result['clustering_threshold']:.3f}\n")
            if best_result['num_speakers']:
                f.write(f"2. Set num_speakers = {int(best_result['num_speakers'])}\n")
            else:
                max_speakers_str = str(int(best_result['max_speakers'])) if best_result['max_speakers'] else 'None'
            f.write(f"2. Use min_speakers = {int(best_result['min_speakers'])}, max_speakers = {max_speakers_str}\n")
            f.write(f"3. Consider min_duration_on = {best_result['min_duration_on']:.1f}s for filtering\n")
        
        logger.info(f"Summary report saved to {report_path}")


def main():
    """CLI for running parameter sweep."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run diarization parameter sweep')
    parser.add_argument('--audio-files', nargs='+', required=True,
                       help='Audio files to test')
    parser.add_argument('--output-dir', default='./diarization_sweep_results',
                       help='Output directory')
    parser.add_argument('--max-combinations', type=int, default=50,
                       help='Maximum parameter combinations to test')
    parser.add_argument('--hf-token', help='Hugging Face token')
    
    args = parser.parse_args()
    
    sweep = DiarizationParameterSweep(hf_token=args.hf_token)
    
    try:
        results = sweep.run_sweep(
            audio_files=args.audio_files,
            output_dir=args.output_dir,
            max_combinations=args.max_combinations
        )
        
        print(f"Parameter sweep completed!")
        print(f"Results saved to: {args.output_dir}")
        print(f"Best quality score: {results['quality_score'].max():.3f}")
        
    except Exception as e:
        logger.error(f"Parameter sweep failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())