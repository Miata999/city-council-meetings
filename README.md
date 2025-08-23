# City Council Video Transcription Pipeline

A comprehensive pipeline for transcribing city council meeting videos using local AI models. The system combines Whisper for transcription and pyannote for speaker diarization to create detailed, speaker-identified transcripts.

## Features

- **Local Transcription**: Uses OpenAI Whisper models running locally for high-quality transcription
- **Speaker Diarization**: Identifies and tracks individual speakers using pyannote.audio
- **Transcript Alignment**: Combines transcription and speaker identification into coherent transcripts
- **Memory Optimization**: Intelligent chunking and resource monitoring for large files
- **Performance Monitoring**: Track processing time, memory usage, and accuracy metrics
- **Environment-driven Configuration**: All parameters configurable via .env file


## Quickstart

### Prerequisites

1. **Install FFmpeg** (required for audio processing):
   ```bash
   # Ubuntu/Debian
   sudo apt-get update && sudo apt-get install -y ffmpeg
   
   # macOS (Homebrew)
   brew install ffmpeg
   
   # Windows: Install FFmpeg and add it to PATH
   ```

2. **Install Python dependencies**:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Set up environment configuration**:
   ```bash
   cp .env.example .env
   # Edit .env with your settings (see Environment Configuration section)
   # You'll need to accept license terms for pyannote/speaker-diarization-3.1
   ```

### Basic Usage

1. **Use the command-line pipeline**:
   ```bash
   python transcription_pipeline.py --video path/to/video.mp4 --output ./results
   ```

2. **Run complete video pipeline with diarization sweep**:
   ```bash
   python video_pipeline_sweep.py --data-dir ./data --output-dir ./pipeline_results
   ```

3. **Run diarization parameter sweep on audio files**:
   ```bash
   python diarization_parameter_sweep.py --audio-files audio1.wav audio2.flac --output-dir ./sweep_results
   ```

## Project Structure

```
├── config.py                     # Centralized environment configuration
├── transcription_pipeline.py     # Main transcription pipeline
├── transcription_models.py       # Whisper and transcription models
├── speaker_diarization.py        # pyannote speaker identification
├── transcript_alignment.py       # Combine transcription and speakers
├── audio_extraction.py           # Audio extraction utilities

├── diarization_parameter_sweep.py # Parameter sweep testing for diarization
├── video_pipeline_sweep.py       # Complete video pipeline with parameter sweep
├── final_pipeline_test.py        # Comprehensive pipeline testing
├── transcribe_video.py           # Legacy Groq transcription (deprecated)
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Script Descriptions

### Core Pipeline Scripts

- **`transcription_pipeline.py`**: Main orchestration script that combines audio extraction, transcription, speaker diarization, and alignment into a complete pipeline. Handles memory management and performance monitoring. Uses environment-driven configuration.

- **`transcription_models.py`**: Implements local Whisper transcription with memory monitoring, chunking for large files, and support for multiple Whisper model variants. Includes resource monitoring and optimization. Auto-detects best device/dtype from environment.

- **`speaker_diarization.py`**: Uses pyannote.audio for speaker identification and segmentation. Tracks individual speakers throughout the meeting and provides timing information for each speaker segment. Configurable min/max speakers via environment.

- **`transcript_alignment.py`**: Combines transcription results with speaker diarization to create coherent, speaker-identified transcripts. Uses multiple alignment strategies for optimal results.

- **`audio_extraction.py`**: Utilities for extracting audio from video files, creating test clips for benchmarking, and handling various audio formats. Optimized for transcription quality.

### Configuration and Testing Scripts

- **`config.py`**: Centralized configuration management that loads all parameters from environment variables (.env file). Handles device auto-detection and dtype optimization for different platforms.

- **`diarization_parameter_sweep.py`**: Automated parameter sweep testing for pyannote diarization. Tests combinations of clustering thresholds, speaker counts, and segmentation parameters to find optimal settings.

- **`video_pipeline_sweep.py`**: Complete video processing pipeline that combines transcription, diarization sweep, and alignment. Processes videos from data directory with multiple diarization parameters and generates comprehensive reports.

- **`final_pipeline_test.py`**: Comprehensive testing framework for the complete pipeline. Tests transcription accuracy, speaker detection, alignment quality, and performance metrics.

### Legacy Scripts

- **`transcribe_video.py`**: Legacy script using Groq API for transcription (deprecated in favor of local Whisper models).

## Data Locations

- **Videos**: Place your video files in any accessible location
- **Audio**: Extracted during processing (temporary)
- **Transcripts**: Generated in output directories specified by pipeline
- **Test Data**: Place audio files in `TEST_DATA_DIR` (configurable via .env)

## Typical Workflow

1. **Prepare Video**: Place your video file in an accessible location
2. **Configure Environment**: Set up .env file with desired parameters
3. **Process Pipeline**: Run transcription pipeline to extract audio, transcribe, identify speakers, and align results
4. **Review Results**: Check transcripts in the output directory with speaker identification and timing


## Model Information

- **Transcription**: OpenAI Whisper models (large-v3 recommended for best quality)
- **Speaker Diarization**: pyannote/speaker-diarization-3.1
- **Memory Management**: Intelligent chunking based on available RAM
- **Performance**: Optimized for local processing with GPU acceleration when available
- **Configuration**: Environment-driven with auto-detection of optimal settings

## Environment configuration (.env)

Create a `.env` file in the project root (next to `config.py`). Example:

```env
# System
MAX_RAM_GB=16
HF_TOKEN=

# Whisper
WHISPER_MODEL=openai/whisper-large-v3-turbo
WHISPER_DEVICE=auto           # auto|cpu|cuda|mps
WHISPER_DTYPE=auto            # auto|float16|bfloat16|float32
WHISPER_CHUNK_LENGTH_S=30
WHISPER_STRIDE_LENGTH_S=5
WHISPER_BATCH_SIZE=1
WHISPER_NUM_THREADS=

# Diarization (pyannote)
DIARIZATION_MODEL=pyannote/speaker-diarization-3.1
DIARIZATION_DEVICE=auto       # auto|cpu|cuda|mps
DIARIZATION_MIN_SPEAKERS=2
DIARIZATION_MAX_SPEAKERS=     # blank = uncapped
DIARIZATION_CHUNK_DURATION_S=900
DIARIZATION_OVERLAP_S=30

# Sweep
TEST_DATA_DIR=./test_data
SWEEP_OUTPUT_DIR=./diarization_sweep_results
SWEEP_MAX_FILES=10
SWEEP_AUDIO_GLOB=**/*.{wav,flac,mp3,m4a,ogg}
SWEEP_MAX_COMBINATIONS=50
SWEEP_CLUSTERING_THRESHOLDS=0.5,0.6,0.65,0.7,0.75,0.8,0.85
SWEEP_MIN_SPEAKERS=2,3
SWEEP_MAX_SPEAKERS=6,8,10
```

- Device auto-detection: CUDA if available, then Apple `mps`, otherwise CPU.
- Dtype auto: float16 on CUDA, float32 on MPS, bfloat16/float32 on CPU.



## Notes

- The pipeline is designed to handle large video files through intelligent chunking
- Memory usage is monitored and optimized to prevent system overload
- Speaker diarization requires accepting license terms on Hugging Face
- All processing is done locally - no external API calls required
- Environment-driven configuration allows easy tuning without code changes

- Auto-detection of optimal device/dtype settings for different platforms

