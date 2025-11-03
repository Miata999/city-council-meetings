# Integrated Transcription & Diarization Pipeline

This pipeline combines **Groq Whisper transcription** with **pyannote speaker diarization** to produce timestamped, speaker-labeled transcripts of city council meetings.

## Overview

The pipeline consists of three modular components:

1. **[groq_transcription.py](groq_transcription.py)** - Handles audio transcription using Groq's Whisper API with word-level timestamps
2. **[speaker_diarization.py](speaker_diarization.py)** - Performs speaker diarization using pyannote.audio
3. **[transcription_alignment.py](transcription_alignment.py)** - Aligns word-level transcriptions with speaker segments
4. **[integrated_pipeline.py](integrated_pipeline.py)** - Orchestrates all components into a single workflow

## Architecture

```
Audio File
    ↓
    ├─→ Groq Transcription (verbose_json) → Word-level timestamps
    │                                           ↓
    └─→ Speaker Diarization → Speaker segments → Alignment → Formatted Output
                                                             ↓
                                                    ┌────────┴────────┐
                                                    ↓                 ↓
                                            Timestamped        Sectioned
                                            Transcript         Transcript
```

## Setup

### 1. Install Dependencies

```bash
# In your conda environment
conda activate your_environment
pip install -r requirements.txt
```

### 2. Configure API Keys

Create a `.env` file in the project root:

```bash
# Groq API Key (required for transcription)
GROQ_API_KEY=your_groq_api_key_here

# Hugging Face Token (required for pyannote models)
HF_TOKEN=your_hf_token_here

# Optional: Groq configuration
GROQ_MODEL=whisper-large-v3
GROQ_MAX_FILE_SIZE_MB=24
GROQ_COMPRESSION_BITRATE=64k
```

**Getting API Keys:**
- Groq API: https://console.groq.com/keys
- Hugging Face: https://huggingface.co/settings/tokens
  - You must also accept the pyannote model license at: https://huggingface.co/pyannote/speaker-diarization-3.1

## Usage

### Quick Start - Integrated Pipeline

Process an audio file through the complete pipeline:

```bash
python integrated_pipeline.py \
  --audio test_audio.wav \
  --output-dir ./output \
  --min-speakers 2 \
  --max-speakers 10 \
  --language en \
  --section-duration 300
```

**Arguments:**
- `--audio`: Path to audio file (required)
- `--output-dir`: Output directory (default: `./transcription_output`)
- `--num-speakers`: Fixed number of speakers if known (optional)
- `--min-speakers`: Minimum number of speakers (default: 2)
- `--max-speakers`: Maximum number of speakers (optional)
- `--language`: Language code for transcription (default: 'en')
- `--section-duration`: Duration in seconds for sectioning transcript (e.g., 300 for 5-minute sections)

### Output Files

The pipeline creates a directory structure like this:

```
transcription_output/
└── your_audio_file/
    ├── your_audio_file_aligned_transcript.txt      # Main output with timestamps
    ├── your_audio_file_sectioned_transcript.txt    # Divided into time sections
    ├── your_audio_file_complete_data.json          # Complete structured data
    └── your_audio_file_summary.txt                 # Processing summary with stats
```

### Example Output Format

**Aligned Transcript** (`_aligned_transcript.txt`):
```
[00:00:00.000 - 00:00:05.230] SPEAKER_0: Good evening and welcome to the September 17th meeting of the Historic Preservation Commission.
[00:00:05.500 - 00:00:08.120] SPEAKER_1: Thank you for having us here today.
[00:00:08.400 - 00:00:15.670] SPEAKER_0: Could we get a roll call please?
```

**Sectioned Transcript** (`_sectioned_transcript.txt`):
```
================================================================================
SECTION: 00:00:00.000 - 00:05:00.000
================================================================================

[00:00:00.000 - 00:00:05.230] SPEAKER_0: Good evening and welcome...
[00:00:05.500 - 00:00:08.120] SPEAKER_1: Thank you for having us...

================================================================================
SECTION: 00:05:00.000 - 00:10:00.000
================================================================================

[00:05:01.200 - 00:05:12.450] SPEAKER_2: I'd like to address the committee...
```

## Using Individual Modules

### 1. Transcription Only

```python
from groq_transcription import GroqTranscriber

transcriber = GroqTranscriber()
result = transcriber.transcribe(
    "audio.wav",
    language="en",
    response_format="verbose_json"  # Get word-level timestamps
)

print(result["transcription"])  # Plain text
print(result["transcription_data"]["words"])  # Word-level data
```

### 2. Diarization Only

```python
from speaker_diarization import SpeakerDiarizationPipeline

diarizer = SpeakerDiarizationPipeline()
result = diarizer.diarize_audio(
    "audio.wav",
    min_speakers=2,
    max_speakers=5
)

for segment in result.segments:
    print(f"{segment.start:.2f}s - {segment.end:.2f}s: {segment.speaker}")
```

### 3. Alignment Only

```python
from transcription_alignment import TranscriptionAligner
import json

# Load your transcription and diarization results
with open("transcript_verbose.json") as f:
    transcription_data = json.load(f)

with open("diarization.json") as f:
    diarization_data = json.load(f)

aligner = TranscriptionAligner(tolerance=0.3)
aligned_segments = aligner.align(
    transcription_data,
    diarization_data["segments"]
)

# Format and save
transcript = aligner.format_transcript(aligned_segments)
aligner.save_alignment(aligned_segments, "output.txt", format="both")
```

## Configuration

### Environment Variables

All configuration can be done via `.env` file or environment variables:

**Groq Configuration:**
- `GROQ_API_KEY` - Your Groq API key (required)
- `GROQ_MODEL` - Model to use (default: `whisper-large-v3`)
- `GROQ_MAX_FILE_SIZE_MB` - Max file size before compression (default: 24)
- `GROQ_COMPRESSION_BITRATE` - Compression bitrate (default: `64k`)
- `GROQ_MAX_RETRIES` - Max retry attempts (default: 5)
- `GROQ_BASE_WAIT_TIME` - Base wait time for retries (default: 5)

**Diarization Configuration:**
- `HF_TOKEN` - Hugging Face token (required for pyannote)
- See [config.py](config.py) for additional diarization settings

### Python API

```python
from integrated_pipeline import IntegratedTranscriptionPipeline

pipeline = IntegratedTranscriptionPipeline(
    groq_api_key="your_key",           # Optional if in env
    hf_token="your_token",             # Optional if in env
    output_dir="./output",
    alignment_tolerance=0.3            # Time tolerance in seconds
)

result = pipeline.process_audio(
    "meeting.mp3",
    num_speakers=5,                    # Fixed if known
    min_speakers=2,                    # Or use range
    max_speakers=10,
    language="en",
    section_duration=300               # 5-minute sections
)

if result.success:
    print(f"Processed {result.num_segments} segments")
    print(f"Detected {result.num_speakers} speakers")
    print(f"Output files: {result.output_files}")
else:
    print(f"Error: {result.error}")
```

## Features

### Word-Level Alignment
- Uses Groq's `verbose_json` format for precise word timestamps
- Aligns each word to the correct speaker segment
- Handles overlapping speech and speaker transitions

### Intelligent Segmentation
- Merges short segments from the same speaker
- Configurable time tolerance for alignment
- Creates natural conversation flows

### Flexible Output Formats
- **Text**: Human-readable transcripts with timestamps
- **JSON**: Structured data for further processing
- **Sectioned**: Divided into time-based sections for long meetings
- **Summary**: Statistics and speaker analytics

### Memory Management
- Automatic chunking for long audio files
- Memory monitoring and optimization
- GPU support when available

## Troubleshooting

### Common Issues

**1. No module named 'audioop'**
```bash
# For Python 3.13+
pip install audioop-lts
```

**2. pyannote model access denied**
- Accept the license at: https://huggingface.co/pyannote/speaker-diarization-3.1
- Ensure `HF_TOKEN` is set correctly

**3. Groq API rate limiting**
- The pipeline automatically retries with exponential backoff
- Adjust `GROQ_MAX_RETRIES` and `GROQ_BASE_WAIT_TIME` if needed

**4. Out of memory during diarization**
- The pipeline automatically chunks long audio files
- Reduce `DIARIZATION_CHUNK_DURATION_S` in config
- Use CPU instead of GPU for very long files

**5. Poor alignment quality**
- Increase `alignment_tolerance` (default: 0.3 seconds)
- Ensure audio quality is good
- Check that correct language is specified

## Next Steps: LLM Speaker Identification

The current pipeline labels speakers as `SPEAKER_0`, `SPEAKER_1`, etc. The next step is to feed the aligned transcript to an LLM to identify actual speaker names based on context:

```python
# Future enhancement
from llm_speaker_identifier import identify_speakers

# Feed aligned transcript to LLM
identified_transcript = identify_speakers(
    aligned_segments,
    context="City Council Meeting - September 17th",
    known_speakers=["Mayor Smith", "Councilor Jones", "Clerk Davis"]
)

# Output:
# [00:00:00.000 - 00:00:05.230] Clerk Davis: Good evening and welcome...
# [00:00:05.500 - 00:00:08.120] Mayor Smith: Thank you...
```

## Performance

Typical performance on a city council meeting:

- **Audio Duration**: 60 minutes
- **Transcription Time**: ~2-5 minutes (depends on Groq API)
- **Diarization Time**: ~5-15 minutes (depends on hardware)
- **Alignment Time**: <30 seconds
- **Total Processing**: ~10-20 minutes for 1 hour of audio

## License & Credits

- **pyannote.audio**: MIT License - https://github.com/pyannote/pyannote-audio
- **Groq**: https://groq.com
- **Whisper**: OpenAI - https://github.com/openai/whisper

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the logs in the output directory
3. Ensure all API keys are configured correctly
4. Check that dependencies are installed: `pip install -r requirements.txt`
