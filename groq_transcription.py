"""
Groq API transcription module for city council meeting audio files.
Handles file compression to meet the 25MB API limit and implements retry logic for rate limiting.
"""

import os
import time
import random
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
import json
from dotenv import load_dotenv

try:
    from groq import Groq, RateLimitError
except ImportError:
    raise ImportError("groq package not found. Install it with: pip install groq")

try:
    from pydub import AudioSegment
except ImportError:
    raise ImportError("pydub package not found. Install it with: pip install pydub")

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()


class GroqTranscriber:
    """
    Handles transcription of audio files using the Groq API with Whisper model.
    Automatically compresses files that exceed the API size limit.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = None,
        max_file_size_mb: int = None,
        compression_bitrate: str = None,
        max_retries: int = None,
        base_wait_time: int = None
    ):
        """
        Initialize the Groq transcriber.

        Args:
            api_key: Groq API key (defaults to GROQ_API_KEY env var)
            model: Whisper model to use (defaults to GROQ_MODEL env var or whisper-large-v3)
            max_file_size_mb: Maximum file size in MB before compression (default: 24)
            compression_bitrate: Bitrate for compression (default: 64k)
            max_retries: Maximum number of retry attempts (default: 5)
            base_wait_time: Base wait time in seconds for exponential backoff (default: 5)
        """
        # Load API key from parameter or environment
        self.api_key = api_key or os.getenv('GROQ_API_KEY')
        if not self.api_key:
            raise ValueError(
                "Groq API key not found. Please set GROQ_API_KEY in your .env file "
                "or pass it as a parameter. Get your key at: https://console.groq.com/keys"
            )

        # Initialize Groq client
        try:
            self.client = Groq(api_key=self.api_key)
            logger.info("Groq client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Groq client: {e}")
            raise

        # Load configuration from environment or use defaults
        self.model = model or os.getenv('GROQ_MODEL', 'whisper-large-v3')
        self.max_file_size_mb = max_file_size_mb or int(os.getenv('GROQ_MAX_FILE_SIZE_MB', '24'))
        self.compression_bitrate = compression_bitrate or os.getenv('GROQ_COMPRESSION_BITRATE', '64k')
        self.max_retries = max_retries or int(os.getenv('GROQ_MAX_RETRIES', '5'))
        self.base_wait_time = base_wait_time or int(os.getenv('GROQ_BASE_WAIT_TIME', '5'))

        logger.info(f"Configuration: model={self.model}, max_size={self.max_file_size_mb}MB, "
                   f"bitrate={self.compression_bitrate}")

    def get_file_size_mb(self, file_path: Path) -> float:
        """Get file size in megabytes."""
        size_bytes = os.path.getsize(file_path)
        return size_bytes / (1024 * 1024)

    def compress_audio(self, file_path: Path, output_path: Optional[Path] = None) -> Path:
        """
        Compress audio file to meet size requirements.

        Args:
            file_path: Path to the original audio file
            output_path: Optional path for compressed file (defaults to <name>_compressed.mp3)

        Returns:
            Path to the compressed audio file
        """
        logger.info(f"Compressing audio file: {file_path.name}")

        # Load the audio file
        try:
            audio = AudioSegment.from_file(str(file_path))
        except Exception as e:
            logger.error(f"Failed to load audio file: {e}")
            raise

        # Define output path
        if output_path is None:
            output_path = file_path.parent / f"{file_path.stem}_compressed.mp3"

        # Export with lower bitrate
        try:
            audio.export(
                str(output_path),
                format="mp3",
                bitrate=self.compression_bitrate
            )

            compressed_size = self.get_file_size_mb(output_path)
            logger.info(f"Compressed to {compressed_size:.2f} MB at {output_path}")

            # Check if compression was sufficient
            if compressed_size > self.max_file_size_mb:
                logger.warning(
                    f"Compressed file still too large ({compressed_size:.2f} MB). "
                    "You may need to chunk the audio or use a lower bitrate."
                )

            return output_path

        except Exception as e:
            logger.error(f"Failed to compress audio: {e}")
            raise

    def prepare_audio_file(self, file_path: Path) -> tuple[Path, bool]:
        """
        Prepare audio file for transcription, compressing if necessary.

        Args:
            file_path: Path to the audio file

        Returns:
            Tuple of (file_path_to_use, was_compressed)
        """
        file_size = self.get_file_size_mb(file_path)
        size_limit = self.max_file_size_mb

        if file_size > size_limit:
            logger.info(
                f"File '{file_path.name}' is {file_size:.2f} MB, "
                f"exceeds limit of {size_limit} MB. Compressing..."
            )
            compressed_path = self.compress_audio(file_path)
            return compressed_path, True
        else:
            logger.info(
                f"File '{file_path.name}' is {file_size:.2f} MB, "
                f"under the {size_limit} MB limit. No compression needed."
            )
            return file_path, False

    def transcribe_with_retry(
        self,
        file_path: Path,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json"
    ) -> Optional[Dict[str, Any]]:
        """
        Transcribe audio file with exponential backoff retry logic for rate limits.

        Args:
            file_path: Path to the audio file to transcribe
            language: Optional language code (e.g., "en" for English)
            prompt: Optional prompt to guide the transcription
            response_format: Response format (json, text, srt, verbose_json, or vtt)

        Returns:
            For verbose_json: Dict with 'text', 'words', 'segments'
            For other formats: Dict with 'text' key
            Returns None if all retries failed
        """
        for attempt in range(self.max_retries):
            try:
                with open(file_path, "rb") as audio_file:
                    logger.info(
                        f"Attempt {attempt + 1}/{self.max_retries}: "
                        f"Transcribing '{file_path.name}'..."
                    )

                    # Prepare API call parameters
                    api_params = {
                        "file": (file_path.name, audio_file.read()),
                        "model": self.model,
                        "response_format": response_format
                    }

                    # Add optional parameters
                    if language:
                        api_params["language"] = language
                    if prompt:
                        api_params["prompt"] = prompt

                    # Make the API call
                    transcription = self.client.audio.transcriptions.create(**api_params)

                    logger.info(f"Successfully transcribed '{file_path.name}'")

                    # Return structured format based on response type
                    if response_format == "verbose_json":
                        return {
                            "text": transcription.text,
                            "words": transcription.words if hasattr(transcription, 'words') else [],
                            "segments": transcription.segments if hasattr(transcription, 'segments') else []
                        }
                    else:
                        return {"text": transcription.text}

            except RateLimitError as e:
                if attempt < self.max_retries - 1:
                    # Calculate wait time with exponential backoff and jitter
                    wait_time = self.base_wait_time * (2 ** attempt) + random.uniform(0, 1)
                    logger.warning(
                        f"Rate limit exceeded. Retrying in {wait_time:.2f} seconds... "
                        f"(Attempt {attempt + 1}/{self.max_retries})"
                    )
                    time.sleep(wait_time)
                else:
                    logger.error(
                        f"Max retries ({self.max_retries}) reached. "
                        "Failed to transcribe due to rate limits."
                    )
                    raise e

            except Exception as e:
                logger.error(f"Unexpected error during transcription: {e}")
                return None

        return None

    def transcribe(
        self,
        audio_file_path: str,
        output_file_path: Optional[str] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        cleanup_compressed: bool = True
    ) -> Dict[str, Any]:
        """
        Complete transcription workflow: prepare file, transcribe, and save results.

        Args:
            audio_file_path: Path to the audio file
            output_file_path: Optional path to save transcription (defaults to <name>_transcript.txt)
            language: Optional language code
            prompt: Optional prompt to guide transcription
            response_format: API response format
            cleanup_compressed: Whether to delete compressed files after transcription

        Returns:
            Dictionary with transcription results and metadata
        """
        file_path = Path(audio_file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        logger.info(f"Starting transcription for: {file_path}")

        # Prepare the audio file (compress if needed)
        prepared_file, was_compressed = self.prepare_audio_file(file_path)

        try:
            # Transcribe the audio
            transcription_result = self.transcribe_with_retry(
                prepared_file,
                language=language,
                prompt=prompt,
                response_format=response_format
            )

            if transcription_result is None:
                return {
                    "success": False,
                    "error": "Transcription failed after all retries",
                    "original_file": str(file_path),
                    "was_compressed": was_compressed
                }

            # Save transcription to file
            if output_file_path is None:
                output_file_path = file_path.parent / f"{file_path.stem}_transcript.txt"
            else:
                output_file_path = Path(output_file_path)

            output_file_path.parent.mkdir(parents=True, exist_ok=True)

            # Save text output
            with open(output_file_path, 'w', encoding='utf-8') as f:
                f.write(transcription_result["text"])

            logger.info(f"Transcription saved to: {output_file_path}")

            # Save verbose JSON if available (word-level timestamps)
            if response_format == "verbose_json" and "words" in transcription_result:
                json_output_path = output_file_path.parent / f"{file_path.stem}_transcript_verbose.json"
                with open(json_output_path, 'w', encoding='utf-8') as f:
                    json.dump(transcription_result, f, indent=2)
                logger.info(f"Verbose transcription data saved to: {json_output_path}")

            # Prepare result
            result = {
                "success": True,
                "transcription": transcription_result["text"],
                "transcription_data": transcription_result,  # Full data including words/segments
                "original_file": str(file_path),
                "output_file": str(output_file_path),
                "was_compressed": was_compressed,
                "compressed_file": str(prepared_file) if was_compressed else None,
                "model": self.model
            }

            return result

        finally:
            # Cleanup compressed file if requested and was compressed
            if was_compressed and cleanup_compressed and prepared_file.exists():
                logger.info(f"Cleaning up compressed file: {prepared_file}")
                try:
                    prepared_file.unlink()
                except Exception as e:
                    logger.warning(f"Failed to delete compressed file: {e}")


def transcribe_multiple_files(
    audio_files: list,
    output_dir: Optional[str] = None,
    **transcriber_kwargs
) -> list[Dict[str, Any]]:
    """
    Transcribe multiple audio files using Groq API.

    Args:
        audio_files: List of audio file paths
        output_dir: Optional directory for output files
        **transcriber_kwargs: Additional arguments for GroqTranscriber.transcribe()

    Returns:
        List of transcription results
    """
    transcriber = GroqTranscriber()
    results = []

    for audio_file in audio_files:
        try:
            if output_dir:
                output_path = Path(output_dir) / f"{Path(audio_file).stem}_transcript.txt"
            else:
                output_path = None

            result = transcriber.transcribe(
                audio_file,
                output_file_path=output_path,
                **transcriber_kwargs
            )
            results.append(result)

        except Exception as e:
            logger.error(f"Failed to transcribe {audio_file}: {e}")
            results.append({
                "success": False,
                "error": str(e),
                "original_file": audio_file
            })

    return results


def main():
    """Example usage and CLI interface."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Transcribe audio files using Groq API with Whisper'
    )
    parser.add_argument(
        '--audio-file',
        required=True,
        help='Path to audio file to transcribe'
    )
    parser.add_argument(
        '--output',
        help='Path for output transcript file (default: <audio_file>_transcript.txt)'
    )
    parser.add_argument(
        '--language',
        help='Language code (e.g., "en" for English)'
    )
    parser.add_argument(
        '--prompt',
        help='Prompt to guide the transcription'
    )
    parser.add_argument(
        '--keep-compressed',
        action='store_true',
        help='Keep compressed audio files (default: delete after transcription)'
    )

    args = parser.parse_args()

    try:
        transcriber = GroqTranscriber()
        result = transcriber.transcribe(
            args.audio_file,
            output_file_path=args.output,
            language=args.language,
            prompt=args.prompt,
            cleanup_compressed=not args.keep_compressed
        )

        if result['success']:
            print("\n" + "="*60)
            print("TRANSCRIPTION SUCCESSFUL")
            print("="*60)
            print(f"Original file: {result['original_file']}")
            print(f"Output file: {result['output_file']}")
            print(f"Was compressed: {result['was_compressed']}")
            print(f"Model used: {result['model']}")
            print("="*60)
            print("\nTranscription preview:")
            print("-"*60)
            print(result['transcription'][:500] + "..." if len(result['transcription']) > 500 else result['transcription'])
            print("-"*60)
        else:
            print(f"\nTranscription failed: {result.get('error', 'Unknown error')}")
            return 1

    except Exception as e:
        logger.error(f"Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
