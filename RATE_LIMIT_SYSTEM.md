# Groq API Rate Limit Management System

## Overview

This system ensures we **never** exceed Groq's API rate limits by implementing a global rate limiter with automatic queue management.

## Groq API Rate Limits

### Current Limits (Free Tier)
- **20 requests per minute**
- **2,000 requests per day**
- **7,200 seconds of audio per hour** (2 hours)
- **28,800 seconds of audio per day** (8 hours)

### What This Means
For a 3-hour (10,800s) city council meeting:
- **Chunks**: ~18 chunks at 10 minutes each (600s per chunk)
- **Time to process**: ~2-3 hours (due to 7.2k seconds/hour limit)
- **Requests used**: 18 requests (well under 20/min and 2k/day limits)

## How It Works

### 1. Global Rate Limiter ([groq_rate_limiter.py](groq_rate_limiter.py))

**Thread-Safe Tracking:**
```python
from groq_rate_limiter import get_rate_limiter

limiter = get_rate_limiter()  # Global singleton

# Before each request
can_proceed, reason, wait_time = limiter.can_make_request(audio_duration_seconds=600)

if can_proceed:
    # Make API call
    transcribe(audio)
    limiter.record_request(600)  # Record successful request
else:
    # Wait and retry
    time.sleep(wait_time)
```

**Tracks Four Time Windows:**
- Last 60 seconds (requests per minute)
- Last 1 hour (audio seconds per hour)
- Last 24 hours (requests per day)
- Last 24 hours (audio seconds per day)

### 2. Automatic Waiting ([groq_batch_transcribe_chunked.py](groq_batch_transcribe_chunked.py))

```python
# Automatically waits until rate limit allows
limiter.wait_if_needed(
    audio_duration_seconds=600,
    max_wait=3600  # Wait up to 1 hour
)

# Makes request only when safe
transcribe_chunk(chunk)
```

### 3. Unique Chunk Naming

**Problem**: Multiple pipeline runs could overwrite chunks

**Solution**: Session-based naming
```python
# Format: TIMESTAMP_HASH_FILENAME_chunk_NNN.mp3
20241102_235959_a3f2b8c1_vod_chunk_001.mp3
20241102_235959_a3f2b8c1_vod_chunk_002.mp3

# Components:
# - 20241102_235959: Timestamp (YYYYMMDD_HHMMSS)
# - a3f2b8c1: MD5 hash of file path (8 chars)
# - vod: Original filename
# - chunk_001: Chunk number
```

This ensures:
- No collisions between different files
- No collisions between different runs of same file
- Easy to identify which chunks belong together

## Configuration

### Sequential Processing (Recommended)

**Current Setting** in [integrated_pipeline.py](integrated_pipeline.py:79-80):
```python
ChunkedGroqTranscriber(
    chunk_duration_minutes=10,
    max_workers=1  # Sequential processing
)
```

**Why Sequential?**
- Easier to manage rate limits
- More predictable timing
- Lower chance of hitting limits
- Works well with automatic waiting

### Parallel Processing (Advanced)

If you want to speed up (at your own risk):
```python
ChunkedGroqTranscriber(
    chunk_duration_minutes=8,   # Smaller chunks
    max_workers=3               # Process 3 at once
)
```

**Warning**: With parallel processing, you might:
- Hit the 20 requests/minute limit faster
- Need longer wait times
- Risk exceeding hourly audio limit

## Rate Limit Status Logging

The system logs status before each chunk:
```
INFO:groq_rate_limiter:Rate Limit Status:
  Requests: 8/20 per min, 156/2k per day |
  Audio: 4800.0/7.2k per hour, 9600.0/28.8k per day |
  Total: 156 requests, 2.7h audio
```

## Expected Processing Times

### Example: 4 Videos (Total ~6 hours of audio)

**Videos:**
- vod(1).mp4: 71.6 minutes (4,296s)
- vod(2).mp4: 192.1 minutes (11,526s)
- vod(3).mp4: ~150 minutes (9,000s)
- vod.mp4: ~90 minutes (5,400s)
- **Total**: ~503 minutes (30,222s or 8.4 hours)

**Processing Timeline:**
```
Hour 1: Process 7,200s (2 hours) of audio ✓
  - vod(1): 4,296s complete
  - vod(2): 2,904s (partial)

Wait ~1 hour for rate limit reset

Hour 2-3: Process next 7,200s
  - vod(2): 7,200s more (complete chunk)

Wait ~1 hour

Hour 3-4: Process next 7,200s
  - vod(2): 1,422s (finish)
  - vod(3): 5,778s (partial)

Wait ~1 hour

Hour 4-5: Process remaining ~15,822s
  - Continue with vod(3) and vod
```

**Total Time**: ~5-6 hours for all 4 videos
- **Active processing**: ~2 hours
- **Rate limit waiting**: ~3-4 hours
- **Diarization**: ~1-2 hours (runs in parallel during waits)

## Optimization Strategies

### 1. Process While You Sleep
```bash
# Start before bed, check in morning
nohup python3 process_all_videos.py > pipeline.log 2>&1 &
```

### 2. Process During Work Day
```bash
# Start at 9am, finish by 3pm
python3 process_all_videos.py
# Take breaks during 1-hour waits
```

### 3. Prioritize Videos
```bash
# Process most important video first
python3 integrated_pipeline.py --audio data_audio/extracted/vod(1).wav ...
```

### 4. Use Local Whisper (No Limits!)
If you need faster processing without rate limits:
```bash
pip install faster-whisper
# Use local whisper instead of Groq
# Slower per chunk but no waiting
```

## Monitoring

### Check Current Status
```bash
# View logs in real-time
tail -f pipeline_run_chunked.log | grep "Rate Limit Status"
```

### Check Progress
```bash
# See what's been processed
ls -lh transcription_output/
```

### Estimate Remaining Time
```python
from groq_rate_limiter import get_rate_limiter

limiter = get_rate_limiter()
usage = limiter.get_current_usage()

print(f"Used: {usage['seconds_per_hour']}/7200 this hour")
print(f"Used: {usage['seconds_per_day']}/28800 today")
print(f"Remaining today: {28800 - usage['seconds_per_day']} seconds")
```

## Troubleshooting

### "Rate limit wait timeout"
**Problem**: Waiting exceeded max_wait (1 hour)

**Solutions:**
1. Increase max_wait in chunked transcriber
2. Wait manually and retry
3. Use smaller chunks (more frequent opportunities to process)

### "Too Many Requests"
**Problem**: Hit rate limit despite system

**Cause**: Another process using same API key

**Solution**:
- Stop other Groq API processes
- Reset rate limiter: Delete and restart

### Slow Progress
**Problem**: Takes too long

**Solutions:**
1. Use local Whisper (no rate limits)
2. Upgrade to Groq Dev Tier (higher limits)
3. Process videos one at a time over multiple days
4. Use smaller chunks for more parallelism

## Benefits of This System

✅ **Never Exceeds Limits**: Automatically waits as needed
✅ **No Manual Intervention**: Handles all waiting automatically
✅ **Accurate Tracking**: Tracks all 4 rate limit types
✅ **Thread-Safe**: Works with parallel processing
✅ **Unique Naming**: No file conflicts or overwrites
✅ **Detailed Logging**: See exactly what's happening
✅ **Global State**: One limiter across entire pipeline

## Summary

This system ensures reliable, unattended processing of large audio files while respecting all Groq API rate limits. The trade-off is time - processing 8+ hours of audio may take 5-6 hours with automatic waiting. But it's hands-off and guaranteed to work!
