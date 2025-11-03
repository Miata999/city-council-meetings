#!/bin/bash
# Quick script to check pipeline progress

echo "================================================================================"
echo "PIPELINE PROGRESS CHECK"
echo "================================================================================"
echo ""

# Check if process is running
if pgrep -f "process_all_videos.py" > /dev/null; then
    echo "✓ Pipeline is RUNNING"
    echo ""
else
    echo "✗ Pipeline is NOT running"
    echo ""
fi

# Show last 30 lines of log
echo "Recent log output:"
echo "--------------------------------------------------------------------------------"
tail -30 pipeline_run.log

echo ""
echo "================================================================================"
echo "To see full log: tail -f pipeline_run.log"
echo "To see results: cat pipeline_results.json"
echo "================================================================================"
