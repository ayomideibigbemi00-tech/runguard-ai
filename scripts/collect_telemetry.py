"""Standalone local telemetry collector CLI for RunGuard Ops."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from app.db import init_db
from app.services.telemetry import record_telemetry_sample


def main() -> None:
    parser = argparse.ArgumentParser(description='Collect local CPU/RAM/GPU/Disk telemetry into SQLite.')
    parser.add_argument('--interval', type=float, default=60.0, help='Sampling interval in seconds (default: 60).')
    parser.add_argument('--once', action='store_true', help='Collect a single sample and exit.')
    args = parser.parse_args()

    init_db()
    if args.once:
        row = record_telemetry_sample()
        print(row)
        return

    step = max(5.0, float(args.interval))
    print(f'RunGuard Ops collector started (interval={step:.1f}s). Press Ctrl+C to stop.')
    try:
        while True:
            row = record_telemetry_sample()
            print(
                f"[{row['timestamp_utc']}] cpu={row['cpu_pct']:.1f}% ram={row['ram_pct']:.1f}% "
                f"vram={row['gpu_vram_pct']} temp={row['gpu_temp_c']}C "
                f"disk_r={row['disk_read_mb_s']:.2f}MB/s disk_w={row['disk_write_mb_s']:.2f}MB/s"
            )
            time.sleep(step)
    except KeyboardInterrupt:
        print('RunGuard Ops collector stopped.')


if __name__ == '__main__':
    main()
