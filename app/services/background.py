"""Background asyncio loops for prediction resolution and local telemetry collection."""
from __future__ import annotations

import asyncio
import logging

from app.services.predictions import resolve_due_predictions
from app.services.telemetry import record_telemetry_sample

logger = logging.getLogger('uvicorn.error')


async def prediction_resolver_loop() -> None:
    logger.info('Starting background prediction resolver loop...')
    while True:
        try:
            resolved = resolve_due_predictions()
            if resolved:
                logger.info('Resolved %d prediction(s).', len(resolved))
        except Exception as exc:  # noqa: BLE001
            logger.error('Error in background resolver: %s', exc)
        await asyncio.sleep(60)


async def telemetry_collector_loop(interval_seconds: float = 60.0) -> None:
    """Periodically sample local CPU/RAM/GPU/Disk telemetry into SQLite."""
    step = max(5.0, float(interval_seconds))
    logger.info('Starting local telemetry collector loop (interval=%.1fs)...', step)
    while True:
        try:
            await asyncio.to_thread(record_telemetry_sample)
        except RuntimeError as exc:
            logger.warning('Telemetry collector paused: %s', exc)
            return
        except Exception as exc:  # noqa: BLE001
            logger.error('Error in telemetry collector: %s', exc)
        await asyncio.sleep(step)
