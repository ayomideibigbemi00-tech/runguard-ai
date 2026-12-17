"""Check cached coin data. Use --refresh only when you intend to consume API quota."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.data import _read_cache, cache_info, load_candles
from config import COINS


def main() -> int:
    parser = argparse.ArgumentParser(description='Check RunGuard coin data availability.')
    parser.add_argument('--refresh', action='store_true', help='Fetch each coin from CoinGecko. Uses many API requests.')
    parser.add_argument('--interval', choices=['hourly', 'daily'], default='hourly')
    args = parser.parse_args()
    working, missing = [], []
    for coin in COINS:
        coin_id = coin['id']
        try:
            info = cache_info(coin_id, args.interval)
            if not args.refresh:
                if not info.get('exists'):
                    missing.append(coin_id)
                    print(f"MISSING CACHE  {coin['name']} ({coin_id})")
                    continue
                df = _read_cache(coin_id, args.interval)
            else:
                df, synthetic = load_candles(coin_id, args.interval, force_refresh=True, allow_fallback=False)
                if synthetic:
                    raise RuntimeError('Synthetic data is not accepted by this checker.')
            working.append(coin_id)
            print(f"OK             {coin['name']} ({coin_id}) - {len(df)} rows; cached={'yes' if info.get('exists') else 'no'}")
        except Exception as exc:  # noqa: BLE001
            missing.append(coin_id)
            print(f"UNAVAILABLE    {coin['name']} ({coin_id}) - {exc}")
    print(f"\nAvailable: {len(working)}/{len(COINS)}; unavailable/missing: {len(missing)}")
    if missing:
        print('Missing:', ', '.join(missing))
    return 0 if not missing else 1


if __name__ == '__main__':
    raise SystemExit(main())
