"""Application configuration and supported CoinGecko assets."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv('DATA_DIR', str(Path('/app/data') if os.getenv('RAILWAY_ENVIRONMENT') else PROJECT_DIR / 'data'))).expanduser().resolve()
CACHE_DIR = DATA_DIR / 'cache'
MODELS_DIR = DATA_DIR / 'models'

VS_CURRENCY = os.getenv('COINGECKO_VS_CURRENCY', 'usd').lower()
COINGECKO_BASE_URL = os.getenv('COINGECKO_BASE_URL', 'https://api.coingecko.com/api/v3').rstrip('/')
COINGECKO_API_KEY = os.getenv('COINGECKO_API_KEY', '').strip()
CACHE_EXPIRY_HOURS = max(0.01, float(os.getenv('CACHE_EXPIRY_HOURS', '24')))
REQUEST_TIMEOUT_SECONDS = max(1.0, float(os.getenv('REQUEST_TIMEOUT_SECONDS', '20')))
TELEMETRY_ENABLED = os.getenv('TELEMETRY_ENABLED', 'true').strip().lower() in {'1', 'true', 'yes', 'on'}
TELEMETRY_INTERVAL_SECONDS = max(5.0, float(os.getenv('TELEMETRY_INTERVAL_SECONDS', '60')))

WINDOW_SIZE = 30
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

# IDs are CoinGecko API IDs, not ticker symbols.
COINS = [
    {'id': 'bitcoin', 'symbol': 'BTC', 'name': 'Bitcoin'},
    {'id': 'ethereum', 'symbol': 'ETH', 'name': 'Ethereum'},
    {'id': 'tether', 'symbol': 'USDT', 'name': 'Tether'},
    {'id': 'binancecoin', 'symbol': 'BNB', 'name': 'BNB'},
    {'id': 'solana', 'symbol': 'SOL', 'name': 'Solana'},
    {'id': 'ripple', 'symbol': 'XRP', 'name': 'XRP'},
    {'id': 'usd-coin', 'symbol': 'USDC', 'name': 'USD Coin'},
    {'id': 'cardano', 'symbol': 'ADA', 'name': 'Cardano'},
    {'id': 'dogecoin', 'symbol': 'DOGE', 'name': 'Dogecoin'},
    {'id': 'avalanche-2', 'symbol': 'AVAX', 'name': 'Avalanche'},
    {'id': 'chainlink', 'symbol': 'LINK', 'name': 'Chainlink'},
    {'id': 'polkadot', 'symbol': 'DOT', 'name': 'Polkadot'},
    {'id': 'litecoin', 'symbol': 'LTC', 'name': 'Litecoin'},
    {'id': 'bitcoin-cash', 'symbol': 'BCH', 'name': 'Bitcoin Cash'},
    {'id': 'stellar', 'symbol': 'XLM', 'name': 'Stellar'},
    {'id': 'uniswap', 'symbol': 'UNI', 'name': 'Uniswap'},
    {'id': 'aave', 'symbol': 'AAVE', 'name': 'Aave'},
    {'id': 'monero', 'symbol': 'XMR', 'name': 'Monero'},
    {'id': 'hedera-hashgraph', 'symbol': 'HBAR', 'name': 'Hedera'},
    {'id': 'kaspa', 'symbol': 'KAS', 'name': 'Kaspa'},
    {'id': 'tron', 'symbol': 'TRX', 'name': 'TRON'},
    {'id': 'shiba-inu', 'symbol': 'SHIB', 'name': 'Shiba Inu'},
    {'id': 'the-open-network', 'symbol': 'TON', 'name': 'Toncoin'},
    {'id': 'sui', 'symbol': 'SUI', 'name': 'Sui'},
    {'id': 'near', 'symbol': 'NEAR', 'name': 'NEAR Protocol'},
    {'id': 'aptos', 'symbol': 'APT', 'name': 'Aptos'},
    {'id': 'internet-computer', 'symbol': 'ICP', 'name': 'Internet Computer'},
    {'id': 'filecoin', 'symbol': 'FIL', 'name': 'Filecoin'},
    {'id': 'cosmos', 'symbol': 'ATOM', 'name': 'Cosmos'},
    {'id': 'algorand', 'symbol': 'ALGO', 'name': 'Algorand'},
    {'id': 'vechain', 'symbol': 'VET', 'name': 'VeChain'},
    {'id': 'render-token', 'symbol': 'RENDER', 'name': 'Render'},
    {'id': 'injective-protocol', 'symbol': 'INJ', 'name': 'Injective'},
    {'id': 'arbitrum', 'symbol': 'ARB', 'name': 'Arbitrum'},
    {'id': 'optimism', 'symbol': 'OP', 'name': 'Optimism'},
    {'id': 'pepe', 'symbol': 'PEPE', 'name': 'Pepe'},
    {'id': 'bonk', 'symbol': 'BONK', 'name': 'Bonk'},
    {'id': 'ethena', 'symbol': 'ENA', 'name': 'Ethena'},
    {'id': 'maker', 'symbol': 'MKR', 'name': 'Maker'},
    {'id': 'dai', 'symbol': 'DAI', 'name': 'Dai'},
    {'id': 'curve-dao-token', 'symbol': 'CRV', 'name': 'Curve DAO'},
    {'id': 'the-graph', 'symbol': 'GRT', 'name': 'The Graph'},
    {'id': 'immutable-x', 'symbol': 'IMX', 'name': 'Immutable'},
    {'id': 'lido-dao', 'symbol': 'LDO', 'name': 'Lido DAO'},
    {'id': 'sonic-3', 'symbol': 'S', 'name': 'Sonic'},
    {'id': 'eos', 'symbol': 'EOS', 'name': 'EOS'},
    {'id': 'tezos', 'symbol': 'XTZ', 'name': 'Tezos'},
    {'id': 'theta-token', 'symbol': 'THETA', 'name': 'Theta Network'},
    {'id': 'neo', 'symbol': 'NEO', 'name': 'NEO'},
    {'id': 'flow', 'symbol': 'FLOW', 'name': 'Flow'},
]
COIN_MAP = {coin['id']: coin for coin in COINS}

HORIZONS = {
    'hourly': {
        1: '1 hour', 2: '2 hours', 3: '3 hours', 6: '6 hours', 12: '12 hours',
        24: '24 hours', 48: '2 days', 72: '3 days', 168: '7 days',
        336: '14 days', 720: '30 days'
    },
    'daily': {1: '1 day', 2: '2 days', 3: '3 days', 7: '7 days', 14: '14 days', 30: '30 days'},
}

FEATURES = [
    'open', 'high', 'low', 'close', 'volume',
    'return_1', 'return_3', 'return_6',
    'sma_7', 'sma_20', 'volatility_7', 'range_pct'
]
