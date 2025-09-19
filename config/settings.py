"""
Configuration settings for the Crypto Trading Assistant
"""
import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base directory path
BASE_DIR = Path(__file__).parent.parent

# API Configuration
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
if not ANTHROPIC_API_KEY:
    raise ValueError("ANTHROPIC_API_KEY environment variable is required")

# Logging Configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_FILE = os.getenv("LOG_FILE", "crypto_trading.log")
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_PATH = LOG_DIR / LOG_FILE

# Trading Configuration
TRADING_MODE = os.getenv("TRADING_MODE", "paper").lower()
DEFAULT_TIMEFRAME = os.getenv("DEFAULT_TIMEFRAME", "1h")
MAX_POSITIONS = int(os.getenv("MAX_POSITIONS", "5"))
RISK_PER_TRADE = float(os.getenv("RISK_PER_TRADE", "0.02"))

# Exchange API Configuration (optional)
EXCHANGE_API_KEY = os.getenv("EXCHANGE_API_KEY", "")
EXCHANGE_SECRET_KEY = os.getenv("EXCHANGE_SECRET_KEY", "")

# Data Storage
DATA_DIR = BASE_DIR / "data" / "storage"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Supported trading pairs
SUPPORTED_PAIRS = [
    'BTC/USDT', 'ETH/USDT', 'BNB/USDT', 'ADA/USDT', 'SOL/USDT',
    'XRP/USDT', 'DOT/USDT', 'DOGE/USDT', 'AVAX/USDT', 'MATIC/USDT'
]

# Default trading parameters
DEFAULT_SETTINGS = {
    'timeframe': DEFAULT_TIMEFRAME,
    'max_positions': MAX_POSITIONS,
    'risk_per_trade': RISK_PER_TRADE,
    'trading_mode': TRADING_MODE,
}

def setup_logging():
    """Set up logging configuration"""
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    simple_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, LOG_LEVEL))
    
    # Clear existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # File handler (detailed logging)
    file_handler = logging.FileHandler(LOG_PATH, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(detailed_formatter)
    root_logger.addHandler(file_handler)
    
    # Console handler (simple logging)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL))
    console_handler.setFormatter(simple_formatter)
    root_logger.addHandler(console_handler)
    
    # Set specific loggers to appropriate levels
    logging.getLogger('anthropic').setLevel(logging.WARNING)
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('httpcore').setLevel(logging.WARNING)
    logging.getLogger('ccxt').setLevel(logging.INFO)
    
    return root_logger

def get_api_keys():
    """Get API keys for trading exchanges"""
    return {
        'binance_api_key': EXCHANGE_API_KEY,
        'binance_api_secret': EXCHANGE_SECRET_KEY
    }

def get_logger(name):
    """Get a logger instance"""
    return logging.getLogger(name)

# Initialize logging when module is imported
setup_logging()
logger = get_logger(__name__)
logger.info("Configuration loaded successfully")