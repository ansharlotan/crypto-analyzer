import time
import requests
import pandas as pd
from typing import Dict, List, Optional, Union
import json
import threading
import logging


class BinanceDataFetcher:
    """
    A comprehensive data fetcher for Binance API with rate limiting, caching, and retry logic.
    """
    
    def __init__(self, base_url: str = "https://api.binance.com"):
        self.base_url = base_url
        self.session = requests.Session()
        
        # Rate limiting: 1000 requests per minute (16.67 per second)
        self.rate_limit = 1000 / 60  # requests per second
        self.last_request_time = 0
        self.rate_limit_lock = threading.Lock()
        
        # Cache configuration (30-second cache)
        self.cache = {}
        self.cache_ttl = 30  # seconds
        self.cache_lock = threading.Lock()
        
        # Retry configuration
        self.max_retries = 3
        self.base_delay = 1  # seconds
        self.max_delay = 30  # seconds
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
    def _enforce_rate_limit(self):
        """Enforce rate limiting to stay within API limits."""
        with self.rate_limit_lock:
            current_time = time.time()
            time_since_last = current_time - self.last_request_time
            min_interval = 1.0 / self.rate_limit
            
            if time_since_last < min_interval:
                sleep_time = min_interval - time_since_last
                time.sleep(sleep_time)
            
            self.last_request_time = time.time()
    
    def _get_cache_key(self, endpoint: str, params: Dict) -> str:
        """Generate a cache key from endpoint and parameters."""
        params_str = json.dumps(params, sort_keys=True)
        return f"{endpoint}:{params_str}"
    
    def _get_from_cache(self, cache_key: str) -> Optional[Dict]:
        """Retrieve data from cache if still valid."""
        with self.cache_lock:
            if cache_key in self.cache:
                cached_data, timestamp = self.cache[cache_key]
                if time.time() - timestamp < self.cache_ttl:
                    return cached_data
                else:
                    del self.cache[cache_key]
        return None
    
    def _set_cache(self, cache_key: str, data: Dict):
        """Store data in cache with timestamp."""
        with self.cache_lock:
            self.cache[cache_key] = (data, time.time())
    
    def _make_request(self, endpoint: str, params: Dict = None) -> Dict:
        """
        Make a request to Binance API with rate limiting, caching, and retry logic.
        """
        if params is None:
            params = {}
        
        # Check cache first
        cache_key = self._get_cache_key(endpoint, params)
        cached_data = self._get_from_cache(cache_key)
        if cached_data:
            return cached_data
        
        url = f"{self.base_url}{endpoint}"
        
        for attempt in range(self.max_retries + 1):
            try:
                # Enforce rate limiting
                self._enforce_rate_limit()
                
                response = self.session.get(url, params=params, timeout=30)
                
                if response.status_code == 200:
                    data = response.json()
                    self._set_cache(cache_key, data)
                    return data
                elif response.status_code == 429:  # Rate limit exceeded
                    retry_after = int(response.headers.get('Retry-After', 60))
                    self.logger.warning(f"Rate limit exceeded. Waiting {retry_after} seconds.")
                    time.sleep(retry_after)
                    continue
                else:
                    response.raise_for_status()
                    
            except requests.exceptions.RequestException as e:
                if attempt == self.max_retries:
                    self.logger.error(f"Failed to fetch data after {self.max_retries} retries: {e}")
                    raise
                
                # Exponential backoff
                delay = min(self.base_delay * (2 ** attempt), self.max_delay)
                self.logger.warning(f"Request failed (attempt {attempt + 1}), retrying in {delay}s: {e}")
                time.sleep(delay)
        
        raise Exception(f"Failed to fetch data from {endpoint} after {self.max_retries} retries")
    
    def _validate_symbol(self, symbol: str) -> str:
        """Validate and normalize symbol format."""
        if not symbol or not isinstance(symbol, str):
            raise ValueError("Symbol must be a non-empty string")
        return symbol.upper()
    
    def _standardize_timestamp(self, timestamp: Union[int, float]) -> pd.Timestamp:
        """Convert timestamp to standardized pandas timestamp."""
        if isinstance(timestamp, (int, float)):
            # Binance timestamps are in milliseconds
            return pd.to_datetime(timestamp, unit='ms')
        return pd.to_datetime(timestamp)
    
    def get_current_price(self, symbol: str = 'ETHUSDT') -> Dict:
        """
        Get current price for a symbol.
        
        Args:
            symbol: Trading pair symbol (e.g., 'ETHUSDT')
            
        Returns:
            Dict with current price data
        """
        symbol = self._validate_symbol(symbol)
        
        try:
            data = self._make_request('/api/v3/ticker/price', {'symbol': symbol})
            
            # Validate and convert data
            price = float(data['price'])
            
            return {
                'symbol': data['symbol'],
                'price': price,
                'timestamp': pd.Timestamp.now()
            }
        except Exception as e:
            self.logger.error(f"Error fetching current price for {symbol}: {e}")
            raise
    
    def get_klines(self, symbol: str, interval: str = '15m', limit: int = 24) -> pd.DataFrame:
        """
        Get OHLCV kline data for a symbol.
        
        Args:
            symbol: Trading pair symbol
            interval: Kline interval (1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d, 3d, 1w, 1M)
            limit: Number of klines to retrieve (max 1000)
            
        Returns:
            pandas DataFrame with OHLCV data
        """
        symbol = self._validate_symbol(symbol)
        
        if limit > 1000:
            raise ValueError("Limit cannot exceed 1000")
        
        try:
            data = self._make_request('/api/v3/klines', {
                'symbol': symbol,
                'interval': interval,
                'limit': limit
            })
            
            # Convert to DataFrame with proper column names
            df = pd.DataFrame(data, columns=[
                'open_time', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_asset_volume', 'number_of_trades',
                'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
            ])
            
            # Convert data types and standardize timestamps
            numeric_columns = ['open', 'high', 'low', 'close', 'volume', 
                             'quote_asset_volume', 'taker_buy_base_asset_volume', 
                             'taker_buy_quote_asset_volume']
            
            for col in numeric_columns:
                df[col] = pd.to_numeric(df[col])
            
            df['open_time'] = df['open_time'].apply(self._standardize_timestamp)
            df['close_time'] = df['close_time'].apply(self._standardize_timestamp)
            df['number_of_trades'] = df['number_of_trades'].astype(int)
            
            # Drop unnecessary column
            df = df.drop('ignore', axis=1)
            
            # Set timestamp as index
            df.set_index('open_time', inplace=True)
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error fetching klines for {symbol}: {e}")
            raise
    
    def get_24h_ticker(self, symbol: str) -> Dict:
        """
        Get 24-hour ticker statistics for a symbol.
        
        Args:
            symbol: Trading pair symbol
            
        Returns:
            Dict with 24h ticker data including volume, change, high/low
        """
        symbol = self._validate_symbol(symbol)
        
        try:
            data = self._make_request('/api/v3/ticker/24hr', {'symbol': symbol})
            
            # Validate and convert data
            return {
                'symbol': data['symbol'],
                'price_change': float(data['priceChange']),
                'price_change_percent': float(data['priceChangePercent']),
                'weighted_avg_price': float(data['weightedAvgPrice']),
                'prev_close_price': float(data['prevClosePrice']),
                'last_price': float(data['lastPrice']),
                'bid_price': float(data['bidPrice']),
                'ask_price': float(data['askPrice']),
                'open_price': float(data['openPrice']),
                'high_price': float(data['highPrice']),
                'low_price': float(data['lowPrice']),
                'volume': float(data['volume']),
                'quote_volume': float(data['quoteVolume']),
                'open_time': self._standardize_timestamp(int(data['openTime'])),
                'close_time': self._standardize_timestamp(int(data['closeTime'])),
                'first_id': int(data['firstId']),
                'last_id': int(data['lastId']),
                'count': int(data['count'])
            }
            
        except Exception as e:
            self.logger.error(f"Error fetching 24h ticker for {symbol}: {e}")
            raise
    
    def get_order_book(self, symbol: str, limit: int = 5) -> Dict:
        """
        Get order book for a symbol.
        
        Args:
            symbol: Trading pair symbol
            limit: Number of entries to retrieve (5, 10, 20, 50, 100, 500, 1000, 5000)
            
        Returns:
            Dict with bid/ask data as pandas DataFrames
        """
        symbol = self._validate_symbol(symbol)
        
        valid_limits = [5, 10, 20, 50, 100, 500, 1000, 5000]
        if limit not in valid_limits:
            raise ValueError(f"Limit must be one of: {valid_limits}")
        
        try:
            data = self._make_request('/api/v3/depth', {
                'symbol': symbol,
                'limit': limit
            })
            
            # Convert bids and asks to DataFrames
            bids_df = pd.DataFrame(data['bids'], columns=['price', 'quantity'])
            asks_df = pd.DataFrame(data['asks'], columns=['price', 'quantity'])
            
            # Convert to numeric
            bids_df['price'] = pd.to_numeric(bids_df['price'])
            bids_df['quantity'] = pd.to_numeric(bids_df['quantity'])
            asks_df['price'] = pd.to_numeric(asks_df['price'])
            asks_df['quantity'] = pd.to_numeric(asks_df['quantity'])
            
            return {
                'symbol': symbol,
                'last_update_id': data['lastUpdateId'],
                'bids': bids_df,
                'asks': asks_df,
                'timestamp': pd.Timestamp.now()
            }
            
        except Exception as e:
            self.logger.error(f"Error fetching order book for {symbol}: {e}")
            raise
    
    def get_multiple_prices(self, symbols: List[str]) -> pd.DataFrame:
        """
        Get current prices for multiple symbols simultaneously.
        
        Args:
            symbols: List of trading pair symbols
            
        Returns:
            pandas DataFrame with price data for all symbols
        """
        validated_symbols = [self._validate_symbol(symbol) for symbol in symbols]
        
        try:
            # Use the ticker/price endpoint without symbol parameter to get all prices
            data = self._make_request('/api/v3/ticker/price')
            
            # Filter for requested symbols and convert to DataFrame
            filtered_data = [item for item in data if item['symbol'] in validated_symbols]
            
            if not filtered_data:
                raise ValueError("No valid symbols found in the response")
            
            df = pd.DataFrame(filtered_data)
            df['price'] = pd.to_numeric(df['price'])
            df['timestamp'] = pd.Timestamp.now()
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error fetching multiple prices: {e}")
            raise
    
    def get_multiple_tickers(self, symbols: List[str]) -> pd.DataFrame:
        """
        Get 24h ticker data for multiple symbols simultaneously.
        
        Args:
            symbols: List of trading pair symbols
            
        Returns:
            pandas DataFrame with 24h ticker data for all symbols
        """
        validated_symbols = [self._validate_symbol(symbol) for symbol in symbols]
        
        try:
            # Get all 24h ticker data
            data = self._make_request('/api/v3/ticker/24hr')
            
            # Filter for requested symbols
            filtered_data = [item for item in data if item['symbol'] in validated_symbols]
            
            if not filtered_data:
                raise ValueError("No valid symbols found in the response")
            
            # Convert to DataFrame with proper data types
            df = pd.DataFrame(filtered_data)
            
            numeric_columns = [
                'priceChange', 'priceChangePercent', 'weightedAvgPrice',
                'prevClosePrice', 'lastPrice', 'bidPrice', 'askPrice',
                'openPrice', 'highPrice', 'lowPrice', 'volume', 'quoteVolume'
            ]
            
            for col in numeric_columns:
                df[col] = pd.to_numeric(df[col])
            
            # Standardize timestamps
            df['openTime'] = df['openTime'].apply(lambda x: self._standardize_timestamp(int(x)))
            df['closeTime'] = df['closeTime'].apply(lambda x: self._standardize_timestamp(int(x)))
            
            # Convert integer columns
            int_columns = ['firstId', 'lastId', 'count']
            for col in int_columns:
                df[col] = df[col].astype(int)
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error fetching multiple tickers: {e}")
            raise
    
    def clear_cache(self):
        """Clear all cached data."""
        with self.cache_lock:
            self.cache.clear()
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics."""
        with self.cache_lock:
            total_items = len(self.cache)
            expired_items = 0
            current_time = time.time()
            
            for _, (_, timestamp) in self.cache.items():
                if current_time - timestamp >= self.cache_ttl:
                    expired_items += 1
            
            return {
                'total_items': total_items,
                'active_items': total_items - expired_items,
                'expired_items': expired_items,
                'cache_ttl_seconds': self.cache_ttl
            }