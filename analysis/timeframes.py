import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
import ta
from data.fetcher import BinanceDataFetcher


@dataclass
class TimeframeData:
    direction: str
    strength: int
    key_levels: List[float]
    support: float = None
    resistance: float = None
    bias: str = None
    signal: str = None
    rsi: float = None
    macd: str = None


class TimeframeAnalyzer:
    def __init__(self):
        self.timeframes = {
            '4h': '4h',
            '1h': '1h', 
            '15m': '15m'
        }
        self.fetcher = BinanceDataFetcher()
    
    def _format_symbol(self, symbol: str) -> str:
        """Convert symbol to Binance format (e.g., 'ETH' -> 'ETHUSDT')"""
        if symbol.upper().endswith('USDT'):
            return symbol.upper()
        return f"{symbol.upper()}USDT"
    
    def _get_limit_from_period(self, period: str, interval: str) -> int:
        """Convert period string to limit for Binance API"""
        period_mapping = {
            ('30d', '4h'): 180,   # 30 days * 6 (4h candles per day)
            ('7d', '1h'): 168,    # 7 days * 24 hours
            ('2d', '15m'): 192    # 2 days * 96 (15m candles per day)
        }
        return period_mapping.get((period, interval), 100)
    
    def _fetch_data(self, symbol: str, period: str, interval: str) -> pd.DataFrame:
        """Fetch OHLCV data using BinanceDataFetcher"""
        try:
            formatted_symbol = self._format_symbol(symbol)
            limit = self._get_limit_from_period(period, interval)
            data = self.fetcher.get_klines(formatted_symbol, interval=interval, limit=limit)
            return data
        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            return pd.DataFrame()
    
    def _calculate_sma(self, data: pd.DataFrame, period: int) -> pd.Series:
        """Calculate Simple Moving Average"""
        if len(data) < period:
            return pd.Series([np.nan] * len(data))
        return ta.trend.sma_indicator(data['Close'], window=period)
    
    def _calculate_ema(self, data: pd.DataFrame, period: int) -> pd.Series:
        """Calculate Exponential Moving Average"""
        if len(data) < period:
            return pd.Series([np.nan] * len(data))
        return ta.trend.ema_indicator(data['Close'], window=period)
    
    def _calculate_rsi(self, data: pd.DataFrame, period: int = 14) -> float:
        """Calculate RSI indicator"""
        if len(data) < period + 1:
            return 50.0
        rsi_series = ta.momentum.rsi(data['Close'], window=period)
        return float(rsi_series.iloc[-1]) if not rsi_series.isna().iloc[-1] else 50.0
    
    def _calculate_macd(self, data: pd.DataFrame) -> Tuple[str, float, float]:
        """Calculate MACD indicator"""
        if len(data) < 26:
            return "neutral", 0.0, 0.0
        
        macd = ta.trend.macd(data['Close'])
        macd_signal = ta.trend.macd_signal(data['Close'])
        
        current_macd = macd.iloc[-1] if not macd.isna().iloc[-1] else 0.0
        current_signal = macd_signal.iloc[-1] if not macd_signal.isna().iloc[-1] else 0.0
        
        if current_macd > current_signal:
            trend = "bullish"
        elif current_macd < current_signal:
            trend = "bearish" 
        else:
            trend = "neutral"
            
        return trend, current_macd, current_signal
    
    def _find_support_resistance(self, data: pd.DataFrame) -> Tuple[float, float]:
        """Find key support and resistance levels using pivot points"""
        if len(data) < 20:
            current_price = data['Close'].iloc[-1]
            return current_price * 0.98, current_price * 1.02
        
        highs = data['High'].values
        lows = data['Low'].values
        
        # Find recent swing highs and lows
        resistance_levels = []
        support_levels = []
        
        window = 10
        for i in range(window, len(data) - window):
            # Check for swing high
            if highs[i] == max(highs[i-window:i+window+1]):
                resistance_levels.append(highs[i])
            
            # Check for swing low  
            if lows[i] == min(lows[i-window:i+window+1]):
                support_levels.append(lows[i])
        
        current_price = data['Close'].iloc[-1]
        
        # Find nearest support and resistance
        resistance = min([r for r in resistance_levels if r > current_price], default=current_price * 1.02)
        support = max([s for s in support_levels if s < current_price], default=current_price * 0.98)
        
        return support, resistance
    
    def _determine_trend_strength(self, data: pd.DataFrame) -> int:
        """Calculate trend strength on a scale of 1-10"""
        if len(data) < 50:
            return 5
        
        sma_20 = self._calculate_sma(data, 20)
        sma_50 = self._calculate_sma(data, 50)
        
        current_price = data['Close'].iloc[-1]
        
        # Calculate various strength indicators
        if not sma_20.isna().iloc[-1]:
            price_vs_sma20 = abs(current_price - sma_20.iloc[-1]) / sma_20.iloc[-1] * 100
        else:
            price_vs_sma20 = 0
            
        if len(sma_20) >= 5 and not sma_20.isna().iloc[-5]:
            sma_slope = (sma_20.iloc[-1] - sma_20.iloc[-5]) / sma_20.iloc[-5] * 100
        else:
            sma_slope = 0
        
        # Volume strength (if available)
        volume_strength = 1.0
        if 'Volume' in data.columns and len(data) >= 10:
            avg_volume = data['Volume'].rolling(10).mean().iloc[-1]
            current_volume = data['Volume'].iloc[-1]
            volume_strength = min(current_volume / avg_volume, 2.0) if avg_volume > 0 else 1.0
        
        # Calculate composite strength
        base_strength = 5
        strength_modifier = (price_vs_sma20 * 0.3 + abs(sma_slope) * 0.4 + (volume_strength - 1) * 2)
        
        final_strength = int(base_strength + strength_modifier)
        return max(1, min(10, final_strength))

    def analyze_4h_trend(self, symbol: str) -> Dict[str, Any]:
        """Analyze 4-hour timeframe for higher timeframe bias"""
        data = self._fetch_data(symbol, period="30d", interval="4h")
        
        if data.empty:
            return {
                "direction": "neutral",
                "strength": 5,
                "key_levels": []
            }
        
        current_price = data['Close'].iloc[-1]
        sma_50 = self._calculate_sma(data, 50)
        ema_21 = self._calculate_ema(data, 21)
        
        # Determine trend direction
        if not sma_50.isna().iloc[-1] and not ema_21.isna().iloc[-1]:
            if current_price > sma_50.iloc[-1] and current_price > ema_21.iloc[-1]:
                direction = "bullish"
            elif current_price < sma_50.iloc[-1] and current_price < ema_21.iloc[-1]:
                direction = "bearish"
            else:
                direction = "neutral"
        else:
            direction = "neutral"
        
        strength = self._determine_trend_strength(data)
        support, resistance = self._find_support_resistance(data)
        
        # Key levels based on recent price action
        key_levels = [
            round(support, 2),
            round(resistance, 2),
            round(current_price, 2)
        ]
        
        return {
            "direction": direction,
            "strength": strength, 
            "key_levels": sorted(key_levels)
        }

    def analyze_1h_structure(self, symbol: str) -> Dict[str, Any]:
        """Analyze 1-hour timeframe for session structure"""
        data = self._fetch_data(symbol, period="7d", interval="1h")
        
        if data.empty:
            return {
                "bias": "neutral",
                "support": 0,
                "resistance": 0
            }
        
        current_price = data['Close'].iloc[-1]
        support, resistance = self._find_support_resistance(data)
        
        # Determine structural bias
        ema_20 = self._calculate_ema(data, 20)
        recent_highs = data['High'].rolling(12).max().iloc[-1]
        recent_lows = data['Low'].rolling(12).min().iloc[-1]
        
        if not ema_20.isna().iloc[-1]:
            if current_price > ema_20.iloc[-1] and current_price > (recent_highs + recent_lows) / 2:
                bias = "continuation"
            elif current_price < ema_20.iloc[-1] and current_price < (recent_highs + recent_lows) / 2:
                bias = "reversal"
            else:
                bias = "consolidation"
        else:
            bias = "neutral"
        
        return {
            "bias": bias,
            "support": round(support, 2),
            "resistance": round(resistance, 2)
        }

    def analyze_15m_momentum(self, symbol: str) -> Dict[str, Any]:
        """Analyze 15-minute timeframe for scalping signals"""
        data = self._fetch_data(symbol, period="2d", interval="15m")
        
        if data.empty:
            return {
                "signal": "hold",
                "rsi": 50,
                "macd": "neutral"
            }
        
        rsi = self._calculate_rsi(data, 14)
        macd_trend, _, _ = self._calculate_macd(data)
        
        current_price = data['Close'].iloc[-1]
        ema_9 = self._calculate_ema(data, 9)
        ema_21 = self._calculate_ema(data, 21)
        
        # Generate scalping signal
        signal = "hold"
        
        if not ema_9.isna().iloc[-1] and not ema_21.isna().iloc[-1]:
            if (current_price > ema_9.iloc[-1] and ema_9.iloc[-1] > ema_21.iloc[-1] and 
                rsi > 40 and rsi < 70 and macd_trend == "bullish"):
                signal = "buy"
            elif (current_price < ema_9.iloc[-1] and ema_9.iloc[-1] < ema_21.iloc[-1] and 
                  rsi < 60 and rsi > 30 and macd_trend == "bearish"):
                signal = "sell"
        
        return {
            "signal": signal,
            "rsi": round(rsi, 1),
            "macd": macd_trend
        }

    def cross_timeframe_confluence(self, symbol: str) -> int:
        """Calculate agreement scoring between timeframes"""
        tf_4h = self.analyze_4h_trend(symbol)
        tf_1h = self.analyze_1h_structure(symbol) 
        tf_15m = self.analyze_15m_momentum(symbol)
        
        score = 0
        max_score = 100
        
        # 4H trend weight: 40%
        if tf_4h["direction"] == "bullish":
            score += 40
        elif tf_4h["direction"] == "bearish":
            score -= 40
        
        # 1H structure weight: 35% 
        if tf_1h["bias"] in ["continuation"]:
            score += 35
        elif tf_1h["bias"] in ["reversal"]:
            score -= 35
        
        # 15M momentum weight: 25%
        if tf_15m["signal"] == "buy":
            score += 25
        elif tf_15m["signal"] == "sell":
            score -= 25
        
        # Normalize to 0-100 scale
        normalized_score = max(0, min(100, (score + 100) // 2))
        
        return int(normalized_score)

    def generate_timeframe_bias(self, symbol: str) -> Dict[str, Any]:
        """Generate overall market direction assessment"""
        tf_4h = self.analyze_4h_trend(symbol)
        tf_1h = self.analyze_1h_structure(symbol)
        tf_15m = self.analyze_15m_momentum(symbol)
        confluence_score = self.cross_timeframe_confluence(symbol)
        
        # Determine overall bias
        bullish_signals = 0
        bearish_signals = 0
        
        if tf_4h["direction"] == "bullish":
            bullish_signals += 2  # Higher weight
        elif tf_4h["direction"] == "bearish":
            bearish_signals += 2
            
        if tf_1h["bias"] == "continuation":
            if tf_4h["direction"] in ["bullish", "neutral"]:
                bullish_signals += 1
            else:
                bearish_signals += 1
        elif tf_1h["bias"] == "reversal":
            if tf_4h["direction"] == "bullish":
                bearish_signals += 1
            elif tf_4h["direction"] == "bearish":
                bullish_signals += 1
                
        if tf_15m["signal"] == "buy":
            bullish_signals += 1
        elif tf_15m["signal"] == "sell":
            bearish_signals += 1
        
        if bullish_signals > bearish_signals:
            overall_bias = "bullish"
        elif bearish_signals > bullish_signals:
            overall_bias = "bearish"
        else:
            overall_bias = "neutral"
        
        return {
            "4h_trend": tf_4h,
            "1h_structure": tf_1h,
            "15m_momentum": tf_15m,
            "confluence_score": confluence_score,
            "overall_bias": overall_bias
        }