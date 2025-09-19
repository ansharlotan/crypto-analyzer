"""
Technical Analysis Indicators for Crypto Trading
Comprehensive indicators using the 'ta' library with crypto-specific tuning
"""

import numpy as np
import pandas as pd
import ta
from typing import Dict, Any, Optional, Union
import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)


class InsufficientDataError(Exception):
    """Raised when there's insufficient data for indicator calculation."""
    pass


def _validate_data(data: pd.Series, min_periods: int, name: str) -> None:
    """Validate input data for indicator calculations."""
    if data is None or len(data) < min_periods:
        raise InsufficientDataError(
            f"Insufficient data for {name}. Need at least {min_periods} periods, got {len(data) if data is not None else 0}"
        )
    
    if data.isna().all():
        raise InsufficientDataError(f"All data is NaN for {name}")


def _calculate_signal_strength(value: float, thresholds: Dict[str, float], 
                             reverse: bool = False) -> int:
    """
    Calculate signal strength on a scale of 1-10 based on threshold values.
    
    Args:
        value: Current indicator value
        thresholds: Dictionary with 'oversold', 'neutral', 'overbought' keys
        reverse: If True, higher values indicate weaker signals
    
    Returns:
        Signal strength from 1 (weakest) to 10 (strongest)
    """
    if pd.isna(value):
        return 5  # Neutral for NaN values
    
    oversold = thresholds['oversold']
    neutral = thresholds['neutral']
    overbought = thresholds['overbought']
    
    if not reverse:
        if value <= oversold:
            return 10  # Strong buy signal
        elif value <= (oversold + neutral) / 2:
            return 8
        elif value <= neutral:
            return 6
        elif value <= (neutral + overbought) / 2:
            return 4
        elif value <= overbought:
            return 2
        else:
            return 1  # Strong sell signal
    else:
        if value >= overbought:
            return 10
        elif value >= (overbought + neutral) / 2:
            return 8
        elif value >= neutral:
            return 6
        elif value >= (neutral + oversold) / 2:
            return 4
        elif value >= oversold:
            return 2
        else:
            return 1


# MOMENTUM INDICATORS

def rsi(close: pd.Series, window: int = 14) -> Dict[str, Any]:
    """
    Calculate RSI (Relative Strength Index) with crypto-specific tuning.
    
    Args:
        close: Close price series
        window: Period for RSI calculation (default 14 for crypto)
    
    Returns:
        Dictionary with RSI values, current value, and signal strength
    """
    _validate_data(close, window + 5, "RSI")
    
    try:
        rsi_values = ta.momentum.RSIIndicator(close=close, window=window).rsi()
        current_rsi = rsi_values.iloc[-1]
        
        # Crypto-specific thresholds (more sensitive than traditional 30/70)
        thresholds = {'oversold': 25, 'neutral': 50, 'overbought': 75}
        signal_strength = _calculate_signal_strength(current_rsi, thresholds)
        
        return {
            'values': rsi_values,
            'current': current_rsi,
            'signal_strength': signal_strength,
            'interpretation': 'oversold' if current_rsi <= 25 else 'overbought' if current_rsi >= 75 else 'neutral',
            'thresholds': thresholds
        }
    except Exception as e:
        raise InsufficientDataError(f"RSI calculation failed: {str(e)}")


def macd(close: pd.Series, window_fast: int = 12, window_slow: int = 26, 
         window_sign: int = 9) -> Dict[str, Any]:
    """
    Calculate MACD (Moving Average Convergence Divergence).
    
    Args:
        close: Close price series
        window_fast: Fast EMA period
        window_slow: Slow EMA period
        window_sign: Signal line EMA period
    
    Returns:
        Dictionary with MACD line, signal line, histogram, and signal strength
    """
    _validate_data(close, window_slow + window_sign, "MACD")
    
    try:
        macd_indicator = ta.trend.MACD(close=close, window_fast=window_fast, 
                                      window_slow=window_slow, window_sign=window_sign)
        
        macd_line = macd_indicator.macd()
        macd_signal = macd_indicator.macd_signal()
        macd_histogram = macd_indicator.macd_diff()
        
        current_histogram = macd_histogram.iloc[-1]
        prev_histogram = macd_histogram.iloc[-2]
        
        # Signal strength based on histogram momentum and crossover
        if pd.isna(current_histogram) or pd.isna(prev_histogram):
            signal_strength = 5
        elif current_histogram > 0 and prev_histogram <= 0:
            signal_strength = 9  # Bullish crossover
        elif current_histogram < 0 and prev_histogram >= 0:
            signal_strength = 2  # Bearish crossover
        elif current_histogram > prev_histogram and current_histogram > 0:
            signal_strength = 7  # Strengthening bullish
        elif current_histogram < prev_histogram and current_histogram < 0:
            signal_strength = 3  # Strengthening bearish
        else:
            signal_strength = 5  # Neutral
        
        return {
            'macd': macd_line,
            'signal': macd_signal,
            'histogram': macd_histogram,
            'current_histogram': current_histogram,
            'signal_strength': signal_strength,
            'interpretation': 'bullish' if current_histogram > 0 else 'bearish' if current_histogram < 0 else 'neutral'
        }
    except Exception as e:
        raise InsufficientDataError(f"MACD calculation failed: {str(e)}")


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, 
               k_window: int = 14, d_window: int = 3) -> Dict[str, Any]:
    """
    Calculate Stochastic Oscillator.
    
    Args:
        high: High price series
        low: Low price series  
        close: Close price series
        k_window: %K period
        d_window: %D period
    
    Returns:
        Dictionary with %K, %D values and signal strength
    """
    _validate_data(close, k_window + d_window, "Stochastic")
    
    try:
        stoch_indicator = ta.momentum.StochasticOscillator(
            high=high, low=low, close=close, 
            window=k_window, smooth_window=d_window
        )
        
        stoch_k = stoch_indicator.stoch()
        stoch_d = stoch_indicator.stoch_signal()
        
        current_k = stoch_k.iloc[-1]
        current_d = stoch_d.iloc[-1]
        
        # Crypto-specific thresholds
        thresholds = {'oversold': 20, 'neutral': 50, 'overbought': 80}
        signal_strength = _calculate_signal_strength(current_k, thresholds)
        
        return {
            'k_percent': stoch_k,
            'd_percent': stoch_d,
            'current_k': current_k,
            'current_d': current_d,
            'signal_strength': signal_strength,
            'interpretation': 'oversold' if current_k <= 20 else 'overbought' if current_k >= 80 else 'neutral',
            'thresholds': thresholds
        }
    except Exception as e:
        raise InsufficientDataError(f"Stochastic calculation failed: {str(e)}")


def williams_r(high: pd.Series, low: pd.Series, close: pd.Series, 
               lbp: int = 14) -> Dict[str, Any]:
    """
    Calculate Williams %R oscillator.
    
    Args:
        high: High price series
        low: Low price series
        close: Close price series
        lbp: Look back period
    
    Returns:
        Dictionary with Williams %R values and signal strength
    """
    _validate_data(close, lbp, "Williams %R")
    
    try:
        wr_values = ta.momentum.WilliamsRIndicator(
            high=high, low=low, close=close, lbp=lbp
        ).williams_r()
        
        current_wr = wr_values.iloc[-1]
        
        # Williams %R thresholds (negative values)
        thresholds = {'oversold': -80, 'neutral': -50, 'overbought': -20}
        signal_strength = _calculate_signal_strength(current_wr, thresholds, reverse=True)
        
        return {
            'values': wr_values,
            'current': current_wr,
            'signal_strength': signal_strength,
            'interpretation': 'oversold' if current_wr <= -80 else 'overbought' if current_wr >= -20 else 'neutral',
            'thresholds': thresholds
        }
    except Exception as e:
        raise InsufficientDataError(f"Williams %R calculation failed: {str(e)}")


# TREND INDICATORS

def sma(close: pd.Series, window: int = 20) -> Dict[str, Any]:
    """
    Calculate Simple Moving Average.
    
    Args:
        close: Close price series
        window: Period for SMA
    
    Returns:
        Dictionary with SMA values and trend analysis
    """
    _validate_data(close, window, "SMA")
    
    try:
        sma_values = ta.trend.SMAIndicator(close=close, window=window).sma_indicator()
        current_price = close.iloc[-1]
        current_sma = sma_values.iloc[-1]
        
        # Calculate trend strength based on price vs SMA
        price_diff_pct = ((current_price - current_sma) / current_sma) * 100
        
        if price_diff_pct > 5:
            signal_strength = 9
        elif price_diff_pct > 2:
            signal_strength = 7
        elif price_diff_pct > 0:
            signal_strength = 6
        elif price_diff_pct > -2:
            signal_strength = 4
        elif price_diff_pct > -5:
            signal_strength = 3
        else:
            signal_strength = 1
        
        return {
            'values': sma_values,
            'current': current_sma,
            'signal_strength': signal_strength,
            'price_vs_sma': price_diff_pct,
            'interpretation': 'bullish' if current_price > current_sma else 'bearish'
        }
    except Exception as e:
        raise InsufficientDataError(f"SMA calculation failed: {str(e)}")


def ema(close: pd.Series, window: int = 20) -> Dict[str, Any]:
    """
    Calculate Exponential Moving Average.
    
    Args:
        close: Close price series
        window: Period for EMA
    
    Returns:
        Dictionary with EMA values and trend analysis
    """
    _validate_data(close, window, "EMA")
    
    try:
        ema_values = ta.trend.EMAIndicator(close=close, window=window).ema_indicator()
        current_price = close.iloc[-1]
        current_ema = ema_values.iloc[-1]
        
        # Calculate trend strength
        price_diff_pct = ((current_price - current_ema) / current_ema) * 100
        
        if price_diff_pct > 5:
            signal_strength = 9
        elif price_diff_pct > 2:
            signal_strength = 7
        elif price_diff_pct > 0:
            signal_strength = 6
        elif price_diff_pct > -2:
            signal_strength = 4
        elif price_diff_pct > -5:
            signal_strength = 3
        else:
            signal_strength = 1
        
        return {
            'values': ema_values,
            'current': current_ema,
            'signal_strength': signal_strength,
            'price_vs_ema': price_diff_pct,
            'interpretation': 'bullish' if current_price > current_ema else 'bearish'
        }
    except Exception as e:
        raise InsufficientDataError(f"EMA calculation failed: {str(e)}")


def bollinger_bands(close: pd.Series, window: int = 20, 
                   window_dev: int = 2) -> Dict[str, Any]:
    """
    Calculate Bollinger Bands.
    
    Args:
        close: Close price series
        window: Period for middle band (SMA)
        window_dev: Number of standard deviations
    
    Returns:
        Dictionary with upper, middle, lower bands and signal analysis
    """
    _validate_data(close, window, "Bollinger Bands")
    
    try:
        bb_indicator = ta.volatility.BollingerBands(
            close=close, window=window, window_dev=window_dev
        )
        
        bb_upper = bb_indicator.bollinger_hband()
        bb_middle = bb_indicator.bollinger_mavg() 
        bb_lower = bb_indicator.bollinger_lband()
        bb_width = bb_indicator.bollinger_wband()
        
        current_price = close.iloc[-1]
        current_upper = bb_upper.iloc[-1]
        current_middle = bb_middle.iloc[-1]
        current_lower = bb_lower.iloc[-1]
        
        # Calculate position within bands (0-1 scale)
        band_position = (current_price - current_lower) / (current_upper - current_lower)
        
        if band_position >= 0.9:
            signal_strength = 2  # Near upper band - overbought
        elif band_position >= 0.7:
            signal_strength = 4
        elif band_position <= 0.1:
            signal_strength = 9  # Near lower band - oversold
        elif band_position <= 0.3:
            signal_strength = 7
        else:
            signal_strength = 5  # Middle area
        
        return {
            'upper': bb_upper,
            'middle': bb_middle,
            'lower': bb_lower,
            'width': bb_width,
            'band_position': band_position,
            'signal_strength': signal_strength,
            'interpretation': 'overbought' if band_position >= 0.8 else 'oversold' if band_position <= 0.2 else 'neutral'
        }
    except Exception as e:
        raise InsufficientDataError(f"Bollinger Bands calculation failed: {str(e)}")


def adx(high: pd.Series, low: pd.Series, close: pd.Series, 
        window: int = 14) -> Dict[str, Any]:
    """
    Calculate ADX (Average Directional Index) for trend strength.
    
    Args:
        high: High price series
        low: Low price series
        close: Close price series
        window: Period for ADX calculation
    
    Returns:
        Dictionary with ADX, +DI, -DI values and trend strength
    """
    _validate_data(close, window * 2, "ADX")
    
    try:
        adx_indicator = ta.trend.ADXIndicator(
            high=high, low=low, close=close, window=window
        )
        
        adx_values = adx_indicator.adx()
        adx_pos = adx_indicator.adx_pos()
        adx_neg = adx_indicator.adx_neg()
        
        current_adx = adx_values.iloc[-1]
        current_pos_di = adx_pos.iloc[-1]
        current_neg_di = adx_neg.iloc[-1]
        
        # ADX strength interpretation
        if current_adx >= 50:
            signal_strength = 10  # Very strong trend
        elif current_adx >= 40:
            signal_strength = 8
        elif current_adx >= 30:
            signal_strength = 6
        elif current_adx >= 20:
            signal_strength = 4
        else:
            signal_strength = 2  # Weak trend
        
        trend_direction = 'bullish' if current_pos_di > current_neg_di else 'bearish'
        
        return {
            'adx': adx_values,
            'plus_di': adx_pos,
            'minus_di': adx_neg,
            'current_adx': current_adx,
            'signal_strength': signal_strength,
            'trend_direction': trend_direction,
            'interpretation': f"{'Strong' if current_adx >= 25 else 'Weak'} {trend_direction} trend"
        }
    except Exception as e:
        raise InsufficientDataError(f"ADX calculation failed: {str(e)}")


# VOLUME INDICATORS

def volume_sma(volume: pd.Series, window: int = 20) -> Dict[str, Any]:
    """
    Calculate Volume Simple Moving Average.
    
    Args:
        volume: Volume series
        window: Period for volume SMA
    
    Returns:
        Dictionary with volume SMA and current volume analysis
    """
    _validate_data(volume, window, "Volume SMA")
    
    try:
        # Use SMAIndicator with volume data instead of non-existent VolumeSMAIndicator
        vol_sma = ta.trend.SMAIndicator(close=volume, window=window).sma_indicator()
        
        current_volume = volume.iloc[-1]
        current_vol_sma = vol_sma.iloc[-1]
        
        # Volume spike analysis
        volume_ratio = current_volume / current_vol_sma if current_vol_sma != 0 else 1
        
        if volume_ratio >= 3:
            signal_strength = 10  # Massive volume spike
        elif volume_ratio >= 2:
            signal_strength = 8
        elif volume_ratio >= 1.5:
            signal_strength = 7
        elif volume_ratio >= 1.2:
            signal_strength = 6
        elif volume_ratio >= 0.8:
            signal_strength = 5
        else:
            signal_strength = 3  # Below average volume
        
        return {
            'volume_sma': vol_sma,
            'current_volume': current_volume,
            'current_sma': current_vol_sma,
            'volume_ratio': volume_ratio,
            'signal_strength': signal_strength,
            'interpretation': 'high_volume' if volume_ratio >= 1.5 else 'low_volume' if volume_ratio <= 0.7 else 'normal_volume'
        }
    except Exception as e:
        raise InsufficientDataError(f"Volume SMA calculation failed: {str(e)}")


def on_balance_volume(close: pd.Series, volume: pd.Series) -> Dict[str, Any]:
    """
    Calculate On Balance Volume (OBV).
    
    Args:
        close: Close price series
        volume: Volume series
    
    Returns:
        Dictionary with OBV values and trend analysis
    """
    _validate_data(close, 10, "OBV")
    _validate_data(volume, 10, "OBV Volume")
    
    try:
        obv_values = ta.volume.OnBalanceVolumeIndicator(
            close=close, volume=volume
        ).on_balance_volume()
        
        current_obv = obv_values.iloc[-1]
        prev_obv = obv_values.iloc[-10] if len(obv_values) >= 10 else obv_values.iloc[0]
        
        # OBV trend analysis
        obv_change_pct = ((current_obv - prev_obv) / abs(prev_obv)) * 100 if prev_obv != 0 else 0
        
        if obv_change_pct > 20:
            signal_strength = 9  # Strong bullish volume
        elif obv_change_pct > 10:
            signal_strength = 7
        elif obv_change_pct > 5:
            signal_strength = 6
        elif obv_change_pct > -5:
            signal_strength = 5
        elif obv_change_pct > -10:
            signal_strength = 4
        elif obv_change_pct > -20:
            signal_strength = 3
        else:
            signal_strength = 1  # Strong bearish volume
        
        return {
            'values': obv_values,
            'current': current_obv,
            'change_percent': obv_change_pct,
            'signal_strength': signal_strength,
            'interpretation': 'bullish_volume' if obv_change_pct > 5 else 'bearish_volume' if obv_change_pct < -5 else 'neutral_volume'
        }
    except Exception as e:
        raise InsufficientDataError(f"OBV calculation failed: {str(e)}")


def chaikin_money_flow(high: pd.Series, low: pd.Series, close: pd.Series, 
                      volume: pd.Series, window: int = 20) -> Dict[str, Any]:
    """
    Calculate Chaikin Money Flow (CMF).
    
    Args:
        high: High price series
        low: Low price series
        close: Close price series
        volume: Volume series
        window: Period for CMF calculation
    
    Returns:
        Dictionary with CMF values and money flow analysis
    """
    _validate_data(close, window, "Chaikin Money Flow")
    
    try:
        cmf_values = ta.volume.ChaikinMoneyFlowIndicator(
            high=high, low=low, close=close, volume=volume, window=window
        ).chaikin_money_flow()
        
        current_cmf = cmf_values.iloc[-1]
        
        # CMF signal strength (ranges from -1 to 1)
        if current_cmf >= 0.3:
            signal_strength = 9  # Strong buying pressure
        elif current_cmf >= 0.15:
            signal_strength = 7
        elif current_cmf >= 0.05:
            signal_strength = 6
        elif current_cmf >= -0.05:
            signal_strength = 5
        elif current_cmf >= -0.15:
            signal_strength = 4
        elif current_cmf >= -0.3:
            signal_strength = 3
        else:
            signal_strength = 1  # Strong selling pressure
        
        return {
            'values': cmf_values,
            'current': current_cmf,
            'signal_strength': signal_strength,
            'interpretation': 'buying_pressure' if current_cmf > 0.1 else 'selling_pressure' if current_cmf < -0.1 else 'neutral_flow'
        }
    except Exception as e:
        raise InsufficientDataError(f"Chaikin Money Flow calculation failed: {str(e)}")


# VOLATILITY INDICATORS

def average_true_range(high: pd.Series, low: pd.Series, close: pd.Series, 
                      window: int = 14) -> Dict[str, Any]:
    """
    Calculate Average True Range (ATR) for volatility measurement.
    
    Args:
        high: High price series
        low: Low price series
        close: Close price series
        window: Period for ATR calculation
    
    Returns:
        Dictionary with ATR values and volatility analysis
    """
    _validate_data(close, window + 1, "ATR")
    
    try:
        atr_values = ta.volatility.AverageTrueRange(
            high=high, low=low, close=close, window=window
        ).average_true_range()
        
        current_atr = atr_values.iloc[-1]
        current_price = close.iloc[-1]
        
        # ATR as percentage of price for normalization
        atr_percentage = (current_atr / current_price) * 100
        
        # Volatility classification for crypto (higher than traditional markets)
        if atr_percentage >= 8:
            signal_strength = 10  # Extremely high volatility
        elif atr_percentage >= 6:
            signal_strength = 8
        elif atr_percentage >= 4:
            signal_strength = 6
        elif atr_percentage >= 2:
            signal_strength = 4
        else:
            signal_strength = 2  # Low volatility
        
        return {
            'values': atr_values,
            'current': current_atr,
            'atr_percentage': atr_percentage,
            'signal_strength': signal_strength,
            'interpretation': 'high_volatility' if atr_percentage >= 5 else 'moderate_volatility' if atr_percentage >= 2 else 'low_volatility'
        }
    except Exception as e:
        raise InsufficientDataError(f"ATR calculation failed: {str(e)}")


def keltner_channels(high: pd.Series, low: pd.Series, close: pd.Series, 
                    window: int = 20, window_atr: int = 10, 
                    fillna: bool = False, original_version: bool = True) -> Dict[str, Any]:
    """
    Calculate Keltner Channels.
    
    Args:
        high: High price series
        low: Low price series
        close: Close price series
        window: Period for middle line (EMA)
        window_atr: Period for ATR calculation
        fillna: Fill NaN values
        original_version: Use original Keltner Channel formula
    
    Returns:
        Dictionary with upper, middle, lower channels and position analysis
    """
    _validate_data(close, max(window, window_atr), "Keltner Channels")
    
    try:
        kc_indicator = ta.volatility.KeltnerChannel(
            high=high, low=low, close=close, window=window, 
            window_atr=window_atr, fillna=fillna, 
            original_version=original_version
        )
        
        kc_upper = kc_indicator.keltner_channel_hband()
        kc_middle = kc_indicator.keltner_channel_mband()
        kc_lower = kc_indicator.keltner_channel_lband()
        kc_width = kc_indicator.keltner_channel_wband()
        
        current_price = close.iloc[-1]
        current_upper = kc_upper.iloc[-1]
        current_middle = kc_middle.iloc[-1]
        current_lower = kc_lower.iloc[-1]
        
        # Position within channels
        if current_upper == current_lower:
            channel_position = 0.5
        else:
            channel_position = (current_price - current_lower) / (current_upper - current_lower)
        
        # Signal strength based on channel position
        if channel_position >= 0.9:
            signal_strength = 2  # Near upper channel - potential reversal
        elif channel_position >= 0.7:
            signal_strength = 4
        elif channel_position <= 0.1:
            signal_strength = 9  # Near lower channel - potential reversal
        elif channel_position <= 0.3:
            signal_strength = 7
        else:
            signal_strength = 5  # Middle area
        
        return {
            'upper': kc_upper,
            'middle': kc_middle,
            'lower': kc_lower,
            'width': kc_width,
            'channel_position': channel_position,
            'signal_strength': signal_strength,
            'interpretation': 'overbought' if channel_position >= 0.8 else 'oversold' if channel_position <= 0.2 else 'neutral'
        }
    except Exception as e:
        raise InsufficientDataError(f"Keltner Channels calculation failed: {str(e)}")


# UTILITY FUNCTIONS

def get_all_indicators(data: pd.DataFrame, **kwargs) -> Dict[str, Dict[str, Any]]:
    """
    Calculate all indicators for a given dataset.
    
    Args:
        data: DataFrame with OHLCV data
        **kwargs: Additional parameters for individual indicators
    
    Returns:
        Dictionary containing all calculated indicators
    """
    required_cols = ['high', 'low', 'close', 'volume']
    missing_cols = [col for col in required_cols if col not in data.columns]
    
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    results = {}
    
    try:
        # Momentum indicators
        results['rsi'] = rsi(data['close'], kwargs.get('rsi_window', 14))
        results['macd'] = macd(data['close'], kwargs.get('macd_fast', 12), 
                              kwargs.get('macd_slow', 26), kwargs.get('macd_signal', 9))
        results['stochastic'] = stochastic(data['high'], data['low'], data['close'],
                                         kwargs.get('stoch_k', 14), kwargs.get('stoch_d', 3))
        results['williams_r'] = williams_r(data['high'], data['low'], data['close'],
                                         kwargs.get('williams_period', 14))
        
        # Trend indicators  
        results['sma'] = sma(data['close'], kwargs.get('sma_window', 20))
        results['ema'] = ema(data['close'], kwargs.get('ema_window', 20))
        results['bollinger_bands'] = bollinger_bands(data['close'], kwargs.get('bb_window', 20),
                                                    kwargs.get('bb_dev', 2))
        results['adx'] = adx(data['high'], data['low'], data['close'], kwargs.get('adx_window', 14))
        
        # Volume indicators
        results['volume_sma'] = volume_sma(data['volume'], kwargs.get('vol_sma_window', 20))
        results['obv'] = on_balance_volume(data['close'], data['volume'])
        results['cmf'] = chaikin_money_flow(data['high'], data['low'], data['close'], 
                                           data['volume'], kwargs.get('cmf_window', 20))
        
        # Volatility indicators
        results['atr'] = average_true_range(data['high'], data['low'], data['close'],
                                          kwargs.get('atr_window', 14))
        results['keltner_channels'] = keltner_channels(data['high'], data['low'], data['close'],
                                                     kwargs.get('kc_window', 20), 
                                                     kwargs.get('kc_atr_window', 10))
        
    except InsufficientDataError as e:
        results['error'] = str(e)
    except Exception as e:
        results['error'] = f"Calculation error: {str(e)}"
    
    return results


def get_summary_signals(indicators: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Generate summary signals from all indicators.
    
    Args:
        indicators: Dictionary of calculated indicators
    
    Returns:
        Summary with overall signal strength and recommendations
    """
    if 'error' in indicators:
        return {'error': indicators['error']}
    
    momentum_signals = []
    trend_signals = []
    volume_signals = []
    volatility_signals = []
    
    # Collect signal strengths by category
    momentum_indicators = ['rsi', 'macd', 'stochastic', 'williams_r']
    trend_indicators = ['sma', 'ema', 'bollinger_bands', 'adx'] 
    volume_indicators = ['volume_sma', 'obv', 'cmf']
    volatility_indicators = ['atr', 'keltner_channels']
    
    for indicator in momentum_indicators:
        if indicator in indicators and 'signal_strength' in indicators[indicator]:
            momentum_signals.append(indicators[indicator]['signal_strength'])
    
    for indicator in trend_indicators:
        if indicator in indicators and 'signal_strength' in indicators[indicator]:
            trend_signals.append(indicators[indicator]['signal_strength'])
    
    for indicator in volume_indicators:
        if indicator in indicators and 'signal_strength' in indicators[indicator]:
            volume_signals.append(indicators[indicator]['signal_strength'])
    
    for indicator in volatility_indicators:
        if indicator in indicators and 'signal_strength' in indicators[indicator]:
            volatility_signals.append(indicators[indicator]['signal_strength'])
    
    # Calculate average signals
    momentum_avg = np.mean(momentum_signals) if momentum_signals else 5
    trend_avg = np.mean(trend_signals) if trend_signals else 5
    volume_avg = np.mean(volume_signals) if volume_signals else 5
    volatility_avg = np.mean(volatility_signals) if volatility_signals else 5
    
    # Overall signal (weighted average)
    overall_signal = (momentum_avg * 0.3 + trend_avg * 0.4 + 
                     volume_avg * 0.2 + volatility_avg * 0.1)
    
    # Generate recommendation
    if overall_signal >= 7:
        recommendation = 'STRONG_BUY'
    elif overall_signal >= 6:
        recommendation = 'BUY'
    elif overall_signal >= 4:
        recommendation = 'HOLD'
    elif overall_signal >= 3:
        recommendation = 'SELL'
    else:
        recommendation = 'STRONG_SELL'
    
    return {
        'overall_signal': round(overall_signal, 1),
        'recommendation': recommendation,
        'category_signals': {
            'momentum': round(momentum_avg, 1),
            'trend': round(trend_avg, 1),
            'volume': round(volume_avg, 1),
            'volatility': round(volatility_avg, 1)
        },
        'signal_count': {
            'momentum': len(momentum_signals),
            'trend': len(trend_signals),
            'volume': len(volume_signals),
            'volatility': len(volatility_signals)
        }
    }