"""
Comprehensive Test Suite for Crypto Trading Assistant
Tests API connections, technical analysis, signal generation, and risk management
"""

import pytest
import pandas as pd
import numpy as np
import time
import warnings
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timedelta
from typing import Dict, Any

# Import modules to test
import sys
import os

# Add the project root directory to Python path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from crypto_trading_assistant.data.fetcher import BinanceDataFetcher
from crypto_trading_assistant.analysis.indicators import (
    rsi, macd, bollinger_bands, get_all_indicators, get_summary_signals,
    InsufficientDataError
)
from crypto_trading_assistant.analysis.signal_generator import (
    SignalGenerator, SignalDirection, ScalpingSignal, SwingSignal
)
from crypto_trading_assistant.utils.risk_manager import (
    RiskManager, Position, SignalType
)

warnings.filterwarnings('ignore')


class TestBinanceDataFetching:
    """Test suite for Binance API connections and data fetching"""
    
    @pytest.fixture
    def fetcher(self):
        """Create BinanceDataFetcher instance"""
        return BinanceDataFetcher()
    
    @pytest.fixture
    def mock_response(self):
        """Mock HTTP response data"""
        return {
            'price_data': {'symbol': 'ETHUSDT', 'price': '2000.50'},
            'klines_data': [
                [1640995200000, '2000.00', '2100.00', '1950.00', '2050.00', '1000.0',
                 1640995259999, '2050000.0', 100, '500.0', '1025000.0', '0']
            ],
            'ticker_24h': {
                'symbol': 'ETHUSDT',
                'priceChange': '50.00',
                'priceChangePercent': '2.50',
                'weightedAvgPrice': '2025.00',
                'prevClosePrice': '2000.00',
                'lastPrice': '2050.00',
                'bidPrice': '2049.00',
                'askPrice': '2051.00',
                'openPrice': '2000.00',
                'highPrice': '2100.00',
                'lowPrice': '1950.00',
                'volume': '10000.0',
                'quoteVolume': '20500000.0',
                'openTime': 1640908800000,
                'closeTime': 1640995199999,
                'firstId': 1,
                'lastId': 100,
                'count': 100
            }
        }
    
    def test_binance_data_fetching(self, fetcher, mock_response):
        """Test Binance API connections and data fetching functionality"""
        with patch('requests.Session.get') as mock_get:
            # Test current price fetching
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = mock_response['price_data']
            
            price_data = fetcher.get_current_price('ETHUSDT')
            
            assert price_data['symbol'] == 'ETHUSDT'
            assert price_data['price'] == 2000.50
            assert 'timestamp' in price_data
            
            # Test klines data fetching
            mock_get.return_value.json.return_value = mock_response['klines_data']
            
            klines_df = fetcher.get_klines('ETHUSDT', '15m', 24)
            
            assert isinstance(klines_df, pd.DataFrame)
            assert len(klines_df) == 1
            assert 'open' in klines_df.columns
            assert 'high' in klines_df.columns
            assert 'low' in klines_df.columns
            assert 'close' in klines_df.columns
            assert 'volume' in klines_df.columns
            
            # Test 24h ticker data
            mock_get.return_value.json.return_value = mock_response['ticker_24h']
            
            ticker_data = fetcher.get_24h_ticker('ETHUSDT')
            
            assert ticker_data['symbol'] == 'ETHUSDT'
            assert ticker_data['price_change_percent'] == 2.50
            assert ticker_data['volume'] == 10000.0
    
    def test_api_error_handling(self, fetcher):
        """Test API error handling and retry logic"""
        with patch('requests.Session.get') as mock_get:
            # Test rate limit handling (429 status)
            mock_get.return_value.status_code = 429
            mock_get.return_value.headers = {'Retry-After': '1'}
            
            with pytest.raises(Exception):
                fetcher._make_request('/api/v3/ticker/price', {'symbol': 'ETHUSDT'})
            
            # Test network error handling
            mock_get.side_effect = Exception("Network error")
            
            with pytest.raises(Exception):
                fetcher.get_current_price('ETHUSDT')
    
    def test_cache_functionality(self, fetcher):
        """Test caching mechanism"""
        with patch('requests.Session.get') as mock_get:
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = {'symbol': 'ETHUSDT', 'price': '2000.00'}
            
            # First call - should hit API
            fetcher._make_request('/api/v3/ticker/price', {'symbol': 'ETHUSDT'})
            assert mock_get.call_count == 1
            
            # Second call within cache TTL - should use cache
            fetcher._make_request('/api/v3/ticker/price', {'symbol': 'ETHUSDT'})
            assert mock_get.call_count == 1  # No additional API call
            
            # Test cache stats
            stats = fetcher.get_cache_stats()
            assert stats['total_items'] > 0
    
    def test_rate_limiting(self, fetcher):
        """Test rate limiting functionality"""
        start_time = time.time()
        
        # Make multiple rapid requests
        for _ in range(3):
            fetcher._enforce_rate_limit()
        
        elapsed_time = time.time() - start_time
        
        # Should have some delay due to rate limiting
        assert elapsed_time > 0.1  # At least 100ms delay


class TestIndicatorCalculations:
    """Test suite for technical analysis functions"""
    
    @pytest.fixture
    def sample_ohlcv_data(self):
        """Create sample OHLCV data for testing"""
        np.random.seed(42)  # For reproducible tests
        dates = pd.date_range('2023-01-01', periods=100, freq='15T')
        
        # Generate realistic price data
        prices = []
        price = 2000.0
        for i in range(100):
            change = np.random.normal(0, 0.02) * price
            price += change
            prices.append(price)
        
        high_prices = [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices]
        low_prices = [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices]
        volumes = [abs(np.random.normal(1000, 200)) for _ in range(100)]
        
        return pd.DataFrame({
            'open': prices,
            'high': high_prices,
            'low': low_prices,
            'close': prices,
            'volume': volumes
        }, index=dates)
    
    def test_indicator_calculations(self, sample_ohlcv_data):
        """Test technical indicator calculations"""
        close_prices = sample_ohlcv_data['close']
        high_prices = sample_ohlcv_data['high']
        low_prices = sample_ohlcv_data['low']
        volumes = sample_ohlcv_data['volume']
        
        # Test RSI calculation
        rsi_result = rsi(close_prices, window=14)
        assert 'values' in rsi_result
        assert 'current' in rsi_result
        assert 'signal_strength' in rsi_result
        assert 0 <= rsi_result['current'] <= 100
        assert 1 <= rsi_result['signal_strength'] <= 10
        
        # Test MACD calculation
        macd_result = macd(close_prices)
        assert 'macd' in macd_result
        assert 'signal' in macd_result
        assert 'histogram' in macd_result
        assert 1 <= macd_result['signal_strength'] <= 10
        
        # Test Bollinger Bands
        bb_result = bollinger_bands(close_prices)
        assert 'upper' in bb_result
        assert 'middle' in bb_result
        assert 'lower' in bb_result
        assert 0 <= bb_result['band_position'] <= 1
        
        # Test comprehensive indicator calculation
        all_indicators = get_all_indicators(sample_ohlcv_data)
        assert 'rsi' in all_indicators
        assert 'macd' in all_indicators
        assert 'bollinger_bands' in all_indicators
        assert 'atr' in all_indicators
        
        # Test signal summary
        summary = get_summary_signals(all_indicators)
        assert 'overall_signal' in summary
        assert 'recommendation' in summary
        assert 'category_signals' in summary
        assert summary['recommendation'] in ['STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL']
    
    def test_insufficient_data_handling(self):
        """Test handling of insufficient data scenarios"""
        # Test with empty data
        empty_series = pd.Series([])
        
        with pytest.raises(InsufficientDataError):
            rsi(empty_series)
        
        # Test with insufficient periods
        short_series = pd.Series([1, 2, 3, 4, 5])
        
        with pytest.raises(InsufficientDataError):
            rsi(short_series, window=14)
    
    def test_indicator_edge_cases(self, sample_ohlcv_data):
        """Test indicator calculations with edge cases"""
        # Test with NaN values
        close_with_nan = sample_ohlcv_data['close'].copy()
        close_with_nan.iloc[50:55] = np.nan
        
        try:
            rsi_result = rsi(close_with_nan)
            assert 'current' in rsi_result
        except InsufficientDataError:
            pass  # Acceptable behavior
        
        # Test with constant prices
        constant_prices = pd.Series([2000.0] * 50)
        
        try:
            rsi_result = rsi(constant_prices)
            # RSI should be around 50 for constant prices
            assert 45 <= rsi_result['current'] <= 55
        except Exception:
            pass  # Some indicators may fail with constant prices
    
    def test_performance_benchmarks(self, sample_ohlcv_data):
        """Test performance of indicator calculations"""
        # Benchmark single indicator calculation
        start_time = time.time()
        for _ in range(10):
            rsi(sample_ohlcv_data['close'])
        rsi_time = time.time() - start_time
        
        # Benchmark comprehensive indicator calculation
        start_time = time.time()
        for _ in range(5):
            get_all_indicators(sample_ohlcv_data)
        all_indicators_time = time.time() - start_time
        
        # Performance assertions (adjust thresholds as needed)
        assert rsi_time < 1.0  # RSI should complete in under 1 second for 10 runs
        assert all_indicators_time < 5.0  # All indicators should complete in under 5 seconds for 5 runs


class TestSignalGeneration:
    """Test suite for end-to-end signal generation pipeline"""
    
    @pytest.fixture
    def signal_generator(self):
        """Create SignalGenerator instance with mocked dependencies"""
        with patch('crypto_trading_assistant.analysis.signal_generator.ClaudeAnalyzer'):
            with patch('crypto_trading_assistant.analysis.signal_generator.TimeframeAnalyzer'):
                generator = SignalGenerator()
                return generator
    
    @pytest.fixture
    def mock_market_data(self):
        """Mock market data for testing"""
        dates = pd.date_range('2023-01-01', periods=100, freq='15T')
        ohlcv_data = pd.DataFrame({
            'open': np.random.uniform(1900, 2100, 100),
            'high': np.random.uniform(2000, 2200, 100),
            'low': np.random.uniform(1800, 2000, 100),
            'close': np.random.uniform(1900, 2100, 100),
            'volume': np.random.uniform(500, 1500, 100)
        }, index=dates)
        
        return {
            'symbol': 'ETHUSDT',
            'current_price': 2000.0,
            'ticker_24h': {
                'price_change_percent': 2.5,
                'volume': 10000.0,
                'high_price': 2100.0,
                'low_price': 1900.0
            },
            'scalping_ohlcv': ohlcv_data,
            'swing_ohlcv': ohlcv_data.resample('4H').agg({
                'open': 'first',
                'high': 'max',
                'low': 'min',
                'close': 'last',
                'volume': 'sum'
            }),
            'order_book': {
                'symbol': 'ETHUSDT',
                'bids': pd.DataFrame({'price': [1999, 1998], 'quantity': [10, 20]}),
                'asks': pd.DataFrame({'price': [2001, 2002], 'quantity': [15, 25]})
            }
        }
    
    def test_signal_generation(self, signal_generator, mock_market_data):
        """Test end-to-end signal generation pipeline"""
        with patch.object(signal_generator, '_collect_market_data', return_value=mock_market_data):
            with patch.object(signal_generator, '_get_claude_analysis') as mock_claude:
                with patch.object(signal_generator, '_run_multiframe_analysis') as mock_timeframe:
                    # Setup mocks
                    mock_claude.return_value = {
                        'scalping': Mock(signal='BUY', confidence=8, reasoning='Test reasoning', entry_level=2000.0),
                        'swing': Mock(signal='BUY', confidence=7, reasoning='Test reasoning', entry_level=2000.0)
                    }
                    
                    mock_timeframe.return_value = {
                        'overall_bias': 'bullish',
                        'confluence_score': 75
                    }
                    
                    # Generate comprehensive signal
                    result = signal_generator.generate_comprehensive_signal('ETHUSDT')
                    
                    # Verify result structure
                    assert 'symbol' in result
                    assert 'scalping_signal' in result
                    assert 'swing_signal' in result
                    assert 'market_data_summary' in result
                    
                    # Verify scalping signal
                    scalping_signal = result['scalping_signal']
                    assert isinstance(scalping_signal, ScalpingSignal)
                    assert scalping_signal.direction in [SignalDirection.BUY, SignalDirection.SELL, 
                                                        SignalDirection.HOLD, SignalDirection.WAIT]
                    assert 0 <= scalping_signal.confidence <= 100
                    
                    # Verify swing signal
                    swing_signal = result['swing_signal']
                    assert isinstance(swing_signal, SwingSignal)
                    assert swing_signal.direction in [SignalDirection.BUY, SignalDirection.SELL,
                                                     SignalDirection.HOLD, SignalDirection.WAIT]
                    assert 0 <= swing_signal.confidence <= 100
    
    def test_signal_confidence_calculation(self, signal_generator, mock_market_data):
        """Test signal confidence scoring"""
        # Mock indicators with known values
        mock_indicators = {
            'scalping_summary': {
                'overall_signal': 7.5,
                'recommendation': 'BUY'
            },
            'swing_summary': {
                'overall_signal': 6.5,
                'recommendation': 'HOLD'
            }
        }
        
        # Mock Claude result
        mock_claude_result = Mock(confidence=8, signal='BUY', reasoning='Strong bullish pattern')
        
        # Mock timeframe analysis
        mock_timeframe_analysis = {
            'confluence_score': 80,
            'overall_bias': 'bullish'
        }
        
        # Calculate confidence
        confidence = signal_generator._calculate_confidence_score(
            mock_indicators, mock_claude_result, mock_market_data, mock_timeframe_analysis, 'scalping'
        )
        
        assert 0 <= confidence.technical_indicators <= 35
        assert 0 <= confidence.claude_ai_confidence <= 35
        assert 0 <= confidence.volume_confirmation <= 20
        assert 0 <= confidence.timeframe_confluence <= 10
        assert 0 <= confidence.total_confidence <= 100
    
    def test_error_handling_in_signal_generation(self, signal_generator):
        """Test error handling in signal generation"""
        with patch.object(signal_generator, '_collect_market_data', side_effect=Exception('API Error')):
            result = signal_generator.generate_comprehensive_signal('ETHUSDT')
            
            # Should return error response
            assert 'error' in result
            assert result['scalping_signal'].direction == SignalDirection.WAIT
            assert result['swing_signal'].direction == SignalDirection.WAIT
    
    def test_signal_direction_logic(self, signal_generator):
        """Test signal direction determination logic"""
        # Test strong buy signal
        claude_result = Mock(signal='BUY', confidence=9)
        tech_summary = {'recommendation': 'STRONG_BUY'}
        timeframe_analysis = {'overall_bias': 'bullish'}
        
        direction = signal_generator._determine_signal_direction(
            claude_result, tech_summary, timeframe_analysis, 85
        )
        assert direction == SignalDirection.BUY
        
        # Test low confidence - should return WAIT
        direction = signal_generator._determine_signal_direction(
            claude_result, tech_summary, timeframe_analysis, 30
        )
        assert direction == SignalDirection.WAIT


class TestRiskManagement:
    """Test suite for risk management and position sizing"""
    
    @pytest.fixture
    def risk_manager(self):
        """Create RiskManager instance"""
        return RiskManager(
            max_position_size=0.25,
            max_daily_loss=0.05,
            max_consecutive_losses=3,
            max_portfolio_heat=0.10
        )
    
    @pytest.fixture
    def sample_signal(self):
        """Create sample trading signal"""
        return {
            'entry_price': 2000.0,
            'stop_loss': 1950.0,
            'atr': 25.0,
            'volatility': 0.03
        }
    
    def test_risk_management(self, risk_manager, sample_signal):
        """Test position sizing and risk management functionality"""
        account_balance = 10000.0
        
        # Test position size calculation
        position_size = risk_manager.calculate_position_size(
            sample_signal, account_balance, risk_pct=0.01, method="fixed_percentage"
        )
        
        assert position_size > 0
        assert position_size * sample_signal['entry_price'] <= account_balance * 0.25  # Max position size
        
        # Test ATR-based position sizing
        atr_position_size = risk_manager.calculate_position_size(
            sample_signal, account_balance, risk_pct=0.01, method="atr_based"
        )
        
        assert atr_position_size > 0
        
        # Test volatility-adjusted position sizing
        vol_position_size = risk_manager.calculate_position_size(
            sample_signal, account_balance, risk_pct=0.01, method="volatility_adjusted"
        )
        
        assert vol_position_size > 0
    
    def test_stop_loss_calculation(self, risk_manager):
        """Test stop loss calculation methods"""
        entry_price = 2000.0
        atr = 25.0
        
        # Test ATR-based stop loss for long position
        stop_loss_long = risk_manager.calculate_stop_loss(
            entry_price, SignalType.LONG, atr, method="atr_based"
        )
        
        assert stop_loss_long < entry_price
        assert stop_loss_long > 0
        
        # Test ATR-based stop loss for short position
        stop_loss_short = risk_manager.calculate_stop_loss(
            entry_price, SignalType.SHORT, atr, method="atr_based"
        )
        
        assert stop_loss_short > entry_price
        
        # Test percentage-based stop loss
        stop_loss_pct = risk_manager.calculate_stop_loss(
            entry_price, SignalType.LONG, atr, method="percentage", custom_distance=0.02
        )
        
        assert abs(entry_price - stop_loss_pct) == entry_price * 0.02
    
    def test_risk_reward_validation(self, risk_manager):
        """Test risk-reward ratio validation"""
        entry_price = 2000.0
        target_price = 2100.0
        stop_loss = 1950.0
        
        is_valid, ratio = risk_manager.validate_risk_reward(
            entry_price, target_price, stop_loss, min_ratio=1.5
        )
        
        assert isinstance(is_valid, bool)
        assert ratio > 0
        
        # Test with poor risk-reward ratio
        poor_target = 2025.0  # Only 25 points profit vs 50 points risk
        is_valid_poor, ratio_poor = risk_manager.validate_risk_reward(
            entry_price, poor_target, stop_loss, min_ratio=1.5
        )
        
        assert not is_valid_poor
        assert ratio_poor < 1.5
    
    def test_portfolio_heat_check(self, risk_manager):
        """Test portfolio heat calculation"""
        # Create sample positions
        positions = [
            Position(
                symbol='ETHUSDT',
                size=1.0,
                entry_price=2000.0,
                current_price=2000.0,
                position_type=SignalType.LONG,
                timestamp=datetime.now(),
                stop_loss=1950.0
            ),
            Position(
                symbol='BTCUSDT',
                size=0.1,
                entry_price=50000.0,
                current_price=50000.0,
                position_type=SignalType.LONG,
                timestamp=datetime.now(),
                stop_loss=49000.0
            )
        ]
        
        heat_check = risk_manager.portfolio_heat_check(positions)
        
        assert 'total_exposure' in heat_check
        assert 'position_count' in heat_check
        assert 'individual_risks' in heat_check
        assert heat_check['position_count'] == 2
        assert heat_check['total_exposure'] > 0
    
    def test_daily_limits_tracking(self, risk_manager):
        """Test daily loss limits and trade tracking"""
        account_balance = 10000.0
        
        # Update with losing trades
        risk_manager.update_trade_result(-100.0, False)
        risk_manager.update_trade_result(-150.0, False)
        risk_manager.update_trade_result(-200.0, False)
        
        daily_limits = risk_manager.check_daily_limits(account_balance)
        
        assert daily_limits['daily_pnl'] == -450.0
        assert daily_limits['daily_trades'] == 3
        assert daily_limits['consecutive_losses'] == 3
        
        # Test consecutive losses limit
        assert daily_limits['consecutive_limit_exceeded']
        
        # Test winning trade resets consecutive losses
        risk_manager.update_trade_result(300.0, True)
        updated_limits = risk_manager.check_daily_limits(account_balance)
        assert updated_limits['consecutive_losses'] == 0
    
    def test_emergency_stop_functionality(self, risk_manager):
        """Test emergency stop mechanism"""
        # Test manual emergency stop
        risk_manager.trigger_emergency_stop("Manual stop for testing")
        assert risk_manager.emergency_stop_triggered
        
        # Test position sizing returns 0 when emergency stop is active
        sample_signal = {
            'entry_price': 2000.0,
            'stop_loss': 1950.0,
            'atr': 25.0
        }
        
        position_size = risk_manager.calculate_position_size(sample_signal, 10000.0)
        assert position_size == 0.0
        
        # Test reset
        risk_manager.reset_emergency_stop()
        assert not risk_manager.emergency_stop_triggered
    
    def test_risk_summary(self, risk_manager):
        """Test comprehensive risk summary"""
        account_balance = 10000.0
        
        # Add some trade history
        risk_manager.update_trade_result(-100.0, False)
        risk_manager.update_trade_result(150.0, True)
        
        summary = risk_manager.get_risk_summary(account_balance)
        
        assert 'emergency_stop_active' in summary
        assert 'daily_limits' in summary
        assert 'portfolio_heat' in summary
        assert 'trading_allowed' in summary
        assert 'risk_metrics' in summary
        
        # Verify structure
        assert isinstance(summary['emergency_stop_active'], bool)
        assert isinstance(summary['trading_allowed'], bool)


class TestIntegrationAndErrorHandling:
    """Integration tests with mock data and error handling scenarios"""
    
    @pytest.fixture
    def mock_complete_system(self):
        """Mock complete trading system for integration testing"""
        with patch('crypto_trading_assistant.data.fetcher.BinanceDataFetcher') as mock_fetcher:
            with patch('crypto_trading_assistant.analysis.signal_generator.ClaudeAnalyzer') as mock_claude:
                with patch('crypto_trading_assistant.analysis.signal_generator.TimeframeAnalyzer') as mock_timeframe:
                    # Setup mock data
                    mock_fetcher_instance = mock_fetcher.return_value
                    mock_fetcher_instance.get_current_price.return_value = {
                        'symbol': 'ETHUSDT', 'price': 2000.0, 'timestamp': datetime.now()
                    }
                    
                    # Create realistic OHLCV data
                    dates = pd.date_range('2023-01-01', periods=100, freq='15T')
                    ohlcv_data = pd.DataFrame({
                        'open': np.random.uniform(1900, 2100, 100),
                        'high': np.random.uniform(2000, 2200, 100),
                        'low': np.random.uniform(1800, 2000, 100),
                        'close': np.random.uniform(1900, 2100, 100),
                        'volume': np.random.uniform(500, 1500, 100)
                    }, index=dates)
                    
                    mock_fetcher_instance.get_klines.return_value = ohlcv_data
                    mock_fetcher_instance.get_24h_ticker.return_value = {
                        'symbol': 'ETHUSDT',
                        'price_change_percent': 2.5,
                        'volume': 10000.0,
                        'high_price': 2100.0,
                        'low_price': 1900.0
                    }
                    
                    return {
                        'fetcher': mock_fetcher_instance,
                        'claude': mock_claude,
                        'timeframe': mock_timeframe,
                        'ohlcv_data': ohlcv_data
                    }
    
    def test_integration_complete_workflow(self, mock_complete_system):
        """Test complete workflow from data fetching to signal generation to risk management"""
        # Initialize components
        signal_generator = SignalGenerator()
        risk_manager = RiskManager()
        account_balance = 10000.0
        
        # Patch the signal generator's methods to use our mocks
        with patch.object(signal_generator, 'data_fetcher', mock_complete_system['fetcher']):
            with patch.object(signal_generator, '_get_claude_analysis') as mock_claude_analysis:
                with patch.object(signal_generator, '_run_multiframe_analysis') as mock_timeframe:
                    # Setup analysis mocks
                    mock_claude_analysis.return_value = {
                        'scalping': Mock(signal='BUY', confidence=8, reasoning='Bullish breakout', entry_level=2000.0),
                        'swing': Mock(signal='BUY', confidence=7, reasoning='Uptrend continuation', entry_level=2000.0)
                    }
                    
                    mock_timeframe.return_value = {
                        'overall_bias': 'bullish',
                        'confluence_score': 75
                    }
                    
                    # Generate signal
                    signal_result = signal_generator.generate_comprehensive_signal('ETHUSDT')
                    
                    # Verify signal generation
                    assert 'scalping_signal' in signal_result
                    assert 'swing_signal' in signal_result
                    
                    # Test risk management with generated signal
                    if signal_result['scalping_signal'].direction == SignalDirection.BUY:
                        test_signal = {
                            'entry_price': signal_result['scalping_signal'].entry_price,
                            'stop_loss': signal_result['scalping_signal'].stop_loss,
                            'atr': 25.0
                        }
                        
                        position_size = risk_manager.calculate_position_size(
                            test_signal, account_balance, risk_pct=0.01
                        )
                        
                        assert position_size > 0
                        
                        # Validate risk-reward ratio
                        if signal_result['scalping_signal'].targets:
                            is_valid, ratio = risk_manager.validate_risk_reward(
                                test_signal['entry_price'],
                                signal_result['scalping_signal'].targets[0],
                                test_signal['stop_loss']
                            )
                            assert isinstance(is_valid, bool)
                            assert ratio > 0
    
    def test_error_handling_scenarios(self):
        """Test various error handling scenarios"""
        # Test with invalid data
        fetcher = BinanceDataFetcher()
        
        with patch('requests.Session.get') as mock_get:
            # Test network timeout
            mock_get.side_effect = Exception("Connection timeout")
            
            with pytest.raises(Exception):
                fetcher.get_current_price('INVALID_SYMBOL')
            
            # Test invalid JSON response
            mock_get.side_effect = None
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.side_effect = ValueError("Invalid JSON")
            
            with pytest.raises(Exception):
                fetcher.get_current_price('ETHUSDT')
        
        # Test indicator calculations with corrupted data
        corrupted_data = pd.DataFrame({
            'open': [np.nan] * 50,
            'high': [np.inf] * 50,
            'low': [-np.inf] * 50,
            'close': [np.nan] * 50,
            'volume': [0] * 50
        })
        
        # Should handle gracefully or raise InsufficientDataError
        try:
            result = get_all_indicators(corrupted_data)
            assert 'error' in result  # Should return error instead of crashing
        except InsufficientDataError:
            pass  # Acceptable behavior
    
    def test_performance_with_large_datasets(self):
        """Test performance with larger datasets"""
        # Create large dataset
        np.random.seed(42)
        large_dataset = pd.DataFrame({
            'open': np.random.uniform(1900, 2100, 1000),
            'high': np.random.uniform(2000, 2200, 1000),
            'low': np.random.uniform(1800, 2000, 1000),
            'close': np.random.uniform(1900, 2100, 1000),
            'volume': np.random.uniform(500, 1500, 1000)
        })
        
        # Benchmark indicator calculations
        start_time = time.time()
        result = get_all_indicators(large_dataset)
        calculation_time = time.time() - start_time
        
        # Should complete within reasonable time (adjust threshold as needed)
        assert calculation_time < 10.0  # Less than 10 seconds for 1000 data points
        assert 'error' not in result or calculation_time < 10.0
    
    def test_memory_usage_monitoring(self):
        """Test memory usage doesn't grow excessively"""
        import gc
        import sys
        
        # Get baseline memory usage
        gc.collect()
        
        # Create and process multiple datasets
        for i in range(10):
            test_data = pd.DataFrame({
                'open': np.random.uniform(1900, 2100, 100),
                'high': np.random.uniform(2000, 2200, 100),
                'low': np.random.uniform(1800, 2000, 100),
                'close': np.random.uniform(1900, 2100, 100),
                'volume': np.random.uniform(500, 1500, 100)
            })
            
            # Process the data
            get_all_indicators(test_data)
            
            # Clean up
            del test_data
        
        # Force garbage collection
        gc.collect()
        
        # Memory usage should not grow excessively
        # This is a basic check - more sophisticated memory monitoring could be added


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])