"""
Comprehensive Signal Generator for Crypto Trading
Combines technical indicators, multi-timeframe analysis, Claude AI analysis, and volume confirmation
"""

import pandas as pd
import logging
from typing import Dict, Any, List
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum

# Import existing modules
from analysis.indicators import get_all_indicators, get_summary_signals, InsufficientDataError
from analysis.claude_analyzer import ClaudeAnalyzer, AnalysisResult
from analysis.timeframes import TimeframeAnalyzer
from data.fetcher import BinanceDataFetcher


class SignalType(Enum):
    SCALPING = "scalping"
    SWING = "swing"


class SignalDirection(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    WAIT = "WAIT"


@dataclass
class ScalpingSignal:
    """Scalping signal with tight stops and multiple targets for max 4h holds"""
    direction: SignalDirection
    entry_price: float
    targets: List[float] = field(default_factory=list)  # Multiple profit targets
    stop_loss: float = None
    confidence: int = 0  # 0-100 scale
    max_hold_time: timedelta = field(default_factory=lambda: timedelta(hours=4))
    reasoning: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    risk_reward_ratio: float = 0.0
    
    def __post_init__(self):
        if self.targets and self.stop_loss and self.entry_price:
            if self.direction == SignalDirection.BUY:
                risk = abs(self.entry_price - self.stop_loss)
                reward = abs(self.targets[0] - self.entry_price) if self.targets else 0
            else:
                risk = abs(self.stop_loss - self.entry_price)
                reward = abs(self.entry_price - self.targets[0]) if self.targets else 0
            
            self.risk_reward_ratio = reward / risk if risk > 0 else 0.0


@dataclass
class SwingSignal:
    """Swing signal with position sizing and multi-day expectations"""
    direction: SignalDirection
    entry_zone: Dict[str, float] = None  # {"min": price, "max": price}
    targets: List[float] = field(default_factory=list)
    stop_loss: float = None
    confidence: int = 0  # 0-100 scale
    position_size: float = 0.0  # Percentage of portfolio
    expected_duration: timedelta = field(default_factory=lambda: timedelta(days=3))
    reasoning: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    risk_reward_ratio: float = 0.0
    
    def __post_init__(self):
        if self.entry_zone and self.targets and self.stop_loss:
            entry_mid = (self.entry_zone["min"] + self.entry_zone["max"]) / 2
            if self.direction == SignalDirection.BUY:
                risk = abs(entry_mid - self.stop_loss)
                reward = abs(self.targets[0] - entry_mid) if self.targets else 0
            else:
                risk = abs(self.stop_loss - entry_mid)
                reward = abs(entry_mid - self.targets[0]) if self.targets else 0
            
            self.risk_reward_ratio = reward / risk if risk > 0 else 0.0


@dataclass
class ConfidenceComponents:
    """Breakdown of confidence scoring components"""
    technical_indicators: float = 0.0  # 0-35 points
    claude_ai_confidence: float = 0.0  # 0-35 points
    volume_confirmation: float = 0.0   # 0-20 points
    timeframe_confluence: float = 0.0  # 0-10 points
    total_confidence: int = 0          # 0-100 points


class SignalGenerator:
    """Comprehensive signal generator combining multiple analysis methods"""
    
    def __init__(self, claude_api_key: str = None):
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.data_fetcher = BinanceDataFetcher()
        self.claude_analyzer = ClaudeAnalyzer(api_key=claude_api_key)
        self.timeframe_analyzer = TimeframeAnalyzer()
        
        # Configuration
        self.scalping_config = {
            'timeframe': '15m',
            'lookback_periods': 96,  # 24 hours of 15m candles
            'target_multipliers': [1.5, 2.5, 3.5],  # Multiple take profit levels
            'stop_loss_atr_multiplier': 1.5
        }
        
        self.swing_config = {
            'timeframe': '4h', 
            'lookback_periods': 168,  # 7 days of 4h candles
            'target_multipliers': [2.0, 3.5, 5.0],
            'stop_loss_atr_multiplier': 2.0
        }
    
    def generate_comprehensive_signal(self, symbol: str) -> Dict[str, Any]:
        """
        Main function to generate comprehensive trading signals
        
        Args:
            symbol: Trading pair symbol (e.g., 'ETHUSDT')
            
        Returns:
            Dictionary containing both scalping and swing signals with confidence scores
        """
        self.logger.info(f"Generating comprehensive signal for {symbol}")
        
        try:
            # Step 1: Collect data from Binance
            market_data = self._collect_market_data(symbol)
            
            # Step 2: Calculate technical indicators
            indicators = self._calculate_technical_indicators(market_data)
            
            # Step 3: Run multi-timeframe analysis
            timeframe_analysis = self._run_multiframe_analysis(symbol)
            
            # Step 4: Get Claude AI analysis
            claude_analysis = self._get_claude_analysis(symbol, market_data, indicators)
            
            # Step 5: Generate both signal types
            scalping_signal = self._generate_scalping_signal(
                symbol, market_data, indicators, timeframe_analysis, claude_analysis
            )
            
            swing_signal = self._generate_swing_signal(
                symbol, market_data, indicators, timeframe_analysis, claude_analysis
            )
            
            return {
                'symbol': symbol,
                'timestamp': datetime.now(),
                'scalping_signal': scalping_signal,
                'swing_signal': swing_signal,
                'market_data_summary': self._create_market_summary(market_data),
                'technical_summary': indicators.get('error', 'Technical analysis completed'),
                'timeframe_summary': timeframe_analysis
            }
            
        except Exception as e:
            self.logger.error(f"Error generating comprehensive signal for {symbol}: {str(e)}")
            return self._create_error_response(symbol, str(e))
    
    def _collect_market_data(self, symbol: str) -> Dict[str, Any]:
        """Collect comprehensive market data from Binance"""
        try:
            # Get current price and 24h ticker
            current_price = self.data_fetcher.get_current_price(symbol)
            ticker_24h = self.data_fetcher.get_24h_ticker(symbol)
            
            # Get OHLCV data for different timeframes
            scalping_data = self.data_fetcher.get_klines(
                symbol, 
                self.scalping_config['timeframe'], 
                self.scalping_config['lookback_periods']
            )
            
            swing_data = self.data_fetcher.get_klines(
                symbol,
                self.swing_config['timeframe'],
                self.swing_config['lookback_periods']
            )
            
            # Get order book for volume analysis
            order_book = self.data_fetcher.get_order_book(symbol, limit=20)
            
            return {
                'symbol': symbol,
                'current_price': current_price['price'],
                'ticker_24h': ticker_24h,
                'scalping_ohlcv': scalping_data,
                'swing_ohlcv': swing_data,
                'order_book': order_book
            }
            
        except Exception as e:
            self.logger.error(f"Error collecting market data for {symbol}: {str(e)}")
            raise
    
    def _calculate_technical_indicators(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate technical indicators for both timeframes"""
        try:
            results = {}
            
            # Calculate indicators for scalping timeframe
            if not market_data['scalping_ohlcv'].empty:
                scalping_indicators = get_all_indicators(market_data['scalping_ohlcv'])
                results['scalping'] = scalping_indicators
                results['scalping_summary'] = get_summary_signals(scalping_indicators)
            
            # Calculate indicators for swing timeframe
            if not market_data['swing_ohlcv'].empty:
                swing_indicators = get_all_indicators(market_data['swing_ohlcv'])
                results['swing'] = swing_indicators
                results['swing_summary'] = get_summary_signals(swing_indicators)
            
            return results
            
        except InsufficientDataError as e:
            self.logger.warning(f"Insufficient data for indicators: {str(e)}")
            return {'error': str(e)}
        except Exception as e:
            self.logger.error(f"Error calculating technical indicators: {str(e)}")
            return {'error': str(e)}
    
    def _run_multiframe_analysis(self, symbol: str) -> Dict[str, Any]:
        """Run multi-timeframe analysis using TimeframeAnalyzer"""
        try:
            return self.timeframe_analyzer.generate_timeframe_bias(symbol)
        except Exception as e:
            self.logger.error(f"Error in multi-timeframe analysis: {str(e)}")
            return {'error': str(e), 'overall_bias': 'neutral', 'confluence_score': 50}
    
    def _get_claude_analysis(self, symbol: str, market_data: Dict[str, Any], 
                           indicators: Dict[str, Any]) -> Dict[str, AnalysisResult]:
        """Get Claude AI analysis for both scalping and swing"""
        try:
            results = {}
            
            # Prepare data for Claude
            claude_data = {
                'symbol': symbol,
                'current_price': market_data['current_price'],
                'volume': market_data['ticker_24h']['volume'],
                '24h_change': market_data['ticker_24h']['price_change_percent'],
                'indicators': {}
            }
            
            # Add indicator summaries
            if 'scalping_summary' in indicators:
                claude_data['scalping_indicators'] = indicators['scalping_summary']
            if 'swing_summary' in indicators:
                claude_data['swing_indicators'] = indicators['swing_summary']
            
            # Get scalping analysis
            results['scalping'] = self.claude_analyzer.analyze_market_data(
                claude_data, analysis_type='scalping'
            )
            
            # Get swing analysis
            results['swing'] = self.claude_analyzer.analyze_market_data(
                claude_data, analysis_type='swing'
            )
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error getting Claude analysis: {str(e)}")
            # Return safe defaults
            return {
                'scalping': AnalysisResult(signal="WAIT", confidence=1, reasoning="Claude analysis failed"),
                'swing': AnalysisResult(signal="WAIT", confidence=1, reasoning="Claude analysis failed")
            }
    
    def _calculate_confidence_score(self, indicators: Dict[str, Any], 
                                  claude_result: AnalysisResult,
                                  market_data: Dict[str, Any],
                                  timeframe_analysis: Dict[str, Any],
                                  signal_type: str) -> ConfidenceComponents:
        """Calculate comprehensive confidence score with breakdown"""
        confidence = ConfidenceComponents()
        
        # Technical indicators confidence (35%)
        if signal_type in indicators and f"{signal_type}_summary" in indicators:
            summary = indicators[f"{signal_type}_summary"]
            if 'overall_signal' in summary:
                # Normalize to 0-35 scale
                tech_score = (summary['overall_signal'] / 10.0) * 35
                confidence.technical_indicators = max(0, min(35, tech_score))
        
        # Claude AI confidence (35%)
        claude_confidence = (claude_result.confidence / 10.0) * 35
        confidence.claude_ai_confidence = max(0, min(35, claude_confidence))
        
        # Volume confirmation (20%)
        volume_score = self._calculate_volume_confirmation(
            market_data, signal_type
        )
        confidence.volume_confirmation = volume_score
        
        # Timeframe confluence (10%)
        confluence_score = timeframe_analysis.get('confluence_score', 50)
        # Normalize to 0-10 scale
        timeframe_score = (confluence_score / 100.0) * 10
        confidence.timeframe_confluence = max(0, min(10, timeframe_score))
        
        # Calculate total confidence
        confidence.total_confidence = int(
            confidence.technical_indicators + 
            confidence.claude_ai_confidence + 
            confidence.volume_confirmation + 
            confidence.timeframe_confluence
        )
        
        return confidence
    
    def _calculate_volume_confirmation(self, market_data: Dict[str, Any], 
                                     signal_type: str) -> float:
        """Calculate volume confirmation score (0-20 points)"""
        try:
            ticker_24h = market_data['ticker_24h']
            
            # Use the appropriate OHLCV data based on signal type
            ohlcv_key = f"{signal_type}_ohlcv"
            if ohlcv_key not in market_data or market_data[ohlcv_key].empty:
                return 10.0  # Neutral score if no data
            
            ohlcv_data = market_data[ohlcv_key]
            
            # Calculate volume metrics
            avg_volume_20 = ohlcv_data['volume'].rolling(20).mean().iloc[-1]
            current_candle_volume = ohlcv_data['volume'].iloc[-1]
            
            # Volume ratio analysis
            if avg_volume_20 > 0:
                volume_ratio = current_candle_volume / avg_volume_20
                
                # Score based on volume confirmation
                if volume_ratio >= 2.0:  # Strong volume spike
                    return 20.0
                elif volume_ratio >= 1.5:  # Good volume
                    return 16.0
                elif volume_ratio >= 1.2:  # Above average
                    return 12.0
                elif volume_ratio >= 0.8:  # Normal volume
                    return 10.0
                else:  # Low volume
                    return 5.0
            
            return 10.0  # Neutral if calculation fails
            
        except Exception as e:
            self.logger.warning(f"Error calculating volume confirmation: {str(e)}")
            return 10.0  # Neutral score on error
    
    def _generate_scalping_signal(self, symbol: str, market_data: Dict[str, Any],
                                indicators: Dict[str, Any], timeframe_analysis: Dict[str, Any],
                                claude_analysis: Dict[str, AnalysisResult]) -> ScalpingSignal:
        """Generate scalping signal with tight stops and multiple targets"""
        try:
            claude_result = claude_analysis.get('scalping')
            current_price = market_data['current_price']
            
            # Calculate confidence score
            confidence = self._calculate_confidence_score(
                indicators, claude_result, market_data, timeframe_analysis, 'scalping'
            )
            
            # Determine signal direction based on confluence
            direction = self._determine_signal_direction(
                claude_result, indicators.get('scalping_summary', {}), 
                timeframe_analysis, confidence.total_confidence
            )
            
            # Calculate entry, targets, and stop loss
            entry_price = claude_result.entry_level if claude_result.entry_level else current_price
            
            # Calculate ATR for stop loss
            atr = self._get_atr_value(market_data['scalping_ohlcv'])
            
            if direction == SignalDirection.BUY:
                stop_loss = entry_price - (atr * self.scalping_config['stop_loss_atr_multiplier'])
                targets = [
                    entry_price + (atr * mult) for mult in self.scalping_config['target_multipliers']
                ]
            elif direction == SignalDirection.SELL:
                stop_loss = entry_price + (atr * self.scalping_config['stop_loss_atr_multiplier'])
                targets = [
                    entry_price - (atr * mult) for mult in self.scalping_config['target_multipliers']
                ]
            else:
                stop_loss = None
                targets = []
            
            # Create reasoning
            reasoning = self._create_reasoning(
                claude_result, confidence, timeframe_analysis, 'scalping'
            )
            
            return ScalpingSignal(
                direction=direction,
                entry_price=entry_price,
                targets=targets,
                stop_loss=stop_loss,
                confidence=confidence.total_confidence,
                reasoning=reasoning
            )
            
        except Exception as e:
            self.logger.error(f"Error generating scalping signal: {str(e)}")
            return ScalpingSignal(
                direction=SignalDirection.WAIT,
                entry_price=market_data['current_price'],
                confidence=0,
                reasoning=f"Error generating signal: {str(e)}"
            )
    
    def _generate_swing_signal(self, symbol: str, market_data: Dict[str, Any],
                             indicators: Dict[str, Any], timeframe_analysis: Dict[str, Any],
                             claude_analysis: Dict[str, AnalysisResult]) -> SwingSignal:
        """Generate swing signal with position sizing and multi-day expectations"""
        try:
            claude_result = claude_analysis.get('swing')
            current_price = market_data['current_price']
            
            # Calculate confidence score
            confidence = self._calculate_confidence_score(
                indicators, claude_result, market_data, timeframe_analysis, 'swing'
            )
            
            # Determine signal direction
            direction = self._determine_signal_direction(
                claude_result, indicators.get('swing_summary', {}), 
                timeframe_analysis, confidence.total_confidence
            )
            
            # Calculate ATR for swing timeframe
            atr = self._get_atr_value(market_data['swing_ohlcv'])
            
            # Calculate entry zone (wider for swing trading)
            entry_zone = None
            stop_loss = None
            targets = []
            
            if direction in [SignalDirection.BUY, SignalDirection.SELL]:
                entry_mid = claude_result.entry_level if claude_result.entry_level else current_price
                entry_zone = {
                    "min": entry_mid - (atr * 0.5),
                    "max": entry_mid + (atr * 0.5)
                }
                
                if direction == SignalDirection.BUY:
                    stop_loss = entry_mid - (atr * self.swing_config['stop_loss_atr_multiplier'])
                    targets = [
                        entry_mid + (atr * mult) for mult in self.swing_config['target_multipliers']
                    ]
                else:  # SELL
                    stop_loss = entry_mid + (atr * self.swing_config['stop_loss_atr_multiplier'])
                    targets = [
                        entry_mid - (atr * mult) for mult in self.swing_config['target_multipliers']
                    ]
            
            # Calculate position size based on confidence
            position_size = self._calculate_position_size(confidence.total_confidence)
            
            # Create reasoning
            reasoning = self._create_reasoning(
                claude_result, confidence, timeframe_analysis, 'swing'
            )
            
            return SwingSignal(
                direction=direction,
                entry_zone=entry_zone,
                targets=targets,
                stop_loss=stop_loss,
                confidence=confidence.total_confidence,
                position_size=position_size,
                reasoning=reasoning
            )
            
        except Exception as e:
            self.logger.error(f"Error generating swing signal: {str(e)}")
            return SwingSignal(
                direction=SignalDirection.WAIT,
                confidence=0,
                reasoning=f"Error generating signal: {str(e)}"
            )
    
    def _determine_signal_direction(self, claude_result: AnalysisResult, 
                                  tech_summary: Dict[str, Any],
                                  timeframe_analysis: Dict[str, Any],
                                  total_confidence: int) -> SignalDirection:
        """Determine final signal direction based on all inputs"""
        try:
            # Minimum confidence threshold
            if total_confidence < 40:
                return SignalDirection.WAIT
            
            # Claude signal weight
            claude_signal = claude_result.signal if claude_result else "WAIT"
            
            # Technical summary signal
            tech_signal = tech_summary.get('recommendation', 'HOLD')
            
            # Timeframe bias
            timeframe_bias = timeframe_analysis.get('overall_bias', 'neutral')
            
            # Scoring system
            buy_score = 0
            sell_score = 0
            
            # Claude signal scoring
            if claude_signal == "BUY":
                buy_score += 3
            elif claude_signal == "SELL":
                sell_score += 3
            
            # Technical signal scoring
            if tech_signal in ["STRONG_BUY", "BUY"]:
                buy_score += 2
            elif tech_signal in ["STRONG_SELL", "SELL"]:
                sell_score += 2
            
            # Timeframe bias scoring
            if timeframe_bias == "bullish":
                buy_score += 1
            elif timeframe_bias == "bearish":
                sell_score += 1
            
            # Final decision
            if buy_score > sell_score and buy_score >= 3:
                return SignalDirection.BUY
            elif sell_score > buy_score and sell_score >= 3:
                return SignalDirection.SELL
            elif total_confidence >= 60:
                return SignalDirection.HOLD
            else:
                return SignalDirection.WAIT
                
        except Exception as e:
            self.logger.error(f"Error determining signal direction: {str(e)}")
            return SignalDirection.WAIT
    
    def _get_atr_value(self, ohlcv_data: pd.DataFrame) -> float:
        """Get Average True Range value for stop loss calculations"""
        try:
            if ohlcv_data.empty or len(ohlcv_data) < 14:
                # Fallback: use 2% of current price
                current_price = ohlcv_data['close'].iloc[-1] if not ohlcv_data.empty else 100
                return current_price * 0.02
            
            # Calculate ATR using existing indicators
            from .indicators import average_true_range
            atr_result = average_true_range(
                ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close']
            )
            return atr_result['current']
            
        except Exception as e:
            self.logger.warning(f"Error calculating ATR: {str(e)}")
            # Fallback to 2% of price
            current_price = ohlcv_data['close'].iloc[-1] if not ohlcv_data.empty else 100
            return current_price * 0.02
    
    def _calculate_position_size(self, confidence: int) -> float:
        """Calculate position size based on confidence level"""
        # Conservative position sizing based on confidence
        if confidence >= 80:
            return 0.05  # 5% max position
        elif confidence >= 70:
            return 0.03  # 3% position
        elif confidence >= 60:
            return 0.02  # 2% position
        elif confidence >= 50:
            return 0.01  # 1% position
        else:
            return 0.005  # 0.5% minimum
    
    def _create_reasoning(self, claude_result: AnalysisResult, 
                        confidence: ConfidenceComponents,
                        timeframe_analysis: Dict[str, Any],
                        signal_type: str) -> str:
        """Create detailed reasoning for the signal"""
        reasoning_parts = []
        
        # Claude reasoning
        if claude_result and claude_result.reasoning:
            reasoning_parts.append(f"Claude AI: {claude_result.reasoning}")
        
        # Confidence breakdown
        reasoning_parts.append(
            f"Confidence Breakdown - Technical: {confidence.technical_indicators:.1f}/35, "
            f"AI: {confidence.claude_ai_confidence:.1f}/35, "
            f"Volume: {confidence.volume_confirmation:.1f}/20, "
            f"Timeframe: {confidence.timeframe_confluence:.1f}/10"
        )
        
        # Timeframe bias
        bias = timeframe_analysis.get('overall_bias', 'neutral')
        confluence = timeframe_analysis.get('confluence_score', 50)
        reasoning_parts.append(
            f"Multi-timeframe bias: {bias.upper()} (confluence: {confluence}%)"
        )
        
        # Signal type specific info
        if signal_type == 'scalping':
            reasoning_parts.append("Optimized for 15m scalping with max 4h hold time")
        else:
            reasoning_parts.append("Optimized for 4h swing trading with multi-day expectations")
        
        return " | ".join(reasoning_parts)
    
    def _create_market_summary(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create summary of market data"""
        ticker_24h = market_data['ticker_24h']
        return {
            'current_price': market_data['current_price'],
            'price_change_24h': f"{ticker_24h['price_change_percent']:.2f}%",
            'volume_24h': ticker_24h['volume'],
            'high_24h': ticker_24h['high_price'],
            'low_24h': ticker_24h['low_price']
        }
    
    def _create_error_response(self, symbol: str, error_msg: str) -> Dict[str, Any]:
        """Create error response"""
        error_signal = ScalpingSignal(
            direction=SignalDirection.WAIT,
            entry_price=0,
            confidence=0,
            reasoning=f"Error: {error_msg}"
        )
        
        return {
            'symbol': symbol,
            'timestamp': datetime.now(),
            'scalping_signal': error_signal,
            'swing_signal': SwingSignal(
                direction=SignalDirection.WAIT,
                confidence=0,
                reasoning=f"Error: {error_msg}"
            ),
            'error': error_msg
        }
