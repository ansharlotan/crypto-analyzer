import json
import time
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime
import re
from dataclasses import dataclass

@dataclass
class AnalysisResult:
    signal: str  # BUY/SELL/HOLD/WAIT
    confidence: int  # 1-10 scale
    entry_level: Optional[float] = None
    target_level: Optional[float] = None
    stop_level: Optional[float] = None
    risk_reward_ratio: Optional[float] = None
    reasoning: str = ""
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()

class ClaudeAnalyzer:
    def __init__(self, api_key: str = None, timeout: int = 30):
        self.api_key = api_key
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)
        
        self.prompt_templates = {
            'scalping': {
                'system': """You are an expert crypto scalping analyst. Focus on 15-minute timeframes for positions held 1-4 hours.
                Analyze momentum patterns, volume spikes, and short-term price action for quick profit opportunities.
                Always provide specific entry, target, and stop levels with risk/reward ratios.""",
                'user': """Analyze this market data for scalping opportunities:
                
                Market Data: {market_data}
                
                Provide analysis in this exact format:
                Signal: [BUY/SELL/HOLD/WAIT]
                Confidence: [1-10]
                Entry: [price level]
                Target: [price level] 
                Stop: [price level]
                Risk/Reward: [ratio]
                Reasoning: [brief summary of key factors]"""
            },
            
            'swing': {
                'system': """You are an expert crypto swing trading analyst. Focus on 4-hour timeframes for positions held 1-7 days.
                Analyze trend patterns, support/resistance levels, and medium-term momentum for swing opportunities.
                Consider broader market context and major trend changes.""",
                'user': """Analyze this market data for swing trading opportunities:
                
                Market Data: {market_data}
                
                Provide analysis in this exact format:
                Signal: [BUY/SELL/HOLD/WAIT]
                Confidence: [1-10]
                Entry: [price level]
                Target: [price level]
                Stop: [price level] 
                Risk/Reward: [ratio]
                Reasoning: [brief summary of key factors]"""
            },
            
            'risk': {
                'system': """You are an expert risk management analyst for crypto trading. Focus on position evaluation and scenario planning.
                Assess potential risks, market volatility, and provide defensive strategies.
                Consider worst-case scenarios and portfolio protection.""",
                'user': """Evaluate the risk profile of this market situation:
                
                Market Data: {market_data}
                Current Position: {position_data}
                
                Provide analysis in this exact format:
                Signal: [BUY/SELL/HOLD/WAIT]
                Confidence: [1-10]
                Entry: [price level if applicable]
                Target: [price level if applicable]
                Stop: [price level]
                Risk/Reward: [ratio]
                Reasoning: [risk assessment and recommendations]"""
            }
        }

    def analyze_market_data(self, data: Dict[str, Any], analysis_type: str = 'scalping') -> AnalysisResult:
        """
        Analyze market data using Claude AI with specified analysis type
        
        Args:
            data: Market data dictionary containing price, volume, indicators
            analysis_type: Type of analysis ('scalping', 'swing', 'risk')
            
        Returns:
            AnalysisResult object with trading signals and analysis
        """
        try:
            if analysis_type not in self.prompt_templates:
                raise ValueError(f"Unsupported analysis type: {analysis_type}")
            
            template = self.prompt_templates[analysis_type]
            market_data_str = self._format_market_data(data)
            
            prompt = template['user'].format(
                market_data=market_data_str,
                position_data=data.get('position', 'No current position')
            )
            
            response = self._call_claude_api(template['system'], prompt)
            parsed_result = self.parse_claude_response(response)
            
            if self.validate_analysis(parsed_result, data):
                return parsed_result
            else:
                self.logger.warning("Analysis validation failed, returning conservative result")
                return AnalysisResult(
                    signal="WAIT",
                    confidence=1,
                    reasoning="Analysis validation failed - insufficient data quality"
                )
                
        except Exception as e:
            self.logger.error(f"Error in analyze_market_data: {str(e)}")
            return self._create_error_result(str(e))

    def parse_claude_response(self, response: str) -> AnalysisResult:
        """
        Parse Claude's response and extract trading signals
        
        Args:
            response: Raw response string from Claude
            
        Returns:
            AnalysisResult object with parsed data
        """
        try:
            result = AnalysisResult(signal="WAIT", confidence=1)
            
            signal_match = re.search(r'Signal:\s*(BUY|SELL|HOLD|WAIT)', response, re.IGNORECASE)
            if signal_match:
                result.signal = signal_match.group(1).upper()
            
            confidence_match = re.search(r'Confidence:\s*(\d+)', response)
            if confidence_match:
                confidence = int(confidence_match.group(1))
                result.confidence = max(1, min(10, confidence))
            
            entry_match = re.search(r'Entry:\s*([\d.,]+)', response)
            if entry_match:
                result.entry_level = float(entry_match.group(1).replace(',', ''))
            
            target_match = re.search(r'Target:\s*([\d.,]+)', response)
            if target_match:
                result.target_level = float(target_match.group(1).replace(',', ''))
            
            stop_match = re.search(r'Stop:\s*([\d.,]+)', response)
            if stop_match:
                result.stop_level = float(stop_match.group(1).replace(',', ''))
            
            rr_match = re.search(r'Risk/Reward:\s*([\d.,]+)', response)
            if rr_match:
                result.risk_reward_ratio = float(rr_match.group(1).replace(',', ''))
            
            reasoning_match = re.search(r'Reasoning:\s*(.+?)(?:\n\n|\Z)', response, re.DOTALL)
            if reasoning_match:
                result.reasoning = reasoning_match.group(1).strip()
            
            if result.entry_level and result.target_level and result.stop_level:
                if result.signal in ['BUY', 'SELL'] and not result.risk_reward_ratio:
                    if result.signal == 'BUY':
                        risk = abs(result.entry_level - result.stop_level)
                        reward = abs(result.target_level - result.entry_level)
                    else:
                        risk = abs(result.stop_level - result.entry_level)
                        reward = abs(result.entry_level - result.target_level)
                    
                    if risk > 0:
                        result.risk_reward_ratio = round(reward / risk, 2)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error parsing Claude response: {str(e)}")
            return AnalysisResult(
                signal="WAIT",
                confidence=1,
                reasoning=f"Error parsing response: {str(e)}"
            )

    def validate_analysis(self, parsed_data: AnalysisResult, market_data: Dict[str, Any]) -> bool:
        """
        Validate the parsed analysis against market data
        
        Args:
            parsed_data: Parsed AnalysisResult object
            market_data: Original market data
            
        Returns:
            bool: True if analysis is valid, False otherwise
        """
        try:
            if parsed_data.confidence < 1 or parsed_data.confidence > 10:
                self.logger.warning("Invalid confidence level")
                return False
            
            if parsed_data.signal not in ['BUY', 'SELL', 'HOLD', 'WAIT']:
                self.logger.warning("Invalid signal type")
                return False
            
            current_price = market_data.get('current_price', 0)
            if current_price <= 0:
                self.logger.warning("Invalid current price in market data")
                return False
            
            if parsed_data.signal in ['BUY', 'SELL']:
                if not parsed_data.entry_level or parsed_data.entry_level <= 0:
                    self.logger.warning("Missing or invalid entry level for trade signal")
                    return False
                
                if not parsed_data.stop_level or parsed_data.stop_level <= 0:
                    self.logger.warning("Missing or invalid stop level for trade signal")
                    return False
                
                if parsed_data.signal == 'BUY':
                    if parsed_data.stop_level >= parsed_data.entry_level:
                        self.logger.warning("Invalid stop level for BUY signal (should be below entry)")
                        return False
                    if parsed_data.target_level and parsed_data.target_level <= parsed_data.entry_level:
                        self.logger.warning("Invalid target level for BUY signal (should be above entry)")
                        return False
                
                elif parsed_data.signal == 'SELL':
                    if parsed_data.stop_level <= parsed_data.entry_level:
                        self.logger.warning("Invalid stop level for SELL signal (should be above entry)")
                        return False
                    if parsed_data.target_level and parsed_data.target_level >= parsed_data.entry_level:
                        self.logger.warning("Invalid target level for SELL signal (should be below entry)")
                        return False
            
            if parsed_data.risk_reward_ratio and parsed_data.risk_reward_ratio < 0:
                self.logger.warning("Negative risk/reward ratio")
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error validating analysis: {str(e)}")
            return False

    def _call_claude_api(self, system_prompt: str, user_prompt: str) -> str:
        """
        Make API call to Claude (placeholder - implement actual API integration)
        
        Args:
            system_prompt: System message for Claude
            user_prompt: User message for Claude
            
        Returns:
            Response string from Claude
        """
        try:
            # TODO: Implement actual Claude API integration
            # This is a placeholder that should be replaced with real API calls
            self.logger.info("Making Claude API call...")
            
            # Simulate API response for development
            return """Signal: HOLD
Confidence: 5
Entry: 50000
Target: 52000
Stop: 48000
Risk/Reward: 1.0
Reasoning: Market showing consolidation pattern with mixed signals. Waiting for clearer directional move before taking position."""
            
        except Exception as e:
            self.logger.error(f"Claude API call failed: {str(e)}")
            raise

    def _format_market_data(self, data: Dict[str, Any]) -> str:
        """
        Format market data for Claude prompt
        
        Args:
            data: Market data dictionary
            
        Returns:
            Formatted string representation of market data
        """
        formatted = []
        
        if 'symbol' in data:
            formatted.append(f"Symbol: {data['symbol']}")
        if 'current_price' in data:
            formatted.append(f"Current Price: ${data['current_price']:.2f}")
        if 'volume' in data:
            formatted.append(f"Volume: {data['volume']}")
        if '24h_change' in data:
            formatted.append(f"24h Change: {data['24h_change']:.2f}%")
        
        if 'ohlcv' in data and len(data['ohlcv']) > 0:
            recent_candles = data['ohlcv'][-5:]  # Last 5 candles
            formatted.append("Recent OHLCV:")
            for i, candle in enumerate(recent_candles):
                formatted.append(f"  [{i+1}] O: {candle.get('open', 0):.2f}, H: {candle.get('high', 0):.2f}, L: {candle.get('low', 0):.2f}, C: {candle.get('close', 0):.2f}, V: {candle.get('volume', 0)}")
        
        if 'indicators' in data:
            formatted.append("Technical Indicators:")
            for indicator, value in data['indicators'].items():
                if isinstance(value, (int, float)):
                    formatted.append(f"  {indicator}: {value:.4f}")
                else:
                    formatted.append(f"  {indicator}: {value}")
        
        return '\n'.join(formatted)

    def _create_error_result(self, error_msg: str) -> AnalysisResult:
        """
        Create an error result with safe defaults
        
        Args:
            error_msg: Error message to include
            
        Returns:
            AnalysisResult with error information
        """
        return AnalysisResult(
            signal="WAIT",
            confidence=1,
            reasoning=f"Analysis error: {error_msg}"
        )