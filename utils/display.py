"""
Display utilities for crypto trading signals and web output
Provides console formatting and web-friendly data transformation
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Union
from dataclasses import asdict
import queue
import threading

from analysis.signal_generator import ScalpingSignal, SwingSignal


def format_signal_output(result: Dict[str, Any]) -> str:
    """
    Format signal analysis result for console display
    
    Args:
        result: Analysis result dictionary
        
    Returns:
        Formatted string for console output
    """
    try:
        symbol = result.get('symbol', 'Unknown')
        timestamp = result.get('analysis_timestamp', datetime.now().isoformat())
        
        output = []
        output.append(f"\n{'='*60}")
        output.append(f"ANALYSIS RESULTS FOR {symbol}")
        output.append(f"{'='*60}")
        output.append(f"Timestamp: {timestamp}")
        output.append("")
        
        # Scalping Signal
        scalping_signal = result.get('scalping_signal')
        if scalping_signal:
            output.append("SCALPING SIGNAL:")
            output.append(f"  Direction: {scalping_signal.direction.value}")
            output.append(f"  Confidence: {scalping_signal.confidence}%")
            output.append(f"  Entry Price: ${scalping_signal.entry_price:.4f}")
            if scalping_signal.targets:
                targets_str = ", ".join([f"${t:.4f}" for t in scalping_signal.targets])
                output.append(f"  Targets: {targets_str}")
            if scalping_signal.stop_loss:
                output.append(f"  Stop Loss: ${scalping_signal.stop_loss:.4f}")
            output.append(f"  Risk/Reward: {scalping_signal.risk_reward_ratio:.2f}")
            output.append(f"  Max Hold Time: {scalping_signal.max_hold_time}")
            if scalping_signal.reasoning:
                output.append(f"  Reasoning: {scalping_signal.reasoning[:100]}...")
        else:
            output.append("SCALPING SIGNAL: No signal generated")
        
        output.append("")
        
        # Swing Signal
        swing_signal = result.get('swing_signal')
        if swing_signal:
            output.append("SWING SIGNAL:")
            output.append(f"  Direction: {swing_signal.direction.value}")
            output.append(f"  Confidence: {swing_signal.confidence}%")
            if swing_signal.entry_zone:
                output.append(f"  Entry Zone: ${swing_signal.entry_zone['min']:.4f} - ${swing_signal.entry_zone['max']:.4f}")
            if swing_signal.targets:
                targets_str = ", ".join([f"${t:.4f}" for t in swing_signal.targets])
                output.append(f"  Targets: {targets_str}")
            if swing_signal.stop_loss:
                output.append(f"  Stop Loss: ${swing_signal.stop_loss:.4f}")
            output.append(f"  Risk/Reward: {swing_signal.risk_reward_ratio:.2f}")
            output.append(f"  Position Size: {swing_signal.position_size}%")
            output.append(f"  Expected Duration: {swing_signal.expected_duration}")
            if swing_signal.reasoning:
                output.append(f"  Reasoning: {swing_signal.reasoning[:100]}...")
        else:
            output.append("SWING SIGNAL: No signal generated")
        
        output.append("")
        
        # Risk Analysis
        risk_analysis = result.get('risk_analysis')
        if risk_analysis:
            output.append("RISK ANALYSIS:")
            output.append(f"  Overall Risk: {risk_analysis.get('overall_risk', 'Unknown')}")
            output.append(f"  Risk Score: {risk_analysis.get('risk_score', 0)}/100")
            output.append(f"  Volatility Level: {risk_analysis.get('volatility_level', 'Unknown')}")
        
        # Market Context
        market_data = result.get('market_data')
        if market_data:
            output.append("")
            output.append("MARKET CONTEXT:")
            output.append(f"  Current Price: ${market_data.get('current_price', 0):.4f}")
            output.append(f"  24h Change: {market_data.get('price_change_24h', 0):.2f}%")
            output.append(f"  Volume: {market_data.get('volume', 0):,.0f}")
        
        output.append("="*60)
        
        return "\n".join(output)
        
    except Exception as e:
        logging.getLogger(__name__).error(f"Error formatting signal output: {e}")
        return f"Error formatting signal for {result.get('symbol', 'Unknown')}: {str(e)}"


def create_market_dashboard(symbols: List[str], results: List[Dict[str, Any]]) -> str:
    """
    Create a market dashboard display for multiple symbols
    
    Args:
        symbols: List of symbols to display
        results: List of analysis results
        
    Returns:
        Formatted dashboard string
    """
    try:
        output = []
        output.append(f"\n{'='*80}")
        output.append("CRYPTO TRADING MARKET DASHBOARD")
        output.append(f"{'='*80}")
        output.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        output.append(f"Symbols Analyzed: {len(symbols)}")
        output.append("")
        
        # Summary table header
        output.append(f"{'Symbol':<12} {'Scalping':<12} {'S-Conf':<8} {'Swing':<12} {'W-Conf':<8} {'Price':<12}")
        output.append("-" * 80)
        
        for result in results:
            if 'error' in result:
                continue
                
            symbol = result.get('symbol', 'Unknown')[:10]
            
            scalping_signal = result.get('scalping_signal')
            scalping_dir = scalping_signal.direction.value[:10] if scalping_signal else "N/A"
            scalping_conf = f"{scalping_signal.confidence}%" if scalping_signal else "0%"
            
            swing_signal = result.get('swing_signal')
            swing_dir = swing_signal.direction.value[:10] if swing_signal else "N/A"
            swing_conf = f"{swing_signal.confidence}%" if swing_signal else "0%"
            
            market_data = result.get('market_data', {})
            price = f"${market_data.get('current_price', 0):.2f}"
            
            output.append(f"{symbol:<12} {scalping_dir:<12} {scalping_conf:<8} {swing_dir:<12} {swing_conf:<8} {price:<12}")
        
        output.append("="*80)
        
        return "\n".join(output)
        
    except Exception as e:
        logging.getLogger(__name__).error(f"Error creating market dashboard: {e}")
        return f"Error creating market dashboard: {str(e)}"


class WebDisplayManager:
    """
    Manages web-friendly display and data formatting for the trading interface
    """
    
    def __init__(self):
        """Initialize the WebDisplayManager"""
        self.logger = logging.getLogger(__name__)
        self.signal_queue = queue.Queue(maxsize=1000)
        self.performance_metrics = {
            'total_signals': 0,
            'successful_analyses': 0,
            'failed_analyses': 0,
            'average_response_time': 0.0,
            'uptime_start': datetime.now(),
            'last_signal_time': None
        }
        self._lock = threading.Lock()
    
    def format_for_web(self, signal: Union[ScalpingSignal, SwingSignal, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Format signal data for web frontend consumption
        
        Args:
            signal: Signal object or dictionary to format
            
        Returns:
            JSON-serializable dictionary
        """
        try:
            if isinstance(signal, dict):
                # Handle dictionary format (e.g., analysis result)
                web_data = {
                    'id': f"{signal.get('symbol', '')}_{int(datetime.now().timestamp())}",
                    'timestamp': signal.get('analysis_timestamp', datetime.now().isoformat()),
                    'symbol': signal.get('symbol', ''),
                    'signals': []
                }
                
                # Add scalping signal
                if 'scalping_signal' in signal:
                    scalping = signal['scalping_signal']
                    if scalping:
                        web_data['signals'].append({
                            'type': 'scalping',
                            'direction': scalping.direction.value,
                            'confidence': scalping.confidence,
                            'entry_price': scalping.entry_price,
                            'targets': scalping.targets,
                            'stop_loss': scalping.stop_loss,
                            'risk_reward_ratio': scalping.risk_reward_ratio,
                            'max_hold_time_hours': scalping.max_hold_time.total_seconds() / 3600,
                            'reasoning': scalping.reasoning
                        })
                
                # Add swing signal
                if 'swing_signal' in signal:
                    swing = signal['swing_signal']
                    if swing:
                        web_data['signals'].append({
                            'type': 'swing',
                            'direction': swing.direction.value,
                            'confidence': swing.confidence,
                            'entry_zone': swing.entry_zone,
                            'targets': swing.targets,
                            'stop_loss': swing.stop_loss,
                            'risk_reward_ratio': swing.risk_reward_ratio,
                            'position_size': swing.position_size,
                            'expected_duration_days': swing.expected_duration.total_seconds() / (24 * 3600),
                            'reasoning': swing.reasoning
                        })
                
                # Add market data
                if 'market_data' in signal:
                    web_data['market_data'] = signal['market_data']
                
                # Add risk analysis
                if 'risk_analysis' in signal:
                    web_data['risk_analysis'] = signal['risk_analysis']
                
                return web_data
            
            else:
                # Handle signal object directly
                signal_dict = asdict(signal) if hasattr(signal, '__dataclass_fields__') else signal
                
                # Convert datetime objects to ISO strings
                if 'timestamp' in signal_dict:
                    signal_dict['timestamp'] = signal_dict['timestamp'].isoformat() if hasattr(signal_dict['timestamp'], 'isoformat') else str(signal_dict['timestamp'])
                
                # Convert timedelta objects
                if 'max_hold_time' in signal_dict and signal_dict['max_hold_time']:
                    signal_dict['max_hold_time_hours'] = signal_dict['max_hold_time'].total_seconds() / 3600
                    del signal_dict['max_hold_time']
                
                if 'expected_duration' in signal_dict and signal_dict['expected_duration']:
                    signal_dict['expected_duration_days'] = signal_dict['expected_duration'].total_seconds() / (24 * 3600)
                    del signal_dict['expected_duration']
                
                # Convert enum values
                if 'direction' in signal_dict:
                    signal_dict['direction'] = signal_dict['direction'].value if hasattr(signal_dict['direction'], 'value') else signal_dict['direction']
                
                return {
                    'id': f"signal_{int(datetime.now().timestamp())}",
                    'timestamp': datetime.now().isoformat(),
                    **signal_dict
                }
                
        except Exception as e:
            self.logger.error(f"Error formatting signal for web: {e}")
            return {
                'id': f"error_{int(datetime.now().timestamp())}",
                'timestamp': datetime.now().isoformat(),
                'error': str(e),
                'signal_type': 'error'
            }
    
    def generate_dashboard_data(self) -> Dict[str, Any]:
        """
        Generate comprehensive dashboard data for web interface
        
        Returns:
            Dashboard metrics and status information
        """
        try:
            with self._lock:
                current_time = datetime.now()
                uptime = current_time - self.performance_metrics['uptime_start']
                
                dashboard_data = {
                    'status': {
                        'system_status': 'running',
                        'uptime_seconds': uptime.total_seconds(),
                        'uptime_formatted': str(uptime).split('.')[0],  # Remove microseconds
                        'last_update': current_time.isoformat(),
                        'queue_size': self.signal_queue.qsize()
                    },
                    'performance': {
                        'total_signals': self.performance_metrics['total_signals'],
                        'successful_analyses': self.performance_metrics['successful_analyses'],
                        'failed_analyses': self.performance_metrics['failed_analyses'],
                        'success_rate': (self.performance_metrics['successful_analyses'] / 
                                       max(self.performance_metrics['total_signals'], 1) * 100),
                        'average_response_time': self.performance_metrics['average_response_time'],
                        'last_signal_time': self.performance_metrics['last_signal_time']
                    },
                    'alerts': {
                        'active_alerts': 0,  # Could be extended to track active alerts
                        'high_confidence_signals': 0,  # Count of recent high confidence signals
                        'risk_warnings': 0  # Count of risk warnings
                    },
                    'market_summary': {
                        'symbols_monitored': 0,  # Will be updated by calling code
                        'trending_up': 0,
                        'trending_down': 0,
                        'sideways': 0
                    }
                }
                
                return dashboard_data
                
        except Exception as e:
            self.logger.error(f"Error generating dashboard data: {e}")
            return {
                'status': {'system_status': 'error', 'error': str(e)},
                'performance': {},
                'alerts': {},
                'market_summary': {}
            }
    
    def create_signal_cards(self, signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Create formatted signal cards for web display
        
        Args:
            signals: List of signal data
            
        Returns:
            List of formatted signal cards
        """
        try:
            signal_cards = []
            
            for signal in signals:
                web_signal = self.format_for_web(signal)
                
                # Create card with enhanced display properties
                card = {
                    'id': web_signal.get('id'),
                    'timestamp': web_signal.get('timestamp'),
                    'symbol': web_signal.get('symbol', ''),
                    'signals': web_signal.get('signals', []),
                    'market_data': web_signal.get('market_data', {}),
                    'risk_analysis': web_signal.get('risk_analysis', {}),
                    'display_properties': {
                        'priority': self._calculate_signal_priority(web_signal),
                        'color_theme': self._get_signal_color_theme(web_signal),
                        'confidence_badge': self._get_confidence_badge(web_signal),
                        'risk_level': self._get_risk_level(web_signal)
                    }
                }
                
                signal_cards.append(card)
            
            return signal_cards
            
        except Exception as e:
            self.logger.error(f"Error creating signal cards: {e}")
            return []
    
    def get_performance_chart_data(self, timeframe_hours: int = 24) -> Dict[str, Any]:
        """
        Generate performance chart data for web visualization
        
        Args:
            timeframe_hours: Hours of data to include in chart
            
        Returns:
            Chart data for visualization
        """
        try:
            current_time = datetime.now()
            start_time = current_time - timedelta(hours=timeframe_hours)
            
            # Generate sample data points (in real implementation, this would come from stored metrics)
            chart_data = {
                'labels': [],
                'datasets': {
                    'signals_generated': {
                        'label': 'Signals Generated',
                        'data': [],
                        'borderColor': '#3b82f6',
                        'backgroundColor': 'rgba(59, 130, 246, 0.1)'
                    },
                    'success_rate': {
                        'label': 'Success Rate (%)',
                        'data': [],
                        'borderColor': '#10b981',
                        'backgroundColor': 'rgba(16, 185, 129, 0.1)'
                    },
                    'average_confidence': {
                        'label': 'Average Confidence',
                        'data': [],
                        'borderColor': '#f59e0b',
                        'backgroundColor': 'rgba(245, 158, 11, 0.1)'
                    }
                },
                'performance_summary': {
                    'total_signals': self.performance_metrics['total_signals'],
                    'avg_response_time': self.performance_metrics['average_response_time'],
                    'uptime_hours': (current_time - self.performance_metrics['uptime_start']).total_seconds() / 3600
                }
            }
            
            # Generate hourly data points
            for i in range(timeframe_hours):
                timestamp = start_time + timedelta(hours=i)
                chart_data['labels'].append(timestamp.strftime('%H:%M'))
                
                # Sample data - in real implementation, fetch from database/metrics store
                chart_data['datasets']['signals_generated']['data'].append(i % 3 + 1)
                chart_data['datasets']['success_rate']['data'].append(85 + (i % 10))
                chart_data['datasets']['average_confidence']['data'].append(70 + (i % 20))
            
            return chart_data
            
        except Exception as e:
            self.logger.error(f"Error generating chart data: {e}")
            return {
                'labels': [],
                'datasets': {},
                'performance_summary': {},
                'error': str(e)
            }
    
    def add_signal_to_queue(self, signal_data: Dict[str, Any]) -> None:
        """
        Add signal to the real-time queue for WebSocket broadcasting
        
        Args:
            signal_data: Signal data to queue
        """
        try:
            with self._lock:
                if not self.signal_queue.full():
                    self.signal_queue.put(signal_data)
                    self.performance_metrics['total_signals'] += 1
                    self.performance_metrics['last_signal_time'] = datetime.now().isoformat()
                else:
                    # Remove oldest signal if queue is full
                    try:
                        self.signal_queue.get_nowait()
                        self.signal_queue.put(signal_data)
                    except queue.Empty:
                        pass
                        
        except Exception as e:
            self.logger.error(f"Error adding signal to queue: {e}")
    
    def get_queued_signals(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Get signals from the queue for broadcasting
        
        Args:
            limit: Maximum number of signals to return
            
        Returns:
            List of queued signals
        """
        signals = []
        try:
            count = 0
            while not self.signal_queue.empty() and (limit is None or count < limit):
                try:
                    signal = self.signal_queue.get_nowait()
                    signals.append(signal)
                    count += 1
                except queue.Empty:
                    break
                    
        except Exception as e:
            self.logger.error(f"Error getting queued signals: {e}")
        
        return signals
    
    def format_error_for_web(self, error: Exception, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Format error messages for web-friendly display
        
        Args:
            error: Exception object
            context: Additional context information
            
        Returns:
            Web-friendly error data
        """
        return {
            'error': True,
            'error_type': type(error).__name__,
            'message': str(error),
            'timestamp': datetime.now().isoformat(),
            'context': context or {},
            'severity': 'error'
        }
    
    def _calculate_signal_priority(self, signal_data: Dict[str, Any]) -> str:
        """Calculate display priority for signal"""
        try:
            signals = signal_data.get('signals', [])
            max_confidence = max([s.get('confidence', 0) for s in signals], default=0)
            
            if max_confidence >= 80:
                return 'high'
            elif max_confidence >= 60:
                return 'medium'
            else:
                return 'low'
        except:
            return 'low'
    
    def _get_signal_color_theme(self, signal_data: Dict[str, Any]) -> str:
        """Get color theme based on signal direction"""
        try:
            signals = signal_data.get('signals', [])
            directions = [s.get('direction') for s in signals]
            
            if 'BUY' in directions:
                return 'green'
            elif 'SELL' in directions:
                return 'red'
            else:
                return 'gray'
        except:
            return 'gray'
    
    def _get_confidence_badge(self, signal_data: Dict[str, Any]) -> str:
        """Get confidence badge style"""
        try:
            signals = signal_data.get('signals', [])
            max_confidence = max([s.get('confidence', 0) for s in signals], default=0)
            
            if max_confidence >= 80:
                return 'success'
            elif max_confidence >= 60:
                return 'warning'
            else:
                return 'secondary'
        except:
            return 'secondary'
    
    def _get_risk_level(self, signal_data: Dict[str, Any]) -> str:
        """Get risk level indicator"""
        try:
            risk_analysis = signal_data.get('risk_analysis', {})
            risk_score = risk_analysis.get('risk_score', 50)
            
            if risk_score >= 70:
                return 'high'
            elif risk_score >= 40:
                return 'medium'
            else:
                return 'low'
        except:
            return 'medium'


# Create global instance for use across the application
web_display_manager = WebDisplayManager()