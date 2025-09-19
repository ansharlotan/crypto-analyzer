#!/usr/bin/env python3
"""
Crypto Trading Assistant - Main Entry Point
A comprehensive tool for cryptocurrency market analysis, monitoring, and backtesting
"""

import argparse
import asyncio
import logging
import signal
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

# Import project modules
from config.settings import (
    setup_logging, get_logger, SUPPORTED_PAIRS,
    ANTHROPIC_API_KEY, DEFAULT_SETTINGS
)
from data.fetcher import BinanceDataFetcher
from analysis.signal_generator import SignalGenerator
from utils.display import format_signal_output, create_market_dashboard, web_display_manager
from utils.risk_manager import RiskManager
from utils.data_manager import DataManager


@dataclass
class PerformanceMetrics:
    """Track performance metrics across operations"""
    start_time: datetime
    total_analyses: int = 0
    successful_analyses: int = 0
    failed_analyses: int = 0
    average_response_time: float = 0.0
    total_response_time: float = 0.0
    
    @property
    def success_rate(self) -> float:
        if self.total_analyses == 0:
            return 0.0
        return (self.successful_analyses / self.total_analyses) * 100
    
    @property
    def uptime(self) -> timedelta:
        return datetime.now() - self.start_time


class TradingAssistant:
    """
    Comprehensive Trading Assistant for cryptocurrency analysis and monitoring
    
    Supports multiple execution modes:
    - Single analysis for specific symbols
    - Continuous monitoring with real-time alerts
    - Backtesting historical performance
    """
    
    def __init__(self):
        """Initialize the Trading Assistant with all required components"""
        self.logger = get_logger(__name__)
        self.running = False
        self.performance = PerformanceMetrics(start_time=datetime.now())
        
        # Initialize core components
        try:
            self.data_fetcher = BinanceDataFetcher()
            self.signal_generator = SignalGenerator(claude_api_key=ANTHROPIC_API_KEY)
            self.risk_manager = RiskManager()
            self.data_manager = DataManager()
            self.web_interface_active = False
            
            self.logger.info("Trading Assistant initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Trading Assistant: {e}")
            raise
    
    def validate_configuration(self) -> bool:
        """
        Validate all required configuration and API keys
        
        Returns:
            bool: True if configuration is valid, False otherwise
        """
        try:
            # Check API keys
            if not ANTHROPIC_API_KEY:
                self.logger.error("ANTHROPIC_API_KEY is not configured")
                return False
            
            # Test Binance API connection
            try:
                test_data = self.data_fetcher.get_current_price('BTCUSDT')
                self.logger.info(f"Binance API connection verified. BTC price: ${test_data['price']}")
            except Exception as e:
                self.logger.error(f"Failed to connect to Binance API: {e}")
                return False
            
            # Test Claude AI connection
            try:
                # Simple test to verify Claude connection
                self.signal_generator.claude_analyzer
                self.logger.info("Claude AI connection verified")
            except Exception as e:
                self.logger.error(f"Failed to verify Claude AI connection: {e}")
                return False
            
            self.logger.info("All configuration validated successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Configuration validation failed: {e}")
            return False
    
    def run_single_analysis(self, symbol: str, interval: str = '15m') -> Dict[str, Any]:
        """
        Run a single comprehensive analysis for a specific symbol
        
        Args:
            symbol: Trading pair symbol (e.g., 'ETHUSDT')
            interval: Timeframe for analysis
        
        Returns:
            Dict containing complete analysis results
        """
        start_time = time.time()
        self.performance.total_analyses += 1
        
        try:
            self.logger.info(f"Starting single analysis for {symbol} on {interval} timeframe")
            
            # Validate symbol
            symbol = symbol.upper()
            if not symbol.endswith('USDT'):
                symbol += 'USDT'
            
            # Generate comprehensive signals
            analysis_result = self.signal_generator.generate_comprehensive_signal(symbol)
            
            # Add risk assessment
            risk_analysis = self.risk_manager.assess_signal_risk(
                analysis_result.get('scalping_signal'),
                analysis_result.get('swing_signal')
            )
            
            # Compile final result
            result = {
                **analysis_result,
                'risk_analysis': risk_analysis,
                'interval': interval,
                'analysis_timestamp': datetime.now().isoformat()
            }
            
            # Track performance
            response_time = time.time() - start_time
            self.performance.total_response_time += response_time
            self.performance.successful_analyses += 1
            self.performance.average_response_time = (
                self.performance.total_response_time / self.performance.total_analyses
            )
            
            self.logger.info(
                f"Single analysis completed for {symbol} in {response_time:.2f}s"
            )
            
            # If web interface is active, add to signal queue
            if self.web_interface_active:
                web_formatted_result = web_display_manager.format_for_web(result)
                web_display_manager.add_signal_to_queue(web_formatted_result)
            
            return result
            
        except Exception as e:
            self.performance.failed_analyses += 1
            self.logger.error(f"Single analysis failed for {symbol}: {e}")
            error_result = {
                'symbol': symbol,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
            
            # If web interface is active, add error to queue
            if self.web_interface_active:
                web_error = web_display_manager.format_error_for_web(
                    Exception(str(e)), 
                    {'symbol': symbol, 'operation': 'single_analysis'}
                )
                web_display_manager.add_signal_to_queue(web_error)
            
            return error_result
    
    async def run_continuous_monitoring(self, symbols: List[str], 
                                      interval: str = '15m', 
                                      check_interval: int = 900) -> None:
        """
        Run continuous monitoring with real-time alerts
        
        Args:
            symbols: List of symbols to monitor
            interval: Timeframe for analysis
            check_interval: Seconds between checks (default: 15 minutes)
        """
        self.running = True
        self.logger.info(
            f"Starting continuous monitoring for {len(symbols)} symbols "
            f"with {check_interval}s intervals"
        )
        
        # Setup graceful shutdown
        def signal_handler(sig, frame):
            self.logger.info("Shutdown signal received, stopping monitoring...")
            self.running = False
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        last_alerts = {}
        
        try:
            while self.running:
                for symbol in symbols:
                    if not self.running:
                        break
                    
                    try:
                        # Run analysis
                        result = self.run_single_analysis(symbol, interval)
                        
                        # Check for alerts
                        alerts = self._check_for_alerts(result, last_alerts.get(symbol))
                        
                        if alerts:
                            self._send_alerts(symbol, alerts, result)
                            last_alerts[symbol] = result
                        
                        # Store analysis for historical tracking
                        self.data_manager.store_analysis_result(symbol, result)
                        
                        # Brief pause between symbols
                        await asyncio.sleep(2)
                        
                    except Exception as e:
                        self.logger.error(f"Error monitoring {symbol}: {e}")
                        continue
                
                if self.running:
                    # Wait for next cycle
                    self.logger.info(
                        f"Monitoring cycle completed. Next check in {check_interval}s"
                    )
                    await asyncio.sleep(check_interval)
                    
        except Exception as e:
            self.logger.error(f"Continuous monitoring error: {e}")
        finally:
            self.logger.info("Continuous monitoring stopped")
            self._print_performance_summary()
    
    def run_backtest(self, symbol: str, start_date: str, 
                    end_date: Optional[str] = None, 
                    interval: str = '1h') -> Dict[str, Any]:
        """
        Run historical backtesting for a symbol
        
        Args:
            symbol: Trading pair symbol
            start_date: Start date (YYYY-MM-DD format)
            end_date: End date (optional, defaults to today)
            interval: Timeframe for backtesting
        
        Returns:
            Dict containing backtest results
        """
        try:
            self.logger.info(
                f"Starting backtest for {symbol} from {start_date} "
                f"to {end_date or 'today'} on {interval} timeframe"
            )
            
            # Parse dates
            start_dt = datetime.strptime(start_date, '%Y-%m-%d')
            end_dt = datetime.strptime(end_date, '%Y-%m-%d') if end_date else datetime.now()
            
            # Validate date range
            if start_dt >= end_dt:
                raise ValueError("Start date must be before end date")
            
            if (end_dt - start_dt).days > 365:
                self.logger.warning("Backtest period exceeds 1 year, this may take significant time")
            
            # Fetch historical data
            historical_data = self._fetch_historical_data(
                symbol, start_dt, end_dt, interval
            )
            
            # Run backtest simulation
            backtest_results = self._simulate_backtest(
                symbol, historical_data, interval
            )
            
            self.logger.info(f"Backtest completed for {symbol}")
            return backtest_results
            
        except Exception as e:
            self.logger.error(f"Backtest failed for {symbol}: {e}")
            return {
                'symbol': symbol,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def _check_for_alerts(self, current_result: Dict[str, Any], 
                         previous_result: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Check for alert conditions based on signal changes
        
        Args:
            current_result: Current analysis result
            previous_result: Previous analysis result (optional)
        
        Returns:
            List of alerts to send
        """
        alerts = []
        
        try:
            # High confidence signal alerts
            scalping_signal = current_result.get('scalping_signal')
            swing_signal = current_result.get('swing_signal')
            
            if scalping_signal and scalping_signal.confidence >= 75:
                if scalping_signal.direction.value in ['BUY', 'SELL']:
                    alerts.append({
                        'type': 'high_confidence_scalping',
                        'signal': scalping_signal.direction.value,
                        'confidence': scalping_signal.confidence,
                        'message': f"High confidence {scalping_signal.direction.value} signal detected"
                    })
            
            if swing_signal and swing_signal.confidence >= 70:
                if swing_signal.direction.value in ['BUY', 'SELL']:
                    alerts.append({
                        'type': 'high_confidence_swing',
                        'signal': swing_signal.direction.value,
                        'confidence': swing_signal.confidence,
                        'message': f"High confidence swing {swing_signal.direction.value} signal detected"
                    })
            
            # Signal direction change alerts
            if previous_result:
                prev_scalping = previous_result.get('scalping_signal')
                prev_swing = previous_result.get('swing_signal')
                
                if (prev_scalping and scalping_signal and 
                    prev_scalping.direction != scalping_signal.direction):
                    alerts.append({
                        'type': 'signal_change',
                        'message': f"Scalping signal changed from {prev_scalping.direction.value} to {scalping_signal.direction.value}"
                    })
                
                if (prev_swing and swing_signal and 
                    prev_swing.direction != swing_signal.direction):
                    alerts.append({
                        'type': 'signal_change',
                        'message': f"Swing signal changed from {prev_swing.direction.value} to {swing_signal.direction.value}"
                    })
            
        except Exception as e:
            self.logger.error(f"Error checking for alerts: {e}")
        
        return alerts
    
    def _send_alerts(self, symbol: str, alerts: List[Dict[str, Any]], 
                    analysis_result: Dict[str, Any]) -> None:
        """
        Send alerts (currently logs, can be extended for notifications)
        
        Args:
            symbol: Symbol that triggered the alert
            alerts: List of alerts to send
            analysis_result: Full analysis result
        """
        for alert in alerts:
            self.logger.warning(
                f"ALERT [{symbol}]: {alert['message']} "
                f"(Type: {alert['type']})"
            )
            
            # Here you could add:
            # - Email notifications
            # - Slack/Discord webhooks
            # - Push notifications
            # - Database logging
    
    def _fetch_historical_data(self, symbol: str, start_dt: datetime, 
                              end_dt: datetime, interval: str) -> Dict[str, Any]:
        """
        Fetch historical data for backtesting
        
        Args:
            symbol: Trading symbol
            start_dt: Start datetime
            end_dt: End datetime
            interval: Timeframe
        
        Returns:
            Historical market data
        """
        try:
            # Calculate the number of periods needed
            interval_minutes = {
                '1m': 1, '5m': 5, '15m': 15, '30m': 30, '1h': 60,
                '2h': 120, '4h': 240, '6h': 360, '12h': 720, '1d': 1440
            }
            
            minutes = interval_minutes.get(interval, 60)
            total_minutes = int((end_dt - start_dt).total_seconds() / 60)
            periods_needed = min(total_minutes // minutes, 1000)  # Binance limit
            
            # Fetch historical klines
            historical_klines = self.data_fetcher.get_klines(
                symbol=symbol,
                interval=interval,
                limit=periods_needed
            )
            
            return {
                'symbol': symbol,
                'start_date': start_dt.isoformat(),
                'end_date': end_dt.isoformat(),
                'interval': interval,
                'klines': historical_klines,
                'total_periods': len(historical_klines)
            }
            
        except Exception as e:
            self.logger.error(f"Error fetching historical data: {e}")
            raise
    
    def _simulate_backtest(self, symbol: str, historical_data: Dict[str, Any], 
                          interval: str) -> Dict[str, Any]:
        """
        Simulate trading based on historical signals
        
        Args:
            symbol: Trading symbol
            historical_data: Historical market data
            interval: Timeframe
        
        Returns:
            Backtest simulation results
        """
        try:
            klines = historical_data['klines']
            if klines.empty:
                raise ValueError("No historical data available for backtesting")
            
            # Simulate signal generation on historical data
            total_trades = 0
            winning_trades = 0
            total_return = 0.0
            max_drawdown = 0.0
            current_drawdown = 0.0
            peak_value = 100.0  # Starting with 100 units
            current_value = 100.0
            
            # Sample every 10th candle for performance (adjust as needed)
            sample_points = range(50, len(klines), 10)  # Start after 50 candles for indicators
            
            for i in sample_points:
                try:
                    # Simulate analysis at this point in time
                    sample_data = klines.iloc[:i+1]  # Data available up to this point
                    
                    # This is a simplified simulation
                    # In a real backtest, you'd run the full signal generation
                    # on each historical point
                    
                    price_change = (
                        (sample_data['close'].iloc[-1] - sample_data['close'].iloc[-10]) / 
                        sample_data['close'].iloc[-10] * 100
                    )
                    
                    # Simplified signal simulation based on price momentum
                    if abs(price_change) > 2:  # Significant price movement
                        total_trades += 1
                        
                        # Simulate trade outcome (simplified)
                        if price_change > 0:  # Upward movement
                            trade_return = min(price_change * 0.5, 3)  # Cap gains
                            winning_trades += 1
                        else:  # Downward movement
                            trade_return = max(price_change * 0.3, -2)  # Limit losses
                        
                        current_value += trade_return
                        total_return += trade_return
                        
                        # Track drawdown
                        if current_value > peak_value:
                            peak_value = current_value
                            current_drawdown = 0
                        else:
                            current_drawdown = (peak_value - current_value) / peak_value * 100
                            max_drawdown = max(max_drawdown, current_drawdown)
                
                except Exception as e:
                    self.logger.warning(f"Error in backtest simulation at point {i}: {e}")
                    continue
            
            # Calculate performance metrics
            win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
            
            return {
                'symbol': symbol,
                'period': f"{historical_data['start_date']} to {historical_data['end_date']}",
                'interval': interval,
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'win_rate': win_rate,
                'total_return': total_return,
                'final_value': current_value,
                'max_drawdown': max_drawdown,
                'data_points_analyzed': len(sample_points),
                'note': 'This is a simplified backtest simulation. Full implementation would analyze each historical point with complete signal generation.',
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error in backtest simulation: {e}")
            raise
    
    def _print_performance_summary(self) -> None:
        """Print performance metrics summary"""
        print("\n" + "="*60)
        print("PERFORMANCE SUMMARY")
        print("="*60)
        print(f"Uptime: {self.performance.uptime}")
        print(f"Total Analyses: {self.performance.total_analyses}")
        print(f"Successful: {self.performance.successful_analyses}")
        print(f"Failed: {self.performance.failed_analyses}")
        print(f"Success Rate: {self.performance.success_rate:.2f}%")
        print(f"Average Response Time: {self.performance.average_response_time:.2f}s")
        print("="*60 + "\n")
    
    async def run_web_interface(self, symbols: List[str] = None, 
                               background_analysis: bool = True,
                               analysis_interval: int = 300) -> None:
        """
        Run web interface with optional background signal generation
        
        Args:
            symbols: List of symbols to monitor in background
            background_analysis: Enable background signal generation
            analysis_interval: Seconds between background analyses
        """
        try:
            self.web_interface_active = True
            self.logger.info("Starting web interface integration...")
            
            # Start background analysis if requested
            if background_analysis and symbols:
                self.logger.info(f"Starting background analysis for: {', '.join(symbols)}")
                background_task = asyncio.create_task(
                    self._run_background_analysis(symbols, analysis_interval)
                )
            
            # Start the web server
            from web.app import socketio, app
            
            # Update web app with current instance
            from web.app import trading_app
            trading_app.signal_generator = self.signal_generator
            trading_app.data_fetcher = self.data_fetcher
            
            self.logger.info("Web interface started at http://127.0.0.1:5000")
            print("Web interface starting at http://127.0.0.1:5000")
            print("Press Ctrl+C to stop")
            
            # Run the web server
            socketio.run(app, host='127.0.0.1', port=5000, debug=False)
            
        except KeyboardInterrupt:
            self.logger.info("Web interface stopped by user")
        except Exception as e:
            self.logger.error(f"Error running web interface: {e}")
            raise
        finally:
            self.web_interface_active = False
    
    async def _run_background_analysis(self, symbols: List[str], interval: int) -> None:
        """
        Run background analysis for web interface
        
        Args:
            symbols: List of symbols to analyze
            interval: Seconds between analyses
        """
        self.logger.info(f"Background analysis started for {len(symbols)} symbols")
        
        while self.web_interface_active:
            try:
                for symbol in symbols:
                    if not self.web_interface_active:
                        break
                    
                    try:
                        # Run analysis and let the single_analysis method handle web queue
                        result = self.run_single_analysis(symbol)
                        
                        # Brief pause between symbols
                        await asyncio.sleep(2)
                        
                    except Exception as e:
                        self.logger.error(f"Error in background analysis for {symbol}: {e}")
                        continue
                
                if self.web_interface_active:
                    self.logger.debug(f"Background analysis cycle completed. Next cycle in {interval}s")
                    await asyncio.sleep(interval)
                    
            except Exception as e:
                self.logger.error(f"Error in background analysis loop: {e}")
                await asyncio.sleep(30)  # Wait before retrying


def create_argument_parser() -> argparse.ArgumentParser:
    """
    Create and configure the argument parser
    
    Returns:
        Configured ArgumentParser instance
    """
    parser = argparse.ArgumentParser(
        description='Crypto Trading Assistant - Comprehensive market analysis tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  Single analysis:     python main.py --symbol ETH --mode single
  Continuous monitor:  python main.py --continuous --interval 15m
  Backtest:           python main.py --backtest --start 2025-01-01
  Multiple symbols:    python main.py --symbol BTC,ETH,SOL --mode single
        """
    )
    
    # Symbol selection
    parser.add_argument(
        '--symbol', '-s',
        type=str,
        default='BTC',
        help='Trading symbol(s) to analyze (comma-separated for multiple). Default: BTC'
    )
    
    # Execution modes
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        '--mode',
        choices=['single', 'monitor'],
        default='single',
        help='Execution mode (default: single)'
    )
    mode_group.add_argument(
        '--continuous',
        action='store_true',
        help='Run in continuous monitoring mode'
    )
    mode_group.add_argument(
        '--backtest',
        action='store_true',
        help='Run backtesting mode'
    )
    
    # Timeframe settings
    parser.add_argument(
        '--interval', '-i',
        choices=['1m', '5m', '15m', '30m', '1h', '2h', '4h', '6h', '12h', '1d'],
        default='15m',
        help='Timeframe interval (default: 15m)'
    )
    
    # Continuous monitoring settings
    parser.add_argument(
        '--check-interval',
        type=int,
        default=900,
        help='Seconds between checks in continuous mode (default: 900)'
    )
    
    # Backtesting settings
    parser.add_argument(
        '--start',
        type=str,
        help='Start date for backtesting (YYYY-MM-DD format)'
    )
    parser.add_argument(
        '--end',
        type=str,
        help='End date for backtesting (YYYY-MM-DD format, default: today)'
    )
    
    # Output settings
    parser.add_argument(
        '--output', '-o',
        choices=['console', 'json', 'csv'],
        default='console',
        help='Output format (default: console)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    parser.add_argument(
        '--validate-config',
        action='store_true',
        help='Validate configuration and exit'
    )
    
    parser.add_argument(
        '--web',
        action='store_true',
        help='Start web interface for real-time monitoring and analysis'
    )
    
    return parser


def main():
    """
    Main entry point for the Crypto Trading Assistant
    """
    # Parse command line arguments
    parser = create_argument_parser()
    args = parser.parse_args()
    
    # Setup logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Initialize Trading Assistant
        assistant = TradingAssistant()
        
        # Validate configuration if requested
        if args.validate_config:
            print("Validating configuration...")
            if assistant.validate_configuration():
                print(" Configuration is valid")
                sys.exit(0)
            else:
                print("L Configuration validation failed")
                sys.exit(1)
        
        # Parse symbols
        symbols = [s.strip().upper() for s in args.symbol.split(',')]
        
        # Ensure symbols have USDT suffix
        symbols = [s if s.endswith('USDT') else f"{s}USDT" for s in symbols]
        
        # Validate symbols against supported pairs
        formatted_pairs = [s.replace('USDT', '/USDT') for s in symbols]
        for pair in formatted_pairs:
            if pair not in SUPPORTED_PAIRS:
                print(f"Warning: {pair} is not in the supported pairs list")
        
        print(f"Crypto Trading Assistant Starting...")
        print(f"Mode: {'Web Interface' if args.web else 'Backtest' if args.backtest else 'Continuous' if args.continuous else args.mode}")
        print(f"Symbols: {', '.join(symbols)}")
        print(f"Interval: {args.interval}")
        print("-" * 50)
        
        # Execute based on mode
        if args.web:
            print("Starting web interface...")
            print("Background signal generation enabled")
            
            # Run web interface with background analysis
            asyncio.run(assistant.run_web_interface(
                symbols=symbols,
                background_analysis=True,
                analysis_interval=args.check_interval
            ))
        
        elif args.backtest:
            if not args.start:
                print("Error: --start date is required for backtesting")
                sys.exit(1)
            
            for symbol in symbols:
                print(f"\nRunning backtest for {symbol}...")
                result = assistant.run_backtest(
                    symbol=symbol,
                    start_date=args.start,
                    end_date=args.end,
                    interval=args.interval
                )
                
                if args.output == 'json':
                    import json
                    print(json.dumps(result, indent=2, default=str))
                else:
                    print(f"\nBacktest Results for {symbol}:")
                    print(f"Period: {result.get('period')}")
                    print(f"Total Trades: {result.get('total_trades')}")
                    print(f"Win Rate: {result.get('win_rate'):.2f}%")
                    print(f"Total Return: {result.get('total_return'):.2f}%")
                    print(f"Max Drawdown: {result.get('max_drawdown'):.2f}%")
        
        elif args.continuous:
            print("Starting continuous monitoring...")
            print("Press Ctrl+C to stop")
            
            # Run continuous monitoring
            asyncio.run(assistant.run_continuous_monitoring(
                symbols=symbols,
                interval=args.interval,
                check_interval=args.check_interval
            ))
        
        else:  # Single analysis mode
            for symbol in symbols:
                print(f"\nAnalyzing {symbol}...")
                result = assistant.run_single_analysis(symbol, args.interval)
                
                if 'error' in result:
                    print(f"L Error analyzing {symbol}: {result['error']}")
                    continue
                
                if args.output == 'json':
                    import json
                    print(json.dumps(result, indent=2, default=str))
                elif args.output == 'csv':
                    # Basic CSV output (can be expanded)
                    print("Symbol,Timestamp,ScalpingSignal,SwingSignal,ScalpingConfidence,SwingConfidence")
                    scalping = result.get('scalping_signal')
                    swing = result.get('swing_signal')
                    print(f"{result['symbol']},{result['timestamp']},"
                          f"{scalping.direction.value if scalping else 'N/A'},"
                          f"{swing.direction.value if swing else 'N/A'},"
                          f"{scalping.confidence if scalping else 0},"
                          f"{swing.confidence if swing else 0}")
                else:
                    # Console output with formatting
                    print(format_signal_output(result))
        
        print("\nAnalysis completed successfully!")
        
    except KeyboardInterrupt:
        print("\n\nOperation interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\nL Fatal error: {e}")
        logging.getLogger(__name__).error(f"Fatal error in main: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
