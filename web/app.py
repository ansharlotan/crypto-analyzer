from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import json
import logging
import threading
import time
from datetime import datetime, timedelta
from typing import Dict, List, Any
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.signal_generator import SignalGenerator
from data.fetcher import BinanceDataFetcher
from config.settings import get_api_keys
from utils.display import web_display_manager

app = Flask(__name__)
app.config['SECRET_KEY'] = 'crypto_trading_secret_key'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TradingWebApp:
    def __init__(self):
        self.signal_generator = None
        self.data_fetcher = None
        self.is_monitoring = False
        self.current_symbols = set()
        self.recent_signals = []
        self.system_status = {
            'status': 'stopped',
            'last_update': None,
            'symbols_monitored': 0,
            'signals_generated': 0
        }
        self.monitoring_thread = None
        
        try:
            api_keys = get_api_keys()
            self.data_fetcher = BinanceDataFetcher(
                api_key=api_keys.get('binance_api_key'),
                api_secret=api_keys.get('binance_api_secret')
            )
            self.signal_generator = SignalGenerator(claude_api_key=api_keys.get('anthropic_api_key'))
            logger.info("Trading components initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize trading components: {e}")
    
    def add_signal(self, signal_data):
        self.recent_signals.insert(0, signal_data)
        if len(self.recent_signals) > 50:
            self.recent_signals = self.recent_signals[:50]
        
        self.system_status['signals_generated'] += 1
        self.system_status['last_update'] = datetime.now().isoformat()
        
        socketio.emit('new_signal', signal_data)
    
    def monitor_symbols(self):
        while self.is_monitoring:
            try:
                for symbol in list(self.current_symbols):
                    if not self.is_monitoring:
                        break
                    
                    try:
                        result = self.signal_generator.generate_comprehensive_signal(symbol)
                        
                        # Process scalping signal
                        if 'scalping_signal' in result and result['scalping_signal']:
                            scalping_signal = result['scalping_signal']
                            signal_data = {
                                'symbol': result['symbol'],
                                'direction': scalping_signal.direction.value,
                                'signal_type': 'scalping',
                                'confidence': scalping_signal.confidence,
                                'timestamp': scalping_signal.timestamp.isoformat(),
                                'entry_price': scalping_signal.entry_price,
                                'take_profit': scalping_signal.targets[0] if scalping_signal.targets else None,
                                'stop_loss': scalping_signal.stop_loss,
                                'reasoning': scalping_signal.reasoning[:200] if scalping_signal.reasoning else '',
                                'timeframe_analysis': result.get('timeframe_summary', {})
                            }
                            self.add_signal(signal_data)
                        
                        # Process swing signal
                        if 'swing_signal' in result and result['swing_signal']:
                            swing_signal = result['swing_signal']
                            signal_data = {
                                'symbol': result['symbol'],
                                'direction': swing_signal.direction.value,
                                'signal_type': 'swing',
                                'confidence': swing_signal.confidence,
                                'timestamp': swing_signal.timestamp.isoformat(),
                                'entry_price': swing_signal.entry_zone['min'] if swing_signal.entry_zone else None,
                                'take_profit': swing_signal.targets[0] if swing_signal.targets else None,
                                'stop_loss': swing_signal.stop_loss,
                                'reasoning': swing_signal.reasoning[:200] if swing_signal.reasoning else '',
                                'timeframe_analysis': result.get('timeframe_summary', {})
                            }
                            self.add_signal(signal_data)
                            
                    except Exception as e:
                        logger.error(f"Error analyzing {symbol}: {e}")
                
                time.sleep(60)  # Wait 1 minute between cycles
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                time.sleep(30)

trading_app = TradingWebApp()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze_symbol():
    try:
        data = request.get_json()
        symbol = data.get('symbol', '').upper()
        
        if not symbol:
            return jsonify({'error': 'Symbol is required'}), 400
        
        if not trading_app.signal_generator:
            return jsonify({'error': 'Trading system not initialized'}), 500
        
        result = trading_app.signal_generator.generate_comprehensive_signal(symbol)
        
        signal_data_list = []
        
        # Process scalping signal
        if 'scalping_signal' in result and result['scalping_signal']:
            scalping_signal = result['scalping_signal']
            signal_data = {
                'symbol': result['symbol'],
                'direction': scalping_signal.direction.value,
                'signal_type': 'scalping',
                'confidence': scalping_signal.confidence,
                'timestamp': scalping_signal.timestamp.isoformat(),
                'entry_price': scalping_signal.entry_price,
                'take_profit': scalping_signal.targets[0] if scalping_signal.targets else None,
                'stop_loss': scalping_signal.stop_loss,
                'reasoning': scalping_signal.reasoning,
                'timeframe_analysis': result.get('timeframe_summary', {})
            }
            signal_data_list.append(signal_data)
            trading_app.add_signal(signal_data)
        
        # Process swing signal
        if 'swing_signal' in result and result['swing_signal']:
            swing_signal = result['swing_signal']
            signal_data = {
                'symbol': result['symbol'],
                'direction': swing_signal.direction.value,
                'signal_type': 'swing',
                'confidence': swing_signal.confidence,
                'timestamp': swing_signal.timestamp.isoformat(),
                'entry_price': swing_signal.entry_zone['min'] if swing_signal.entry_zone else None,
                'take_profit': swing_signal.targets[0] if swing_signal.targets else None,
                'stop_loss': swing_signal.stop_loss,
                'reasoning': swing_signal.reasoning,
                'timeframe_analysis': result.get('timeframe_summary', {})
            }
            signal_data_list.append(signal_data)
            trading_app.add_signal(signal_data)
        
        return jsonify({
            'success': True,
            'signals': signal_data_list,
            'symbol': symbol
        })
        
    except Exception as e:
        logger.error(f"Error analyzing symbol: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/signals', methods=['GET'])
def get_signals():
    limit = request.args.get('limit', 20, type=int)
    return jsonify({
        'signals': trading_app.recent_signals[:limit],
        'total': len(trading_app.recent_signals)
    })

@app.route('/api/status', methods=['GET'])
def get_status():
    trading_app.system_status['symbols_monitored'] = len(trading_app.current_symbols)
    return jsonify(trading_app.system_status)

@app.route('/api/start-monitoring', methods=['POST'])
def start_monitoring():
    try:
        data = request.get_json()
        symbols = data.get('symbols', [])
        
        if not symbols:
            return jsonify({'error': 'At least one symbol is required'}), 400
        
        trading_app.current_symbols = set(symbol.upper() for symbol in symbols)
        
        if not trading_app.is_monitoring:
            trading_app.is_monitoring = True
            trading_app.system_status['status'] = 'running'
            
            if trading_app.monitoring_thread and trading_app.monitoring_thread.is_alive():
                trading_app.monitoring_thread.join(timeout=1)
            
            trading_app.monitoring_thread = threading.Thread(
                target=trading_app.monitor_symbols,
                daemon=True
            )
            trading_app.monitoring_thread.start()
            
            logger.info(f"Started monitoring symbols: {trading_app.current_symbols}")
        
        socketio.emit('status_update', trading_app.system_status)
        
        return jsonify({
            'success': True,
            'status': 'running',
            'symbols': list(trading_app.current_symbols)
        })
        
    except Exception as e:
        logger.error(f"Error starting monitoring: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/stop-monitoring', methods=['POST'])
def stop_monitoring():
    try:
        trading_app.is_monitoring = False
        trading_app.system_status['status'] = 'stopped'
        
        socketio.emit('status_update', trading_app.system_status)
        
        logger.info("Stopped monitoring")
        
        return jsonify({
            'success': True,
            'status': 'stopped'
        })
        
    except Exception as e:
        logger.error(f"Error stopping monitoring: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/dashboard-data', methods=['GET'])
def get_dashboard_data():
    try:
        dashboard_data = web_display_manager.generate_dashboard_data()
        return jsonify(dashboard_data)
    except Exception as e:
        logger.error(f"Error getting dashboard data: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/signal-cards', methods=['GET'])
def get_signal_cards():
    try:
        limit = request.args.get('limit', 10, type=int)
        signals = trading_app.recent_signals[:limit]
        signal_cards = web_display_manager.create_signal_cards(signals)
        return jsonify({'signal_cards': signal_cards})
    except Exception as e:
        logger.error(f"Error getting signal cards: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/performance-chart', methods=['GET'])
def get_performance_chart():
    try:
        timeframe_hours = request.args.get('timeframe', 24, type=int)
        chart_data = web_display_manager.get_performance_chart_data(timeframe_hours)
        return jsonify(chart_data)
    except Exception as e:
        logger.error(f"Error getting performance chart data: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/queued-signals', methods=['GET'])
def get_queued_signals():
    try:
        limit = request.args.get('limit', 20, type=int)
        signals = web_display_manager.get_queued_signals(limit)
        return jsonify({'signals': signals, 'count': len(signals)})
    except Exception as e:
        logger.error(f"Error getting queued signals: {e}")
        return jsonify({'error': str(e)}), 500

# Enhanced WebSocket event handlers
@socketio.on('connect')
def handle_connect():
    logger.info('Client connected')
    # Send initial status
    emit('status_update', trading_app.system_status)
    # Send dashboard data
    try:
        dashboard_data = web_display_manager.generate_dashboard_data()
        emit('dashboard_update', dashboard_data)
    except Exception as e:
        logger.error(f"Error sending initial dashboard data: {e}")

@socketio.on('disconnect')
def handle_disconnect():
    logger.info('Client disconnected')

@socketio.on('request_status')
def handle_status_request():
    emit('status_update', trading_app.system_status)

@socketio.on('request_performance')
def handle_performance_request():
    try:
        timeframe_hours = request.get('timeframe', 24)
        chart_data = web_display_manager.get_performance_chart_data(timeframe_hours)
        emit('performance_update', chart_data)
    except Exception as e:
        logger.error(f"Error sending performance data: {e}")
        emit('error', {'message': str(e), 'type': 'performance_data_error'})

@socketio.on('request_dashboard')
def handle_dashboard_request():
    try:
        dashboard_data = web_display_manager.generate_dashboard_data()
        emit('dashboard_update', dashboard_data)
    except Exception as e:
        logger.error(f"Error sending dashboard data: {e}")
        emit('error', {'message': str(e), 'type': 'dashboard_error'})

def broadcast_queued_signals():
    """Broadcast any queued signals to connected clients"""
    try:
        signals = web_display_manager.get_queued_signals()
        for signal in signals:
            if signal.get('error'):
                socketio.emit('error', signal)
            else:
                socketio.emit('new_signal', signal)
    except Exception as e:
        logger.error(f"Error broadcasting queued signals: {e}")

# Start a background thread to periodically broadcast queued signals
def start_signal_broadcaster():
    def signal_broadcast_worker():
        import time
        while True:
            try:
                broadcast_queued_signals()
                time.sleep(5)  # Check for new signals every 5 seconds
            except Exception as e:
                logger.error(f"Error in signal broadcast worker: {e}")
                time.sleep(10)
    
    broadcast_thread = threading.Thread(target=signal_broadcast_worker, daemon=True)
    broadcast_thread.start()
    logger.info("Signal broadcaster started")

# Start the signal broadcaster when the app starts
start_signal_broadcaster()

if __name__ == '__main__':
    logger.info("Starting Crypto Trading Web Interface...")
    socketio.run(app, host='127.0.0.1', port=5000, debug=True)