class CryptoTradingApp {
    constructor() {
        this.socket = io();
        this.chart = null;
        this.signals = [];
        this.isMonitoring = false;
        
        this.initializeEventListeners();
        this.initializeWebSocket();
        this.initializeChart();
        this.loadSignalHistory();
        this.startAutoRefresh();
    }

    initializeEventListeners() {
        // Analyze button
        document.getElementById('analyze-btn').addEventListener('click', () => {
            this.analyzeSymbol();
        });

        // Symbol input enter key
        document.getElementById('symbol-input').addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                this.analyzeSymbol();
            }
        });

        // Monitoring controls
        document.getElementById('start-monitoring').addEventListener('click', () => {
            this.startMonitoring();
        });

        document.getElementById('stop-monitoring').addEventListener('click', () => {
            this.stopMonitoring();
        });

        // Monitor symbols input enter key
        document.getElementById('monitor-symbols').addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                this.startMonitoring();
            }
        });

        // Refresh history
        document.getElementById('refresh-history').addEventListener('click', () => {
            this.loadSignalHistory();
        });

        // Modal close
        document.getElementById('modal-close').addEventListener('click', () => {
            this.closeModal();
        });

        // Close modal on background click
        document.getElementById('signal-modal').addEventListener('click', (e) => {
            if (e.target.id === 'signal-modal') {
                this.closeModal();
            }
        });
    }

    initializeWebSocket() {
        this.socket.on('connect', () => {
            console.log('Connected to server');
            this.updateConnectionStatus(true);
        });

        this.socket.on('disconnect', () => {
            console.log('Disconnected from server');
            this.updateConnectionStatus(false);
        });

        this.socket.on('new_signal', (data) => {
            console.log('New signal received:', data);
            this.addSignalToDisplay(data);
            this.showNotification(`New ${data.direction} signal for ${data.symbol}`, 'success');
            this.updateChart();
        });

        this.socket.on('status_update', (data) => {
            console.log('Status update:', data);
            this.updateSystemStatus(data);
        });

        this.socket.on('error', (data) => {
            console.error('Server error:', data);
            this.showNotification(data.message || 'Server error occurred', 'error');
        });
    }

    initializeChart() {
        const ctx = document.getElementById('signalChart').getContext('2d');
        this.chart = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: ['BUY', 'SELL', 'HOLD'],
                datasets: [{
                    data: [0, 0, 0],
                    backgroundColor: [
                        '#10B981', // Green for BUY
                        '#EF4444', // Red for SELL
                        '#F59E0B'  // Yellow for HOLD
                    ],
                    borderColor: '#1F2937',
                    borderWidth: 2
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: {
                            color: '#E5E7EB',
                            padding: 20
                        }
                    }
                }
            }
        });
    }

    async analyzeSymbol() {
        const symbolInput = document.getElementById('symbol-input');
        const symbol = symbolInput.value.trim().toUpperCase();
        
        if (!symbol) {
            this.showNotification('Please enter a symbol', 'warning');
            return;
        }

        this.showLoading(true);
        
        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ symbol: symbol })
            });

            const data = await response.json();

            if (data.success) {
                this.showNotification(`Analysis complete for ${symbol}`, 'success');
                data.signals.forEach(signal => {
                    this.addSignalToDisplay(signal);
                });
                this.loadSignalHistory();
                this.updateChart();
                symbolInput.value = '';
            } else {
                this.showNotification(data.error || 'Analysis failed', 'error');
            }
        } catch (error) {
            console.error('Error analyzing symbol:', error);
            this.showNotification('Network error occurred', 'error');
        } finally {
            this.showLoading(false);
        }
    }

    async startMonitoring() {
        const symbolsInput = document.getElementById('monitor-symbols');
        const symbolsText = symbolsInput.value.trim();
        
        if (!symbolsText) {
            this.showNotification('Please enter symbols to monitor', 'warning');
            return;
        }

        const symbols = symbolsText.split(',').map(s => s.trim().toUpperCase()).filter(s => s);
        
        if (symbols.length === 0) {
            this.showNotification('Please enter valid symbols', 'warning');
            return;
        }

        this.showLoading(true);

        try {
            const response = await fetch('/api/start-monitoring', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ symbols: symbols })
            });

            const data = await response.json();

            if (data.success) {
                this.isMonitoring = true;
                this.updateMonitoringControls();
                this.showNotification(`Started monitoring: ${symbols.join(', ')}`, 'success');
                symbolsInput.value = '';
            } else {
                this.showNotification(data.error || 'Failed to start monitoring', 'error');
            }
        } catch (error) {
            console.error('Error starting monitoring:', error);
            this.showNotification('Network error occurred', 'error');
        } finally {
            this.showLoading(false);
        }
    }

    async stopMonitoring() {
        this.showLoading(true);

        try {
            const response = await fetch('/api/stop-monitoring', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                }
            });

            const data = await response.json();

            if (data.success) {
                this.isMonitoring = false;
                this.updateMonitoringControls();
                this.showNotification('Stopped monitoring', 'info');
            } else {
                this.showNotification(data.error || 'Failed to stop monitoring', 'error');
            }
        } catch (error) {
            console.error('Error stopping monitoring:', error);
            this.showNotification('Network error occurred', 'error');
        } finally {
            this.showLoading(false);
        }
    }

    async loadSignalHistory() {
        try {
            const response = await fetch('/api/signals?limit=50');
            const data = await response.json();
            
            this.signals = data.signals || [];
            this.updateSignalHistory();
            this.updateChart();
        } catch (error) {
            console.error('Error loading signal history:', error);
        }
    }

    async getSystemStatus() {
        try {
            const response = await fetch('/api/status');
            const data = await response.json();
            this.updateSystemStatus(data);
        } catch (error) {
            console.error('Error getting system status:', error);
        }
    }

    addSignalToDisplay(signal) {
        const container = document.getElementById('signals-container');
        const noSignals = document.getElementById('no-signals');
        
        if (noSignals) {
            noSignals.style.display = 'none';
        }

        const signalCard = this.createSignalCard(signal);
        container.insertBefore(signalCard, container.firstChild);

        // Keep only recent signals displayed (max 10)
        const cards = container.getElementsByClassName('signal-card');
        if (cards.length > 10) {
            container.removeChild(cards[cards.length - 1]);
        }

        // Add to signals array
        this.signals.unshift(signal);
        this.updateSignalHistory();
    }

    createSignalCard(signal) {
        const card = document.createElement('div');
        card.className = `signal-card ${signal.direction.toLowerCase()}`;
        
        const confidence = Math.round(signal.confidence * 100);
        const timestamp = new Date(signal.timestamp).toLocaleTimeString();
        
        card.innerHTML = `
            <div class="signal-header">
                <div class="signal-symbol">${signal.symbol}</div>
                <div class="signal-direction ${signal.direction.toLowerCase()}">${signal.direction}</div>
            </div>
            <div class="signal-details">
                <div class="signal-meta">
                    <span class="signal-type">${signal.signal_type}</span>
                    <span class="signal-confidence">${confidence}%</span>
                    <span class="signal-time">${timestamp}</span>
                </div>
                <div class="signal-prices">
                    ${signal.entry_price ? `<div>Entry: $${signal.entry_price}</div>` : ''}
                    ${signal.take_profit ? `<div>TP: $${signal.take_profit}</div>` : ''}
                    ${signal.stop_loss ? `<div>SL: $${signal.stop_loss}</div>` : ''}
                </div>
            </div>
            <div class="signal-reasoning">${signal.reasoning}</div>
        `;

        card.addEventListener('click', () => {
            this.showSignalDetails(signal);
        });

        return card;
    }

    updateSignalHistory() {
        const tbody = document.getElementById('signals-table-body');
        tbody.innerHTML = '';

        this.signals.slice(0, 20).forEach(signal => {
            const row = document.createElement('tr');
            row.className = `signal-row ${signal.direction.toLowerCase()}`;
            
            const timestamp = new Date(signal.timestamp).toLocaleString();
            const confidence = Math.round(signal.confidence * 100);
            
            row.innerHTML = `
                <td>${timestamp}</td>
                <td><strong>${signal.symbol}</strong></td>
                <td class="direction ${signal.direction.toLowerCase()}">${signal.direction}</td>
                <td>${signal.signal_type}</td>
                <td>${confidence}%</td>
                <td>${signal.entry_price ? '$' + signal.entry_price : '-'}</td>
                <td>${signal.take_profit ? '$' + signal.take_profit : '-'}</td>
                <td>${signal.stop_loss ? '$' + signal.stop_loss : '-'}</td>
                <td class="reasoning">${signal.reasoning ? signal.reasoning.substring(0, 50) + '...' : '-'}</td>
            `;

            row.addEventListener('click', () => {
                this.showSignalDetails(signal);
            });

            tbody.appendChild(row);
        });
    }

    updateChart() {
        const signalCounts = {
            'BUY': 0,
            'SELL': 0,
            'HOLD': 0
        };

        this.signals.forEach(signal => {
            if (signalCounts.hasOwnProperty(signal.direction)) {
                signalCounts[signal.direction]++;
            }
        });

        this.chart.data.datasets[0].data = [
            signalCounts.BUY,
            signalCounts.SELL,
            signalCounts.HOLD
        ];
        this.chart.update();
    }

    updateSystemStatus(status) {
        document.getElementById('symbols-count').textContent = status.symbols_monitored || 0;
        document.getElementById('signals-count').textContent = status.signals_generated || 0;
        document.getElementById('system-status').textContent = status.status || 'Unknown';
        
        const lastUpdate = status.last_update 
            ? new Date(status.last_update).toLocaleString()
            : 'Never';
        document.getElementById('last-update').textContent = lastUpdate;

        // Update status indicator
        const statusDot = document.getElementById('status-dot');
        const statusText = document.getElementById('status-text');
        
        if (status.status === 'running') {
            statusDot.className = 'status-dot running';
            statusText.textContent = 'Running';
            this.isMonitoring = true;
        } else {
            statusDot.className = 'status-dot stopped';
            statusText.textContent = 'Stopped';
            this.isMonitoring = false;
        }
        
        this.updateMonitoringControls();
    }

    updateMonitoringControls() {
        const startBtn = document.getElementById('start-monitoring');
        const stopBtn = document.getElementById('stop-monitoring');
        
        if (this.isMonitoring) {
            startBtn.disabled = true;
            stopBtn.disabled = false;
        } else {
            startBtn.disabled = false;
            stopBtn.disabled = true;
        }
    }

    updateConnectionStatus(connected) {
        const statusIndicator = document.getElementById('status-indicator');
        if (connected) {
            statusIndicator.classList.add('connected');
        } else {
            statusIndicator.classList.remove('connected');
        }
    }

    showSignalDetails(signal) {
        const modal = document.getElementById('signal-modal');
        const modalBody = document.getElementById('modal-body');
        
        const timestamp = new Date(signal.timestamp).toLocaleString();
        const confidence = Math.round(signal.confidence * 100);
        
        modalBody.innerHTML = `
            <div class="signal-detail-grid">
                <div class="detail-item">
                    <label>Symbol:</label>
                    <value><strong>${signal.symbol}</strong></value>
                </div>
                <div class="detail-item">
                    <label>Direction:</label>
                    <value class="direction ${signal.direction.toLowerCase()}">${signal.direction}</value>
                </div>
                <div class="detail-item">
                    <label>Type:</label>
                    <value>${signal.signal_type}</value>
                </div>
                <div class="detail-item">
                    <label>Confidence:</label>
                    <value>${confidence}%</value>
                </div>
                <div class="detail-item">
                    <label>Timestamp:</label>
                    <value>${timestamp}</value>
                </div>
                ${signal.entry_price ? `
                <div class="detail-item">
                    <label>Entry Price:</label>
                    <value>$${signal.entry_price}</value>
                </div>` : ''}
                ${signal.take_profit ? `
                <div class="detail-item">
                    <label>Take Profit:</label>
                    <value>$${signal.take_profit}</value>
                </div>` : ''}
                ${signal.stop_loss ? `
                <div class="detail-item">
                    <label>Stop Loss:</label>
                    <value>$${signal.stop_loss}</value>
                </div>` : ''}
                <div class="detail-item full-width">
                    <label>Reasoning:</label>
                    <value>${signal.reasoning || 'No reasoning provided'}</value>
                </div>
                ${signal.timeframe_analysis ? `
                <div class="detail-item full-width">
                    <label>Timeframe Analysis:</label>
                    <value><pre>${JSON.stringify(signal.timeframe_analysis, null, 2)}</pre></value>
                </div>` : ''}
            </div>
        `;
        
        modal.style.display = 'block';
    }

    closeModal() {
        document.getElementById('signal-modal').style.display = 'none';
    }

    showLoading(show) {
        const overlay = document.getElementById('loading-overlay');
        overlay.style.display = show ? 'flex' : 'none';
    }

    showNotification(message, type = 'info') {
        const container = document.getElementById('toast-container');
        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        
        const icon = {
            'success': '✅',
            'error': '❌',
            'warning': '⚠️',
            'info': 'ℹ️'
        }[type] || 'ℹ️';
        
        toast.innerHTML = `
            <div class="toast-content">
                <span class="toast-icon">${icon}</span>
                <span class="toast-message">${message}</span>
            </div>
        `;
        
        container.appendChild(toast);
        
        // Auto remove after 5 seconds
        setTimeout(() => {
            if (toast.parentNode) {
                toast.parentNode.removeChild(toast);
            }
        }, 5000);
        
        // Remove on click
        toast.addEventListener('click', () => {
            if (toast.parentNode) {
                toast.parentNode.removeChild(toast);
            }
        });
    }

    startAutoRefresh() {
        // Refresh system status every 30 seconds
        setInterval(() => {
            this.getSystemStatus();
        }, 30000);

        // Refresh signal history every 5 minutes
        setInterval(() => {
            if (!this.isMonitoring) {
                this.loadSignalHistory();
            }
        }, 300000);
    }
}

// Initialize the app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new CryptoTradingApp();
});