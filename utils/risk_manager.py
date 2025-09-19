import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum


class SignalType(Enum):
    LONG = "long"
    SHORT = "short"


@dataclass
class Position:
    symbol: str
    size: float
    entry_price: float
    current_price: float
    position_type: SignalType
    timestamp: datetime
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None


@dataclass
class RiskMetrics:
    daily_pnl: float = 0.0
    daily_trades: int = 0
    consecutive_losses: int = 0
    total_exposure: float = 0.0
    portfolio_heat: float = 0.0


class RiskManager:
    def __init__(self, 
                 max_position_size: float = 0.25,  # 25% of account
                 max_daily_loss: float = 0.05,     # 5% of account
                 max_consecutive_losses: int = 3,
                 max_portfolio_heat: float = 0.10,  # 10% of account
                 emergency_stop_enabled: bool = True):
        
        self.max_position_size = max_position_size
        self.max_daily_loss = max_daily_loss
        self.max_consecutive_losses = max_consecutive_losses
        self.max_portfolio_heat = max_portfolio_heat
        self.emergency_stop_enabled = emergency_stop_enabled
        
        self.risk_metrics = RiskMetrics()
        self.daily_trades: List[Dict] = []
        self.positions: List[Position] = []
        self.emergency_stop_triggered = False
        self.last_reset_date = datetime.now().date()
        
        self.logger = logging.getLogger(__name__)
    
    def calculate_position_size(self, 
                              signal: Dict, 
                              account_balance: float, 
                              risk_pct: float = 0.01,
                              method: str = "fixed_percentage") -> float:
        """
        Calculate position size based on risk management rules.
        
        Args:
            signal: Trading signal with entry, stop_loss, etc.
            account_balance: Current account balance
            risk_pct: Risk percentage (default 1%)
            method: Sizing method ("fixed_percentage", "atr_based", "volatility_adjusted")
        
        Returns:
            Position size in base currency
        """
        if self.emergency_stop_triggered:
            self.logger.warning("Emergency stop triggered - no new positions allowed")
            return 0.0
        
        entry_price = signal.get('entry_price', 0)
        stop_loss = signal.get('stop_loss', 0)
        atr = signal.get('atr', 0)
        volatility = signal.get('volatility', 0.02)  # Default 2% volatility
        
        if entry_price <= 0 or stop_loss <= 0:
            self.logger.error("Invalid entry price or stop loss")
            return 0.0
        
        # Calculate base position size
        if method == "fixed_percentage":
            risk_amount = account_balance * risk_pct
            price_diff = abs(entry_price - stop_loss)
            if price_diff == 0:
                return 0.0
            base_size = risk_amount / price_diff
            
        elif method == "atr_based" and atr > 0:
            # Use ATR for dynamic risk calculation
            atr_multiplier = 2.0  # 2x ATR for stop loss
            risk_amount = account_balance * risk_pct
            atr_risk = atr * atr_multiplier
            base_size = risk_amount / atr_risk
            
        elif method == "volatility_adjusted":
            # Adjust position size based on volatility
            risk_amount = account_balance * risk_pct
            volatility_factor = min(volatility, 0.10)  # Cap at 10%
            adjusted_risk = risk_amount / (1 + volatility_factor * 10)
            price_diff = abs(entry_price - stop_loss)
            if price_diff == 0:
                return 0.0
            base_size = adjusted_risk / price_diff
            
        else:
            self.logger.error(f"Unknown sizing method: {method}")
            return 0.0
        
        # Apply maximum position size limit
        max_size = account_balance * self.max_position_size
        position_value = base_size * entry_price
        
        if position_value > max_size:
            base_size = max_size / entry_price
            self.logger.info(f"Position size capped at {self.max_position_size*100}% of account")
        
        # Check portfolio heat
        projected_heat = self.calculate_projected_heat(base_size * entry_price)
        if projected_heat > self.max_portfolio_heat:
            # Reduce position size to stay within heat limits
            allowed_exposure = account_balance * self.max_portfolio_heat - self.risk_metrics.total_exposure
            if allowed_exposure > 0:
                base_size = allowed_exposure / entry_price
                self.logger.info(f"Position size reduced to maintain portfolio heat under {self.max_portfolio_heat*100}%")
            else:
                self.logger.warning("No additional exposure allowed - portfolio heat at maximum")
                return 0.0
        
        return max(0.0, base_size)
    
    def calculate_stop_loss(self, 
                          entry_price: float, 
                          signal_type: Union[SignalType, str], 
                          atr: float,
                          method: str = "atr_based",
                          custom_distance: Optional[float] = None) -> float:
        """
        Calculate stop loss price based on entry price, signal type, and ATR.
        
        Args:
            entry_price: Entry price for the position
            signal_type: "long" or "short" signal
            atr: Average True Range value
            method: Stop loss calculation method
            custom_distance: Custom stop distance (percentage)
        
        Returns:
            Stop loss price
        """
        if isinstance(signal_type, str):
            signal_type = SignalType(signal_type.lower())
        
        if method == "atr_based" and atr > 0:
            # Use 2x ATR as default stop distance
            atr_multiplier = 2.0
            stop_distance = atr * atr_multiplier
            
        elif method == "percentage" and custom_distance:
            # Use percentage-based stop
            stop_distance = entry_price * custom_distance
            
        elif method == "fixed_amount" and custom_distance:
            # Use fixed amount stop
            stop_distance = custom_distance
            
        else:
            # Default to 2% stop
            stop_distance = entry_price * 0.02
            self.logger.warning(f"Using default 2% stop loss for method: {method}")
        
        if signal_type == SignalType.LONG:
            stop_loss = entry_price - stop_distance
        else:  # SHORT
            stop_loss = entry_price + stop_distance
        
        return max(0.0, stop_loss)
    
    def validate_risk_reward(self, 
                           entry_price: float, 
                           target_price: float, 
                           stop_loss: float, 
                           min_ratio: float = 1.5) -> Tuple[bool, float]:
        """
        Validate risk-reward ratio meets minimum requirements.
        
        Args:
            entry_price: Entry price
            target_price: Target/take profit price
            stop_loss: Stop loss price
            min_ratio: Minimum risk-reward ratio
        
        Returns:
            Tuple of (is_valid, actual_ratio)
        """
        if entry_price <= 0 or target_price <= 0 or stop_loss <= 0:
            return False, 0.0
        
        risk = abs(entry_price - stop_loss)
        reward = abs(target_price - entry_price)
        
        if risk == 0:
            return False, 0.0
        
        ratio = reward / risk
        is_valid = ratio >= min_ratio
        
        if not is_valid:
            self.logger.warning(f"Risk-reward ratio {ratio:.2f} below minimum {min_ratio}")
        
        return bool(is_valid), float(ratio)
    
    def portfolio_heat_check(self, 
                           positions: Optional[List[Position]] = None, 
                           max_heat: float = 0.10) -> Dict[str, Union[float, bool, List]]:
        """
        Check overall portfolio heat (total risk exposure).
        
        Args:
            positions: List of current positions (uses internal if None)
            max_heat: Maximum allowed portfolio heat percentage
        
        Returns:
            Dictionary with heat metrics and status
        """
        if positions is None:
            positions = self.positions
        
        total_exposure = 0.0
        position_risks = []
        
        for position in positions:
            if position.stop_loss:
                risk_per_share = abs(position.entry_price - position.stop_loss)
                total_risk = risk_per_share * abs(position.size)
                total_exposure += total_risk
                
                position_risks.append({
                    'symbol': position.symbol,
                    'risk_amount': total_risk,
                    'risk_per_share': risk_per_share
                })
        
        # Update internal metrics
        self.risk_metrics.total_exposure = total_exposure
        
        # Calculate heat as percentage of account (assuming positions have account_balance context)
        # For now, we'll return absolute values and let caller calculate percentage
        
        heat_status = {
            'total_exposure': total_exposure,
            'position_count': len(positions),
            'individual_risks': position_risks,
            'heat_percentage': None,  # Caller needs to provide account balance
            'within_limits': None,    # Will be set when account balance is known
            'max_allowed_heat': max_heat
        }
        
        return heat_status
    
    def check_daily_limits(self, account_balance: float) -> Dict[str, Union[bool, float, int]]:
        """
        Check if daily loss limits and trade limits are exceeded.
        
        Args:
            account_balance: Current account balance
            
        Returns:
            Dictionary with daily limit status
        """
        self._reset_daily_metrics_if_needed()
        
        daily_loss_limit = account_balance * self.max_daily_loss
        daily_loss_exceeded = self.risk_metrics.daily_pnl < -daily_loss_limit
        
        return {
            'daily_pnl': self.risk_metrics.daily_pnl,
            'daily_loss_limit': daily_loss_limit,
            'daily_loss_exceeded': daily_loss_exceeded,
            'daily_trades': self.risk_metrics.daily_trades,
            'consecutive_losses': self.risk_metrics.consecutive_losses,
            'max_consecutive_losses': self.max_consecutive_losses,
            'consecutive_limit_exceeded': self.risk_metrics.consecutive_losses >= self.max_consecutive_losses
        }
    
    def update_trade_result(self, pnl: float, is_win: bool) -> None:
        """
        Update risk metrics with trade result.
        
        Args:
            pnl: Profit/loss amount
            is_win: Whether trade was profitable
        """
        self._reset_daily_metrics_if_needed()
        
        self.risk_metrics.daily_pnl += pnl
        self.risk_metrics.daily_trades += 1
        
        if is_win:
            self.risk_metrics.consecutive_losses = 0
        else:
            self.risk_metrics.consecutive_losses += 1
        
        # Record trade
        self.daily_trades.append({
            'timestamp': datetime.now(),
            'pnl': pnl,
            'is_win': is_win
        })
        
        # Check for circuit breaker conditions
        self._check_circuit_breaker()
    
    def trigger_emergency_stop(self, reason: str = "Manual trigger") -> None:
        """
        Trigger emergency stop to halt all trading.
        
        Args:
            reason: Reason for emergency stop
        """
        self.emergency_stop_triggered = True
        self.logger.critical(f"EMERGENCY STOP TRIGGERED: {reason}")
    
    def reset_emergency_stop(self) -> None:
        """Reset emergency stop to resume trading."""
        self.emergency_stop_triggered = False
        self.logger.info("Emergency stop reset - trading resumed")
    
    def get_risk_summary(self, account_balance: float) -> Dict:
        """
        Get comprehensive risk summary.
        
        Args:
            account_balance: Current account balance
            
        Returns:
            Complete risk status dictionary
        """
        daily_limits = self.check_daily_limits(account_balance)
        portfolio_heat = self.portfolio_heat_check()
        
        # Calculate portfolio heat percentage
        if portfolio_heat['total_exposure'] > 0:
            heat_pct = portfolio_heat['total_exposure'] / account_balance
            portfolio_heat['heat_percentage'] = heat_pct
            portfolio_heat['within_limits'] = heat_pct <= self.max_portfolio_heat
        else:
            portfolio_heat['heat_percentage'] = 0.0
            portfolio_heat['within_limits'] = True
        
        return {
            'emergency_stop_active': self.emergency_stop_triggered,
            'daily_limits': daily_limits,
            'portfolio_heat': portfolio_heat,
            'trading_allowed': self._is_trading_allowed(),
            'risk_metrics': {
                'daily_pnl': self.risk_metrics.daily_pnl,
                'daily_trades': self.risk_metrics.daily_trades,
                'consecutive_losses': self.risk_metrics.consecutive_losses,
                'total_exposure': self.risk_metrics.total_exposure,
                'portfolio_heat_pct': portfolio_heat['heat_percentage']
            }
        }
    
    def calculate_projected_heat(self, additional_exposure: float) -> float:
        """
        Calculate projected portfolio heat with additional position.
        
        Args:
            additional_exposure: Additional risk exposure to add
            
        Returns:
            Projected total exposure
        """
        return self.risk_metrics.total_exposure + additional_exposure
    
    def _reset_daily_metrics_if_needed(self) -> None:
        """Reset daily metrics if new day."""
        current_date = datetime.now().date()
        if current_date != self.last_reset_date:
            self.risk_metrics.daily_pnl = 0.0
            self.risk_metrics.daily_trades = 0
            self.daily_trades = []
            self.last_reset_date = current_date
            self.logger.info("Daily risk metrics reset for new trading day")
    
    def _check_circuit_breaker(self) -> None:
        """Check and trigger circuit breaker if conditions are met."""
        if not self.emergency_stop_enabled:
            return
        
        # Trigger on consecutive losses
        if self.risk_metrics.consecutive_losses >= self.max_consecutive_losses:
            self.trigger_emergency_stop(f"Circuit breaker: {self.max_consecutive_losses} consecutive losses")
    
    def _is_trading_allowed(self) -> bool:
        """Check if trading is currently allowed."""
        if self.emergency_stop_triggered:
            return False
        
        # Check consecutive losses (even if emergency stop not enabled)
        if self.risk_metrics.consecutive_losses >= self.max_consecutive_losses:
            return False
        
        return True