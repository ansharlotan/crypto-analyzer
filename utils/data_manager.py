"""
Data Manager for storing and managing analysis results
"""

import logging
from datetime import datetime
from typing import Dict, Any, List
import json
from pathlib import Path


class DataManager:
    """
    Manages storage and retrieval of analysis results and historical data
    """
    
    def __init__(self, storage_dir: str = "data/storage"):
        """
        Initialize DataManager with storage directory
        
        Args:
            storage_dir: Directory to store analysis results
        """
        self.logger = logging.getLogger(__name__)
        self.storage_dir = Path(storage_dir)
        
        # Create storage directory if it doesn't exist
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"DataManager initialized with storage dir: {self.storage_dir}")
    
    def store_analysis_result(self, symbol: str, result: Dict[str, Any]) -> bool:
        """
        Store analysis result for a symbol
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            result: Analysis result dictionary
            
        Returns:
            bool: True if stored successfully, False otherwise
        """
        try:
            # Create filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{symbol}_{timestamp}.json"
            filepath = self.storage_dir / filename
            
            # Add metadata to result
            result_with_metadata = {
                **result,
                'stored_at': datetime.now().isoformat(),
                'storage_version': '1.0'
            }
            
            # Write to file
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(result_with_metadata, f, indent=2, default=str)
            
            self.logger.debug(f"Analysis result stored for {symbol}: {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to store analysis result for {symbol}: {e}")
            return False
    
    def get_recent_results(self, symbol: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get recent analysis results for a symbol
        
        Args:
            symbol: Trading symbol
            limit: Maximum number of results to return
            
        Returns:
            List of recent analysis results
        """
        try:
            results = []
            pattern = f"{symbol}_*.json"
            
            # Find all files for the symbol
            files = list(self.storage_dir.glob(pattern))
            
            # Sort by modification time (newest first)
            files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            # Load the most recent files
            for filepath in files[:limit]:
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        result = json.load(f)
                        results.append(result)
                except Exception as e:
                    self.logger.warning(f"Failed to load result from {filepath}: {e}")
                    continue
            
            return results
            
        except Exception as e:
            self.logger.error(f"Failed to get recent results for {symbol}: {e}")
            return []
    
    def cleanup_old_results(self, days_to_keep: int = 30) -> int:
        """
        Clean up old analysis results
        
        Args:
            days_to_keep: Number of days to keep results for
            
        Returns:
            Number of files deleted
        """
        try:
            deleted_count = 0
            cutoff_time = datetime.now().timestamp() - (days_to_keep * 24 * 3600)
            
            for filepath in self.storage_dir.glob("*.json"):
                if filepath.stat().st_mtime < cutoff_time:
                    try:
                        filepath.unlink()
                        deleted_count += 1
                        self.logger.debug(f"Deleted old result file: {filepath}")
                    except Exception as e:
                        self.logger.warning(f"Failed to delete {filepath}: {e}")
            
            if deleted_count > 0:
                self.logger.info(f"Cleaned up {deleted_count} old analysis result files")
            
            return deleted_count
            
        except Exception as e:
            self.logger.error(f"Failed to cleanup old results: {e}")
            return 0