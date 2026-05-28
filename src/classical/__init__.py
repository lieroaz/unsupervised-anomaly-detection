"""
Classical models package initialization.
"""

from .isolation_forest import IsolationForestDetector
from .ocsvm import OneClassSVMDetector
from .lof import LOFDetector

__all__ = [
    'IsolationForestDetector',
    'OneClassSVMDetector',
    'LOFDetector'
]
