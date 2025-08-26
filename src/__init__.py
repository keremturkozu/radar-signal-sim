"""
Radar Signal Simulation & Analysis Package

This package provides tools for generating synthetic radar signals,
adding noise, and performing frequency domain analysis.
"""

__version__ = "1.0.0"
__author__ = "Radar Signal Simulation Project"

from .signal_generator import SignalGenerator
from .noise_adder import NoiseAdder
from .signal_processor import SignalProcessor
from .visualizer import Visualizer

__all__ = [
    'SignalGenerator',
    'NoiseAdder', 
    'SignalProcessor',
    'Visualizer'
]
