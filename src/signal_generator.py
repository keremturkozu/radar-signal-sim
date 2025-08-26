"""
Signal Generator Module

This module provides functions to generate various types of radar signals:
- Continuous Wave (CW)
- Pulse
- Frequency Modulated Continuous Wave (FMCW)
"""

import numpy as np
from typing import Tuple, Optional


class SignalGenerator:
    """Class for generating various types of radar signals."""
    
    def __init__(self, fs: float = 1e6, duration: float = 0.01):
        """
        Initialize SignalGenerator.
        
        Args:
            fs: Sampling frequency in Hz (default: 1 MHz)
            duration: Signal duration in seconds (default: 10 ms)
        """
        self.fs = fs
        self.duration = duration
        self.t = np.arange(0, duration, 1/fs)
        self.n_samples = len(self.t)
    
    def generate_cw(self, frequency: float, amplitude: float = 1.0, 
                    phase: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate Continuous Wave signal.
        
        Args:
            frequency: Signal frequency in Hz
            amplitude: Signal amplitude (default: 1.0)
            phase: Initial phase in radians (default: 0.0)
            
        Returns:
            Tuple of (time_array, signal_array)
        """
        signal = amplitude * np.sin(2 * np.pi * frequency * self.t + phase)
        return self.t, signal
    
    def generate_pulse(self, frequency: float, pulse_width: float, 
                      amplitude: float = 1.0, duty_cycle: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate pulse signal.
        
        Args:
            frequency: Carrier frequency in Hz
            pulse_width: Width of each pulse in seconds
            amplitude: Signal amplitude (default: 1.0)
            duty_cycle: Duty cycle of the pulse train (default: 0.1)
            
        Returns:
            Tuple of (time_array, signal_array)
        """
        # Create pulse envelope
        pulse_period = pulse_width / duty_cycle
        pulse_envelope = np.zeros_like(self.t)
        
        for i in range(int(self.duration / pulse_period)):
            start_idx = int(i * pulse_period * self.fs)
            end_idx = int((i * pulse_period + pulse_width) * self.fs)
            if end_idx < len(pulse_envelope):
                pulse_envelope[start_idx:end_idx] = 1.0
        
        # Apply carrier frequency
        signal = amplitude * pulse_envelope * np.sin(2 * np.pi * frequency * self.t)
        return self.t, signal
    
    def generate_fmcw(self, start_freq: float, end_freq: float, 
                     amplitude: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate Frequency Modulated Continuous Wave signal.
        
        Args:
            start_freq: Starting frequency in Hz
            end_freq: Ending frequency in Hz
            amplitude: Signal amplitude (default: 1.0)
            
        Returns:
            Tuple of (time_array, signal_array)
        """
        # Linear frequency sweep
        bandwidth = end_freq - start_freq
        chirp_rate = bandwidth / self.duration
        
        # Instantaneous frequency
        freq_t = start_freq + chirp_rate * self.t
        
        # Phase integration
        phase = 2 * np.pi * (start_freq * self.t + 0.5 * chirp_rate * self.t**2)
        
        signal = amplitude * np.sin(phase)
        return self.t, signal
    
    def generate_complex_signal(self, signal_type: str, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate signal based on type string.
        
        Args:
            signal_type: Type of signal ('cw', 'pulse', 'fmcw')
            **kwargs: Additional arguments for specific signal types
            
        Returns:
            Tuple of (time_array, signal_array)
        """
        if signal_type.lower() == 'cw':
            return self.generate_cw(**kwargs)
        elif signal_type.lower() == 'pulse':
            return self.generate_pulse(**kwargs)
        elif signal_type.lower() == 'fmcw':
            return self.generate_fmcw(**kwargs)
        else:
            raise ValueError(f"Unknown signal type: {signal_type}")
    
    def get_time_array(self) -> np.ndarray:
        """Get the time array."""
        return self.t
    
    def get_frequency_array(self) -> np.ndarray:
        """Get the frequency array for FFT analysis."""
        return np.fft.fftfreq(self.n_samples, 1/self.fs)
