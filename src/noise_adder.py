"""
Noise Adder Module

This module provides functionality to add Additive White Gaussian Noise (AWGN)
to signals with specified Signal-to-Noise Ratio (SNR).
"""

import numpy as np
from typing import Tuple


class NoiseAdder:
    """Class for adding AWGN noise to signals with specified SNR."""
    
    def __init__(self):
        """Initialize NoiseAdder."""
        pass
    
    def add_awgn_noise(self, signal: np.ndarray, snr_db: float, 
                       fs: float = 1e6) -> Tuple[np.ndarray, np.ndarray]:
        """
        Add AWGN noise to signal with specified SNR.
        
        Args:
            signal: Input signal array
            snr_db: Desired SNR in dB
            fs: Sampling frequency in Hz (default: 1 MHz)
            
        Returns:
            Tuple of (noisy_signal, noise_array)
        """
        # Calculate signal power
        signal_power = np.mean(signal**2)
        
        # Convert SNR from dB to linear scale
        snr_linear = 10**(snr_db / 10)
        
        # Calculate required noise power
        noise_power = signal_power / snr_linear
        
        # Generate noise with specified power
        noise = np.random.normal(0, np.sqrt(noise_power), len(signal))
        
        # Add noise to signal
        noisy_signal = signal + noise
        
        return noisy_signal, noise
    
    def calculate_snr(self, signal: np.ndarray, noise: np.ndarray) -> float:
        """
        Calculate actual SNR from signal and noise.
        
        Args:
            signal: Signal array
            noise: Noise array
            
        Returns:
            SNR in dB
        """
        signal_power = np.mean(signal**2)
        noise_power = np.mean(noise**2)
        
        if noise_power == 0:
            return float('inf')
        
        snr_linear = signal_power / noise_power
        snr_db = 10 * np.log10(snr_linear)
        
        return snr_db
    
    def calculate_signal_power(self, signal: np.ndarray) -> float:
        """
        Calculate signal power.
        
        Args:
            signal: Signal array
            
        Returns:
            Signal power
        """
        return np.mean(signal**2)
    
    def calculate_noise_power(self, noise: np.ndarray) -> float:
        """
        Calculate noise power.
        
        Args:
            noise: Noise array
            
        Returns:
            Noise power
        """
        return np.mean(noise**2)
    
    def add_noise_with_power(self, signal: np.ndarray, noise_power: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Add noise with specified power level.
        
        Args:
            signal: Input signal array
            noise_power: Desired noise power
            
        Returns:
            Tuple of (noisy_signal, noise_array)
        """
        # Generate noise with specified power
        noise = np.random.normal(0, np.sqrt(noise_power), len(signal))
        
        # Add noise to signal
        noisy_signal = signal + noise
        
        return noisy_signal, noise
    
    def estimate_noise_floor(self, signal: np.ndarray, method: str = 'percentile') -> float:
        """
        Estimate noise floor from signal.
        
        Args:
            signal: Signal array
            method: Method for estimation ('percentile', 'min', 'std')
            
        Returns:
            Estimated noise floor
        """
        if method == 'percentile':
            # Use 10th percentile as noise floor estimate
            return np.percentile(np.abs(signal), 10)
        elif method == 'min':
            return np.min(np.abs(signal))
        elif method == 'std':
            # Use standard deviation as noise floor estimate
            return np.std(signal)
        else:
            raise ValueError(f"Unknown method: {method}")
