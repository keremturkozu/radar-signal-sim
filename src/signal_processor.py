"""
Signal Processor Module

This module provides signal processing functionality including:
- FFT analysis
- Windowing functions
- Peak detection
- Spectrum analysis
"""

import numpy as np
from typing import Tuple, List, Optional
from scipy import signal


class SignalProcessor:
    """Class for signal processing operations."""
    
    def __init__(self, fs: float = 1e6):
        """
        Initialize SignalProcessor.
        
        Args:
            fs: Sampling frequency in Hz (default: 1 MHz)
        """
        self.fs = fs
    
    def apply_window(self, signal: np.ndarray, window_type: str = 'hann') -> np.ndarray:
        """
        Apply window function to signal.
        
        Args:
            signal: Input signal array
            window_type: Type of window ('hann', 'hamming', 'blackman', 'rectangular')
            
        Returns:
            Windowed signal
        """
        if window_type.lower() == 'hann':
            window = np.hanning(len(signal))
        elif window_type.lower() == 'hamming':
            window = np.hamming(len(signal))
        elif window_type.lower() == 'blackman':
            window = np.blackman(len(signal))
        elif window_type.lower() == 'rectangular':
            window = np.ones(len(signal))
        else:
            raise ValueError(f"Unknown window type: {window_type}")
        
        return signal * window
    
    def compute_fft(self, signal: np.ndarray, n_fft: Optional[int] = None, 
                    window_type: str = 'hann') -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute FFT of signal with optional windowing.
        
        Args:
            signal: Input signal array
            n_fft: FFT size (default: next power of 2)
            window_type: Type of window to apply
            
        Returns:
            Tuple of (frequency_array, magnitude_spectrum)
        """
        # Apply window
        windowed_signal = self.apply_window(signal, window_type)
        
        # Determine FFT size
        if n_fft is None:
            n_fft = 2**int(np.ceil(np.log2(len(signal))))
        
        # Compute FFT
        fft_result = np.fft.fft(windowed_signal, n_fft)
        
        # Get frequency array
        freq = np.fft.fftfreq(n_fft, 1/self.fs)
        
        # Get magnitude spectrum (single-sided)
        magnitude = np.abs(fft_result)
        
        return freq, magnitude
    
    def compute_power_spectrum(self, signal: np.ndarray, n_fft: Optional[int] = None,
                              window_type: str = 'hann', normalize: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute power spectrum of signal.
        
        Args:
            signal: Input signal array
            n_fft: FFT size (default: next power of 2)
            window_type: Type of window to apply
            normalize: Whether to normalize the spectrum
            
        Returns:
            Tuple of (frequency_array, power_spectrum_dB)
        """
        freq, magnitude = self.compute_fft(signal, n_fft, window_type)
        
        # Convert to power spectrum
        power_spectrum = magnitude**2
        
        # Normalize if requested
        if normalize:
            power_spectrum = power_spectrum / np.max(power_spectrum)
        
        # Convert to dB
        power_spectrum_db = 10 * np.log10(power_spectrum + 1e-12)  # Add small value to avoid log(0)
        
        return freq, power_spectrum_db
    
    def detect_peaks(self, spectrum: np.ndarray, freq: np.ndarray, 
                    threshold: float = -40, min_distance: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect peaks in spectrum above threshold.
        
        Args:
            spectrum: Power spectrum in dB
            freq: Frequency array
            threshold: Peak detection threshold in dB
            min_distance: Minimum distance between peaks in samples
            
        Returns:
            Tuple of (peak_frequencies, peak_magnitudes)
        """
        # Find peaks above threshold
        peaks, _ = signal.find_peaks(spectrum, height=threshold, distance=min_distance)
        
        peak_freqs = freq[peaks]
        peak_mags = spectrum[peaks]
        
        return peak_freqs, peak_mags
    
    def compute_snr_from_spectrum(self, spectrum: np.ndarray, freq: np.ndarray,
                                 signal_bandwidth: float = 1000) -> float:
        """
        Compute SNR from power spectrum.
        
        Args:
            spectrum: Power spectrum in dB
            freq: Frequency array
            signal_bandwidth: Bandwidth around peak to consider as signal
            
        Returns:
            SNR in dB
        """
        # Find the peak (assumed to be the signal)
        peak_idx = np.argmax(spectrum)
        peak_freq = freq[peak_idx]
        
        # Define signal region
        signal_mask = np.abs(freq - peak_freq) <= signal_bandwidth / 2
        
        # Calculate signal power (average in signal region)
        signal_power = np.mean(10**(spectrum[signal_mask] / 10))
        
        # Calculate noise power (average outside signal region)
        noise_mask = ~signal_mask
        if np.any(noise_mask):
            noise_power = np.mean(10**(spectrum[noise_mask] / 10))
        else:
            noise_power = 1e-12
        
        # Calculate SNR
        snr_linear = signal_power / noise_power
        snr_db = 10 * np.log10(snr_linear)
        
        return snr_db
    
    def compute_spectrogram(self, signal: np.ndarray, window_size: int = 256,
                           overlap: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute spectrogram of signal.
        
        Args:
            signal: Input signal array
            window_size: Size of analysis window
            overlap: Overlap between windows (0.0 to 1.0)
            
        Returns:
            Tuple of (frequencies, times, spectrogram)
        """
        # Calculate hop size
        hop_size = int(window_size * (1 - overlap))
        
        # Compute spectrogram
        frequencies, times, spectrogram = signal.spectrogram(
            signal, fs=self.fs, nperseg=window_size, noverlap=window_size-hop_size
        )
        
        # Convert to dB
        spectrogram_db = 10 * np.log10(spectrogram + 1e-12)
        
        return frequencies, times, spectrogram_db
    
    def filter_signal(self, signal: np.ndarray, low_freq: float, high_freq: float,
                     filter_type: str = 'bandpass') -> np.ndarray:
        """
        Apply bandpass filter to signal.
        
        Args:
            signal: Input signal array
            low_freq: Low frequency cutoff in Hz
            high_freq: High frequency cutoff in Hz
            filter_type: Type of filter ('bandpass', 'lowpass', 'highpass')
            
        Returns:
            Filtered signal
        """
        # Design filter
        if filter_type == 'bandpass':
            b, a = signal.butter(4, [low_freq, high_freq], btype='bandpass', fs=self.fs)
        elif filter_type == 'lowpass':
            b, a = signal.butter(4, high_freq, btype='lowpass', fs=self.fs)
        elif filter_type == 'highpass':
            b, a = signal.butter(4, low_freq, btype='highpass', fs=self.fs)
        else:
            raise ValueError(f"Unknown filter type: {filter_type}")
        
        # Apply filter
        filtered_signal = signal.filtfilt(b, a, signal)
        
        return filtered_signal
