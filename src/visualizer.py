"""
Visualizer Module

This module provides plotting functionality for:
- Time domain signals
- Frequency domain spectra
- SNR analysis results
- Spectrograms
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, Optional, List
import matplotlib.gridspec as gridspec


class Visualizer:
    """Class for creating various plots and visualizations."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8), dpi: int = 100):
        """
        Initialize Visualizer.
        
        Args:
            figsize: Figure size (width, height) in inches
            dpi: Dots per inch for figure resolution
        """
        self.figsize = figsize
        self.dpi = dpi
        plt.style.use('default')
    
    def plot_time_domain(self, time: np.ndarray, signal: np.ndarray, 
                        noisy_signal: Optional[np.ndarray] = None,
                        title: str = "Time Domain Signal", 
                        save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot time domain signal.
        
        Args:
            time: Time array
            signal: Clean signal array
            noisy_signal: Noisy signal array (optional)
            title: Plot title
            save_path: Path to save the plot (optional)
            
        Returns:
            Matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # Plot clean signal
        ax.plot(time * 1000, signal, 'b-', linewidth=1.5, label='Clean Signal', alpha=0.8)
        
        # Plot noisy signal if provided
        if noisy_signal is not None:
            ax.plot(time * 1000, noisy_signal, 'r-', linewidth=0.8, label='Noisy Signal', alpha=0.6)
        
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Amplitude')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Set reasonable x-axis limits
        ax.set_xlim([time[0] * 1000, time[-1] * 1000])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_frequency_domain(self, freq: np.ndarray, spectrum: np.ndarray,
                             peaks: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                             title: str = "Frequency Domain Spectrum",
                             save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot frequency domain spectrum.
        
        Args:
            freq: Frequency array
            spectrum: Power spectrum in dB
            peaks: Tuple of (peak_frequencies, peak_magnitudes) (optional)
            title: Plot title
            save_path: Path to save the plot (optional)
            
        Returns:
            Matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # Plot spectrum
        ax.plot(freq / 1000, spectrum, 'b-', linewidth=1.5, alpha=0.8)
        
        # Mark peaks if provided
        if peaks is not None:
            peak_freqs, peak_mags = peaks
            ax.plot(peak_freqs / 1000, peak_mags, 'ro', markersize=8, 
                   label=f'Peaks ({len(peak_freqs)} found)')
            ax.legend()
        
        ax.set_xlabel('Frequency (kHz)')
        ax.set_ylabel('Power (dB)')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        # Set reasonable x-axis limits (show positive frequencies)
        positive_mask = freq >= 0
        if np.any(positive_mask):
            ax.set_xlim([0, np.max(freq[positive_mask]) / 1000])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_spectrogram(self, frequencies: np.ndarray, times: np.ndarray, 
                        spectrogram: np.ndarray, title: str = "Spectrogram",
                        save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot spectrogram.
        
        Args:
            frequencies: Frequency array
            times: Time array
            spectrogram: Spectrogram array
            title: Plot title
            save_path: Path to save the plot (optional)
            
        Returns:
            Matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # Create spectrogram plot
        im = ax.pcolormesh(times * 1000, frequencies / 1000, spectrogram, 
                           shading='gouraud', cmap='viridis')
        
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Frequency (kHz)')
        ax.set_title(title)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Power (dB)')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_comparison(self, time: np.ndarray, clean_signal: np.ndarray,
                       noisy_signal: np.ndarray, freq: np.ndarray, 
                       clean_spectrum: np.ndarray, noisy_spectrum: np.ndarray,
                       title: str = "Signal Comparison", 
                       save_path: Optional[str] = None) -> plt.Figure:
        """
        Create a comprehensive comparison plot.
        
        Args:
            time: Time array
            clean_signal: Clean signal array
            noisy_signal: Noisy signal array
            freq: Frequency array
            clean_spectrum: Clean signal spectrum
            noisy_spectrum: Noisy signal spectrum
            title: Plot title
            save_path: Path to save the plot (optional)
            
        Returns:
            Matplotlib figure object
        """
        fig = plt.figure(figsize=(15, 10), dpi=self.dpi)
        gs = gridspec.GridSpec(2, 2, figure=fig)
        
        # Time domain comparison
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(time * 1000, clean_signal, 'b-', linewidth=1.5, label='Clean Signal', alpha=0.8)
        ax1.plot(time * 1000, noisy_signal, 'r-', linewidth=0.8, label='Noisy Signal', alpha=0.6)
        ax1.set_xlabel('Time (ms)')
        ax1.set_ylabel('Amplitude')
        ax1.set_title('Time Domain Comparison')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        ax1.set_xlim([time[0] * 1000, time[-1] * 1000])
        
        # Frequency domain comparison
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.plot(freq / 1000, clean_spectrum, 'b-', linewidth=1.5, label='Clean Signal', alpha=0.8)
        ax2.set_xlabel('Frequency (kHz)')
        ax2.set_ylabel('Power (dB)')
        ax2.set_title('Clean Signal Spectrum')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.plot(freq / 1000, noisy_spectrum, 'r-', linewidth=1.5, label='Noisy Signal', alpha=0.8)
        ax3.set_xlabel('Frequency (kHz)')
        ax3.set_ylabel('Power (dB)')
        ax3.set_title('Noisy Signal Spectrum')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        # Set reasonable x-axis limits for frequency plots
        positive_mask = freq >= 0
        if np.any(positive_mask):
            ax2.set_xlim([0, np.max(freq[positive_mask]) / 1000])
            ax3.set_xlim([0, np.max(freq[positive_mask]) / 1000])
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_snr_analysis(self, snr_values: List[float], snr_labels: List[str],
                          title: str = "SNR Analysis", 
                          save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot SNR analysis results.
        
        Args:
            snr_values: List of SNR values
            snr_labels: List of labels for SNR values
            title: Plot title
            save_path: Path to save the plot (optional)
            
        Returns:
            Matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=(10, 6), dpi=self.dpi)
        
        bars = ax.bar(snr_labels, snr_values, color=['blue', 'red', 'green'], alpha=0.7)
        ax.set_xlabel('SNR Type')
        ax.set_ylabel('SNR (dB)')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, snr_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                   f'{value:.1f} dB', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def save_all_plots(self, base_path: str, format: str = 'png') -> None:
        """
        Save all current plots with a base path.
        
        Args:
            base_path: Base path for saving plots
            format: Image format (default: 'png')
        """
        # This method can be used to save multiple plots with consistent naming
        pass
    
    def close_all_plots(self) -> None:
        """Close all matplotlib figures."""
        plt.close('all')
