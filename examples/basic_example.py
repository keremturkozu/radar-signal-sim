#!/usr/bin/env python3
"""
Basic Example Script for Radar Signal Simulation

This script demonstrates the basic usage of the radar signal simulation tools.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from signal_generator import SignalGenerator
from noise_adder import NoiseAdder
from signal_processor import SignalProcessor
from visualizer import Visualizer


def main():
    """Main function demonstrating basic usage."""
    print("Radar Signal Simulation - Basic Example")
    print("=" * 50)
    
    # Initialize components
    fs = 1e6  # 1 MHz sampling frequency
    duration = 0.01  # 10 ms duration
    
    signal_gen = SignalGenerator(fs=fs, duration=duration)
    noise_adder = NoiseAdder()
    signal_processor = SignalProcessor(fs=fs)
    visualizer = Visualizer()
    
    # Example 1: CW Signal
    print("\n1. Generating CW Signal...")
    time, cw_signal = signal_gen.generate_cw(frequency=1000, amplitude=1.0)
    print(f"   Generated CW signal at 1000 Hz")
    print(f"   Signal length: {len(cw_signal)} samples")
    
    # Add noise
    cw_noisy, cw_noise = noise_adder.add_awgn_noise(cw_signal, snr_db=20, fs=fs)
    cw_actual_snr = noise_adder.calculate_snr(cw_signal, cw_noise)
    print(f"   Added noise with target SNR: 20 dB")
    print(f"   Actual SNR achieved: {cw_actual_snr:.1f} dB")
    
    # Example 2: Pulse Signal
    print("\n2. Generating Pulse Signal...")
    time, pulse_signal = signal_gen.generate_pulse(
        frequency=500, pulse_width=0.001, duty_cycle=0.1
    )
    print(f"   Generated pulse signal at 500 Hz")
    print(f"   Pulse width: 1 ms, Duty cycle: 10%")
    
    # Add noise
    pulse_noisy, pulse_noise = noise_adder.add_awgn_noise(pulse_signal, snr_db=15, fs=fs)
    pulse_actual_snr = noise_adder.calculate_snr(pulse_signal, pulse_noise)
    print(f"   Added noise with target SNR: 15 dB")
    print(f"   Actual SNR achieved: {pulse_actual_snr:.1f} dB")
    
    # Example 3: FMCW Signal
    print("\n3. Generating FMCW Signal...")
    time, fmcw_signal = signal_gen.generate_fmcw(start_freq=100, end_freq=1000)
    print(f"   Generated FMCW signal: 100 Hz to 1000 Hz")
    print(f"   Bandwidth: 900 Hz")
    
    # Add noise
    fmcw_noisy, fmcw_noise = noise_adder.add_awgn_noise(fmcw_signal, snr_db=25, fs=fs)
    fmcw_actual_snr = noise_adder.calculate_snr(fmcw_signal, fmcw_noise)
    print(f"   Added noise with target SNR: 25 dB")
    print(f"   Actual SNR achieved: {fmcw_actual_snr:.1f} dB")
    
    # Process signals and create plots
    print("\n4. Processing signals and creating plots...")
    
    # CW signal analysis
    cw_freq, cw_spectrum = signal_processor.compute_power_spectrum(cw_noisy)
    cw_peaks = signal_processor.detect_peaks(cw_spectrum, cw_freq)
    cw_spectrum_snr = signal_processor.compute_snr_from_spectrum(cw_spectrum, cw_freq)
    
    # Pulse signal analysis
    pulse_freq, pulse_spectrum = signal_processor.compute_power_spectrum(pulse_noisy)
    pulse_peaks = signal_processor.detect_peaks(pulse_spectrum, pulse_freq)
    pulse_spectrum_snr = signal_processor.compute_snr_from_spectrum(pulse_spectrum, pulse_freq)
    
    # FMCW signal analysis
    fmcw_freq, fmcw_spectrum = signal_processor.compute_power_spectrum(fmcw_noisy)
    fmcw_peaks = signal_processor.detect_peaks(fmcw_spectrum, fmcw_freq)
    fmcw_spectrum_snr = signal_processor.compute_snr_from_spectrum(fmcw_spectrum, fmcw_freq)
    
    # Create comprehensive comparison plot
    print("   Creating comparison plots...")
    
    # Create subplots for all three signal types
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.suptitle("Radar Signal Simulation - Basic Example", fontsize=16)
    
    # CW Signal plots
    axes[0, 0].plot(time * 1000, cw_signal, 'b-', linewidth=1.5, label='Clean Signal', alpha=0.8)
    axes[0, 0].plot(time * 1000, cw_noisy, 'r-', linewidth=0.8, label='Noisy Signal', alpha=0.6)
    axes[0, 0].set_title('CW Signal - Time Domain')
    axes[0, 0].set_xlabel('Time (ms)')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    axes[0, 1].plot(cw_freq / 1000, cw_spectrum, 'b-', linewidth=1.5)
    if len(cw_peaks[0]) > 0:
        axes[0, 1].plot(cw_peaks[0] / 1000, cw_peaks[1], 'ro', markersize=8)
    axes[0, 1].set_title('CW Signal - Frequency Domain')
    axes[0, 1].set_xlabel('Frequency (kHz)')
    axes[0, 1].set_ylabel('Power (dB)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Pulse Signal plots
    axes[1, 0].plot(time * 1000, pulse_signal, 'b-', linewidth=1.5, label='Clean Signal', alpha=0.8)
    axes[1, 0].plot(time * 1000, pulse_noisy, 'r-', linewidth=0.8, label='Noisy Signal', alpha=0.6)
    axes[1, 0].set_title('Pulse Signal - Time Domain')
    axes[1, 0].set_xlabel('Time (ms)')
    axes[1, 0].set_ylabel('Amplitude')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    axes[1, 1].plot(pulse_freq / 1000, pulse_spectrum, 'b-', linewidth=1.5)
    if len(pulse_peaks[0]) > 0:
        axes[1, 1].plot(pulse_peaks[0] / 1000, pulse_peaks[1], 'ro', markersize=8)
    axes[1, 1].set_title('Pulse Signal - Frequency Domain')
    axes[1, 1].set_xlabel('Frequency (kHz)')
    axes[1, 1].set_ylabel('Power (dB)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # FMCW Signal plots
    axes[2, 0].plot(time * 1000, fmcw_signal, 'b-', linewidth=1.5, label='Clean Signal', alpha=0.8)
    axes[2, 0].plot(time * 1000, fmcw_noisy, 'r-', linewidth=0.8, label='Noisy Signal', alpha=0.6)
    axes[2, 0].set_title('FMCW Signal - Time Domain')
    axes[2, 0].set_xlabel('Time (ms)')
    axes[2, 0].set_ylabel('Amplitude')
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend()
    
    axes[2, 1].plot(fmcw_freq / 1000, fmcw_spectrum, 'b-', linewidth=1.5)
    if len(fmcw_peaks[0]) > 0:
        axes[2, 1].plot(fmcw_peaks[0] / 1000, fmcw_peaks[1], 'ro', markersize=8)
    axes[2, 1].set_title('FMCW Signal - Frequency Domain')
    axes[2, 1].set_xlabel('Frequency (kHz)')
    axes[2, 1].set_ylabel('Power (dB)')
    axes[2, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Create SNR analysis plot
    print("   Creating SNR analysis plot...")
    snr_fig, snr_ax = plt.subplots(figsize=(10, 6))
    
    signal_types = ['CW', 'Pulse', 'FMCW']
    target_snrs = [20, 15, 25]
    actual_snrs = [cw_actual_snr, pulse_actual_snr, fmcw_actual_snr]
    spectrum_snrs = [cw_spectrum_snr, pulse_spectrum_snr, fmcw_spectrum_snr]
    
    x = np.arange(len(signal_types))
    width = 0.25
    
    snr_ax.bar(x - width, target_snrs, width, label='Target SNR', alpha=0.7)
    snr_ax.bar(x, actual_snrs, width, label='Actual SNR', alpha=0.7)
    snr_ax.bar(x + width, spectrum_snrs, width, label='Spectrum SNR', alpha=0.7)
    
    snr_ax.set_xlabel('Signal Type')
    snr_ax.set_ylabel('SNR (dB)')
    snr_ax.set_title('SNR Analysis Results')
    snr_ax.set_xticks(x)
    snr_ax.set_xticklabels(signal_types)
    snr_ax.legend()
    snr_ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (target, actual, spectrum) in enumerate(zip(target_snrs, actual_snrs, spectrum_snrs)):
        snr_ax.text(i - width, target + 0.5, f'{target:.1f}', ha='center', va='bottom')
        snr_ax.text(i, actual + 0.5, f'{actual:.1f}', ha='center', va='bottom')
        snr_ax.text(i + width, spectrum + 0.5, f'{spectrum:.1f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    # Summary
    print("\n" + "=" * 50)
    print("ANALYSIS SUMMARY")
    print("=" * 50)
    print(f"{'Signal Type':<12} {'Target SNR':<12} {'Actual SNR':<12} {'Spectrum SNR':<12} {'Peaks':<8}")
    print("-" * 60)
    print(f"{'CW':<12} {20:<12.1f} {cw_actual_snr:<12.1f} {cw_spectrum_snr:<12.1f} {len(cw_peaks[0]):<8}")
    print(f"{'Pulse':<12} {15:<12.1f} {pulse_actual_snr:<12.1f} {pulse_spectrum_snr:<12.1f} {len(pulse_peaks[0]):<8}")
    print(f"{'FMCW':<12} {25:<12.1f} {fmcw_actual_snr:<12.1f} {fmcw_spectrum_snr:<12.1f} {len(fmcw_peaks[0]):<8}")
    
    print("\nPlots displayed. Close them to continue...")
    plt.show()
    
    print("\nExample completed successfully!")


if __name__ == "__main__":
    main()
