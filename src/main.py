#!/usr/bin/env python3
"""
Main CLI entry point for Radar Signal Simulation & Analysis.

This module provides command-line interface for generating radar signals,
adding noise, and performing analysis.
"""

import argparse
import sys
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# Import our modules
from .signal_generator import SignalGenerator
from .noise_adder import NoiseAdder
from .signal_processor import SignalProcessor
from .visualizer import Visualizer


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Radar Signal Simulation & Analysis Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate CW signal with 20 dB SNR
  python -m src.main --signal_type cw --frequency 1000 --snr 20
  
  # Generate pulse signal
  python -m src.main --signal_type pulse --frequency 500 --pulse_width 0.001 --snr 15
  
  # Generate FMCW signal
  python -m src.main --signal_type fmcw --start_freq 100 --end_freq 1000 --snr 25
        """
    )
    
    # Signal parameters
    parser.add_argument('--signal_type', type=str, default='cw',
                       choices=['cw', 'pulse', 'fmcw'],
                       help='Type of signal to generate (default: cw)')
    
    parser.add_argument('--frequency', type=float, default=1000,
                       help='Signal frequency in Hz (default: 1000)')
    
    parser.add_argument('--start_freq', type=float, default=100,
                       help='Starting frequency for FMCW in Hz (default: 100)')
    
    parser.add_argument('--end_freq', type=float, default=1000,
                       help='Ending frequency for FMCW in Hz (default: 1000)')
    
    parser.add_argument('--pulse_width', type=float, default=0.001,
                       help='Pulse width in seconds for pulse signals (default: 0.001)')
    
    parser.add_argument('--duty_cycle', type=float, default=0.1,
                       help='Duty cycle for pulse signals (default: 0.1)')
    
    # System parameters
    parser.add_argument('--fs', type=float, default=1e6,
                       help='Sampling frequency in Hz (default: 1e6)')
    
    parser.add_argument('--duration', type=float, default=0.01,
                       help='Signal duration in seconds (default: 0.01)')
    
    # Noise parameters
    parser.add_argument('--snr', type=float, default=20,
                       help='Desired SNR in dB (default: 20)')
    
    # Processing parameters
    parser.add_argument('--window_type', type=str, default='hann',
                       choices=['hann', 'hamming', 'blackman', 'rectangular'],
                       help='Window type for FFT (default: hann)')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Output directory for plots (default: outputs)')
    
    parser.add_argument('--save_plots', action='store_true',
                       help='Save plots to files')
    
    parser.add_argument('--show_plots', action='store_true', default=True,
                       help='Show plots interactively (default: True)')
    
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose output')
    
    return parser.parse_args()


def main():
    """Main function."""
    args = parse_arguments()
    
    if args.verbose:
        print("Radar Signal Simulation & Analysis Tool")
        print("=" * 50)
        print(f"Signal Type: {args.signal_type}")
        print(f"Sampling Frequency: {args.fs/1e6:.1f} MHz")
        print(f"Duration: {args.duration*1000:.1f} ms")
        print(f"Target SNR: {args.snr:.1f} dB")
        print(f"Window Type: {args.window_type}")
        print()
    
    try:
        # Create output directory if saving plots
        if args.save_plots:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(exist_ok=True)
            if args.verbose:
                print(f"Output directory: {output_dir.absolute()}")
        
        # Initialize components
        signal_gen = SignalGenerator(fs=args.fs, duration=args.duration)
        noise_adder = NoiseAdder()
        signal_processor = SignalProcessor(fs=args.fs)
        visualizer = Visualizer()
        
        # Generate signal based on type
        if args.signal_type == 'cw':
            time, clean_signal = signal_gen.generate_cw(
                frequency=args.frequency
            )
            signal_info = f"CW Signal at {args.frequency} Hz"
            
        elif args.signal_type == 'pulse':
            time, clean_signal = signal_gen.generate_pulse(
                frequency=args.frequency,
                pulse_width=args.pulse_width,
                duty_cycle=args.duty_cycle
            )
            signal_info = f"Pulse Signal at {args.frequency} Hz, Width: {args.pulse_width*1000:.1f} ms"
            
        elif args.signal_type == 'fmcw':
            time, clean_signal = signal_gen.generate_fmcw(
                start_freq=args.start_freq,
                end_freq=args.end_freq
            )
            signal_info = f"FMCW Signal: {args.start_freq} to {args.end_freq} Hz"
        
        if args.verbose:
            print(f"Generated: {signal_info}")
            print(f"Signal length: {len(clean_signal)} samples")
            print(f"Time range: {time[0]*1000:.3f} to {time[-1]*1000:.3f} ms")
        
        # Add noise
        noisy_signal, noise = noise_adder.add_awgn_noise(
            clean_signal, args.snr, args.fs
        )
        
        # Calculate actual SNR
        actual_snr = noise_adder.calculate_snr(clean_signal, noise)
        
        if args.verbose:
            print(f"Added noise with target SNR: {args.snr:.1f} dB")
            print(f"Actual SNR achieved: {actual_snr:.1f} dB")
        
        # Process signals
        freq, clean_spectrum = signal_processor.compute_power_spectrum(
            clean_signal, window_type=args.window_type
        )
        
        freq, noisy_spectrum = signal_processor.compute_power_spectrum(
            noisy_signal, window_type=args.window_type
        )
        
        # Detect peaks
        peaks = signal_processor.detect_peaks(noisy_spectrum, freq)
        
        if args.verbose:
            print(f"Detected {len(peaks[0])} peaks in spectrum")
            if len(peaks[0]) > 0:
                peak_freqs_khz = [f"{f/1000:.1f}" for f in peaks[0]]
                print(f"Peak frequencies: {', '.join(peak_freqs_khz)} kHz")
        
        # Calculate SNR from spectrum
        spectrum_snr = signal_processor.compute_snr_from_spectrum(
            noisy_spectrum, freq
        )
        
        if args.verbose:
            print(f"SNR from spectrum analysis: {spectrum_snr:.1f} dB")
        
        # Create plots
        if args.save_plots or args.show_plots:
            # Time domain plot
            time_fig = visualizer.plot_time_domain(
                time, clean_signal, noisy_signal,
                title=f"{signal_info} - Time Domain"
            )
            
            if args.save_plots:
                time_fig.savefig(output_dir / f"{args.signal_type}_time_domain.png", 
                               dpi=150, bbox_inches='tight')
            
            # Frequency domain plot
            freq_fig = visualizer.plot_frequency_domain(
                freq, noisy_spectrum, peaks,
                title=f"{signal_info} - Frequency Domain"
            )
            
            if args.save_plots:
                freq_fig.savefig(output_dir / f"{args.signal_type}_frequency_domain.png", 
                               dpi=150, bbox_inches='tight')
            
            # Comparison plot
            comp_fig = visualizer.plot_comparison(
                time, clean_signal, noisy_signal,
                freq, clean_spectrum, noisy_spectrum,
                title=f"{signal_info} - Signal Comparison"
            )
            
            if args.save_plots:
                comp_fig.savefig(output_dir / f"{args.signal_type}_comparison.png", 
                               dpi=150, bbox_inches='tight')
            
            # SNR analysis plot
            snr_fig = visualizer.plot_snr_analysis(
                [args.snr, actual_snr, spectrum_snr],
                ['Target SNR', 'Actual SNR', 'Spectrum SNR'],
                title="SNR Analysis Results"
            )
            
            if args.save_plots:
                snr_fig.savefig(output_dir / f"{args.signal_type}_snr_analysis.png", 
                               dpi=150, bbox_inches='tight')
        
        # Show plots if requested
        if args.show_plots:
            plt.show()
        
        # Summary
        if args.verbose:
            print("\n" + "=" * 50)
            print("ANALYSIS SUMMARY")
            print("=" * 50)
            print(f"Signal Type: {args.signal_type}")
            print(f"Target SNR: {args.snr:.1f} dB")
            print(f"Actual SNR: {actual_snr:.1f} dB")
            print(f"Spectrum SNR: {spectrum_snr:.1f} dB")
            print(f"Peaks Detected: {len(peaks[0])}")
            if args.save_plots:
                print(f"Plots saved to: {output_dir.absolute()}")
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
