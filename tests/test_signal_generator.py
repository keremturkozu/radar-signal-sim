"""
Unit tests for SignalGenerator class.
"""

import unittest
import numpy as np
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from signal_generator import SignalGenerator


class TestSignalGenerator(unittest.TestCase):
    """Test cases for SignalGenerator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.fs = 1e6  # 1 MHz
        self.duration = 0.01  # 10 ms
        self.generator = SignalGenerator(fs=self.fs, duration=self.duration)
    
    def test_initialization(self):
        """Test SignalGenerator initialization."""
        self.assertEqual(self.generator.fs, self.fs)
        self.assertEqual(self.generator.duration, self.duration)
        self.assertEqual(len(self.generator.t), self.generator.n_samples)
        self.assertAlmostEqual(self.generator.t[-1], self.duration, places=5)
    
    def test_cw_signal_generation(self):
        """Test CW signal generation."""
        frequency = 1000  # 1 kHz
        amplitude = 2.0
        phase = np.pi/4
        
        time, signal = self.generator.generate_cw(frequency, amplitude, phase)
        
        # Check dimensions
        self.assertEqual(len(time), len(signal))
        self.assertEqual(len(time), self.generator.n_samples)
        
        # Check frequency content
        # The signal should have the expected frequency
        # We can check this by looking at zero crossings
        zero_crossings = np.sum(np.diff(np.sign(signal)) != 0)
        expected_crossings = 2 * frequency * self.duration
        self.assertAlmostEqual(zero_crossings, expected_crossings, delta=2)
        
        # Check amplitude
        self.assertAlmostEqual(np.max(np.abs(signal)), amplitude, places=6)
    
    def test_pulse_signal_generation(self):
        """Test pulse signal generation."""
        frequency = 500  # 500 Hz
        pulse_width = 0.001  # 1 ms
        duty_cycle = 0.1  # 10%
        
        time, signal = self.generator.generate_pulse(frequency, pulse_width, duty_cycle)
        
        # Check dimensions
        self.assertEqual(len(time), len(signal))
        
        # Check that signal has pulses
        # The signal should have non-zero values during pulse times
        pulse_samples = int(pulse_width * self.fs)
        total_samples = len(signal)
        
        # Check that we have the expected number of pulses
        expected_pulses = int(self.duration / (pulse_width / duty_cycle))
        pulse_count = 0
        
        for i in range(0, total_samples - pulse_samples, pulse_samples):
            if np.any(signal[i:i+pulse_samples] != 0):
                pulse_count += 1
        
        self.assertGreaterEqual(pulse_count, expected_pulses - 1)  # Allow for edge effects
    
    def test_fmcw_signal_generation(self):
        """Test FMCW signal generation."""
        start_freq = 100  # 100 Hz
        end_freq = 1000  # 1 kHz
        
        time, signal = self.generator.generate_fmcw(start_freq, end_freq)
        
        # Check dimensions
        self.assertEqual(len(time), len(signal))
        
        # Check that signal is not constant (should be frequency modulated)
        signal_variance = np.var(signal)
        self.assertGreater(signal_variance, 0)
        
        # Check frequency range
        # For FMCW, the instantaneous frequency should vary from start_freq to end_freq
        # We can estimate this by looking at the signal's phase
        phase = np.unwrap(np.angle(signal + 1j * np.roll(signal, 1)))
        phase_diff = np.diff(phase)
        
        # The phase difference should be related to frequency
        # This is a basic check - in practice, more sophisticated analysis would be needed
        self.assertGreater(np.std(phase_diff), 0)
    
    def test_complex_signal_generation(self):
        """Test complex signal generation with string type."""
        # Test CW
        time, signal = self.generator.generate_complex_signal('cw', frequency=1000)
        self.assertEqual(len(time), len(signal))
        
        # Test pulse
        time, signal = self.generator.generate_complex_signal('pulse', frequency=500, 
                                                            pulse_width=0.001, duty_cycle=0.1)
        self.assertEqual(len(time), len(signal))
        
        # Test FMCW
        time, signal = self.generator.generate_complex_signal('fmcw', start_freq=100, end_freq=1000)
        self.assertEqual(len(time), len(signal))
        
        # Test invalid signal type
        with self.assertRaises(ValueError):
            self.generator.generate_complex_signal('invalid_type')
    
    def test_get_time_array(self):
        """Test get_time_array method."""
        time_array = self.generator.get_time_array()
        self.assertTrue(np.array_equal(time_array, self.generator.t))
    
    def test_get_frequency_array(self):
        """Test get_frequency_array method."""
        freq_array = self.generator.get_frequency_array()
        self.assertEqual(len(freq_array), self.generator.n_samples)
        
        # Check basic properties of FFT frequency array
        self.assertAlmostEqual(freq_array[0], 0, places=6)  # First element is 0
        
        # Check that we have both positive and negative frequencies
        self.assertGreater(np.max(freq_array), 0)
        self.assertLess(np.min(freq_array), 0)
        
        # Check frequency resolution
        freq_resolution = self.fs / self.generator.n_samples
        self.assertAlmostEqual(freq_array[1], freq_resolution, places=6)


if __name__ == '__main__':
    unittest.main()
