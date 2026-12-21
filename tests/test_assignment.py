
"""
Tests for Question 1
Person 1: Convolution and Cross-Correlation
"""

import unittest
import numpy as np
from assignment import (
    conv_full, cross_corr_valid, dtft, magnitude_phase,
    dac_output, dac_step_from_reading, full_scale, ramp_adc
)

class TestConvolution(unittest.TestCase):

    def test_basic_convolution(self):
        x = [1, 2, 3]
        h = [1, 2]

        expected = [1, 4, 7, 6]
        self.assertEqual(conv_full(x, h), expected)

    def test_convolution_with_different_lengths(self):
        x = [1, 2, 3, 4]
        h = [1, 2, 3]

        expected = [1, 4, 10, 16, 17, 12]
        result = conv_full(x, h)

        self.assertEqual(result, expected)
        self.assertEqual(len(result), len(x) + len(h) - 1)

    def test_convolution_with_single_element(self):
        self.assertEqual(conv_full([2, 3], [4]), [8, 12])

    def test_convolution_with_empty_input(self):
        with self.assertRaises(ValueError):
            conv_full([], [1, 2])

    def test_convolution_with_numpy(self):
        x = [1, 2, 3]
        h = [1, 2]

        our_result = conv_full(x, h)
        numpy_result = np.convolve(x, h, mode="full")

        self.assertTrue(np.allclose(our_result, numpy_result))


class TestCrossCorrelation(unittest.TestCase):

    def test_basic_cross_correlation(self):
        x = [1, 2, 3]
        w = [1, 2]

        expected = [5, 8]
        self.assertEqual(cross_corr_valid(x, w), expected)

    def test_additional_cross_correlation(self):
        x = [2, 1, 0, 3, 1, 2, 0]
        w = [1, 0, -1]

        expected = [2, -2, -1, 1, 1]
        self.assertEqual(cross_corr_valid(x, w), expected)

    def test_cross_correlation_output_length(self):
        x = [1, 2, 3, 4, 5]
        w = [1, 2]

        result = cross_corr_valid(x, w)

        self.assertEqual(len(result), len(x) - len(w) + 1)

    def test_cross_correlation_with_single_element(self):
        self.assertEqual(
            cross_corr_valid([2, 3, 4], [2]),
            [4, 6, 8]
        )

    def test_cross_correlation_with_empty_input(self):
        with self.assertRaises(ValueError):
            cross_corr_valid([], [1, 2])

    def test_kernel_longer_than_input(self):
        with self.assertRaises(ValueError):
            cross_corr_valid([1, 2], [1, 2, 3])

# ============================================================
# QUESTION 2 - DTFT TESTS
# ============================================================

class TestDTFT(unittest.TestCase):

    def test_dtft_at_zero(self):
        self.assertAlmostEqual(dtft([1, 2, 1], 0), 4)

    def test_dtft_at_pi_over_two(self):
        result = dtft([1, 2, 1], np.pi / 2)

        self.assertAlmostEqual(result.real, 0, places=9)
        self.assertAlmostEqual(result.imag, -2, places=9)

    def test_dtft_at_pi(self):
        result = dtft([1, 2, 1], np.pi)

        self.assertAlmostEqual(result.real, 0, places=9)
        self.assertAlmostEqual(result.imag, 0, places=9)
    def test_dtft_with_empty_input(self):
        with self.assertRaises(ValueError):
            dtft([], 0)

class TestMagnitudePhase(unittest.TestCase):

    def test_magnitude_and_phase(self):
        magnitude, phase = magnitude_phase(-2j)

        self.assertAlmostEqual(magnitude, 2)
        self.assertAlmostEqual(phase, -90)

    def test_positive_real_number(self):
        magnitude, phase = magnitude_phase(4)

        self.assertAlmostEqual(magnitude, 4)
        self.assertAlmostEqual(phase, 0)


class TestConvolutionFourierProperty(unittest.TestCase):

    def test_convolution_output_length(self):
        x = [1, 2, 3]
        h = [1, 2]

        y = conv_full(x, h)

        self.assertEqual(len(y), len(x) + len(h) - 1)

    def test_convolution_sum_property(self):
        x = [1, 2, 3]
        h = [1, 2]

        y = conv_full(x, h)

        self.assertEqual(sum(y), sum(x) * sum(h))

    def test_fourier_convolution_property(self):
        x = [1, 2, 3]
        h = [1, 2]

        y = conv_full(x, h)

        omega = np.pi / 2

        left_side = dtft(y, omega)
        right_side = dtft(x, omega) * dtft(h, omega)

        self.assertLess(abs(left_side - right_side), 1e-9)

# ============================================================
# QUESTION 3 - DAC AND ADC TESTS
# ============================================================

class TestDACADC(unittest.TestCase):

    def test_dac_output(self):
        self.assertAlmostEqual(dac_output("11101", 0.5), 14.5)

    def test_dac_step_from_reading(self):
        self.assertAlmostEqual(dac_step_from_reading("10100", 10), 0.5)

    def test_full_scale(self):
        self.assertAlmostEqual(full_scale(10, 0.01), 10.23)

    def test_ramp_adc(self):
        binary, conversion_time = ramp_adc(3.728, 0.01, 1e6)

        self.assertEqual(binary, "0101110101")
        self.assertAlmostEqual(conversion_time, 0.000373)


if __name__ == "__main__":
    unittest.main()
