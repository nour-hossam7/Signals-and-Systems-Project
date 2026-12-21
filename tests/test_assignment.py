
"""
Unit Tests for Signals and Systems Project (Questions 1 to 7)
"""

import unittest
import numpy as np
from assignment import (
    conv_full, cross_corr_valid,
    dtft, magnitude_phase,
    dac_output, dac_step_from_reading, full_scale, ramp_adc,
    conv1d_out_len, receptive_field, receptive_time_ms, step_response,
    laplacian_filter, output_size,
    conv2d_relu, conv2d_params,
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


# ============================================================
# QUESTION 4 - CNN OUTPUT LENGTH AND STEP RESPONSE TESTS
# ============================================================

class TestConv1DAndStepResponse(unittest.TestCase):

    def test_conv1d_out_len_official_cases(self):
        self.assertEqual(conv1d_out_len(1000, 9, P=4, S=2, D=1), 500)
        self.assertEqual(conv1d_out_len(7, 3, P=1), 7)
        self.assertEqual(conv1d_out_len(7, 3, D=2), 3)

    def test_conv1d_out_len_returns_int(self):
        self.assertIsInstance(conv1d_out_len(1000, 9, P=4, S=2, D=1), int)

    def test_receptive_field(self):
        self.assertEqual(receptive_field([5, 5]), 9)
        self.assertEqual(receptive_field([3, 3, 3]), 7)

    def test_receptive_time_ms(self):
        self.assertAlmostEqual(receptive_time_ms(9, 2000), 4.0)

    def test_step_response_positive_time(self):
        self.assertAlmostEqual(step_response(1, 2), 0.4323, places=4)
        self.assertAlmostEqual(step_response(0, 2), 0.0)

    def test_step_response_negative_time(self):
        self.assertEqual(step_response(-1, 2), 0)
        self.assertEqual(step_response(-0.001, 5), 0)

    def test_step_response_zero_a_raises(self):
        with self.assertRaises(ValueError):
            step_response(1, 0)


# ============================================================
# QUESTION 5 & 6 - LAPLACIAN EDGE FILTERS AND OUTPUT SIZE TESTS
# ============================================================

class TestLaplacianFilters(unittest.TestCase):

    def setUp(self):
        self.L4 = [
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0],
        ]
        self.L8 = [
            [1, 1, 1],
            [1, -8, 1],
            [1, 1, 1],
        ]
        self.impulse_5x5 = [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]

    def test_laplacian_L4_impulse_5x5(self):
        result = laplacian_filter(self.impulse_5x5, self.L4)
        self.assertEqual(result, self.L4)

    def test_laplacian_L4_3x3_peak(self):
        image = [
            [0, 1, 0],
            [1, 5, 1],
            [0, 1, 0],
        ]
        self.assertEqual(laplacian_filter(image, self.L4), [[-16]])

    def test_laplacian_L4_flat_image(self):
        flat = [
            [7, 7, 7],
            [7, 7, 7],
            [7, 7, 7],
        ]
        self.assertEqual(laplacian_filter(flat, self.L4), [[0]])

    def test_laplacian_L8_impulse_5x5(self):
        result = laplacian_filter(self.impulse_5x5, self.L8)
        self.assertEqual(result, self.L8)

    def test_output_size(self):
        self.assertEqual(output_size(5, 3, 1), 3)
        self.assertEqual(output_size(7, 3, 2), 3)
        self.assertIsInstance(output_size(5, 3, 1), int)

    def test_L4_vs_L8_total_absolute_response(self):
        out_L4 = laplacian_filter(self.impulse_5x5, self.L4)
        out_L8 = laplacian_filter(self.impulse_5x5, self.L8)

        total_L4 = sum(abs(v) for row in out_L4 for v in row)
        total_L8 = sum(abs(v) for row in out_L8 for v in row)

        self.assertEqual(total_L4, 8)
        self.assertEqual(total_L8, 16)
        self.assertEqual(total_L8 - total_L4, 8)


# ============================================================
# QUESTION 7 - 2D CNN LAYER WITH RELU AND PARAMETERS TESTS
# ============================================================

class TestConv2DReluAndParams(unittest.TestCase):

    def setUp(self):
        self.image = [
            [1, 2, 0, 1],
            [0, 1, 3, 1],
            [2, 0, 1, 0],
            [1, 1, 0, 2],
        ]
        self.kernel = [
            [1, 0, -1],
            [1, 0, -1],
            [1, 0, -1],
        ]

    def test_conv2d_pre_relu_and_post_relu(self):
        pre_relu = laplacian_filter(self.image, self.kernel)
        self.assertEqual(pre_relu, [[-1, 1], [-1, -1]])

        post_relu = conv2d_relu(self.image, self.kernel, 0)
        self.assertEqual(post_relu, [[0, 1], [0, 0]])

    def test_conv2d_relu_with_nonzero_bias(self):
        # Adding bias=1 shifts [[-1, 1], [-1, -1]] to [[0, 2], [0, 0]] before ReLU
        self.assertEqual(conv2d_relu(self.image, self.kernel, 1), [[0, 2], [0, 0]])
        # Adding bias=2 shifts [[-1, 1], [-1, -1]] to [[1, 3], [1, 1]]
        self.assertEqual(conv2d_relu(self.image, self.kernel, 2), [[1, 3], [1, 1]])

    def test_conv2d_params_official(self):
        self.assertEqual(conv2d_params(3, 10, 3), 280)

    def test_conv2d_params_single_channel(self):
        self.assertEqual(conv2d_params(1, 1, 3), 10)


if __name__ == "__main__":
    unittest.main()
