
"""
Tests for Question 1
Person 1: Convolution and Cross-Correlation
"""

import unittest
import numpy as np

from assignment import conv_full, cross_corr_valid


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


if __name__ == "__main__":
    unittest.main()
