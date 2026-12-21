
"""
Signals and Systems Project
Question 1: Convolution and Cross-Correlation

Person 1 Responsibilities:
1. Full Discrete Convolution
2. Valid Cross-Correlation
3. NumPy Verification
"""

# ============================================================
# QUESTION 1 - PART A: FULL DISCRETE CONVOLUTION
# ============================================================

def conv_full(x, h):
    """
    Calculate the full discrete convolution of two signals.

    Parameters:
        x (list): First input signal.
        h (list): Second input signal (kernel).

    Returns:
        list: Full convolution result.

    Output length = len(x) + len(h) - 1
    """

    # Check that both signals are not empty.
    if len(x) == 0 or len(h) == 0:
        raise ValueError("Input signals must not be empty.")

    # Get the lengths of both signals.
    N = len(x)
    M = len(h)

    # Create the output signal.
    output = [0] * (N + M - 1)

    # Perform discrete convolution.
    for i in range(N):
        for j in range(M):

            # Accumulate the product at the corresponding output index.
            output[i + j] += x[i] * h[j]

    return output

# ============================================================
# QUESTION 1 - PART B: VALID CROSS-CORRELATION
# ============================================================

def cross_corr_valid(x, w):
    """
    Calculate valid discrete cross-correlation.

    The kernel is NOT flipped.

    Parameters:
        x (list): Input signal.
        w (list): Correlation kernel.

    Returns:
        list: Valid cross-correlation result.

    Output length = len(x) - len(w) + 1
    """

    # Check that both signals are not empty.
    if len(x) == 0 or len(w) == 0:
        raise ValueError("Input signals must not be empty.")

    # The kernel cannot be longer than the input signal.
    if len(w) > len(x):
        raise ValueError("Kernel length cannot exceed input length.")

    N = len(x)
    M = len(w)

    # Calculate the number of valid positions.
    output_length = N - M + 1

    # Store the correlation results.
    output = []

    # Slide the kernel over the input signal.
    for i in range(output_length):

        total = 0

        # Multiply overlapping elements without flipping the kernel.
        for j in range(M):
            total += x[i + j] * w[j]

        output.append(total)

    return output

# ============================================================
# QUESTION 1 - PART C: TESTING AND NUMPY VERIFICATION
# ============================================================

if __name__ == "__main__":

    import numpy as np

    print("=" * 55)
    print("QUESTION 1 - TESTING")
    print("=" * 55)

    # --------------------------------------------------------
    # Test 1: Full Discrete Convolution
    # --------------------------------------------------------

    x1 = [1, 2, 3]
    h1 = [1, 2]

    result1 = conv_full(x1, h1)

    expected1 = [1, 4, 7, 6]

    print("\nTest 1: Full Discrete Convolution")
    print("Input x:", x1)
    print("Kernel h:", h1)
    print("Our Result:", result1)
    print("Expected:", expected1)

    assert result1 == expected1, "Convolution test failed!"

    print("Convolution Test: PASSED")

    # --------------------------------------------------------
    # Test 2: Valid Cross-Correlation
    # --------------------------------------------------------

    x2 = [1, 2, 3]
    w2 = [1, 2]

    result2 = cross_corr_valid(x2, w2)

    expected2 = [5, 8]

    print("\nTest 2: Valid Cross-Correlation")
    print("Input x:", x2)
    print("Kernel w:", w2)
    print("Our Result:", result2)
    print("Expected:", expected2)

    assert result2 == expected2, "Cross-correlation test failed!"

    print("Cross-Correlation Test: PASSED")

    # --------------------------------------------------------
    # Test 3: Additional Cross-Correlation Test
    # --------------------------------------------------------

    x3 = [2, 1, 0, 3, 1, 2, 0]
    w3 = [1, 0, -1]

    result3 = cross_corr_valid(x3, w3)

    expected3 = [2, -2, -1, 1, 1]

    print("\nTest 3: Additional Cross-Correlation Test")
    print("Our Result:", result3)
    print("Expected:", expected3)

    assert result3 == expected3, "Additional test failed!"

    print("Additional Cross-Correlation Test: PASSED")

    # --------------------------------------------------------
    # Test 4: NumPy Verification
    # --------------------------------------------------------

    numpy_result = np.convolve(x1, h1, mode="full")

    print("\nTest 4: NumPy Verification")
    print("Our Convolution:", result1)
    print("NumPy Convolution:", numpy_result.tolist())

    assert np.allclose(result1, numpy_result), \
        "NumPy verification failed!"

    print("NumPy Verification: PASSED")

    # --------------------------------------------------------
    # Final Result
    # --------------------------------------------------------

    print("\n" + "=" * 55)
    print("ALL QUESTION 1 TESTS PASSED SUCCESSFULLY!")
    print("=" * 55)