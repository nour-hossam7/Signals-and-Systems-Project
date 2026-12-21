
"""
Signals and Systems Project
Question 1: Convolution and Cross-Correlation

Person 1 Responsibilities:
1. Full Discrete Convolution
2. Valid Cross-Correlation
3. NumPy Verification
"""
import cmath
from math import ceil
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

# ============================================================
# QUESTION 2 - FOURIER TRANSFORM
# ============================================================

# Calculate the Discrete-Time Fourier Transform of a finite signal.
def dtft(x, omega):
    """
    Calculate the DTFT of a discrete-time signal
    at a specified angular frequency.
    """
    if len(x) == 0:
        raise ValueError("Input signal must not be empty.")

    result = 0j
    for n in range(len(x)):
        result += x[n] * cmath.exp(-1j * omega * n)
    return result

# Calculate the magnitude and phase of a complex number.
def magnitude_phase(z):
    """
    Return the magnitude and phase in degrees.
    """

    magnitude = abs(z)
    phase = cmath.phase(z) * 180 / cmath.pi

    return magnitude, phase

# ============================================================
# QUESTION 3 - DAC AND ADC
# ============================================================

# Convert a binary input into its analog output voltage.
def dac_output(bits, K):
    """
    Convert a binary string to decimal and multiply by DAC step size.
    """
    decimal_value = int(bits, 2)
    return decimal_value * K


# Calculate the DAC step size from a known binary input and output.
def dac_step_from_reading(bits, output):
    """
    Calculate the DAC step size using a known output voltage.
    """
    decimal_value = int(bits, 2)

    if decimal_value == 0:
        raise ValueError("Binary input must not represent zero.")

    return output / decimal_value


# Calculate the maximum output voltage of an N-bit DAC.
def full_scale(N, K):
    """
    Calculate the full-scale output voltage of an N-bit DAC.
    """
    return K * (2**N - 1)


# Simulate a digital-ramp ADC conversion.
def ramp_adc(VA, step, clock_hz):
    """
    Convert an analog voltage to a 10-bit digital value
    and calculate the conversion time.
    """
    if step <= 0 or clock_hz <= 0:
        raise ValueError("Step size and clock frequency must be positive.")

    steps = ceil(VA / step)
    binary_output = format(steps, "010b")
    conversion_time = steps / clock_hz

    return binary_output, conversion_time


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
    
    # ========================================================
    # QUESTION 2 - TESTING
    # ========================================================

    print("\n" + "=" * 55)
    print("QUESTION 2 - DTFT AND FOURIER PROPERTIES")
    print("=" * 55)

    # --------------------------------------------------------
    # Test 1: DTFT at Three Frequencies
    # --------------------------------------------------------

    x = [1, 2, 1]

    frequencies = [0, cmath.pi / 2, cmath.pi]

    print("\nTest 1: DTFT Calculations")

    for omega in frequencies:
        result = dtft(x, omega)
        magnitude, phase = magnitude_phase(result)

        print("\nOmega:", omega)
        print("DTFT:", result)
        print("Magnitude:", magnitude)
        print("Phase:", phase, "degrees")

    assert abs(dtft(x, 0) - 4) < 1e-9
    assert abs(dtft(x, cmath.pi / 2) - (-2j)) < 1e-9
    assert abs(dtft(x, cmath.pi)) < 1e-9

    print("\nDTFT Calculations: PASSED")

    # --------------------------------------------------------
    # Test 2: Magnitude and Phase
    # --------------------------------------------------------

    print("\nTest 2: Magnitude and Phase")

    z = -2j

    magnitude, phase = magnitude_phase(z)

    print("Input:", z)
    print("Magnitude:", magnitude)
    print("Phase:", phase)

    assert abs(magnitude - 2) < 1e-9
    assert abs(phase - (-90)) < 1e-9

    print("Magnitude and Phase Test: PASSED")

    # --------------------------------------------------------
    # Test 3: Convolution Fourier Property
    # --------------------------------------------------------

    print("\nTest 3: Convolution Fourier Property")

    x = [1, 2, 3]
    h = [1, 2]

    # Reuse the convolution function from Question 1.
    y = conv_full(x, h)

    print("Input x:", x)
    print("Input h:", h)
    print("Convolution y:", y)

    # Verify output length.
    assert len(y) == len(x) + len(h) - 1

    print("Output Length Verification: PASSED")

    # Verify the sum property.
    assert sum(y) == sum(x) * sum(h)

    print("Sum Property Verification: PASSED")

    # Verify the Fourier convolution property.
    omega = cmath.pi / 2

    left_side = dtft(y, omega)
    right_side = dtft(x, omega) * dtft(h, omega)

    print("DTFT of Convolution:", left_side)
    print("Product of DTFTs:", right_side)

    assert abs(left_side - right_side) < 1e-9

    print("Fourier Convolution Property: PASSED")

    # --------------------------------------------------------
    # Final Result
    # --------------------------------------------------------

    print("\n" + "=" * 55)
    print("ALL QUESTION 2 TESTS PASSED SUCCESSFULLY!")
    print("=" * 55)
