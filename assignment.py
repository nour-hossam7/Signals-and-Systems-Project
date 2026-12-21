
"""
Signals and Systems Project (Topics 2, 3, 4, 5)
Egyptian Chinese University (ECU)

Complete implementation of Questions 1 through 7:
- Question 1: Convolution and Cross-Correlation
- Question 2: DTFT and Convolution Properties
- Question 3: Digital-to-Analog and Analog-to-Digital Converters
- Question 4: CNN Output Length, Receptive Field, and Step Response
- Question 5: Laplacian Edge Filter (4 Neighbours)
- Question 6: Laplacian Edge Filter (8 Neighbours) and Comparison
- Question 7: 2D CNN Layer with ReLU and Parameter Count
"""
import cmath
from math import ceil, exp, floor
# ============================================================
# QUESTION 1 - PART A: FULL DISCRETE CONVOLUTION
# ============================================================

# Calculate the full discrete convolution of two input sequences.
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

# Calculate the valid discrete cross-correlation without flipping the kernel.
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


# ============================================================
# QUESTION 4 - CNN OUTPUT LENGTH AND STEP RESPONSE
# ============================================================

# Calculate the output length of a 1D convolution layer.
def conv1d_out_len(L, K, P=0, S=1, D=1):
    """
    Calculate the output length of a Conv1D layer given input length L,
    kernel size K, padding P, stride S, and dilation D.
    """
    if L <= 0 or K <= 0 or P < 0 or S <= 0 or D <= 0:
        raise ValueError("Invalid Conv1D parameters.")

    effective_width = D * (K - 1) + 1
    return floor((L + 2 * P - effective_width) / S) + 1


# Calculate the receptive field of stacked stride-1 convolution layers.
def receptive_field(kernel_sizes):
    """
    Calculate the receptive field R = 1 + sum(K - 1) for stacked stride-1 layers.
    """
    return 1 + sum(k - 1 for k in kernel_sizes)


# Calculate the receptive field duration in milliseconds.
def receptive_time_ms(R, fs):
    """
    Convert a receptive field size R at sampling rate fs (Hz) into milliseconds.
    """
    if fs <= 0:
        raise ValueError("Sampling frequency must be positive.")

    return ((R - 1) / fs) * 1000


# Calculate the continuous-time step response of a first-order system.
def step_response(t, a):
    """
    Calculate y(t) = (1 - exp(-a*t)) / a for t >= 0, and 0 for t < 0.
    """
    if a == 0:
        raise ValueError("Parameter 'a' must not be zero.")

    if t < 0:
        return 0

    return (1 - exp(-a * t)) / a


# ============================================================
# QUESTION 5 - LAPLACIAN EDGE FILTER (4 NEIGHBOURS)
# ============================================================

# Slide a 3x3 kernel over a 2D image without flipping and return the valid output.
def laplacian_filter(image, kernel):
    """
    Apply a valid 2D cross-correlation using a 3x3 kernel over a 2D list.
    Does not flip the kernel. Output size is (H - 3 + 1) x (W - 3 + 1).
    """
    if len(image) == 0 or len(image[0]) == 0:
        raise ValueError("Image must not be empty.")
    if len(kernel) == 0 or len(kernel[0]) == 0:
        raise ValueError("Kernel must not be empty.")

    H = len(image)
    W = len(image[0])
    KH = len(kernel)
    KW = len(kernel[0])

    if H < KH or W < KW:
        raise ValueError("Image dimensions must be at least as large as the kernel.")

    out_h = H - KH + 1
    out_w = W - KW + 1

    output = []
    for i in range(out_h):
        row = []
        for j in range(out_w):
            total = 0
            for kr in range(KH):
                for kc in range(KW):
                    total += image[i + kr][j + kc] * kernel[kr][kc]
            row.append(total)
        output.append(row)

    return output


# Question 5 (e) explanation:
# The centre output value is -4 because when the L4 kernel is centred on the
# single 1 at (2, 2), that pixel is multiplied by the kernel's centre weight
# (-4) while all surrounding image pixels are 0.


# ============================================================
# QUESTION 6 - LAPLACIAN EDGE FILTER (8 NEIGHBOURS) AND COMPARISON
# ============================================================

# Question 6 (b) explanation:
# Every output value except the centre is 1 because at each of the eight
# surrounding positions (horizontal, vertical, and diagonal), the single 1 at
# (2, 2) aligns with one of the outer weights of L8 (all equal to 1) while all
# other pixels under the kernel are 0.

# Calculate the output length for one side of an image after valid convolution with stride.
def output_size(H, K, S):
    """
    Calculate floor((H - K) / S) + 1 for a valid 2D convolution with stride S.
    """
    if H <= 0 or K <= 0 or S <= 0:
        raise ValueError("H, K, and S must be positive.")
    if H < K:
        raise ValueError("Input size H must be at least kernel size K.")

    return floor((H - K) / S) + 1


# ============================================================
# QUESTION 7 - 2D CNN LAYER ON AN IMAGE WITH RELU
# ============================================================

# Perform valid 2D cross-correlation, add a bias, and apply ReLU activation.
def conv2d_relu(image, kernel, bias):
    """
    Apply a valid 2D cross-correlation (without flipping the kernel), add bias
    to each position, and apply ReLU(z) = max(0, z) to every output value.
    """
    if len(image) == 0 or len(image[0]) == 0:
        raise ValueError("Image must not be empty.")
    if len(kernel) == 0 or len(kernel[0]) == 0:
        raise ValueError("Kernel must not be empty.")

    H = len(image)
    W = len(image[0])
    KH = len(kernel)
    KW = len(kernel[0])

    if H < KH or W < KW:
        raise ValueError("Image dimensions must be at least as large as the kernel.")

    out_h = H - KH + 1
    out_w = W - KW + 1

    output = []
    for i in range(out_h):
        row = []
        for j in range(out_w):
            total = 0
            for kr in range(KH):
                for kc in range(KW):
                    total += image[i + kr][j + kc] * kernel[kr][kc]
            activated = max(0, total + bias)
            row.append(activated)
        output.append(row)

    return output


# Calculate the total number of trainable parameters in a 2D convolution layer.
def conv2d_params(C_in, C_out, K):
    """
    Calculate the total number of weights (C_out * C_in * K * K) plus one bias
    per output filter (C_out).
    """
    if C_in <= 0 or C_out <= 0 or K <= 0:
        raise ValueError("C_in, C_out, and K must be positive.")

    return C_out * C_in * K * K + C_out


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

    # ========================================================
    # QUESTION 3 - DAC AND ADC TESTING
    # ========================================================

    print("\n" + "=" * 55)
    print("QUESTION 3 - DAC AND ADC")
    print("=" * 55)

    dac_val = dac_output("11101", 0.5)
    step_val = dac_step_from_reading("10100", 10)
    fs_val = full_scale(10, 0.01)
    adc_bits, adc_time = ramp_adc(3.728, 0.01, 1e6)

    print("dac_output('11101', 0.5):", dac_val)
    print("dac_step_from_reading('10100', 10):", step_val)
    print("full_scale(10, 0.01):", fs_val)
    print("ramp_adc(3.728, 0.01, 1e6):", (adc_bits, adc_time))

    assert abs(dac_val - 14.5) < 1e-9
    assert abs(step_val - 0.5) < 1e-9
    assert abs(fs_val - 10.23) < 1e-9
    assert adc_bits == "0101110101"
    assert abs(adc_time - 0.000373) < 1e-9

    print("\n" + "=" * 55)
    print("ALL QUESTION 3 TESTS PASSED SUCCESSFULLY!")
    print("=" * 55)

    # ========================================================
    # QUESTION 4 - CNN OUTPUT LENGTH AND STEP RESPONSE
    # ========================================================

    print("\n" + "=" * 55)
    print("QUESTION 4 - CNN OUTPUT LENGTH AND STEP RESPONSE")
    print("=" * 55)

    len_1 = conv1d_out_len(1000, 9, P=4, S=2, D=1)
    len_2 = conv1d_out_len(7, 3, P=1)
    len_3 = conv1d_out_len(7, 3, D=2)
    rf = receptive_field([5, 5])
    rt_ms = receptive_time_ms(9, 2000)
    sr_pos = step_response(1, 2)
    sr_neg = step_response(-1, 2)

    print("conv1d_out_len(1000, 9, P=4, S=2, D=1):", len_1)
    print("conv1d_out_len(7, 3, P=1):", len_2)
    print("conv1d_out_len(7, 3, D=2):", len_3)
    print("receptive_field([5, 5]):", rf)
    print("receptive_time_ms(9, 2000):", rt_ms)
    print("step_response(1, 2):", round(sr_pos, 4))
    print("step_response(-1, 2):", sr_neg)

    assert len_1 == 500
    assert len_2 == 7
    assert len_3 == 3
    assert rf == 9
    assert abs(rt_ms - 4.0) < 1e-9
    assert abs(sr_pos - 0.43233235838169365) < 1e-9
    assert sr_neg == 0

    print("\n" + "=" * 55)
    print("ALL QUESTION 4 TESTS PASSED SUCCESSFULLY!")
    print("=" * 55)

    # ========================================================
    # QUESTION 5 - LAPLACIAN EDGE FILTER (4 NEIGHBOURS)
    # ========================================================

    print("\n" + "=" * 55)
    print("QUESTION 5 - LAPLACIAN EDGE FILTER (4 NEIGHBOURS)")
    print("=" * 55)

    L4 = [
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0],
    ]

    impulse_5x5 = [
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]

    out_L4 = laplacian_filter(impulse_5x5, L4)
    print("5x5 Impulse with L4:", out_L4)
    assert out_L4 == L4

    print(
        "Explanation (Q5e): The centre value is -4 because when L4 is centred "
        "on the single 1 at (2, 2), that pixel is multiplied by the kernel's "
        "centre weight (-4) while all surrounding pixels are 0."
    )

    test_3x3 = [
        [0, 1, 0],
        [1, 5, 1],
        [0, 1, 0],
    ]
    out_3x3 = laplacian_filter(test_3x3, L4)
    print("3x3 Peak Image with L4:", out_3x3)
    assert out_3x3 == [[-16]]

    flat_3x3 = [
        [7, 7, 7],
        [7, 7, 7],
        [7, 7, 7],
    ]
    out_flat = laplacian_filter(flat_3x3, L4)
    print("3x3 Flat Image (all 7s) with L4:", out_flat)
    assert out_flat == [[0]]

    print("\n" + "=" * 55)
    print("ALL QUESTION 5 TESTS PASSED SUCCESSFULLY!")
    print("=" * 55)

    # ========================================================
    # QUESTION 6 - LAPLACIAN EDGE FILTER (8 NEIGHBOURS)
    # ========================================================

    print("\n" + "=" * 55)
    print("QUESTION 6 - LAPLACIAN EDGE FILTER (8 NEIGHBOURS)")
    print("=" * 55)

    L8 = [
        [1, 1, 1],
        [1, -8, 1],
        [1, 1, 1],
    ]

    out_L8 = laplacian_filter(impulse_5x5, L8)
    print("5x5 Impulse with L8:", out_L8)
    assert out_L8 == L8

    print(
        "Explanation (Q6b): Every value except the centre is 1 because at "
        "each of the eight surrounding positions (horizontal, vertical, and "
        "diagonal), the single 1 at (2, 2) aligns with an outer weight of 1 "
        "in L8 while all other pixels under the kernel are 0."
    )

    os_1 = output_size(5, 3, 1)
    os_2 = output_size(7, 3, 2)
    print("output_size(5, 3, 1):", os_1)
    print("output_size(7, 3, 2):", os_2)
    assert os_1 == 3
    assert os_2 == 3

    total_abs_L4 = sum(abs(val) for row in out_L4 for val in row)
    total_abs_L8 = sum(abs(val) for row in out_L8 for val in row)
    diff_L8_L4 = total_abs_L8 - total_abs_L4

    print("Total absolute response (L4):", total_abs_L4)
    print("Total absolute response (L8):", total_abs_L8)
    print(
        f"Comparison (Q6e): L8 gives the larger total absolute response "
        f"by {diff_L8_L4} ({total_abs_L8} vs {total_abs_L4}, i.e. 2x larger)."
    )
    assert total_abs_L4 == 8
    assert total_abs_L8 == 16
    assert diff_L8_L4 == 8

    print("\n" + "=" * 55)
    print("ALL QUESTION 6 TESTS PASSED SUCCESSFULLY!")
    print("=" * 55)

    # ========================================================
    # QUESTION 7 - 2D CNN LAYER WITH RELU AND PARAMETER COUNT
    # ========================================================

    print("\n" + "=" * 55)
    print("QUESTION 7 - 2D CNN LAYER WITH RELU")
    print("=" * 55)

    q7_image = [
        [1, 2, 0, 1],
        [0, 1, 3, 1],
        [2, 0, 1, 0],
        [1, 1, 0, 2],
    ]
    q7_kernel = [
        [1, 0, -1],
        [1, 0, -1],
        [1, 0, -1],
    ]
    q7_bias = 0

    pre_relu = [
        [val + q7_bias for val in row]
        for row in laplacian_filter(q7_image, q7_kernel)
    ]
    post_relu = conv2d_relu(q7_image, q7_kernel, q7_bias)

    print("2x2 Output before ReLU:", pre_relu)
    print("2x2 Output after ReLU:", post_relu)
    assert pre_relu == [[-1, 1], [-1, -1]]
    assert post_relu == [[0, 1], [0, 0]]

    params_rgb = conv2d_params(3, 10, 3)
    print("conv2d_params(3, 10, 3):", params_rgb)
    assert params_rgb == 280

    print("\n" + "=" * 55)
    print("ALL QUESTION 7 TESTS PASSED SUCCESSFULLY!")
    print("=" * 55)
