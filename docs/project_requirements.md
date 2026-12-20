
# Official Project Requirements

## General Requirements

- Course: Signals and Systems
- University: Egyptian Chinese University (ECU)
- Instructor: Dr. Mahmoud Ahmed Shawky Ahmed
- Project: Python Coding Project
- Covered Topics: 2, 3, 4, 5
- Python 3 is required.
- NumPy is allowed.
- All answers must be in one file: assignment.py.
- Keep the exact required function names.
- Add a short English comment above every function.
- Do not use code written by others, except NumPy.

## Question 1 - Convolution

- conv_full(x, h)
- cross_corr_valid(x, w)

## Question 2 - Fourier Transform

- dtft(x, omega)
- magnitude_phase(z)

## Question 3 - ADC and DAC

- dac_output(bits, K)
- dac_step_from_reading(bits, output)
- full_scale(N, K)
- ramp_adc(VA, step, clock_hz)

## Question 4 - CNN Dimensions and Step Response

- conv1d_out_len(L, K, P=0, S=1, D=1)
- receptive_field(kernel_sizes)
- receptive_time_ms(R, fs)
- step_response(t, a)

## Question 5 - Laplacian 4 Neighbours

- laplacian_filter(image, kernel)

## Question 6 - Laplacian 8 Neighbours

- Reuse laplacian_filter(image, kernel).
- output_size(H, K, S)

## Question 7 - 2D CNN and ReLU

- conv2d_relu(image, kernel, bias)
- conv2d_params(C_in, C_out, K)

## Submission Requirements

- One assignment.py file.
- All required functions implemented.
- Exact function names maintained.
- English comments included.
- All expected test values verified.
- No execution errors.
