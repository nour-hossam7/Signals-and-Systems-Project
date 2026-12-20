# Team Division and Responsibilities

## Signals and Systems - Python Coding Project

**University:** Egyptian Chinese University (ECU)  
**Course:** Signals and Systems  
**Instructor:** Dr. Mahmoud Ahmed Shawky Ahmed  
**Project Topics:** 2, 3, 4, and 5  
**Team Size:** 5 Members

---

# 1. General Team Responsibilities

All team members must follow the official project instructions and maintain consistent coding standards.

### General Rules

1. Use Python 3.
2. NumPy is the only external library allowed in the assignment implementation.
3. All final question implementations must be integrated into `assignment.py`.
4. Keep the exact function names and parameters specified in the project document.
5. Add a short English comment above every implemented function.
6. Do not use copied implementations or code written by others, except NumPy.
7. Use descriptive variable names and readable code.
8. Follow the existing project structure.
9. Test every function using the official expected values.
10. Do not modify another member's implementation without coordination.
11. Do not push unfinished or untested implementations directly to the main branch.
12. Every member must understand the overall project, not only their assigned question.

### Main Project File

All final implementations must be placed in:

`assignment.py`

The file must contain seven clearly separated question sections.

### Testing File

All automated tests should be organized in:

`tests/test_assignment.py`

Members must verify their implementations before requesting integration.

---

# 2. Person 1 - Question 1

## Convolution and the CNN Sliding Kernel

**Lecture Topics:**
- Topic 2: Convolution of Signals.
- Topic 5: CNN Conv1D and Cross-Correlation.

### Main Responsibility

Person 1 is responsible for implementing and verifying the two fundamental operations: full discrete convolution and valid cross-correlation.

### Required Functions

#### 1. `conv_full(x, h)`

**Purpose:**

Implement full discrete convolution between two input sequences.

**Required implementation:**

- Accept two lists of numerical values: `x` and `h`.
- Flip the second sequence as required by convolution.
- Slide the flipped sequence across the input.
- Multiply overlapping elements.
- Sum the products at each output position.
- Return the complete convolution result.

**Important requirement:**

The output length must be:

`len(x) + len(h) - 1`

**Expected test:**

```python
conv_full([1, 2, 3], [1, 2])
# [1, 4, 7, 6]
```

#### 2. `cross_corr_valid(x, w)`

**Purpose:**

Implement valid cross-correlation without flipping the kernel.

**Required implementation:**

- Accept an input sequence `x` and a kernel `w`.
- Slide the kernel over the input.
- Do not flip the kernel.
- Multiply corresponding elements.
- Sum the products at each valid position.
- Only use positions where the complete kernel fits inside the input.

**Important requirement:**

The output length must be:

`len(x) - len(w) + 1`

**Expected tests:**

```python
cross_corr_valid([1, 2, 3], [1, 2])
# [5, 8]

cross_corr_valid([2, 1, 0, 3, 1, 2, 0], [1, 0, -1])
# [2, -2, -1, 1, 1]
```

#### 3. NumPy Verification

Verify that the custom convolution implementation produces the same result as:

```python
numpy.convolve(x, h, mode="full")
```

NumPy must only be used for verification, not as a replacement for the required manual implementation.

### Final Deliverables

- Implemented `conv_full`.
- Implemented `cross_corr_valid`.
- NumPy comparison and verification.
- All official Question 1 test cases passing.
- Short comments above both functions.

### Completion Checklist

- [ ] Both functions implemented.
- [ ] Convolution kernel flipping handled correctly.
- [ ] Cross-correlation does not flip the kernel.
- [ ] Output lengths are correct.
- [ ] All official test values match.
- [ ] NumPy verification passes.
- [ ] Code integrated into the Question 1 section of `assignment.py`.

---

# 3. Person 2 - Question 2

## Fourier Transform of a Sequence and Convolution Properties

**Lecture Topics:**
- Topic 3: Discrete-Time Fourier Transform (DTFT).
- Topic 2: Convolution Properties.

### Main Responsibility

Person 2 is responsible for calculating the DTFT of finite sequences, extracting magnitude and phase, and verifying the Fourier transform property of convolution.

### Required Functions

#### 1. `dtft(x, omega)`

**Purpose:**

Calculate the Discrete-Time Fourier Transform of a finite sequence at one specified angular frequency.

**Required implementation:**

- Accept an input sequence `x`.
- Accept one angular frequency value `omega`.
- Calculate the DTFT using the mathematical definition:

`X(omega) = sum(x[n] * exp(-j * omega * n))`

- Use Python complex numbers and `1j`.
- Return the complex result.

**Expected values:**

For:

```python
x = [1, 2, 1]
```

The results must be:

| Omega | Expected DTFT |
|---|---|
| 0 | 4 |
| pi/2 | -2j |
| pi | 0 |

#### 2. `magnitude_phase(z)`

**Purpose:**

Calculate the magnitude and phase of a complex number.

**Required implementation:**

- Accept a complex number `z`.
- Calculate its magnitude.
- Calculate its phase in degrees.
- Return both values.

Use the mathematical definitions:

`Magnitude = abs(z)`

`Phase = angle(z) * 180 / pi`

Python's `cmath` or NumPy functionality may be used for the mathematical calculation, subject to the assignment's library restrictions.

**Expected result:**

For:

```python
z = -2j
```

Expected:

```python
magnitude = 2
phase = -90
```

#### 3. DTFT Calculations

Use:

```python
x = [1, 2, 1]
```

Calculate the DTFT at:

- Omega = 0
- Omega = pi/2
- Omega = pi

Print the magnitude and phase for each frequency.

#### 4. Convolution Property Verification

Use:

```python
x = [1, 2, 3]
h = [1, 2]
```

Person 2 must:

1. Import or reuse `conv_full` from Question 1.
2. Calculate the convolution result `y`.
3. Verify that the output length equals `N + M - 1`.
4. Verify that the sum of the convolution output equals the product of the sums of the two input sequences.
5. Verify the Fourier transform convolution property at Omega = pi/2.

The property is:

`DTFT(y) = DTFT(x) * DTFT(h)`

Use the required numerical tolerance:

```python
abs(a - b) < 1e-9
```

**Expected values:**

```python
y = [1, 4, 7, 6]
sum(y) = 18
```

### Dependencies

- Requires Person 1's `conv_full` implementation.
- Must coordinate with Person 1 before integration.

### Final Deliverables

- Implemented `dtft`.
- Implemented `magnitude_phase`.
- Printed DTFT magnitude and phase values.
- Verified convolution properties.
- All official Question 2 checks passing.

### Completion Checklist

- [ ] DTFT implemented correctly.
- [ ] Complex-number calculations handled correctly.
- [ ] Magnitude calculated correctly.
- [ ] Phase returned in degrees.
- [ ] All three specified frequencies tested.
- [ ] `conv_full` reused from Question 1.
- [ ] Convolution output length verified.
- [ ] Sum property verified.
- [ ] Fourier convolution property verified with tolerance 1e-9.
- [ ] Code integrated into the Question 2 section.

---

# 4. Person 3 - Question 3

## Digital-to-Analog and Analog-to-Digital Converters

**Lecture Topics:**
- Topic 4 Part I: D/A Conversion and Step Size.
- Topic 4 Part III: A/D Conversion and Digital-Ramp ADC.

### Main Responsibility

Person 3 is responsible for implementing DAC and ADC calculations, including binary conversion, voltage calculation, resolution, full-scale output, and digital-ramp conversion time.

### Required Functions

#### 1. `dac_output(bits, K)`

**Purpose:**

Convert a binary input into an analog voltage.

**Required implementation:**

- Accept a binary string such as `"10100"`.
- Convert the binary string into its decimal value.
- Multiply the decimal value by the step size `K`.
- Return the resulting voltage.

Formula:

`Output = K * Decimal(bits)`

**Expected test:**

```python
dac_output("11101", 0.5)
# 14.5
```

#### 2. `dac_step_from_reading(bits, output)`

**Purpose:**

Calculate the DAC step size from a known binary input and its analog output.

**Required implementation:**

- Accept a binary string.
- Convert it to decimal.
- Accept the measured output voltage.
- Calculate the step size.

Formula:

`K = output / Decimal(bits)`

**Expected test:**

```python
dac_step_from_reading("10100", 10)
# 0.5
```

#### 3. `full_scale(N, K)`

**Purpose:**

Calculate the maximum DAC output voltage for an N-bit converter.

**Required implementation:**

- Accept the number of bits `N`.
- Accept the step size `K`.
- Calculate the maximum digital value.
- Return the full-scale output voltage.

Formula:

`Full Scale = K * (2**N - 1)`

**Expected test:**

```python
full_scale(10, 0.01)
# 10.23
```

#### 4. `ramp_adc(VA, step, clock_hz)`

**Purpose:**

Implement the digital-ramp ADC conversion process.

**Required implementation:**

1. Accept the analog input voltage `VA`.
2. Accept the voltage step size.
3. Accept the clock frequency.
4. Calculate the required number of steps using the ceiling operation.
5. Convert the number of steps into a 10-bit binary string.
6. Calculate the conversion time.
7. Return the binary result and time in seconds.

Formula:

`Steps = ceil(VA / step)`

`Time = Steps / clock_hz`

Binary formatting:

`format(steps, "010b")`

**Expected test:**

```python
ramp_adc(3.728, 0.01, 1e6)
# ("0101110101", 0.000373)
```

### Important Notes

- Do not use ordinary rounding instead of ceiling.
- The binary output must contain exactly 10 bits.
- Conversion time must be returned in seconds.
- Floating-point results should be compared using a small tolerance.

### Final Deliverables

- Implemented all four functions.
- Verified binary-to-decimal conversion.
- Verified DAC voltage calculations.
- Verified full-scale calculation.
- Verified digital-ramp ADC output and conversion time.

### Completion Checklist

- [ ] `dac_output` implemented.
- [ ] `dac_step_from_reading` implemented.
- [ ] `full_scale` implemented.
- [ ] `ramp_adc` implemented.
- [ ] Binary conversion verified.
- [ ] Ceiling operation used correctly.
- [ ] Binary output formatted as 10 bits.
- [ ] Conversion time calculated correctly.
- [ ] All official test values match.
- [ ] Code integrated into the Question 3 section.

---

# 5. Person 4 - Question 4

## CNN Output Length and Continuous-Time Step Response

**Lecture Topics:**
- Topic 5 Part II: Conv1D Output Length, Stride, Padding, Dilation, and Receptive Field.
- Topic 2 Part I: Step Response of a First-Order System.

### Main Responsibility

Person 4 is responsible for calculating Conv1D output dimensions, receptive field, receptive time, and the continuous-time step response of a first-order system.

### Required Functions

#### 1. `conv1d_out_len(L, K, P=0, S=1, D=1)`

**Purpose:**

Calculate the output length of a one-dimensional convolution layer.

**Required implementation:**

- Accept input length `L`.
- Accept kernel size `K`.
- Accept padding `P`.
- Accept stride `S`.
- Accept dilation `D`.
- Calculate the effective kernel width.
- Calculate the output length using the given formula.
- Return an integer output length.

Effective kernel width:

`K_eff = D * (K - 1) + 1`

Output length:

`L_out = floor((L + 2*P - K_eff) / S) + 1`

**Expected tests:**

```python
conv1d_out_len(1000, 9, P=4, S=2, D=1)
# 500

conv1d_out_len(7, 3, P=1)
# 7

conv1d_out_len(7, 3, D=2)
# 3
```

#### 2. `receptive_field(kernel_sizes)`

**Purpose:**

Calculate the receptive field of stacked stride-1 convolution layers.

**Required implementation:**

- Accept a list containing the kernel sizes of consecutive layers.
- Calculate the receptive field using the specified formula.
- Return the final receptive field.

Formula:

`R = 1 + sum(K_i - 1)`

**Expected test:**

```python
receptive_field([5, 5])
# 9
```

#### 3. `receptive_time_ms(R, fs)`

**Purpose:**

Calculate the time duration represented by the receptive field in milliseconds.

**Required implementation:**

- Accept receptive field size `R`.
- Accept sampling frequency `fs`.
- Calculate the time in milliseconds.
- Return the result.

Formula:

`Time_ms = ((R - 1) / fs) * 1000`

**Expected test:**

```python
receptive_time_ms(9, 2000)
# 4.0
```

#### 4. `step_response(t, a)`

**Purpose:**

Calculate the continuous-time step response of the first-order system.

Given the impulse response:

`h(t) = exp(-a*t) * u(t)`

**Required implementation:**

- Accept time `t`.
- Accept parameter `a`.
- Return zero when `t < 0`.
- Calculate the specified step response when `t >= 0`.

Formula:

`y(t) = (1 - exp(-a*t)) / a`

**Expected test:**

```python
step_response(1, 2)
# Approximately 0.4323
```

### Final Deliverables

- Implemented all four functions.
- Verified convolution output length calculations.
- Verified receptive field.
- Verified receptive time.
- Verified first-order step response.

### Completion Checklist

- [ ] Effective kernel width calculated correctly.
- [ ] Padding handled correctly.
- [ ] Stride handled correctly.
- [ ] Dilation handled correctly.
- [ ] Output length returned as an integer.
- [ ] Receptive field formula implemented.
- [ ] Receptive time calculated in milliseconds.
- [ ] Negative-time response returns zero.
- [ ] Positive-time response matches the formula.
- [ ] All official test values match.
- [ ] Code integrated into the Question 4 section.

---

# 6. Person 5 - Questions 5, 6, and 7

## Image Processing, Laplacian Edge Detection, and 2D CNN

**Lecture Topics:**
- Topic 2: Convolution Extended to 2D.
- Topic 5: CNN Conv2D, Stride, ReLU, and Parameter Count.

### Main Responsibility

Person 5 is responsible for the complete image-processing and 2D CNN part of the project.

This includes implementing Laplacian filters, comparing four-neighbour and eight-neighbour edge detection, calculating output dimensions, applying 2D cross-correlation with ReLU, and calculating CNN parameters.

**Important:** Questions 5 and 6 share the same filtering function. Implement it once and reuse it.

---

## Question 5 - Laplacian Edge Filter (4 Neighbours)

### 1. `laplacian_filter(image, kernel)`

**Purpose:**

Apply a valid 2D cross-correlation operation between an image and a 3x3 kernel.

**Required implementation:**

1. Accept an image represented as a 2D list.
2. Accept a 3x3 kernel.
3. Determine the image height and width.
4. Slide the kernel over all valid image positions.
5. Multiply corresponding image and kernel elements.
6. Sum the multiplication results at every position.
7. Return the output as a 2D list.

**Important requirements:**

- Do not flip the kernel.
- Use valid positions only.
- Use nested loops for the output positions and kernel elements.
- The output dimensions must be `(H - 3 + 1) x (W - 3 + 1)`.

**Required 4-Neighbour kernel:**

```python
L4 = [
    [0,  1, 0],
    [1, -4, 1],
    [0,  1, 0]
]
```

### 2. Test the 5x5 Image

Create a 5x5 image containing zeros everywhere except one central pixel with value 1.

The central pixel is at:

`image[2][2] = 1`

Apply the L4 filter.

**Expected output:**

```python
[
    [ 0,  1, 0],
    [ 1, -4, 1],
    [ 0,  1, 0]
]
```

### 3. Explain the Centre Value

Write one sentence explaining why the centre output equals -4.

The explanation must describe how the centre pixel interacts with the negative centre coefficient of the Laplacian kernel.

### 4. Additional Official Tests

Test the filter on a 3x3 image:

```python
image = [
    [0, 1, 0],
    [1, 5, 1],
    [0, 1, 0]
]
```

Expected output:

`-16`

Also test a flat 3x3 image containing only 7s.

Expected output:

`0`

---

## Question 6 - Laplacian Edge Filter (8 Neighbours) and Comparison

### 1. Reuse `laplacian_filter(image, kernel)`

Do not create another filtering function.

Use the same implementation from Question 5 with the new kernel.

**Required 8-Neighbour kernel:**

```python
L8 = [
    [1,  1, 1],
    [1, -8, 1],
    [1,  1, 1]
]
```

### 2. Apply the Filter

Use the same 5x5 image from Question 5.

Apply the L8 filter.

**Expected output:**

```python
[
    [ 1,  1, 1],
    [ 1, -8, 1],
    [ 1,  1, 1]
]
```

### 3. Explain the Output

Write an explanation of why every value except the centre is 1.

Your explanation should describe how the eight neighbouring positions contribute to the output.

### 4. `output_size(H, K, S)`

**Purpose:**

Calculate the output length for one side of an image after valid convolution with a specified stride.

**Required implementation:**

- Accept input height `H`.
- Accept kernel size `K`.
- Accept stride `S`.
- Calculate the output size using the specified formula.
- Return an integer.

Formula:

`Output = floor((H - K) / S) + 1`

**Expected tests:**

```python
output_size(5, 3, 1)
# 3

output_size(7, 3, 2)
# 3
```

### 5. Compare L4 and L8

Calculate the total absolute response for each output.

Formula:

`Total Absolute Response = sum(abs(value) for every output element)`

For the specified 5x5 image:

- Calculate the L4 total absolute response.
- Calculate the L8 total absolute response.
- Identify which one is larger.
- Calculate the numerical difference.

The expected comparison should be based on the actual calculated outputs.

---

## Question 7 - 2D CNN Layer on an Image with ReLU

### 1. `conv2d_relu(image, kernel, bias)`

**Purpose:**

Implement a valid 2D cross-correlation operation, add a bias, and apply ReLU activation.

**Required implementation:**

1. Accept a 2D image.
2. Accept a 2D kernel.
3. Accept a bias value.
4. Slide the kernel over the image using valid positions.
5. Multiply corresponding image and kernel elements.
6. Sum the products.
7. Add the bias to the result.
8. Apply ReLU to every output value.
9. Return the resulting 2D output.

ReLU definition:

`ReLU(z) = max(0, z)`

**Important requirements:**

- Do not flip the kernel.
- Apply bias before ReLU.
- Preserve the valid output dimensions.
- Use nested loops to implement the operation.

### 2. Required Test Image and Kernel

Use the exact image and kernel from the project document.

**Input image:**

```python
image = [
    [1, 2, 0, 1],
    [0, 1, 3, 1],
    [2, 0, 1, 0],
    [1, 1, 0, 2]
]
```

**Kernel:**

```python
kernel = [
    [1,  0, -1],
    [1,  0, -1],
    [1,  0, -1]
]
```

**Bias:**

```python
bias = 0
```

### 3. Verify the Output Before and After ReLU

The pre-activation output must be:

```python
[
    [-1,  1],
    [-1, -1]
]
```

The post-ReLU output must be:

```python
[
    [0, 1],
    [0, 0]
]
```

The implementation must produce the final post-ReLU result.

Also make sure the pre-ReLU values can be verified during testing or debugging.

### 4. `conv2d_params(C_in, C_out, K)`

**Purpose:**

Calculate the total number of trainable parameters in a convolutional layer.

**Required implementation:**

- Accept the number of input channels `C_in`.
- Accept the number of output channels `C_out`.
- Accept the kernel size `K`.
- Calculate the total number of weights.
- Add one bias for each output filter.
- Return the total parameter count.

Formula:

`Parameters = C_out * C_in * K * K + C_out`

**Expected test:**

```python
conv2d_params(3, 10, 3)
# 280
```

### Final Deliverables

- Implemented `laplacian_filter`.
- Implemented `output_size`.
- Implemented `conv2d_relu`.
- Implemented `conv2d_params`.
- Tested both L4 and L8.
- Explained the Laplacian output behaviour.
- Calculated and compared total absolute responses.
- Verified the 2D CNN output before and after ReLU.
- Verified the CNN parameter count.

### Completion Checklist

- [ ] 2D filtering implemented using nested loops.
- [ ] Kernel is not flipped.
- [ ] Valid output dimensions handled correctly.
- [ ] L4 test completed.
- [ ] L8 test completed.
- [ ] Centre-value explanation written.
- [ ] Flat-image test returns zero.
- [ ] `output_size` implemented.
- [ ] L4 and L8 total absolute responses compared.
- [ ] `conv2d_relu` implemented.
- [ ] Bias added before ReLU.
- [ ] Pre-ReLU output verified.
- [ ] Post-ReLU output verified.
- [ ] `conv2d_params` implemented.
- [ ] Expected parameter count equals 280.
- [ ] All official Question 5, 6, and 7 tests pass.
- [ ] Code integrated into the corresponding sections of `assignment.py`.

---

# 7. Integration and Collaboration Between Members

Some questions depend on functions implemented by other team members.

These dependencies must be respected.

| Question | Function Needed | Provided By |
|---|---|---|
| Q2 | `conv_full` | Person 1 |
| Q6 | `laplacian_filter` | Person 5, implemented in Q5 |

### Integration Rules

1. Person 1 must complete and test `conv_full` before Person 2 integrates the convolution property verification.
2. Person 5 must implement `laplacian_filter` once and reuse it in Question 6.
3. Each member should keep their work inside the assigned question section.
4. All members must coordinate before modifying shared code.
5. The final integrated `assignment.py` must contain every required function exactly once.
6. The complete test suite must be executed after integration.

---

# 8. Git and GitHub Workflow

## Branch Assignments

| Member | Branch Name |
|---|---|
| Person 1 | `feature/question-1` |
| Person 2 | `feature/question-2` |
| Person 3 | `feature/question-3` |
| Person 4 | `feature/question-4` |
| Person 5 | `feature/questions-5-6-7` |

### Workflow for Every Member

1. Clone the repository.
2. Switch to the assigned branch.
3. Pull the latest changes.
4. Implement the assigned functions.
5. Run the relevant tests.
6. Commit the completed work.
7. Push the branch to GitHub.
8. Create a Pull Request targeting `main`.
9. Request a review from the team.
10. Merge only after approval.

### Commit Message Examples

```text
feat(q1): implement convolution and cross-correlation

feat(q2): implement DTFT and magnitude phase

feat(q3): implement ADC and DAC functions

feat(q4): implement CNN dimensions and step response

feat(q5-q7): implement Laplacian filters and 2D CNN
```

---

# 9. Final Team-Wide Submission Checklist

Before considering the project complete, the entire team must verify the following:

## Code

- [ ] All 14 required functions are implemented.
- [ ] All required function names and parameters are preserved.
- [ ] Every function has a short English comment.
- [ ] All implementations are integrated into `assignment.py`.
- [ ] No duplicate function implementations exist.
- [ ] No unnecessary external dependencies are introduced.

## Testing

- [ ] Question 1 tests pass.
- [ ] Question 2 tests pass.
- [ ] Question 3 tests pass.
- [ ] Question 4 tests pass.
- [ ] Question 5 tests pass.
- [ ] Question 6 tests pass.
- [ ] Question 7 tests pass.
- [ ] The complete test suite runs without errors.

## Documentation

- [ ] README.md is updated.
- [ ] CONTRIBUTING.md is available.
- [ ] Project requirements are documented.
- [ ] Team responsibilities are documented.
- [ ] Mathematical formulas are documented.

