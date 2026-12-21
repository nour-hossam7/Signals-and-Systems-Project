# Signals and Systems — Python Coding Project

> **Course:** Signals and Systems (Topics 2, 3, 4, and 5)  
> **University:** Egyptian Chinese University (ECU)  
> **Instructor:** Dr. Mahmoud Ahmed Shawky Ahmed  
> **TAs:** Ramez Yousri, Hajar Saleh, Ahmed Meaqial

---

## Overview

This repository contains the complete Python implementation, verification suite, and documentation for the **Signals and Systems** coding project. All 7 questions (16 required functions) are implemented from scratch in a single submission file ([`assignment.py`](assignment.py)) using only Python 3 standard libraries and `numpy` for verification, accompanied by an automated test suite of **41 unit tests** in [`tests/test_assignment.py`](tests/test_assignment.py).

---

## Repository Structure

```text
Signals-and-Systems-Project/
├── assignment.py                  # Complete implementation of Questions 1–7 (all 16 functions + verification runner)
├── tests/
│   └── test_assignment.py         # Automated unittest suite (41 tests covering all 7 questions and edge cases)
├── docs/
│   ├── project_requirements.md    # Official project requirements and function checklist
│   └── team_division.md           # Team responsibilities, formulas, deliverables, and completion checklists
├── CONTRIBUTING.md                # Branching strategy, coding standards, and pre-merge verification rules
├── README.md                      # Project documentation (this file)
├── requirements.txt               # Python dependency list (numpy)
└── .gitignore                     # Git ignore rules for Python cache, virtualenvs, and IDE files
```

---

## Questions & Functions Summary

| Question | Lecture Topics | Implemented Functions | Verified Results |
|---|---|---|---|
| **Q1** | Topic 2 (Convolution) & Topic 5 (Conv1D / Cross-Correlation) | `conv_full(x, h)`<br>`cross_corr_valid(x, w)` | `conv_full([1,2,3], [1,2])` → `[1, 4, 7, 6]` (matches `np.convolve`)<br>`cross_corr_valid([1,2,3], [1,2])` → `[5, 8]`<br>`cross_corr_valid([2,1,0,3,1,2,0], [1,0,-1])` → `[2, -2, -1, 1, 1]` |
| **Q2** | Topic 3 (DTFT) & Topic 2 (Convolution Properties) | `dtft(x, omega)`<br>`magnitude_phase(z)` | For `x=[1,2,1]`: `X(0)=4`, `X(π/2)=-2j` (`|z|=2`, `-90°`), `X(π)=0`<br>Verifies `len(y)=N+M-1`, `sum(y)=sum(x)*sum(h)=18`, and `DTFT(y)=DTFT(x)*DTFT(h)` at `π/2` (`< 1e-9`) |
| **Q3** | Topic 4 Part I (DAC) & Part III (Digital-Ramp ADC) | `dac_output(bits, K)`<br>`dac_step_from_reading(bits, output)`<br>`full_scale(N, K)`<br>`ramp_adc(VA, step, clock_hz)` | `dac_output("11101", 0.5)` → `14.5`<br>`dac_step_from_reading("10100", 10)` → `0.5`<br>`full_scale(10, 0.01)` → `10.23`<br>`ramp_adc(3.728, 0.01, 1e6)` → `("0101110101", 0.000373)` |
| **Q4** | Topic 5 Part II (Conv1D Output, Receptive Field) & Topic 2 Part I (Step Response) | `conv1d_out_len(L, K, P=0, S=1, D=1)`<br>`receptive_field(kernel_sizes)`<br>`receptive_time_ms(R, fs)`<br>`step_response(t, a)` | `conv1d_out_len(1000, 9, P=4, S=2, D=1)` → `500`<br>`conv1d_out_len(7, 3, P=1)` → `7`; `conv1d_out_len(7, 3, D=2)` → `3`<br>`receptive_field([5, 5])` → `9`; `receptive_time_ms(9, 2000)` → `4.0`<br>`step_response(1, 2)` → `≈ 0.4323` (`0` for `t < 0`) |
| **Q5** | Topic 2 (2D Convolution) & Topic 5 (Conv2D Cross-Correlation) | `laplacian_filter(image, kernel)` | 5×5 center-impulse with `L4` → `L4` (center `-4`)<br>3×3 peak image → `[[-16]]`; 3×3 all-7s flat image → `[[0]]` |
| **Q6** | Topic 2 (2D Convolution) & Topic 5 (Conv2D Stride & Output Size) | Reuses `laplacian_filter(image, kernel)`<br>`output_size(H, K, S)` | 5×5 center-impulse with `L8` → `L8`<br>`output_size(5, 3, 1)` → `3`; `output_size(7, 3, 2)` → `3`<br>Total absolute response: `L8` (`16`) vs `L4` (`8`) — `L8` is larger by `8` |
| **Q7** | Topic 5 Part III (Conv2D) & Part IV (ReLU & Parameter Count) | `conv2d_relu(image, kernel, bias)`<br>`conv2d_params(C_in, C_out, K)` | 4×4 image, 3×3 kernel, `bias=0`: pre-ReLU `[[-1, 1], [-1, -1]]`, post-ReLU `[[0, 1], [0, 0]]`<br>`conv2d_params(3, 10, 3)` → `280` |

---

## Core Mathematical Formulas

- **Full Discrete Convolution (Q1):** `(x * h)[n] = sum_k x[k] * h[n - k]`, length `N + M - 1`
- **Valid Cross-Correlation (Q1):** `(x ★ w)[i] = sum_j x[i + j] * w[j]`, length `N - M + 1`
- **DTFT (Q2):** `X(Ω) = sum_n x[n] * exp(-j * Ω * n)`
- **DAC & Digital-Ramp ADC (Q3):**
  - `Output = K * decimal(bits)`
  - `Full Scale = K * (2^N - 1)`
  - `Steps = ceil(VA / step)`, `Time = Steps / clock_hz`
- **Conv1D & First-Order Step Response (Q4):**
  - `K_eff = D * (K - 1) + 1`, `L_out = floor((L + 2*P - K_eff) / S) + 1`
  - `R = 1 + sum(K_i - 1)`, `Time_ms = ((R - 1) / fs) * 1000`
  - `y(t) = (1 - exp(-a * t)) / a` for `t >= 0`, `0` for `t < 0`
- **2D Conv Stride Output Size (Q6):** `floor((H - K) / S) + 1`
- **ReLU & Conv2D Parameters (Q7):** `ReLU(z) = max(0, z)`, `Params = C_out * C_in * K * K + C_out`

---

## Getting Started

### Prerequisites

- Python 3.8+
- `numpy`

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/nour-hossam7/Signals-and-Systems-Project.git
   cd Signals-and-Systems-Project
   ```

2. **Create and activate a virtual environment (recommended):**

   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```

---

## Running & Verification

### Run the Assignment Script

Executes all 7 question verifications, prints all required outputs and written explanations, and asserts every official PDF test value:

```bash
python assignment.py
```

### Run the Automated Test Suite

Runs all **41 unit tests** in [`tests/test_assignment.py`](tests/test_assignment.py):

```bash
python -m unittest discover -s tests -v
```

---

## Team Division

| Member | Assigned Questions | Feature Branch | Status |
|---|---|---|---|
| **Person 1** | Question 1 — Convolution & Cross-Correlation | `feature/question-1` | Complete |
| **Person 2** | Question 2 — DTFT & Convolution Properties | `feature/question-2` | Complete |
| **Person 3** | Question 3 — DAC & Digital-Ramp ADC | `feature/question-3` | Complete |
| **Person 4** | Question 4 — Conv1D Dimensions & Step Response | `feature/question-4` | Complete |
| **Person 5** | Questions 5, 6, 7 — Laplacian Filters & 2D CNN | `feature/questions-5-6-7` | Complete |

See [`docs/team_division.md`](docs/team_division.md) for detailed per-member deliverables and [`CONTRIBUTING.md`](CONTRIBUTING.md) for collaboration standards.

---

## Submission Checklist

- [x] Single submission file named `assignment.py`
- [x] All 16 required functions implemented with exact names and parameter signatures
- [x] Plain-English comment directly above every function
- [x] Only Python standard library and `numpy` used
- [x] All official PDF test values and explanations verified (`python assignment.py`)
- [x] All 41 automated unit tests passing (`python -m unittest discover -s tests -v`)

---

## License

Developed for academic and educational use at the Egyptian Chinese University (ECU).
