
# Signals and Systems Project

## Overview

This repository contains the Python implementation of the
Signals and Systems course project at the Egyptian Chinese University (ECU).

The project covers fundamental concepts from Topics 2, 3, 4, and 5,
including signal processing, Fourier analysis, digital conversion,
and convolutional neural network operations.

## Project Objectives

- Implement discrete-time convolution and cross-correlation.
- Calculate the Discrete-Time Fourier Transform (DTFT).
- Understand Digital-to-Analog and Analog-to-Digital conversion.
- Calculate CNN output dimensions and receptive fields.
- Implement Laplacian edge detection filters.
- Apply 2D convolution and ReLU activation.
- Calculate CNN layer parameters.

## Technologies

- Python 3
- NumPy
- Git and GitHub

## Project Structure

```text
Signals-and-Systems-Project/
├── assignment.py
├── tests/
│   └── test_assignment.py
├── docs/
│   ├── project_requirements.md
│   ├── team_division.md
│   └── formulas_reference.md
├── README.md
├── CONTRIBUTING.md
├── requirements.txt
├── .gitignore
└── .editorconfig
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/nour-hossam7/Signals-and-Systems-Project.git
cd Signals-and-Systems-Project
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Running the Project

```bash
python assignment.py
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Project Questions

| Question | Topic |
|---|---|
| Q1 | Convolution and Cross-Correlation |
| Q2 | Fourier Transform and Convolution Properties |
| Q3 | DAC and ADC |
| Q4 | CNN Output Length and Step Response |
| Q5 | Laplacian Filter - 4 Neighbours |
| Q6 | Laplacian Filter - 8 Neighbours |
| Q7 | 2D CNN Layer and ReLU |

## Team Collaboration

The project is developed collaboratively by a team of five members.

Each member is responsible for a specific set of questions.
Development takes place through feature branches and Pull Requests.

See [CONTRIBUTING.md](CONTRIBUTING.md) for collaboration guidelines.

## Academic Context

Course: Signals and Systems  
University: Egyptian Chinese University (ECU)  
Instructor: Dr. Mahmoud Ahmed Shawky Ahmed

## License

This project is developed for academic and educational purposes.
