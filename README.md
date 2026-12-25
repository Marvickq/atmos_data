
# Spatiotemporal Atmospheric Modelling with KroneckerNormal

## Overview

Atmospheric temperature fields exhibit complex spatial and temporal
dependencies. Temperature observations at nearby geographic locations
and successive time steps may be correlated due to underlying
atmospheric processes.

Modelling these dependencies using multivariate Gaussian distributions
requires covariance structures that capture relationships across both
space and time. As the number of observations increases, constructing
and manipulating a dense covariance matrix becomes computationally
expensive.

This research explores the use of PyMC's `KroneckerNormal` distribution
for structured probabilistic modelling of gridded atmospheric
temperature observations.

The study combines real-world NetCDF temperature data with controlled
covariance configurations to investigate the numerical behaviour of
analytical gradients, particularly when covariance factors contain
repeated eigenvalues.

## Research Objective

The primary objective is to evaluate the numerical reliability of
Kronecker-structured Gaussian inference in a spatiotemporal setting.

The study investigates whether a custom analytical pullback can
produce finite and numerically accurate gradients under repeated-
eigenvalue conditions, while supporting gradient-based Bayesian
inference.

## 1. Scientific Motivation

### 1.1. Atmospheric Spatiotemporal Dependencies

Atmospheric temperature is a multidimensional physical variable
that evolves across geographic space and time.

Two important forms of dependence motivate this investigation:

- **Spatial dependence:** Temperature observations at nearby
  geographic locations may exhibit similar behaviour.
- **Temporal dependence:** Temperature observations at successive
  time steps may be correlated.
- **Joint dependence:** The temperature field reflects relationships
  across both spatial and temporal dimensions.

A probabilistic model must represent these dependencies while
maintaining computationally tractable covariance operations.

### 1.2. Kronecker-Structured Gaussian Modelling

A separable covariance model represents spatial and temporal
dependencies using smaller covariance factors.

For this experiment:

| Dimension | Size |
|---|---:|
| Latitude points | 5 |
| Longitude points | 5 |
| Spatial locations | 25 |
| Time steps | 28 |
| Total observations | 700 |
| Full covariance matrix | 700 × 700 |

Rather than treating the covariance as a single dense matrix,
KroneckerNormal exploits its factorized structure.

This makes atmospheric temperature fields a useful application
for investigating structured Gaussian likelihoods and their
differentiation behaviour.

### 1.3. Numerical Challenges

Although Kronecker structure reduces the need for dense covariance
operations, numerical stability remains important for gradient-based
Bayesian inference.

Eigendecomposition-based differentiation can become unstable when
covariance factors contain repeated eigenvalues, because the
corresponding eigenvectors are not uniquely determined.

Such instability can produce non-finite gradients and prevent
gradient-based sampling from proceeding.

This study investigates an analytical differentiation approach
that avoids differentiating through eigenvectors while retaining
the Kronecker structure.

## 2. Experimental Objectives

- Model gridded atmospheric temperature observations using
  Kronecker-structured Gaussian covariance factors.
- Investigate gradient behaviour under controlled repeated-
  eigenvalue conditions.
- Compare analytical gradients against numerical finite
  differences.
- Evaluate gradient-based posterior sampling using NUTS.
- Assess compatibility with Numba-compiled execution.
- Examine the numerical behaviour of the matrix-free
  analytical pullback.

<img width="1672" height="941" alt="Atmospheric Data Validation Pipeline (1)" src="https://github.com/user-attachments/assets/603dd6b0-8b96-446d-906f-f112d53786b6" />



## 3. Dataset

The experiment uses gridded atmospheric temperature observations
stored in NetCDF format.

| Property | Configuration |
|---|---|
| Data format | NetCDF |
| Variable | `air` |
| Time steps | 28 |
| Latitude points | 5 |
| Longitude points | 5 |
| Spatial locations | 25 |
| Total observations | 700 |
| Temperature conversion | Kelvin to Celsius |

### Data preprocessing

The original temperature field is subset along its temporal and
spatial dimensions.

```python
data = ds["air"].isel(
    time=slice(0, 28),
    lat=slice(0, 5),
    lon=slice(0, 5)
) - 273.15
```

The resulting temperature tensor has shape:

```text
(time, latitude, longitude) = (28, 5, 5)
```

The spatial dimensions are flattened to obtain a
25 × 28 spatial-temporal temperature matrix for the experiment.

## 4. Mathematical Formulation

The KroneckerNormal model represents the covariance structure
using spatial and temporal covariance factors with independent
observation noise.

### 4.1. Covariance Structure

```text
K = K_spatial ⊗ K_temporal + σ²I
```

Where:

- **K_spatial** — Spatial covariance matrix.
- **K_temporal** — Temporal covariance matrix.
- **⊗** — Kronecker product.
- **σ²** — Observation noise variance.
- **I** — Identity matrix.

### 4.2. Covariance Dimensions

The atmospheric dataset contains 25 spatial locations
and 28 time steps, resulting in 700 observations.

| Component | Dimensions |
|---|---:|
| Spatial covariance | 25 × 25 |
| Temporal covariance | 28 × 28 |
| Full covariance | 700 × 700 |

### 4.3. Computational Structure

```text
Spatial Covariance       Temporal Covariance
    (25 × 25)                (28 × 28)
        │                        │
        └───────────┬────────────┘
                    │
             Kronecker Product
                    │
                    ▼
           Full Covariance Matrix
                (700 × 700)
```

The structured representation avoids explicitly constructing
the full covariance matrix during analytical gradient evaluation.

### 4.4. Repeated-Eigenvalue Configuration

To test the numerically problematic eigenvalue regime,
the spatial covariance factor is deliberately configured as:

```text
K_spatial = a × I₂₅
```

At `a = 1`, all 25 spatial eigenvalues are identical.

This controlled configuration evaluates whether the custom
analytical pullback produces finite gradients that agree
with numerical finite differences.
## 5. Architectural Change
<img width="1671" height="941" alt="KroneckerNormal Analytical Differentiation Pipeline" src="https://github.com/user-attachments/assets/6757a524-33fc-41cc-961f-0757c8a50d13" />
The proposed implementation replaces unstable differentiation
through eigendecomposition with a custom analytical pullback.

### Previous Architecture

The previous differentiation path relies on automatic
differentiation through `eigh`, which can produce NaN gradients
when covariance factors contain repeated eigenvalues.

### Proposed Architecture

The custom analytical pullback avoids differentiating through
eigenvectors while preserving matrix-free Kronecker operations.


## 6. Experimental Methodology

### Experiment A — Repeated Eigenvalue Validation

A controlled covariance configuration is used to reproduce the
numerically problematic eigenvalue regime.

The spatial covariance is constructed with repeated eigenvalues.

The analytical gradient is evaluated and compared against a
central finite-difference approximation.

\[
f'(x) \approx
\frac{f(x+h)-f(x-h)}{2h}
\]

This tests whether the custom pullback produces a finite and
numerically consistent gradient at the repeated-eigenvalue point.

### Experiment B — Numerical Gradient Agreement

The analytical derivative is compared with the numerical
derivative of the log-probability.

Validation criteria:

- Gradient is finite.
- Analytical and numerical derivatives agree within tolerance.
- The log-probability remains evaluable.

### Experiment C — Numba Backend Compatibility

The gradient computation is compiled using the Numba
`fast_run` execution mode.

This checks compatibility of the tested computation with the
compiled backend.

### Experiment D — NUTS Sampling

The model is sampled using the No-U-Turn Sampler (NUTS).

The experiment evaluates whether gradient-based inference can
proceed without numerical failures in the tested configuration.

## 7. Experimental Results

### Gradient validation

| Metric | Result |
|---|---:|
| Analytical gradient | -5.734447579704462 |
| Numerical gradient | -5.7344475806075925 |
| Absolute difference | 9.03 × 10⁻¹⁰ |
| Finite gradient | PASS |
| Numerical agreement | PASS |
| Numba fast_run | PASS |

### NUTS sampling

| Experiment | Draws | Divergences |
|---|---:|---:|
| Standard initialization | 100 | 0 |
| Repeated-eigenvalue initialization | 50 | 0 |

These results support numerical correctness for the tested
configuration.

## 8. Reproducibility

### Environment

- Python 3.13
- PyMC PR #8726
- PyMC commit: `071cca991`
- PyTensor 3.4.1
- Google Colab

### Running the experiment

1. Open the validation notebook in Google Colab.
2. Install the dependencies specified in the notebook.
3. Obtain the atmospheric NetCDF dataset.
4. Update the dataset path if required.
5. Execute all cells sequentially.
6. Inspect the gradient comparison and sampling results.

The notebook contains the complete experimental workflow.

## 9. Repository Structure

```text
pymc-kronecker-validation/
├── README.md
├── KroneckerNormal_Atmospheric_Validation.ipynb
├── requirements.txt
├── .gitignore
└── assets/
    ├── architecture.png
    └── gradient-validation.png
```

## 10. Limitations

- The atmospheric observations are real, but the covariance
  configuration is deliberately controlled to exercise the
  repeated-eigenvalue condition.
- The tested dataset is a small spatial-temporal subset.
- Zero divergences in a short sampling run do not establish
  general posterior convergence.


## 11. Related Work

- [PyMC](https://github.com/pymc-devs/pymc)
- [Issue #8622](https://github.com/pymc-devs/pymc/issues/8622)
- [PR #8726](https://github.com/pymc-devs/pymc/pull/8726)
- [PyTensor](https://github.com/pymc-devs/pytensor)

## 12. Conclusion

The atmospheric-data experiment provides supporting numerical
evidence for the custom analytical pullback introduced in
KroneckerNormal.

Under the tested repeated-eigenvalue configuration, the
analytical gradient agrees closely with finite differences,
remains finite, and supports the tested Numba and NUTS workflows.
