# Star Kingdom: Infrastructure Risk Prediction & Optimization

**An end-to-end machine learning and decision optimization project**

A predictive analytics project that combines pipeline failure probabilities, conditional repair costs, and spatial construction planning to develop a **25-year infrastructure replacement strategy** under a fixed annual budget.

This repository preserves the original seven-member academic team project and presents my independent end-to-end reconstruction, including additional model experiments, diagnostic analysis, and a complete replacement-planning simulation.

**[Explore the full project notebook →](master_pipeline/full_pipeline.ipynb)**

## Results at a Glance

| Network and planning scope                             | Results from the independent reconstruction |
| :----------------------------------------------------- | ------------------------------------------: |
| Original pipe segments                                 |                                      43,039 |
| Historical leak events (2019-2026)                     |                                      14,113 |
| Planning horizon                                       |                                   2027-2051 |
| Annual construction budget                             |                                 $10 million |
| Selected work units                                    |                                      24,415 |
| Original iron pipes not covered by selected work units |                                           0 |
| Remaining iron pipes at the end of simulation          |                                           0 |
| Duplicate work-unit center IDs                         |                                           0 |
| Annual budget violations in the local simulation       |                                        None |
| Total simulated construction expenditure (25 years)    |                             $190.28 million |
| Final unused construction budget                       |                              $59.72 million |

_The results above are from the corrected independent planning simulation (Submission 02), not official competition scores. Total construction expenditure includes the four explicitly simulated years (2027-2030) and the remaining annual loop (2031-2051). The local budget and coverage checks do not substitute for an official evaluator run with future leak events._

## Project Overview

The course challenge concerns a natural gas network consisting of iron, copper, brass, and polyurethane pipes. All remaining iron pipes must be replaced with polyurethane during the 25-year planning period, with an annual construction budget of $10 million and unused funds carried forward.

Replacement is organized into circular work areas. A circle may cover multiple pipes, and both its location and radius affect construction costs. The objective is to reduce combined construction and future leak repair costs while completing the required replacements.

The problem combines three related tasks:

- **Predictive modeling:** estimate the annual probability of a first recorded leak for each at-risk pipe.
- **Conditional cost estimation:** predict the repair cost if a leak occurs.
- **Decision optimization:** use estimated financial risk to prioritize spatial work units and construct a feasible annual replacement schedule.

## End-to-End Workflow

```mermaid
flowchart TD
    A["Historical pipe attributes and leak events"] --> B["EDA, data validation and feature engineering"]
    B --> C["First-leak probability models"]
    B --> D["Conditional leak cost regression"]
    C --> E["Expected financial loss"]
    D --> E
    E --> F["Spatial candidate generation and cost evaluation"]
    F --> G["Two-phase annual replacement planner"]
    G --> H["Update network state and carry over unused budget"]
    H --> G
    H --> I["25-year simulation and validation"]
```

The full notebook follows the workflow from original data exploration to export of the corrected annual plan, including intermediate experiments and the construction-cost audit.

## Exploratory Data Analysis

### Spatial Structure of the Network

<p align="center">
  <img src="results/master_pipeline/figures/pipe_network_map.png" width="48%" alt="Star Kingdom pipe network geometry">
  <img src="results/master_pipeline/figures/pipe_network_by_material.png" width="48%" alt="Star Kingdom pipe network colored by material">
</p>

The network is represented by pipe endpoints in metres. Spatial visualizations provide context for pipe lengths, midpoint coordinates, neighboring segments, and the circular work units used in the replacement strategy.

### Installation Cohorts and Historical Leaks

<p align="center">
  <img src="results/master_pipeline/figures/installation_cohorts.png" width="48%" alt="Pipe segments installed by year">
  <img src="results/master_pipeline/figures/leak_cohorts.png" width="48%" alt="Historical recorded leak proportion by installation year">
</p>

Installation activity is concentrated in particular cohorts, and recorded leak proportions vary considerably between installation years. These patterns motivate the use of age and material features rather than assuming a simple relationship between age and failure risk. Recorded leak proportions are descriptive historical fractions, not annual hazard rates.

### Leak Cost Severity

<p align="center">
  <img src="results/master_pipeline/figures/log_cost_distribution.png" width="48%" alt="Historical leak cost distribution with logarithmic bins">
  <img src="results/master_pipeline/figures/surface_cost_medians.png" width="48%" alt="Median historical leak cost by surface type">
</p>

Repair costs are strongly right-skewed and vary by surface type. This motivates a separate conditional cost model and careful assessment of aggregate cost bias, in addition to individual-event prediction error.

The notebook regenerates all ten EDA figures, including pipe length, material composition, and wrought-iron cohort analysis.

## Machine Learning and Statistical Validation

### 1. First-Leak Probability

The physical network is transformed into a pipe-year risk set, with observations retained until the first recorded leak or the end of the historical observation period. Features include pipe age, length, material, surface, midpoint coordinates, and calendar year.

Logistic regression is used as a baseline. XGBoost, CatBoost, and LightGBM are evaluated with **expanding-window temporal validation**, training on historical years and testing on the subsequent unseen year.

| Training period | Held-out year |
| :-------------- | :------------ |
| 2019-2022       | 2023          |
| 2019-2023       | 2024          |
| 2019-2024       | 2025          |
| 2019-2025       | 2026          |

**Pooled out-of-fold results - 138,865 pipe-years, 8,586 observed leaks**

| Model                 |   PR-AUC\* ↑ |    ROC-AUC ↑ | Brier score ↓ |
| :-------------------- | -----------: | -----------: | ------------: |
| XGBoost               |     0.375631 |     0.865155 |  **0.043794** |
| CatBoost              |     0.378810 | **0.876201** |      0.045390 |
| LightGBM              |     0.372115 |     0.863699 |      0.043891 |
| Equal-weight ensemble | **0.380553** |     0.871555 |      0.043825 |

_PR-AUC is reported using average precision._

The ensemble is selected for its strongest average precision among the compared boosting models, with comparable probability error. A temporal probability-calibration experiment reduces the Brier score to 0.043710, while slightly reducing average precision.

A separate spatial-history experiment uses KD-tree neighbor queries to count previous leaks within 25 m, 50 m, and 100 m. The features are evaluated on an identical observation set, using only earlier leak records. They improve ROC-AUC slightly but do not improve average precision or Brier score, so they are not retained in the final ensemble.

### 2. Conditional Leak Cost Prediction

Linear regression and XGBoost regression are evaluated using raw and log-transformed costs, including a smearing correction for retransformation bias.

The independent reconstruction retains a calibrated, nonnegative global linear cost model for its balance of prediction error and aggregate financial accuracy. Its pooled event-level cost prediction differs from the observed total by approximately **+2.50%** on the historical validation period.

When direct calendar-year extrapolation produces an excessive number of zero-valued cost estimates, a fixed-year prediction policy is tested. Future cost estimates hold the calendar-year input at the final observed year while allowing pipe age to advance. This is an extrapolation-control heuristic, not a forecast of inflation.

### 3. Integrated Financial Risk

For each at-risk pipe and planning year, expected financial loss is estimated as:

```math
E[\mathrm{Loss}] =
P(\mathrm{Leak}) \times E[\mathrm{Cost} \mid \mathrm{Leak}]
```

This estimate links classification and regression to construction prioritization. In historical validation, the integrated calibrated expected loss underestimates actual aggregate losses by approximately 17.6%, highlighting the need for caution in interpreting financial forecasts.

## Spatial Replacement Optimization

The planner uses circular candidate work units centered at the midpoints of remaining iron pipes. A straight pipe is considered covered only when both endpoints lie inside a circle.

Construction cost follows the corrected course rule:

```text
Cost = 100 + surface_rate × area^0.85 + 200 × unreplaced_length
```

The surface rate is the sum across distinct surface types represented by fully contained pipes. Only currently non-polyurethane pipe length contributes to the replacement-length term.

The planning algorithm follows two phases:

1. **Economic replacement:** prioritize feasible candidates with a benefit-cost ratio greater than one.
2. **Mandatory replacement:** select additional feasible work units to meet the cumulative iron-replacement target.

After each accepted work unit, the material state and remaining replacement lengths are updated. The next annual iteration updates pipe ages, reruns risk predictions for the surviving network, and carries unused funds into the new budget.

### Construction Cost Audit

The first baseline used the surface classification of the center pipe when estimating construction costs. A subsequent audit identified work units containing multiple surface types. The evaluator was corrected to sum the distinct covered surface rates, round costs to cents, and regenerate the schedule from the initial 2027 network.

Both the initial baseline and corrected version are documented to make the development and validation process transparent.

The final corrected plan contains 25 annual schedules with zero remaining iron pipes in the simulated endpoint. The planner is a greedy heuristic, not a globally optimal solution or an independent replay of the official ordered-CSV evaluator.

## Repository Structure

```text
star-kingdom-infrastructure-project/
├── README.md
├── requirements.txt
├── data/                            # Original course-provided inputs, when available
├── master_pipeline/
│   └── full_pipeline.ipynb          # Independent, documented end-to-end reconstruction
├── results/
│   └── master_pipeline/
│       └── figures/                 # Regenerable exploratory figures
└── team_project/                    # Historical collaborative work
    ├── docs/
    ├── feature_engineering/
    ├── notebooks/                   # Individual contributions and shared experiments
    ├── reports/
    ├── src/
    ├── submissions/
    └── tests/
```

The [master notebook](master_pipeline/full_pipeline.ipynb) is the primary entry point. The team-project folder preserves historical contributions and experiments; older code may require its original directory layout or path adjustments.

## Reproducibility

**Tools:** Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, CatBoost, LightGBM, Matplotlib, Jupyter, Git.

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

The notebook expects the course-provided `pipes.csv` and historical leak/cost file `train.csv` in the root `data/` directory. Authorized access to the original inputs is required to reproduce the results.

Open [full_pipeline.ipynb](master_pipeline/full_pipeline.ipynb) using Jupyter or VS Code. Execute cells in order to regenerate the analysis. The EDA figures are saved under `results/master_pipeline/figures/`, while the generated simulation and submission CSVs remain local outputs.

The latest local notebook run completed all code cells. The logistic-regression baseline issued a convergence warning, which is retained as an experimental limitation.

## Limitations and Next Steps

- Four annual holdout periods provide historical validation, but do not establish accuracy across the full 25-year horizon.
- Rare high-cost events and distribution shift make expected financial losses uncertain.
- The fixed-year cost policy controls extrapolation rather than modeling future price changes.
- The local deterministic simulation does not reproduce realized future leak events or their effect on material state. The official ordered-work-unit evaluator is needed to establish the actual competition score.
- Fixed-radius candidates and greedy selection restrict the optimization search space; alternative geometry and scheduling policies could improve results.

## My Contributions & Acknowledgments

This project originated as a seven-member academic team project. My contributions included organizing the leak-prediction and cost-estimation workstreams, developing XGBoost leak-prediction experiments, integrating risk and cost predictions, and contributing to the replacement-planning methodology.

I independently consolidated the fragmented workflows into the full pipeline presented here, evaluated additional modeling alternatives, investigated temporal calibration and cost extrapolation, and documented the iterative construction-cost audit and annual planning process.

The historical team archive preserves the original contributors' work and attribution. The independent reconstruction is distinct from the team's final competition submissions.

**Acknowledgment:** STAT 440 course team and project collaborators, Simon Fraser University.
