# cAMP figure reproduction package

This archive contains the analysis scripts, numerical model code, required input data, and parameter summary for Figures 1–7 and Supplementary Figures S1–S2. It contains no manuscript text, figure captions, or Word documents.

## Requirements

Python 3.12 is recommended. Install dependencies with:

```bash
python -m pip install -r requirements.txt
```

## Rebuild all figures

From this directory run:

```bash
python run_all.py --all
```

To rebuild selected figures, for example Figures 1, 3, and 7 plus Supplementary Figure S2:

```bash
python run_all.py --items 1 3 7 s2
```

Each run writes numerical outputs beneath the corresponding figure folder and exports the figure files into that folder’s `figures/` subdirectory. Model inputs are documented in `parameters/figure_parameters.csv` and are also set in the individual calculation scripts. Figure 4 includes the archived finite-cell source data required to reproduce its comparison.
