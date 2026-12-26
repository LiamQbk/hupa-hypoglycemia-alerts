# Hypoglycemia alerts in free-living type 1 diabetes: analysis code

Code for the preregistered secondary analysis of the HUPA-UCM dataset (registration: osf.io/q78dh). It compares multimodal, glucose-only, trend, and fixed-threshold hypoglycemia alerts, relates nocturnal hypoglycemia to sleep, and calculates net benefit per patient.

## Data

No patient data or derived results are included. Download HUPA-UCM from Mendeley Data, doi:10.17632/3hbcscwz44.1, and follow the terms given there.

## Setup

Python 3.13. Package versions are in `requirements.txt`:

    pip install -r requirements.txt

Random seeds are fixed in the code.

## Order of runs

    mkdir -p cache res figs
    python prep.py "<HUPA-UCM Diabetes Dataset>" cache
    for job in main eqw gb all23 level2 carb12 trunc28 ref70 iob3 iob5 nomdi3 dst; do python run_h1.py cache res/$job.pkl $job; done
    python eval_h1.py cache res
    python run_h2.py cache res/h2.json
    python run_h3.py cache res
    python posthoc.py cache res
    python review1.py cache res
    python review2.py cache res
    python review3.py cache res
    python figs.py res figs

## Files

| File | Content |
|---|---|
| `hupa_io.py` | Readers for the raw Libre, Dexcom, Fitbit, and pump files (comments in Ukrainian) |
| `prep.py` | Clock corrections, 15-minute grid, nights, insulin and carbohydrates on board |
| `core.py` | Episodes, alerts, models, matching of false alerts |
| `run_h1.py`, `eval_h1.py` | Detection: primary and sensitivity analyses |
| `run_h2.py` | Sleep and behavior |
| `run_h3.py` | Net benefit in events and euros |
| `posthoc.py`, `review1.py`, `review2.py`, `review3.py` | Post hoc analyses, not registered |
| `figs.py` | Figures. Manuscript Figure 2 is the file `Koshovyi_Figure_3`; Figure 3 is `Koshovyi_Figure_2` |
| `OPERATIONALISATION.md` | Choices fixed before the models were scored |

The code was written with Claude (Anthropic) under the registered plan. It is not intended for clinical use.
