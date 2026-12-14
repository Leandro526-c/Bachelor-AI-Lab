| Judge | AUC | Accuracy | Bumps found | False alarms | Z error at peak (mean ± spread) | ms / histo |
| --- | --- | --- | --- | --- | --- | --- |
| J1 | 0.882 | 83.2% | 74.1% | 7.9% | -0.08 ± 0.91 | 0.04 |
| J2 | 0.888 | 84.1% | 74.3% | 6.1% | -0.15 ± 0.76 | 0.02 |
| J3 | 0.887 | 84.0% | 74.5% | 6.6% | -0.24 ± 0.85 | 0.32 |
| J4 | 0.886 | 83.9% | 73.6% | 6.0% | -0.17 ± 0.82 | 0.11 |
| J5 | 0.877 | 82.9% | 73.1% | 7.5% | -0.17 ± 0.99 | 0.10 |
| J6 | 0.882 | 83.5% | 73.5% | 6.7% | -0.31 ± 0.95 | 0.29 |
| S_poly | 0.793 | 75.7% | 64.4% | 13.2% | -1.78 ± 1.91 | 0.28 |
| S_gp | 0.744 | 72.0% | 52.1% | 8.4% | -2.45 ± 2.19 | 0.28 |
| oracle | 0.918 | 86.8% | 77.3% | 3.8% | +0.00 ± 0.00 | — |
| meta_judge | 0.891 | 84.3% | 73.3% | 4.9% | — | — |
| meta_judge_simple | 0.890 | 84.3% | 73.1% | 4.7% | — | — |
| judges_average | 0.886 | 83.6% | 73.4% | 6.2% | — | — |

Meta-judge: rich (cross-validated AUC on the selection set: simple 0.8843, rich 0.8845, boosted 0.8840)

Weights of the simple meta-judge (standardized features):

- J1:Zmax: 0.453
- J1:position: -0.002
- J1:width: -0.004
- J2:Zmax: 0.826
- J2:position: -0.11
- J2:width: 0.049
- J3:Zmax: 1.718
- J3:position: -0.012
- J3:width: -0.041
- J4:Zmax: 0.585
- J4:position: 0.043
- J4:width: 0.036
- J5:Zmax: -0.138
- J5:position: 0.002
- J5:width: 0.03
- J6:Zmax: 0.5
- J6:position: 0.058
- J6:width: 0.013
- S_poly:Zmax: 0.055
- S_poly:position: 0.028
- S_poly:width: -0.08
- S_gp:Zmax: -0.132
- S_gp:position: 0.03
- S_gp:width: -0.039
- agreement: -0.132
