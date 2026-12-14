| Judge | AUC | Accuracy | Bumps found | False alarms | Z error at peak (mean ± spread) | ms / histo |
| --- | --- | --- | --- | --- | --- | --- |
| J1 | 0.895 | 84.5% | 75.7% | 6.8% | -0.01 ± 0.77 | 0.04 |
| J2 | 0.901 | 85.3% | 75.8% | 5.3% | -0.09 ± 0.58 | 0.02 |
| J3 | 0.899 | 85.2% | 75.5% | 5.3% | -0.15 ± 0.62 | 0.32 |
| J4 | 0.900 | 85.2% | 75.7% | 5.4% | -0.08 ± 0.59 | 0.10 |
| J5 | 0.891 | 84.3% | 75.1% | 6.7% | -0.09 ± 0.82 | 0.10 |
| J6 | 0.896 | 84.9% | 73.9% | 4.2% | -0.22 ± 0.73 | 0.29 |
| S_poly | 0.830 | 78.9% | 63.6% | 6.0% | -1.79 ± 1.69 | 0.28 |
| S_gp | 0.764 | 73.5% | 57.8% | 10.9% | -2.30 ± 2.19 | 0.28 |
| oracle | 0.921 | 87.1% | 78.4% | 4.3% | +0.00 ± 0.00 | — |
| meta_judge | 0.902 | 85.3% | 74.5% | 4.1% | — | — |
| meta_judge_simple | 0.902 | 85.2% | 74.4% | 4.1% | — | — |
| judges_average | 0.898 | 85.0% | 76.1% | 6.3% | — | — |

Meta-judge: rich (cross-validated AUC on the selection set: simple 0.8999, rich 0.9001, boosted 0.9000)

Weights of the simple meta-judge (standardized features):

- J1:Zmax: 0.227
- J1:position: -0.036
- J1:width: 0.02
- J2:Zmax: 0.89
- J2:position: 0.016
- J2:width: 0.069
- J3:Zmax: 1.715
- J3:position: -0.046
- J3:width: -0.036
- J4:Zmax: 1.434
- J4:position: -0.033
- J4:width: 0.048
- J5:Zmax: -0.345
- J5:position: 0.016
- J5:width: -0.01
- J6:Zmax: 1.113
- J6:position: 0.037
- J6:width: 0.004
- S_poly:Zmax: -0.622
- S_poly:position: 0.034
- S_poly:width: -0.076
- S_gp:Zmax: -0.095
- S_gp:position: 0.001
- S_gp:width: -0.003
- agreement: -0.085
