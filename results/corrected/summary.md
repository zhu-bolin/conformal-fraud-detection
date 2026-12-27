## Classifier

| test set | AUC-PR | AUC-ROC |
|---|---|---|
| test_same | 0.9188 | 0.9977 |
| test_shift | 0.8747 | 0.9974 |

## Conformal prediction (split seed 0)

| target | method | test set | coverage (all) | coverage (legit) | coverage (fraud) | review rate | empty sets | fraud caught or reviewed |
|---|---|---|---|---|---|---|---|---|
| 90% | standard | test_same | 0.901 | 0.906 | 0.039 | 0.000% | 9.898% | 0.039 |
| 90% | standard | test_shift | 0.894 | 0.897 | 0.028 | 0.000% | 10.592% | 0.028 |
| 90% | class_conditional | test_same | 0.901 | 0.901 | 0.881 | 0.000% | 9.776% | 0.881 |
| 90% | class_conditional | test_shift | 0.891 | 0.891 | 0.865 | 0.000% | 10.728% | 0.865 |
| 95% | standard | test_same | 0.950 | 0.955 | 0.133 | 0.000% | 4.969% | 0.133 |
| 95% | standard | test_shift | 0.949 | 0.952 | 0.100 | 0.000% | 5.118% | 0.100 |
| 95% | class_conditional | test_same | 0.950 | 0.950 | 0.931 | 0.000% | 4.562% | 0.931 |
| 95% | class_conditional | test_shift | 0.946 | 0.947 | 0.915 | 0.000% | 4.877% | 0.915 |
| 99% | standard | test_same | 0.990 | 0.994 | 0.411 | 0.000% | 0.952% | 0.411 |
| 99% | standard | test_shift | 0.991 | 0.993 | 0.367 | 0.000% | 0.919% | 0.367 |
| 99% | class_conditional | test_same | 0.990 | 0.990 | 0.976 | 1.436% | 0.000% | 0.976 |
| 99% | class_conditional | test_shift | 0.989 | 0.989 | 0.974 | 1.510% | 0.000% | 0.974 |

## Conformal prediction, mean ± sd over 50 random calibration / test_same splits

| target | method | test set | coverage (all) | coverage (legit) | coverage (fraud) | review rate | empty sets | fraud flagged | legit flagged |
|---|---|---|---|---|---|---|---|---|---|
| 90% | standard | test_same | 0.900 ± 0.001 | 0.905 ± 0.001 | 0.039 ± 0.004 | 0.00% ± 0.00% | 10.00% ± 0.10% | 0.039 ± 0.004 | 0.00% ± 0.00% |
| 90% | standard | test_shift | 0.893 ± 0.001 | 0.897 ± 0.001 | 0.027 ± 0.001 | 0.00% ± 0.00% | 10.66% ± 0.06% | 0.027 ± 0.001 | 0.00% ± 0.00% |
| 90% | class_conditional | test_same | 0.900 ± 0.001 | 0.900 ± 0.001 | 0.901 ± 0.011 | 0.00% ± 0.00% | 9.83% ± 0.11% | 0.901 ± 0.011 | 0.18% ± 0.02% |
| 90% | class_conditional | test_shift | 0.891 ± 0.001 | 0.891 ± 0.001 | 0.873 ± 0.004 | 0.00% ± 0.00% | 10.75% ± 0.06% | 0.873 ± 0.004 | 0.20% ± 0.02% |
| 95% | standard | test_same | 0.950 ± 0.001 | 0.955 ± 0.001 | 0.139 ± 0.008 | 0.00% ± 0.00% | 5.00% ± 0.05% | 0.139 ± 0.008 | 0.00% ± 0.00% |
| 95% | standard | test_shift | 0.949 ± 0.000 | 0.952 ± 0.000 | 0.100 ± 0.000 | 0.00% ± 0.00% | 5.13% ± 0.03% | 0.100 ± 0.000 | 0.00% ± 0.00% |
| 95% | class_conditional | test_same | 0.950 ± 0.001 | 0.950 ± 0.001 | 0.950 ± 0.011 | 0.00% ± 0.00% | 4.41% ± 0.13% | 0.950 ± 0.011 | 0.60% ± 0.11% |
| 95% | class_conditional | test_shift | 0.946 ± 0.000 | 0.946 ± 0.000 | 0.931 ± 0.009 | 0.00% ± 0.00% | 4.71% ± 0.13% | 0.931 ± 0.009 | 0.66% ± 0.12% |
| 99% | standard | test_same | 0.990 ± 0.000 | 0.993 ± 0.000 | 0.425 ± 0.011 | 0.00% ± 0.00% | 0.97% ± 0.03% | 0.425 ± 0.011 | 0.00% ± 0.00% |
| 99% | standard | test_shift | 0.990 ± 0.000 | 0.993 ± 0.000 | 0.366 ± 0.003 | 0.00% ± 0.00% | 0.93% ± 0.02% | 0.366 ± 0.003 | 0.00% ± 0.00% |
| 99% | class_conditional | test_same | 0.990 ± 0.000 | 0.990 ± 0.000 | 0.991 ± 0.004 | 3.78% ± 0.98% | 0.00% ± 0.00% | 0.969 ± 0.004 | 1.01% ± 0.03% |
| 99% | class_conditional | test_shift | 0.989 ± 0.000 | 0.989 ± 0.000 | 0.986 ± 0.004 | 4.02% ± 1.06% | 0.00% ± 0.00% | 0.953 ± 0.001 | 1.12% ± 0.02% |
