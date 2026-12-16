## Classifier

| test set | AUC-PR | AUC-ROC |
|---|---|---|
| test_same | 0.9188 | 0.9977 |
| test_shift | 0.8747 | 0.9974 |

## Conformal prediction (split seed 0)

| target | method | test set | coverage (all) | coverage (legit) | coverage (fraud) | review rate | empty sets | fraud caught or reviewed |
|---|---|---|---|---|---|---|---|---|
| 90% | standard | test_same | 0.901 | 0.906 | 0.039 | 0.000% | 9.897% | 0.039 |
| 90% | standard | test_shift | 0.894 | 0.897 | 0.028 | 0.000% | 10.591% | 0.028 |
| 90% | class_conditional | test_same | 0.901 | 0.901 | 0.883 | 0.000% | 9.771% | 0.883 |
| 90% | class_conditional | test_shift | 0.891 | 0.891 | 0.867 | 0.000% | 10.721% | 0.867 |
| 95% | standard | test_same | 0.950 | 0.955 | 0.133 | 0.000% | 4.969% | 0.133 |
| 95% | standard | test_shift | 0.949 | 0.952 | 0.100 | 0.000% | 5.118% | 0.100 |
| 95% | class_conditional | test_same | 0.950 | 0.950 | 0.933 | 0.000% | 4.556% | 0.933 |
| 95% | class_conditional | test_shift | 0.946 | 0.947 | 0.915 | 0.000% | 4.870% | 0.915 |
| 99% | standard | test_same | 0.990 | 0.994 | 0.411 | 0.000% | 0.952% | 0.411 |
| 99% | standard | test_shift | 0.991 | 0.993 | 0.368 | 0.000% | 0.919% | 0.368 |
| 99% | class_conditional | test_same | 0.990 | 0.990 | 0.978 | 1.544% | 0.000% | 0.978 |
| 99% | class_conditional | test_shift | 0.989 | 0.989 | 0.975 | 1.637% | 0.000% | 0.975 |

## Conformal prediction, mean ± sd over 50 random calibration / test_same splits

| target | method | test set | coverage (all) | coverage (legit) | coverage (fraud) | review rate | empty sets |
|---|---|---|---|---|---|---|---|
| 90% | standard | test_same | 0.900 ± 0.001 | 0.905 ± 0.001 | 0.039 ± 0.004 | 0.00% ± 0.00% | 10.00% ± 0.10% |
| 90% | standard | test_shift | 0.893 ± 0.001 | 0.897 ± 0.001 | 0.027 ± 0.001 | 0.00% ± 0.00% | 10.66% ± 0.06% |
| 90% | class_conditional | test_same | 0.900 ± 0.001 | 0.900 ± 0.001 | 0.902 ± 0.012 | 0.00% ± 0.00% | 9.83% ± 0.11% |
| 90% | class_conditional | test_shift | 0.891 ± 0.001 | 0.891 ± 0.001 | 0.874 ± 0.004 | 0.00% ± 0.00% | 10.74% ± 0.06% |
| 95% | standard | test_same | 0.950 ± 0.001 | 0.955 ± 0.001 | 0.139 ± 0.008 | 0.00% ± 0.00% | 5.00% ± 0.05% |
| 95% | standard | test_shift | 0.949 ± 0.000 | 0.952 ± 0.000 | 0.100 ± 0.000 | 0.00% ± 0.00% | 5.13% ± 0.03% |
| 95% | class_conditional | test_same | 0.950 ± 0.001 | 0.950 ± 0.001 | 0.951 ± 0.011 | 0.00% ± 0.00% | 4.40% ± 0.13% |
| 95% | class_conditional | test_shift | 0.946 ± 0.000 | 0.946 ± 0.000 | 0.932 ± 0.009 | 0.00% ± 0.00% | 4.69% ± 0.13% |
| 99% | standard | test_same | 0.990 ± 0.000 | 0.993 ± 0.000 | 0.425 ± 0.011 | 0.00% ± 0.00% | 0.97% ± 0.03% |
| 99% | standard | test_shift | 0.990 ± 0.000 | 0.993 ± 0.000 | 0.366 ± 0.003 | 0.00% ± 0.00% | 0.93% ± 0.02% |
| 99% | class_conditional | test_same | 0.990 ± 0.000 | 0.990 ± 0.000 | 0.991 ± 0.004 | 4.14% ± 1.08% | 0.00% ± 0.00% |
| 99% | class_conditional | test_shift | 0.989 ± 0.000 | 0.989 ± 0.000 | 0.988 ± 0.004 | 4.40% ± 1.17% | 0.00% ± 0.00% |
