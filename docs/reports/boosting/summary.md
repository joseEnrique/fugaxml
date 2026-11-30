
### sgbr.csv

| algo | data set | rows | metric | fugaxml | CapyMOA | seeds | verdict | time ours (s) | time CapyMOA (s) | identical preds |
|---|---|---|---|---|---|---|---|---|---|---|
| sgbr | linear | 20000 | rmse | 0.2895 ± 0.0458 | 0.3368 ± 0.0366 | 5 | better | 2.13 | 8.01 | 0.000 |
| sgbr | linear | 20000 | r2 | 0.9821 ± 0.0061 | 0.9760 ± 0.0054 | 5 | better | 2.13 | 8.01 | 0.000 |
| sgbr | friedman | 20000 | rmse | 1.4894 ± 0.0345 | 1.7737 ± 0.0239 | 5 | better | 3.66 | 11.98 | 0.000 |
| sgbr | friedman | 20000 | r2 | 0.9105 ± 0.0048 | 0.8731 ± 0.0036 | 5 | better | 3.66 | 11.98 | 0.000 |
| sgbr | drift | 20000 | rmse | 1.8009 ± 0.0499 | 2.0993 ± 0.0184 | 5 | better | 3.67 | 11.71 | 0.000 |
| sgbr | drift | 20000 | r2 | 0.8697 ± 0.0081 | 0.8232 ± 0.0023 | 5 | better | 3.67 | 11.71 | 0.000 |

### sgbt.csv

| algo | data set | rows | metric | fugaxml | CapyMOA | seeds | verdict | time ours (s) | time CapyMOA (s) | identical preds |
|---|---|---|---|---|---|---|---|---|---|---|
| sgbt | sea | 20000 | accuracy | 86.7990 ± 0.0880 | 86.5660 ± 0.0702 | 5 | better | 2.13 | 7.46 | 0.979 |
| sgbt | sea | 20000 | kappa | 70.2274 ± 0.2104 | 69.7065 ± 0.1680 | 5 | better | 2.13 | 7.46 | 0.979 |
| sgbt | electricity | 20000 | accuracy | 90.0090 ± 0.1235 | 89.8960 ± 0.1067 | 5 | better | 2.55 | 11.31 | 0.975 |
| sgbt | electricity | 20000 | kappa | 79.6565 ± 0.2535 | 79.4143 ± 0.2201 | 5 | better | 2.55 | 11.31 | 0.975 |
| sgbt | rbf20 | 3000 | accuracy | 88.0933 ± 0.3782 | 88.3000 ± 0.4130 | 5 | worse | 3.02 | 10.23 | 0.962 |
| sgbt | rbf20 | 3000 | kappa | 83.7826 ± 0.5233 | 84.0545 ± 0.5721 | 5 | worse | 3.02 | 10.23 | 0.962 |
| sgbt | covtype | 3000 | accuracy | 76.7067 ± 0.5708 | 76.4000 ± 0.3923 | 5 | better | 2.96 | 11.45 | 0.913 |
| sgbt | covtype | 3000 | kappa | 70.4931 ± 0.7152 | 70.0624 ± 0.5162 | 5 | better | 2.96 | 11.45 | 0.913 |
| sgbt | airlines | 3000 | accuracy | 72.7733 ± 0.1553 | 72.8733 ± 0.1673 | 5 | worse | 2.97 | 23.79 | 0.984 |
| sgbt | airlines | 3000 | kappa | 3.8976 ± 0.8100 | 3.2290 ± 0.5771 | 5 | better | 2.97 | 23.79 | 0.984 |

### sgbt10.csv

| algo | data set | rows | metric | fugaxml | CapyMOA | seeds | verdict | time ours (s) | time CapyMOA (s) | identical preds |
|---|---|---|---|---|---|---|---|---|---|---|
| sgbt10 | rbf20 | 20000 | accuracy | 96.9280 ± 0.2416 | 96.9980 ± 0.3747 | 10 | worse | 4.81 | 17.35 | 0.975 |
| sgbt10 | rbf20 | 20000 | kappa | 95.8585 ± 0.3256 | 95.9521 ± 0.5051 | 10 | worse | 4.81 | 17.35 | 0.975 |
| sgbt10 | sea | 20000 | accuracy | 86.2053 ± 0.0809 | 85.8567 ± 0.1219 | 30 | better | 0.11 | 1.51 | 0.983 |
| sgbt10 | sea | 20000 | kappa | 68.8319 ± 0.1796 | 68.0028 ± 0.2787 | 30 | better | 0.11 | 1.51 | 0.983 |
| sgbt10 | mixed | 20000 | accuracy | 91.4750 ± 0.0342 | fails (java.lang.NullPointerException: java.lang.NullPointe) | 10 | – | | | |
| sgbt10 | mixed | 20000 | kappa | 86.5595 ± 0.0576 | fails (java.lang.NullPointerException: java.lang.NullPointe) | 10 | – | | | |
| sgbt10 | electricity | 20000 | accuracy | 88.2735 ± 0.5014 | 88.0230 ± 0.3209 | 10 | better | 0.16 | 1.73 | 0.940 |
| sgbt10 | electricity | 20000 | kappa | 76.1050 ± 1.0462 | 75.5719 ± 0.6627 | 10 | better | 0.16 | 1.73 | 0.940 |
| sgbt10 | covtype | 20000 | accuracy | 79.1845 ± 0.2835 | 79.2255 ± 0.1976 | 10 | worse | 4.66 | 13.37 | 0.891 |
| sgbt10 | covtype | 20000 | kappa | 74.8642 ± 0.3356 | 74.9103 ± 0.2376 | 10 | worse | 4.66 | 13.37 | 0.891 |
| sgbt10 | airlines | 20000 | accuracy | 66.5205 ± 0.3165 | 66.6980 ± 0.3777 | 10 | worse | 1.92 | 20.28 | 0.857 |
| sgbt10 | airlines | 20000 | kappa | 29.2028 ± 0.7425 | 29.2699 ± 0.6550 | 10 | worse | 1.92 | 20.28 | 0.857 |

### sgt.csv

| algo | data set | rows | metric | fugaxml | CapyMOA | seeds | verdict | time ours (s) | time CapyMOA (s) | identical preds |
|---|---|---|---|---|---|---|---|---|---|---|
| sgt | rbf20 | 50000 | accuracy | 83.6960 | 76.7940 | 1 | better | 0.60 | 3.97 | 0.790 |
| sgt | rbf20 | 50000 | kappa | 78.0958 | 68.5154 | 1 | better | 0.60 | 3.97 | 0.790 |
| sgt | sea | 50000 | accuracy | 86.2700 | 85.8880 | 1 | better | 0.04 | 0.53 | 0.969 |
| sgt | sea | 50000 | kappa | 68.9085 | 68.4076 | 1 | better | 0.04 | 0.53 | 0.969 |
| sgt | mixed | 50000 | accuracy | 89.6440 | 54.0220 | 1 | better | 0.08 | 0.37 | 0.577 |
| sgt | mixed | 50000 | kappa | 83.5537 | 22.3371 | 1 | better | 0.08 | 0.37 | 0.577 |
| sgt | electricity | 50000 | accuracy | 74.2496 | 68.9575 | 1 | better | 0.05 | 0.68 | 0.749 |
| sgt | electricity | 50000 | kappa | 47.2675 | 36.8023 | 1 | better | 0.05 | 0.68 | 0.749 |
| sgt | covtype | 50000 | accuracy | 74.8120 | 74.0400 | 1 | better | 0.51 | 2.95 | 0.758 |
| sgt | covtype | 50000 | kappa | 59.6883 | 58.7934 | 1 | better | 0.51 | 2.95 | 0.758 |
| sgt | airlines | 50000 | accuracy | 66.3460 | 66.9460 | 1 | worse | 0.08 | 0.40 | 0.856 |
| sgt | airlines | 50000 | kappa | 14.2302 | 16.6558 | 1 | worse | 0.08 | 0.40 | 0.856 |

### sgt_reg.csv

| algo | data set | rows | metric | fugaxml | CapyMOA | seeds | verdict | time ours (s) | time CapyMOA (s) | identical preds |
|---|---|---|---|---|---|---|---|---|---|---|
| sgt_reg | linear | 20000 | rmse | 0.9373 ± 0.0040 | 1.0112 ± 0.0049 | 5 | better | 0.09 | 0.93 | 0.102 |
| sgt_reg | linear | 20000 | r2 | 0.8155 ± 0.0019 | 0.7852 ± 0.0020 | 5 | better | 0.09 | 0.93 | 0.102 |
| sgt_reg | friedman | 20000 | rmse | 4.7653 ± 0.0389 | 4.7732 ± 0.0359 | 5 | better | 0.11 | 0.86 | 0.144 |
| sgt_reg | friedman | 20000 | r2 | 0.0844 ± 0.0144 | 0.0814 ± 0.0124 | 5 | better | 0.11 | 0.86 | 0.144 |
| sgt_reg | drift | 20000 | rmse | 5.6682 ± 0.0686 | 5.8460 ± 0.0478 | 5 | better | 0.10 | 0.87 | 0.140 |
| sgt_reg | drift | 20000 | r2 | -0.2892 ± 0.0274 | -0.3713 ± 0.0164 | 5 | better | 0.10 | 0.87 | 0.140 |
