### Table 1. All 323 users: AUC and NDCG@10 (mean over users [95% bootstrap CI])

| Method | AUC same-leaf | AUC pop-matched | AUC random | NDCG@10 same-leaf | NDCG@10 random |
|---|---|---|---|---|---|
| Random | 0.498 [0.494, 0.501] | 0.499 [0.496, 0.502] | 0.500 [0.497, 0.503] | 0.044 [0.042, 0.046] | 0.044 [0.042, 0.046] |
| Amazon rating count | 0.483 [0.463, 0.500] | 0.513 [0.498, 0.528] | 0.485 [0.466, 0.502] | 0.052 [0.042, 0.062] | 0.056 [0.045, 0.066] |
| Price (higher first) | 0.603 [0.589, 0.617] | 0.607 [0.592, 0.622] | 0.600 [0.586, 0.615] | 0.053 [0.044, 0.061] | 0.043 [0.034, 0.051] |
| Description length | 0.540 [0.525, 0.553] | 0.543 [0.528, 0.557] | 0.541 [0.527, 0.555] | 0.027 [0.022, 0.034] | 0.017 [0.012, 0.021] |
| Category affinity (cat3) | 0.485 [0.477, 0.493] | 0.594 [0.578, 0.609] | 0.594 [0.578, 0.609] | 0.053 [0.044, 0.061] | 0.092 [0.080, 0.106] |
| Equal weights (sum q) | 0.566 [0.551, 0.580] | 0.571 [0.554, 0.588] | 0.570 [0.553, 0.586] | 0.066 [0.056, 0.076] | 0.061 [0.052, 0.070] |
| RP dot | 0.557 [0.541, 0.572] | 0.576 [0.559, 0.593] | 0.574 [0.558, 0.590] | 0.060 [0.051, 0.069] | 0.057 [0.049, 0.065] |
| RP centered dot | 0.530 [0.512, 0.548] | 0.581 [0.563, 0.598] | 0.578 [0.560, 0.595] | 0.064 [0.053, 0.075] | 0.080 [0.068, 0.093] |
| RP centered dot shuffled | 0.500 [0.496, 0.503] | 0.498 [0.494, 0.502] | 0.498 [0.494, 0.502] | 0.048 [0.045, 0.052] | 0.046 [0.043, 0.049] |
| M18-E centered dot | 0.513 [0.497, 0.528] | 0.546 [0.530, 0.563] | 0.548 [0.532, 0.564] | 0.052 [0.043, 0.061] | 0.059 [0.051, 0.068] |
| M18-E centered dot shuffled | 0.501 [0.497, 0.505] | 0.499 [0.495, 0.503] | 0.499 [0.495, 0.503] | 0.049 [0.045, 0.052] | 0.047 [0.044, 0.051] |
| M18-X centered dot | 0.506 [0.491, 0.521] | 0.527 [0.509, 0.544] | 0.527 [0.509, 0.544] | 0.050 [0.041, 0.058] | 0.062 [0.053, 0.072] |
| M18-X centered dot shuffled | 0.501 [0.498, 0.505] | 0.501 [0.497, 0.505] | 0.501 [0.497, 0.505] | 0.047 [0.043, 0.050] | 0.051 [0.047, 0.054] |
| MiniLM-E cosine | 0.490 [0.474, 0.508] | 0.575 [0.557, 0.593] | 0.576 [0.558, 0.593] | 0.049 [0.041, 0.057] | 0.076 [0.066, 0.087] |
| MiniLM-E cosine shuffled | 0.465 [0.450, 0.480] | 0.496 [0.480, 0.511] | 0.498 [0.481, 0.512] | 0.035 [0.030, 0.041] | 0.043 [0.038, 0.049] |
| MiniLM-X cosine | 0.518 [0.503, 0.533] | 0.544 [0.527, 0.559] | 0.544 [0.527, 0.560] | 0.053 [0.046, 0.061] | 0.068 [0.058, 0.079] |
| MiniLM-X cosine shuffled | 0.504 [0.490, 0.518] | 0.532 [0.516, 0.547] | 0.532 [0.517, 0.548] | 0.050 [0.043, 0.058] | 0.058 [0.049, 0.066] |
| LR base (item + q + category affinity) | 0.679 [0.661, 0.696] | – | 0.715 [0.698, 0.731] | 0.131 [0.117, 0.145] | 0.158 [0.142, 0.174] |
| LR base + RP diag | 0.678 [0.661, 0.695] | – | 0.716 [0.700, 0.732] | 0.129 [0.116, 0.143] | 0.160 [0.143, 0.176] |
| LR base + RP x q | 0.665 [0.647, 0.682] | – | 0.707 [0.691, 0.723] | 0.119 [0.106, 0.133] | 0.159 [0.143, 0.175] |
| Fusion LR base + RP | 0.678 [0.661, 0.695] | – | 0.719 [0.703, 0.734] | 0.132 [0.117, 0.146] | 0.162 [0.145, 0.180] |
| Fusion LR base + MiniLM-E | 0.679 [0.661, 0.696] | – | 0.719 [0.703, 0.734] | 0.131 [0.117, 0.145] | 0.159 [0.143, 0.176] |
| Fusion LR base + M18-E | 0.679 [0.661, 0.696] | – | 0.716 [0.700, 0.732] | 0.131 [0.117, 0.145] | 0.158 [0.141, 0.174] |
| Fusion LR base + M18-X | 0.678 [0.660, 0.695] | – | 0.714 [0.698, 0.730] | 0.130 [0.116, 0.144] | 0.159 [0.143, 0.176] |

### Table 2. Paired differences (A minus B), mean over users [95% paired bootstrap CI]

| Users | Negatives | A | B | ΔAUC | ΔNDCG@10 |
|---|---|---|---|---|---|
| all (323) | leaf | Fusion LR base + RP | Fusion LR base + RP shuffled | -0.000 [-0.002, 0.001] | 0.002 [-0.001, 0.005] |
| all (323) | leaf | Fusion LR base + MiniLM-E | Fusion LR base + MiniLM-E shuffled | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| all (323) | leaf | Fusion LR base + MiniLM-X | Fusion LR base + MiniLM-X shuffled | 0.002 [0.000, 0.003] | -0.002 [-0.006, 0.001] |
| all (323) | leaf | Fusion LR base + M18-E | Fusion LR base + M18-E shuffled | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| all (323) | leaf | Fusion LR base + M18-X | Fusion LR base + M18-X shuffled | -0.001 [-0.002, 0.000] | -0.001 [-0.004, 0.002] |
| all (323) | leaf | Fusion LR base + RP | LR base (item + q + category affinity) | -0.001 [-0.002, 0.000] | 0.000 [-0.002, 0.003] |
| all (323) | leaf | Fusion LR base + MiniLM-E | LR base (item + q + category affinity) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| all (323) | leaf | Fusion LR base + MiniLM-X | LR base (item + q + category affinity) | 0.001 [-0.000, 0.003] | -0.004 [-0.008, 0.000] |
| all (323) | leaf | Fusion LR base + M18-E | LR base (item + q + category affinity) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| all (323) | leaf | Fusion LR base + M18-X | LR base (item + q + category affinity) | -0.001 [-0.002, 0.000] | -0.001 [-0.004, 0.002] |
| all (323) | leaf | RP centered dot | RP centered dot shuffled | 0.030 [0.013, 0.048] | 0.015 [0.005, 0.026] |
| all (323) | leaf | RP dot | Equal weights (sum q) | -0.009 [-0.015, -0.003] | -0.006 [-0.011, 0.000] |
| all (323) | leaf | MiniLM-E cosine | MiniLM-E cosine shuffled | 0.026 [0.018, 0.033] | 0.014 [0.008, 0.019] |
| all (323) | leaf | MiniLM-X cosine | MiniLM-X cosine shuffled | 0.014 [0.007, 0.021] | 0.003 [-0.003, 0.008] |
| all (323) | leaf | M18-E centered dot | M18-E centered dot shuffled | 0.012 [-0.004, 0.028] | 0.003 [-0.004, 0.011] |
| all (323) | leaf | M18-X centered dot | M18-X centered dot shuffled | 0.005 [-0.011, 0.019] | 0.003 [-0.004, 0.011] |
| all (323) | leaf | LR base + M18-E diag | LR base + M18-E diag shuffled | -0.000 [-0.001, 0.001] | 0.001 [-0.001, 0.004] |
| all (323) | leaf | LR base + M18-X diag | LR base + M18-X diag shuffled | 0.001 [-0.000, 0.002] | 0.001 [-0.001, 0.003] |
| all (323) | leaf | LR base + RP diag + M18-E diag | LR base + RP diag | 0.000 [-0.001, 0.001] | -0.000 [-0.003, 0.003] |
| all (323) | leaf | LR base + RP dot | LR base + RP dot shuffled | 0.000 [0.000, 0.001] | -0.000 [-0.001, 0.000] |
| all (323) | leaf | LR base + RP diag | LR base + RP diag shuffled | 0.000 [-0.001, 0.002] | 0.001 [-0.003, 0.004] |
| all (323) | leaf | LR base + RP diag | LR base (item + q + category affinity) | -0.001 [-0.002, 0.001] | -0.002 [-0.005, 0.001] |
| all (323) | leaf | LR base + MiniLM-E | LR base (item + q + category affinity) | -0.000 [-0.001, 0.000] | -0.002 [-0.004, 0.001] |
| all (323) | leaf | LR base + RP x q | LR base + RP x q shuffled | -0.004 [-0.013, 0.006] | 0.004 [-0.006, 0.015] |
| all (323) | leaf | LR base + RP x q | LR base (item + q + category affinity) | -0.014 [-0.021, -0.007] | -0.012 [-0.021, -0.003] |
| all (323) | leaf | LR base + MiniLM-E | LR base + MiniLM-E shuffled | -0.001 [-0.004, 0.001] | -0.001 [-0.005, 0.004] |
| all (323) | random | Fusion LR base + RP | Fusion LR base + RP shuffled | 0.003 [-0.000, 0.007] | 0.006 [-0.001, 0.013] |
| all (323) | random | Fusion LR base + MiniLM-E | Fusion LR base + MiniLM-E shuffled | 0.005 [0.001, 0.008] | 0.003 [-0.002, 0.008] |
| all (323) | random | Fusion LR base + MiniLM-X | Fusion LR base + MiniLM-X shuffled | 0.001 [-0.000, 0.003] | -0.000 [-0.004, 0.004] |
| all (323) | random | Fusion LR base + M18-E | Fusion LR base + M18-E shuffled | 0.001 [-0.001, 0.003] | 0.000 [-0.004, 0.004] |
| all (323) | random | Fusion LR base + M18-X | Fusion LR base + M18-X shuffled | -0.000 [-0.002, 0.001] | 0.001 [-0.001, 0.004] |
| all (323) | random | Fusion LR base + RP | LR base (item + q + category affinity) | 0.004 [0.000, 0.008] | 0.005 [-0.001, 0.011] |
| all (323) | random | Fusion LR base + MiniLM-E | LR base (item + q + category affinity) | 0.004 [0.000, 0.008] | 0.001 [-0.004, 0.007] |
| all (323) | random | Fusion LR base + MiniLM-X | LR base (item + q + category affinity) | 0.002 [0.000, 0.005] | 0.000 [-0.004, 0.005] |
| all (323) | random | Fusion LR base + M18-E | LR base (item + q + category affinity) | 0.001 [-0.001, 0.003] | 0.000 [-0.004, 0.004] |
| all (323) | random | Fusion LR base + M18-X | LR base (item + q + category affinity) | -0.000 [-0.002, 0.001] | 0.001 [-0.001, 0.004] |
| all (323) | random | RP centered dot | RP centered dot shuffled | 0.080 [0.063, 0.098] | 0.034 [0.023, 0.048] |
| all (323) | random | RP dot | Equal weights (sum q) | 0.005 [-0.002, 0.012] | -0.004 [-0.010, 0.002] |
| all (323) | random | MiniLM-E cosine | MiniLM-E cosine shuffled | 0.079 [0.067, 0.090] | 0.033 [0.024, 0.043] |
| all (323) | random | MiniLM-X cosine | MiniLM-X cosine shuffled | 0.012 [0.004, 0.019] | 0.010 [0.005, 0.016] |
| all (323) | random | M18-E centered dot | M18-E centered dot shuffled | 0.049 [0.032, 0.065] | 0.012 [0.004, 0.020] |
| all (323) | random | M18-X centered dot | M18-X centered dot shuffled | 0.026 [0.007, 0.044] | 0.011 [0.003, 0.020] |
| all (323) | random | LR base + M18-E diag | LR base + M18-E diag shuffled | 0.001 [-0.000, 0.002] | -0.001 [-0.003, 0.002] |
| all (323) | random | LR base + M18-X diag | LR base + M18-X diag shuffled | 0.002 [-0.000, 0.004] | 0.002 [-0.002, 0.006] |
| all (323) | random | LR base + RP diag + M18-E diag | LR base + RP diag | 0.000 [-0.001, 0.001] | -0.000 [-0.003, 0.003] |
| all (323) | random | LR base + RP dot | LR base + RP dot shuffled | 0.002 [0.001, 0.003] | -0.000 [-0.002, 0.002] |
| all (323) | random | LR base + RP diag | LR base + RP diag shuffled | 0.001 [-0.001, 0.004] | 0.001 [-0.003, 0.006] |
| all (323) | random | LR base + RP diag | LR base (item + q + category affinity) | 0.001 [-0.001, 0.003] | 0.002 [-0.002, 0.006] |
| all (323) | random | LR base + MiniLM-E | LR base (item + q + category affinity) | 0.005 [0.002, 0.009] | 0.007 [0.001, 0.014] |
| all (323) | random | LR base + RP x q | LR base + RP x q shuffled | 0.010 [-0.001, 0.020] | 0.018 [0.007, 0.029] |
| all (323) | random | LR base + RP x q | LR base (item + q + category affinity) | -0.008 [-0.016, 0.001] | 0.001 [-0.008, 0.011] |
| all (323) | random | LR base + MiniLM-E | LR base + MiniLM-E shuffled | 0.005 [0.001, 0.009] | 0.007 [0.000, 0.014] |
| jeva_e (65) | leaf | Fusion LR base + RP | Fusion LR base + RP shuffled | 0.003 [-0.001, 0.007] | 0.002 [-0.006, 0.009] |
| jeva_e (65) | leaf | Fusion LR base + MiniLM-E | Fusion LR base + MiniLM-E shuffled | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| jeva_e (65) | leaf | Fusion LR base + MiniLM-X | Fusion LR base + MiniLM-X shuffled | 0.000 [-0.002, 0.002] | 0.000 [-0.007, 0.007] |
| jeva_e (65) | leaf | Fusion LR base + JEVA-E | Fusion LR base + JEVA-E shuffled | -0.000 [-0.003, 0.003] | -0.004 [-0.014, 0.006] |
| jeva_e (65) | leaf | Fusion LR base + M18-E | Fusion LR base + M18-E shuffled | -0.001 [-0.004, 0.001] | -0.001 [-0.006, 0.003] |
| jeva_e (65) | leaf | Fusion LR base + M18-X | Fusion LR base + M18-X shuffled | -0.001 [-0.004, 0.001] | -0.002 [-0.005, -0.000] |
| jeva_e (65) | leaf | Fusion LR base + RP | LR base (item + q + category affinity) | 0.002 [-0.002, 0.005] | 0.004 [-0.004, 0.013] |
| jeva_e (65) | leaf | Fusion LR base + MiniLM-E | LR base (item + q + category affinity) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| jeva_e (65) | leaf | Fusion LR base + MiniLM-X | LR base (item + q + category affinity) | 0.002 [-0.002, 0.005] | -0.001 [-0.011, 0.009] |
| jeva_e (65) | leaf | Fusion LR base + JEVA-E | LR base (item + q + category affinity) | -0.002 [-0.004, -0.000] | -0.001 [-0.006, 0.003] |
| jeva_e (65) | leaf | Fusion LR base + M18-E | LR base (item + q + category affinity) | -0.001 [-0.004, 0.001] | -0.001 [-0.006, 0.003] |
| jeva_e (65) | leaf | Fusion LR base + M18-X | LR base (item + q + category affinity) | -0.002 [-0.004, -0.000] | 0.000 [-0.001, 0.001] |
| jeva_e (65) | leaf | RP centered dot | RP centered dot shuffled | 0.023 [-0.020, 0.065] | 0.014 [-0.008, 0.036] |
| jeva_e (65) | leaf | RP dot | Equal weights (sum q) | -0.013 [-0.027, -0.000] | -0.009 [-0.026, 0.005] |
| jeva_e (65) | leaf | JEVA-E centered dot | JEVA-E centered dot shuffled | -0.003 [-0.042, 0.035] | 0.017 [-0.004, 0.039] |
| jeva_e (65) | leaf | MiniLM-E cosine | MiniLM-E cosine shuffled | 0.022 [0.007, 0.037] | 0.008 [-0.002, 0.020] |
| jeva_e (65) | leaf | MiniLM-X cosine | MiniLM-X cosine shuffled | 0.009 [-0.004, 0.020] | 0.005 [-0.006, 0.017] |
| jeva_e (65) | leaf | M18-E centered dot | M18-E centered dot shuffled | -0.004 [-0.043, 0.035] | 0.004 [-0.013, 0.022] |
| jeva_e (65) | leaf | M18-X centered dot | M18-X centered dot shuffled | -0.006 [-0.042, 0.032] | 0.001 [-0.016, 0.020] |
| jeva_e (65) | leaf | LR base + RP dot | LR base + RP dot shuffled | 0.001 [-0.001, 0.003] | 0.002 [-0.003, 0.007] |
| jeva_e (65) | leaf | LR base + JEVA-E dot | LR base + JEVA-E dot shuffled | 0.000 [-0.000, 0.001] | -0.003 [-0.007, -0.000] |
| jeva_e (65) | leaf | LR base + RP diag | LR base + RP diag shuffled | 0.004 [-0.005, 0.014] | 0.007 [-0.006, 0.020] |
| jeva_e (65) | leaf | LR base + RP diag | LR base (item + q + category affinity) | 0.000 [-0.007, 0.007] | 0.002 [-0.011, 0.016] |
| jeva_e (65) | leaf | LR base + JEVA-E diag | LR base + JEVA-E diag shuffled | 0.000 [-0.006, 0.006] | 0.010 [-0.001, 0.021] |
| jeva_e (65) | leaf | LR base + RP diag + JEVA-E diag | LR base + RP diag | -0.000 [-0.006, 0.005] | 0.002 [-0.011, 0.015] |
| jeva_e (65) | leaf | LR base + MiniLM-E | LR base (item + q + category affinity) | -0.001 [-0.003, 0.000] | 0.004 [0.000, 0.008] |
| jeva_e (65) | leaf | LR base + RP x q | LR base + RP x q shuffled | 0.016 [-0.022, 0.055] | 0.014 [-0.013, 0.042] |
| jeva_e (65) | leaf | LR base + RP x q | LR base (item + q + category affinity) | -0.041 [-0.070, -0.010] | -0.020 [-0.049, 0.006] |
| jeva_e (65) | leaf | LR base + MiniLM-E | LR base + MiniLM-E shuffled | -0.003 [-0.008, 0.002] | -0.001 [-0.011, 0.010] |
| jeva_e (65) | leaf | LR base + JEVA-E x q | LR base + JEVA-E x q shuffled | -0.020 [-0.056, 0.017] | -0.010 [-0.038, 0.017] |
| jeva_e (65) | leaf | LR base + RP x q + JEVA-E x q | LR base + RP x q | -0.028 [-0.054, -0.003] | -0.033 [-0.054, -0.013] |
| jeva_e (65) | random | Fusion LR base + RP | Fusion LR base + RP shuffled | 0.007 [-0.003, 0.017] | -0.003 [-0.021, 0.015] |
| jeva_e (65) | random | Fusion LR base + MiniLM-E | Fusion LR base + MiniLM-E shuffled | 0.002 [-0.002, 0.006] | -0.001 [-0.008, 0.006] |
| jeva_e (65) | random | Fusion LR base + MiniLM-X | Fusion LR base + MiniLM-X shuffled | -0.001 [-0.003, 0.001] | 0.002 [-0.001, 0.005] |
| jeva_e (65) | random | Fusion LR base + JEVA-E | Fusion LR base + JEVA-E shuffled | 0.003 [-0.004, 0.011] | -0.005 [-0.018, 0.007] |
| jeva_e (65) | random | Fusion LR base + M18-E | Fusion LR base + M18-E shuffled | -0.001 [-0.006, 0.005] | -0.007 [-0.020, 0.005] |
| jeva_e (65) | random | Fusion LR base + M18-X | Fusion LR base + M18-X shuffled | 0.003 [-0.001, 0.008] | 0.003 [-0.004, 0.011] |
| jeva_e (65) | random | Fusion LR base + RP | LR base (item + q + category affinity) | 0.004 [-0.006, 0.013] | -0.002 [-0.020, 0.017] |
| jeva_e (65) | random | Fusion LR base + MiniLM-E | LR base (item + q + category affinity) | 0.002 [-0.002, 0.006] | -0.001 [-0.008, 0.006] |
| jeva_e (65) | random | Fusion LR base + MiniLM-X | LR base (item + q + category affinity) | -0.002 [-0.006, 0.000] | 0.001 [-0.001, 0.003] |
| jeva_e (65) | random | Fusion LR base + JEVA-E | LR base (item + q + category affinity) | -0.000 [-0.006, 0.006] | -0.010 [-0.023, 0.003] |
| jeva_e (65) | random | Fusion LR base + M18-E | LR base (item + q + category affinity) | -0.001 [-0.006, 0.005] | -0.007 [-0.020, 0.005] |
| jeva_e (65) | random | Fusion LR base + M18-X | LR base (item + q + category affinity) | -0.001 [-0.003, 0.000] | -0.002 [-0.006, 0.001] |
| jeva_e (65) | random | RP centered dot | RP centered dot shuffled | 0.085 [0.051, 0.117] | 0.013 [-0.007, 0.034] |
| jeva_e (65) | random | RP dot | Equal weights (sum q) | 0.002 [-0.012, 0.016] | -0.003 [-0.018, 0.011] |
| jeva_e (65) | random | JEVA-E centered dot | JEVA-E centered dot shuffled | 0.029 [-0.008, 0.065] | 0.017 [-0.000, 0.035] |
| jeva_e (65) | random | MiniLM-E cosine | MiniLM-E cosine shuffled | 0.062 [0.042, 0.082] | 0.028 [0.010, 0.048] |
| jeva_e (65) | random | MiniLM-X cosine | MiniLM-X cosine shuffled | -0.004 [-0.018, 0.012] | 0.005 [-0.004, 0.015] |
| jeva_e (65) | random | M18-E centered dot | M18-E centered dot shuffled | 0.039 [0.002, 0.074] | 0.001 [-0.013, 0.017] |
| jeva_e (65) | random | M18-X centered dot | M18-X centered dot shuffled | 0.023 [-0.018, 0.064] | 0.003 [-0.011, 0.018] |
| jeva_e (65) | random | LR base + RP dot | LR base + RP dot shuffled | 0.003 [-0.000, 0.006] | -0.004 [-0.011, 0.002] |
| jeva_e (65) | random | LR base + JEVA-E dot | LR base + JEVA-E dot shuffled | 0.001 [-0.000, 0.003] | -0.001 [-0.004, 0.002] |
| jeva_e (65) | random | LR base + RP diag | LR base + RP diag shuffled | 0.012 [0.002, 0.022] | 0.016 [0.001, 0.033] |
| jeva_e (65) | random | LR base + RP diag | LR base (item + q + category affinity) | 0.002 [-0.004, 0.009] | 0.004 [-0.010, 0.020] |
| jeva_e (65) | random | LR base + JEVA-E diag | LR base + JEVA-E diag shuffled | 0.003 [-0.006, 0.012] | 0.015 [0.002, 0.027] |
| jeva_e (65) | random | LR base + RP diag + JEVA-E diag | LR base + RP diag | 0.002 [-0.005, 0.011] | -0.010 [-0.028, 0.007] |
| jeva_e (65) | random | LR base + MiniLM-E | LR base (item + q + category affinity) | 0.001 [-0.003, 0.005] | -0.001 [-0.013, 0.010] |
| jeva_e (65) | random | LR base + RP x q | LR base + RP x q shuffled | 0.054 [0.017, 0.095] | 0.030 [-0.002, 0.064] |
| jeva_e (65) | random | LR base + RP x q | LR base (item + q + category affinity) | -0.021 [-0.050, 0.007] | -0.025 [-0.051, 0.004] |
| jeva_e (65) | random | LR base + MiniLM-E | LR base + MiniLM-E shuffled | -0.001 [-0.008, 0.005] | 0.005 [-0.010, 0.019] |
| jeva_e (65) | random | LR base + JEVA-E x q | LR base + JEVA-E x q shuffled | 0.029 [-0.005, 0.060] | 0.028 [-0.000, 0.057] |
| jeva_e (65) | random | LR base + RP x q + JEVA-E x q | LR base + RP x q | -0.040 [-0.064, -0.014] | -0.018 [-0.045, 0.009] |
| jeva_b (121) | leaf | Fusion LR base + RP | Fusion LR base + RP shuffled | 0.002 [-0.001, 0.004] | -0.001 [-0.006, 0.004] |
| jeva_b (121) | leaf | Fusion LR base + MiniLM-E | Fusion LR base + MiniLM-E shuffled | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| jeva_b (121) | leaf | Fusion LR base + MiniLM-X | Fusion LR base + MiniLM-X shuffled | 0.001 [-0.002, 0.003] | -0.005 [-0.012, 0.002] |
| jeva_b (121) | leaf | Fusion LR base + JEVA-B | Fusion LR base + JEVA-B shuffled | -0.001 [-0.003, 0.000] | -0.004 [-0.008, 0.001] |
| jeva_b (121) | leaf | Fusion LR base + M18-E | Fusion LR base + M18-E shuffled | -0.001 [-0.004, 0.001] | -0.004 [-0.008, 0.000] |
| jeva_b (121) | leaf | Fusion LR base + M18-X | Fusion LR base + M18-X shuffled | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| jeva_b (121) | leaf | Fusion LR base + RP | LR base (item + q + category affinity) | 0.002 [-0.001, 0.004] | -0.001 [-0.006, 0.004] |
| jeva_b (121) | leaf | Fusion LR base + MiniLM-E | LR base (item + q + category affinity) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| jeva_b (121) | leaf | Fusion LR base + MiniLM-X | LR base (item + q + category affinity) | 0.001 [-0.002, 0.003] | -0.005 [-0.012, 0.002] |
| jeva_b (121) | leaf | Fusion LR base + JEVA-B | LR base (item + q + category affinity) | -0.001 [-0.003, 0.000] | -0.004 [-0.008, 0.001] |
| jeva_b (121) | leaf | Fusion LR base + M18-E | LR base (item + q + category affinity) | -0.001 [-0.004, 0.001] | -0.004 [-0.008, 0.000] |
| jeva_b (121) | leaf | Fusion LR base + M18-X | LR base (item + q + category affinity) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| jeva_b (121) | leaf | RP centered dot | RP centered dot shuffled | 0.044 [0.013, 0.074] | 0.016 [-0.001, 0.033] |
| jeva_b (121) | leaf | RP dot | Equal weights (sum q) | -0.011 [-0.021, -0.001] | -0.005 [-0.015, 0.004] |
| jeva_b (121) | leaf | JEVA-B centered dot | JEVA-B centered dot shuffled | 0.010 [-0.014, 0.035] | 0.008 [-0.003, 0.020] |
| jeva_b (121) | leaf | MiniLM-E cosine | MiniLM-E cosine shuffled | 0.015 [0.004, 0.026] | 0.008 [0.001, 0.016] |
| jeva_b (121) | leaf | MiniLM-X cosine | MiniLM-X cosine shuffled | 0.016 [0.005, 0.028] | 0.003 [-0.005, 0.012] |
| jeva_b (121) | leaf | M18-E centered dot | M18-E centered dot shuffled | 0.002 [-0.025, 0.030] | 0.005 [-0.007, 0.018] |
| jeva_b (121) | leaf | M18-X centered dot | M18-X centered dot shuffled | -0.005 [-0.032, 0.021] | 0.002 [-0.011, 0.015] |
| jeva_b (121) | leaf | LR base + RP dot | LR base + RP dot shuffled | 0.001 [-0.000, 0.003] | -0.000 [-0.004, 0.003] |
| jeva_b (121) | leaf | LR base + JEVA-B dot | LR base + JEVA-B dot shuffled | 0.000 [-0.000, 0.001] | -0.000 [-0.001, 0.000] |
| jeva_b (121) | leaf | LR base + RP diag | LR base + RP diag shuffled | 0.003 [-0.002, 0.007] | 0.002 [-0.006, 0.011] |
| jeva_b (121) | leaf | LR base + RP diag | LR base (item + q + category affinity) | -0.001 [-0.005, 0.003] | -0.003 [-0.010, 0.003] |
| jeva_b (121) | leaf | LR base + JEVA-B diag | LR base + JEVA-B diag shuffled | 0.007 [0.002, 0.013] | 0.003 [-0.004, 0.010] |
| jeva_b (121) | leaf | LR base + MiniLM-E | LR base (item + q + category affinity) | -0.001 [-0.002, -0.000] | -0.003 [-0.006, -0.001] |
| jeva_b (121) | leaf | LR base + RP x q | LR base + RP x q shuffled | -0.011 [-0.033, 0.014] | -0.004 [-0.023, 0.017] |
| jeva_b (121) | leaf | LR base + RP x q | LR base (item + q + category affinity) | -0.031 [-0.049, -0.012] | -0.021 [-0.037, -0.003] |
| jeva_b (121) | leaf | LR base + MiniLM-E | LR base + MiniLM-E shuffled | -0.003 [-0.007, -0.001] | 0.002 [-0.005, 0.008] |
| jeva_b (121) | leaf | LR base + JEVA-B x q | LR base + JEVA-B x q shuffled | 0.015 [-0.007, 0.036] | 0.001 [-0.019, 0.021] |
| jeva_b (121) | random | Fusion LR base + RP | Fusion LR base + RP shuffled | 0.005 [-0.000, 0.011] | 0.003 [-0.007, 0.013] |
| jeva_b (121) | random | Fusion LR base + MiniLM-E | Fusion LR base + MiniLM-E shuffled | 0.001 [-0.002, 0.003] | -0.003 [-0.009, 0.002] |
| jeva_b (121) | random | Fusion LR base + MiniLM-X | Fusion LR base + MiniLM-X shuffled | 0.001 [-0.000, 0.003] | -0.002 [-0.006, 0.002] |
| jeva_b (121) | random | Fusion LR base + JEVA-B | Fusion LR base + JEVA-B shuffled | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| jeva_b (121) | random | Fusion LR base + M18-E | Fusion LR base + M18-E shuffled | 0.001 [-0.003, 0.004] | 0.001 [-0.006, 0.007] |
| jeva_b (121) | random | Fusion LR base + M18-X | Fusion LR base + M18-X shuffled | -0.000 [-0.001, 0.001] | 0.001 [-0.001, 0.002] |
| jeva_b (121) | random | Fusion LR base + RP | LR base (item + q + category affinity) | 0.004 [-0.001, 0.009] | 0.003 [-0.006, 0.013] |
| jeva_b (121) | random | Fusion LR base + MiniLM-E | LR base (item + q + category affinity) | 0.001 [-0.002, 0.003] | -0.003 [-0.009, 0.002] |
| jeva_b (121) | random | Fusion LR base + MiniLM-X | LR base (item + q + category affinity) | 0.001 [-0.001, 0.004] | -0.004 [-0.010, 0.001] |
| jeva_b (121) | random | Fusion LR base + JEVA-B | LR base (item + q + category affinity) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| jeva_b (121) | random | Fusion LR base + M18-E | LR base (item + q + category affinity) | 0.001 [-0.003, 0.004] | 0.001 [-0.006, 0.007] |
| jeva_b (121) | random | Fusion LR base + M18-X | LR base (item + q + category affinity) | -0.001 [-0.002, 0.000] | 0.000 [-0.000, 0.002] |
| jeva_b (121) | random | RP centered dot | RP centered dot shuffled | 0.093 [0.065, 0.122] | 0.027 [0.009, 0.046] |
| jeva_b (121) | random | RP dot | Equal weights (sum q) | 0.008 [-0.003, 0.020] | -0.000 [-0.011, 0.010] |
| jeva_b (121) | random | JEVA-B centered dot | JEVA-B centered dot shuffled | 0.010 [-0.018, 0.040] | 0.008 [-0.003, 0.020] |
| jeva_b (121) | random | MiniLM-E cosine | MiniLM-E cosine shuffled | 0.066 [0.050, 0.082] | 0.027 [0.014, 0.040] |
| jeva_b (121) | random | MiniLM-X cosine | MiniLM-X cosine shuffled | 0.010 [-0.002, 0.023] | 0.007 [-0.001, 0.016] |
| jeva_b (121) | random | M18-E centered dot | M18-E centered dot shuffled | 0.041 [0.016, 0.067] | 0.011 [-0.001, 0.023] |
| jeva_b (121) | random | M18-X centered dot | M18-X centered dot shuffled | 0.014 [-0.016, 0.044] | 0.007 [-0.005, 0.020] |
| jeva_b (121) | random | LR base + RP dot | LR base + RP dot shuffled | 0.002 [-0.000, 0.004] | -0.002 [-0.005, 0.002] |
| jeva_b (121) | random | LR base + JEVA-B dot | LR base + JEVA-B dot shuffled | -0.000 [-0.000, 0.000] | 0.000 [-0.001, 0.001] |
| jeva_b (121) | random | LR base + RP diag | LR base + RP diag shuffled | 0.003 [-0.002, 0.008] | 0.002 [-0.008, 0.012] |
| jeva_b (121) | random | LR base + RP diag | LR base (item + q + category affinity) | 0.001 [-0.004, 0.005] | 0.002 [-0.005, 0.010] |
| jeva_b (121) | random | LR base + JEVA-B diag | LR base + JEVA-B diag shuffled | 0.004 [-0.001, 0.009] | 0.002 [-0.006, 0.010] |
| jeva_b (121) | random | LR base + MiniLM-E | LR base (item + q + category affinity) | 0.001 [-0.002, 0.003] | -0.001 [-0.007, 0.004] |
| jeva_b (121) | random | LR base + RP x q | LR base + RP x q shuffled | 0.008 [-0.017, 0.032] | 0.033 [0.007, 0.060] |
| jeva_b (121) | random | LR base + RP x q | LR base (item + q + category affinity) | -0.033 [-0.051, -0.015] | -0.001 [-0.020, 0.017] |
| jeva_b (121) | random | LR base + MiniLM-E | LR base + MiniLM-E shuffled | 0.001 [-0.003, 0.005] | -0.003 [-0.011, 0.005] |
| jeva_b (121) | random | LR base + JEVA-B x q | LR base + JEVA-B x q shuffled | 0.006 [-0.016, 0.027] | 0.002 [-0.022, 0.028] |
