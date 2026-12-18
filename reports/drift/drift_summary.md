# IMDX Feature Drift Monitoring Report

Compares unlabeled production/validation batches against the Jan-Apr 2026 training reference distribution.
Note: Covariate (feature) drift indicates input shifts or OOD traffic; without post-completion labels, concept drift (`P(failed | X)`) cannot be confirmed directly.

## Batch: `week_2026-05-01` (n=1510, status=**OK**)

Flagged features: None

| Feature | Type | Status | PSI | KS Stat / TV Dist | Unseen / OOR | Notes |
|---|---|---|---:|---:|---:|---|
| `size_mb` | numeric | OK | 0.0059 | KS=0.0221 (p=0.613) | 0.00% | mean 881.8767 -> 843.9165 |
| `hour_of_day` | numeric | OK | 0.0020 | KS=0.0190 (p=0.786) | 0.00% | mean 11.5023 -> 11.653 |
| `day_of_week` | numeric | OK | 0.0019 | KS=0.0166 (p=0.9) | 0.00% | mean 2.9976 -> 3.0318 |
| `concurrent_jobs` | numeric | OK | 0.0060 | KS=0.0195 (p=0.761) | 0.00% | mean 10.0263 -> 9.8993 |
| `queue_depth` | numeric | OK | 0.0019 | KS=0.0131 (p=0.987) | 0.00% | mean 74.9178 -> 74.6762 |
| `dest_latency_ms` | numeric | OK | 0.0037 | KS=0.0204 (p=0.71) | 0.00% | mean 111.7096 -> 116.5199 |
| `chunk_size_mb` | numeric | OK | 0.0010 | KS=0.0215 (p=0.647) | 0.00% | mean 24.8433 -> 25.2742 |
| `quota_warning` | numeric | OK | 0.0010 | KS=0.0060 (p=1) | 0.00% | mean 0.0813 -> 0.0728 |
| `tenant_id` | categorical | OK | 0.0433 | TV=0.0805 | unseen=0.00% (0) | max_shift=0.0101 |
| `file_type` | categorical | OK | 0.0076 | TV=0.0390 | unseen=0.00% (0) | max_shift=0.0189 |
| `protocol` | categorical | OK | 0.0024 | TV=0.0228 | unseen=0.00% (0) | max_shift=0.0133 |
| `source` | categorical | OK | 0.0011 | TV=0.0157 | unseen=0.00% (0) | max_shift=0.0101 |
| `region` | categorical | OK | 0.0006 | TV=0.0112 | unseen=0.00% (0) | max_shift=0.0072 |
| `chunk_size_mb` | categorical | OK | 0.0010 | TV=0.0132 | unseen=0.00% (0) | max_shift=0.0106 |

## Batch: `week_2026-05-08` (n=1507, status=**OK**)

Flagged features: None

| Feature | Type | Status | PSI | KS Stat / TV Dist | Unseen / OOR | Notes |
|---|---|---|---:|---:|---:|---|
| `size_mb` | numeric | OK | 0.0040 | KS=0.0267 (p=0.372) | 0.00% | mean 881.8767 -> 871.9125 |
| `hour_of_day` | numeric | OK | 0.0053 | KS=0.0147 (p=0.96) | 0.00% | mean 11.5023 -> 11.3928 |
| `day_of_week` | numeric | OK | 0.0006 | KS=0.0103 (p=1) | 0.00% | mean 2.9976 -> 2.9542 |
| `concurrent_jobs` | numeric | OK | 0.0030 | KS=0.0102 (p=1) | 0.00% | mean 10.0263 -> 10.0557 |
| `queue_depth` | numeric | OK | 0.0073 | KS=0.0250 (p=0.453) | 0.00% | mean 74.9178 -> 74.294 |
| `dest_latency_ms` | numeric | OK | 0.0024 | KS=0.0134 (p=0.984) | 0.00% | mean 111.7096 -> 109.6131 |
| `chunk_size_mb` | numeric | OK | 0.0028 | KS=0.0136 (p=0.98) | 0.00% | mean 24.8433 -> 24.3477 |
| `quota_warning` | numeric | OK | 0.0000 | KS=0.0035 (p=1) | 0.00% | mean 0.0813 -> 0.0823 |
| `tenant_id` | categorical | OK | 0.0515 | TV=0.0881 | unseen=0.00% (0) | max_shift=0.0127 |
| `file_type` | categorical | OK | 0.0036 | TV=0.0235 | unseen=0.00% (0) | max_shift=0.0132 |
| `protocol` | categorical | OK | 0.0018 | TV=0.0182 | unseen=0.00% (0) | max_shift=0.0150 |
| `source` | categorical | OK | 0.0021 | TV=0.0193 | unseen=0.00% (0) | max_shift=0.0183 |
| `region` | categorical | OK | 0.0008 | TV=0.0141 | unseen=0.00% (0) | max_shift=0.0084 |
| `chunk_size_mb` | categorical | OK | 0.0034 | TV=0.0262 | unseen=0.00% (0) | max_shift=0.0163 |

## Batch: `week_2026-05-15` (n=1483, status=**OK**)

Flagged features: None

| Feature | Type | Status | PSI | KS Stat / TV Dist | Unseen / OOR | Notes |
|---|---|---|---:|---:|---:|---|
| `size_mb` | numeric | OK | 0.0104 | KS=0.0279 (p=0.33) | 0.00% | mean 881.8767 -> 1025.2722 |
| `hour_of_day` | numeric | OK | 0.0029 | KS=0.0202 (p=0.731) | 0.00% | mean 11.5023 -> 11.4646 |
| `day_of_week` | numeric | OK | 0.0016 | KS=0.0238 (p=0.529) | 0.00% | mean 2.9976 -> 3.0249 |
| `concurrent_jobs` | numeric | OK | 0.0058 | KS=0.0155 (p=0.942) | 0.00% | mean 10.0263 -> 9.9582 |
| `queue_depth` | numeric | OK | 0.0031 | KS=0.0221 (p=0.621) | 0.00% | mean 74.9178 -> 75.6871 |
| `dest_latency_ms` | numeric | OK | 0.0071 | KS=0.0274 (p=0.347) | 0.07% | mean 111.7096 -> 124.3473 |
| `chunk_size_mb` | numeric | OK | 0.0014 | KS=0.0090 (p=1) | 0.00% | mean 24.8433 -> 24.2589 |
| `quota_warning` | numeric | OK | 0.0014 | KS=0.0129 (p=0.99) | 0.00% | mean 0.0813 -> 0.0917 |
| `tenant_id` | categorical | OK | 0.0343 | TV=0.0684 | unseen=0.00% (0) | max_shift=0.0070 |
| `file_type` | categorical | OK | 0.0027 | TV=0.0193 | unseen=0.00% (0) | max_shift=0.0155 |
| `protocol` | categorical | OK | 0.0010 | TV=0.0149 | unseen=0.00% (0) | max_shift=0.0083 |
| `source` | categorical | OK | 0.0003 | TV=0.0081 | unseen=0.00% (0) | max_shift=0.0070 |
| `region` | categorical | OK | 0.0022 | TV=0.0226 | unseen=0.00% (0) | max_shift=0.0123 |
| `chunk_size_mb` | categorical | OK | 0.0014 | TV=0.0170 | unseen=0.00% (0) | max_shift=0.0106 |

## Batch: `week_2026-05-22` (n=1539, status=**OK**)

Flagged features: None

| Feature | Type | Status | PSI | KS Stat / TV Dist | Unseen / OOR | Notes |
|---|---|---|---:|---:|---:|---|
| `size_mb` | numeric | OK | 0.0045 | KS=0.0251 (p=0.44) | 0.00% | mean 881.8767 -> 759.2801 |
| `hour_of_day` | numeric | OK | 0.0040 | KS=0.0270 (p=0.351) | 0.00% | mean 11.5023 -> 11.6914 |
| `day_of_week` | numeric | OK | 0.0008 | KS=0.0157 (p=0.93) | 0.00% | mean 2.9976 -> 3.0214 |
| `concurrent_jobs` | numeric | OK | 0.0048 | KS=0.0138 (p=0.976) | 0.00% | mean 10.0263 -> 10.104 |
| `queue_depth` | numeric | OK | 0.0029 | KS=0.0196 (p=0.75) | 0.00% | mean 74.9178 -> 74.5166 |
| `dest_latency_ms` | numeric | OK | 0.0020 | KS=0.0138 (p=0.976) | 0.00% | mean 111.7096 -> 108.9253 |
| `chunk_size_mb` | numeric | OK | 0.0020 | KS=0.0202 (p=0.713) | 0.00% | mean 24.8433 -> 25.4919 |
| `quota_warning` | numeric | OK | 0.0000 | KS=0.0011 (p=1) | 0.00% | mean 0.0813 -> 0.0799 |
| `tenant_id` | categorical | OK | 0.0469 | TV=0.0828 | unseen=0.00% (0) | max_shift=0.0109 |
| `file_type` | categorical | OK | 0.0036 | TV=0.0274 | unseen=0.00% (0) | max_shift=0.0109 |
| `protocol` | categorical | OK | 0.0027 | TV=0.0214 | unseen=0.00% (0) | max_shift=0.0187 |
| `source` | categorical | OK | 0.0064 | TV=0.0323 | unseen=0.00% (0) | max_shift=0.0323 |
| `region` | categorical | OK | 0.0025 | TV=0.0236 | unseen=0.00% (0) | max_shift=0.0151 |
| `chunk_size_mb` | categorical | OK | 0.0022 | TV=0.0197 | unseen=0.00% (0) | max_shift=0.0153 |

## Batch: `week_2026-05-29` (n=1516, status=**OK**)

Flagged features: None

| Feature | Type | Status | PSI | KS Stat / TV Dist | Unseen / OOR | Notes |
|---|---|---|---:|---:|---:|---|
| `size_mb` | numeric | OK | 0.0062 | KS=0.0127 (p=0.991) | 0.00% | mean 881.8767 -> 750.4727 |
| `hour_of_day` | numeric | OK | 0.0050 | KS=0.0138 (p=0.978) | 0.00% | mean 11.5023 -> 11.378 |
| `day_of_week` | numeric | OK | 0.0006 | KS=0.0096 (p=1) | 0.00% | mean 2.9976 -> 2.9901 |
| `concurrent_jobs` | numeric | OK | 0.0052 | KS=0.0239 (p=0.513) | 0.00% | mean 10.0263 -> 9.8166 |
| `queue_depth` | numeric | OK | 0.0079 | KS=0.0117 (p=0.997) | 0.00% | mean 74.9178 -> 74.6286 |
| `dest_latency_ms` | numeric | OK | 0.0086 | KS=0.0203 (p=0.712) | 0.00% | mean 111.7096 -> 108.0244 |
| `chunk_size_mb` | numeric | OK | 0.0026 | KS=0.0304 (p=0.226) | 0.00% | mean 24.8433 -> 25.8549 |
| `quota_warning` | numeric | OK | 0.0005 | KS=0.0089 (p=1) | 0.00% | mean 0.0813 -> 0.0877 |
| `tenant_id` | categorical | OK | 0.0374 | TV=0.0707 | unseen=0.00% (0) | max_shift=0.0099 |
| `file_type` | categorical | OK | 0.0071 | TV=0.0373 | unseen=0.00% (0) | max_shift=0.0158 |
| `protocol` | categorical | OK | 0.0018 | TV=0.0200 | unseen=0.00% (0) | max_shift=0.0130 |
| `source` | categorical | OK | 0.0013 | TV=0.0154 | unseen=0.00% (0) | max_shift=0.0129 |
| `region` | categorical | OK | 0.0056 | TV=0.0285 | unseen=0.00% (0) | max_shift=0.0271 |
| `chunk_size_mb` | categorical | OK | 0.0026 | TV=0.0221 | unseen=0.00% (0) | max_shift=0.0158 |

## Batch: `week_2026-06-05` (n=1529, status=**OK**)

Flagged features: None

| Feature | Type | Status | PSI | KS Stat / TV Dist | Unseen / OOR | Notes |
|---|---|---|---:|---:|---:|---|
| `size_mb` | numeric | OK | 0.0087 | KS=0.0314 (p=0.194) | 0.00% | mean 881.8767 -> 1001.187 |
| `hour_of_day` | numeric | OK | 0.0080 | KS=0.0223 (p=0.597) | 0.00% | mean 11.5023 -> 11.6239 |
| `day_of_week` | numeric | OK | 0.0021 | KS=0.0322 (p=0.172) | 0.00% | mean 2.9976 -> 3.07 |
| `concurrent_jobs` | numeric | OK | 0.0069 | KS=0.0208 (p=0.684) | 0.00% | mean 10.0263 -> 9.8542 |
| `queue_depth` | numeric | OK | 0.0049 | KS=0.0212 (p=0.66) | 0.00% | mean 74.9178 -> 74.3898 |
| `dest_latency_ms` | numeric | OK | 0.0065 | KS=0.0267 (p=0.366) | 0.07% | mean 111.7096 -> 117.8215 |
| `chunk_size_mb` | numeric | OK | 0.0013 | KS=0.0176 (p=0.853) | 0.00% | mean 24.8433 -> 24.1308 |
| `quota_warning` | numeric | OK | 0.0011 | KS=0.0062 (p=1) | 0.00% | mean 0.0813 -> 0.0726 |
| `tenant_id` | categorical | OK | 0.0337 | TV=0.0734 | unseen=0.00% (0) | max_shift=0.0085 |
| `file_type` | categorical | OK | 0.0015 | TV=0.0167 | unseen=0.00% (0) | max_shift=0.0078 |
| `protocol` | categorical | OK | 0.0008 | TV=0.0131 | unseen=0.00% (0) | max_shift=0.0077 |
| `source` | categorical | OK | 0.0002 | TV=0.0071 | unseen=0.00% (0) | max_shift=0.0047 |
| `region` | categorical | OK | 0.0023 | TV=0.0168 | unseen=0.00% (0) | max_shift=0.0163 |
| `chunk_size_mb` | categorical | OK | 0.0025 | TV=0.0191 | unseen=0.00% (0) | max_shift=0.0168 |

## Batch: `week_2026-06-12` (n=1557, status=**OK**)

Flagged features: None

| Feature | Type | Status | PSI | KS Stat / TV Dist | Unseen / OOR | Notes |
|---|---|---|---:|---:|---:|---|
| `size_mb` | numeric | OK | 0.0069 | KS=0.0302 (p=0.224) | 0.00% | mean 881.8767 -> 918.8888 |
| `hour_of_day` | numeric | OK | 0.0049 | KS=0.0215 (p=0.632) | 0.00% | mean 11.5023 -> 11.7148 |
| `day_of_week` | numeric | OK | 0.0027 | KS=0.0243 (p=0.479) | 0.00% | mean 2.9976 -> 3.0668 |
| `concurrent_jobs` | numeric | OK | 0.0053 | KS=0.0149 (p=0.949) | 0.00% | mean 10.0263 -> 10.034 |
| `queue_depth` | numeric | OK | 0.0091 | KS=0.0393 (p=0.0496) | 0.00% | mean 74.9178 -> 76.0893 |
| `dest_latency_ms` | numeric | OK | 0.0018 | KS=0.0168 (p=0.883) | 0.00% | mean 111.7096 -> 109.0816 |
| `chunk_size_mb` | numeric | OK | 0.0008 | KS=0.0161 (p=0.912) | 0.00% | mean 24.8433 -> 25.0379 |
| `quota_warning` | numeric | OK | 0.0005 | KS=0.0037 (p=1) | 0.00% | mean 0.0813 -> 0.0751 |
| `tenant_id` | categorical | OK | 0.0301 | TV=0.0703 | unseen=0.00% (0) | max_shift=0.0074 |
| `file_type` | categorical | OK | 0.0053 | TV=0.0300 | unseen=0.00% (0) | max_shift=0.0164 |
| `protocol` | categorical | OK | 0.0029 | TV=0.0198 | unseen=0.00% (0) | max_shift=0.0177 |
| `source` | categorical | OK | 0.0007 | TV=0.0114 | unseen=0.00% (0) | max_shift=0.0107 |
| `region` | categorical | OK | 0.0016 | TV=0.0151 | unseen=0.00% (0) | max_shift=0.0151 |
| `chunk_size_mb` | categorical | OK | 0.0010 | TV=0.0148 | unseen=0.00% (0) | max_shift=0.0086 |

## Batch: `week_2026-06-19` (n=1608, status=**OK**)

Flagged features: None

| Feature | Type | Status | PSI | KS Stat / TV Dist | Unseen / OOR | Notes |
|---|---|---|---:|---:|---:|---|
| `size_mb` | numeric | OK | 0.0075 | KS=0.0165 (p=0.887) | 0.00% | mean 881.8767 -> 919.3794 |
| `hour_of_day` | numeric | OK | 0.0072 | KS=0.0133 (p=0.981) | 0.00% | mean 11.5023 -> 11.5149 |
| `day_of_week` | numeric | OK | 0.0045 | KS=0.0166 (p=0.886) | 0.00% | mean 2.9976 -> 2.9876 |
| `concurrent_jobs` | numeric | OK | 0.0029 | KS=0.0111 (p=0.998) | 0.00% | mean 10.0263 -> 10.0106 |
| `queue_depth` | numeric | OK | 0.0063 | KS=0.0244 (p=0.454) | 0.00% | mean 74.9178 -> 73.4527 |
| `dest_latency_ms` | numeric | OK | 0.0023 | KS=0.0186 (p=0.784) | 0.00% | mean 111.7096 -> 117.0019 |
| `chunk_size_mb` | numeric | OK | 0.0037 | KS=0.0246 (p=0.446) | 0.00% | mean 24.8433 -> 23.7537 |
| `quota_warning` | numeric | OK | 0.0041 | KS=0.0141 (p=0.965) | 0.00% | mean 0.0813 -> 0.0647 |
| `tenant_id` | categorical | OK | 0.0240 | TV=0.0640 | unseen=0.00% (0) | max_shift=0.0059 |
| `file_type` | categorical | OK | 0.0029 | TV=0.0217 | unseen=0.00% (0) | max_shift=0.0132 |
| `protocol` | categorical | OK | 0.0019 | TV=0.0190 | unseen=0.00% (0) | max_shift=0.0129 |
| `source` | categorical | OK | 0.0015 | TV=0.0161 | unseen=0.00% (0) | max_shift=0.0147 |
| `region` | categorical | OK | 0.0035 | TV=0.0239 | unseen=0.00% (0) | max_shift=0.0239 |
| `chunk_size_mb` | categorical | OK | 0.0040 | TV=0.0274 | unseen=0.00% (0) | max_shift=0.0221 |

## Batch: `week_2026-06-26` (n=1174, status=**CRITICAL**)

Flagged features: day_of_week

| Feature | Type | Status | PSI | KS Stat / TV Dist | Unseen / OOR | Notes |
|---|---|---|---:|---:|---:|---|
| `size_mb` | numeric | OK | 0.0034 | KS=0.0296 (p=0.365) | 0.00% | mean 881.8767 -> 1101.7833 |
| `hour_of_day` | numeric | OK | 0.0038 | KS=0.0213 (p=0.77) | 0.00% | mean 11.5023 -> 11.7215 |
| `day_of_week` | numeric | CRITICAL | 3.5423 | KS=0.2205 (p=4.99e-41) | 0.00% | mean 2.9976 -> 3.3441 |
| `concurrent_jobs` | numeric | OK | 0.0056 | KS=0.0229 (p=0.691) | 0.00% | mean 10.0263 -> 10.2232 |
| `queue_depth` | numeric | OK | 0.0088 | KS=0.0394 (p=0.101) | 0.00% | mean 74.9178 -> 73.1857 |
| `dest_latency_ms` | numeric | OK | 0.0093 | KS=0.0374 (p=0.135) | 0.00% | mean 111.7096 -> 107.5409 |
| `chunk_size_mb` | numeric | OK | 0.0015 | KS=0.0056 (p=1) | 0.00% | mean 24.8433 -> 24.8756 |
| `quota_warning` | numeric | OK | 0.0000 | KS=0.0021 (p=1) | 0.00% | mean 0.0813 -> 0.0809 |
| `tenant_id` | categorical | OK | 0.0455 | TV=0.0919 | unseen=0.00% (0) | max_shift=0.0095 |
| `file_type` | categorical | OK | 0.0043 | TV=0.0253 | unseen=0.00% (0) | max_shift=0.0148 |
| `protocol` | categorical | OK | 0.0041 | TV=0.0258 | unseen=0.00% (0) | max_shift=0.0232 |
| `source` | categorical | OK | 0.0017 | TV=0.0169 | unseen=0.00% (0) | max_shift=0.0159 |
| `region` | categorical | OK | 0.0027 | TV=0.0183 | unseen=0.00% (0) | max_shift=0.0183 |
| `chunk_size_mb` | categorical | OK | 0.0030 | TV=0.0230 | unseen=0.00% (0) | max_shift=0.0178 |

## Batch: `eval_month_2026_06` (n=6743, status=**OK**)

Flagged features: None

| Feature | Type | Status | PSI | KS Stat / TV Dist | Unseen / OOR | Notes |
|---|---|---|---:|---:|---:|---|
| `size_mb` | numeric | OK | 0.0025 | KS=0.0164 (p=0.416) | 0.00% | mean 881.8767 -> 969.3723 |
| `hour_of_day` | numeric | OK | 0.0018 | KS=0.0115 (p=0.837) | 0.00% | mean 11.5023 -> 11.6089 |
| `day_of_week` | numeric | OK | 0.0073 | KS=0.0321 (p=0.00523) | 0.00% | mean 2.9976 -> 2.8937 |
| `concurrent_jobs` | numeric | OK | 0.0008 | KS=0.0075 (p=0.997) | 0.00% | mean 10.0263 -> 9.9816 |
| `queue_depth` | numeric | OK | 0.0037 | KS=0.0181 (p=0.301) | 0.00% | mean 74.9178 -> 74.2996 |
| `dest_latency_ms` | numeric | OK | 0.0013 | KS=0.0147 (p=0.562) | 0.01% | mean 111.7096 -> 113.2419 |
| `chunk_size_mb` | numeric | OK | 0.0003 | KS=0.0055 (p=1) | 0.00% | mean 24.8433 -> 24.6021 |
| `quota_warning` | numeric | OK | 0.0008 | KS=0.0051 (p=1) | 0.00% | mean 0.0813 -> 0.0737 |
| `tenant_id` | categorical | OK | 0.0066 | TV=0.0333 | unseen=0.00% (0) | max_shift=0.0035 |
| `file_type` | categorical | OK | 0.0018 | TV=0.0186 | unseen=0.00% (0) | max_shift=0.0095 |
| `protocol` | categorical | OK | 0.0007 | TV=0.0121 | unseen=0.00% (0) | max_shift=0.0085 |
| `source` | categorical | OK | 0.0003 | TV=0.0075 | unseen=0.00% (0) | max_shift=0.0070 |
| `region` | categorical | OK | 0.0010 | TV=0.0145 | unseen=0.00% (0) | max_shift=0.0095 |
| `chunk_size_mb` | categorical | OK | 0.0004 | TV=0.0085 | unseen=0.00% (0) | max_shift=0.0060 |
