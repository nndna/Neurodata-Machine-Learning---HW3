| model | test_acc | params | param_memory_mb | sec_per_epoch | peak_train_mem_mb | inference_ms_per_image |
|---|---|---|---|---|---|---|
| MLP | 0.5524 | 3805450 | 14.5166 | 0.9731 | 100.5171 | 0.0027 |
| CNN | 0.8410 | 1462730 | 5.5799 | 8.6023 | 1616.7739 | 0.0709 |
| Hybrid (CNN stem only) | 0.7738 | 117450 | 0.4480 | 7.6392 | 1594.7441 | 0.0657 |
| Hybrid CNN + Mixer | 0.8178 | 449482 | 1.7146 | 13.1594 | 1599.8145 | 0.1079 |
