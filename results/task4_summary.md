| model | test_acc | params | param_memory_mb | sec_per_epoch | peak_train_mem_mb | inference_ms_per_image |
|---|---|---|---|---|---|---|
| MLP | 0.5591 | 3805450 | 14.5166 | 2.6743 | nan | 0.0093 |
| CNN | 0.8350 | 1462730 | 5.5799 | 100.1590 | nan | 0.8105 |
| Hybrid (CNN stem only) | 0.7752 | 117450 | 0.4480 | 76.0991 | nan | 0.5774 |
| Hybrid CNN + Mixer | 0.8124 | 449482 | 1.7146 | 129.0668 | nan | 0.9142 |
