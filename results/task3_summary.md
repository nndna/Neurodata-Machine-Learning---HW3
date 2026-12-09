| run | test_acc | best_val_acc | final_train_acc | final_gap_acc | sec_per_epoch |
|---|---|---|---|---|---|
| No augmentation | 0.8399 | 0.8454 | 1.0000 | 0.1550 | 8.5994 |
| Augmented (crop+rot+zoom+hflip) | 0.8601 | 0.8644 | 0.8911 | 0.0277 | 8.8051 |
| Only random crop | 0.8719 | 0.8804 | 0.9640 | 0.0856 | 8.7658 |
| Only rotation | 0.8419 | 0.8568 | 0.9962 | 0.1414 | 8.7614 |
| Only zoom | 0.8404 | 0.8576 | 0.9993 | 0.1467 | 8.7503 |
| Only horizontal flip | 0.8606 | 0.8766 | 1.0000 | 0.1244 | 8.7641 |
| Only vertical flip | 0.8054 | 0.8186 | 0.9991 | 0.1817 | 8.7690 |
| All five incl. vertical flip | 0.8003 | 0.8104 | 0.8265 | 0.0161 | 8.8022 |
