| model | weight_decay_final_training | device | test_acc | test_loss | params | param_memory_mb | peak_train_mem_mb | sec_per_epoch | inference_ms_per_image | best_val_epoch | n_configs_searched | total_search_time_s | best_config |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MLP | 0.0000 | Tesla T4 | 0.5524 | 1.5518 | 3805450 | 14.5166 | 83.2671 | 0.9510 | 0.0025 | 10 | 8 | 153.9589 | {'hidden': (1024, 512, 256), 'lr': 0.0003, 'dropout': 0.0} |
| CNN | 0.0000 | Tesla T4 | 0.8414 | 0.8362 | 1462730 | 5.5799 | 1616.2739 | 8.5856 | 0.0708 | 21 | 8 | 1515.6967 | {'c': 64, 'lr': 0.001, 'dropout': 0.0} |
