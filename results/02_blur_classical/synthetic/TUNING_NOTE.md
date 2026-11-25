# Where the blur parameters come from (all from validation scenes, never test)

- unsharp (amount 1.0, radius 2.0) and wiener_unmodified (K = 0.01): tuned in this run on
  10 validation scenes (`--tune-max-scenes 10`), 2026-11-17.
- rl_unmodified (30 iterations): taken from the earlier sample tuning
  (results/02_blur_mpc1, 10 validation scenes at 1 image per class). RL tuning in this run
  was stopped after 1 of 10 scenes because it was starved of CPU by the parallel
  low-light workers (about 4 h to finish). No tune_val.csv is written for this run.
- wiener_adapted and rl_adapted choose K / iterations per image by classifier entropy and
  have nothing to tune.
