# Final evaluation: eval_final.yaml (env env_easy.yaml)

Deterministic policies, one episode per seed. Success shown with a 95% Wilson interval. 'Blocked' = an obstacle footprint (+ blocking_margin) intersects the straight start->goal segment.

## selection: 100 seeds (31 with a blocked straight path)

| Policy | Success [95% CI] | Collision | OOB | Timeout | Mean steps | Path eff. | Blocked-path success (n=31) | Clear-path success (n=69) |
|---|---|---|---|---|---|---|---|---|
| random | 0.0% [0%, 4%] | 46.0% | 5.0% | 49.0% | 327 | nan | 0.0% [-0%, 11%] | 0.0% [0%, 5%] |
| go_to_goal | 82.0% [73%, 88%] | 18.0% | 0.0% | 0.0% | 99 | 0.99 | 41.9% [26%, 59%] | 100.0% [95%, 100%] |
| potential_field_untuned | 95.0% [89%, 98%] | 0.0% | 0.0% | 5.0% | 127 | 0.99 | 83.9% [67%, 93%] | 100.0% [95%, 100%] |
| potential_field_tuned | 97.0% [92%, 99%] | 0.0% | 0.0% | 3.0% | 131 | 0.99 | 90.3% [75%, 97%] | 100.0% [95%, 100%] |
| ppo_v0_best | 100.0% [96%, 100%] | 0.0% | 0.0% | 0.0% | 110 | 0.94 | 100.0% [89%, 100%] | 100.0% [95%, 100%] |
| ppo_v0_final | 74.0% [65%, 82%] | 13.0% | 12.0% | 1.0% | 142 | 0.83 | 41.9% [26%, 59%] | 88.4% [79%, 94%] |
| ppo_stable_best | 100.0% [96%, 100%] | 0.0% | 0.0% | 0.0% | 104 | 0.94 | 100.0% [89%, 100%] | 100.0% [95%, 100%] |
| ppo_stable_final | 96.0% [90%, 98%] | 4.0% | 0.0% | 0.0% | 102 | 0.95 | 87.1% [71%, 95%] | 100.0% [95%, 100%] |

## heldout: 500 seeds (129 with a blocked straight path)

| Policy | Success [95% CI] | Collision | OOB | Timeout | Mean steps | Path eff. | Blocked-path success (n=129) | Clear-path success (n=371) |
|---|---|---|---|---|---|---|---|---|
| random | 0.0% [0%, 1%] | 48.4% | 8.0% | 43.6% | 333 | nan | 0.0% [0%, 3%] | 0.0% [0%, 1%] |
| go_to_goal | 84.6% [81%, 87%] | 15.4% | 0.0% | 0.0% | 102 | 0.99 | 40.3% [32%, 49%] | 100.0% [99%, 100%] |
| potential_field_untuned | 97.8% [96%, 99%] | 0.0% | 0.0% | 2.2% | 122 | 0.98 | 91.5% [85%, 95%] | 100.0% [99%, 100%] |
| potential_field_tuned | 97.8% [96%, 99%] | 0.2% | 0.0% | 2.0% | 127 | 0.99 | 91.5% [85%, 95%] | 100.0% [99%, 100%] |
| ppo_v0_best | 98.4% [97%, 99%] | 1.4% | 0.2% | 0.0% | 111 | 0.94 | 93.8% [88%, 97%] | 100.0% [99%, 100%] |
| ppo_v0_final | 78.8% [75%, 82%] | 13.2% | 7.2% | 0.8% | 132 | 0.86 | 43.4% [35%, 52%] | 91.1% [88%, 94%] |
| ppo_stable_best | 97.4% [96%, 98%] | 2.4% | 0.2% | 0.0% | 105 | 0.94 | 91.5% [85%, 95%] | 99.5% [98%, 100%] |
| ppo_stable_final | 97.2% [95%, 98%] | 2.6% | 0.2% | 0.0% | 105 | 0.94 | 90.7% [84%, 95%] | 99.5% [98%, 100%] |
