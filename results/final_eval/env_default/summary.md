# Final evaluation: eval_final.yaml (env env_default.yaml)

Deterministic policies, one episode per seed. Success shown with a 95% Wilson interval. 'Blocked' = an obstacle footprint (+ blocking_margin) intersects the straight start->goal segment.

## selection: 100 seeds (98 with a blocked straight path)

| Policy | Success [95% CI] | Collision | OOB | Timeout | Mean steps | Path eff. | Blocked-path success (n=98) | Clear-path success (n=2) |
|---|---|---|---|---|---|---|---|---|
| random | 0.0% [0%, 4%] | 82.0% | 13.0% | 5.0% | 383 | nan | 0.0% [0%, 4%] | 0.0% [0%, 66%] |
| go_to_goal | 20.0% [13%, 29%] | 80.0% | 0.0% | 0.0% | 77 | 0.99 | 18.4% [12%, 27%] | 100.0% [34%, 100%] |
| potential_field_untuned | 73.0% [64%, 81%] | 7.0% | 0.0% | 20.0% | 287 | 0.96 | 72.4% [63%, 80%] | 100.0% [34%, 100%] |
| potential_field_tuned | 86.0% [78%, 91%] | 1.0% | 0.0% | 13.0% | 292 | 0.97 | 85.7% [77%, 91%] | 100.0% [34%, 100%] |
| ppo_v0_best | 76.0% [67%, 83%] | 15.0% | 8.0% | 1.0% | 153 | 0.87 | 75.5% [66%, 83%] | 100.0% [34%, 100%] |
| ppo_v0_final | 13.0% [8%, 21%] | 72.0% | 15.0% | 0.0% | 146 | 0.56 | 12.2% [7%, 20%] | 50.0% [9%, 91%] |
| ppo_stable_best | 87.0% [79%, 92%] | 8.0% | 5.0% | 0.0% | 167 | 0.84 | 86.7% [79%, 92%] | 100.0% [34%, 100%] |
| ppo_stable_final | 87.0% [79%, 92%] | 6.0% | 6.0% | 1.0% | 168 | 0.84 | 86.7% [79%, 92%] | 100.0% [34%, 100%] |

## heldout: 500 seeds (471 with a blocked straight path)

| Policy | Success [95% CI] | Collision | OOB | Timeout | Mean steps | Path eff. | Blocked-path success (n=471) | Clear-path success (n=29) |
|---|---|---|---|---|---|---|---|---|
| random | 0.0% [0%, 1%] | 78.2% | 14.6% | 7.2% | 376 | nan | 0.0% [0%, 1%] | 0.0% [0%, 12%] |
| go_to_goal | 23.2% [20%, 27%] | 76.8% | 0.0% | 0.0% | 81 | 0.99 | 18.5% [15%, 22%] | 100.0% [88%, 100%] |
| potential_field_untuned | 69.4% [65%, 73%] | 6.4% | 0.0% | 24.2% | 304 | 0.96 | 67.7% [63%, 72%] | 96.6% [83%, 99%] |
| potential_field_tuned | 85.6% [82%, 88%] | 2.2% | 0.0% | 12.2% | 282 | 0.97 | 84.7% [81%, 88%] | 100.0% [88%, 100%] |
| ppo_v0_best | 75.0% [71%, 79%] | 18.0% | 6.0% | 1.0% | 150 | 0.86 | 73.7% [70%, 77%] | 96.6% [83%, 99%] |
| ppo_v0_final | 10.6% [8%, 14%] | 71.2% | 18.2% | 0.0% | 163 | 0.50 | 9.8% [7%, 13%] | 24.1% [12%, 42%] |
| ppo_stable_best | 88.6% [86%, 91%] | 8.4% | 2.6% | 0.4% | 170 | 0.85 | 88.3% [85%, 91%] | 93.1% [78%, 98%] |
| ppo_stable_final | 89.2% [86%, 92%] | 8.2% | 2.6% | 0.0% | 165 | 0.85 | 89.0% [86%, 91%] | 93.1% [78%, 98%] |
