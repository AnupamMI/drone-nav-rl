# Final evaluation: eval_final.yaml (env env_default.yaml)

Deterministic policies, one episode per seed. Success shown with a 95% Wilson interval. 'Blocked' = an obstacle footprint (+ blocking_margin) intersects the straight start->goal segment.

## selection: 100 seeds (98 with a blocked straight path)

| Policy | Success [95% CI] | Collision | OOB | Timeout | Mean steps | Path eff. | Blocked-path success (n=98) | Clear-path success (n=2) |
|---|---|---|---|---|---|---|---|---|
| potential_field_tuned | 86.0% [78%, 91%] | 1.0% | 0.0% | 13.0% | 292 | 0.97 | 85.7% [77%, 91%] | 100.0% [34%, 100%] |
| ppo_curriculum_best | 97.0% [92%, 99%] | 0.0% | 2.0% | 1.0% | 150 | 0.88 | 96.9% [91%, 99%] | 100.0% [34%, 100%] |
| ppo_curriculum_final | 94.0% [88%, 97%] | 4.0% | 1.0% | 1.0% | 147 | 0.89 | 93.9% [87%, 97%] | 100.0% [34%, 100%] |

## heldout: 500 seeds (471 with a blocked straight path)

| Policy | Success [95% CI] | Collision | OOB | Timeout | Mean steps | Path eff. | Blocked-path success (n=471) | Clear-path success (n=29) |
|---|---|---|---|---|---|---|---|---|
| potential_field_tuned | 85.6% [82%, 88%] | 2.2% | 0.0% | 12.2% | 282 | 0.97 | 84.7% [81%, 88%] | 100.0% [88%, 100%] |
| ppo_curriculum_best | 95.6% [93%, 97%] | 2.2% | 2.2% | 0.0% | 146 | 0.88 | 95.3% [93%, 97%] | 100.0% [88%, 100%] |
| ppo_curriculum_final | 93.6% [91%, 95%] | 6.2% | 0.2% | 0.0% | 142 | 0.88 | 93.2% [91%, 95%] | 100.0% [88%, 100%] |
