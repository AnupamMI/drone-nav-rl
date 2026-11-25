# Final evaluation: eval_final.yaml (env env_easy.yaml)

Deterministic policies, one episode per seed. Success shown with a 95% Wilson interval. 'Blocked' = an obstacle footprint (+ blocking_margin) intersects the straight start->goal segment.

## selection: 100 seeds (31 with a blocked straight path)

| Policy | Success [95% CI] | Collision | OOB | Timeout | Mean steps | Path eff. | Blocked-path success (n=31) | Clear-path success (n=69) |
|---|---|---|---|---|---|---|---|---|
| potential_field_tuned | 97.0% [92%, 99%] | 0.0% | 0.0% | 3.0% | 131 | 0.99 | 90.3% [75%, 97%] | 100.0% [95%, 100%] |
| ppo_curriculum_best | 99.0% [95%, 100%] | 1.0% | 0.0% | 0.0% | 100 | 0.94 | 100.0% [89%, 100%] | 98.6% [92%, 100%] |
| ppo_curriculum_final | 100.0% [96%, 100%] | 0.0% | 0.0% | 0.0% | 103 | 0.94 | 100.0% [89%, 100%] | 100.0% [95%, 100%] |

## heldout: 500 seeds (129 with a blocked straight path)

| Policy | Success [95% CI] | Collision | OOB | Timeout | Mean steps | Path eff. | Blocked-path success (n=129) | Clear-path success (n=371) |
|---|---|---|---|---|---|---|---|---|
| potential_field_tuned | 97.8% [96%, 99%] | 0.2% | 0.0% | 2.0% | 127 | 0.99 | 91.5% [85%, 95%] | 100.0% [99%, 100%] |
| ppo_curriculum_best | 99.6% [99%, 100%] | 0.2% | 0.2% | 0.0% | 103 | 0.94 | 98.4% [95%, 100%] | 100.0% [99%, 100%] |
| ppo_curriculum_final | 99.0% [98%, 100%] | 0.6% | 0.2% | 0.2% | 103 | 0.94 | 96.9% [92%, 99%] | 99.7% [98%, 100%] |
