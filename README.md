# Rollout Data

State-action pairs collected from trained SAC policies (soft actor-critic) rolled out in MuJoCo environments. Each `.npz` file contains 100k timesteps from one rollout. 10 rollouts per env, 3M pairs total.

## Structure

- `halfcheetah/rollout_seed{0-9}.npz` — obs (17,), act (6,)
- `hopper/rollout_seed{0-9}.npz` — obs (11,), act (3,)
- `walker2d/rollout_seed{0-9}.npz` — obs (17,), act (6,)

## Loading

```python
import numpy as np
d = np.load("rollout_data/halfcheetah/rollout_seed0.npz")
states, actions = d["states"], d["actions"]  # float32, shapes (100000, obs_dim) and (100000, act_dim)
# also available: d["rewards"] (float32), d["dones"] (bool) for episode boundaries
```

## Regenerating

```bash
/opt/miniconda3/envs/pearl/bin/python collect_rollouts.py  # ~5 min, outputs to rollout_data/
```
