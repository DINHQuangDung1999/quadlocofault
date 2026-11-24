"""Observation manager that records the policy sample in its history group."""

from math import prod

import torch

from isaaclab.managers import ObservationManager
from isaaclab.utils.buffers import CircularBuffer


class SharedHistoryObservationManager(ObservationManager):
    """Keep the current policy observation and newest history frame identical.

    The policy group performs noise, clipping, and scaling once. The history
    group stores those processed samples, including the sampled sensor noise.
    Other observation groups retain the standard Isaac Lab behavior.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if "history" not in self._group_obs_term_names:
            return
        if "policy" not in self._group_obs_term_names:
            raise ValueError("A shared history group requires a policy observation group.")
        policy_names = self._group_obs_term_names["policy"]
        history_names = self._group_obs_term_names["history"]
        if policy_names != history_names:
            raise ValueError("Shared history requires policy and history terms in the same order.")
        if not self._group_obs_concatenate["policy"] or not self._group_obs_concatenate["history"]:
            raise ValueError("Shared history requires concatenated policy and history groups.")
        policy_cfgs = self._group_obs_term_cfgs["policy"]
        history_cfgs = self._group_obs_term_cfgs["history"]
        for name, policy_cfg, history_cfg, policy_dim, history_dim in zip(
            policy_names,
            policy_cfgs,
            history_cfgs,
            self._group_obs_term_dim["policy"],
            self._group_obs_term_dim["history"],
        ):
            if (policy_cfg.scale, policy_cfg.clip) != (history_cfg.scale, history_cfg.clip):
                raise ValueError(f"Shared history term '{name}' must use the policy scale and clip.")
            if history_cfg.history_length <= 0 or history_cfg.flatten_history_dim:
                raise ValueError(f"Shared history term '{name}' requires unflattened history.")
            if history_dim[1:] != policy_dim:
                raise ValueError(f"Shared history term '{name}' must have the policy observation shape.")

    def compute(self, update_history: bool = False):
        if "history" not in self._group_obs_term_names:
            return super().compute(update_history=update_history)

        obs_buffer = {}
        for group_name in self._group_obs_term_names:
            if group_name == "history":
                if "policy" not in obs_buffer:
                    raise RuntimeError("The policy group must precede the history group.")
                obs_buffer[group_name] = self._history_from_policy(
                    obs_buffer["policy"], update_history=update_history
                )
            else:
                obs_buffer[group_name] = self.compute_group(group_name, update_history=update_history)
        self._obs_buffer = obs_buffer
        return obs_buffer

    def _history_from_policy(self, policy_obs: torch.Tensor, update_history: bool) -> torch.Tensor:
        history_terms = []
        offset = 0
        for name, dim in zip(self._group_obs_term_names["policy"], self._group_obs_term_dim["policy"]):
            width = prod(dim)
            sample = policy_obs[:, offset : offset + width].reshape(self._env.num_envs, *dim)
            offset += width
            circular_buffer: CircularBuffer = self._group_obs_term_history_buffer["history"][name]
            if update_history:
                circular_buffer.append(sample)
            elif circular_buffer._buffer is None:
                # Match Isaac Lab's behavior before the first simulation step.
                circular_buffer = CircularBuffer(
                    max_len=circular_buffer.max_length,
                    batch_size=circular_buffer.batch_size,
                    device=circular_buffer.device,
                )
                circular_buffer.append(sample)
            history_terms.append(circular_buffer.buffer)
        if offset != policy_obs.shape[-1]:
            raise ValueError("Policy observation dimensions do not match the shared history terms.")
        return torch.cat(history_terms, dim=self._group_obs_concatenate_dim["history"])
