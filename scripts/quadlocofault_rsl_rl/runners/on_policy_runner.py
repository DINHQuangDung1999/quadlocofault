# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import time
import torch

import rsl_rl
from algorithms import PPO, PPOFTNet, PPOPINN, PPODreamFLEX, PPOGCN, PPOEquivGCN, PPOEquivGCNMotorDeficit, PPOEquivGCNJointFaultStrength, PPOGo2MS
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.env import VecEnv
from rsl_rl.utils import check_nan, resolve_callable
from rsl_rl.utils.logger import Logger

def check_finite(obs, rewards: torch.Tensor, dones: torch.Tensor) -> None:
    """Replace any NaN or Inf values in environment outputs with zeros."""

    def _zero_non_finite(tensor: torch.Tensor) -> None:
        if tensor.is_floating_point() or tensor.is_complex():
            if not torch.isfinite(tensor).all():
                tensor.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

    for tensor in obs.values():
        _zero_non_finite(tensor)
    _zero_non_finite(rewards)
    _zero_non_finite(dones)

class CustomOnPolicyRunner(OnPolicyRunner):
    """Custom On-policy runner for training and evaluation."""

    alg: PPOFTNet | PPOPINN | PPODreamFLEX | PPOGCN | PPOEquivGCN
    """The actor-critic algorithm."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        """Construct the runner, algorithm, and logging stack."""
        self.env = env
        self.cfg = train_cfg
        self.device = device
        
        # Setup multi-GPU training if enabled
        self._configure_multi_gpu()

        # Query observations from the environment for algorithm construction
        obs = self.env.get_observations()
        # breakpoint()
        algorithms = {
                        "PPOGo2MS": PPOGo2MS,
                        "PPO": PPO,
                        "PPOFTNet": PPOFTNet,
                        "PPOPINN": PPOPINN,
                        "PPODreamFLEX": PPODreamFLEX,
                        "PPOGCN": PPOGCN,
                        "PPOEquivGCN": PPOEquivGCN,
                        "PPOEquivGCNMotorDeficit": PPOEquivGCNMotorDeficit,
                        "PPOEquivGCNJointFaultStrength": PPOEquivGCNJointFaultStrength,
                    }
        # Create the algorithm
        alg_class: PPOFTNet | PPOPINN | PPODreamFLEX | PPOGCN | PPOEquivGCN = algorithms[
            self.cfg["algorithm"]["class_name"]
        ]
        self.alg = alg_class.construct_algorithm(obs, self.env, self.cfg, self.device)

        # Create the logger
        self.logger = Logger(
            log_dir=log_dir,
            cfg=self.cfg,
            env_cfg=self.env.cfg,
            num_envs=self.env.num_envs,
            is_distributed=self.is_distributed,
            gpu_world_size=self.gpu_world_size,
            gpu_global_rank=self.gpu_global_rank,
            device=self.device,
        )

        self.current_learning_iteration = 0

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Run the learning loop for the specified number of iterations."""
        # Randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # Start learning
        obs = self.env.get_observations().to(self.device)
        check_finite(obs, torch.zeros(self.env.num_envs, device=obs.device), torch.zeros(self.env.num_envs, device=obs.device))
        self.alg.train_mode()  # switch to train mode (for dropout for example)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # Initialize the logging writer
        self.logger.init_logging_writer()

        # Start training
        start_it = self.current_learning_iteration
        total_it = start_it + num_learning_iterations
        for it in range(start_it, total_it):
            start = time.time()
            # Rollout
            with torch.no_grad():
                for _ in range(self.cfg["num_steps_per_env"]):
                    # Sample actions
                    actions = self.alg.act(obs)
                    # Step the environment
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    # Check for NaN values from the environment
                    if self.cfg.get("check_for_nan", True):
                        check_nan(obs, rewards, dones)
                        check_finite(obs, rewards, dones)
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    # Process the step
                    self.alg.process_env_step(obs, rewards, dones, extras)
                    # Extract intrinsic rewards if RND is used (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.cfg["algorithm"]["rnd_cfg"] else None
                    # Book keeping
                    self.logger.process_env_step(rewards, dones, extras, intrinsic_rewards)

                stop = time.time()
                collect_time = stop - start
                start = stop

                # Compute returns
                self.alg.compute_returns(obs)

            # Update policy
            loss_dict = self.alg.update()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            # Log information
            self.logger.log(
                it=it,
                start_it=start_it,
                total_it=total_it,
                collect_time=collect_time,
                learn_time=learn_time,
                loss_dict=loss_dict,
                learning_rate=self.alg.learning_rate,
                action_std=self.alg.get_policy().output_std,
                rnd_weight=self.alg.rnd.weight if self.cfg["algorithm"]["rnd_cfg"] else None,
            )

            # Save model
            if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
                self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))  # type: ignore

        # Save the final model after training and stop the logging writer
        if self.logger.writer is not None:
            self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))  # type: ignore
            self.logger.stop_logging_writer()
