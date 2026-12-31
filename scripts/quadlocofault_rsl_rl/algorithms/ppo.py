# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain
from tensordict import TensorDict


from rsl_rl.env import VecEnv
from rsl_rl.extensions import RandomNetworkDistillation, resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.utils import resolve_callable, resolve_obs_groups, resolve_optimizer

# from rsl_rl.storage import RolloutStorage
from storage import RolloutStorage

from rsl_rl.algorithms import PPO 
from models import FTNetActor, DreamFLEXActor, EquivGCNActor, StagedFaultGraphActor, StagedFaultGraphPooledActor, StagedFaultGraphSidePooledActor, StagedFaultGraphNoFaultActor, NoFaultSixGCNActor, StagedFaultGraphTCNActor, StagedFaultGraphPreGraphTCNActor, StagedFaultGraphPairedFaultActor, EGALTinyTCNActor, EGALFlattenedTCNActor, EGALFlattenedTCNMLPFaultActor, EGALDeepFaultActor, EGALDeepFaultIndependentJointActor, EGALDeepFaultSidePooledActor, EGALDeepFaultSidePooledOrbitActor, EGALDeepFaultSidePooledFrontRearEdgeActor, EGALFaultLatent16Actor, EGALDeepFaultLatent16Actor
from models import EGALDeepFaultNoSymmetryActor
from models import EGALJointFaultStrengthActor, EGALDeepFaultFlatGCNActor
from models.equiv_gcn_actor import GCNTemporalEncoder
from models.msppo_actor import MSPPOActor, MSPPOInvariantCritic, MSPPOV2Actor, MSPPOV2Critic, MSPPOV4Actor, MSPPOV5Actor

def get_grad_norm(parameters, norm_type=2):
    parameters = [p for p in parameters if p.grad is not None]
    if len(parameters) == 0:
        return torch.tensor(0.)

    device = parameters[0].grad.device
    total_norm = torch.norm(
        torch.stack([
            torch.norm(p.grad.detach(), norm_type).to(device)
            for p in parameters
        ]),
        norm_type
    )
    return total_norm

def sanitize_gradients(parameters):
    for param in parameters:
        if param.grad is not None:
            torch.nan_to_num_(
                param.grad,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        param.grad.fill_(0)

class PPOFTNet(PPO):

    actor: FTNetActor
    """The actor model."""

    critic: MLPModel
    """The critic model."""

    def __init__(
        self,
        actor: FTNetActor,
        critic: MLPModel,
        storage: RolloutStorage,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
        optimizer: str = "adam",
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        device: str = "cpu",
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ) -> None:
        """Initialize the algorithm with models, storage, and optimization settings."""
        # Device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None

        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg:
            # Extract parameters used in ppo
            rnd_lr = rnd_cfg.pop("learning_rate", 1e-3)
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_lr)
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # Print that we are not using symmetry
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            # Resolve the data augmentation function (supports string names or direct callables)
            symmetry_cfg["data_augmentation_func"] = resolve_callable(symmetry_cfg["data_augmentation_func"])
            # Check valid configuration
            if not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    f"Symmetry configuration exists but the function is not callable: "
                    f"{symmetry_cfg['data_augmentation_func']}"
                )
            # Check if the policy is compatible with symmetry
            if actor.is_recurrent or critic.is_recurrent:
                raise ValueError("Symmetry augmentation is not supported for recurrent policies.")
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # PPO components
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)

        # Create the optimizer
        self.optimizer = resolve_optimizer(optimizer)(
            chain(self.actor.parameters(), self.critic.parameters()), lr=learning_rate
        )  # type: ignore

        # Add storage
        self.storage = storage
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> PPOFTNet:
        """Construct the PPO algorithm."""
        # Resolve class callables
        # breakpoint()
        alg_classes = {
            "PPOFTNet": PPOFTNet,
            "PPODreamFLEX": PPODreamFLEX,
        }
        network_classes = {
            "FTNetActor": FTNetActor,
            "DreamFLEXActor": DreamFLEXActor,
            "MLPModel": MLPModel
        }
        alg_class: type[PPOFTNet] = alg_classes[cfg["algorithm"].pop("class_name")]  # type: ignore
        actor_class: type[FTNetActor] = network_classes[cfg["actor"].pop("class_name")]  # type: ignore
        critic_class: type[MLPModel] = network_classes[cfg["critic"].pop("class_name")]  # type: ignore

        # Resolve observation groups
        default_sets = ["actor", "critic"]
        if "rnd_cfg" in cfg["algorithm"] and cfg["algorithm"]["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        # Resolve RND config if used
        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)

        # Resolve symmetry config if used
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

        # Initialize the policy
        actor: FTNetActor = actor_class(obs, env.num_actions, **cfg["actor"]).to(device)
        print(f"Actor Model: {actor}")
        if cfg["algorithm"].pop("share_cnn_encoders", None):  # Share CNN encoders between actor and critic
            cfg["critic"]["cnns"] = actor.cnns  # type: ignore

        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
        print(f"Critic Model: {critic}")

        # Initialize the storage
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)

        # Initialize the algorithm
        alg: PPOFTNet = alg_class(actor, critic, storage, device=device, **cfg["algorithm"], multi_gpu_cfg=cfg["multi_gpu"])

        return alg
    
    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample actions and store transition data."""
        # Record the hidden states for recurrent policies
        self.transition.hidden_states = (self.actor.get_hidden_state(), self.critic.get_hidden_state())
        # Compute the actions and values
        actions, _, _ = self.actor(obs, stochastic_output=True)
        self.transition.actions = actions.detach()
        self.transition.values = self.critic(obs).detach()
        self.transition.actions_log_prob = self.actor.get_output_log_prob(self.transition.actions).detach()  # type: ignore
        self.transition.distribution_params = tuple(p.detach() for p in self.actor.output_distribution_params)
        # Record observations before env.step()
        self.transition.observations = obs.clone()
        return self.transition.actions  # type: ignore
    
    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        """Record one environment step and update the normalizers."""
        # Update the normalizers
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        # Record the rewards and dones
        # Note: We clone here because later on we bootstrap the rewards based on timeouts
        self.transition.next_observations = obs.clone()
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if "torque" in extras:
            self.transition.applied_torque = extras["torque"].clone()
        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Compute the intrinsic rewards
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards

        # Bootstrapping on time outs
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device),  # type: ignore
                1,
            )

        # Record the transition
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def update(self) -> dict[str, float]:
        """Run optimization epochs over stored batches and return mean losses."""
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0

        # Encoder loss:
        mean_selfsup_loss = 0

        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        # Get mini batch generator
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over batches
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            # Check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # Augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # Returned shape: [batch_size * num_aug, ...]
                batch.observations, batch.actions = data_augmentation_func(
                    env=self.symmetry["_env"],
                    obs=batch.observations,
                    actions=batch.actions,
                )
                # Compute number of augmentations per sample
                num_aug = int(batch.observations.batch_size[0] / original_batch_size)
                # Repeat the rest of the batch
                batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(num_aug, 1)
                batch.values = batch.values.repeat(num_aug, 1)
                batch.advantages = batch.advantages.repeat(num_aug, 1)
                batch.returns = batch.returns.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: We need to do this because we updated the policy with the new parameters
            # breakpoint()
            actions, priv_latent, hist_latent = self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            # Note: We only keep the distribution parameters and entropy of the first augmentation (the original one)
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            # Compute KL divergence and adapt the learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate only on the main process
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # breakpoint()
            # Train the history encoder to imitate the privileged encoder.
            # The privileged latent is the PPO-trained teacher and must not
            # receive gradients from the self-supervised distillation loss.
            selfsup_loss = nn.MSELoss()(hist_latent, priv_latent.detach())
            # Surrogate loss
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
            surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = selfsup_loss + surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            # Symmetry loss
            if self.symmetry:
                # Obtain the symmetric actions
                # Note: If we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    batch.observations, _ = data_augmentation_func(
                        obs=batch.observations, actions=None, env=self.symmetry["_env"]
                    )

                # Actions predicted by the actor for symmetrically-augmented observations
                mean_actions = self.actor(batch.observations.detach().clone())

                # Compute the symmetrically augmented actions
                # Note: We are assuming the first augmentation is the original one. We do not use the batch.actions from
                # earlier since that action was sampled from the distribution. However, the symmetry loss is computed
                # using the mean of the distribution.
                action_mean_orig = mean_actions[:original_batch_size]
                _, actions_mean_symm = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # Compute the loss
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions[original_batch_size:], actions_mean_symm.detach()[original_batch_size:]
                )
                # Add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # RND loss
            if self.rnd:
                # Extract the rnd_state
                with torch.no_grad():
                    rnd_state = self.rnd.get_rnd_state(batch.observations[:original_batch_size])  # type: ignore
                    rnd_state = self.rnd.state_normalizer(rnd_state)
                # Predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state)
                target_embedding = self.rnd.target(rnd_state).detach()
                # Compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # Compute the gradients for PPO
            self.optimizer.zero_grad()
            loss.backward()
            # Compute the gradients for RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_selfsup_loss += selfsup_loss.item()
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            # RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_selfsup_loss /= num_updates
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # Clear the storage
        self.storage.clear()

        # Construct the loss dictionary
        loss_dict = {
            "selfsupervised": mean_selfsup_loss,
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        return loss_dict

class PPODreamFLEX(PPO):

    actor: DreamFLEXActor
    """The actor model."""

    critic: MLPModel
    """The critic model."""
    def __init__(self, 
                 actor: DreamFLEXActor,        
                 critic: MLPModel,
                 storage: RolloutStorage, 
                 *args, 
                 **kwargs):
        super().__init__(actor, critic, storage, *args, **kwargs)
        self.storage = storage
        self.transition = RolloutStorage.Transition()

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> PPOFTNet:
        """Construct the PPO algorithm."""
        # Resolve class callables
        # breakpoint()
        alg_classes = {
            "PPOFTNet": PPOFTNet,
            "PPODreamFLEX": PPODreamFLEX,
        }
        network_classes = {
            "FTNetActor": FTNetActor,
            "DreamFLEXActor": DreamFLEXActor,
            "MLPModel": MLPModel
        }
        alg_class: type[PPOFTNet] = alg_classes[cfg["algorithm"].pop("class_name")]  # type: ignore
        actor_class: type[DreamFLEXActor] = network_classes[cfg["actor"].pop("class_name")]  # type: ignore
        critic_class: type[MLPModel] = network_classes[cfg["critic"].pop("class_name")]  # type: ignore

        # Resolve observation groups
        default_sets = ["actor", "critic"]
        if "rnd_cfg" in cfg["algorithm"] and cfg["algorithm"]["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        # Resolve RND config if used
        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)

        # Resolve symmetry config if used
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

        # Initialize the policy
        actor: DreamFLEXActor = actor_class(obs, env.num_actions, **cfg["actor"]).to(device)
        print(f"Actor Model: {actor}")
        if cfg["algorithm"].pop("share_cnn_encoders", None):  # Share CNN encoders between actor and critic
            cfg["critic"]["cnns"] = actor.cnns  # type: ignore

        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
        print(f"Critic Model: {critic}")

        # Initialize the storage
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)

        # Initialize the algorithm
        alg: PPODreamFLEX = alg_class(actor, critic, storage, device=device, **cfg["algorithm"], multi_gpu_cfg=cfg["multi_gpu"])

        return alg
    
    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample actions and store transition data."""
        # Record the hidden states for recurrent policies
        self.transition.hidden_states = (self.actor.get_hidden_state(), self.critic.get_hidden_state())
        # Compute the actions and values
        actions, _ = self.actor(obs, stochastic_output=True)
        self.transition.actions = actions.detach()
        self.transition.values = self.critic(obs).detach()
        self.transition.actions_log_prob = self.actor.get_output_log_prob(self.transition.actions).detach()  # type: ignore
        self.transition.distribution_params = tuple(p.detach() for p in self.actor.output_distribution_params)
        # Record observations before env.step()
        self.transition.observations = obs.clone()
        return self.transition.actions  # type: ignore
    
    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        """Record one environment step and update the normalizers."""
        # Update the normalizers
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        # Record the rewards and dones
        # Note: We clone here because later on we bootstrap the rewards based on timeouts
        self.transition.next_observations = obs.clone()
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if "torque" in extras:
            self.transition.applied_torque = extras["torque"].clone()
        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Compute the intrinsic rewards
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards

        # Bootstrapping on time outs
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device),  # type: ignore
                1,
            )

        # Record the transition
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def update(self) -> dict[str, float]:
        """Run optimization epochs over stored batches and return mean losses."""
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_encoder_loss = 0
        mean_fault_loss = 0

        # Encoder loss:
        mean_encoder_loss = 0

        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        # Get mini batch generator
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over batches
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            # Check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # Augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # Returned shape: [batch_size * num_aug, ...]
                batch.observations, batch.actions = data_augmentation_func(
                    env=self.symmetry["_env"],
                    obs=batch.observations,
                    actions=batch.actions,
                )
                # Compute number of augmentations per sample
                num_aug = int(batch.observations.batch_size[0] / original_batch_size)
                # Repeat the rest of the batch
                batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(num_aug, 1)
                batch.values = batch.values.repeat(num_aug, 1)
                batch.advantages = batch.advantages.repeat(num_aug, 1)
                batch.returns = batch.returns.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: We need to do this because we updated the policy with the new parameters
            # breakpoint()
            actions, latent_outputs = \
                self.actor(
                            batch.observations,
                            masks=batch.masks,
                            hidden_state=batch.hidden_states[0],
                            stochastic_output=True
                            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore

            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            # Note: We only keep the distribution parameters and entropy of the first augmentation (the original one)
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            # Compute KL divergence and adapt the learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate only on the main process
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate
            # Encoder loss
            code, code_vel, decode, mean_vel, logvar_vel, mean_latent, logvar_latent, fault_logit = latent_outputs
            vel_target = batch.observations['critic'][:,45:48]
            fault_label_target = batch.observations['critic'][:,-12:]
            decode_target = batch.next_observations['policy']
            vel_target.requires_grad = False
            fault_label_target.requires_grad = False
            decode_target.requires_grad = False   
            beta = 1.   
                  
            # Standard beta-VAE reduction: sum the KL contribution across
            # latent dimensions for each sample, then average across samples.
            kl_loss = -0.5 * torch.mean(
                torch.sum(
                    1 + logvar_latent - mean_latent.pow(2) - logvar_latent.exp(),
                    dim=-1,
                )
            )
            encoder_loss = (
                nn.MSELoss()(code_vel, vel_target)
                + nn.MSELoss()(decode, decode_target)
                + beta * kl_loss
            )
            # if encoder_loss.item() > 1e3:
            #     breakpoint()
            # Fault loss
            fault_loss = nn.BCEWithLogitsLoss()(fault_logit, fault_label_target)
            # breakpoint()
            # Surrogate loss
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
            surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = encoder_loss + fault_loss + surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            # Symmetry loss
            if self.symmetry:
                # Obtain the symmetric actions
                # Note: If we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    batch.observations, _ = data_augmentation_func(
                        obs=batch.observations, actions=None, env=self.symmetry["_env"]
                    )

                # Actions predicted by the actor for symmetrically-augmented observations
                mean_actions = self.actor(batch.observations.detach().clone())

                # Compute the symmetrically augmented actions
                # Note: We are assuming the first augmentation is the original one. We do not use the batch.actions from
                # earlier since that action was sampled from the distribution. However, the symmetry loss is computed
                # using the mean of the distribution.
                action_mean_orig = mean_actions[:original_batch_size]
                _, actions_mean_symm = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # Compute the loss
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions[original_batch_size:], actions_mean_symm.detach()[original_batch_size:]
                )
                # Add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # RND loss
            if self.rnd:
                # Extract the rnd_state
                with torch.no_grad():
                    rnd_state = self.rnd.get_rnd_state(batch.observations[:original_batch_size])  # type: ignore
                    rnd_state = self.rnd.state_normalizer(rnd_state)
                # Predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state)
                target_embedding = self.rnd.target(rnd_state).detach()
                # Compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # Compute the gradients for PPO
            self.optimizer.zero_grad()
            loss.backward()
            # Compute the gradients for RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_encoder_loss += encoder_loss.item()
            mean_fault_loss += fault_loss.item()
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            # RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_encoder_loss /= num_updates
        mean_fault_loss /= num_updates
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # Clear the storage
        self.storage.clear()

        # Construct the loss dictionary
        loss_dict = {
            "encoder": mean_encoder_loss,
            "fault": mean_fault_loss,
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        return loss_dict


class PPOPINN(PPO):

    actor: PINNActor
    """The actor model."""

    critic: MLPModel
    """The critic model."""

    def __init__(self, 
                 actor: DreamFLEXActor,        
                 critic: MLPModel,
                 storage: RolloutStorage, 
                 *args, 
                 **kwargs):
        super().__init__(actor, critic, storage, *args, **kwargs)
        self.storage = storage
        self.transition = RolloutStorage.Transition()

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> PPOFTNet:
        """Construct the PPO algorithm."""
        # Resolve class callables
        # breakpoint()
        from archive.offline.models.pinn_actor import PINNActor
        alg_classes = {
            "PPOFTNet": PPOFTNet,
            "PPODreamFLEX": PPODreamFLEX,
            "PPOPINN": PPOPINN,
        }
        network_classes = {
            "FTNetActor": FTNetActor,
            "DreamFLEXActor": DreamFLEXActor,
            "PINNActor": PINNActor,
            "MLPModel": MLPModel
        }
        alg_class: type[PPOFTNet] = alg_classes[cfg["algorithm"].pop("class_name")]  # type: ignore
        actor_class: type[PINNActor] = network_classes[cfg["actor"].pop("class_name")]  # type: ignore
        critic_class: type[MLPModel] = network_classes[cfg["critic"].pop("class_name")]  # type: ignore

        # Resolve observation groups
        default_sets = ["actor", "critic"]
        if "rnd_cfg" in cfg["algorithm"] and cfg["algorithm"]["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        # Resolve RND config if used
        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)

        # Resolve symmetry config if used
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

        # Initialize the policy
        actor: PINNActor = actor_class(obs, env.num_actions, **cfg["actor"]).to(device)
        print(f"Actor Model: {actor}")
        if cfg["algorithm"].pop("share_cnn_encoders", None):  # Share CNN encoders between actor and critic
            cfg["critic"]["cnns"] = actor.cnns  # type: ignore

        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
        print(f"Critic Model: {critic}")

        # Initialize the storage
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)

        # Initialize the algorithm
        alg: PPOPINN = alg_class(actor, critic, storage, device=device, **cfg["algorithm"], multi_gpu_cfg=cfg["multi_gpu"])

        return alg
    
    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample actions and store transition data."""
        # Record the hidden states for recurrent policies
        self.transition.hidden_states = (self.actor.get_hidden_state(), self.critic.get_hidden_state())
        # Compute the actions and values
        actions, _ = self.actor(obs, stochastic_output=True)
        self.transition.actions = actions.detach()
        self.transition.values = self.critic(obs).detach()
        self.transition.actions_log_prob = self.actor.get_output_log_prob(self.transition.actions).detach()  # type: ignore
        self.transition.distribution_params = tuple(p.detach() for p in self.actor.output_distribution_params)
        # Record observations before env.step()
        self.transition.observations = obs.clone()
        return self.transition.actions  # type: ignore
    
    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        """Record one environment step and update the normalizers."""
        # Update the normalizers
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        # Record the rewards and dones
        # Note: We clone here because later on we bootstrap the rewards based on timeouts
        self.transition.next_observations = obs.clone()
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if "torque" in extras:
            self.transition.applied_torque = extras["torque"].clone()
        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Compute the intrinsic rewards
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards

        # Bootstrapping on time outs
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device),  # type: ignore
                1,
            )

        # Record the transition
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def update(self) -> dict[str, float]:
        """Run optimization epochs over stored batches and return mean losses."""
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0

        mean_encoder_loss = 0
        mean_supervised_loss = 0
        mean_motor_loss = 0
        mean_reg_loss = 0
        # mean_fault_loss = 0

        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        # Get mini batch generator
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over batches
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            # Check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # Augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # Returned shape: [batch_size * num_aug, ...]
                batch.observations, batch.actions = data_augmentation_func(
                    env=self.symmetry["_env"],
                    obs=batch.observations,
                    actions=batch.actions,
                )
                # Compute number of augmentations per sample
                num_aug = int(batch.observations.batch_size[0] / original_batch_size)
                # Repeat the rest of the batch
                batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(num_aug, 1)
                batch.values = batch.values.repeat(num_aug, 1)
                batch.advantages = batch.advantages.repeat(num_aug, 1)
                batch.returns = batch.returns.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: We need to do this because we updated the policy with the new parameters
            actions, extras = \
                self.actor(
                            batch.observations,
                            masks=batch.masks,
                            hidden_state=batch.hidden_states[0],
                            stochastic_output=True
                            )
            # breakpoint()
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            # Note: We only keep the distribution parameters and entropy of the first augmentation (the original one)
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            # Compute KL divergence and adapt the learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate only on the main process
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate
            # Encoder loss
            # breakpoint()
            latent_outputs, error, tau = extras
            priv_latent, hist_latent, state_latent, mean_latent, logvar_latent, phys_latent, pred_motors_strength = latent_outputs
            # code, code_vel, decode, mean_vel, logvar_vel, mean_latent, logvar_latent, fault_logit = latent_outputs
            # vel_target = batch.observations['critic'][:,-35:-32]
            # fault_label_target = batch.observations['critic'][:,-12:]

            # breakpoint()
            decode_target = batch.next_observations['policy']
            decode_motor_target = batch.observations['critic'][:,-24:-12]
            # vel_target.requires_grad = False
            # fault_label_target.requires_grad = False
            decode_target.requires_grad = False   
            decode_motor_target.requires_grad = False   
            
            beta = 1.  
            # encoder_loss = (nn.MSELoss()(code_vel,vel_target) + nn.MSELoss()(decode,decode_target) \
            supervised_loss = (error**2).mean()
            motor_loss = nn.MSELoss()(pred_motors_strength,decode_motor_target)
            encoder_loss = beta*(-0.5 * torch.mean(1 + logvar_latent - mean_latent.pow(2) - logvar_latent.exp()))
            reg_loss = nn.MSELoss()(priv_latent, hist_latent)
            # if encoder_loss.item() > 1e3:
            #     breakpoint()
            # Fault loss
            # fault_loss = nn.BCEWithLogitsLoss()(fault_logit, fault_label_target)
            # breakpoint()
            # Surrogate loss
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
            surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            # loss = encoder_loss + fault_loss + surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            loss += supervised_loss + reg_loss + motor_loss + encoder_loss 

            # Symmetry loss
            if self.symmetry:
                # Obtain the symmetric actions
                # Note: If we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    batch.observations, _ = data_augmentation_func(
                        obs=batch.observations, actions=None, env=self.symmetry["_env"]
                    )

                # Actions predicted by the actor for symmetrically-augmented observations
                mean_actions = self.actor(batch.observations.detach().clone())

                # Compute the symmetrically augmented actions
                # Note: We are assuming the first augmentation is the original one. We do not use the batch.actions from
                # earlier since that action was sampled from the distribution. However, the symmetry loss is computed
                # using the mean of the distribution.
                action_mean_orig = mean_actions[:original_batch_size]
                _, actions_mean_symm = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # Compute the loss
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions[original_batch_size:], actions_mean_symm.detach()[original_batch_size:]
                )
                # Add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # RND loss
            if self.rnd:
                # Extract the rnd_state
                with torch.no_grad():
                    rnd_state = self.rnd.get_rnd_state(batch.observations[:original_batch_size])  # type: ignore
                    rnd_state = self.rnd.state_normalizer(rnd_state)
                # Predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state)
                target_embedding = self.rnd.target(rnd_state).detach()
                # Compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # Compute the gradients for PPO
            self.optimizer.zero_grad()
            loss.backward()
            # Compute the gradients for RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_encoder_loss += encoder_loss.item()
            mean_supervised_loss += supervised_loss.item()
            mean_motor_loss += motor_loss.item()
            mean_reg_loss += reg_loss.item()
            # mean_fault_loss += fault_loss.item()
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            # RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches

        mean_encoder_loss /= num_updates
        mean_supervised_loss /= num_updates
        mean_motor_loss /= num_updates
        mean_reg_loss /= num_updates
        # mean_fault_loss /= num_updates
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # Clear the storage
        self.storage.clear()

        # Construct the loss dictionary
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        loss_dict.update({"encoder": mean_encoder_loss,
        "supervised": mean_supervised_loss,
        "motor": mean_motor_loss,
        "reg": mean_reg_loss,
        # "fault": mean_fault_loss,
        })
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        return loss_dict
    



class PPOGCN(PPO):

    actor: EquivGCNActor
    """The actor model."""

    critic: MLPModel
    """The critic model."""

    def __init__(self, 
                 actor: EquivGCNActor,
                 critic: MLPModel,
                 storage: RolloutStorage, 
                 *args, 
                 **kwargs):
        super().__init__(actor, critic, storage, *args, **kwargs)
        self.storage = storage
        self.transition = RolloutStorage.Transition()

    def _compute_fault_auxiliary_loss(
        self,
        extras: tuple,
        fault_target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Supervise joint faults and suppress unnecessary FiLM corrections."""
        fault_logits, film = extras
        fault_loss = nn.BCEWithLogitsLoss()(fault_logits, fault_target)
        if film is None:
            return fault_loss, fault_loss

        gamma, beta = film
        film_energy = gamma.square().mean(dim=-1) + beta.square().mean(dim=-1)
        healthy_mask = ~fault_target.bool().any(dim=-1)
        if healthy_mask.any():
            healthy_film_loss = film_energy[healthy_mask].mean()
        else:
            healthy_film_loss = film_energy.new_zeros(())
        film_reg_loss = film_energy.mean()
        auxiliary_loss = fault_loss + 0.1 * healthy_film_loss + 1.0e-4 * film_reg_loss
        return auxiliary_loss, fault_loss

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> PPOFTNet:
        """Construct the PPO algorithm."""
        # Resolve class callables
        # breakpoint()
        alg_classes = {
            "PPOGo2MS": PPOGo2MS,
            "PPOFTNet": PPOFTNet,
            "PPODreamFLEX": PPODreamFLEX,
            "PPOPINN": PPOPINN,
            "PPOGCN": PPOGCN,
            "PPOEquivGCN": PPOEquivGCN,
            "PPOEquivGCNMotorDeficit": PPOEquivGCNMotorDeficit,
            "PPOEquivGCNJointFaultStrength": PPOEquivGCNJointFaultStrength,
        }
        network_classes = {
            "MSPPOActor": MSPPOActor,
            "MSPPOInvariantCritic": MSPPOInvariantCritic,
            "MSPPOV2Actor": MSPPOV2Actor,
            "MSPPOV2Critic": MSPPOV2Critic,
            "MSPPOV4Actor": MSPPOV4Actor,
            "MSPPOV5Actor": MSPPOV5Actor,
            "FTNetActor": FTNetActor,
            "DreamFLEXActor": DreamFLEXActor,
            "EquivGCNActor": EquivGCNActor,
            "StagedFaultGraphActor": StagedFaultGraphActor,
            "EGALDeepFaultNoSymmetryActor": EGALDeepFaultNoSymmetryActor,
            "StagedFaultGraphPooledActor": StagedFaultGraphPooledActor,
            "StagedFaultGraphSidePooledActor": StagedFaultGraphSidePooledActor,
            "StagedFaultGraphNoFaultActor": StagedFaultGraphNoFaultActor,
            "NoFaultSixGCNActor": NoFaultSixGCNActor,
            "StagedFaultGraphTCNActor": StagedFaultGraphTCNActor,
            "StagedFaultGraphPreGraphTCNActor": StagedFaultGraphPreGraphTCNActor,
            "StagedFaultGraphPairedFaultActor": StagedFaultGraphPairedFaultActor,
            "EGALTinyTCNActor": EGALTinyTCNActor,
            "EGALFlattenedTCNActor": EGALFlattenedTCNActor,
            "EGALFlattenedTCNMLPFaultActor": EGALFlattenedTCNMLPFaultActor,
            "EGALDeepFaultActor": EGALDeepFaultActor,
            "EGALDeepFaultIndependentJointActor": EGALDeepFaultIndependentJointActor,
            "EGALDeepFaultSidePooledActor": EGALDeepFaultSidePooledActor,
            "EGALDeepFaultSidePooledOrbitActor": EGALDeepFaultSidePooledOrbitActor,
            "EGALDeepFaultSidePooledFrontRearEdgeActor": EGALDeepFaultSidePooledFrontRearEdgeActor,
            "EGALJointFaultStrengthActor": EGALJointFaultStrengthActor,
            "EGALDeepFaultFlatGCNActor": EGALDeepFaultFlatGCNActor,
            "EGALFaultLatent16Actor": EGALFaultLatent16Actor,
            "EGALDeepFaultLatent16Actor": EGALDeepFaultLatent16Actor,
            "MLPModel": MLPModel
        }
        alg_class: type[PPOFTNet] = alg_classes[cfg["algorithm"].pop("class_name")]  # type: ignore
        actor_class: type[EquivGCNActor] = network_classes[cfg["actor"].pop("class_name")]  # type: ignore
        critic_class: type[MLPModel] = network_classes[cfg["critic"].pop("class_name")]  # type: ignore

        # Resolve observation groups
        default_sets = ["actor", "critic"]
        if "rnd_cfg" in cfg["algorithm"] and cfg["algorithm"]["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        # Resolve RND config if used
        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)

        # Resolve symmetry config if used
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

        # GCNTemporalEncoder relies on a fixed correspondence between history
        # slices, graph nodes, actions, and fault targets. Fail early instead
        # of silently attaching a physical joint to the wrong node.
        expected_joint_order = tuple(GCNTemporalEncoder.ISAAC_JOINT_ORDER)
        base_env = env.unwrapped
        asset_joint_order = tuple(base_env.scene["robot"].joint_names)
        if asset_joint_order != expected_joint_order:
            raise ValueError(
                "GCN joint order mismatch: expected "
                f"{expected_joint_order}, got {asset_joint_order}."
            )
        action_term = base_env.action_manager.get_term("joint_pos")
        action_joint_order = tuple(action_term._joint_names)
        if action_joint_order != expected_joint_order:
            raise ValueError(
                "GCN action order mismatch: expected "
                f"{expected_joint_order}, got {action_joint_order}."
            )

        # Initialize the policy
        actor: EquivGCNActor = actor_class(obs, env.num_actions, **cfg["actor"]).to(device)
        print(f"Actor Model: {actor}")
        if cfg["algorithm"].pop("share_cnn_encoders", None):  # Share CNN encoders between actor and critic
            cfg["critic"]["cnns"] = actor.cnns  # type: ignore

        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
        print(f"Critic Model: {critic}")

        # Initialize the storage
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)

        # Initialize the algorithm
        alg: PPOGCN = alg_class(actor, critic, storage, device=device, **cfg["algorithm"], multi_gpu_cfg=cfg["multi_gpu"])

        return alg
    
    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample actions and store transition data."""
        # Record the hidden states for recurrent policies
        self.transition.hidden_states = (self.actor.get_hidden_state(), self.critic.get_hidden_state())
        # Compute the actions and values
        actions, _ = self.actor(obs, stochastic_output=True)
        self.transition.actions = actions.detach()
        self.transition.values = self.critic(obs).detach()
        self.transition.actions_log_prob = self.actor.get_output_log_prob(self.transition.actions).detach()  # type: ignore
        self.transition.distribution_params = tuple(p.detach() for p in self.actor.output_distribution_params)
        # Record observations before env.step()
        self.transition.observations = obs.clone()
        return self.transition.actions  # type: ignore
    
    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        """Record one environment step and update the normalizers."""
        # Update the normalizers
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        # Record the rewards and dones
        # Note: We clone here because later on we bootstrap the rewards based on timeouts
        self.transition.next_observations = obs.clone()
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if "torque" in extras:
            self.transition.applied_torque = extras["torque"].clone()
        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Compute the intrinsic rewards
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards

        # Bootstrapping on time outs
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device),  # type: ignore
                1,
            )

        # Record the transition
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def update(self) -> dict[str, float]:
        """Run optimization epochs over stored batches and return mean losses."""
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0

        mean_fault_loss = 0

        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        # Get mini batch generator
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over batches
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            # Check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # Augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # Returned shape: [batch_size * num_aug, ...]
                batch.observations, batch.actions = data_augmentation_func(
                    env=self.symmetry["_env"],
                    obs=batch.observations,
                    actions=batch.actions,
                )
                # Compute number of augmentations per sample
                num_aug = int(batch.observations.batch_size[0] / original_batch_size)
                # Repeat the rest of the batch
                batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(num_aug, 1)
                batch.values = batch.values.repeat(num_aug, 1)
                batch.advantages = batch.advantages.repeat(num_aug, 1)
                batch.returns = batch.returns.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: We need to do this because we updated the policy with the new parameters
            actions, extras = \
                self.actor(
                            batch.observations,
                            masks=batch.masks,
                            hidden_state=batch.hidden_states[0],
                            stochastic_output=True
                            )
            # breakpoint()
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            # Note: We only keep the distribution parameters and entropy of the first augmentation (the original one)
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]
            
            # Surrogate loss
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
            surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            # Compute KL divergence and adapt the learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate only on the main process
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate
            fault_target = batch.observations['critic'][:, -12:]
            motor_strength_target = batch.observations['critic'][:, -24:-12]
            fault_auxiliary_loss, fault_loss = self._compute_fault_auxiliary_loss(
                extras, fault_target, motor_strength_target
            )
            loss += fault_auxiliary_loss

            # Symmetry loss
            if self.symmetry:
                # Obtain the symmetric actions
                # Note: If we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    batch.observations, _ = data_augmentation_func(
                        obs=batch.observations, actions=None, env=self.symmetry["_env"]
                    )

                # Actions predicted by the actor for symmetrically-augmented observations
                mean_actions = self.actor(batch.observations.detach().clone())

                # Compute the symmetrically augmented actions
                # Note: We are assuming the first augmentation is the original one. We do not use the batch.actions from
                # earlier since that action was sampled from the distribution. However, the symmetry loss is computed
                # using the mean of the distribution.
                action_mean_orig = mean_actions[:original_batch_size]
                _, actions_mean_symm = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # Compute the loss
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions[original_batch_size:], actions_mean_symm.detach()[original_batch_size:]
                )
                # Add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # RND loss
            if self.rnd:
                # Extract the rnd_state
                with torch.no_grad():
                    rnd_state = self.rnd.get_rnd_state(batch.observations[:original_batch_size])  # type: ignore
                    rnd_state = self.rnd.state_normalizer(rnd_state)
                # Predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state)
                target_embedding = self.rnd.target(rnd_state).detach()
                # Compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # Compute the gradients for PPO
            self.optimizer.zero_grad()
            loss.backward()
            # Compute the gradients for RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_fault_loss += fault_loss.item()
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            # RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches

        mean_fault_loss /= num_updates
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # Clear the storage
        self.storage.clear()

        # Construct the loss dictionary
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        loss_dict["fault"] = mean_fault_loss
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        return loss_dict


class PPOEquivGCN(PPOGCN):
    """PPOGCN variant selecting the symmetry-biased EquivGCNActor."""

    actor: EquivGCNActor

    def __init__(
        self,
        actor: EquivGCNActor,
        critic: MLPModel,
        storage: RolloutStorage,
        *args,
        fault_focal_gamma: float = 2.0,
        fault_focal_alpha: float = 0.5,
        **kwargs,
    ):
        if fault_focal_gamma < 0.0:
            raise ValueError(
                f"fault_focal_gamma must be non-negative, got {fault_focal_gamma}."
            )
        if not 0.0 <= fault_focal_alpha <= 1.0:
            raise ValueError(
                f"fault_focal_alpha must be in [0, 1], got {fault_focal_alpha}."
            )
        self.fault_focal_gamma = float(fault_focal_gamma)
        self.fault_focal_alpha = float(fault_focal_alpha)
        super().__init__(actor, critic, storage, *args, **kwargs)

    def update(self) -> dict[str, float]:
        """Run PPO update and report micro fault precision/recall."""
        self._fault_true_positives = 0.0
        self._fault_false_positives = 0.0
        self._fault_false_negatives = 0.0

        loss_dict = super().update()

        counts = torch.tensor(
            (
                self._fault_true_positives,
                self._fault_false_positives,
                self._fault_false_negatives,
            ),
            device=self.device,
            dtype=torch.float64,
        )
        if self.is_multi_gpu:
            torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
        true_positives, false_positives, false_negatives = counts.tolist()
        precision_denominator = true_positives + false_positives
        recall_denominator = true_positives + false_negatives
        loss_dict["fault_precision"] = (
            true_positives / precision_denominator
            if precision_denominator > 0.0
            else 0.0
        )
        loss_dict["fault_recall"] = (
            true_positives / recall_denominator
            if recall_denominator > 0.0
            else 0.0
        )
        return loss_dict

    def _compute_fault_auxiliary_loss(
        self,
        extras: tuple,
        fault_target: torch.Tensor,
        motor_strength_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply sigmoid focal classification loss and FiLM regularization."""
        _, fault_logits, film = extras
        if not self.actor.supervise_fault:
            zero = fault_logits.new_zeros(())
            return zero, zero
        gamma, beta = film
        target = fault_target.to(dtype=fault_logits.dtype)
        binary_ce = nn.functional.binary_cross_entropy_with_logits(
            fault_logits,
            target,
            reduction="none",
        )
        # exp(-BCE) is p for a positive target and 1-p for a negative target.
        # This avoids explicitly evaluating log(sigmoid(logits)).
        probability_true_class = torch.exp(-binary_ce)
        alpha_t = (
            self.fault_focal_alpha * target
            + (1.0 - self.fault_focal_alpha) * (1.0 - target)
        )
        focal_weight = alpha_t * (1.0 - probability_true_class).pow(
            self.fault_focal_gamma
        )
        fault_loss = (focal_weight * binary_ce).mean()

        with torch.no_grad():
            predicted_fault = fault_logits >= 0.0
            target_fault = fault_target.bool()
            self._fault_true_positives += float(
                (predicted_fault & target_fault).sum().item()
            )
            self._fault_false_positives += float(
                (predicted_fault & ~target_fault).sum().item()
            )
            self._fault_false_negatives += float(
                (~predicted_fault & target_fault).sum().item()
            )

        film_energy = gamma.square().mean(dim=-1) + beta.square().mean(dim=-1)
        healthy_mask = ~fault_target.bool().any(dim=-1)
        if healthy_mask.any():
            healthy_film_loss = film_energy[healthy_mask].mean()
        else:
            healthy_film_loss = film_energy.new_zeros(())
        film_reg_loss = film_energy.mean()

        auxiliary_loss = fault_loss + 0.1 * healthy_film_loss + 1.0e-4 * film_reg_loss
        return auxiliary_loss, fault_loss


class PPOEquivGCNMotorDeficit(PPOEquivGCN):
    """Supervise the unchanged EGAL scalar head on continuous motor deficit."""

    _severity_bins = (("severe", 0.0, 0.1), ("moderate", 0.1, 0.3),
                      ("middle", 0.3, 0.7), ("mild", 0.7, 1.0))

    def __init__(self, *args, fault_regression_coef: float = 0.1, **kwargs):
        self.fault_regression_coef = float(fault_regression_coef)
        super().__init__(*args, **kwargs)

    def update(self) -> dict[str, float]:
        self._deficit_stats = torch.zeros(8 + 2 * len(self._severity_bins), device=self.device, dtype=torch.float64)
        loss_dict = super().update()
        loss_dict.pop("fault_precision", None)
        loss_dict.pop("fault_recall", None)
        if self.is_multi_gpu:
            torch.distributed.all_reduce(self._deficit_stats, op=torch.distributed.ReduceOp.SUM)
        stats = self._deficit_stats.tolist()
        loss_dict["deficit_affected_mae"] = stats[0] / max(stats[1], 1.0)
        loss_dict["deficit_healthy_mean_prediction"] = stats[2] / max(stats[3], 1.0)
        loss_dict["deficit_top1_joint_accuracy"] = stats[4] / max(stats[5], 1.0)
        loss_dict["deficit_pre_fault_mean_prediction"] = stats[6] / max(stats[7], 1.0)
        for index, (name, _, _) in enumerate(self._severity_bins):
            offset = 8 + 2 * index
            loss_dict[f"deficit_{name}_mae"] = stats[offset] / max(stats[offset + 1], 1.0)
        return loss_dict

    def _compute_fault_auxiliary_loss(
        self,
        extras: tuple,
        fault_target: torch.Tensor,
        motor_strength_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if motor_strength_target is None:
            raise ValueError("Motor-deficit supervision requires privileged motor strengths.")
        _, deficit_logits, _ = extras
        mask = fault_target.bool()
        strength = motor_strength_target.to(dtype=deficit_logits.dtype)
        # Healthy motors are randomized around 1.0. Only the selected fault
        # receives a nonzero target; before onset every target is zero.
        target = (mask.to(strength.dtype) * (1.0 - strength)).clamp(0.0, 1.0)
        prediction = torch.sigmoid(deficit_logits)
        squared_error = (prediction - target).square()
        affected_loss = squared_error[mask].mean() if mask.any() else squared_error.new_zeros(())
        healthy_loss = squared_error[~mask].mean() if (~mask).any() else squared_error.new_zeros(())
        regression_loss = self.fault_regression_coef * (affected_loss + healthy_loss)

        with torch.no_grad():
            error = (prediction - target).abs()
            active = mask.any(dim=-1)
            self._deficit_stats[0] += error[mask].sum().double()
            self._deficit_stats[1] += mask.sum().double()
            self._deficit_stats[2] += prediction[~mask].sum().double()
            self._deficit_stats[3] += (~mask).sum().double()
            if active.any():
                correct = prediction[active].argmax(dim=-1) == mask[active].float().argmax(dim=-1)
                self._deficit_stats[4] += correct.sum().double()
                self._deficit_stats[5] += active.sum().double()
            if (~active).any():
                self._deficit_stats[6] += prediction[~active].sum().double()
                self._deficit_stats[7] += prediction[~active].numel()
            for index, (_, low, high) in enumerate(self._severity_bins):
                selected = mask & (strength >= low) & (strength <= high if high == 1.0 else strength < high)
                offset = 8 + 2 * index
                self._deficit_stats[offset] += error[selected].sum().double()
                self._deficit_stats[offset + 1] += selected.sum().double()
        return regression_loss, regression_loss


class PPOGo2MS(PPOGCN):
    """PPO with the graph actor and no supervised fault auxiliary objective."""

    def __init__(self, actor, critic, storage, *args, **kwargs):
        kwargs.pop("fault_focal_gamma", None)
        kwargs.pop("fault_focal_alpha", None)
        super().__init__(actor, critic, storage, *args, **kwargs)

    def _compute_fault_auxiliary_loss(self, extras, fault_target, motor_strength_target=None):
        zero = fault_target.new_zeros((), dtype=torch.float)
        return zero, zero


class PPOEquivGCNJointFaultStrength(PPOEquivGCN):
    """Focal fault classification plus masked motor-deficit regression."""

    def __init__(self, *args, fault_regression_coef: float = 0.1, **kwargs):
        self.fault_regression_coef = float(fault_regression_coef)
        super().__init__(*args, **kwargs)

    def _compute_fault_auxiliary_loss(
        self,
        extras: tuple,
        fault_target: torch.Tensor,
        motor_strength_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if motor_strength_target is None:
            raise ValueError("Joint fault/strength supervision requires privileged motor strengths.")
        setup, joint_logits, film = extras
        if joint_logits.shape[-1] != 24:
            raise ValueError("Expected 12 fault logits followed by 12 motor-deficit logits.")
        fault_logits, deficit_logits = joint_logits.split(12, dim=-1)
        classification_auxiliary, classification_loss = super()._compute_fault_auxiliary_loss(
            (setup, fault_logits, film), fault_target, motor_strength_target
        )
        mask = fault_target.bool()
        strength = motor_strength_target.to(dtype=deficit_logits.dtype)
        target_deficit = (1.0 - strength).clamp(0.0, 1.0)
        predicted_deficit = torch.sigmoid(deficit_logits)
        affected_error = (predicted_deficit[mask] - target_deficit[mask]).square()
        regression_loss = self.fault_regression_coef * (
            affected_error.mean() if affected_error.numel() else deficit_logits.new_zeros(())
        )
        return classification_auxiliary + regression_loss, classification_loss
