# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Retained Go2 rough terrain training and play configurations."""

import copy
from isaaclab.utils import configclass
from isaaclab.managers import ObservationTermCfg as ObsTerm, ObservationGroupCfg as ObsGroup, RewardTermCfg as RewTerm, SceneEntityCfg
import isaaclab_quadlocofault.mdp as mdp
from isaaclab_quadlocofault.terrains import ROUGH_TERRAINS_CFG
from ..velocity_env_cfg import LocomotionVelocityRoughEnvCfg, ObservationsCfg, BenchmarkV8RewardsCfg, BenchmarkV11BilateralFaultFootVHIPLeftL2Height2Link1RewardsCfg

_ZERO_ROOT_VELOCITY = {
    "x": (0.0, 0.0),
    "y": (0.0, 0.0),
    "z": (0.0, 0.0),
    "roll": (0.0, 0.0),
    "pitch": (0.0, 0.0),
    "yaw": (0.0, 0.0),
}




def _configure_go2_rough(cfg) -> None:
    """Apply settings common to every Go2 rough-terrain policy."""
    # cfg.actions.joint_pos.scale = 0.25
    cfg.events.push_robot = None
    cfg.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 3.0)
    cfg.events.add_base_mass.params["asset_cfg"].body_names = "base"
    cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    cfg.events.reset_base.params = {
        "pose_range": {
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "yaw": (-3.14, 3.14),
        },
        "velocity_range": _ZERO_ROOT_VELOCITY.copy(),
    }
    cfg.terminations.base_contact.params["sensor_cfg"].body_names = "base"


def _configure_play(cfg) -> None:
    """Apply lightweight settings shared by visualization configurations."""
    cfg.events.physics_material.params["static_friction_range"] = (0.8,0.8)
    cfg.events.physics_material.params["dynamic_friction_range"] = (0.8,0.8)
    fault_event = cfg.events.randomize_actuator_faults
    fault_event.params.update(
        severe_fault_prob=1.0,
        failure_coef_severe=0.0,
        failure_coef_moderate=0.6,
        num_faults=1,
        apply_once_per_episode=True,
    )
    fault_event.interval_range_s = (10.0, 10.0)

    command = cfg.commands.base_velocity
    command.heading_command = False
    command.rel_heading_envs = 0.0
    command.rel_standing_envs = 0.0
    command.ranges.lin_vel_x = (0.0, 0.0)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (0.0, 0.0)

    cfg.scene.num_envs = 50
    cfg.scene.env_spacing = 2.5
    cfg.scene.terrain.max_init_terrain_level = None
    terrain_generator = cfg.scene.terrain.terrain_generator
    if terrain_generator is not None:
        terrain_generator.num_rows = 5
        terrain_generator.num_cols = 5
        terrain_generator.curriculum = False
        # Use a fixed moderate difficulty for terrain visualization.
        terrain_generator.difficulty_range = (1.0,1.0)
        # terrain_generator.sub_terrains["pyramid_stairs"].step_height_range = (0.05, 0.15)
        # terrain_generator.sub_terrains["pyramid_stairs_inv"].step_height_range = (0.05, 0.15)

    cfg.observations.policy.enable_corruption = False
    cfg.observations.history.enable_corruption = False
    cfg.curriculum.terrain_levels = None
    cfg.curriculum.actuator_faults = None
    cfg.terminations.base_contact.params["sensor_cfg"].body_names = [
        "base",
        # "Head.*",
    ]


def _restore_mixed_terrains(cfg) -> None:
    """Train on all terrains with a mix of healthy and complete-fault episodes."""
    cfg.scene.terrain.terrain_generator.sub_terrains = copy.deepcopy(
        ROUGH_TERRAINS_CFG.sub_terrains
    )
    fault_event = cfg.events.randomize_actuator_faults
    fault_event.interval_range_s = (0.0, 3.0)
    fault_event.params["skip_healthy_episodes"] = True
    cfg.events.reset_actuator_gains.params["healthy_episode_prob"] = 0.3


def _configure_v84_play(cfg) -> None:
    """Visualize the complete-fault protocol on the mixed terrain grid."""
    _configure_play(cfg)
    fault_event = cfg.events.randomize_actuator_faults
    fault_event.params.update(
        failure_coef_severe=0.0,
        failure_coef_moderate=0.0,
    )
    cfg.events.reset_actuator_gains.params["healthy_episode_prob"] = 0.0
    fault_event.interval_range_s = (0.7, 0.7)


@configclass
class UnitreeGo2RoughEquivGCNV84CompleteFaultEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Original V8.4 complete-fault mixed-terrain setup."""
    def __post_init__(self):
        super().__post_init__()
        _configure_go2_rough(self)
        self.rewards = BenchmarkV8RewardsCfg()
        self.only_positive_rewards = False
        self.randomize_initial_episode_length = False
        event = self.events.randomize_actuator_faults
        event.params.update(apply_once_per_episode=True, track_postfault_rewards=True, severe_fault_prob=1.0, failure_coef_severe=0.0, failure_coef_moderate=0.0)
        self.curriculum.actuator_faults = None
        _restore_mixed_terrains(self)
        event.params["skip_healthy_episodes"] = True
        self.rewards.feet_slide.weight = -0.1
        self.rewards.feet_slide.params["ignore_faulty_legs"] = False

@configclass
class UnitreeGo2RoughEquivGCNV84CompleteFaultEnvCfg_PLAY(UnitreeGo2RoughEquivGCNV84CompleteFaultEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_v84_play(self)

@configclass
class UnitreeGo2RoughEquivGCNV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveEnvCfg(UnitreeGo2RoughEquivGCNV84CompleteFaultEnvCfg):
    """Latest V11 complete left-joint faults and positive rewards."""
    def __post_init__(self):
        super().__post_init__()
        self.rewards = BenchmarkV11BilateralFaultFootVHIPLeftL2Height2Link1RewardsCfg()
        self.only_positive_rewards = True
        self.events.reset_actuator_gains.params["healthy_episode_prob"] = 0.0
        event = self.events.randomize_actuator_faults
        event.interval_range_s = (0.0, 8.0)
        event.params.update(severe_fault_prob=1.0, failure_coef_severe=0.0, failure_coef_moderate=0.0, num_faults=1, apply_once_per_episode=True, track_postfault_rewards=True, skip_healthy_episodes=False, allowed_joint_indices=[0, 2, 4, 6, 8, 10])
        self.curriculum.actuator_faults = None

@configclass
class UnitreeGo2RoughEquivGCNV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveEnvCfg_PLAY(UnitreeGo2RoughEquivGCNV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_v84_play(self)
        self.events.randomize_actuator_faults.interval_range_s = (0.0, 8.0)


@configclass
class UnitreeGo2RoughEGALV12BaselineEnvCfg(UnitreeGo2RoughEquivGCNV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveEnvCfg):
    """V11 EGAL setup with a fixed severe/moderate fault mixture."""

    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_actuator_faults.params.update(
            severe_fault_prob=0.3,
            failure_coef_severe=0.1,
            failure_coef_moderate=1.0,
        )


@configclass
class UnitreeGo2RoughEGALV12UprightEnvCfg(UnitreeGo2RoughEGALV12BaselineEnvCfg):
    """V12 baseline with a flat-base penalty strong enough to compete with tracking.

    At weight -1 a 7 deg post-fault roll costs ~0.02/s against ~1/s of tracking
    reward, so the baseline policy leans away from hip and calf faults freely.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.flat_orientation_l2.weight = -10.0


@configclass
class UnitreeGo2RoughEGALV12UprightFineTrackEnvCfg(UnitreeGo2RoughEGALV12UprightEnvCfg):
    """Upright V12 plus narrow tracking kernels against steady post-fault drift.

    The std-0.5 kernels charge only ~6% for a 0.12 rad/s yaw bias. The original
    terms stay unchanged because the terrain curriculum thresholds their sum.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_fine = RewTerm(
            func=mdp.track_lin_vel_xy_exp,
            weight=0.5,
            params={"command_name": "base_velocity", "std": 0.25},
        )
        self.rewards.track_ang_vel_z_fine = RewTerm(
            func=mdp.track_ang_vel_z_exp,
            weight=0.5,
            params={"command_name": "base_velocity", "std": 0.25},
        )


@configclass
class UnitreeGo2RoughEGALV12BothFaultsEnvCfg(UnitreeGo2RoughEGALV12BaselineEnvCfg):
    """Match V12 baseline while sampling faults from all twelve joints."""

    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_actuator_faults.params["allowed_joint_indices"] = list(range(12))


@configclass
class V11FTNetObservationsCfg(ObservationsCfg):
    """V11 protocol with FTNet's required 49-D proprioception and physics input."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        foot_contacts = ObsTerm(
            func=mdp.foot_contact_boolean,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"]), "threshold": 1.0},
        )

    @configclass
    class HistoryCfg(ObservationsCfg.HistoryCfg):
        foot_contacts = ObsTerm(
            func=mdp.foot_contact_boolean,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"]), "threshold": 1.0},
        )

    @configclass
    class PrivilegedPhysicsCfg(ObsGroup):
        height_scan = ObsTerm(func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, clip=(-1.0, 5.0))
        body_mass_params = ObsTerm(func=mdp.body_mass_params)
        friction_coeffs = ObsTerm(func=mdp.friction_coeffs)
        motor_strengths = ObsTerm(func=mdp.motor_strengths)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: ObservationsCfg.CriticCfg = ObservationsCfg.CriticCfg()
    history: HistoryCfg = HistoryCfg()
    privileged: PrivilegedPhysicsCfg = PrivilegedPhysicsCfg()


@configclass
class UnitreeGo2RoughV11FTNetEnvCfg(UnitreeGo2RoughEquivGCNV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_actuator_faults.params["allowed_joint_indices"] = list(range(12))
        self.observations = V11FTNetObservationsCfg()


@configclass
class UnitreeGo2RoughV11DreamFLEXEnvCfg(UnitreeGo2RoughEquivGCNV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_actuator_faults.params["allowed_joint_indices"] = list(range(12))


@configclass
class UnitreeGo2RoughDreamFLEXV12BaselineEnvCfg(UnitreeGo2RoughV11DreamFLEXEnvCfg):
    """V11 DreamFLEX setup with the v12 fixed severe/moderate fault mixture."""

    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_actuator_faults.params.update(
            severe_fault_prob=0.3,
            failure_coef_severe=0.1,
            failure_coef_moderate=1.0,
        )


@configclass
class UnitreeGo2RoughFTNetV12BaselineEnvCfg(UnitreeGo2RoughV11FTNetEnvCfg):
    """V11 FT-Net observations and all-joint faults with v12 severity sampling."""

    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_actuator_faults.params.update(
            severe_fault_prob=0.3,
            failure_coef_severe=0.1,
            failure_coef_moderate=1.0,
        )
