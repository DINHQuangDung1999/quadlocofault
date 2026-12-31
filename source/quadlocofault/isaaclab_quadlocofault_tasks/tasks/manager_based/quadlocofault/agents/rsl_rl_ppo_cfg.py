# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

# from ...rl_cfg import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
from isaaclab_rl.rsl_rl.rl_cfg import RslRlOnPolicyRunnerCfg, RslRlMLPModelCfg, RslRlPpoAlgorithmCfg
from isaaclab_quadlocofault_rl.rsl_rl.rl_cfg import RslRlGCNActorCfg, RslRlFTNetActorCfg, RslRlDreamFLEXActorCfg


@configclass
class RslRlPpoEquivGCNAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO configuration with focal-loss parameters for EquivGCN."""

    fault_focal_gamma: float = 2.0
    fault_focal_alpha: float = 0.5


@configclass
class UnitreeGo2PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    clip_actions = 2.5
    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 100
    experiment_name = "unitree_go2_base"

    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class UnitreeGo2RoughPPOGCNRunnerCfg(UnitreeGo2PPORunnerCfg):
    actor = RslRlGCNActorCfg(
        actor_hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg = RslRlGCNActorCfg.GaussianDistributionCfg(init_std=1.0,
                                                                    std_type="log"),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg = None
    )
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = "PPOGCN"
        self.experiment_name = "unitree_go2_rough_gcn"


@configclass
class UnitreeGo2RoughPPOEquivGCNRunnerCfg(UnitreeGo2RoughPPOGCNRunnerCfg):
    clip_actions = None
    max_iterations = 4000
    algorithm = RslRlPpoEquivGCNAlgorithmCfg(
        class_name="PPOEquivGCN",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        fault_focal_gamma=2.0,
        fault_focal_alpha=0.5,
    )

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EquivGCNActor"
        self.algorithm.class_name = "PPOEquivGCN"
        self.experiment_name = "unitree_go2_rough_equiv_gcn"


@configclass
class UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg(UnitreeGo2RoughPPOEquivGCNRunnerCfg):
    """Latest V11 staged pooled actor, 4000 PPO iterations."""
    clip_actions = None

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "StagedFaultGraphPooledActor"
        self.actor.actor_hidden_dims = [512, 256, 128]
        self.actor.distribution_cfg.class_name = "models.egal_actor.MirroredGaussianDistribution"
        self.actor.fault_node_injection = True
        self.actor.actor_latent_input = "gcn"
        self.actor.use_film = False
        self.actor.graph_reflection_equivariant = True
        self.actor.fault_encoder_type = "graph_staged"
        self.actor.use_fault_gate = False
        self.algorithm.schedule = "fixed"
        self.algorithm.learning_rate = 3.0e-4
        self.max_iterations = 4000
        self.experiment_name = "v11/bilateral_fault_foot_vhip_complete_left_l2_height2_link1_positive"


@configclass
class UnitreeGo2RoughPPOV12EGALBaselineRunnerCfg(UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg):
    """V12 baseline: same EGAL policy and PPO settings with mixed fault strengths."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "v12/egal_baseline"


@configclass
class UnitreeGo2RoughPPOV12EGALNoSymLeftRunnerCfg(UnitreeGo2RoughPPOV12EGALBaselineRunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALDeepFaultNoSymmetryActor"
        self.experiment_name = "v12/egal_deep_fault_no_sym_left_faults"


@configclass
class UnitreeGo2RoughPPOV12EGALNoSymBothRunnerCfg(UnitreeGo2RoughPPOV12EGALNoSymLeftRunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "v12/egal_deep_fault_no_sym_both_faults"


@configclass
class UnitreeGo2RoughPPOV12EGALSidePooledRunnerCfg(UnitreeGo2RoughPPOV12EGALBaselineRunnerCfg):
    """V12 EGAL with separate seven-node left and right graph readouts."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "StagedFaultGraphSidePooledActor"
        self.experiment_name = "v12/egal_side_pooled"


@configclass
class UnitreeGo2RoughPPOV12EGALMotorDeficitRunnerCfg(UnitreeGo2RoughPPOV12EGALBaselineRunnerCfg):
    """Unchanged EGAL actor with continuous motor-deficit supervision."""

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = "PPOEquivGCNMotorDeficit"
        self.experiment_name = "v12/egal_motor_deficit"


@configclass
class UnitreeGo2RoughPPOV12EGALDeepFaultRunnerCfg(UnitreeGo2RoughPPOV12EGALBaselineRunnerCfg):
    """V12 severity mix with three fault GCNs and a 32-64-64-1 head."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALDeepFaultActor"
        self.experiment_name = "v12/egal_deep_fault_gcn3_mlp64"


@configclass
class UnitreeGo2RoughPPOV12EGALDeepFaultSidePooledRunnerCfg(UnitreeGo2RoughPPOV12EGALDeepFaultRunnerCfg):
    """V12 deep fault detector with separate left and right graph readouts."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALDeepFaultSidePooledActor"
        self.experiment_name = "v12/egal_deep_fault_side_pooled"


@configclass
class UnitreeGo2RoughPPOV12EGALDeepFaultSidePooledFrontRearEdgeRunnerCfg(UnitreeGo2RoughPPOV12EGALDeepFaultSidePooledRunnerCfg):
    """EGAL SP with front/rear-typed base-hip edges in all six GCN layers."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALDeepFaultSidePooledFrontRearEdgeActor"
        self.experiment_name = "v12/egal_sp_front_rear_edges"


@configclass
class UnitreeGo2RoughPPOV12EGALSidePooledMSCriticRunnerCfg(UnitreeGo2RoughPPOV12EGALDeepFaultSidePooledRunnerCfg):
    """Side-pooled EGAL actor unchanged; MS-PPO v2 reflection-invariant privileged graph critic."""

    def __post_init__(self):
        super().__post_init__()
        self.critic.class_name = "MSPPOV2Critic"
        self.critic.hidden_dims = [192, 96]
        self.experiment_name = "v12/egal_sp_ms_critic"


@configclass
class UnitreeGo2RoughPPOV12EGALSidePooledOrbitMSCriticRunnerCfg(UnitreeGo2RoughPPOV12EGALSidePooledMSCriticRunnerCfg):
    """Side-pooled EGAL with orbit-shared (front/rear-distinct) joint encoders and fault heads, plus MS-PPO v2 critic."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALDeepFaultSidePooledOrbitActor"
        self.experiment_name = "v12/egal_sp_orbit_ms_critic"


@configclass
class UnitreeGo2RoughPPOV12MSPPORunnerCfg(UnitreeGo2RoughPPOV12EGALDeepFaultSidePooledRunnerCfg):
    """MS-PPO-style architecture on the proposed EGAL comparison setup."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "MSPPOActor"
        self.actor.distribution_cfg.class_name = "GaussianDistribution"
        self.critic.class_name = "MSPPOInvariantCritic"
        self.critic.hidden_dims = [352, 176]
        self.algorithm.class_name = "PPOGo2MS"
        self.experiment_name = "v12/msppo_faithful_vs_deep_fault_side_pooled"


@configclass
class UnitreeGo2RoughPPOV12MSPPOV2RunnerCfg(UnitreeGo2RoughPPOV12MSPPORunnerCfg):
    """MS-PPO with orbit-typed encoders/decoders and a privileged orbit-graph critic."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "MSPPOV2Actor"
        self.critic.class_name = "MSPPOV2Critic"
        self.critic.hidden_dims = [192, 96]
        self.experiment_name = "v12/msppo_v2"


@configclass
class UnitreeGo2RoughPPOV12MSPPOV3RunnerCfg(UnitreeGo2RoughPPOV12MSPPOV2RunnerCfg):
    """MS-PPO v2 actor with EGAL side-pooled's non-equivariant 512-256-128 MLP critic."""

    def __post_init__(self):
        super().__post_init__()
        self.critic.class_name = "MLPModel"
        self.critic.hidden_dims = [512, 256, 128]
        self.experiment_name = "v12/msppo_v3"


@configclass
class UnitreeGo2RoughPPOV12MSPPOV4RunnerCfg(UnitreeGo2RoughPPOV12MSPPOV2RunnerCfg):
    """MS-PPO v2 with one joint encoder shared by all 12 joints (EGAL-style); v2 critic unchanged."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "MSPPOV4Actor"
        self.experiment_name = "v12/msppo_v4"


@configclass
class UnitreeGo2RoughPPOV12MSPPOV5RunnerCfg(UnitreeGo2RoughPPOV12MSPPOV2RunnerCfg):
    """MS-PPO v2 with an EGAL-style supervised fault module (2 graph layers, fault, 2 graph layers).

    Uses EGAL's PPO with the focal fault-classification loss; v2 critic unchanged.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "MSPPOV5Actor"
        self.algorithm.class_name = "PPOEquivGCN"
        self.experiment_name = "v12/msppo_v5"


@configclass
class UnitreeGo2RoughPPOV12EGALDeepFaultIndependentJointRunnerCfg(UnitreeGo2RoughPPOV12EGALDeepFaultRunnerCfg):
    """V12 deep fault module with 12 untied, reflection-averaged 32-128-64-1 actors."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALDeepFaultIndependentJointActor"
        self.experiment_name = "v12/egal_deep_fault_independent_joint_actor"


@configclass
class UnitreeGo2RoughPPOV12EGALNoFaultSixGCNRunnerCfg(UnitreeGo2RoughPPOV12EGALBaselineRunnerCfg):
    """V12 pooled actor with six GCN layers and no explicit fault branch."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "NoFaultSixGCNActor"
        self.actor.supervise_fault = False
        self.actor.fault_node_injection = False
        self.experiment_name = "v12/egal_no_fault_six_gcn"


@configclass
class UnitreeGo2RoughPPOV12EGALDeepMotorDeficitRunnerCfg(UnitreeGo2RoughPPOV12EGALDeepFaultRunnerCfg):
    """Three-GCN fault detector supervised on continuous motor deficit."""

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = "PPOEquivGCNMotorDeficit"
        self.experiment_name = "v12/egal_deep_motor_deficit"


@configclass
class UnitreeGo2RoughPPOV12EGALJointFaultStrengthRunnerCfg(UnitreeGo2RoughPPOV12EGALDeepFaultRunnerCfg):
    """Side-pooled EGAL with joint fault classification and deficit regression."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALJointFaultStrengthActor"
        self.algorithm.class_name = "PPOEquivGCNJointFaultStrength"
        self.experiment_name = "v12/egal_joint_fault_strength"


@configclass
class UnitreeGo2RoughPPOV12EGALDeepFaultFlatGCNRunnerCfg(UnitreeGo2RoughPPOV12EGALDeepFaultRunnerCfg):
    """Deep-fault EGAL with a flattened 14x4 post-fault graph readout."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALDeepFaultFlatGCNActor"
        self.experiment_name = "v12/egal_deep_fault_flat_gcn4"


@configclass
class UnitreeGo2RoughPPOV12EGALFlattenedTCNMLPFaultRunnerCfg(UnitreeGo2RoughPPOV12EGALBaselineRunnerCfg):
    """V12 severity mix with flattened per-node TCNs and a 32-64-64-1 head."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALFlattenedTCNMLPFaultActor"
        self.experiment_name = "v12/egal_tcn_joint4_base8_flatten_mlp_fault"


@configclass
class UnitreeGo2RoughPPOV12EGALFaultLatent16RunnerCfg(UnitreeGo2RoughPPOV12EGALBaselineRunnerCfg):
    """V12 EGAL with a supervised 16D fault code and 16D node projection."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALFaultLatent16Actor"
        self.experiment_name = "v12/egal_fault_latent16"


@configclass
class UnitreeGo2RoughPPOV12EGALDeepFaultLatent16RunnerCfg(UnitreeGo2RoughPPOV12EGALBaselineRunnerCfg):
    """V12 EGAL with three fault GCNs and a supervised 16D latent."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALDeepFaultLatent16Actor"
        self.experiment_name = "v12/egal_deep_fault_latent16"


@configclass
class UnitreeGo2RoughPPOV11NoFaultRunnerCfg(UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg):
    """V11 with four GCN layers and no explicit fault classifier."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "StagedFaultGraphNoFaultActor"
        self.actor.supervise_fault = False
        self.actor.fault_node_injection = False
        self.experiment_name = "v11/egal_no_fault"


@configclass
class UnitreeGo2RoughPPOV11SharedActorRunnerCfg(UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg):
    """V11 with one shared 32-to-1 action MLP on each joint node."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "StagedFaultGraphActor"
        self.experiment_name = "v11/egal_shared_actor"


@configclass
class UnitreeGo2RoughPPOV11TCNRunnerCfg(UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg):
    """Legacy per-node TCN experiment, stopped after 17 iterations."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "StagedFaultGraphTCNActor"
        self.experiment_name = "v11/egal_tcn"


@configclass
class UnitreeGo2RoughPPOV11TinyTCNRunnerCfg(UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg):
    """V11 with shared joint-4/base-8 temporal encoders."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALTinyTCNActor"
        self.experiment_name = "v11/egal_tcn_joint4_base8"


@configclass
class UnitreeGo2RoughPPOV11FlattenedTCNRunnerCfg(UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg):
    """V11 with shared joint-4/base-8 TCNs and all 30 outputs flattened."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALFlattenedTCNActor"
        self.experiment_name = "v11/egal_tcn_joint4_base8_flatten"


@configclass
class UnitreeGo2RoughPPOV11FlattenedTCNMLPFaultRunnerCfg(UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg):
    """Flattened TCN EGAL with a 32-64-64-1 fault head and one fault GCN."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALFlattenedTCNMLPFaultActor"
        self.experiment_name = "v11/egal_tcn_joint4_base8_flatten_mlp_fault"


@configclass
class UnitreeGo2RoughPPOV11DeepFaultRunnerCfg(UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg):
    """V11 with three GCN fault layers and a 32-64-64-1 classifier."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "EGALDeepFaultActor"
        self.experiment_name = "v11/egal_deep_fault_gcn3_mlp64"


@configclass
class UnitreeGo2RoughPPOV11PreGraphTCNRunnerCfg(UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg):
    """V11 with one global history TCN before the graph mapping."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "StagedFaultGraphPreGraphTCNActor"
        self.experiment_name = "v11/egal_tcn_pregraph"


@configclass
class UnitreeGo2RoughPPOV11PairedFaultRunnerCfg(UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg):
    """V11 with a shared linear 64-to-1 mirrored-pair fault classifier."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "StagedFaultGraphPairedFaultActor"
        self.experiment_name = "v11/egal_paired_fault_head"


@configclass
class UnitreeGo2RoughPPOV11FTNetRunnerCfg(UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg):
    """FTNet on the v11 environment and PPO protocol."""

    def __post_init__(self):
        super().__post_init__()
        self.actor = RslRlFTNetActorCfg(
            actor_hidden_dims=[512, 256, 128],
            priv_encoder_hidden_dims=[512, 256, 128],
            hist_encoder_output_channels=[32, 32, 32],
            hist_encoder_kernel_sizes=[9, 5, 5],
            hist_encoder_strides=[2, 1, 1],
            hist_encoder_dilations=[1, 1, 1],
            hist_encoder_padding="none",
            hist_encoder_norm="none",
            hist_encoder_max_pool=False,
            hist_encoder_global_pool="none",
            hist_encoder_flatten=True,
            encoder_out_dim=8,
            activation="elu",
            obs_normalization=False,
            distribution_cfg=RslRlFTNetActorCfg.GaussianDistributionCfg(init_std=1.0, std_type="log"),
        )
        self.algorithm = RslRlPpoAlgorithmCfg(
            class_name="PPOFTNet", value_loss_coef=1.0, use_clipped_value_loss=True,
            clip_param=0.2, entropy_coef=0.01, num_learning_epochs=5,
            num_mini_batches=4, learning_rate=3.0e-4, schedule="fixed",
            gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0,
        )
        self.experiment_name = "v11/ftnet_bilateral_fault_foot_vhip_complete_left_l2_height2_link1_positive"


@configclass
class UnitreeGo2RoughPPOV12FTNetBaselineRunnerCfg(UnitreeGo2RoughPPOV11FTNetRunnerCfg):
    """FT-Net baseline with v12 severity sampling and all 12 fault joints."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "v12/ftnet_baseline"


@configclass
class UnitreeGo2RoughPPOV11DreamFLEXRunnerCfg(UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg):
    """DreamFLEX on the v11 environment and PPO protocol."""

    def __post_init__(self):
        super().__post_init__()
        self.actor = RslRlDreamFLEXActorCfg(
            actor_hidden_dims=[512, 256, 128],
            hist_encoder_hidden_dims=[512, 256, 128],
            latent_decoder_hidden_dims=[64, 128],
            fault_decoder_hidden_dims=[64, 64],
            latent_dim=16,
            activation="elu",
            obs_normalization=False,
            distribution_cfg=RslRlDreamFLEXActorCfg.GaussianDistributionCfg(init_std=1.0, std_type="log"),
        )
        self.algorithm = RslRlPpoAlgorithmCfg(
            class_name="PPODreamFLEX", value_loss_coef=1.0, use_clipped_value_loss=True,
            clip_param=0.2, entropy_coef=0.01, num_learning_epochs=5,
            num_mini_batches=4, learning_rate=3.0e-4, schedule="fixed",
            gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0,
        )
        self.experiment_name = "v11/dreamflex_bilateral_fault_foot_vhip_complete_left_l2_height2_link1_positive"


@configclass
class UnitreeGo2RoughPPOV12DreamFLEXBaselineRunnerCfg(UnitreeGo2RoughPPOV11DreamFLEXRunnerCfg):
    """V12 DreamFLEX baseline with the same actor and PPO settings as v11."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "v12/dreamflex_baseline"
