# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registrations for Unitree Go2 fault-tolerant locomotion."""

import gymnasium as gym

from . import agents


_ENTRY_POINT = "isaaclab_quadlocofault:CustomManagerBasedRLEnv"
_AGENT_MODULE = f"{agents.__name__}.rsl_rl_ppo_cfg"


def _register(task_id: str, env_cfg: str, runner_cfg: str, terrain: str) -> None:
    """Register one task with the common environment and agent metadata."""
    gym.register(
        id=task_id,
        entry_point=_ENTRY_POINT,
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{terrain}_env_cfg:{env_cfg}",
            "rsl_rl_cfg_entry_point": f"{_AGENT_MODULE}:{runner_cfg}",
            "skrl_cfg_entry_point": f"{agents.__name__}:skrl_{terrain}_ppo_cfg.yaml",
        },
    )



_register(
    task_id="EquivGCN-V84-CompleteFault-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEquivGCNV84CompleteFaultEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOEquivGCNRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EquivGCN-V84-CompleteFault-MixedTerrain-Unitree-Go2-Play-v0",
    env_cfg="UnitreeGo2RoughEquivGCNV84CompleteFaultEnvCfg_PLAY",
    runner_cfg="UnitreeGo2RoughPPOEquivGCNRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EquivGCN-V11-StagedFaultGraphPooled-BilateralFaultFootVHIPCompleteLeftL2Height2Link1Positive-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEquivGCNV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EquivGCN-V11-StagedFaultGraphPooled-BilateralFaultFootVHIPCompleteLeftL2Height2Link1Positive-MixedTerrain-Unitree-Go2-Play-v0",
    env_cfg="UnitreeGo2RoughEquivGCNV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveEnvCfg_PLAY",
    runner_cfg="UnitreeGo2RoughPPOV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-Baseline-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALBaselineRunnerCfg",
    terrain="rough",
)

_register(
    task_id="MSPPO-V12-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12MSPPORunnerCfg",
    terrain="rough",
)

_register(
    task_id="MSPPO-V2-V12-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12MSPPOV2RunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-SidePooled-MSCritic-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALSidePooledMSCriticRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-SidePooled-OrbitEnc-MSCritic-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALSidePooledOrbitMSCriticRunnerCfg",
    terrain="rough",
)

_register(
    task_id="MSPPO-V3-V12-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12MSPPOV3RunnerCfg",
    terrain="rough",
)

_register(
    task_id="MSPPO-V4-V12-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12MSPPOV4RunnerCfg",
    terrain="rough",
)

_register(
    task_id="MSPPO-V5-V12-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12MSPPOV5RunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-NoSym-LeftFaults-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALNoSymLeftRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-NoSym-BothFaults-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BothFaultsEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALNoSymBothRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-SidePooled-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALSidePooledRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-DeepFault-SidePooled-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALDeepFaultSidePooledRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-DeepFault-SidePooled-FrontRearEdges-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALDeepFaultSidePooledFrontRearEdgeRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-DeepFault-SidePooled-Upright-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12UprightEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALDeepFaultSidePooledRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-DeepFault-SidePooled-UprightFineTrack-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12UprightFineTrackEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALDeepFaultSidePooledRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-JointFaultStrength-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALJointFaultStrengthRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-DeepFault-FlatGCN4-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALDeepFaultFlatGCNRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-DeepFault-IndependentJoint-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALDeepFaultIndependentJointRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-NoFault-SixGCN-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALNoFaultSixGCNRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-MotorDeficit-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALMotorDeficitRunnerCfg",
    terrain="rough",
)

_register(
    task_id="EGAL-V12-DeepMotorDeficit-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12EGALDeepMotorDeficitRunnerCfg",
    terrain="rough",
)

_register(
    task_id="FTNet-V12-Baseline-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughFTNetV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12FTNetBaselineRunnerCfg",
    terrain="rough",
)

for variant, runner in (
    ("DeepFault", "UnitreeGo2RoughPPOV12EGALDeepFaultRunnerCfg"),
    ("FlattenedTCNMLPFault", "UnitreeGo2RoughPPOV12EGALFlattenedTCNMLPFaultRunnerCfg"),
    ("FaultLatent16", "UnitreeGo2RoughPPOV12EGALFaultLatent16RunnerCfg"),
    ("DeepFaultLatent16", "UnitreeGo2RoughPPOV12EGALDeepFaultLatent16RunnerCfg"),
):
    _register(
        task_id=f"EGAL-V12-{variant}-MixedTerrain-Unitree-Go2-v0",
        env_cfg="UnitreeGo2RoughEGALV12BaselineEnvCfg",
        runner_cfg=runner,
        terrain="rough",
    )

_register(
    task_id="DreamFLEX-V12-Baseline-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughDreamFLEXV12BaselineEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV12DreamFLEXBaselineRunnerCfg",
    terrain="rough",
)

for variant, runner in (
    ("NoFault", "UnitreeGo2RoughPPOV11NoFaultRunnerCfg"),
    ("SharedActor", "UnitreeGo2RoughPPOV11SharedActorRunnerCfg"),
    ("TCN", "UnitreeGo2RoughPPOV11TCNRunnerCfg"),
    ("TinyTCN", "UnitreeGo2RoughPPOV11TinyTCNRunnerCfg"),
    ("FlattenedTCN", "UnitreeGo2RoughPPOV11FlattenedTCNRunnerCfg"),
    ("FlattenedTCNMLPFault", "UnitreeGo2RoughPPOV11FlattenedTCNMLPFaultRunnerCfg"),
    ("DeepFault", "UnitreeGo2RoughPPOV11DeepFaultRunnerCfg"),
    ("TCNPreGraph", "UnitreeGo2RoughPPOV11PreGraphTCNRunnerCfg"),
    ("PairedFault", "UnitreeGo2RoughPPOV11PairedFaultRunnerCfg"),
):
    _register(
        task_id=f"EGAL-V11-{variant}-MixedTerrain-Unitree-Go2-v0",
        env_cfg="UnitreeGo2RoughEquivGCNV11BilateralFaultFootVHIPCompleteLeftL2Height2Link1PositiveEnvCfg",
        runner_cfg=runner,
        terrain="rough",
    )

_register(
    task_id="FTNet-V11-BilateralFaultFootVHIPCompleteLeftL2Height2Link1Positive-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughV11FTNetEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV11FTNetRunnerCfg",
    terrain="rough",
)

_register(
    task_id="DreamFLEX-V11-BilateralFaultFootVHIPCompleteLeftL2Height2Link1Positive-MixedTerrain-Unitree-Go2-v0",
    env_cfg="UnitreeGo2RoughV11DreamFLEXEnvCfg",
    runner_cfg="UnitreeGo2RoughPPOV11DreamFLEXRunnerCfg",
    terrain="rough",
)
