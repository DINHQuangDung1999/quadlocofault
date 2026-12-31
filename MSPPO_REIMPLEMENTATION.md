# MS-PPO-style Go2 comparison

Task: `MSPPO-V12-MixedTerrain-Unitree-Go2-v0`. Its runner inherits the V12
deep fault side pooled EGAL environment and PPO settings so that architecture
is the primary comparison.

The actor has 30-frame, sign-canonicalized joint and base history; two virtual
base nodes; a 14-node graph; three shared graph layers; and hip, thigh and calf
readouts shared across legs. Reflection of the observation reflects its 12
action means exactly. Exploration uses independently learned Gaussian standard
deviations, as in the MS-PPO paper. There is no explicit fault classifier.

The critic has a separate graph and a reflection-invariant readout using the
sum, absolute difference, and squared difference of paired node features.
Motor strengths and fault labels use analogous paired features. The remaining
privileged values use invariant mean and mean-square summaries because this
environment has no documented reflection permutation for its terrain scan.
That summary discards terrain spatial detail; specifying the scan permutation
would permit a more faithful critic.

The paper does not give complete Go2 layer widths or readout implementation.
The three 48-channel graph layers, 128/64 joint readouts, and 352/176 critic
MLP are local parameter-matching choices, not claimed author settings. The
actual 4,096-environment checkpoint contains 577,158 parameters (117,340 actor,
459,818 critic). The V12 deep fault side pooled EGAL seed-1 checkpoint has
603,112 parameters (303,079 actor, 300,033 critic), so this model is 4.3%
smaller overall. Actor and critic capacities are distributed differently.

This is a faithful implementation of the stated symmetry architecture, not an
exact reproduction of the published checkpoint or its experimental protocol.

## Later variants

All variants use the V12 baseline environment (`UnitreeGo2RoughEGALV12BaselineEnvCfg`)
and the EGAL deep-fault side-pooled PPO settings. Models are in
`scripts/quadlocofault_rsl_rl/models/msppo_actor.py` and `egal_ablations.py`;
runner configs are in `agents/rsl_rl_ppo_cfg.py`.

| Task | Logs (`logs/rsl_rl/v12/`) | Change |
| --- | --- | --- |
| `MSPPO-V2-V12-MixedTerrain-Unitree-Go2-v0` | `msppo_v2` | Corrected MS-PPO: orbit-typed node encoders and decoders (left/right share, front/rear do not), sum-aggregation graph layers, exact sagittal equivariance, and a privileged orbit-graph critic (`MSPPOV2Critic`, 192-96 head). No fault supervision. |
| `MSPPO-V3-V12-MixedTerrain-Unitree-Go2-v0` | `msppo_v3` | v2 actor with EGAL's non-equivariant 512-256-128 MLP critic. |
| `MSPPO-V4-V12-MixedTerrain-Unitree-Go2-v0` | `msppo_v4` | v2 with one joint encoder shared by all 12 joints, as in EGAL; v2 critic. |
| `MSPPO-V5-V12-MixedTerrain-Unitree-Go2-v0` | `msppo_v5` | v2 with an EGAL-style supervised fault stage (2 graph layers, per-orbit fault heads, 2 graph layers) trained with EGAL's focal fault loss. |
| `EGAL-V12-SidePooled-MSCritic-MixedTerrain-Unitree-Go2-v0` | `egal_sp_ms_critic` | Ablation A: EGAL SP actor with the MS-PPO v2 critic. |
| `EGAL-V12-SidePooled-OrbitEnc-MSCritic-MixedTerrain-Unitree-Go2-v0` | `egal_sp_orbit_ms_critic` | Ablation B: A plus per-orbit joint encoders and fault heads. |
| `EGAL-V12-DeepFault-SidePooled-FrontRearEdges-MixedTerrain-Unitree-Go2-v0` | `egal_sp_front_rear_edges` | EGAL SP whose six GCN layers give base-front-hip and base-rear-hip edges their own weights (3 relations). Keeps left/right equivariance; breaks EGAL SP's front/rear swap symmetry. |

Train several seeds and evaluate them with
`archive/ablations/bash/run_v12_train_eval_seeds.sh`; summarize with
`archive/offline/python/summarize_v12_training_seeds.py`. CPU checks are in
`archive/offline/python/test_v12_msppo_and_front_rear.py`.
