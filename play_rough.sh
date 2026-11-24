# python scripts/quadlocofault_rsl_rl/play.py \
#     --task Base-Isaac-Velocity-Rough-Unitree-Go2-Play-v0 \
#     --num_envs 32 \
#     --checkpoint /home/dung-admin/quadloco_ws/quadlocofault/logs/rsl_rl/unitree_go2_rough_base/wave_no/model_1999.pt
    
# python scripts/quadlocofault_rsl_rl/play.py \
#     --task Oracle-Isaac-Velocity-Rough-Unitree-Go2-Play-v0 \
#     --num_envs 32 \
#     --checkpoint /home/dung-admin/quadloco_ws/quadlocofault/logs/rsl_rl/unitree_go2_rough_oracle/2026-07-24_15-03-49/model_3999.pt
    
# python scripts/quadlocofault_rsl_rl/play.py \
#     --task FTNet-Isaac-Velocity-Rough-Unitree-Go2-Play-v0 \
#     --num_envs 1 \
#     --checkpoint /home/qdinh/summerschool_ws/quadlocofault/logs/rsl_rl/unitree_go2_rough_ftnet/2026-08-30_15-20-27_benchmark_v6_4000epochs_ftnet_dreamflexrewards_nopowerdistr_leglinkcontact_footplanarvel_noclip_hist30_seed1/model_3999.pt \
#     --fault_joint FR_hip_joint

# python scripts/quadlocofault_rsl_rl/play.py \
#     --task GCN-Isaac-Velocity-Rough-Unitree-Go2-Play-v0 \
#     --num_envs 32 \
#     --checkpoint /home/dung-admin/quadloco_ws/quadlocofault/logs/rsl_rl/unitree_go2_rough_gcn/baseline/model_3999.pt

# python scripts/quadlocofault_rsl_rl/play.py \
#     --task EquivGCN-V849-NoDeviation-MixedTerrain-Unitree-Go2-Play-v0\
#     --num_envs 32 \
#     --checkpoint /home/qdinh/summerschool_ws/quadlocofault/logs/rsl_rl/unitree_go2_rough_equiv_gcn/2026-10-29_12-44-57_benchmark_v8.4.7.6_v8rewards_squared_deviation_ftnet_faults_positive_rewards_equivgcn_hist30_seed1/model_1999.pt \
#     --fault_joint FR_hip_joint \
#     --terrain_type flat \
#     'env.events.randomize_actuator_faults.interval_range_s=[5.0,5.0]'\
#     'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]'\
    # --headless \
    # --export both \
    # --export_only
# python scripts/quadlocofault_rsl_rl/play.py \
#     --task EquivGCN13Node-V84-CompleteFault-MixedTerrain-Unitree-Go2-Play-v0 \
#     --num_envs 1 \
#     --checkpoint /home/qdinh/summerschool_ws/quadlocofault/logs/rsl_rl/unitree_go2_rough_equiv_gcn_13_node/2026-10-03_03-20-06_benchmark_v8.4_complete_fault_mixed_terrain_4000epochs_equivgcn_13_node_hist30_seed1/model_3999.pt \
#     --fault_joint RR_hip_joint \
#     --terrain_type random_rough

# python scripts/quadlocofault_rsl_rl/play.py \
#     --task EquivGCNMLP-Isaac-Velocity-Rough-Unitree-Go2-Play-v0 \
#     --num_envs 1 \
#     --checkpoint /home/qdinh/summerschool_ws/quadlocofault/logs/rsl_rl/unitree_go2_rough_equiv_gcn_mlp/2026-09-29_23-24-45_benchmark_v8.4_complete_fault_mixed_terrain_4000epochs_equivgcnmlp_film_hist30_seed1/model_3999.pt\
#     --fault_joint FR_calf_joint \
#     --terrain_type flat \
#     'env.events.randomize_actuator_faults.interval_range_s=[5.0,5.0]' \
#     'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
    # --headless \
    # --export both \
    # --export_only
    # --video \
    # --video_length 500 \
    # --real-time \
    # --headless
#     --terrain_type random_rough
    # --headless \
    # --export both \
    # --export_only
    # --fault_joint FR_hip_joint

# python scripts/quadlocofault_rsl_rl/play.py\
#     --task FLEX-Isaac-Velocity-Rough-Unitree-Go2-Play-v0 \
#     --num_envs 1 \
#     --checkpoint /home/qdinh/summerschool_ws/quadlocofault/logs/rsl_rl/unitree_go2_rough_flex/2026-08-31_00-01-04_benchmark_v6_4000epochs_flex_dreamflexrewards_nopowerdistr_leglinkcontact_footplanarvel_noclip_hist30_seed1/model_3999.pt \
#     --fault_joint FR_hip_joint
    # --checkpoint /home/dung-admin/quadloco_ws/quadlocofault/logs/rsl_rl/unitree_go2_rough_flex/2026-06-10_23-36-44/model_1999.pt

# python scripts/quadlocofault_rsl_rl/play.py \
#   --task EquivGCNMLP-Isaac-Velocity-Rough-Unitree-Go2-Play-v0 \
#   --num_envs 4000 \
#   --checkpoint /home/dung-admin/quadloco_ws/quadlocofault/logs/rsl_rl/unitree_go2_rough_equiv_gcn_mlp/ftnetrewards/model_3999.pt \
#   --collect_fused_latent \
#   --headless
#   --latent_collect_step 50 \
#   --latent_tsne_perplexity 30 \
#   --latent_tsne_output fused_latent_tsne.pdf \
#   --headless \
#   --checkpoint /home/dung-admin/quadloco_ws/quadlocofault/logs/rsl_rl/unitree_go2_rough_equiv_gcn/2026-07-30_14-34-10/model_2499.pt

# python scripts/quadlocofault_rsl_rl/play.py \
#   --task Teacher-FRCalf-SingleJoint-Unitree-Go2-Play-v0 \
#   --checkpoint logs/rsl_rl/unitree_go2_fr_calf_teacher_v1/2026-10-29_08-39-47_fr_calf_teacher_v1_seed1/model_1999.pt \
#   --num_envs 32 \
#   'env.events.reset_actuator_gains.params.healthy_episode_prob=0.0' \
#   'env.events.apply_teacher_fault.params.failure_strength=0.8' \
#   'env.events.schedule_teacher_fault.params.onset_range_s=[5.0,5.0]' \
#   'env.commands.base_velocity.heading_command=false' \
#   'env.commands.base_velocity.rel_standing_envs=0.0' \
#   'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
#   'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
#   'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]'


# python scripts/quadlocofault_rsl_rl/play.py \
#     --task EquivGCN-V8476-FaultNode-MixedTerrain-Unitree-Go2-Play-v0 \
#     --num_envs 32 \
#     --checkpoint logs/rsl_rl/unitree_go2_rough_equiv_gcn_fault_node/2026-10-30_09-40-29_benchmark_v8.4.7.6_fault_node_probs_no_film_no_fault_concat_hist30_seed1/model_1999.pt    --fault_joint FR_hip_joint \
#     --fault_joint FL_calf_joint \
#     --terrain_type flat \
#     --fault_time 5.0 \
#     'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]'\


# python scripts/quadlocofault_rsl_rl/play.py \
#     --task EquivGCN-V8476-StagedFaultGraphPooled-MixedTerrain-Unitree-Go2-Play-v0 \
#     --num_envs 32 \
#     --checkpoint logs/rsl_rl/unitree_go2_rough_staged_fault_graph_pooled/2026-10-30_16-23-08_benchmark_v8.4.7.6_staged_pooled_fixed3e4_seed1_resume249_to1999/model_1999.pt \
#     --fault_joint FR_calf_joint \
#     --terrain_type flat \
#     --fault_time 5.0 \
#     --fault_coef 0.3 \
#     'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]'\

# python scripts/quadlocofault_rsl_rl/play.py \
#     --task EquivGCN-V11-StagedFaultGraphPooled-LeftFault-MixedTerrain-Unitree-Go2-Play-v0 \
#     --num_envs 32 \
#     --checkpoint logs/rsl_rl/unitree_go2_rough_v11_pooled_left_faults/2026-10-30_22-59-37_v11_left_faults_seed1/model_1999.pt \
#     --fault_joint RR_calf_joint \
#     --terrain_type flat \
#     --fault_time 5.0 \
#     --fault_coef 0.0 \
#     'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]'\

# python scripts/quadlocofault_rsl_rl/play.py \
#     --task EquivGCN-V11-StagedFaultGraphPooled-BilateralFaultFootVHIP-MixedTerrain-Unitree-Go2-Play-v0 \
#     --num_envs 32 \
#     --checkpoint logs/rsl_rl/v11/bilateral_fault_foot_vhip/2026-10-31_22-17-03_v11_bilateral_fault_foot_vhip_seed1/model_2999.pt \
#     --fault_joint FR_calf_joint \
#     --terrain_type flat \
#     --fault_time 5.0 \
#     --fault_coef 0.0 \
#     'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
    # --headless \
    # --export both \
    # --export_only

# python scripts/quadlocofault_rsl_rl/play.py \
#   --task EquivGCN-V11-StagedFaultGraphPooled-BilateralFaultFootVHIPCompleteLeftL1Positive-MixedTerrain-Unitree-Go2-Play-v0 \
#   --checkpoint /home/qdinh/summerschool_ws/quadlocofault/logs/rsl_rl/v11/bilateral_fault_foot_vhip_complete_left_l1_positive/2026-11-02_15-33-41_v11_bilateral_vhip_complete_left_l1_positive_4000_seed1/model_3000.pt \
#   --num_envs 32 \
#   --fault_joint FR_calf_joint \
#   --terrain_type flat \
#   --fault_coef 0.1 \
#   --fault_time 3.0 \
#   'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
# python scripts/quadlocofault_rsl_rl/play.py \
#     --task EquivGCN-V84-CompleteFault-MixedTerrain-Unitree-Go2-Play-v0 \
#     --num_envs 32\
#     --checkpoint /home/qdinh/summerschool_ws/quadlocofault/logs/rsl_rl/unitree_go2_rough_equiv_gcn/2026-11-03_21-11-43_benchmark_v8.4.1_complete_fault_mixed_terrain_4000epochs_equivgcn_hist30_seed1/model_3999.pt \
#     --fault_joint FL_calf_joint \
#     --fault_coef 0.0 \
#     --fault_time 5.0 \
#     --terrain_type flat \
#     'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
#     --headless \
#     --export both \
#     --export_only
# python scripts/quadlocofault_rsl_rl/play.py \
#   --task EquivGCN-V11-StagedFaultGraphPooled-BilateralFaultFootVHIPCompleteLeftL2Height2Link1Positive-MixedTerrain-Unitree-Go2-Play-v0 \
#   --checkpoint /home/qdinh/summerschool_ws/quadlocofault/logs/rsl_rl/v11/bilateral_fault_foot_vhip_complete_left_l2_height2_link1_positive/2026-11-03_00-39-01_v11_bilateral_vhip_complete_left_l2_height2_link1_positive_4000_seed1/model_3999.pt \
#   --num_envs 32 \
#   --fault_joint FR_hip_joint \
#   --fault_coef 0.0 \
#   --fault_time 3.0 \
#   --terrain_type random_rough \
#   'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
    # --headless \
    # --export both \
    # --export_only
# python scripts/quadlocofault_rsl_rl/play.py \
#   --task EGAL-V12-DeepFault-MixedTerrain-Unitree-Go2-v0 \
#   --num_envs 1 \
#   --checkpoint /home/qdinh/summerschool_ws/quadlocofault/logs/rsl_rl/v12/egal_deep_fault_gcn3_mlp64/2026-11-10_20-45-29_v12_egal_deep_fault_gcn3_mlp64_4000_seed1/model_3999.pt \
#   --fault_joint FL_calf_joint \
#   --fault_coef 0.3 \
#   --fault_time 3.0 \
#   --terrain_type random_rough \
#   'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
#   'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
#   'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]' \
#   'env.scene.terrain.terrain_generator.difficulty_range=[1.0,1.0]' \

# python scripts/quadlocofault_rsl_rl/play.py \
#   --task EGAL-V11-FlattenedTCN-MixedTerrain-Unitree-Go2-v0 \
#   --checkpoint /home/qdinh/summerschool_ws/quadlocofault/logs/rsl_rl/v11/egal_tcn_joint4_base8_flatten/2026-11-08_10-15-48_v11_egal_tcn_joint4_base8_flatten_4000_seed1/model_3999.pt \
#   --num_envs 1 \
#   --fault_joint FL_calf_joint \
#   --fault_coef 0.3 \
#   --fault_time 3.0 \
#   --terrain_type flat \
#   'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
#   'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
#   'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]' \
#   'env.scene.terrain.terrain_generator.difficulty_range=[1.0,1.0]' \


python scripts/quadlocofault_rsl_rl/play.py \
  --task EGAL-V12-NoFault-SixGCN-MixedTerrain-Unitree-Go2-v0 \
  --checkpoint logs/rsl_rl/v12/egal_no_fault_six_gcn/2026-11-16_14-10-42_v12_egal_no_fault_six_gcn_fresh_4000_seed1/model_3999.pt \
  --num_envs 1 \
  --terrain_type random_rough \
  --fault_joint FR_calf_joint \
  --fault_coef 0.1 \
  --fault_time 3.0 \                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            
  'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
  'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
  'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]' \
  'env.scene.terrain.terrain_generator.difficulty_range=[1.0,1.0]'