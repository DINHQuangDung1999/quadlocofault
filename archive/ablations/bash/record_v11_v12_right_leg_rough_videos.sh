#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_dir"
python_bin=/home/qdinh/miniconda3/envs/env_isaaclab/bin/python
out="$repo_dir/logs/evaluation/v11_v12_right_leg_rough_videos"
mkdir -p "$out/clips" "$out/logs" "$out/matplotlib_cache"
export MPLCONFIGDIR="$out/matplotlib_cache"
max_new_cases="${1:-0}"
new_cases=0

for alpha in 0.0 0.1 0.3; do
  for leg in FR RR; do
    for model in v11_flattened_tcn v12_side_pooled; do
      if [[ "$model" == v11_flattened_tcn ]]; then
        task=EGAL-V11-FlattenedTCN-MixedTerrain-Unitree-Go2-v0
        checkpoint="$repo_dir/logs/rsl_rl/v11/egal_tcn_joint4_base8_flatten/2026-11-08_10-15-48_v11_egal_tcn_joint4_base8_flatten_4000_seed1/model_3999.pt"
      else
        task=EGAL-V12-DeepFault-SidePooled-MixedTerrain-Unitree-Go2-v0
        checkpoint="$repo_dir/logs/rsl_rl/v12/egal_deep_fault_side_pooled/2026-11-13_23-19-56_v12_egal_deep_fault_side_pooled_4000_seed1/model_3999.pt"
      fi
      for joint in hip thigh calf; do
        case_name="${model}_${leg}_${joint}"
        clip_dir="$out/clips/alpha_${alpha}/${case_name}"
        clip="$clip_dir/rl-video-step-0.mp4"
        if [[ -s "$clip" ]] && ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$clip" | awk '{exit !($1 >= 9.9)}'; then
          echo "[SKIP] alpha=$alpha $case_name"
          continue
        fi
        mkdir -p "$clip_dir"
        echo "[RUN] alpha=$alpha $case_name"
        "$python_bin" -u scripts/quadlocofault_rsl_rl/play.py \
          --headless --video --follow_camera --video_length 500 \
          --video_folder "$clip_dir" --task "$task" --checkpoint "$checkpoint" \
          --num_envs 1 --seed 0 --viewer_side right --terrain_type random_rough \
          --fault_joint "${leg}_${joint}_joint" --fault_coef "$alpha" --fault_time 3.0 \
          --fault_print_interval 0 \
          'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
          'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
          'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]' \
          'env.scene.terrain.terrain_generator.difficulty_range=[1.0,1.0]' \
          > "$out/logs/alpha_${alpha}_${case_name}.log" 2>&1
        test -s "$clip"
        new_cases=$((new_cases + 1))
        if (( max_new_cases > 0 && new_cases >= max_new_cases )); then
          echo "[PAUSE] recorded $new_cases new clips; rerun to resume"
          exit 0
        fi
      done
    done
  done
  /usr/bin/python3 archive/offline/python/compose_v11_v12_right_leg_rough_videos.py --input-dir "$out" --alpha "$alpha"
done
