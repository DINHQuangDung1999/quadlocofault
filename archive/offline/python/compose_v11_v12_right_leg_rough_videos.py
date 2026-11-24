"""Compose 12 synchronized right-leg fault clips into one 3-column video per alpha."""
from __future__ import annotations
import argparse
import json
import subprocess
from pathlib import Path

ROWS = (('FR', 'v11_flattened_tcn', 'FR · V11 flattened TCN'),
        ('FR', 'v12_side_pooled', 'FR · V12 side pooled'),
        ('RR', 'v11_flattened_tcn', 'RR · V11 flattened TCN'),
        ('RR', 'v12_side_pooled', 'RR · V12 side pooled'))
JOINTS = ('hip', 'thigh', 'calf')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input-dir', type=Path, required=True)
    p.add_argument('--alpha', choices=('0.0','0.1','0.3'), required=True)
    args = p.parse_args()
    root = args.input_dir.resolve()
    clips = [root/'clips'/f'alpha_{args.alpha}'/f'{model}_{leg}_{joint}'/'rl-video-step-0.mp4'
             for leg, model, _ in ROWS for joint in JOINTS]
    for clip in clips:
        if not clip.is_file(): raise FileNotFoundError(clip)
    # Each source is 1280x720, 50 fps, and 9.98 s from the same 500-step protocol.
    # Scale and encode at 25 fps for a manageable 1440x1080 slide video.
    filters = []
    for i, ((leg, model, row_label), joint) in enumerate((row, joint) for row in ROWS for joint in JOINTS):
        title = f'{row_label} · {joint}'
        filters.append(f'[{i}:v]fps=25,crop=640:360:320:180,scale=480:270:flags=lanczos,drawbox=x=0:y=0:w=iw:h=34:color=black@0.68:t=fill,'
                       f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='{title}':x=10:y=7:fontsize=18:fontcolor=white[v{i}]")
    layout = '|'.join(f'{(i%3)*480}_{(i//3)*270}' for i in range(12))
    filters.append(''.join(f'[v{i}]' for i in range(12)) + f'xstack=inputs=12:layout={layout}:fill=black,format=yuv420p[vout]')
    output = root/f'right_leg_faults_alpha_{args.alpha}.mp4'
    cmd = ['ffmpeg','-y','-loglevel','error']
    for clip in clips: cmd += ['-i',str(clip)]
    cmd += ['-filter_complex',';'.join(filters),'-map','[vout]','-an','-c:v','libx264','-preset','medium','-crf','21','-movflags','+faststart',str(output)]
    subprocess.run(cmd,check=True)
    manifest = {'alpha': args.alpha, 'output': str(output), 'layout': '3 columns: hip, thigh, calf; 4 rows: FR V11, FR V12, RR V11, RR V12',
                'terrain': 'random_rough', 'difficulty': 1.0, 'command_vx_mps': 1.0, 'fault_time_s': 3.0,
                'seed': 0, 'video_length_steps': 500, 'fps_source': 50, 'fps_output': 25,
                'clips': [str(c) for c in clips]}
    (root/f'right_leg_faults_alpha_{args.alpha}.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(output)

if __name__=='__main__': main()
