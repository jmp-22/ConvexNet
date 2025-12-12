"""Run all plotting scripts to create the PNGs used in analysis.

Usage:
  python ablation_models/create_all_graphs.py
  python ablation_models/create_all_graphs.py --install-deps

The script will attempt to activate the repo virtualenv if `env/` exists, install dependencies
when `--install-deps` is passed, and run the plotting scripts in sequence.
"""
import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / 'env'

SCRIPTS = [
    'ablation_models/plot_convex_sweep.py',
    'ablation_models/plot_plane_sweep.py',
    'ablation_models/plot_temperature_sweep.py',
    'ablation_models/plot_temperature_all_objects.py',
    'ablation_models/compare_to_baseline.py',
]


def run_cmd(cmd, env=None):
    print('> ', ' '.join(cmd))
    subprocess.check_call(cmd, env=env)


def install_deps(env_python):
    # Install only what's necessary.
    reqs = ['pandas', 'matplotlib', 'seaborn']
    cmd = [env_python, '-m', 'pip', 'install'] + reqs
    run_cmd(cmd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--install-deps', action='store_true', help='Install required python packages into env or system')
    args = parser.parse_args()

    env = os.environ.copy()

    # if repo has env/ try to use its python
    python_exec = 'python3'
    if VENV.exists():
        vbin = VENV / 'bin' / 'python'
        if vbin.exists():
            python_exec = str(vbin)

    if args.install_deps:
        install_deps(python_exec)

    # run scripts sequentially
    for s in SCRIPTS:
        script_path = ROOT / s
        if not script_path.exists():
            print(f"Skipping missing script: {script_path}")
            continue
        try:
            run_cmd([python_exec, str(script_path)], env=env)
        except subprocess.CalledProcessError as e:
            print(f"Script failed: {script_path} (exit {e.returncode}) - continuing to next script")
            continue


if __name__ == '__main__':
    main()
