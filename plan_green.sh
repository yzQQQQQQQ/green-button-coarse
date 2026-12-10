#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")"
source ./robot_env.bash
export OPENBLAS_NUM_THREADS=1
export BUTTON_SCENE_CHECKER="$PWD/coarse_scene_checker"
exec /usr/bin/python3 plan_green.py "$@"
