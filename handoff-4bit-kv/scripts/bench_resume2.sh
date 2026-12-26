#!/bin/bash
R=/private/tmp/claude-501/s/424900480811/scratchpad
export UV_CACHE_DIR=$(HOME=/Users/huydinhtrong uv cache dir) UV_PYTHON_INSTALL_DIR=$(HOME=/Users/huydinhtrong uv python dir)
export HOME=$R/dist/home_kv HF_HUB_CACHE=$R/hub HF_HUB_OFFLINE=1; cd $R/dist; pmset -g batt | head -1; date
O=$R/dist/out_kv3; resume=(); [ -f $O/results.json ] && resume=(--resume)
exec $R/dist/kv/bin/mlx-air bench run --suite long_context --output-dir $O "${resume[@]}"
