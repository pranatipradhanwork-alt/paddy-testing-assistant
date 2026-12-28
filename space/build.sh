#!/bin/sh
# Copies the files the live site needs into one folder: sh space/build.sh <folder>
set -e
cd "$(dirname "$0")/.."
mkdir -p "$1/data" "$1/static" "$1/paddy-qlora"
cp agent.py app.py categories.py checker.py facts.py history.py monitor.py readings.py search.py tracing.py writer.py "$1"
cp data/facts.yaml data/out_of_scope.yaml "$1/data"
cp -R static/index.html static/admin.html static/photos "$1/static"
cp models/paddy-qlora/*.json models/paddy-qlora/*.jinja models/paddy-qlora/*.safetensors "$1/paddy-qlora"
cp space/README.md space/requirements.txt space/space_app.py "$1"
