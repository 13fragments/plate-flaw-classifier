#!/bin/sh
# Copy the stored inputs and networks to data/, where the scripts look for them.
cd "$(dirname "$0")" || exit 1
mkdir -p data/models
cp inputs/* data/ && cp -R ../models/first ../models/second data/models/ && echo "inputs ready"
