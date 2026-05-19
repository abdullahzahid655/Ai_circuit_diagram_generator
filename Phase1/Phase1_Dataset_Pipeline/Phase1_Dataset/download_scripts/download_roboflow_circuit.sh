#!/bin/bash
# Download script: Roboflow Circuit Recognition
# License: CC BY 4.0
# URL: https://universe.roboflow.com/rp-project/circuit-recognition
# Size: ~240 MB

mkdir -p datasets/roboflow_circuit
cd datasets/roboflow_circuit

pip install roboflow
python3 -c "
from roboflow import Roboflow
rf = Roboflow(api_key='YOUR_KEY')
project = rf.workspace('rp-project').project('circuit-recognition')
dataset = project.version(1).download('yolov8')"
