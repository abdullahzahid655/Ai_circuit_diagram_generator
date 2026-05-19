#!/bin/bash
# Download script: Labeled Circuit Schematic
# License: CC BY 4.0
# URL: https://universe.roboflow.com/circuit-components/labeled-circuit-schematic
# Size: ~180 MB

mkdir -p datasets/roboflow_labeled
cd datasets/roboflow_labeled

pip install roboflow
python3 -c "
from roboflow import Roboflow
rf = Roboflow(api_key='YOUR_KEY')
project = rf.workspace('circuit-components').project('labeled-circuit-schematic')
dataset = project.version(1).download('yolov8')"
