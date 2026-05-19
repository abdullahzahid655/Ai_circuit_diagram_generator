#!/bin/bash
# Download script: Hand-drawn Circuit Schematic Components
# License: CC BY-NC-SA 4.0
# URL: https://www.kaggle.com/datasets/moodrammer/handdrawn-circuit-schematic-components
# Size: ~85 MB

mkdir -p datasets/handdrawn_kaggle
cd datasets/handdrawn_kaggle

kaggle datasets download -d moodrammer/handdrawn-circuit-schematic-components
unzip handdrawn-circuit-schematic-components.zip -d datasets/handdrawn_kaggle/
