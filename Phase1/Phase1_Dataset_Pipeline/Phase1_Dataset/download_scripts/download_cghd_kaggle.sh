#!/bin/bash
# Download script: CGHD-1152 (Kaggle)
# License: CC BY 4.0
# URL: https://www.kaggle.com/datasets/johannesbayer/cghd1152
# Size: ~480 MB

mkdir -p datasets/cghd_kaggle
cd datasets/cghd_kaggle

pip install kaggle
# Set up ~/.kaggle/kaggle.json with your API key first
kaggle datasets download -d johannesbayer/cghd1152
unzip cghd1152.zip -d datasets/cghd_kaggle/
