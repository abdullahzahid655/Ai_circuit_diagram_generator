#!/bin/bash
# Download script: JUHCCR-v1
# License: Creative Commons Attribution 4.0
# URL: https://www.nature.com/articles/s41598-025-22404-5
# Size: ~450 MB

mkdir -p datasets/juhccr_v1
cd datasets/juhccr_v1

# Option 1: Kaggle API
pip install kaggle
kaggle datasets download -d juhccr/juhccr-v1-dataset
unzip juhccr-v1-dataset.zip -d datasets/juhccr_v1/

# Option 2: Direct from Nature supplementary
# Visit: https://doi.org/10.1038/s41598-025-22404-5
# Download supplementary dataset zip from article page
