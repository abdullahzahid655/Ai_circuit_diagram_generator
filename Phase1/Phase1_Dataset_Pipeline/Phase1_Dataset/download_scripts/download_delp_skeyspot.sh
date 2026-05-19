#!/bin/bash
# Download script: DELP / SkeySpot
# License: CC BY 4.0
# URL: https://arxiv.org/abs/2508.10449
# Size: ~890 MB

mkdir -p datasets/delp_skeyspot
cd datasets/delp_skeyspot

git clone https://github.com/SkeySpot/delp-dataset datasets/delp_skeyspot
# or download from arXiv supplementary materials
