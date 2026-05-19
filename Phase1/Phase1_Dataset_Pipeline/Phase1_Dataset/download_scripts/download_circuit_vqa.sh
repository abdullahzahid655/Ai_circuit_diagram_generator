#!/bin/bash
# Download script: CircuitVQA
# License: MIT
# URL: https://github.com/mehta-abhishek/CircuitVQA
# Size: ~680 MB

mkdir -p datasets/circuit_vqa
cd datasets/circuit_vqa

git clone https://github.com/mehta-abhishek/CircuitVQA.git datasets/circuit_vqa
cd datasets/circuit_vqa && pip install -r requirements.txt
