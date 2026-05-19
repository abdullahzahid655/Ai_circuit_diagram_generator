#!/bin/bash
# Download script: KiCad Symbol Libraries
# License: CC BY-SA 4.0
# URL: https://gitlab.com/kicad/libraries/kicad-symbols
# Size: ~55 MB

mkdir -p datasets/kicad_symbols
cd datasets/kicad_symbols

git clone https://gitlab.com/kicad/libraries/kicad-symbols.git datasets/kicad_symbols
pip install kicad-python  # For parsing .kicad_sym files
# Then render each symbol to image using PIL/cairo
