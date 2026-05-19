#!/bin/bash
# Download script: CGHD
# License: Creative Commons Attribution 4.0
# URL: https://github.com/DFKI/cghd
# Size: ~520 MB

mkdir -p datasets/cghd
cd datasets/cghd

git clone https://github.com/DFKI/cghd.git datasets/cghd
# or:
wget https://github.com/DFKI/cghd/archive/refs/heads/main.zip -O cghd.zip
unzip cghd.zip -d datasets/
mv datasets/cghd-main datasets/cghd
