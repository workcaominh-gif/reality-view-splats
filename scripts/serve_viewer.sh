#!/bin/sh
# Serve the offline Gaussian viewer locally: http://localhost:8765/
cd "$(dirname "$0")/../site" && python3 -m http.server 8765
