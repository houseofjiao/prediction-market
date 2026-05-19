#!/bin/bash
# Benchmark with server-default-centered retail variance.
exec /opt/homebrew/bin/python3.12 tools/run_with_params.py \
    --rate-band 0.4 1.2 --notional-band 6 18 \
    --simulations 2000 --workers 18 "$@"
