#!/bin/bash
# Paired test: in each run the original pivot step runs first (timed, result discarded), the starting state is put
# back, then the predicted method runs from the same state. Same settings as run_pivot.sh.
PIVOT=paired exec "$(dirname "$0")/run_pivot.sh" "$@"
