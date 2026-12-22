#!/bin/bash
# Install what the bakers (`python3 -m tools.bake_all`) need.
set -euo pipefail

if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

pip3 install --quiet --break-system-packages numpy Pillow >/dev/null
