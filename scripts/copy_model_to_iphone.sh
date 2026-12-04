#!/bin/bash
# Copy the model into watershed-next's Documents folder on a USB-connected iPhone.
#
# Usage: [BUNDLE_ID=...] scripts/copy_model_to_iphone.sh DEVICE MODEL_DIR
#   DEVICE:    name or identifier from `xcrun devicectl list devices`
#   MODEL_DIR: the downloaded unsloth/Qwen4-35B-A3B-MLX-4bit folder
#   BUNDLE_ID: the app's bundle ID (default: the one in project.yml)
# Install the app first: the copy goes into its data container. About 34 GB.
set -euo pipefail
[ $# -eq 2 ] || { sed -n 2,8p "$0"; exit 2; }
DEV=$1 SRC=$2
BUNDLE=${BUNDLE_ID:-com.mpesce.watershed-next}
DST=Documents/Qwen4-35B-A3B-MLX-4bit
for f in config.json tokenizer.json $(cd "$SRC" && ls model-*.safetensors); do
  [ -f "$SRC/$f" ] || { echo "missing $SRC/$f"; exit 1; }
  printf '%s (%s bytes) ... ' "$f" "$(stat -f %z "$SRC/$f")"
  start=$(date +%s)
  xcrun devicectl device copy to --device "$DEV" --domain-type appDataContainer \
    --domain-identifier "$BUNDLE" --source "$SRC/$f" --destination "$DST/$f" > /dev/null
  echo "$(( $(date +%s) - start )) s"
done
echo "Done. Open the app on the phone."
