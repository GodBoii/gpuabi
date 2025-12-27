#!/bin/bash
# Sync local code to remote GPU instance
# Usage: ./sync.sh <user@host>

set -e

if [ -z "$1" ]; then
    echo "Usage: $0 <user@host>"
    echo "Example: $0 root@ssh.vast.ai -p 12345"
    exit 1
fi

REMOTE="$@"
LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE_DIR="/workspace/gpuabi"

echo "Syncing $LOCAL_DIR to $REMOTE:$REMOTE_DIR..."

# Exclude build artifacts and large files
rsync -avz --progress \
    --exclude 'build/' \
    --exclude '.git/' \
    --exclude '*.o' \
    --exclude '*.a' \
    --exclude '*.so' \
    --exclude '__pycache__/' \
    --exclude '.venv/' \
    --exclude 'node_modules/' \
    "$LOCAL_DIR/" "$REMOTE:$REMOTE_DIR/"

echo "Sync complete!"
