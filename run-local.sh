#!/usr/bin/env bash
# Start the local development server, installing the packages first if needed.
set -e
cd "$(dirname "$0")"

# npm writes this file once an install finishes. Checking for the node_modules
# folder instead would mistake a cut-off install for a complete one.
if [ ! -f node_modules/.package-lock.json ]; then
  npm ci
fi

npm run dev
