#!/usr/bin/env bash
# D_A_GeoFormer GPU-worker bootstrap (Linux / macOS / Colab).
#
# One command, from a fresh shell:
#   curl -fsSL https://raw.githubusercontent.com/NotEmoliaN/D_A_GeoFormer/main/scripts/bootstrap.sh | bash
#
# Configure with environment variables (set them before the line above):
#   GEOFORMER_DIR              checkout location (default: $HOME/D_A_GeoFormer)
#   GEOFORMER_REPO             git URL
#   PYTHON                     python launcher (default: python3)
#   GEOFORMER_VENV=0           reuse the current environment (useful in Colab)
#   GEOFORMER_TORCH_INDEX_URL  e.g. https://download.pytorch.org/whl/cu124
#   GEOFORMER_DB_URL           Neon/Postgres URL (written to .env when set)
#   BLOB_READ_WRITE_TOKEN      Vercel Blob token (written to .env when set)
#
# Safe to re-run: an existing checkout is updated with `git pull --ff-only`, and
# an existing .venv is reused.
set -euo pipefail

DIR="${GEOFORMER_DIR:-$HOME/D_A_GeoFormer}"
REPO="${GEOFORMER_REPO:-https://github.com/NotEmoliaN/D_A_GeoFormer.git}"
PYTHON="${PYTHON:-python3}"
USE_VENV="${GEOFORMER_VENV:-1}"

echo "== D_A_GeoFormer worker bootstrap =="
echo "checkout: $DIR"

command -v git >/dev/null 2>&1 || {
  echo "error: git is required. Install git and re-run." >&2
  exit 1
}
command -v "$PYTHON" >/dev/null 2>&1 || {
  echo "error: Python not found (tried '$PYTHON'). Install Python 3.10+ and re-run." >&2
  exit 1
}

if [ -d "$DIR/.git" ]; then
  echo "Updating existing checkout..."
  git -C "$DIR" pull --ff-only
elif [ -e "$DIR" ]; then
  echo "error: $DIR exists but is not a git checkout. Move it away or set GEOFORMER_DIR." >&2
  exit 1
else
  echo "Cloning $REPO"
  git clone "$REPO" "$DIR"
fi

if [ "$USE_VENV" = "0" ]; then
  PY="$PYTHON"
  echo "Using the current Python environment (GEOFORMER_VENV=0)"
else
  VENV="$DIR/.venv"
  PY="$VENV/bin/python"
  if [ ! -x "$PY" ]; then
    echo "Creating virtualenv at $VENV"
    "$PYTHON" -m venv "$VENV"
  else
    echo "Reusing existing virtualenv"
  fi
fi

echo "Installing Python dependencies (this can take a few minutes)..."
"$PY" -m pip install --upgrade pip --quiet
if [ -n "${GEOFORMER_TORCH_INDEX_URL:-}" ]; then
  echo "Installing torch from $GEOFORMER_TORCH_INDEX_URL"
  "$PY" -m pip install torch --index-url "$GEOFORMER_TORCH_INDEX_URL"
fi
"$PY" -m pip install -r "$DIR/requirements.txt"
"$PY" -m pip install -e "$DIR"

if [ -n "${GEOFORMER_DB_URL:-}" ] || [ -n "${BLOB_READ_WRITE_TOKEN:-}" ]; then
  echo "Writing database/storage credentials to .env"
  args=(--non-interactive)
  [ -n "${GEOFORMER_DB_URL:-}" ] && args+=(--db-url "$GEOFORMER_DB_URL")
  [ -n "${BLOB_READ_WRITE_TOKEN:-}" ] && args+=(--blob-token "$BLOB_READ_WRITE_TOKEN")
  "$PY" -m geoformer init "${args[@]}"
else
  echo "No GEOFORMER_DB_URL / BLOB_READ_WRITE_TOKEN set -- configure later with:"
  echo "  geoformer init"
fi

echo
"$PY" -m geoformer doctor

echo
echo "== Ready =="
if [ "$USE_VENV" = "0" ]; then
  echo "Run:  geoformer doctor --online"
else
  echo "Activate the environment:  source '$DIR/.venv/bin/activate'"
fi
echo "Then:"
echo "  geoformer init                  # if not configured above"
echo "  geoformer data                  # download all 801 labeled tiles"
echo "  geoformer up --preset gpu       # doctor -> data -> train -> samples"
echo "  geoformer watch                 # keep processing dashboard uploads"
