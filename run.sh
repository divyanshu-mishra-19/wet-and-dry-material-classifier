#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/venv}"
PORT_WAS_SET="${PORT+1}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-5000}"

if [[ -d "$VENV_DIR" ]]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  PYTHON_BIN="python"
elif [[ -n "${VIRTUAL_ENV:-}" ]] && command -v python >/dev/null 2>&1; then
  echo "[INFO] Local venv not found at $VENV_DIR; using active environment ($VIRTUAL_ENV)."
  PYTHON_BIN="python"
elif command -v python3 >/dev/null 2>&1; then
  echo "[INFO] Local venv not found at $VENV_DIR; using active Python ($(which python3))."
  PYTHON_BIN="python3"
else
  echo "[ERROR] Virtual environment not found at: $VENV_DIR" >&2
  echo "Create or point VENV_DIR to your existing Raspberry Pi venv before running." >&2
  exit 1
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[ERROR] Python interpreter not found." >&2
  exit 1
fi

if ! "$PYTHON_BIN" -c "import flask, numpy, joblib, sklearn" >/dev/null 2>&1; then
  echo "[ERROR] Missing required Python packages (flask, numpy, joblib, scikit-learn)." >&2
  echo "Install missing web/ML packages with: pip install -r requirements.txt" >&2
  exit 1
fi

# On macOS, AirPlay Receiver often binds port 5000; pick next free port if PORT wasn't explicitly set
if [[ -z "$PORT_WAS_SET" ]] && [[ "$(uname -s)" == "Darwin" ]]; then
  PORT="$("$PYTHON_BIN" -c "
import socket
for p in range(5000, 5010):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(('0.0.0.0', p))
            print(p)
            break
        except OSError:
            continue
else:
    print(5000)
")"
fi

LOCAL_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || ipconfig getifaddr en0 2>/dev/null || true)"

echo "============================================================"
echo " Smart Waste Classification System"
echo " AI-Powered Thermal Waste Detection (MLX90640)"
echo "------------------------------------------------------------"
echo " Local URL : http://localhost:${PORT}"
if [[ -n "$LOCAL_IP" ]]; then
  echo " LAN URL   : http://${LOCAL_IP}:${PORT}"
fi
if [[ -f "$SCRIPT_DIR/models/testmodel.pkl" ]]; then
  echo " Model     : Found models/testmodel.pkl"
else
  echo " Model     : NOT INSTALLED (thermal feed active, waiting for models/testmodel.pkl)"
fi
echo "============================================================"

export HOST PORT
exec "$PYTHON_BIN" "$SCRIPT_DIR/app.py"
