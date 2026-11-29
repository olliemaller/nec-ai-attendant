#!/usr/bin/env bash
# Installs or updates the NEC AI attendant on this machine (Debian/Ubuntu), then runs a self-test.
# Run as root from a clone of this repository. Re-runnable: keeps /etc/nec-ai-attendant.json.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Run as root (sudo ./install.sh)"; exit 1; }
SRC=$(cd "$(dirname "$0")" && pwd)
APP=/opt/nec-ai-attendant
DATA=/var/lib/nec-ai-attendant
CONF=/etc/nec-ai-attendant.json
ENVF=/etc/default/nec-ai-attendant

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3-venv curl espeak-ng >/dev/null

mkdir -p "$APP/voices" "$DATA"
install -m 644 "$SRC/attendant.py" "$SRC/attendant_store.py" "$SRC/requirements.txt" "$APP/"
[ -f "$CONF" ] || install -m 640 "$SRC/config.example.json" "$CONF"

cd "$APP"
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q -r requirements.txt
if command -v nvidia-smi >/dev/null 2>&1; then
  venv/bin/pip install -q nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'
fi
LIBS=$(venv/bin/python -c 'import glob,os,site; print(":".join(p for sp in site.getsitepackages() for p in sorted(glob.glob(os.path.join(sp,"nvidia","*","lib")))))')
touch "$ENVF"
grep -v -E '^(LD_LIBRARY_PATH|HF_HUB_OFFLINE|TRANSFORMERS_OFFLINE|HF_HUB_DISABLE_TELEMETRY|DO_NOT_TRACK)=' "$ENVF" > "$ENVF.new" || true
printf '%s\n' "LD_LIBRARY_PATH=$LIBS" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 >> "$ENVF.new"
mv "$ENVF.new" "$ENVF"
chmod 644 "$ENVF"

echo "== Voice models (downloaded now, at install: the running attendant never downloads anything) =="
K=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
[ -s voices/kokoro-v1.0.onnx ] || curl -fsSL -o voices/kokoro-v1.0.onnx "$K/kokoro-v1.0.onnx"
[ -s voices/voices-v1.0.bin ] || curl -fsSL -o voices/voices-v1.0.bin "$K/voices-v1.0.bin"

id nec-ai-attendant >/dev/null 2>&1 || useradd --system --home "$DATA" --shell /usr/sbin/nologin nec-ai-attendant
chown -R nec-ai-attendant: "$DATA"
chgrp nec-ai-attendant "$CONF"

echo "== Whisper model =="
W=$(venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("whisper_model", "large-v3-turbo"))' "$CONF")
runuser -u nec-ai-attendant -- env HF_HOME="$DATA/hf" HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 \
  venv/bin/python -c 'import sys; from faster_whisper.utils import download_model; print(download_model(sys.argv[1]))' "$W"

install -m 644 "$SRC/nec-ai-attendant.service" /etc/systemd/system/
systemctl daemon-reload
systemctl stop nec-ai-attendant 2>/dev/null || true

echo "== Self-test (a simulated call on localhost) =="
set -a; . "$ENVF"; set +a
cd "$DATA"
runuser -u nec-ai-attendant -- env HF_HOME="$DATA/hf" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
  "$APP/venv/bin/python" "$APP/attendant.py" --config "$CONF" --selftest || echo "SELF-TEST FAILED: check llm_url in $CONF"

systemctl enable --now nec-ai-attendant
sleep 5
systemctl --no-pager --lines=12 status nec-ai-attendant || true
