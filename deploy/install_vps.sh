#!/usr/bin/env bash
# Install Asble on a Linux server for CPU-only use: the `asble` terminal chat, the base model it
# runs on and the LoRA adapter this project fine-tuned for it.  The one-command installer
# (install.sh at the top of the repository) downloads the code and runs this script for you.  To
# run it yourself, as root, from a checkout of this repository:
#
#   sudo bash deploy/install_vps.sh --download-base-model      first install
#   sudo bash deploy/install_vps.sh --adapter DIR              install a LoRA adapter of your own instead
#   sudo bash deploy/install_vps.sh                            update the code (after git pull)
#   sudo bash deploy/install_vps.sh --server                   also run the Asble server (systemd)
#   sudo bash deploy/install_vps.sh --server --no-model        the server without the 1.5B model (asble pull adds one)
#   sudo bash deploy/install_vps.sh --remove-server            stop and remove the server service (data is kept)
#   sudo bash deploy/install_vps.sh --uninstall                remove the program, the service and the asble
#                                                              command; models, settings, keys and conversations are kept
#
# Steps (each one is skipped when it is already done, so running the script again is safe):
#   1. checks the machine: Linux, Python 3.10 or newer, memory and free disk space;
#   2. creates a Python environment in PREFIX/venv (PREFIX is /opt/asble unless --prefix says
#      otherwise) and installs PyTorch (CPU build, from download.pytorch.org) and this package
#      with its dependencies (from pypi.org).  On Debian or Ubuntu it first installs the
#      python3-venv system package if Python cannot create the environment without it;
#   3. sets up the model in PREFIX/model.  Only with --download-base-model does it download the
#      pinned Qwen2.5-1.5B-Instruct (about 3.1 GB from huggingface.co, Apache-2.0 licence) and
#      import it.  A model that is already there is checked against the pinned hashes and is
#      never replaced;
#   4. downloads the LoRA adapter this project fine-tuned for the model (Run 2, docs/RUN_002_REPORT.md:
#      66 MB from github.com, Apache-2.0, each file checked against a pinned SHA-256) into
#      PREFIX/adapter; `asble` applies it, and `asble --no-adapter` answers without it.
#      --no-adapter skips this step; --adapter DIR copies an adapter of your own instead.  A
#      different adapter that is already there is never replaced;
#   5. installs the `asble` command in /usr/local/bin (or --bin-dir) and asks one short question.
#      `asble pull NAME` adds other models later (asble models lists them); it asks first.
#   6. with --server (and on every later run once the server is installed): runs the Asble server
#      as the systemd service asble-server, as its own system user `asble` (no login, no
#      password), listening on 127.0.0.1 only, with a memory limit (--memory-max, default three
#      quarters of this machine's memory).  The first time, it creates an admin API key and
#      writes it to /root/asble-admin-key.txt (readable by root only; it is never shown).  It
#      changes no firewall rule, no other service and no container: reach the server through an
#      SSH tunnel (docs/VPS_DEPLOYMENT.md).  The short question is then asked through the server,
#      and root's `asble` commands run as the `asble` user, so the files they write stay readable
#      by the server.
#
# Other options: --no-adapter (no fine-tuned adapter), --no-model (no base model: step 3 and 4 are skipped
# when none is installed, and `asble pull NAME` downloads another; asble vps setup uses it for its light
# and max profiles), --port N (the server's port, on 127.0.0.1), --brief (no closing hints: asble vps setup
# prints its own), --skip-test (no test question), --help.  Updates and
# --uninstall never touch the models, the adapter, settings, API keys or conversations.  The script refuses to touch a PREFIX or
# an `asble` command that it did not create.  The chat runs entirely on this server.  If memory
# runs out, the kernel stops Asble (the installer or the chat) before other programs.
set -euo pipefail

PREFIX=/opt/asble
BIN_DIR=/usr/local/bin
DOWNLOAD_BASE=0
ADAPTER_SRC=""
NO_ADAPTER=0
RUN_TEST=1
SERVER=0
REMOVE_SERVER=0
UNINSTALL=0
MEMORY_MAX=""
NO_MODEL=0
SERVER_PORT=""
BRIEF=0
SERVICE_USER=asble
UNIT=/etc/systemd/system/asble-server.service
UNIT_TAG="Description=Asble AI server"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MARKER_NAME=".installed-by-asble-install-vps"
LAUNCHER_TAG="installed by deploy/install_vps.sh"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; }
die() { echo "error: $*" >&2; exit 1; }
step() { echo; echo "== $*"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --download-base-model) DOWNLOAD_BASE=1 ;;
    --adapter) [ $# -ge 2 ] || die "--adapter needs a directory"; ADAPTER_SRC="$2"; shift ;;
    --no-adapter) NO_ADAPTER=1 ;;
    --prefix) [ $# -ge 2 ] || die "--prefix needs a directory"; PREFIX="$2"; shift ;;
    --bin-dir) [ $# -ge 2 ] || die "--bin-dir needs a directory"; BIN_DIR="$2"; shift ;;
    --skip-test) RUN_TEST=0 ;;
    --server) SERVER=1 ;;
    --remove-server) REMOVE_SERVER=1 ;;
    --uninstall) UNINSTALL=1 ;;
    --memory-max) [ $# -ge 2 ] || die "--memory-max needs a size such as 6G"; MEMORY_MAX="$2"; shift ;;
    --no-model) NO_MODEL=1 ;;
    --brief) BRIEF=1 ;;
    --port) [ $# -ge 2 ] || die "--port needs a number"; SERVER_PORT="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
  shift
done
case "$PREFIX" in /*) ;; *) die "--prefix must be an absolute path" ;; esac
case "$BIN_DIR" in /*) ;; *) die "--bin-dir must be an absolute path" ;; esac
VENV="$PREFIX/venv"
MODEL="$PREFIX/model"
ADAPTER="$PREFIX/adapter"
LAUNCHER="$BIN_DIR/asble"
SERVER_MARKER="$PREFIX/.asble-server"
if [ -n "$MEMORY_MAX" ] && ! [[ "$MEMORY_MAX" =~ ^[1-9][0-9]*[KMG]$ ]]; then
  die "--memory-max takes a size such as 6G or 5500M"
fi
if [ -n "$SERVER_PORT" ] && { ! [[ "$SERVER_PORT" =~ ^[1-9][0-9]{0,4}$ ]] || [ "$SERVER_PORT" -gt 65535 ]; }; then
  die "--port takes a port number such as 8000"
fi
if [ "$NO_MODEL" = 1 ] && [ "$DOWNLOAD_BASE" = 1 ]; then
  die "--no-model and --download-base-model cannot be used together"
fi

if [ "$UNINSTALL" = 1 ]; then  # checked before anything is removed, so that it never stops half-way
  [ -f "$PREFIX/$MARKER_NAME" ] || die "$PREFIX was not installed by this script; nothing was changed"
  [ -w "$PREFIX" ] || die "cannot change $PREFIX: run it with sudo"
  if [ -e "$LAUNCHER" ] && grep -qF "$LAUNCHER_TAG" "$LAUNCHER" 2>/dev/null && [ ! -w "$BIN_DIR" ]; then
    die "cannot remove $LAUNCHER: run it with sudo"
  fi
fi
if [ "$REMOVE_SERVER" = 1 ] || [ "$UNINSTALL" = 1 ]; then
  if [ -f "$UNIT" ]; then
    [ "$(id -u)" = 0 ] || die "removing the Asble server service needs root (sudo)"
    grep -qF "$UNIT_TAG" "$UNIT" || die "$UNIT was not written by this script; nothing was changed"
    systemctl disable --now asble-server.service || true
    rm -f "$UNIT"
    systemctl daemon-reload
    rm -f "$SERVER_MARKER"
    echo "The Asble server is stopped and will not start again (its service file $UNIT was removed)."
    if [ "$UNINSTALL" != 1 ]; then echo "Its data in $PREFIX (keys, usage, models) was kept."; fi
  elif [ "$REMOVE_SERVER" = 1 ] && [ "$UNINSTALL" != 1 ]; then
    rm -f "$SERVER_MARKER" 2>/dev/null || true
    echo "No Asble server service is installed; nothing was changed."
  fi
  if [ "$UNINSTALL" = 1 ]; then
    if [ -e "$LAUNCHER" ]; then
      if grep -qF "$LAUNCHER_TAG" "$LAUNCHER" 2>/dev/null; then
        rm -f "$LAUNCHER"
        echo "removed the command $LAUNCHER"
      else
        echo "left $LAUNCHER alone: this script did not install it"
      fi
    fi
    rm -rf "$VENV"
    echo "removed the Python environment $VENV"
    if [ -d "$PREFIX/src/.git" ] || [ -f "$PREFIX/src/.asble-uploaded" ]; then
      rm -rf "$PREFIX/src"  # the copy of the code that install.sh or asble vps setup put there (this script may run from it)
      echo "removed the code in $PREFIX/src"
    fi
    if [ -d "$PREFIX/src.previous/.git" ] || [ -f "$PREFIX/src.previous/.asble-uploaded" ]; then
      rm -rf "$PREFIX/src.previous"
      echo "removed the earlier copy of the code in $PREFIX/src.previous"
    fi
    rm -f "$SERVER_MARKER"
    echo "Kept in $PREFIX: the models, the adapter, settings, API keys, conversations and usage records."
    echo "  install again (it uses what was kept):  curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash"
    echo "  delete them too:                        sudo rm -rf $PREFIX"
    if [ -f /root/asble-admin-key.txt ]; then
      echo "The server's first admin key was kept in /root/asble-admin-key.txt (it opens the kept keys again; delete it if you will not reinstall)."
    fi
  fi
  if id "$SERVICE_USER" >/dev/null 2>&1; then
    echo "The system user $SERVICE_USER was kept (remove it with: sudo userdel $SERVICE_USER)."
  fi
  exit 0
fi

# Once the server is installed, every update keeps it running, on the new code.
if [ -f "$SERVER_MARKER" ]; then SERVER=1; fi
TOTAL=5
if [ "$SERVER" = 1 ]; then
  TOTAL=6
  [ "$(id -u)" = 0 ] || die "--server needs root: it creates a system user and a systemd service"
  case "$PREFIX" in
    /home/*|/root/*|/root|/tmp/*|/var/tmp/*) die "the server cannot run from $PREFIX (systemd keeps services out of /home, /root and /tmp); use another --prefix" ;;
  esac
fi

# If memory runs out, the kernel should stop this installer (and the chat, see the launcher) rather
# than another program on the server; raising one's own score needs no privileges.
echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true

step "1/$TOTAL checking this machine"
[ "$(uname -s)" = Linux ] || die "this installer is for Linux"
[ -f "$REPO_DIR/pyproject.toml" ] && [ -d "$REPO_DIR/src/foundation_model" ] \
  || die "run it from a checkout of the repository ($REPO_DIR does not look like one)"
if [ -e "$PREFIX" ] && [ ! -f "$PREFIX/$MARKER_NAME" ] && [ -n "$(ls -A "$PREFIX" 2>/dev/null)" ]; then
  die "$PREFIX already holds files that this script did not install; nothing was changed (use --prefix for another place)"
fi
if [ -e "$LAUNCHER" ] && ! grep -qF "$LAUNCHER_TAG" "$LAUNCHER" 2>/dev/null; then
  die "$LAUNCHER already exists and was not installed by this script; nothing was changed (use --bin-dir)"
fi
mkdir -p "$PREFIX" "$BIN_DIR" 2>/dev/null || true
[ -w "$PREFIX" ] && [ -w "$BIN_DIR" ] || die "cannot write to $PREFIX and $BIN_DIR: run with sudo, or pass --prefix and --bin-dir you own"
touch "$PREFIX/$MARKER_NAME"
command -v python3 >/dev/null || die "python3 is not installed (on Debian or Ubuntu: apt-get install -y python3)"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
  || die "Python 3.10 or newer is needed; this is $(python3 -V 2>&1)"
mem_kb=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
cpu=$(awk -F': ' '/^model name/ {print $2; exit}' /proc/cpuinfo)
bf16=no
grep -qwE 'avx512_bf16|amx_bf16' /proc/cpuinfo && bf16=yes
echo "memory $((mem_kb / 1024)) MiB, of which $((avail_kb / 1024)) MiB is free now; $(nproc) CPU cores (${cpu:-unknown model}; bfloat16 instructions: $bf16)"
echo "$(python3 -V 2>&1) on $(uname -m)"
if [ "$NO_MODEL" = 1 ] && [ ! -f "$MODEL/metadata.json" ]; then
  # no 1.5B model: the model comes later with asble pull, which checks that it fits
  [ "$mem_kb" -ge $((2 * 1024 * 1024)) ] || die "at least 2 GiB of memory is needed"
else
  [ "$mem_kb" -ge $((4 * 1024 * 1024)) ] || die "at least 4 GiB of memory is needed (the model alone takes about 3.1 GB)"
  [ "$mem_kb" -ge $((6 * 1024 * 1024)) ] || echo "warning: under 6 GiB of memory; long conversations may not fit"
fi
if [ "$NO_MODEL" != 1 ] && [ "$avail_kb" -lt $((4 * 1024 * 1024)) ]; then
  echo "warning: only $((avail_kb / 1024)) MiB of memory is free right now, and the chat needs about 4 GiB while it"
  echo "         runs.  Other programs on this server (a game server, for example) use the rest; the chat may"
  echo "         not start until some of them stop.  The installation itself needs less."
fi
need_gb=2
if [ ! -f "$MODEL/metadata.json" ] && [ "$DOWNLOAD_BASE" = 1 ]; then need_gb=9; fi
free_gb=$(df -Pk "$PREFIX" | awk 'NR==2 {print int($4 / 1024 / 1024)}')
echo "free disk space under $PREFIX: $free_gb GiB (this step needs about $need_gb GiB)"
[ "$free_gb" -ge "$need_gb" ] || die "not enough free disk space under $PREFIX"

step "2/$TOTAL Python environment in $VENV"
if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  rm -rf "$VENV"  # missing, or left half made by an interrupted run
  if ! python3 -m venv "$VENV" >/dev/null 2>&1; then
    rm -rf "$VENV"
    command -v apt-get >/dev/null || die "python3 cannot create a virtual environment; install your system's python3-venv package"
    echo "installing the python3-venv system package (Python needs it to create the environment)"
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv
    python3 -m venv "$VENV"
  fi
fi
PY="$VENV/bin/python"
"$PY" -m pip install --quiet --disable-pip-version-check --upgrade pip
if "$PY" -c 'import torch' >/dev/null 2>&1; then
  echo "PyTorch $("$PY" -c 'import torch; print(torch.__version__)') is already installed"
else
  echo "installing PyTorch, CPU build (about 200 MB), from download.pytorch.org ..."
  "$PY" -m pip install --quiet --disable-pip-version-check --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"
fi
echo "installing Asble from $REPO_DIR (with numpy, PyYAML, jsonschema, tokenizers, rich, prompt_toolkit, httpx,"
echo "fastapi, uvicorn and pydantic from pypi.org; the last three run the Asble server) ..."
"$PY" -m pip install --quiet --disable-pip-version-check "${REPO_DIR}[tokenizers,cli,serve]"
"$PY" -m pip install --quiet --disable-pip-version-check --force-reinstall --no-deps "$REPO_DIR"  # this checkout's code
FM_CONFIG_DIR="$REPO_DIR/configs" "$VENV/bin/fm" info >/dev/null \
  || die "the package was installed but does not start; see: FM_CONFIG_DIR=$REPO_DIR/configs $VENV/bin/fm info"

step "3/$TOTAL model in $MODEL"
if [ -f "$MODEL/metadata.json" ]; then
  echo "checking the installed model against the pinned hashes (this reads 3.1 GB) ..."
  if ! report=$("$VENV/bin/fm" model verify-base "$MODEL"); then
    echo "$report"
    die "$MODEL is not exactly the pinned base model; it was left untouched"
  fi
  echo "model verified: Qwen2.5-1.5B-Instruct, byte-identical to the import that was evaluated"
elif [ "$DOWNLOAD_BASE" = 1 ]; then
  "$VENV/bin/fm" model fetch-base --download-dir "$PREFIX/download" --out "$MODEL" --i-approve-download --remove-download
elif [ "$NO_MODEL" = 1 ]; then
  echo "no base model (--no-model): asble pull NAME downloads one (asble models lists them)"
else
  echo "No model is installed yet.  Run this script again with --download-base-model to download the"
  echo "pinned Qwen2.5-1.5B-Instruct (about 3.1 GB from huggingface.co, Apache-2.0 licence) and import it."
  exit 3
fi

step "4/$TOTAL LoRA adapter"
if [ -n "$ADAPTER_SRC" ]; then
  [ -f "$ADAPTER_SRC/adapter_config.json" ] && [ -f "$ADAPTER_SRC/adapter.safetensors" ] \
    || die "$ADAPTER_SRC is not an adapter directory (it needs adapter_config.json and adapter.safetensors)"
  if [ -e "$ADAPTER" ]; then
    if cmp -s "$ADAPTER_SRC/adapter.safetensors" "$ADAPTER/adapter.safetensors" \
        && cmp -s "$ADAPTER_SRC/adapter_config.json" "$ADAPTER/adapter_config.json"; then
      echo "this adapter is already installed in $ADAPTER"
    else
      die "a different adapter is installed in $ADAPTER; move it away first (nothing was replaced)"
    fi
  else
    rm -rf "$ADAPTER.partial"
    mkdir "$ADAPTER.partial"
    cp "$ADAPTER_SRC/adapter.safetensors" "$ADAPTER_SRC/adapter_config.json" "$ADAPTER.partial/"
    if [ -f "$ADAPTER_SRC/training_progress.json" ]; then cp "$ADAPTER_SRC/training_progress.json" "$ADAPTER.partial/"; fi
    mv "$ADAPTER.partial" "$ADAPTER"
    echo "adapter installed in $ADAPTER"
  fi
elif [ -f "$ADAPTER/adapter_config.json" ]; then
  echo "keeping the adapter in $ADAPTER (asble uses it with this base model; asble --no-adapter answers without it)"
elif [ "$NO_MODEL" = 1 ] && [ ! -f "$MODEL/metadata.json" ]; then
  echo "no adapter: it is made for the base model, which is not installed (--no-model)"
elif [ "$NO_ADAPTER" = 1 ]; then
  echo "no adapter (--no-adapter): asble answers with the base model as published"
else
  echo "downloading the LoRA adapter this project fine-tuned for the model (66 MB from github.com) ..."
  if ! ASBLE_SHARED_HOME="$PREFIX" "$VENV/bin/asble" --home "$PREFIX" pull medium --yes --plain; then
    echo "warning: the adapter could not be installed; asble answers with the base model as published"
  fi
fi

step "5/$TOTAL the asble command"
cat > "$LAUNCHER.new" <<EOF
#!/bin/sh
# Asble, $LAUNCHER_TAG from $REPO_DIR
# The models in $PREFIX can be used by every user of this server; root also downloads into it.
# If memory runs out, the kernel stops Asble before other programs on this server.
echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true
export ASBLE_SHARED_HOME="\${ASBLE_SHARED_HOME:-$PREFIX}"
# On a machine that runs the Asble server, root's asble commands run as the server's own user, so
# the files they write (keys, settings, models) stay readable by the server.  "asble update" stays
# root's: it updates the code, which belongs to root, and runs this installer, as install.sh does.
if [ "\$(id -u)" = 0 ] && [ -f "$SERVER_MARKER" ] && [ "\${1:-}" != update ] && command -v runuser >/dev/null 2>&1; then
  umask 077
  exec runuser -u $SERVICE_USER -- env HOME="$PREFIX" ASBLE_HOME="\${ASBLE_HOME:-$PREFIX}" \\
    ASBLE_SHARED_HOME="\$ASBLE_SHARED_HOME" "$VENV/bin/asble" "\$@"
fi
exec "$VENV/bin/asble" "\$@"
EOF
chmod 755 "$LAUNCHER.new"
mv "$LAUNCHER.new" "$LAUNCHER"
echo "installed $LAUNCHER"
if [ "$RUN_TEST" = 1 ] && [ "$SERVER" != 1 ] && [ -f "$MODEL/metadata.json" ]; then  # with the server, the question goes through it (step 6)
  echo "asking one short question (loading the model takes a little while) ..."
  "$LAUNCHER" run --greedy --max-new-tokens 48 --stats "In one sentence, who are you?" < /dev/null
fi
if [ "$SERVER" != 1 ]; then
  echo
  echo "Done.  Start a conversation with:  asble        (asble models lists the other models; asble --help the options)"
  exit 0
fi

step "6/$TOTAL the Asble server (systemd service asble-server, on 127.0.0.1 only)"
{ command -v systemctl >/dev/null && [ -d /run/systemd/system ]; } \
  || die "this machine does not run systemd; start the server yourself with: asble server start"
command -v runuser >/dev/null || die "runuser (util-linux) is needed to run the server's commands as its own user"
if [ -f "$UNIT" ] && ! grep -qF "$UNIT_TAG" "$UNIT"; then
  die "$UNIT exists and was not written by this script; nothing was changed"
fi
if id "$SERVICE_USER" >/dev/null 2>&1; then
  case "$(getent passwd "$SERVICE_USER" | cut -d: -f7)" in
    */nologin|*/false) ;;
    *) die "a user named $SERVICE_USER already exists and can log in; it was not changed (the server needs its own user)" ;;
  esac
else
  useradd --system --user-group --home-dir "$PREFIX" --no-create-home --shell /usr/sbin/nologin "$SERVICE_USER"
  echo "created the system user $SERVICE_USER (no login, no password): the server runs as this user, not as root"
fi
# The server's state and models belong to its user.  The code (venv, src) stays root's, so the
# server cannot change the program it runs.
chown "$SERVICE_USER:$SERVICE_USER" "$PREFIX"
find "$PREFIX" -mindepth 1 -maxdepth 1 ! -name venv ! -name src -exec chown -R -h "$SERVICE_USER:$SERVICE_USER" {} +
# The server's user must be able to read the program it runs (a strict umask when the environment
# was made would hide it; it holds nothing secret), and to reach the Python it was made with.
chmod -R a+rX "$VENV"
if ! check=$(runuser -u "$SERVICE_USER" -- env -i PATH=/usr/bin:/bin HOME="$PREFIX" "$VENV/bin/python" -c 'import foundation_model' 2>&1); then
  printf '%s\n' "$check" | tail -n 3 >&2
  die "the server's user $SERVICE_USER cannot run Asble with $VENV/bin/python, which was made from $(readlink "$VENV/bin/python3" 2>/dev/null || echo "$VENV/bin/python3"); a Python that only root can reach (one in /root, for example) cannot run the server.  Delete $VENV, make sure python3 is the system's (/usr/bin/python3; on Debian or Ubuntu: apt-get install -y python3 python3-venv) and run this again"
fi
# The server's own commands run with a clean environment, as systemd starts the server: nothing of
# root's environment (proxy or certificate settings, for example) reaches the service user.
as_service() (
  umask 077
  runuser -u "$SERVICE_USER" -- env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HOME="$PREFIX" LANG=C.UTF-8 ASBLE_HOME="$PREFIX" ASBLE_SHARED_HOME="$PREFIX" "$VENV/bin/asble" "$@"
)
touch "$SERVER_MARKER"
as_service server config --set location_label=vps >/dev/null
if [ -n "$SERVER_PORT" ]; then as_service server config --set "port=$SERVER_PORT" >/dev/null; fi
KEY_FILE=/root/asble-admin-key.txt
active=$(as_service server keys list --json | "$PY" -c 'import json, sys; print(sum(k["active"] for k in json.load(sys.stdin)))')
if [ "$active" = 0 ]; then
  new_key_dir=$(runuser -u "$SERVICE_USER" -- mktemp -d "$PREFIX/.new-key.XXXXXX")
  as_service server keys create owner --scope admin --note "created by the installer" --output "$new_key_dir/key" >/dev/null
  install -m 600 -o root -g root "$new_key_dir/key" "$KEY_FILE"
  rm -rf "$new_key_dir"
  echo "created the first API key (admin scope); it is in $KEY_FILE, readable by root only, and was not shown"
else
  echo "$active API key(s) already exist, so none was created (sudo asble server keys list shows them)"
fi
port=$(as_service server config --json | "$PY" -c 'import json, sys; print(json.load(sys.stdin)["port"])')
if ! systemctl is-active --quiet asble-server.service; then
  if ! "$PY" -c "import socket, sys; s = socket.socket(); s.settimeout(1); sys.exit(1 if s.connect_ex(('127.0.0.1', $port)) == 0 else 0)"; then
    die "another program already listens on 127.0.0.1:$port; choose another port (sudo asble server config --set port=8010) and run this again"
  fi
fi
if [ -z "$MEMORY_MAX" ]; then MEMORY_MAX="$((mem_kb * 3 / 4 / 1024))M"; fi
as_service server unit --launcher "$VENV/bin/asble" --user "$SERVICE_USER" --memory-max "$MEMORY_MAX" > "$UNIT.new"
chmod 644 "$UNIT.new"
mv "$UNIT.new" "$UNIT"
systemctl daemon-reload
systemctl enable --quiet asble-server.service
systemctl restart asble-server.service
echo "waiting for the server to answer on 127.0.0.1:$port (memory limit $MEMORY_MAX) ..."
answered=0
for _ in $(seq 1 90); do
  if as_service server health --url "http://127.0.0.1:$port" --timeout 2 >/dev/null 2>&1; then answered=1; break; fi
  sleep 2
done
if [ "$answered" != 1 ]; then
  journalctl -u asble-server.service -n 30 --no-pager 2>/dev/null || true
  die "the server did not answer on 127.0.0.1:$port; the lines above are its log"
fi
# `sudo asble remote chat` on this machine talks to the server, so the model is loaded only once.
if [ -f "$KEY_FILE" ] && ! as_service remote list --json | "$PY" -c 'import json, sys; sys.exit(0 if any(r["name"] == "local" for r in json.load(sys.stdin)) else 1)'; then
  as_service remote add local "http://127.0.0.1:$port" --key-stdin < "$KEY_FILE" >/dev/null
  echo "added the server as the remote 'local' for root's asble commands on this machine"
fi
if [ "$RUN_TEST" = 1 ] && [ -f "$KEY_FILE" ]; then
  echo "asking one short question through the server (the first answer waits for the model to load) ..."
  as_service remote ask --server local --max-tokens 48 "In one sentence, who are you?" < /dev/null \
    || echo "warning: the server answers /health but the question failed; see: journalctl -u asble-server -n 50"
fi
address=$(hostname -I 2>/dev/null | awk '{print $1}')
echo
echo "The Asble server is running at http://127.0.0.1:$port, on this machine only, and starts again by itself after a reboot."
echo "Answers are written here, on this server.  Talk to it on this machine with:  sudo asble remote chat"
echo "  status:  systemctl status asble-server          log:    journalctl -u asble-server -f"
echo "  stop:    sudo systemctl stop asble-server       start:  sudo systemctl start asble-server"
echo "  keys:    sudo cat $KEY_FILE   (keep it secret; one key per device: sudo asble server keys create laptop)"
if [ "$BRIEF" != 1 ]; then
  echo "From your own computer, the easiest way is to run there:  asble vps setup ${address:-THIS-SERVER}"
  echo "(it connects over SSH, adds a key for that computer and opens the tunnel by itself).  By hand"
  echo "(docs/VPS_DEPLOYMENT.md), keep an SSH tunnel open and connect through it:"
  echo "  ssh -N -L $port:127.0.0.1:$port root@${address:-THIS-SERVER}"
  echo "  asble remote add vps http://127.0.0.1:$port      (it asks for the key)"
  echo "  asble remote chat"
fi

