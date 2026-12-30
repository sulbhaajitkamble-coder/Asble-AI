#!/usr/bin/env bash
# Runs on the server, as root, when `asble vps setup ADDRESS` is run on another computer
# (src/foundation_model/services/vps_setup.py sends this copy of the code over SSH and starts it).
# It is not meant to be run by hand.  In order:
#   1. puts the code it came with in PREFIX/src (an Asble copy already there is kept in src.previous;
#      anything else there stops it, with nothing changed);
#   2. runs deploy/install_vps.sh --server from there: the Python environment, the model of the pro
#      profile (with --download-base-model), the asble command and the Asble server (systemd service
#      asble-server, its own user `asble`, 127.0.0.1 only).  It changes no firewall rule, no other
#      service and no container;
#   3. for the light and max profiles, downloads their model with `asble pull`, as the server's user;
#   4. selects the profile and makes an API key for the computer that ran the setup (a new one
#      replaces the one an earlier setup made for it);
#   5. adds that computer's tunnel key to the login user's ~/.ssh/authorized_keys, restricted so that it
#      can only forward to 127.0.0.1:PORT (no shell, no commands, no other forwarding).
# Its last line, ASBLE-SETUP-RESULT {...}, carries the API key back over the same SSH connection;
# asble keeps that line off the screen and stores the key on the computer (mode 600).  Running it
# again is safe: every step is skipped or redone without harm, and models, settings, keys and
# conversations are kept.
set -euo pipefail
umask 022

die() { echo "error: $*"; exit 1; }
step() { echo "ASBLE-STEP $1/$TOTAL $2"; }

PROFILE=""
SERVER_PORT=""
PRECISION=""
PREFIX=/opt/asble
BIN_DIR=/usr/local/bin
KEY_NAME=""
LOGIN_USER=""
TKEY_TYPE=""
TKEY=""
TCOMMENT=""
WITH_ADAPTER=0
while [ $# -gt 0 ]; do
  case "$1" in
    --profile|--server-port|--precision|--prefix|--bin-dir|--key-name|--login-user|--tunnel-key-type|--tunnel-key|--tunnel-comment)
      [ $# -ge 2 ] || die "$1 needs a value"
      case "$1" in
        --profile) PROFILE="$2" ;;
        --server-port) SERVER_PORT="$2" ;;
        --precision) PRECISION="$2" ;;
        --prefix) PREFIX="$2" ;;
        --bin-dir) BIN_DIR="$2" ;;
        --key-name) KEY_NAME="$2" ;;
        --login-user) LOGIN_USER="$2" ;;
        --tunnel-key-type) TKEY_TYPE="$2" ;;
        --tunnel-key) TKEY="$2" ;;
        --tunnel-comment) TCOMMENT="$2" ;;
      esac
      shift ;;
    --with-adapter) WITH_ADAPTER=1 ;;
    *) die "unknown option $1" ;;
  esac
  shift
done
case "$PROFILE" in light|pro|max) ;; *) die "--profile must be light, pro or max" ;; esac
[[ "$SERVER_PORT" =~ ^[1-9][0-9]{0,4}$ ]] && [ "$SERVER_PORT" -le 65535 ] || die "--server-port must be a port number"
case "$PRECISION" in ""|bf16|int8|int4) ;; *) die "--precision must be bf16, int8 or int4" ;; esac
[[ "$PREFIX" =~ ^/[A-Za-z0-9_./-]+$ ]] && [[ "$PREFIX" != *..* ]] || die "--prefix must be an absolute path"
[[ "$BIN_DIR" =~ ^/[A-Za-z0-9_./-]+$ ]] && [[ "$BIN_DIR" != *..* ]] || die "--bin-dir must be an absolute path"
[[ "$KEY_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$ ]] || die "--key-name is 1-40 letters, digits, '.', '_' or '-'"
[[ "$LOGIN_USER" =~ ^[A-Za-z_][A-Za-z0-9_.-]{0,31}$ ]] || die "--login-user is not a user name"
[[ "$TKEY_TYPE" =~ ^(ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(256|384|521))$ ]] || die "--tunnel-key-type is not an SSH key type"
[[ "$TKEY" =~ ^[A-Za-z0-9+/=]{20,800}$ ]] || die "--tunnel-key is not an SSH public key"
[[ "$TCOMMENT" =~ ^asble-tunnel-[a-z0-9-]{1,40}$ ]] || die "--tunnel-comment must look like asble-tunnel-NAME"
[ "$(id -u)" = 0 ] || die "this needs root"
getent passwd "$LOGIN_USER" >/dev/null || die "there is no user $LOGIN_USER on this server"

CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$CODE/pyproject.toml" ] && [ -f "$CODE/.asble-uploaded" ] || die "run by asble vps setup only (the code it sends is missing)"
UPLOADED_ADAPTER="$(dirname "$CODE")/adapter"
SRC="$PREFIX/src"
VENV="$PREFIX/venv"
SERVICE_USER=asble
MARKER_NAME=".installed-by-asble-install-vps"
case "$PROFILE" in light) MODEL=qwen3-0.6b ;; pro) MODEL=qwen2.5-1.5b ;; max) MODEL=qwen3-4b ;; esac
TOTAL=5
KEY_DIR=""
cleanup() { if [ -n "$KEY_DIR" ]; then rm -rf "$KEY_DIR"; fi; }
trap cleanup EXIT

# A copy that Asble made: a git checkout (install.sh), one sent by asble vps setup, or the Windows installer's.
ours() { [ -d "$1/.git" ] || [ -f "$1/.asble-uploaded" ] || [ -f "$1/.asble-version" ]; }

step 1 "Asble's code in $SRC"
if [ -e "$PREFIX" ] && [ ! -f "$PREFIX/$MARKER_NAME" ] && [ -n "$(ls -A "$PREFIX" 2>/dev/null)" ]; then
  die "$PREFIX already holds files that Asble's installer did not put there; nothing was changed"
fi
if [ -e "$SRC" ] && [ -n "$(ls -A "$SRC" 2>/dev/null)" ] && ! ours "$SRC"; then
  die "$SRC holds files that were not installed by Asble; nothing was changed"
fi
if [ -e "$PREFIX/src.previous" ] && ! ours "$PREFIX/src.previous"; then
  die "$PREFIX/src.previous holds files that were not installed by Asble; nothing was changed"
fi
mkdir -p "$PREFIX"
touch "$PREFIX/$MARKER_NAME"  # this is Asble's installer too: install_vps.sh accepts the folder from now on
rm -rf "$SRC.partial"
cp -R "$CODE" "$SRC.partial"
chown -R root:root "$SRC.partial"
chmod -R u+rwX,go+rX,go-w "$SRC.partial"
if [ -e "$SRC" ] && [ -n "$(ls -A "$SRC" 2>/dev/null)" ]; then
  rm -rf "$PREFIX/src.previous"
  mv "$SRC" "$PREFIX/src.previous"
  echo "the code it replaces is kept in $PREFIX/src.previous"
else
  rm -rf "$SRC"
fi
mv "$SRC.partial" "$SRC"
echo "the code is in $SRC"

step 2 "the Python environment and the Asble server (deploy/install_vps.sh)"
args=(--server --skip-test --brief --prefix "$PREFIX" --bin-dir "$BIN_DIR" --port "$SERVER_PORT")
if [ "$PROFILE" = pro ]; then
  args+=(--download-base-model)
  if [ "$WITH_ADAPTER" = 1 ] && [ -f "$UPLOADED_ADAPTER/adapter.safetensors" ]; then args+=(--adapter "$UPLOADED_ADAPTER"); fi
else
  args+=(--no-model)
fi
bash "$SRC/deploy/install_vps.sh" "${args[@]}" < /dev/null

# The server's own commands, as its user, with a clean environment (as systemd starts it); a proxy
# or mirror setting of root's is passed on, so that downloads work as they do for root.
passed=()
for name in HTTPS_PROXY https_proxy HTTP_PROXY http_proxy NO_PROXY no_proxy HF_ENDPOINT; do
  if [ -n "${!name:-}" ]; then passed+=("$name=${!name}"); fi
done
as_service() (
  umask 077
  runuser -u "$SERVICE_USER" -- env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HOME="$PREFIX" LANG=C.UTF-8 ASBLE_HOME="$PREFIX" ASBLE_SHARED_HOME="$PREFIX" ${passed[@]+"${passed[@]}"} \
    "$VENV/bin/asble" "$@"
)

step 3 "the model ($MODEL)"
if [ "$PROFILE" = pro ]; then
  echo "the pro profile runs the model installed in step 2"
else
  pull=(pull "$MODEL" --yes --plain)
  if [ -n "$PRECISION" ]; then pull+=(--precision "$PRECISION"); fi
  as_service "${pull[@]}" < /dev/null
fi

step 4 "the $PROFILE profile and an API key for this computer"
as_service profile use "$PROFILE" >/dev/null
echo "selected the $PROFILE profile: questions that name no model go to $MODEL"
KEY_DIR=$(runuser -u "$SERVICE_USER" -- mktemp -d "$PREFIX/.new-key.XXXXXX")
if as_service server keys list --json | "$VENV/bin/python" -c 'import json, sys; sys.exit(0 if any(k["name"] == sys.argv[1] and k["active"] for k in json.load(sys.stdin)) else 1)' "$KEY_NAME"; then
  as_service server keys rotate "$KEY_NAME" --output "$KEY_DIR/key" >/dev/null
  echo "replaced the API key $KEY_NAME that an earlier setup made for this computer (the old one no longer works)"
else
  as_service server keys create "$KEY_NAME" --scope admin --note "made by asble vps setup for the computer that ran it" \
    --output "$KEY_DIR/key" >/dev/null
  echo "made the API key $KEY_NAME (admin scope) for this computer; only its SHA-256 is kept on this server"
fi

step 5 "the tunnel key for this computer"
# deploy/add_tunnel_key.py runs as the login user, so the file keeps its owner and a link cannot send
# the write elsewhere; the person's own keys stay as they are, only this computer's earlier line goes.
install_key=(env -i PATH=/usr/bin:/bin "$VENV/bin/python" "$SRC/deploy/add_tunnel_key.py" "$TKEY_TYPE" "$TKEY"
             "$TCOMMENT" "$SERVER_PORT")
if [ "$LOGIN_USER" != root ]; then install_key=(runuser -u "$LOGIN_USER" -- "${install_key[@]}"); fi
"${install_key[@]}" < /dev/null
if command -v restorecon >/dev/null 2>&1; then
  restorecon -R "$(getent passwd "$LOGIN_USER" | cut -d: -f6)/.ssh" 2>/dev/null || true
fi

echo "Asble is set up: the server runs on 127.0.0.1:$SERVER_PORT with the $PROFILE profile"
"$VENV/bin/python" - "$KEY_DIR/key" "$SERVER_PORT" "$PROFILE" "$MODEL" "$KEY_NAME" "$PREFIX" <<'PY'
import json, sys

path, port, profile, model, key_name, prefix = sys.argv[1:7]
with open(path) as f:
    key = f.read().strip()
print("ASBLE-SETUP-RESULT " + json.dumps({"key": key, "port": int(port), "profile": profile, "model": model,
                                         "key_name": key_name, "prefix": prefix}))
PY
