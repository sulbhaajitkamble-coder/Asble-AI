#!/usr/bin/env bash
# Asble AI: install and start the terminal chat on Linux (a VPS, a server or a PC) with one
# command.  Paste this into a terminal:
#
#   curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash
#
# What it does:
#   1. downloads Asble's code from GitHub into /opt/asble/src (it installs git first if needed);
#   2. runs deploy/install_vps.sh --download-base-model, which installs PyTorch (CPU build) and
#      Asble in /opt/asble/venv, downloads the pinned Qwen2.5-1.5B-Instruct (about 3.1 GB from
#      huggingface.co, Apache-2.0 licence, checked file by file against recorded SHA-256 hashes)
#      and the LoRA adapter this project fine-tuned for it (66 MB from github.com, checked the same
#      way; `asble --no-adapter` answers without it), and adds the `asble` command;
#   3. starts the chat.
# Running the same command again updates the code and starts the chat: nothing is downloaded
# twice, an installed model is checked, never replaced, and models, settings, API keys and
# conversations are kept.  After the first time, typing `asble` is enough.
#
# Options go after `bash -s --`, for example:  curl -fsSL .../install.sh | sudo bash -s -- --server
#   --server         also run the Asble server, so that your other computers use this one's model
#                    through an API: a systemd service on 127.0.0.1 only (docs/VPS_DEPLOYMENT.md).
#                    The chat then goes through the server:  sudo asble remote chat
#   --remove-server  stop the server and remove its service; its data is kept
#   --rollback       go back to the code from before the last update (doing it again goes forward)
#   --uninstall      remove the program, the server service and the asble command; the models,
#                    settings, API keys and conversations stay in /opt/asble
#   --no-adapter     no fine-tuned adapter      --skip-test  no test question      --help  this list
# Other options go to deploy/install_vps.sh (bash /opt/asble/src/deploy/install_vps.sh --help).
#
# For testing, ASBLE_REPO_URL, ASBLE_BRANCH, ASBLE_PREFIX and ASBLE_BIN_DIR override the defaults.
set -euo pipefail

# Everything is inside main(), which runs only after the whole file has arrived: a download
# that breaks off half-way cannot run half a script.
main() {
  local repo_url="${ASBLE_REPO_URL:-https://github.com/sulbhaajitkamble-coder/Asble-AI.git}"
  local branch="${ASBLE_BRANCH:-main}"
  local prefix="${ASBLE_PREFIX:-/opt/asble}"
  local bin_dir="${ASBLE_BIN_DIR:-/usr/local/bin}"
  local marker=".installed-by-asble-install-vps"
  local src="$prefix/src"
  local rollback=0 server=0 remove=0 arg
  local pass=()  # the options for deploy/install_vps.sh
  for arg in "$@"; do
    case "$arg" in
      -h|--help) usage; return 0 ;;
      --rollback) rollback=1; continue ;;
      --server) server=1 ;;
      --remove-server|--uninstall) remove=1 ;;
    esac
    pass+=("$arg")
  done
  [ "$(uname -s)" = Linux ] || die "this command is for Linux; on Windows use the Windows command in the README"
  if [ "$remove" = 1 ]; then  # with the installed copy of the installer: nothing is downloaded first
    [ -f "$src/deploy/install_vps.sh" ] || die "Asble is not installed in $prefix; nothing was changed"
    bash "$src/deploy/install_vps.sh" --prefix "$prefix" --bin-dir "$bin_dir" "${pass[@]}"
    return
  fi

  echo "Asble AI installer: code in $src, model and Python environment in $prefix, command in $bin_dir/asble"
  if [ "$(id -u)" -ne 0 ] && ! { mkdir -p "$prefix" "$bin_dir" 2>/dev/null && [ -w "$prefix" ] && [ -w "$bin_dir" ]; }; then
    die "run it with sudo:  curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash"
  fi
  if [ -e "$prefix" ] && [ ! -f "$prefix/$marker" ] && [ -n "$(ls -A "$prefix" 2>/dev/null)" ]; then
    die "$prefix already holds files that Asble did not install; nothing was changed"
  fi
  mkdir -p "$prefix"
  touch "$prefix/$marker"

  if ! command -v git >/dev/null; then
    command -v apt-get >/dev/null || die "git is not installed; install it, then run this command again"
    echo "installing git (needed to download Asble's code) ..."
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git
  fi
  # Each update that changes the code records the version it replaced (refs/asble/previous in the
  # copy of the code), and --rollback checks that version out again.
  if [ "$rollback" = 1 ]; then
    [ -d "$src/.git" ] || die "Asble is not installed in $src, so there is nothing to roll back"
    local previous current
    previous=$(git -C "$src" rev-parse --verify --quiet "refs/asble/previous^{commit}") \
      || die "no earlier version is recorded in $src (one is recorded at each update that changes the code)"
    current=$(git -C "$src" rev-parse HEAD)
    echo "rolling Asble's code back from ${current:0:12} to ${previous:0:12}; models, settings, keys and conversations are not touched ..."
    git -C "$src" checkout --quiet -B "$branch" "$previous" \
      || die "the code could not be rolled back (were files in $src changed?); nothing was changed"
    git -C "$src" update-ref refs/asble/previous "$current"
    echo "rolled back; --rollback again returns to ${current:0:12}, and a run without it updates to the newest version"
  elif [ -d "$src/.git" ]; then
    echo "updating Asble's code in $src ..."
    local before after
    before=$(git -C "$src" rev-parse HEAD)
    if git -C "$src" pull --ff-only --quiet origin "$branch"; then
      after=$(git -C "$src" rev-parse HEAD)
      if [ "$after" != "$before" ]; then
        git -C "$src" update-ref refs/asble/previous "$before"
        echo "updated from ${before:0:12} to ${after:0:12} (--rollback goes back)"
      else
        echo "the code is already the newest version (${after:0:12})"
      fi
    else
      echo "warning: the code could not be updated (no network, or files in $src were changed); using the installed version"
    fi
  elif [ -e "$src" ]; then
    die "$src exists but is not a copy of Asble's code; move it away, then run this command again"
  else
    echo "downloading Asble's code into $src ..."
    rm -rf "$src.partial"
    git clone --quiet --depth 1 --branch "$branch" "$repo_url" "$src.partial"
    mv "$src.partial" "$src"
  fi

  # A terminal to talk in: the chat reads from it, since this script itself arrives on stdin.
  local interactive=0
  if [ -t 1 ] && { true < /dev/tty; } 2>/dev/null; then interactive=1; fi
  local args=(--download-base-model --prefix "$prefix" --bin-dir "$bin_dir")
  if [ "$interactive" = 1 ]; then args+=(--skip-test); fi  # the chat that starts next is the test
  bash "$src/deploy/install_vps.sh" "${args[@]}" ${pass[@]+"${pass[@]}"}

  # With the server installed (now or earlier), the chat goes through it: the model is loaded once.
  local chat=("$bin_dir/asble") again="asble"
  if [ "$server" = 1 ] || [ -f "$prefix/.asble-server" ]; then
    chat+=(remote chat)
    again="sudo asble remote chat"
  fi
  if [ "$interactive" = 1 ]; then
    echo
    echo "Starting the chat.  Type a message and press Enter; /help lists the commands, /exit or Ctrl-D quits."
    echo "Next time, just type:  $again"
    echo
    exec "${chat[@]}" < /dev/tty
  fi
  echo "Start the chat with:  $again"
}

usage() {
  cat <<'USAGE'
Asble AI installer for Linux.  Run it as root:
  curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash -s -- [OPTIONS]
With no option it installs Asble, or updates it to the newest version, and starts the chat.
  --server          also run the Asble server for your other computers (docs/VPS_DEPLOYMENT.md)
  --remove-server   stop the server and remove its service; its data is kept
  --rollback        go back to the code from before the last update
  --uninstall       remove the program; models, settings, API keys and conversations are kept
  --no-adapter      answer with the base model only, without the fine-tuned adapter
  --skip-test       do not ask the test question
USAGE
}

die() { echo "error: $*" >&2; exit 1; }

main "$@"
