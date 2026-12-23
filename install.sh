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
# twice, and an installed model is checked, never replaced.  After the first time, typing
# `asble` is enough.  Options after `bash -s --` go to deploy/install_vps.sh, for example
#   curl -fsSL .../install.sh | sudo bash -s -- --skip-test
#   curl -fsSL .../install.sh | sudo bash -s -- --no-adapter     (no fine-tuned adapter)
# Remove everything it installed with:  sudo rm -rf /opt/asble /usr/local/bin/asble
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

  echo "Asble AI installer: code in $src, model and Python environment in $prefix, command in $bin_dir/asble"
  [ "$(uname -s)" = Linux ] || die "this command is for Linux; on Windows use the Windows command in the README"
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
  if [ -d "$src/.git" ]; then
    echo "updating Asble's code in $src ..."
    if ! git -C "$src" pull --ff-only --quiet origin "$branch"; then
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
  bash "$src/deploy/install_vps.sh" "${args[@]}" "$@"

  if [ "$interactive" = 1 ]; then
    echo
    echo "Starting the chat.  Type a message and press Enter; /help lists the commands, /exit or Ctrl-D quits."
    echo "Next time, just type:  asble"
    echo
    exec "$bin_dir/asble" < /dev/tty
  fi
  echo "Start the chat with:  asble"
}

die() { echo "error: $*" >&2; exit 1; }

main "$@"
