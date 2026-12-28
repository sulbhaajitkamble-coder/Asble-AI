# Running the Asble server on a VPS

Your VPS keeps the models and answers every request. Your other computers (Windows, Linux, Mac)
are clients: they hold no model and connect over an authenticated HTTPS or SSH-tunnelled API.

```
 laptop / desktop                          VPS (Linux, CPU only)
 ┌──────────────────────┐   SSH tunnel    ┌──────────────────────────────────────────────┐
 │ asble remote chat    │ ─────────────── │ 127.0.0.1:8000  asble-server (systemd, user  │
 │ (client only: no     │   or HTTPS via  │                 "asble"): API keys, router,  │
 │  PyTorch, no model)  │   your proxy    │                 one model in memory at a time│
 └──────────────────────┘                 │ /opt/asble      models, adapter, settings    │
                                          └──────────────────────────────────────────────┘
```

Status: **IMPLEMENTED**, and tested here with a stand-in for systemd. The server itself, its keys, the
router, streaming and the remote client were run for real, against real models, in a Linux container (4
vCPU, 16 GB). The one-command server install was rehearsed end to end in an Ubuntu 24.04 container
(Python 3.12.3), with a stand-in for `systemctl` that starts the service the way its unit file says: as
the `asble` user, with no capabilities and NoNewPrivileges, the system read-only except `/opt/asble`,
a private `/tmp`, `/home` and `/root` hidden, a minimal `/dev`, two CPUs and a 5859M memory limit. It
covered a first install with the model already in place, a second run after a failed one, an
upgrade from the version of 23 December, a second client with its own key, a stop and start, and the
uninstall. The unit file passes `systemd-analyze verify`, and `systemd-analyze security` rates it
3.0 (OK). Not emulated: `RestrictAddressFamilies=`, `RestrictNamespaces=` and the other kernel-level
restrictions, and `Restart=`. It has **not yet been run on a real VPS or by a real systemd**.

## The easy way: one command on your computer

On your own computer (Windows, Linux or macOS, with Asble installed), give the server's address:

```bash
asble vps setup 203.0.113.10
```

`asble setup` offers the same as a choice: run the models on this computer, or on your server.
Status: **IMPLEMENTED**, tested here without a real server ([how](#how-the-setup-was-tested)). It has
**not yet set up a real VPS**.

It works in four steps, each shown as it happens:

1. **Connect and look.** It logs in with your computer's own `ssh`. If the server asks for its password,
   type it: ssh reads it, Asble never sees it. A short check reads the system, processor, memory, disk,
   Python, the ports in use, Docker, an earlier Asble, and whether the download sites answer. It
   changes nothing.
2. **What the server has.** A summary of what the check found.
3. **The plan.** The profile that fits: **pro** when its 1.5B model fits the memory that is free now,
   under the service's limit (three quarters of the memory), else **light**. **max** only when you ask
   for it (`--profile max`), with a warning that it is slow on a CPU. The plan lists every change and
   what stays as it is. When something stops it (no systemd, Python older than 3.10, a folder holding
   someone else's files, too little disk ...), it says what and how to fix it, and changes nothing.
   Otherwise it asks before it changes anything.
4. **Set up.** It sends Asble's code from your computer over the same SSH, so a private repository
   works too: nothing comes from GitHub, except the pro profile's adapter when your computer does not
   have it. The server checks that the code arrived whole (SHA-256) and runs the installer:
   * the Python environment: PyTorch for the CPU from download.pytorch.org, the rest from pypi.org;
   * the profile's model from huggingface.co, every file checked against its pinned hash;
   * the Asble server, as the systemd service `asble-server`, as its own user `asble`, on 127.0.0.1 only;
   * an API key for your computer, and your computer's tunnel key in the login user's
     `~/.ssh/authorized_keys` ([below](#the-keys-it-makes)).

Then it saves the server on your computer (as `vps`), opens the SSH tunnel and asks one test
question, so you see a real answer from your server. After that, this opens the tunnel by itself:

```bash
asble remote chat
```

On a computer with no model of its own, plain `asble` does the same. For the browser chat, run
`asble vps tunnel`, open the address it shows and paste the key from the file it names.

**What it never does:** change the firewall, open a port to the internet, stop or change another
service, a container or another user's files, or replace a model that is already there.

| Option | What |
|---|---|
| `--user NAME` (or `NAME@ADDRESS`) | log in as another user than root; that user needs sudo without a password |
| `--ssh-port N` | the server's SSH port, when it is not 22 |
| `--profile light\|pro\|max` | this profile instead of the recommended one |
| `--server-port N` | the port of Asble's server on 127.0.0.1 there; by default 8000, or the next free one |
| `--name NAME` | the server's name on this computer (default `vps`) |
| `--prefix DIR`, `--bin-dir DIR` | where it installs on the server (default `/opt/asble` and `/usr/local/bin`) |
| `--yes` | set up without asking (the plan is still shown) |
| `--no-test` | skip the test question |
| `--plain`, `--theme` | plain text; the colour theme |

**Running it again** updates the server. It sends your computer's Asble again and keeps the code it
replaces in `/opt/asble/src.previous`. The profile, models, settings and conversations stay. This
computer's API key is replaced: the old one stops working. On the server, `asble update` refuses code
sent this way and says to run `asble vps setup` again from the computer that sent it.

### The keys it makes

* **The API key** is made on the server, which keeps only its SHA-256. It comes back over the SSH
  connection and is stored on your computer in a file only you can read (`asble remote list` shows
  where). It is never shown on screen or written to a log. It is an admin key named `client-` and
  your computer's name.
* **The tunnel key** is an ed25519 key that `ssh-keygen` makes on your computer, in Asble's folder
  (`ssh/tunnel-vps`). On the server it can do one thing: forward a connection to Asble's port on
  127.0.0.1. Its line in `authorized_keys` starts with
  `restrict,port-forwarding,permitopen="127.0.0.1:8000",command="cat >/dev/null"`. On OpenSSH older
  than 7.2, the line has `no-pty,no-agent-forwarding,...` instead. Either way: no shell, no commands,
  no other forward. Your own keys and your password login stay as they were.
* **The server's identity.** The first connection remembers the server's host key in your own
  `known_hosts`, as answering yes would (OpenSSH 7.6 or newer). The tunnel then accepts only that
  server.

The tunnel ends when the Asble program that opened it ends; no ssh is left running in the background.

### Removing it

On your computer, `asble remote remove vps` deletes the saved server, its API key and the tunnel
key. On the server, delete the line ending in `asble-tunnel-...` from `~/.ssh/authorized_keys`, and
remove the server with the uninstall command in [Update, roll back, remove](#update-roll-back-remove).

### How the setup was tested

This test machine has no real VPS and no OpenSSH, so:

* the read-only check ran for real here (Ubuntu 24.04, Python 3.13), in 0.8 s;
* the server-side script (`deploy/remote_setup.sh`) ran as root here, with stand-ins for the
  installer, `runuser` and `asble`. Checked: the code put in place; a second run keeping the first
  copy; the key made, then replaced; the tunnel key added once, with the owner's keys kept; a folder
  holding someone else's files refused;
* the whole command ran through a stand-in for `ssh` that runs the server's side on this machine.
  Checked: the code sent and unpacked; the key never shown; the server saved; the tunnel opened; the
  test question answered by a stand-in server;
* the plan was checked against 25 made-up servers: a good one, too little memory, no systemd, an old
  Python, ports in use, an earlier setup, and others.

That is 66 tests in `tests/app/test_vps_setup.py`, with the ones for `asble setup`, plain `asble` and
`asble update`. The installer's new options for this (`--no-model`, `--port`, `--brief`) were checked
with ShellCheck, not run. Not tested yet: a real `ssh` and `sshd`, a real systemd, the real installer
started by the setup, and Windows' OpenSSH.

## What the server needs

| | Needed | Notes |
|---|---|---|
| System | Linux with systemd; Ubuntu or Debian for the automatic package step | other distributions work if Python 3.10+ and `python3-venv` are there |
| Processor | 2 cores or more; no graphics card | answers are written by the CPU, one request at a time |
| Memory | 4 GiB at least; 8 GiB recommended | at an 8,192-token context, PRO's model needs about 3.8 GiB and MAX's about 5.9 GiB at int8 or 4.4 GiB at int4 (estimates; int4 peaked at 3.4 GB in a short conversation) |
| Disk | about 9 GB free for the first install | more for each extra model: [MODEL_STORAGE.md](MODEL_STORAGE.md) |
| Network | outbound HTTPS to github.com, pypi.org, download.pytorch.org and huggingface.co while installing | the running server needs no outbound connection |

Which product profile fits which server: [PRODUCT_PROFILES.md](PRODUCT_PROFILES.md).

## Install the server

Log in to the VPS (`ssh root@YOUR-SERVER`) and paste:

```bash
curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash -s -- --server
```

It installs Asble into `/opt/asble`, downloads Qwen2.5-1.5B-Instruct (3.1 GB, every file checked
against a pinned SHA-256) and the Run 2 adapter (66 MB). Then it sets up the server, step by step (each step is skipped
when it is already done):

1. creates the system user `asble`, with no login and no password, which owns the server's state;
2. creates an **admin API key** and writes it to `/root/asble-admin-key.txt` (mode 600). The key
   is never printed;
3. writes `/etc/systemd/system/asble-server.service` (shown with `asble server unit`). The service:
   * listens on **127.0.0.1:8000 only**;
   * gets a memory limit (default: three quarters of the machine's memory; `--memory-max 5G` sets
     another);
   * runs with systemd's hardening options: read-only system, private `/tmp`, no new privileges;
4. starts the service and waits until `/health` answers.

It changes **no firewall rule, no other service, no container and no web-server configuration**.
Nothing is reachable from the internet until you decide how to reach it (below).

## Start, stop, status, logs

```bash
sudo systemctl status asble-server
```

```bash
sudo systemctl stop asble-server
```

```bash
sudo systemctl start asble-server
```

```bash
sudo journalctl -u asble-server -f
```

```bash
sudo asble server status
```

The audit log records refused keys, key changes, model loads and profile changes, never a key or a
conversation. Search it by kind of event, time and key:

```bash
sudo asble server logs --kind auth_failed --since 1d
```

Changes made with `asble` commands on the server (a profile chosen, a setting or provider changed,
a model pulled or removed, a backup made) are `admin_command` entries, with who ran the command and
the names of what changed, never the values ([SECURITY.md](SECURITY.md) lists the commands):

```bash
sudo asble server logs --kind admin_command --since 1w
```

`--kind` can be repeated; `--since` takes `30m`, `12h`, `1d` or `2w` back from now, or a UTC date or
time; `--key NAME` keeps the events naming that key; `-n 100` shows more (40 by default, the newest).
The search reads the rotated files (`audit.1.jsonl` to `audit.5.jsonl`) too. Real output from a scratch
home, after a key was rotated:

```
2026-12-25T08:30:37Z  key_revoked          key_id=c17bd964 key_name=laptop rotated_to=6133b851
```

An event written while the server answered a request carries that request's id, the same value as
the response's `X-Request-ID` header, so a client's error can be matched to its log entry.

Each line of the log carries the hash of the line before it, so a line changed, removed or added by
hand breaks the chain at the next line. Check it (it exits with 1 when the chain is broken):

```bash
sudo asble server logs verify
```

It ends with the newest line's hash. Keep that somewhere off the server (a password manager will do):
the chain alone cannot see a log cut short, or rewritten whole by someone who also writes every hash
again, but `sudo asble server logs verify --head HASH` can, because the line you noted must still be
there and every line up to it is pinned by its hash. Rotation (five older files) and retention
(`audit_retention_days`) remove the oldest lines, so after either the oldest line follows one that is
gone; `verify` says so. To give an auditor a period of the log:

```bash
sudo asble server logs export /tmp/december.jsonl --since 2026-12-01 --until 2026-12-31
```

`--until` with a date includes that day. The file is written readable by its owner only, never over
an existing file, line for line as in the log, so `asble server logs verify /tmp/december.jsonl`
checks it too. It holds what the log holds (event kinds, times, key names and ids, client addresses,
model names), never a key, a prompt or an answer. On the server, root's `asble` commands run as the
server's own account, so write the file to a folder that account can write, such as `/tmp`.

Stopping or restarting the service ends the answers being written with an error that says so
(`server_stopping`), rather than a cut connection, and refuses requests that wait for the model; the
process then exits within the 40 seconds systemd allows. Clients send the question again once the
server is back ([API_GUIDE.md](API_GUIDE.md#when-the-server-stops)).

The service starts again by itself after a crash or a reboot. `asble server status` shows whether the
server answers, the selected profile, the installed models, how many keys are active, whether external
routing is on, and this month's usage.

## API keys

Give every device its own key, so one can be revoked without the others:

```bash
sudo asble server keys create laptop
```

```bash
sudo asble server keys list
```

```bash
sudo asble server keys revoke laptop
```

* A key is shown once, when it is created (`--output FILE` writes it to a mode-600 file instead).
  The server stores only its SHA-256.
* `--scope chat` (the default) can chat, list models and read its own usage. `--scope admin` can
  also load models, switch the profile and read the audit log. `--scope metrics` can only read the
  server's metrics, for Prometheus ([API_GUIDE.md](API_GUIDE.md#prometheus)).
* Changes take effect without a restart.

A key for a visitor, or for a device you lend, can end by itself:

```bash
sudo asble server keys create visitor --expires 30d
```

`--expires` takes `12h`, `30d` or `2w` from now, a UTC date (`2027-01-31`, the start of that day) or
a UTC time (`2027-01-31T18:00:00Z`). From then on the server answers that key with 401 and the
message `this API key expired at ...`. `sudo asble security audit` warns a week before a key ends.

To replace a key, for example once a year or when a device was lost, rotate it:

```bash
sudo asble server keys rotate laptop
```

The new key keeps the old one's name, scope, note and end date (`--expires` gives another), and the
old key is refused from the same moment. On the device, run `asble remote add` again with the new
key. An expired key is not rotated: make a new one with `keys create`.

`keys list` shows each key's state and when it was last used, read from the usage ledger. A key
nobody uses can be revoked; one used after you thought it retired may have been copied. Output from a
scratch home (two keys created, the first rotated):

```
name    id        scopes  starts     created               ends                  state                         last used  note
------  --------  ------  ---------  --------------------  --------------------  ----------------------------  ---------  ----
laptop  c17bd964  chat    asb_5o7g…  2026-12-25T08:30:36Z  2027-01-24T08:30:36Z  revoked 2026-12-25T08:30:37Z  no record
owner   9e3e6fa1  admin   asb_UfhB…  2026-12-25T08:30:37Z  -                     active                        no record
laptop  6133b851  chat    asb_ZADR…  2026-12-25T08:30:37Z  2027-01-24T08:30:36Z  active                        no record
```

"no record" means the ledger has no request from that key. A revoked or expired key that is still
sent is named in the audit log (`auth_failed`, with `sent: the revoked key laptop`).

## Connect from another computer

**1. Install the client** (no model, no PyTorch):

* **Windows**: in Command Prompt, run `set ASBLE_MODE=client`, then the Windows one-liner from the
  [README](../README.md).
* **Linux or macOS**: install it into its own Python environment. The client is then
  `~/.asble-client/bin/asble`:

  ```bash
  python3 -m venv ~/.asble-client && ~/.asble-client/bin/pip install "foundation-model[cli] @ git+https://github.com/sulbhaajitkamble-coder/Asble-AI"
  ```

**2. Open an SSH tunnel** (the simplest and safest way: nothing new is exposed on the VPS), and keep it
open while you chat:

```bash
ssh -N -L 8000:127.0.0.1:8000 root@YOUR-SERVER
```

**3. Add the server**, and paste the key when asked (it is stored in a mode-600 file, never in
`remotes.json`):

```bash
asble remote add vps http://127.0.0.1:8000
```

**4. Chat:**

```bash
asble remote chat
```

Answers are labelled **REMOTE**, with where they ran (`vps`) and which model wrote them. `asble remote test`
checks the connection and the key, and `asble remote status` shows the server.

**Or chat in a browser:** with the tunnel open, go to `http://127.0.0.1:8000/chat` on your computer
and paste the key. The page sends each message to your server with the key, keeps the conversation
in the tab, and never asks an external provider ([API_GUIDE.md](API_GUIDE.md#web-chat)).

**5. Optional: change the server from here.** A key with the admin scope can choose the server's
default profile, load or unload a model and read the audit log, without SSH. Create it on the server:

```bash
sudo asble server keys create owner --scope admin
```

Add it on this computer under a second name, so the everyday name keeps the chat key:

```bash
asble remote add vps-admin http://127.0.0.1:8000
```

```bash
asble remote profile use max --server vps-admin
```

`asble remote load asble-max --server vps-admin` loads the model before the first question,
`asble remote unload --server vps-admin` frees its memory, and `asble remote logs --server vps-admin`
shows the audit log (with the same `--kind`, `--since` and `--key` filters as `asble server logs`). `asble remote profile list` works with either key. Keep the admin key on your
own computer only: with it, anyone can change what the server runs.

### Optional: HTTPS through a reverse proxy

To reach the server without a tunnel, a TLS reverse proxy on the same machine can forward one domain
name to `127.0.0.1:8000`. The server keeps listening on 127.0.0.1, and every request still needs a key.
This needs a domain name that points to the server.

**First see what already holds ports 80 and 443**: `sudo asble vps audit` lists the listening ports.

* **A reverse proxy already holds them** (for example Traefik running in Docker): do not install a
  second one, because the two would fight for those ports. Add a route for your name to
  `127.0.0.1:8000` through the existing proxy, as its own documentation describes. Asble does not ship
  a ready-made route for any particular proxy yet (**NOT IMPLEMENTED**); until then, use the SSH tunnel.
* **Nothing holds them**: you can install a TLS proxy. With Caddy, which obtains the certificate
  itself, the `Caddyfile` entry is the minimal one from Caddy's documentation. It was not tested with
  Asble here:

  ```
  asble.example.org {
      reverse_proxy 127.0.0.1:8000
  }
  ```

Then tell the server its public name, and that the proxy, on this machine, gives the client's address:

```bash
sudo asble server config --set 'allowed_hosts=["asble.example.org"]' --set trust_forwarded_for=true
```

```bash
sudo systemctl restart asble-server
```

On the client:

```bash
asble remote add vps https://asble.example.org
```

The server refuses requests whose `Host` is neither loopback nor listed in `allowed_hosts`, so another
site cannot reach it through your browser. Opening port 443 in your firewall is your decision:
Asble's installer never changes the firewall. Do not bind the server itself to a public address.
`allow_public_bind` exists for private networks only, and keys are still required there.

## Choose the profile and models

```bash
sudo asble profile list
```

```bash
sudo asble profile use max
```

```bash
sudo asble pull qwen3-4b
```

The server holds **one model in memory at a time**. Switching unloads the current one first, and a
model that does not fit in free memory is refused rather than loaded. Every download shows its size
and licence and asks first.

If the VPS runs other programs that need the memory, the server can give it back when nobody is
chatting: `sudo asble server config --set idle_unload_minutes=30` unloads the model after 30 minutes
without requests (then `sudo systemctl restart asble-server`). The next question loads it again, so
its answer starts later, by the model's load time. A model that a request is using or waiting for is
never unloaded. The default, 0, keeps the model loaded.

After a restart, `asble server health --wait-ready 300` waits until the model is loaded (the open
`/ready` endpoint answers 200), and exits 1 if it is not loaded within 300 seconds; `asble server
logs` then says why. Liveness is `/health`: with `idle_unload_minutes` set, `/ready` is 503 again
after an idle unload until the next question loads the model, so it is no check for a proxy then.
Details: [PRODUCT_PROFILES.md](PRODUCT_PROFILES.md), [MODEL_ROUTING.md](MODEL_ROUTING.md).

The usage records (one file per month, counts and costs only) and the audit log are kept until you
say otherwise. To keep less, set how long:

```bash
sudo asble server config --set usage_retention_months=12 --set audit_retention_days=90
```

Then `sudo systemctl restart asble-server`. The server deletes older usage months and older audit
events when it starts and every six hours after, and writes a `retention_applied` audit event saying
how many it deleted. `usage_retention_months=12` keeps this month and the 11 before it; the current
month is never deleted, because the spending limit for external providers is counted from it. Keys
not used within the kept months show no last use in `asble server keys list`. Backups made earlier
still hold what was deleted. Without these settings, the audit log takes at most about 30 MB anyway:
the current file and five rotated ones of 5 MB each.

To have the audit events in the system journal as well, for example because the machine sends its
journal to a central log server, turn on `audit_journal`:

```bash
sudo asble server config --set audit_journal=true
```

Then `sudo systemctl restart asble-server`. Each event then also goes to journald, with the same
fields and never a key or prompt text, from the server and from `sudo asble server keys`:

```bash
sudo journalctl -t asble -n 20
```

```bash
sudo journalctl -t asble ASBLE_EVENT=auth_failed --since today
```

A refused key, a blocked address, a refused scope and a failed model load have the priority
`warning`, the rest `notice`. The journal keeps them for as long as its own settings say
(`journald.conf`), not `audit_retention_days`, and everyone who may read the journal (root and the
`systemd-journal` and `adm` groups) can read them, unlike the audit files (0600). The audit file stays
the record: a copy that journald does not take at once is skipped rather than slowing the server.
This has not yet been tried on a machine with journald (the development machine has none); the tests
receive the events on a socket of their own and read them as journald does.

## Update, roll back, remove

| Do | Command |
|---|---|
| see what an update would change, changing nothing | `sudo asble update --check` |
| update the code (models, keys, settings and conversations are kept) | `sudo asble update`: it shows what changes and asks first. Or run the install command again: `curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh \| sudo bash` |
| go back to the code from before the last update | `sudo asble update --rollback`, or the install command with `bash -s -- --rollback` |
| stop and remove the service only (data and user are kept) | the same with `bash -s -- --remove-server` |
| remove the program, service and command (data is kept) | the same with `bash -s -- --uninstall` |
| remove everything, models and keys included | after `--uninstall`: `sudo rm -rf /opt/asble`, and `sudo userdel asble` |

An update that changes the code records the version it replaced, so `--rollback` can go back to it.
Rolling back twice goes forward again. `asble update` and the install command keep the same record,
so either one can roll back the other's update. Updates never touch `/opt/asble/models`, the adapter,
the settings, the API key hashes or the conversations.

`sudo asble update` first downloads the newest version into `/opt/asble/src` and changes nothing
else. It lists the new commits, newest first, with how many files and lines change, and says when the
dependencies change: the installer then installs them from pypi.org. Only after your yes (or with
`--yes`) does it move the code forward and run the new version's installer. The installer checks the
installed model, installs the code, restarts the server if one is installed and asks one test
question (`--skip-test` skips it). If the installer stops, say because pypi.org cannot be reached, the
code stays at the new version: fix the cause and run `sudo asble update --reinstall`, or go back with
`sudo asble update --rollback`. It refuses to update when files in `/opt/asble/src` were changed by
hand, or when the published history no longer contains the installed version. It runs as root, as the
installer does. On a server machine, the `asble` command runs root's other commands as the server's
own user, but not `update`.

Those are updates of Asble. The system's own security updates are a separate matter:
`sudo asble vps audit` says whether the machine installs them by itself (on Ubuntu and Debian,
unattended-upgrades and APT's periodic settings), lists each reason when it does not, and gives
the command that turns them on. It also says when a reboot is pending to finish an update. The
audit only reads: it installs and changes nothing.

The same audit says whether a time service keeps the clock right: server keys expire by it, audit
entries and backups are timed by it, and HTTPS certificates are checked against it. Where systemd
runs it asks `timedatectl`; elsewhere, as in a container, it reads the kernel's own bound on the
clock's error (with `adjtimex`, which sets nothing), which a time service keeps below 16 seconds.
When the clock is not synchronised it says why and what turns synchronisation on, usually
`sudo timedatectl set-ntp true`; in a container the clock is the host's, so the host is the one
to fix.

## Backups

```bash
sudo asble backup create
```

This backs up settings, profiles, router policy, key hashes, usage, audit log and memory, without the
model weights. To back up each night instead, keeping the newest 14:

```bash
sudo asble backup timer --write /etc/systemd/system
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now asble-backup.timer
```

To encrypt them with a passphrase, so that copies can leave the server safely, run
`sudo asble backup new-passphrase /etc/asble/backup-passphrase` first, save the passphrase it shows in
your password manager, and add `--encrypt` to the `timer` command. See
[BACKUPS.md](BACKUPS.md#each-night).

## Problems

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md). The usual ones:

* **The service does not start**: run `journalctl -u asble-server`. Either another program uses port
  8000 (`sudo asble server config --set port=8010`), or there is no API key.
* **401**: wrong or revoked key.
* **429**: too many requests for this key, or "the server is busy" (answers take turns on a CPU, and a
  request that waits more than 5 minutes is refused). Try again shortly. "this address is blocked
  until ..." follows 30 failed keys from one address in 10 minutes; see TROUBLESHOOTING.md.
* **503 "out of memory"**: the model does not fit in free memory. Choose a smaller profile or model.
