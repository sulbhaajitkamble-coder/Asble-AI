# Troubleshooting

Each problem below gives the message Asble prints, what it means, and what to do. Run
`asble security audit` on the server and `asble doctor` on any computer for a quick check of the setup.

## Installing

**`curl: (22) The requested URL returned error: 404` as soon as the install starts.** The installers
download the code from GitHub without signing in, so they work only while the repository is public.
If it is your own repository or fork, make it public on GitHub (Settings, General, Danger Zone,
Change repository visibility). Otherwise check the address in the command for typos.

**`fatal: Not possible to fast-forward, aborting.` while updating.** The repository's history was
rewritten on GitHub, so the copy of the code on this machine cannot be updated in place. Remove the
copy (models, keys and settings are kept elsewhere) and run the install command again:

```bash
sudo rm -rf /opt/asble/src
```

**`asble: command not found` right after installing.**
On Linux, the installer puts the launcher in `/usr/local/bin/asble`: open a new shell, or run it by its
full path. On Windows, the installer adds Asble to your user PATH: open a new terminal window.

**`asble` on Windows says the engine is not installed: "Talk to your Asble server instead: asble remote
chat".** This is a client install (`ASBLE_MODE=client`), which has no local models. Use `asble remote ...`.
For local models too, install with `ASBLE_MODE=full`.

**An update broke something.** Go back to the previous version with `sudo asble update --rollback`, or
with the install command below. Models, settings and keys are not touched:

```bash
curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash -s -- --rollback
```

On Windows, run the installer again with `ASBLE_ACTION=rollback`.

**`asble update` says the installer stopped.** The code was updated but not installed: the
installer's last lines say why (often pypi.org or huggingface.co could not be reached). When that is
fixed, `sudo asble update --reinstall` runs the installer again; `sudo asble update --rollback` goes
back instead.

## The server

**`no API key exists yet, so nobody could use the server: create one first`.** The server refuses to
start without a key. Run `sudo asble server keys create owner --scope admin`, then
`sudo systemctl restart asble-server`.

**`HTTP 401: this API key expired at ...`.** The key was made with an end date (`--expires`), and
it has passed. On the server, make a new key with `sudo asble server keys create NAME`, then give it
to the client with `asble remote add NAME URL`. `HTTP 401: missing or invalid API key` means the key
is unknown or was revoked, perhaps replaced by `keys rotate`: `sudo asble server keys list` shows
each key's state.

**The service does not start.** Its log says why:

```bash
sudo journalctl -u asble-server -n 50 --no-pager
```

`sudo asble server status` shows whether it answers, the selected profile and the installed models.

**`another program already listens on 127.0.0.1:8000`** while installing. Another service on the
machine uses that port, and the installer changed nothing about it. Give Asble another port, run the
same install command again, and use that port in the SSH tunnel too (`-L 8010:127.0.0.1:8010`):

```bash
sudo asble server config --set port=8010
```

**`the server did not answer on 127.0.0.1:8000; the lines above are its log`** while installing. The
service started but did not come up; the log lines printed above that message say why (the same
lines as `sudo journalctl -u asble-server -n 50 --no-pager`).

**`the server's user asble cannot run Asble with /opt/asble/venv/bin/python, which was made from ...`**
while installing. The Python environment was made with a Python that only root can reach, such as one
in `/root` (pyenv, for example), so the service user cannot start it. Make `python3` the system's
(`/usr/bin/python3`; on Debian or Ubuntu `sudo apt-get install -y python3 python3-venv`), delete the
environment and run the install command again: models, keys and settings are kept.

```bash
sudo rm -rf /opt/asble/venv
```

**`host header not allowed (see allowed_hosts in the server settings)`.** You reached the server through
a domain name (a reverse proxy) that it does not know. Add it:

```bash
sudo asble server config --set 'allowed_hosts=["asble.example.org"]'
```

**`503 ... out of memory` or "does not fit in free memory".** The model needs more memory than is free.
Choose a smaller profile (`asble-light`), a smaller precision, or a shorter context. On an 8 GB VPS, MAX
needs int8 or int4 ([PRODUCT_PROFILES.md](PRODUCT_PROFILES.md)).

**`the server stopped the answer: the server is stopping (a restart or an update)`**, or a `503`
answer with the code `server_stopping`. The service was stopped or restarted while the answer was
written or waited for the model: `systemctl restart`, an update, a reboot. Nothing is wrong with
the question. Send it again once the server is back (`asble remote status`); a model is loaded again
first, which takes a while for a large one. `sudo asble server logs --kind server_stopped --since 1h`
shows when the server stopped.

**`429 ... the server is busy`.** Answers take turns on a CPU. A request waits up to `wait_seconds`
(300 by default) and is then refused; so is a request that finds 16 already waiting. Try again, or
keep answers short (`--max-tokens`). The `queue` line of `asble monitor` shows how many wait now and
the most that waited at once.

**Answers are slow.** That is the hardware: on CPUs, a 1.5B model writes a few tokens per second, a
4B model fewer. LIGHT is the fastest profile. `asble bench` measures this computer, and `asble monitor`
shows the server's speed, how long its last model load took, and, for each profile, how long the
latest answers took to their first token and to the end (measured from each request's arrival, so a
wait in the queue counts).

**`asble monitor` shows many errors of one kind.** Its `errors` line counts the server's error answers
by status code since it started (probes of `/health` and `/ready`, and loads of the chat page, are not counted). Many
`401 Unauthorized`: a client sends a wrong, revoked or expired key; `sudo asble server logs --kind
auth_failed --since 1h` shows which address and key name. Many `429 Too Many Requests`: a client
sends more than its per-minute limit, or the queue is full. Many `503 Service Unavailable`: the model
does not fit in free memory (see above), or no model could take the request (the answer says why).

## Connecting from another computer

**`cannot connect to http://127.0.0.1:8000 after 3 tries (ConnectError); is the server running, and the
SSH tunnel open if you use one?`** Check that the tunnel is open: the
`ssh -N -L 8000:127.0.0.1:8000 root@YOUR-SERVER` window must stay open. Then check that the service
runs: `sudo systemctl status asble-server` on the server.

**`HTTP 401: missing or invalid API key`.** The key is wrong or was revoked. Create a new one on the
server, then store it on this computer again:

```bash
asble remote add vps http://127.0.0.1:8000 --key-stdin
```

**`HTTP 429: too many failed attempts from this address; wait a minute`.** Ten failed keys in a minute
block the address for a minute. Fix the key first.

**`HTTP 429: this address is blocked until ... after repeated failed API keys`.** Thirty failed keys
from one address within 10 minutes block it for an hour, good keys included (otherwise a guess could
still learn which keys work). Usually an old client keeps sending a revoked or expired key: find it
with `sudo asble server logs --kind auth_failed --since 1h` on the server, then give it the new key
(`asble remote add NAME URL` on that client). The block ends at the time shown. To end it sooner,
restart the service (`sudo systemctl restart asble-server`): blocks are kept in memory only.

**`HTTP 403: this key does not have the admin scope`.** Loading models and changing the server's
profile need an `admin` key. Chat needs only `chat`.

**`cannot set up HTTPS (...); check that SSL_CERT_FILE and SSL_CERT_DIR, if set, name files this user can
read`.** An `https://` server is checked against the certificate files that these two environment
variables name, and this user cannot read the one named, or it does not exist. Correct the path, or
clear the variable for this command: `unset SSL_CERT_FILE` on Linux and macOS, `set SSL_CERT_FILE=` in
the Windows Command Prompt. An `http://127.0.0.1` address (an SSH tunnel) needs no certificate files.
An external provider can give the same message, for the same reason.

## Models

**`not enough disk space under ...: N GB needed, M GB free`.** `asble pull` checks before downloading.
Free some space, or remove a model you do not use (`asble rm NAME`).

**`download incomplete after N attempts`.** The network dropped. Run the same `asble pull` again: it
resumes where it stopped.

**`SHA-256 ... does not match the pinned ...`.** A downloaded file differs from the one that was
reviewed, so it is not used. Run `asble pull` again. If it happens again, do not work around it: the
file at the source changed.

**`no model called 'NAME' in the catalog`.** Only reviewed models can be installed: `asble models` lists
them. `asble hub inspect ORG/MODEL` says whether a Hugging Face model is supported.

**`the Hub is rate-limiting these requests and asks to wait ...`.** The Hugging Face Hub limits how many
requests one address sends. Asble already waited once, or the Hub asked for more than a minute. Wait
the time it names and try again; answers asked for in the last hour still come from the cache.

**`asble hub search ... --max-size 4GB` shows no models.** The Hub cannot filter by size, so the size is
checked on each page after it arrives, and a page can hold none that fit. Follow the `more` line, or add
`--max-params` (for example `2B`), which the Hub filters by itself.

**A profile answers with another model.** The profile's own model is not installed or does not fit, so
a fallback answered. The answer says so ("fallback, because ..."). Install the model (`asble pull NAME`),
or see `asble profile show NAME`.

**An int8 model stops with `Segmentation fault` while reading a short message.** Versions before this
fix could hand PyTorch's int8 kernel a weight that was not aligned in memory, which crashes on CPUs
with AVX-512 when a call reads exactly 4 tokens at once (a 4-token message after the previous
turn, for example). Update (`sudo asble update` on a server, or
run the installer again). The fixed version reads such weights another way, so the model files
can stay as they are; importing the model again (`asble rm NAME`, then `asble pull NAME`) writes
aligned files, which read short messages a little faster.

### Reading a prompt is slow, and `asble doctor` says the CPU has neither AMX nor AVX-512 BF16

Such a CPU has no native bf16 math, and PyTorch emulates it. Since this version, bf16 models
read prompts there by float32 blocks, which on one such CPU read 2.6 times faster. Nothing needs
to be set: `asble doctor` shows "float32 blocks" on the bf16 math line. If it shows "PyTorch's
own bf16 products" on such a CPU, `FM_BF16_MATH` is set to `native`; unset it. Writing (one token
at a time) is not changed. An int8 copy can write faster than bf16 on these CPUs. Compare the
copies with `asble bench`, then keep the faster one.

### `asble doctor` says a model fits "only with swap"

The model needs more than the memory that is free, but less than the free memory and the free swap
together. It would run, but the system would move parts of it to the disk and back while it writes,
so answers would crawl. The server does not load it (it loads a model only if it needs at most 90%
of the free memory). Close other programs, use a smaller copy (`asble pull NAME --precision int4`),
or use a smaller model. "too big now" means it does not fit even with swap. Where there is no swap
and a model fits only tightly, the doctor says so: if memory runs out then, the system ends a
program instead of slowing down. The server's service has its own memory limit and no swap
(`MemoryMax`, `MemorySwapMax=0`): if it goes over that limit, only the Asble service is stopped,
and systemd starts it again.

### `asble doctor` or `asble storage status` warns that the disk is nearly full

Less than 10% of the disk that holds `ASBLE_HOME` is free. Downloads, updates, backups and logs can
then fail part way. `asble storage status` lists what Asble keeps there. `asble storage clean`
removes what interrupted downloads left (it lists them and asks first), `asble rm NAME` removes a
model you no longer use, and old backups can be removed from the `backups` folder it lists.

### An interrupted `asble pull` left files behind

Running the same `asble pull` again resumes the download and starts the conversion again. To give
the space back instead, `asble storage clean` lists the `.part` files under `downloads/` and the
`.partial` folders under `models/`, and removes them after a yes (`--yes` in scripts). It leaves
anything changed in the last 15 minutes, in case a pull is still writing it, and never touches an
installed model or a finished download.

## External providers

**`external routing is off (the default; asble router external on)`.** Nothing is sent outside your
server until you turn it on. See [INFERENCE_PROVIDERS.md](INFERENCE_PROVIDERS.md): it also needs a
provider, its token, consent for each request, and a monthly budget above 0.

## Other messages

**`(nothing arrived on standard input within 2 s, so it was not read; --stdin waits for it)`.**
`asble run` reads piped text only if it starts within 2 seconds. Add `--stdin` to wait for a slow
command.

**`TRAINING LOCKED: Explicit owner approval is required. No training has been started.`** Training
never starts from the `asble` command. An approved run is prepared and started separately
([TRAINING_GUIDE.md](TRAINING_GUIDE.md)).

**`plugin NAME changed since you trusted it, so it was not loaded`.** Read the plugin's files again, then
`asble plugins trust NAME` ([PLUGINS.md](PLUGINS.md)).

**`... is outside the workspace`** or **`... usually holds secrets`** in coding mode. Coding mode reads
and writes only inside the folder you opened, and never touches files that usually hold secrets
([CLI_GUIDE.md](CLI_GUIDE.md)).

**Boxes or question marks instead of `→ · ✓`.** The console's font lacks them. Use Windows Terminal,
or the local chat's `--plain`.
