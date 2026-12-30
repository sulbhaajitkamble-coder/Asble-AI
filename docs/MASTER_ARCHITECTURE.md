# Asble AI: master architecture

Asble AI is one platform with three product profiles. The **VPS is the permanent AI server**. A
personal computer (Windows, Linux or macOS) is a client: it connects to the server through an SSH
tunnel, or through HTTPS behind a reverse proxy, with an API key. The same `asble` program also still
runs models directly on the computer it is installed on.

```
 Windows PC                                   VPS (2 vCPU, 8 GiB, no GPU)
 ┌─────────────────────────┐   SSH tunnel, or ┌──────────────────────────────────────────────┐
 │ asble remote chat/ask   │   HTTPS through  │ asble-server.service (systemd, 127.0.0.1)    │
 │ asble remote status ... │ ───────────────▶ │  auth (hashed keys) → rate limit → request id│
 │ (labels every answer    │   a reverse proxy│  → router ─┬─▶ model manager (ONE model in   │
 │  local / vps / external)│   (opt-in)       │            │    memory; profiles Light/Pro/Max)│
 └─────────────────────────┘                  │            └─▶ external providers (OFF unless │
                                              │                 the owner turns them on)      │
 Any OpenAI-compatible client                 │  usage ledger · audit log · metrics          │
 (curl, SDKs, a future web app) ────────────▶ │  state: ASBLE_HOME (/opt/asble)              │
                                              └──────────────────────────────────────────────┘
```

## Components

Modules are under `src/foundation_model/`. The engine underneath (`model/`, `generation/`, `interop/`,
`training/`) is described in [ARCHITECTURE.md](ARCHITECTURE.md).

| Component | Module | Role |
|---|---|---|
| Store | `app/store.py` | Where models, the adapter and settings are kept (`ASBLE_HOME`) |
| Catalog | `app/catalog.py` | The reviewed models: pinned revision, files, SHA-256, licence |
| Download and convert | `app/pull.py` | Downloads one catalog model, checks every file, converts it (bf16, int8 or int4) |
| Platform state | `services/paths.py` | Where profiles, router policy, providers, remotes, keys, usage, audit, caches and backups live; private files are 0600 |
| Model registry | `services/registry.py` | One record per installed model: repository, publisher, revision, files with sizes and SHA-256, licence, install time, weight origin, training status |
| Model manager | `services/manager.py` | Loads at most one model at a time, after checking free memory; unloads before loading another |
| Profiles | `services/profiles.py` | LIGHT, PRO and MAX plus profiles the user defines; each reports exactly what runs |
| Router | `services/router.py` | Rule-based choice of where a request runs; every decision carries its reasons |
| Providers | `services/providers.py` | Hugging Face Inference Providers and dedicated OpenAI-compatible endpoints; off by default; budgets and a kill switch |
| Keys, limits, usage, audit | `services/keys.py`, `ratelimit.py`, `usage.py`, `audit.py` | API keys stored as SHA-256 hashes; per-key rate limits; a usage ledger with costs; an audit log without prompt text |
| Server API | `services/api.py` | OpenAI-compatible `/v1/...` plus `/api/v1/server/...` ([API_GUIDE.md](API_GUIDE.md)) |
| Server control | `services/serverctl.py` | Starting the server, its health check, and the systemd unit |
| Remote client | `services/remote.py` | Talks to a server: health, models, profiles, streamed chat, usage; retries dropped connections |
| Conversations | `services/sessions.py` | Saved remote conversations, kept on the client |
| Model hub | `services/hub.py` | Hugging Face search, lists, model details and provider listings, through the public REST API, cached and paginated |
| Memory | `services/memory.py` | Documents the owner adds, searched with BM25 and cited |
| Monitoring | `services/monitor.py` | CPU, memory, disk and process figures read from the operating system |
| Storage and backups | `services/storage.py` | The storage manifest, weight verification, backups and restore (never weights or, unless asked, credentials) |
| Training status | `services/training_status.py` | Read-only view of the training lock, runs, approvals and results |
| Audits | `services/security.py`, `services/vps.py` | `asble security audit` (this installation) and `asble vps audit` (the machine, read-only) |
| Plugins | `services/plugins.py`, `services/sandbox.py`, `services/plugin_runner.py` | Found in `ASBLE_HOME/plugins`; never loaded until the owner trusts their exact files; each runs in a process of its own, sandboxed with Landlock and seccomp |
| Coding mode | `app/workspace.py`, `app/workspace_tools.py`, `app/project_map.py`, `app/git_view.py`, `app/workspace_commands.py` | One folder that bounds what the chat reads and writes (one file, or several as one change with `/code all`, each diff shown and one yes), the read-only file tools a model may ask for (after a yes), the `/map` overview, the read-only `/git` view, and `/run`; code is never run by itself: the programs started are git, with the repository's own hooks, filters and diff programs switched off, and the commands the owner allowed for the folder in a terminal, each after a yes |
| Chat | `app/chat.py`, `app/session.py`, `app/render.py`, `app/input.py` | The terminal chat: conversation, slash commands, streaming display, input line |
| Command registry | `app/groups.py` | Command groups A–T, grouped help, suggestions, `--json`, shell completion; each group carries its status |

## Where a request runs

The router walks an ordered list of steps and takes the first candidate that passes every check. The
decision lists every step it tried, and why each one was passed over:

1. `selected`: the model or profile the request named;
2. `task`: the profile's model for this kind of question (`code`, `reasoning`), by keyword rules;
3. `profile`: the profile's own model on this server;
4. `fallback`: the profile's other models on this server, in order;
5. `external`: the profile's external models (Hugging Face Inference Providers or a dedicated endpoint),
   **only if** external routing is on, the provider is allowed and has a token, the request consents,
   and the estimated cost fits the per-request limit, the month's budget and the provider's own
   monthly budget when it has one;
6. otherwise, an error that says what is missing.

The order can be configured. External routing is off by default, and the kill switch
(`asble router kill-switch on`, or `ASBLE_EXTERNAL_DISABLED=1`) blocks every external request,
whatever else is set. A model the request named is never replaced by another unless the owner allows
it. Every answer carries `asble.route` (location, provider, model, billable, the reasons), and the
clients print it. See [MODEL_ROUTING.md](MODEL_ROUTING.md).

## Storage (`ASBLE_HOME`, `/opt/asble` on the server)

```
models/<name>/        converted weights + metadata.json (source repo, revision, file hashes, licence, trainer)
adapter/              the Run 2 LoRA adapter
adapters/<name>/      adapters published later, one folder per model (none yet)
settings.json         the default model and the chat's settings
storage.json          the storage manifest (asble storage manifest --write)
profiles.json         user-defined profiles and the selected one
router.json           routing policy (external off, budgets, order)
providers.json        provider settings, with no secrets
remotes.json          servers this computer connects to
credentials/          0700 directory, one 0600 file per secret
server/               server.json (settings), keys.json (key hashes, never the keys), usage/, audit/
cache/hub/            Hugging Face API answers, with an expiry
memory/  sessions/    your documents; saved remote conversations
backups/  plugins/    backup archives; plugins (loaded only when trusted)
plugin-data/          each plugin's own data, the one folder its sandbox can always change
```

The full layout is in [MODEL_STORAGE.md](MODEL_STORAGE.md). An update replaces only the program (`src/`
and `venv/`). It never deletes models, the adapter, keys, settings or history.

## Security boundaries

* The server binds `127.0.0.1`. Remote access goes through an SSH tunnel, or through a TLS reverse
  proxy on the same machine (opt-in). Every endpoint except `/health`, `/ready` and the static chat page (`/chat`, which
  asks for a key and sends it with each request) needs an API key, even on loopback, because a proxy's
  requests arrive from loopback too.
* Keys are random tokens with 256 bits of randomness. Only their SHA-256 is stored, compared in
  constant time. Admin endpoints need the `admin` scope.
* Model output is text: nothing a model writes is executed, in the chat, in coding mode or on the
  server. Training stays locked.
* Prompts are never written to logs. The usage ledger records counts, not content.

See [SECURITY.md](SECURITY.md).
