# Asble AI: master architecture

Asble AI is one platform with three product profiles. The **VPS is the permanent AI server**. A
personal computer (Windows, Linux or macOS) is a client: it connects to the server over HTTPS or
an SSH tunnel, with an API key. The same `asble` program also still runs models directly on the
computer it is installed on, as before.

```
 Windows PC                                   VPS (2 vCPU, 8 GiB, no GPU)
 ┌─────────────────────────┐   HTTPS (opt-in, ┌──────────────────────────────────────────────┐
 │ asble remote chat/ask   │   via Traefik) or│ asble-server.service (systemd, 127.0.0.1)    │
 │ asble remote status ... │ ───────────────▶ │  auth (hashed keys) → rate limit → request id│
 │ (labels every answer    │   SSH tunnel     │  → router ─┬─▶ model manager (ONE model in   │
 │  local / VPS / external)│                  │            │    memory; profiles Light/Pro/Max)│
 └─────────────────────────┘                  │            └─▶ external providers (OFF unless │
                                              │                 the owner turns them on)      │
 Any OpenAI-compatible client                 │  usage ledger · audit log · metrics          │
 (curl, SDKs, a future web app) ────────────▶ │  state: ASBLE_HOME (/opt/asble)              │
                                              └──────────────────────────────────────────────┘
```

## Components

| Component | Module | Role |
|---|---|---|
| Store | `app/store.py` | Installed models, the adapter, settings (`ASBLE_HOME`) |
| Catalog | `app/catalog.py` | The reviewed models: pinned revision, files, SHA-256, licence |
| Platform state | `platform/paths.py` | Where profiles, router policy, providers, remotes, keys, usage, audit, caches and backups live; private files are 0600 |
| Model registry | `platform/registry.py` | One record per installed model: repository, publisher, revision, files with sizes and SHA-256, licence, install time, compatibility, weight origin, training status |
| Model manager | `platform/manager.py` | Loads at most one model at a time, after checking free memory; unloads before loading another |
| Profiles | `platform/profiles.py` | Light, Pro and Max plus profiles the user defines; each reports exactly what runs |
| Router | `platform/router.py` | Transparent, rule-based choice of where a request runs; every decision carries its reasons |
| Providers | `platform/providers.py` | OpenAI-compatible clients for Hugging Face Inference Providers and dedicated endpoints; off by default; budgets and a kill switch |
| Keys, limits, usage, audit | `platform/keys.py`, `ratelimit.py`, `usage.py`, `audit.py` | Named API keys stored as SHA-256 hashes; per-key rate limits; a usage ledger with costs; an audit log without prompt text |
| Server API | `platform/api.py` | OpenAI-compatible `/v1/...` plus `/api/v1/server/...` |
| Remote client | `platform/remote.py` | Talks to a server: health, models, profiles, streaming chat, usage; retries on dropped connections |
| Model hub | `platform/hub.py` | Hugging Face search, trending, model details and provider listings, through the official REST API, cached, paginated |
| Monitoring | `platform/monitor.py` | CPU, memory, disk and process figures read from the operating system |
| Backups | `platform/backup.py` | Backs up configuration, keys, usage and history, and restores after checking hashes; weights are optional |
| Plugins | `platform/plugins.py` | Discovered from `ASBLE_HOME/plugins`; never loaded until the owner trusts their exact file hashes |
| Command registry | `app/registry.py` | Command groups A–T, grouped help, fuzzy suggestions, `--json`, shell completion; each command carries its implementation status |

## Where a request runs

The router walks an ordered list of candidates. Each step is a rule, and the decision lists the
rules it applied:

1. the model the user selected for this request;
2. the selected profile's model on this server;
3. another installed model the profile allows (`fallbacks`);
4. a Hugging Face Inference Provider, **only if** external routing is on, a token is set, the
   budget allows the estimated cost, and the request consents;
5. a dedicated OpenAI-compatible endpoint, under the same conditions;
6. otherwise, an error that says what is missing.

The order can be configured. External routing is off by default, and `asble router off` (the
kill switch) blocks every external request, whatever else is set. The router never switches to
another model without saying so: every answer carries `asble.route` (location, provider, model,
billable, the reasons), and the client prints it.

## Storage (`ASBLE_HOME`, `/opt/asble` on the server)

```
models/<name>/        converted weights + metadata.json (source repo, revision, file hashes)
adapter/              the Run 2 LoRA adapter
storage.json          storage manifest (layout version, last check)
profiles.json         user-defined profiles and the selected one
router.json           routing policy (external off, budgets, order)
providers.json        provider settings, with no secrets
remotes.json          servers this computer connects to
credentials/          0700 directory, one 0600 file per secret
server/keys.json      API key hashes (never the keys)
server/usage/         usage ledger, one JSONL file a month
server/audit/         audit log (JSONL, rotated)
cache/hub/            Hugging Face API answers, with an expiry
backups/              backup archives with manifests
plugins/              plugins (loaded only when trusted)
```

An update replaces only the program (`venv/`). It never deletes `models/`, `adapter/`, keys,
settings or history.

## Security boundaries

* The server binds `127.0.0.1`. Remote access goes through an SSH tunnel, or through the
  existing Traefik with TLS (opt-in). Every endpoint except `/health` needs an API key, even on
  loopback, because a proxy's requests arrive from loopback too.
* Keys are random 256-bit tokens. Only their SHA-256 is stored, and they are compared in
  constant time. Admin endpoints need the `admin` scope.
* Model output is text: nothing the model writes is executed. Training stays locked.
* Prompts are never written to logs. The usage ledger records counts, not content.
