# Product profiles: ASBLE AI LIGHT, PRO and MAX

**ASBLE AI** is the whole platform: the server, the clients, the router and the tools. **LIGHT**, **PRO** and
**MAX** are profiles of it. A profile names the model to use and how to use it: precision, adapter,
context, answer length, reasoning, fallbacks, models for particular tasks, and any external models.

A profile is configuration. Naming a model in a profile does not make that model installed, trained or
capable. `asble profile show NAME` reports what the profile really uses, where it runs, and whether it
fits in memory now.

Status: **IMPLEMENTED** (profiles, selection, user profiles, reports, the API's `asble-*` model ids).

## The three built-in profiles

All three run **open models published by the Qwen team (Alibaba Cloud) under Apache-2.0**. Asble
downloads the publisher's weights, checks every file against a pinned SHA-256, and runs them with its
own engine on the CPU. **None of these models was trained by Asble.** The one part this project trained
is PRO's LoRA adapter (Run 2): a small set of extra weights for Qwen2.5-1.5B-Instruct.

| | **LIGHT** | **PRO** (default) | **MAX** |
|---|---|---|---|
| For | fast, short answers in little memory | everyday chat, writing, documents and code | the most capable model an 8 GB server holds |
| Model | Qwen3-0.6B (`qwen3-0.6b`) | Qwen2.5-1.5B-Instruct (`qwen2.5-1.5b`, alias `medium`) + the Run 2 adapter | Qwen3-4B-Instruct-2507 (`qwen3-4b`, alias `big`) |
| Parameters | 0.60 billion | 1.54 billion (+ adapter) | 4.02 billion |
| Weights trained by | Qwen team | Qwen team; adapter by this project (Run 2, [RUN_002_REPORT.md](RUN_002_REPORT.md)) | Qwen team |
| Licence | Apache-2.0 | Apache-2.0 (adapter Apache-2.0) | Apache-2.0 |
| Precision | auto (bf16 when it fits) | bf16 (the adapter was trained and measured on it; int8 and int4 copies can run it too, on approximated weights) | auto: bf16 if it fits, else int8, else int4 |
| Context | 8,192 tokens (model maximum 32,768) | 8,192 (32,768) | 8,192 (32,768) |
| Longest answer | 768 tokens, reasoning off | 1,024 tokens | 2,048 tokens |
| Falls back to | – | qwen3-0.6b | qwen2.5-1.5b |
| Other models | – | code questions go to Qwen2.5-Coder-1.5B when it is installed | external models only if you add them and turn external routing on |
| Download | 1.5 GB | 3.1 GB + 66 MB | 8.1 GB (converted to int8 or int4 on the server if needed) |
| Peak memory, measured here | 1.8 GB (bf16) | about 3.4 GiB in a short conversation | 8.7 GB bf16 · 5.1 GB int8 · 3.4 GB int4 |
| Speed, measured here | writes about 12 tokens/s | 7.2 tokens/s without the adapter, 5.4 with it | writes 4.6 (bf16) · 4.2 (int8) · 6.3 (int4) tokens/s |
| Runs | where the profile is used: on the server for remote clients | same | same |

The measurements come from a 4-vCPU cloud container (Intel Xeon, 16 GB, no GPU), with greedy
decoding: see [MODEL_CHECKS.md](MODEL_CHECKS.md) and [RUN_002_REPORT.md](RUN_002_REPORT.md). A 2-vCPU VPS
is slower, and was not measured. They are speeds and memory, not intelligence. On this project's own
small exact-answer tests (MODEL_CHECKS.md), Qwen3-4B answered more questions correctly than
Qwen3-0.6B. Those tests are no comparison with any commercial assistant, and none is claimed.

**On an 8 GB VPS**: MAX's bf16 weights do not fit. With about 7.0 GiB free, `auto` picks int8; with
about 5.2 GiB free, it picks int4; with less, MAX is not usable and the router falls back to PRO's
model (and says so). These thresholds allow for 8,192 tokens of history; in a short conversation
int4 peaked at 3.4 GB and int8 at 5.1 GB (`asble bench`, 28 December, [MODEL_CHECKS.md](MODEL_CHECKS.md)).
The installer gives the server three quarters of the machine's memory by default.

## Choose a profile

| Where | How |
|---|---|
| the server's default (requests that name no model) | `sudo asble profile use max` on the server |
| one conversation from a client | `asble remote chat --model asble-light`, or type `/model asble-max` in the chat |
| one question | `asble remote ask --model asble-pro "..."` |
| any OpenAI-compatible client | `"model": "asble-max"` in the request ([API_GUIDE.md](API_GUIDE.md)) |
| this computer, without a server | `asble -small`, `asble -medium`, `asble -big` (the local chat uses models directly) |

```bash
asble profile list
```

The list's last column is the speed last measured for each profile's model on this server: the
newest `asble bench --save` result kept in the Asble home, reading and writing tokens per second, with
the precision, threads, machine and date it was measured with (a profile that fixes a precision only
takes a result at that precision). `-` means none was measured yet; on the server,
`sudo asble bench --save max` measures one. `--json` carries the same figures under `measured`.

```bash
asble profile show max
```

`profile show` prints the actual model, publisher, weight origin and training status. It also prints
the runtime, parameters, precision and quantization, context limit, licence, memory needed, whether it
fits now, the fallbacks, and the next step (for example `asble pull qwen3-4b`).

The profile is read on every request, so `profile use` takes effect on a running server without a
restart. When a profile's own model cannot be used and a fallback answers instead, the answer says so,
and why: for example "fallback, because profile: qwen3-4b is not installed on this server". A model you
named yourself is never silently replaced.

## Your own profiles

```bash
asble profile create notes --model qwen3-0.6b --title "Notes" --max-new-tokens 400 --think off
```

```bash
asble profile configure pro --context 4096 --fallbacks qwen3-0.6b
```

```bash
asble profile delete notes
```

`profile configure` options: `--model`, `--title`, `--description`, `--precision auto|bf16|int8|int4`,
`--adapter on|off`, `--context`, `--max-new-tokens`, `--think on|off|auto`, `--fallbacks`, `--external`,
`--task code=MODEL`. Changing a built-in profile stores only your changes; `profile delete pro` undoes
them.

Model references a profile can use:

| Reference | Meaning | Where it runs |
|---|---|---|
| `qwen2.5-1.5b`, `medium` | a catalog model ([MODEL_STORAGE.md](MODEL_STORAGE.md)) | Asble's engine, on the server |
| `path:/abs/dir` | a converted checkpoint directory | Asble's engine, on the server |
| `hf:ORG/MODEL` or `hf:ORG/MODEL:PROVIDER` | a Hugging Face Inference Providers model | **external**, and billable ([INFERENCE_PROVIDERS.md](INFERENCE_PROVIDERS.md)) |
| `endpoint:NAME` or `endpoint:NAME/MODEL` | a dedicated OpenAI-compatible endpoint | **external** |

External references are used only when external routing is on. Each answer from one is labelled
`external`, with the provider and whether it was billable. See [MODEL_ROUTING.md](MODEL_ROUTING.md).
