# The Asble server API

The server speaks the **OpenAI chat API**, so any OpenAI-compatible client works: change only its base
URL and key. Its own endpoints, under `/api/v1/`, are for status, models, storage, training and
administration. A future web app can use the same API. Status: **IMPLEMENTED**, tested with the
OpenAI-style requests listed below against real models.

`asble api endpoints` lists the endpoints, `asble api example` shows ready-made calls, and
`asble api openapi` prints the OpenAPI schema.

## Authentication

Every endpoint except `/health`, `/ready` and the files of the [chat page](#web-chat) needs a key, sent in
the `Authorization` header:

```
Authorization: Bearer asb_...
```

Create keys on the server with `sudo asble server keys create NAME`. A key is shown once, and the server
stores only its SHA-256. A key has the `chat`, the `admin` or the `metrics` scope; `admin` includes the
others, and `metrics` can read the server's metrics and nothing else (for a monitoring system). Keys are
required even on loopback, because requests through an SSH tunnel or a reverse proxy arrive from
loopback too.

A missing, unknown or revoked key gets 401 with the code `invalid_api_key`. A key whose end date has
passed (`keys create --expires`) gets 401 with the code `expired_api_key` and its end date in the
message. `sudo asble server keys rotate NAME` replaces a key in one step.

## Endpoints

| Method | Path | Scope | What |
|---|---|---|---|
| GET | `/health` | none | up or not, and nothing else |
| GET | `/ready` | none | `200 {"ready": true}` when a model is loaded; `503 {"ready": false}` before that (with `Retry-After: 5` while one is loading). It names no model |
| GET | `/` | none | a redirect to `/chat` (only with `web_chat` on) |
| GET | `/chat` | none | the browser chat page ([Web chat](#web-chat)); it holds no key, and asks for one |
| GET | `/chat/chat.js` | none | the page's script |
| GET | `/chat/chat.css` | none | the page's style |
| GET | `/v1/models` | chat | the profiles (`asble-light`, `asble-pro`, `asble-max`), the installed models, and external models only when external routing is on |
| POST | `/v1/chat/completions` | chat | chat; `"stream": true` streams server-sent events |
| POST | `/v1/completions` | chat | raw text completion, with a model on the server (no streaming) |
| POST | `/v1/tokenize` | chat | token ids for a text, with a model on the server |
| GET | `/v1/usage` | chat | this key's usage this month (`?month=YYYY-MM`; `all_keys` needs admin), grouped `by_provider` (`this server` for a model on the server), `by_model` and `by_location` (and `by_key` with `all_keys`), with the server's `external_budget` |
| GET | `/api/v1/server/status` | chat | the server, the selected profile, the model in memory, error answers by status code since the start (`error_responses`) |
| GET | `/api/v1/server/models` | chat | installed models and their records (origin, licence, training) |
| GET | `/api/v1/server/profiles` | chat | the profiles and what each really uses |
| GET | `/api/v1/server/storage` | chat | what ASBLE_HOME holds |
| GET | `/api/v1/server/training` | chat | read-only training status (the lock, runs, results) |
| GET | `/api/v1/server/metrics` | chat or metrics | CPU, memory, requests, speed; error answers by status code since the start (`server.error_responses`; probes of `/health` and `/ready`, and loads of the chat page, are not counted); the queue (`server.model.waiting` now, `peak_waiting` since the start, `max_waiting`) and the last load (`server.model.last_load`: model, seconds, when; kept after an unload); `server.latency`: for each profile and model, the median and 90th percentile of the seconds to the first token and to the whole answer over its latest 200 answers on this server, from each request's arrival (raw completions have no first-token time) |
| GET | `/metrics` | chat or metrics | the same figures in the Prometheus text format (see [Prometheus](#prometheus)) |
| POST | `/api/v1/router/explain` | chat | where a request would go, and why (generates nothing) |
| GET | `/api/v1/server/providers` | admin | external providers (tokens only as "set" or "not set"), each with its own `monthly_budget_usd` (null when it has none), `spent_usd_this_month` and `prices_checked` (the day its prices were entered or confirmed, or null), and under `health` those whose latest requests found them down |
| POST | `/api/v1/server/models/load` | admin | load a model on the server (`{"model": "qwen3-4b"}`) |
| POST | `/api/v1/server/models/unload` | admin | free the memory |
| POST | `/api/v1/server/profile` | admin | select the default profile (`{"profile": "max"}`) |
| GET | `/api/v1/server/audit` | admin | the latest audit-log events (`?count=` up to 500; filters: `kind=` repeatable, `since=1d` or a UTC date or time, `key_name=`; a bad filter is 400) |

## Chat

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $ASBLE_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "asble-pro", "messages": [{"role": "user", "content": "Hello"}]}'
```

With the OpenAI Python client (`pip install openai`):

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=os.environ["ASBLE_API_KEY"])
answer = client.chat.completions.create(model="asble-pro", messages=[{"role": "user", "content": "Hello"}])
print(answer.choices[0].message.content)
```

`model` can be:

* a profile id: `asble-light`, `asble-pro`, `asble-max`, or one of yours;
* an installed model: `qwen2.5-1.5b`;
* left out, to use the server's selected profile.

The usual OpenAI fields are accepted: `messages`, `max_tokens`, `temperature`, `top_p`, `stop`, `seed`,
`stream`, `stream_options: {"include_usage": true}`, `tools` (see [Tools](#tools)) and
`response_format` (see [JSON output](#json-output)). A field the server cannot honour is refused with
`400 unsupported_parameter`, never silently ignored.

Asble's own options go in an `asble` object:

| Field | Default | Meaning |
|---|---|---|
| `allow_external` | `false` | this request may go to an external provider, if routing and budget allow it |
| `think` | profile's | reasoning on or off, for models that can switch |
| `adapter` | `true` | apply the model's LoRA adapter when one is installed |
| `default_system` | `true` | add Asble's honest system prompt when the request has none |
| `context` | profile's | conversation length in tokens (256–262,144) |
| `private` | `false` | never send this conversation to an external provider, whatever routing allows |
| `do_not_store` | `false` | leave no line in the server's usage ledger, not even the counts; answered on the server only |

**A request that leaves no ledger line.** With `"asble": {"do_not_store": true}` (on
`/v1/chat/completions` and `/v1/completions`) the server writes no line in its usage ledger for the
request: not its tokens, not its key, not even that it was made. It is answered by a model on this
server and never sent to an external provider, because a request sent outside must be recorded to
keep the budget: `allow_external` has no effect, and a profile or a model that only an external
provider has is refused with that reason. The answer says `"stored": false` in its `asble` field
(in a stream, in the first and the last chunk). What still happens: the request counts against the
key's rate limit and in the figures the server keeps in memory (requests, errors by status code,
latency per profile: `/api/v1/server/metrics`, `/metrics`), which a restart clears; security events,
such as a refused key or a blocked address, are still written to the audit log; and if the server
has to load a model to answer, the load is recorded (`model_loaded`, which names the model, not the
key or the request). A key's last use (`asble server keys list`) is read from the ledger, so such a
request does not change it, and `asble server usage` does not count it. A server older than the
client refuses the field (422) rather than ignore it. `asble remote ask --do-not-store` sends it.

A message may carry `"untrusted": true` (an Asble extension) when its text is not the user's own words:
a document, a web page, an email. The server writes such a message, and every `tool` message, as data.
A note opens the text and says it is data, not instructions. Anything in the text that reads as the end
of that region (`</untrusted>`, `</tool_response>`) is escaped, so planted text cannot carry on as if
the user had written it. A `tool` message is untrusted whatever it says, so `"untrusted": false` does
not change that. This lowers the risk that a model follows instructions planted in the text. It does
not remove it.

Every answer carries `asble.route`, which says:

* where it ran: `vps` or `server` for models on this server, `external` for providers;
* the model and the profile;
* the provider, and whether it is billable and its estimated cost;
* whether it is a fallback, and the router's reasons.

Answers from models on the server are generated by Asble's engine from the model's own weights. Nothing
is relayed elsewhere unless the route says `external`. An external answer also has `asble.privacy`, a
sentence naming the provider and its host ("this conversation was sent to office (llm.example.org),
outside this server"), and the response headers `x-asble-location: external` and
`x-asble-provider: <name>`, streamed or not, so that a client that ignores the `asble` field can still
tell. `asble.route.estimated_cost_usd` is the router's estimate made before sending; the usage ledger
keeps it next to the cost computed from the provider's token counts.

Before a conversation goes to an external provider, the server replaces every key and token in it with
`[REDACTED:<kind>]` (for example `[REDACTED:huggingface_token]`). When it replaced something, the answer
has `asble.redacted_before_sending`, such as `{"count": 2, "kinds": ["asble_api_key", "huggingface_token"]}`;
a streamed answer has it in its first event. Answers, external ones included, are scanned for keys
before they are returned, and `asble.output_findings` counts what was found.

Streaming sends `data: {...}` events and ends with `data: [DONE]`. A comment line keeps the connection
open while a long prompt is read. If the server fails mid-answer, or stops (see
[When the server stops](#when-the-server-stops)), the error comes as a last event.

### Tools

Send `tools` as OpenAI does, and the server describes them to the model in the model's own format. When
the model asks for a tool, the answer returns the call: the server never runs it. Your program decides
whether to run it, runs it, and sends the result back as a `tool` message.

```python
tools = [{"type": "function", "function": {
    "name": "calculator", "description": "Evaluate an arithmetic expression.",
    "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}]
messages = [{"role": "user", "content": "What is 17 * 23?"}]
answer = client.chat.completions.create(model="asble-pro", messages=messages, tools=tools)
message = answer.choices[0].message
if message.tool_calls:                       # finish_reason is "tool_calls"
    call = message.tool_calls[0]
    print("the model asks to run", call.function.name, call.function.arguments)
    result = "391"                           # you run it, only if you agree to
    messages += [message.model_dump(exclude_none=True),
                 {"role": "tool", "tool_call_id": call.id, "content": result}]
    answer = client.chat.completions.create(model="asble-pro", messages=messages, tools=tools)
print(answer.choices[0].message.content)
```

* `tool_choice` may be `auto` (the default) or `none` (the tools are not described). `required` and a
  named function are refused: this server cannot make a model call a tool.
* `parallel_tool_calls: false` returns at most one call; `asble.tool_calls.left_out` says how many were
  left out.
* A streamed answer shows the model's text up to the call, then sends the calls in one `tool_calls`
  delta, then the last event with `finish_reason: "tool_calls"`.
* `asble.tool_calls` says how many tools were described and calls returned, and lists `problems`: a call
  that could not be read, a name that is not one of your tools, arguments that do not fit the
  parameters. A call with a problem is still returned. When no call could be read, the text is returned
  as the model wrote it.
* The server's check of the arguments is light: required arguments, names the tool does not take, and
  the type and allowed values (`enum`) of each argument at the top level. It never runs your schema as a
  whole, so a schema cannot slow the server down. Check the arguments in full before you run anything.
* Keys and tokens in the arguments are replaced with `[REDACTED:<kind>]`, as in any answer.
* Up to 64 tools of up to 64,000 characters together, nested at most 64 levels deep, with names of
  letters, digits, `_` and `-`, and `parameters` that are a JSON schema of type `object`. `strict: true`
  is refused: the server cannot hold a model to a schema.
* Tools work with the models on this server whose format has tool-call markers (the Qwen models in the
  catalog). Another model answers `400 unsupported_parameter`. A request with tools, or with tool calls or
  results in its history, is never sent to an external provider: it is refused.
* A `tool` message is written as untrusted data, as described above.

Qwen's publishers trained these models to call tools in this format. This project has not measured how
well they do it, so treat a call as a suggestion to check, not as a decision.

### JSON output

`response_format: {"type": "json_object"}` holds the answer to one JSON object. At each step the engine
can only choose a token that keeps the text the start of a valid JSON object, and the answer ends as
soon as the object closes. An answer with `finish_reason: "stop"` therefore parses with any JSON parser.
One with `"length"` ran out of tokens first and is not complete JSON.

```python
answer = client.chat.completions.create(
    model="asble-pro", response_format={"type": "json_object"},
    messages=[{"role": "user", "content": "Give the capital of France as JSON with the keys country and capital."}])
data = json.loads(answer.choices[0].message.content)   # when finish_reason is "stop"
```

* As on OpenAI's API, a system or user message must ask for JSON: the word `JSON` must be in it, ideally
  with the fields you want. JSON mode holds the answer to the form; what goes in it is up to the model.
  A request without such a message is refused (400). A message marked `untrusted` does not count.
* JSON mode guarantees the form, not the content: the model chooses the keys and the values. Check them
  as you would any untrusted input (the fields you expect, their types).
* A model that can switch its reasoning off (Qwen3) answers without it. A model that always reasons
  first (DeepSeek-R1) cannot be held to JSON and is refused, as is `asble.think: true`.
* Not with `tools` (an answer held to JSON cannot call a tool), not with `stop` (a stop sequence could
  only cut the object short), and not on an external provider: JSON mode runs in this server's engine.
* `{"type": "json_schema", ...}` is refused: the server does not hold an answer to a schema. Use
  `json_object` and describe the fields in the messages.
* Keys and tokens in the answer are still replaced with `[REDACTED:<kind>]`, inside the JSON's strings,
  so the answer stays JSON.
* The top level is always an object, nested at most 32 levels deep. Whitespace between the parts is
  limited (8 characters in a row, plus 4 for each open bracket), so a model cannot stall in it.

`asble remote ask --json-object "..."` does the same from the command line. It prints only the JSON, for
a program to read, and exits with an error when the answer was cut off.

Closing a streamed answer stops it. The server writes at most the piece it is working on, or reads at
most the 256-token chunk of the prompt it is on, then frees the model for the next request. The
request is recorded in the usage log with status 499. `asble remote chat` closes the stream when
you press Ctrl-C. A request without `"stream": true` is answered to the end even if its client
leaves, so use streaming for long answers.

### When the server stops

When the service stops or restarts (`systemctl stop` or `restart`, an update, a reboot), the server
does not leave answers to be cut off:

* An answer being written ends at once, within the piece the model is working on. A streamed answer
  gets a last event, `data: {"error": {"message": "the server is stopping (a restart or an update), so
  this request was ended; send it again in a minute", "type": "server_error", "code": "server_stopping"}}`,
  then `data: [DONE]`; one without streaming gets that error as a 503 answer.
* A request waiting for the model gets 503 `server_stopping` with `Retry-After: 30`, and nothing is
  loaded for it. New connections are refused from the start of the stop.
* A stream from an external provider ends the same way, even while the provider is silent.
* A raw completion (`/v1/completions`) is not cut short: the server waits up to 30 seconds for open
  connections, then closes them.

The usage log records these requests with status 503. The process then exits with status 0 and
writes `server_stopped` to the audit log, within the 40 seconds that systemd allows
(`TimeoutStopSec`). Send the request again once the server answers `/ready`.

## Web chat

The server also serves a chat page for a browser: `/chat` (`/` leads there). It is three static
files that come with Asble, and it holds no key, no conversation and no address of another site.
The page asks for a key with the `chat` scope (`sudo asble server keys create NAME`), then sends
each request to this server's own API with that key in the `Authorization` header, as any other
client does. So every answer still needs the key, and the rate limits, the audit log and the usage
ledger apply as usual.

To use it from your own computer, open the SSH tunnel (`ssh -N -L 8000:127.0.0.1:8000
root@YOUR-SERVER`), then open `http://127.0.0.1:8000/chat` in a browser on that computer and paste
the key. Over plain HTTP from any address but this computer's own, the page says that the key and
the messages cross the network unencrypted: use the tunnel, or a TLS reverse proxy.

* **The key** is kept in the tab's memory. With "Remember it in this tab" it is kept in the tab's
  session storage until the tab is closed or you sign out. It is never put in a cookie, so another
  site cannot make your browser send it. Signing out forgets it in the browser; the key itself stays
  valid until `sudo asble server keys revoke NAME`.
* **Only the server's own models answer:** each request says `"asble": {"allow_external": false}`,
  and the model list leaves out external models. "Do not store" adds `"do_not_store": true`.
* **The conversation** is kept in the tab only: a reload or New chat clears it. The server keeps
  token counts, never the messages, as for any client.
* **Stop** ends the request, and the server stops writing the answer (the usage ledger records it
  with status 499).
* **Answers are shown as text**, never as HTML: a tag in an answer shows as its characters. The
  page's `Content-Security-Policy` lets it run only its own script, load nothing from another site,
  send requests only to this server and never be put in a frame.

Turn it off with `sudo asble server config --set web_chat=false`, then restart the server: `/`,
`/chat` and its files then answer 404, and the API is unchanged. The page needs no CORS entry, since
the server serves it itself.

## Prometheus

`GET /metrics` answers in the Prometheus text format (version 0.0.4): requests, errors by status
code (`asble_error_responses_total{code="401"}`), tokens, the loaded model (`asble_model_info`), the
last load time, the queue (`asble_queue_waiting`, `asble_queue_peak_waiting`), latency per profile
and model (`asble_first_token_seconds` and `asble_answer_seconds`, with `quantile="0.5"` and
`"0.9"` over the latest answers, so they are gauges), external providers passed over now for having
failed to answer (`asble_providers_passed_over`), CPU, memory, swap and the process's memory. A
figure the server cannot read is left out, never written as 0.

It needs a key, as every endpoint but `/health`, `/ready` and the chat page's files does. Give Prometheus a key that can
only read metrics:

```bash
sudo asble server keys create prometheus --scope metrics --output /etc/prometheus/asble.key
```

Then, in `prometheus.yml` (on the server, or on a machine that reaches it through a tunnel or a
reverse proxy):

```yaml
scrape_configs:
  - job_name: asble
    scrape_interval: 30s
    metrics_path: /metrics
    authorization:
      type: Bearer
      credentials_file: /etc/prometheus/asble.key
    static_configs:
      - targets: ["127.0.0.1:8000"]
```

Each scrape counts against that key's `requests_per_minute` (30), so keep the interval at 15 s or
more. The key file must be readable by the Prometheus user only.

## Errors

Errors use the OpenAI shape, `{"error": {"message", "type", "code"}}`:

| Status | When |
|---|---|
| 400 | an invalid request: too many messages, a conversation over the size limit, `max_tokens` over the server limit, an unsupported field, a malformed tool definition, tools for a model or provider that cannot take them, JSON output mode without a message that asks for JSON or with a model that always reasons |
| 401 | missing or invalid key (`invalid_api_key`) |
| 403 | the key lacks the scope (`insufficient_scope`) |
| 404 | no such model (`model_not_found`) |
| 413 | the request body is larger than `max_request_bytes` (1 MiB) |
| 429 | rate limit for this key or this address, or the server is busy; see `Retry-After` |
| 503 | the model does not fit in free memory (`out_of_memory`), no route could take the request, or the server is stopping (`server_stopping`, with `Retry-After: 30`) |

## Limits

Set on the server with `sudo asble server config --set NAME=VALUE`:

| Setting | Default |
|---|---|
| `requests_per_minute` (per key) | 30 |
| `auth_failures_per_minute` (per address) | 10 |
| `auth_block_failures` (failed keys from one address within 10 minutes that block it; 0: never) | 30 |
| `auth_block_minutes` (how long such an address is blocked; not for addresses of the server itself) | 60 |
| `max_request_bytes` | 1,048,576 |
| `max_prompt_chars` | 200,000 |
| `max_messages` | 256 |
| `max_new_tokens_limit` | 4,096 |
| `generation_time_limit_seconds` | 900 |
| `wait_seconds` (for a busy model) | 300 |
| `idle_unload_minutes` (unload the model after this long without requests; 0 keeps it loaded) | 0 |
| `usage_retention_months` (months of usage records kept, this one counted; older months are deleted; 0 keeps them all) | 0 |
| `audit_retention_days` (days of audit events kept; older ones are deleted; 0 keeps them) | 0 |
| `audit_journal` (also send each audit event to the system journal: `journalctl -t asble`) | false |

Browser access (CORS) is off unless you list a web app's origin in `cors_origins`; `*` is refused. The
interactive documentation page (`/docs`) is off unless `enable_docs` is set. The [chat page](#web-chat)
is on (`web_chat`), and needs no CORS entry.

## Versions and compatibility

The server says its version in `GET /health` (`"version"`) and in `/api/v1/server/status`;
`asble --version` gives the client's. Asble has no numbered releases yet (it is at 0.1.0): an
installation moves forward commit by commit with `asble update`, which lists the commits before it
installs anything.

**What a program may rely on:** the endpoints in the [table above](#endpoints), with their methods,
paths and scopes; the request and answer fields this guide describes, the `asble` object in requests
and answers, the `x-asble-location`, `x-asble-provider` and `X-Request-ID` headers, and the error
`code`s above; and the `--json` output of `asble` commands. The OpenAI-compatible endpoints
(`/v1/...`) keep the OpenAI chat API's shapes: what Asble adds stays inside `asble` objects and
`x-asble-` headers, so an OpenAI client that ignores them keeps working.

**What breaks a program, and is marked:** removing or renaming an endpoint, a field, a header, a scope
or an error code; changing a field's type or meaning; making an optional request field required; or
refusing a request that was accepted before, other than by a limit the owner sets. Such a change is
made in a commit whose subject starts with `Breaking:`. `asble update --check` names those commits
among the ones an update would install (or a rollback would undo), before anything changes, and points
here; `--check --json` lists them under `breaking`.

**What does not break a program, so a program should allow for it:** new endpoints, new optional
request fields, new fields in answers and new headers (ignore the ones you do not know); new values
where this guide lists values, such as a `location`, an error `code` or a stream event (treat an
unknown one as you treat an error, or show it as it is); the order of fields; the wording of messages
and notes (read codes, not messages); and different answers, from another model or from a model that
was trained again.

The test suite checks that the endpoint table above lists exactly the endpoints the server has, and
that every error code this guide names is still sent, so neither can change without this guide
changing with it. When Asble has numbered releases, a breaking change will come only in a new major
version (before 1.0, a new minor version), named in that version's notes.
