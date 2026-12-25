# The Asble server API

The server speaks the **OpenAI chat API**, so any OpenAI-compatible client works: change only its base
URL and key. Its own endpoints, under `/api/v1/`, are for status, models, storage, training and
administration. A future web app can use the same API. Status: **IMPLEMENTED**, tested with the
OpenAI-style requests listed below against real models.

`asble api endpoints` lists the endpoints, `asble api example` shows ready-made calls, and
`asble api openapi` prints the OpenAPI schema.

## Authentication

Every endpoint except `/health` and `/ready` needs a key, sent in the `Authorization` header:

```
Authorization: Bearer asb_...
```

Create keys on the server with `sudo asble server keys create NAME`. A key is shown once, and the server
stores only its SHA-256. A key needs the `chat` or the `admin` scope; `admin` includes `chat`. Keys are
required even on loopback, because requests through an SSH tunnel or a reverse proxy arrive from
loopback too.

## Endpoints

| Method | Path | Scope | What |
|---|---|---|---|
| GET | `/health` | none | up or not, and nothing else |
| GET | `/ready` | none | `200 {"ready": true}` when a model is loaded; `503 {"ready": false}` before that (with `Retry-After: 5` while one is loading). It names no model |
| GET | `/v1/models` | chat | the profiles (`asble-light`, `asble-pro`, `asble-max`), the installed models, and external models only when external routing is on |
| POST | `/v1/chat/completions` | chat | chat; `"stream": true` streams server-sent events |
| POST | `/v1/completions` | chat | raw text completion, with a model on the server (no streaming) |
| POST | `/v1/tokenize` | chat | token ids for a text, with a model on the server |
| GET | `/v1/usage` | chat | this key's usage this month (`?month=YYYY-MM`; `all_keys` needs admin) |
| GET | `/api/v1/server/status` | chat | the server, the selected profile, the model in memory |
| GET | `/api/v1/server/models` | chat | installed models and their records (origin, licence, training) |
| GET | `/api/v1/server/profiles` | chat | the profiles and what each really uses |
| GET | `/api/v1/server/storage` | chat | what ASBLE_HOME holds |
| GET | `/api/v1/server/training` | chat | read-only training status (the lock, runs, results) |
| GET | `/api/v1/server/metrics` | chat | CPU, memory, requests, speed |
| POST | `/api/v1/router/explain` | chat | where a request would go, and why (generates nothing) |
| GET | `/api/v1/server/providers` | admin | external providers (tokens only as "set" or "not set") |
| POST | `/api/v1/server/models/load` | admin | load a model on the server (`{"model": "qwen3-4b"}`) |
| POST | `/api/v1/server/models/unload` | admin | free the memory |
| POST | `/api/v1/server/profile` | admin | select the default profile (`{"profile": "max"}`) |
| GET | `/api/v1/server/audit` | admin | the latest audit-log events |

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
`stream`, `stream_options: {"include_usage": true}`, and `tools` (see [Tools](#tools)). A field the server cannot honour is refused with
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
is relayed elsewhere unless the route says `external`.

Before a conversation goes to an external provider, the server replaces every key and token in it with
`[REDACTED:<kind>]` (for example `[REDACTED:huggingface_token]`). When it replaced something, the answer
has `asble.redacted_before_sending`, such as `{"count": 2, "kinds": ["asble_api_key", "huggingface_token"]}`;
a streamed answer has it in its first event. Answers, external ones included, are scanned for keys
before they are returned, and `asble.output_findings` counts what was found.

Streaming sends `data: {...}` events and ends with `data: [DONE]`. A comment line keeps the connection
open while a long prompt is read. If the server fails mid-answer, the error comes as a last event.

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

Closing a streamed answer stops it. The server writes at most the piece it is working on, or reads at
most the 256-token chunk of the prompt it is on, then frees the model for the next request. The
request is recorded in the usage log with status 499. `asble remote chat` closes the stream when
you press Ctrl-C. A request without `"stream": true` is answered to the end even if its client
leaves, so use streaming for long answers.

## Errors

Errors use the OpenAI shape, `{"error": {"message", "type", "code"}}`:

| Status | When |
|---|---|
| 400 | an invalid request: too many messages, a conversation over the size limit, `max_tokens` over the server limit, an unsupported field, a malformed tool definition, tools for a model or provider that cannot take them |
| 401 | missing or invalid key (`invalid_api_key`) |
| 403 | the key lacks the scope (`insufficient_scope`) |
| 404 | no such model (`model_not_found`) |
| 413 | the request body is larger than `max_request_bytes` (1 MiB) |
| 429 | rate limit for this key or this address, or the server is busy; see `Retry-After` |
| 503 | the model does not fit in free memory (`out_of_memory`), or no route could take the request |

## Limits

Set on the server with `sudo asble server config --set NAME=VALUE`:

| Setting | Default |
|---|---|
| `requests_per_minute` (per key) | 30 |
| `auth_failures_per_minute` (per address) | 10 |
| `max_request_bytes` | 1,048,576 |
| `max_prompt_chars` | 200,000 |
| `max_messages` | 256 |
| `max_new_tokens_limit` | 4,096 |
| `generation_time_limit_seconds` | 900 |
| `wait_seconds` (for a busy model) | 300 |
| `idle_unload_minutes` (unload the model after this long without requests; 0 keeps it loaded) | 0 |

Browser access (CORS) is off unless you list a web app's origin in `cors_origins`; `*` is refused. The
interactive documentation page (`/docs`) is off unless `enable_docs` is set.
