# Security

This page lists the protections in the code and what they do not cover. Each protection named
here has tests, unless the page says otherwise. Heuristic filters are labelled as heuristics.

## 1. Nothing expensive or external happens on its own

* **Training of any kind** (tokenizer, pre-training, SFT, preference, RL) is locked behind five
  environment flags, all false, and an approval gate with nine conditions. Tests can never
  train, because the gate refuses under pytest. See [TRAINING_GUIDE.md](TRAINING_GUIDE.md).
  `training_runs_started()` is asserted to be 0 by the test suite.
* **No network access by the code.** Nothing downloads models, tokenizers or data. Checkpoint
  and tokenizer loaders accept local paths only, and refuse URLs and hub identifiers
  (`https://`, `s3://`, `hf:` and the like). The single dataset downloader is locked
  (`DATASET_DOWNLOAD_ENABLED`, licence acknowledgement, expected SHA-256, HTTPS, host
  allowlist, size limit) and no command calls it. There is no web scraping and no call to any
  external AI API.
* **The test suite blocks sockets.** A fixture refuses any non-loopback connection, so a test
  that tried to reach the network would fail. A second fixture makes every optimiser
  `step()` raise, so no test can update weights; backpropagation tests compute gradients only.
* **Imports have no side effects.** A test imports every module in a fresh interpreter and
  checks that no training run starts and no file or thread is created; the configuration and
  approval-gate modules do not even import PyTorch. The largest profiles are never allocated
  automatically; anything above 2B parameters needs `allow_large_allocation=True`.

## 2. Checkpoints (`runtime/model_loader.py`)

* Weights are read with `torch.load(weights_only=True)` (or safetensors), so pickled code never
  runs. Training checkpoints load optimiser and RNG state the same way.
* The SHA-256 of the weights must match the metadata, and the configuration file must match the
  recorded configuration hash.
* The weights file must lie inside the checkpoint directory (no `..` or absolute-path tricks).
* The weights status comes from the metadata. A checkpoint can be saved as `trained` only
  together with a training record, and a `trained` label without one is read as `unknown`
  (shown with an "UNVERIFIED WEIGHTS" warning), so editing one field cannot make random weights
  look trained. The metadata is not signed: this catches mistakes and casual edits, not a
  determined forger.

## 3. Tools (`tools/`)

* **Default deny.** A `ToolPolicy` runs only tools on its explicit allowlist, and a denylist
  overrides it.
* **Sensitive tools** (side effects or external access) also need an approver callback that
  says yes to that specific call. Without an approver they are refused.
* **Arguments** are validated against each tool's JSON schema (Draft 2020-12), and the tool
  name must match a strict pattern.
* **Limits:** at most 8 calls per turn by default, a timeout per tool, and results truncated
  to 20,000 characters. The timeout stops the caller from waiting, but Python cannot kill a
  thread, so tool handlers must be bounded themselves. The built-in ones are.
* **Built-in tools** are local and read-only: a calculator (an AST whitelist evaluator, never
  `eval`, with limits on expression length, integer size and exponents), `current_time`,
  `text_statistics`, and `search_documents` over a local retriever. There is **no shell, code
  execution, file-write or network tool**, and model-generated commands are never executed.
* Tool results enter the conversation as **untrusted** messages.
* Tool calling is not exposed through the HTTP API (see [INFERENCE.md](INFERENCE.md)).

## 4. Prompt injection

* **Special tokens cannot be forged from text.** Encoding never produces special-token IDs
  unless the caller explicitly allows them, and the chat template inserts role and control
  tokens by ID. A user or document that contains `<|assistant|>` produces ordinary bytes.
* **Untrusted content is marked.** Tool results and retrieved passages are wrapped in
  `<|untrusted|> … <|/untrusted|>`.
* **This is structure, not a learned defence.** An untrained model has learned nothing about
  these markers. Whether a trained model treats marked content as data depends on its
  training data.
* `safety.detect_prompt_injection` is a set of regular-expression heuristics (override
  phrases, fake system blocks, exfiltration requests). It is a library function that callers
  can use; it is **not applied automatically** anywhere, and it is easy to evade.

## 5. The HTTP API (`serving/`)

* Binds to `127.0.0.1` by default.
* **Authentication** is required whenever the server binds beyond loopback. It refuses to
  start without a key, and `require_auth: false` is refused for non-loopback addresses. On
  loopback, setting an API key also turns authentication on.
* The API key is read from the environment variable named by `api_key_env` (default
  `FM_API_KEY`), never from a config file, and compared in constant time
  (`hmac.compare_digest`). `/health` stays open (it returns only status and the weights label).
* **Host-header check** (against DNS rebinding): a loopback server accepts only `localhost`,
  `127.0.0.1` and `[::1]`, case-insensitively, with any port. Other servers accept the
  `allowed_hosts` list, or any host when the list is empty, because authentication is then
  required. `allowed_hosts: ["*"]` on an unauthenticated loopback server is refused.
* **CORS** is off unless `allowed_origins` is set; a wildcard origin together with
  authentication is refused.
* **Headers:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, `Cache-Control: no-store`; no `Server` header; forwarded-for
  headers are not trusted (`proxy_headers=False`).
* **Limits:** request body (1 MiB, enforced while streaming the body), prompt characters,
  `max_tokens`, prompts and messages per request, concurrent requests (429 beyond the limit),
  a time limit per generation, and a 5-second keep-alive. One generation runs at a time.
* **Input validation** rejects NUL characters, lone surrogates and oversized input.
  Request fields the server does not implement are rejected (400 `unsupported_parameter`)
  rather than silently ignored; see [INFERENCE.md](INFERENCE.md). Unexpected errors return a
  generic `internal server error` without details.
* The interactive docs (`/docs`, `/openapi.json`) are on by default and are not behind the API
  key. They describe the API's shape and hold no secrets. Set `enable_docs: false` to turn them
  off on a shared server.
* **No TLS.** Put a reverse proxy with TLS in front of any server reachable beyond the machine.

These properties are covered by in-process tests. They were also checked once against a live
`fm serve` process (random-weight `debug` model, bound to `127.0.0.1`) with plain HTTP
requests: the listening socket, missing `Server` header, security headers, 401 without a valid
Bearer key, 400 for a foreign Host header, no CORS headers, 413 for a 2 MiB body, rejected
fields, special-token text encoded as bytes, and that the API key never appeared in the
server log.

## 6. Output redaction (`safety/validators.py`)

* Model output is scanned for credential-shaped strings and redacted before it is returned:
  private-key blocks (including a block cut off before its END line), AWS access key IDs,
  GitHub, Slack and `sk-` style tokens, Google API keys, bearer tokens and
  `password: …`-style assignments. Streaming uses the same scan through `StreamingRedactor`:
  it releases text only at word boundaries, and it holds back from where a whitespace-spanning
  secret could begin until that secret is complete. Tests check that streamed output equals
  the whole-text result.
* Optional PII detection (e-mail addresses, Luhn-valid card numbers, phone numbers) is
  available and **off by default** in the server.
* **Limits:** these are regular expressions. They miss secrets in formats they do not know,
  and they can redact harmless text that looks like a key. A whitespace-free run longer than
  512 characters, or a held secret longer than 16,384, is released in parts. Some
  phone-number formats with spaces can be split across releases. Redaction is a last-line
  filter, not a guarantee that the model cannot output sensitive data.

## 7. Secrets and data in the repository

* No credentials are hardcoded. `.env.example` contains placeholders only and is never loaded
  automatically. `.env`, `artifacts/*` (checkpoints, tokenizers, reports), `data/`, `runs/` and
  weight files are git-ignored.
* Tests use synthetic keys (for example `"AKIA" + "Q" * 16`), never real ones.
* Training data must be described by a manifest whose licence review and authorisation are
  recorded by the owner. Personal data is flagged in the manifest for the owner's review; the
  code does not decide whether it may be used.

## Known limitations

* The safety filters are heuristics; nothing here is a learned safety classifier.
* Tool timeouts cannot stop a runaway handler thread, so untrusted tool code must run in a
  separate, sandboxed process (not implemented).
* The server has no per-client rate limiting beyond the concurrency limit, and no TLS of its own.
* No automated security scanner (DAST) has been run against the server, and it has never been
  deployed beyond the one loopback check above.
* No model has been trained, so model behaviour (refusals, following the untrusted markers)
  is untested by definition.
* No security contact has been set up yet; add one before publishing the project.
