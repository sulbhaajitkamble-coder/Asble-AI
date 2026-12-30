# External inference providers

Asble answers with models on your own server. Optionally, a profile may also name **external** models:
models run by someone else, which are sent your conversation and usually bill for it. This page is
about those.

Status: **PARTIALLY IMPLEMENTED**. Configuration, tokens, routing checks, cost limits, labelling and
the kill switch are implemented and tested against stand-in providers. Requests to live, paid
providers have **not** been tested (that would spend money, which was not authorised).

## Off by default

Nothing is sent outside your server unless **all** of these hold:

1. you added the provider and its token;
2. you turned external routing on (`asble router external on`);
3. the request consented: `--allow-external` on the client, or `"asble": {"allow_external": true}` in
   the API (unless you turned `confirm_each_request` off);
4. the price is known and fits the per-request limit and the month's budget. **The budget starts at
   0**, so even with routing on, nothing billable is sent until you set one;
5. the conversation is not private (`asble remote chat --private`, or `/private` in the chat): a
   private one is never sent outside, even with routing on and `confirm_each_request` off.

The kill switch (`asble router kill-switch on`) stops all of it at once. The full set of checks:
[MODEL_ROUTING.md](MODEL_ROUTING.md).

## Kinds of provider

| Kind | What it is | Models are named |
|---|---|---|
| `hf` | Hugging Face Inference Providers, through Hugging Face's router (`https://router.huggingface.co/v1`, OpenAI-compatible). Built in, with no token and no price set. | `hf:ORG/MODEL`, or `hf:ORG/MODEL:PROVIDER` to pick one of the providers the Hub lists |
| `openai-compatible` | any server with `/v1/chat/completions`: a Hugging Face Inference Endpoint, a vLLM or llama.cpp server, another Asble server, or a hosted API | `endpoint:NAME` (its default model) or `endpoint:NAME/MODEL` |

A model being listed for a provider on the Hub (`asble hub providers ORG/MODEL`) says nothing about
its price or availability. Requests through `hf` are billed to the token's Hugging Face account,
whether or not Hugging Face currently offers free credits. Asble never assumes a provider is free.

## Set one up

Add a dedicated endpoint, with your own prices in US dollars per million tokens:

```bash
asble providers add myendpoint --url https://my-endpoint.example/v1 --model my-model --price-in 0.20 --price-out 0.60
```

Prices change, and Asble cannot read them from a provider, so each provider's prices carry the day
you entered or confirmed them: giving `--price-in` or `--price-out` records today (in UTC), and
`--prices-checked 2026-12-20` records the day you read them on the provider's page.
`asble providers list` shows the day, and names the providers whose prices were checked more than
90 days ago or on a day not recorded (prices entered before 27 December 2026 have none). Budgets are
checked against these prices, and the router's reason for each external model says how current
they are. When the prices have not changed, confirm them:

```bash
asble providers add myendpoint --prices-checked today
```

For your own endpoint that does not bill, use `--free` instead of prices:

```bash
asble providers add homebox --url https://llm.home.example/v1 --model qwen --free
```

Record where the provider says what it does with what it is sent: a link to its policy and, if you
like, one line of what it says. Both are shown before external routing is turned on, and the link
is listed by `asble providers list`:

```bash
asble providers add myendpoint --privacy-url https://my-endpoint.example/privacy --data-use "keeps prompts 30 days for abuse checks; no training"
```

The built-in `hf` provider comes with Hugging Face's own statement for its router
(<https://huggingface.co/docs/inference-providers/security>, read on 2026-12-26): it stores no
request or answer it routes and uses no user data for training, keeps debugging logs for up to 30
days, and the partner provider that serves the model has its own policy. These are the providers'
statements: Asble can show them but not check them. Private conversations are never routed outside
the server, whatever a policy says.

Store a token. It is typed and not shown; or pipe it with `--stdin`:

```bash
asble providers token myendpoint
```

For Hugging Face, set `HF_TOKEN` in the server's environment, or store it with:

```bash
asble providers token hf
```

Then name the external model in a profile, and turn routing on. `asble router external on` first
lists each enabled provider with its host, whether it bills, its policy link (or that none is
recorded) and the note, and then turns routing on:

```bash
asble profile configure max --external endpoint:myendpoint
```

```bash
asble router external on
```

```bash
asble router set monthly_budget_usd=5
```

To check without generating anything:

```bash
asble providers list
```

```bash
asble providers models myendpoint
```

```bash
asble router explain --allow-external --model asble-max "hello"
```

`asble providers models NAME` asks the provider's `GET /models` (no generation, no cost at most
providers). `asble providers check NAME` asks the same list once and says whether the provider
answered, how fast, and if not, why; it exits with 1 when the provider cannot be used. A dedicated
endpoint that scales to zero may start, and bill, when it is asked. `asble providers remove NAME`
removes a provider and its stored token.

## When a provider refuses for a moment

A provider that answers 429 (too many requests) or 500, 502, 503, 504 or 529 (a passing failure) is
sent the same request once more, after the time it asks for in its `Retry-After` header (2 seconds
when it names none). Just before that second request, the server applies the rules above again, with
the month's budget as it stands then: the request is not sent again if routing was turned off, the
kill switch was turned on, the provider was disabled, or other requests spent the budget meanwhile.
It is never sent a third time, and not a second time when:

* the provider asks for more than 20 seconds (someone is waiting for the answer): the error says how
  long it asked for;
* a 429 says that the account's quota is used up (`insufficient_quota`);
* part of a streamed answer has already arrived;
* the client goes away, or the server stops, during the wait.

Each such decision writes an `external_retry` audit entry: the status, the wait, whether the request
was sent again and, if not, why. A request sent again counts as one more in the server's
`external_requests` counter (`/metrics`). The usage ledger records the request once, with the answer
that ended it, and a refusal costs nothing there. A provider may still bill a request it refused;
Asble cannot see that.

## When a provider does not answer

A request that gets no answer from a provider (no connection, a timeout, a connection that broke) or
an answer of 500, 502, 503, 504 or 529 (after the one retry above) marks the provider down. The router
then passes it over for 30 seconds, twice as long after each further failure in a row (60, 120, 240,
480 seconds), and at most 10 minutes. Requests meanwhile go to the profile's next candidate, or are
refused at once with the reason instead of waiting for the provider's timeout, for example:

```
external: provider office is passed over for 30 s: the last request found it down (no answer from llm.example.org (ConnectTimeout))
```

When the pause is over the provider is tried again. Any answer, a refusal such as 401 or 429
included, shows that it is reachable and ends the failures. A request that was already on its way
when a pause began neither counts nor lengthens it. The server learns all of this from its own
requests: nothing extra is sent to providers to find it out.

The marks are kept in the server's memory, so restarting the service clears them. Each keeps only a
reason that Asble writes itself (the host and the kind of failure), never text from the provider or
the conversation. The start of a pause writes a `provider_down` audit entry (provider, reason, pause,
failures in a row), and the first answer after failures a `provider_answers_again` entry. `asble
monitor` shows providers passed over now, `/api/v1/server/providers` lists them under `health`, and
`/metrics` has `asble_providers_passed_over`.

## Tokens

* A token comes from the environment variable you named (`--token-env`, `HF_TOKEN` for `hf`), or else
  from a 0600 file in `ASBLE_HOME/credentials/`. It is never written to `providers.json`.
* It is sent only to that provider's own host, over HTTPS (`--url` must be `https://`).
* It is never printed, logged or put in the audit log. `providers list` shows only "set" or "not set".
* Backups leave credentials out unless you pass `--include-credentials`.

## Every external answer is labelled

The answer's `asble.route` says `location: external`, with the provider, the model, whether it is
billable, and its estimated cost, and `asble.privacy` says it in words: "this conversation was sent
to myendpoint (llm.example.org), outside this server". Every external answer, streamed or not, also
carries the headers `x-asble-location: external` and `x-asble-provider: myendpoint`, for programs
that do not read the `asble` field. `asble remote chat` and `asble remote ask` print that sentence
under the route line, and the footer says `RUNTIME external: myendpoint`; with `--json-object` it
goes to stderr, so that the output stays the JSON alone. The usage ledger records it; see
`asble remote usage`, or `asble server usage` on the server. An external answer is never presented
as one from your server.

## A budget for each provider

The router's `monthly_budget_usd` limits what all providers together may cost in a month. A
provider can also have a limit of its own, inside that one:

```bash
asble providers add myendpoint --monthly-budget 2
```

A request that would take `myendpoint` past $2 this month (what the usage ledger recorded for it
since the month began, in UTC, plus this request's estimate) is not sent there: the profile's next
candidate takes it, or it is refused with the reason. Both limits apply, so the lower one decides. A
provider with a budget of its own needs its prices (`--price-in`, `--price-out`), even when
`allow_unknown_cost` is on, because its cost could not be checked otherwise. A request sent once
more after a refusal is checked again. `asble providers list` and `asble router show` show each
provider's own budget and what was spent there this month; `--no-monthly-budget` removes it, and
the router's budget then applies alone. As with the monthly budget, the amounts are the estimates
made from your prices, not the provider's bill, and each check counts what was recorded before the
request: requests running at the same moment do not count against each other.

## Where the money goes

```bash
sudo asble server usage
```

shows this month's requests, tokens and estimated costs, first by provider (what a model on your
server answered is listed as `this server`, at no cost), then by model, key and location, with what
was spent of the month's budget and what is left. `--month YYYY-MM` shows an earlier month, without
the budget; `--json` gives the same report as data. From a client, `asble remote usage` shows the
report for your own key (the server's budget included). The costs are the estimates made from the
prices you configured with `asble providers add`, not a provider's bill.

Each external request also records the estimate the router made before sending it (from the
prompt's length and the most the answer may write, a deliberately high guess), which is the figure
the per-request limit and the monthly budget are checked against. The report shows the month's
estimates next to the costs computed afterwards from the provider's own token counts ("estimated
before sending", and an `estimated` column), so that you can see how far the guess is from what was
charged. Requests recorded before 26 December 2026 have no estimate.

To see how use is spread over the days:

```bash
sudo asble server usage --days 30
```

prints, for each key, the tokens it read and wrote on each of the last 30 days (UTC, oldest first),
one mark per day, every key on the same scale as the busiest day, with an `all keys` row; a dot is a
day without tokens. `--days` takes 1 to 366, and `--json` gives the numbers per day and key.
