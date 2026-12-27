# Model routing

Every request to the Asble server is routed before anything is generated. The router decides which
model answers, and where: on the server, or at an external provider you configured.

**It is a rule-based router, not an AI.** It walks a fixed, ordered list of steps and takes the first
candidate that passes every check. Every decision carries its reasons, including why earlier candidates
were passed over, and clients show them. Status: **IMPLEMENTED**. External candidates are tested only
against stand-in providers, not live paid ones.

## The steps

| Step | Candidate | Used when |
|---|---|---|
| `selected` | the model the request named: a profile id (`asble-max`), a catalog model, `path:`, `hf:` or `endpoint:` | the request named one |
| `task` | the profile's model for this kind of question (`code`, `reasoning`) | the request named no model and a task rule matched |
| `profile` | the profile's own model | always tried |
| `fallback` | the profile's other models, in order | the profile's own model cannot be used |
| `external` | the profile's external models | external routing is on and every external check passes |

The default order is `selected, task, profile, fallback, external`. Change it with
`asble router set 'order=["selected","profile","fallback"]'`.

**A model on the server is eligible** when it is installed and fits in free memory (the manager also
refuses a model that would not fit).

**An external model is eligible only when every one of these holds:**

* the kill switch is off;
* external routing is on;
* the provider is configured, enabled and in `allowed_providers` (when that list is not empty);
* its token is set;
* the request consented (unless you turned `confirm_each_request` off);
* the request is not private;
* its price is known, or `allow_unknown_cost` is on;
* the estimated cost fits `max_cost_per_request_usd` and the month's remaining `monthly_budget_usd`,
  and also what is left of the provider's own monthly budget when it has one
  (`asble providers add NAME --monthly-budget USD`; such a provider needs its prices);
* the provider is not passed over for having just failed to answer: after a request finds it down (no
  answer, or 500, 502, 503, 504 or 529), it is passed over for 30 seconds, twice as long after each
  further failure in a row, at most 10 minutes (see INFERENCE_PROVIDERS.md).

**A private request never goes outside**, whatever the policy and the consent say:
`asble remote chat --private` (or `/private` in the chat) and `asble remote ask --private` send
`"asble": {"private": true}`, and the router then passes over every external model, even one the
request named. The question is answered by a model on the server, or refused with the reason. A
conversation marked private stays private, also when it is resumed (its earlier turns go with every
message); `/new` starts one that is not. A server older than the client refuses the field rather
than ignore it, so privacy fails closed.

**A request that is not to be stored** (`"asble": {"do_not_store": true}`, `asble remote ask
--do-not-store`) is routed as a private one: a request sent outside is recorded in the usage ledger
for the budget, and this one leaves no line there, so every external model is passed over, with that
reason (see API_GUIDE.md).

**A model you named is never replaced by another** unless you set `fallback_from_selected`. When the
profile's own model cannot be used and a fallback answers, the decision says `fallback: true`. The client
then shows why, for example: `fallback, because profile: qwen3-4b is not installed on this server`.

## Task rules (keywords, and they can be wrong)

| Task | Matches |
|---|---|
| `code` | a fenced code block, or a programming word (`def`, `class`, `import`, `traceback`, `regex`, `python`, `sql`, ...) |
| `reasoning` | `prove`, `step by step`, `solve`, `calculate`, `how many`, `probability`, `equation`, `puzzle`, `logic`, ... |
| `chat` | everything else |

The decision names the rule that matched. A task model is used only when the profile has one for that
task and it is installed. PRO sends code questions to Qwen2.5-Coder-1.5B, once you `asble pull coder`.
On a home with no model installed, `asble router explain` prints:

```
→ no model could take it   [nothing was generated or sent]
  · profile pro (ASBLE AI PRO); the request named no model, so the selected profile is used
  · task rule: code (a programming keyword ('python'))
  · task: qwen2.5-coder-1.5b is not installed on this server (asble pull qwen2.5-coder-1.5b)
  · profile: qwen2.5-1.5b is not installed on this server (asble pull qwen2.5-1.5b)
  · fallback: qwen3-0.6b is not installed on this server (asble pull qwen3-0.6b)
```

## See a decision without generating anything

```bash
asble router explain "write a python function that reverses a list"
```

```bash
asble router explain --model asble-max --json "hello"
```

On the server, `POST /api/v1/router/explain` gives the same. Every answer the server writes carries the
decision as `asble.route`:

* where it ran: `vps` (or `server`), or `external`;
* the model, the profile and the step;
* the provider, and whether it is billable and its estimated cost;
* whether it is a fallback;
* the reasons.

## Policy settings

```bash
asble router show
```

```bash
asble router set monthly_budget_usd=5 max_cost_per_request_usd=0.02
```

| Setting | Default | Meaning |
|---|---|---|
| `external_enabled` | `false` | external routing at all (`asble router external on\|off`) |
| `confirm_each_request` | `true` | each request must consent (`--allow-external`, or `"asble": {"allow_external": true}` in the API) |
| `monthly_budget_usd` | `0.0` | the month's limit for billable external requests; 0 allows none |
| `max_cost_per_request_usd` | `0.05` | the most one external request may cost (estimate) |
| `max_tokens_per_request` | `1024` | the longest answer an external request may ask for |
| `allow_unknown_cost` | `false` | allow providers whose price you did not enter |
| `fallback_from_selected` | `false` | let another model answer when the one named is not usable |
| `order` | `selected, task, profile, fallback, external` | the steps, in order |
| `allowed_providers` | `[]` (every configured one) | the providers external routing may use |

The month's external spending is read from the usage ledger before every external request. Costs are
estimates from the prices you entered, not invoices.

## Emergency stop

```bash
asble router kill-switch on
```

This stops everything external at once, whatever the policy says. Setting `ASBLE_EXTERNAL_DISABLED=1`
in the server's environment does the same. `asble router kill-switch off` clears it.

## What is never done

* No conversation is sent to an external provider by default: external routing starts off, every
  request must consent, and the month's budget starts at zero.
* The router never changes the model you named during a conversation without saying so.
* It never loads more than one model at a time, and never one that does not fit.
