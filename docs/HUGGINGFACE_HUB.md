# Finding models on the Hugging Face Hub

`asble hub` searches the Hugging Face Hub through its public REST API (`https://huggingface.co/api`),
one page at a time. It is a way to **look**: it reports what the Hub says, with the link to each model's
page. It installs nothing. Status: **IMPLEMENTED** (tested against a stand-in Hub, and read-only against
the live one).

## Commands

| Command | What it shows |
|---|---|
| `asble hub search coding` | models matching a word: `coding`, `reasoning`, `chat`, `multilingual`, or a name such as `qwen3` |
| `asble hub trending` / `popular` / `recent` | the Hub's lists, sorted by trend, downloads or last update (`--sort likes` too) |
| `asble hub inspect Qwen/Qwen3-4B-Instruct-2507` | one model's card data and files, its licence, and whether Asble can run it |
| `asble hub providers ORG/MODEL` | the Inference Providers the Hub lists for a model (not prices) |
| `asble hub collections [WORD]` | curated collections |
| `asble hub favorites --add ORG/MODEL --note "try on the VPS"` | your marked models, kept on this computer (`--remove` too) |

Every list command takes:

* `--limit N`: 1–100 models on the page;
* `--cursor C`: the next page. Each page ends with its `more` cursor, which is the Hub's own
  pagination, so thousands of records are never fetched at once;
* `--refresh`: ask the Hub again instead of the cache;
* `--json`: machine-readable output.

Answers are cached in `ASBLE_HOME/cache/hub/` for one hour.

## What is never assumed

**That a model can be loaded.** Only the models in Asble's reviewed catalog can be installed:
`asble models` lists them. For a catalog model, someone has reviewed the licence, the files, their
sizes and SHA-256 hashes, and the chat template. `asble hub inspect` says which of three cases a model
is in:

| Status | Meaning |
|---|---|
| `installable` | in the reviewed catalog: `asble pull NAME` downloads, verifies and converts it |
| `architecture supported, not reviewed` | Asble's engine reads the architecture (Qwen2, Qwen3, Llama), but this model has not been reviewed, so `asble pull` will not install it |
| `not supported` | Asble has no importer for this architecture, or the Hub lists none |

**That a provider is free or available.** `hub providers` lists what the Hub shows. Requests through
providers are billed to the token's account, and Asble sends nothing to a provider unless you set one
up and turn external routing on ([INFERENCE_PROVIDERS.md](INFERENCE_PROVIDERS.md)).

**That what the Hub says is true.** Download counts, likes, tags and card text are the Hub's data, shown
as such, with the original URL. They are not Asble's evaluation of the model.

## Tokens

`asble hub` sends **no token**. It sees public models only. A gated or private model answers that a login
is needed; Asble does not send your Hugging Face token to the Hub API for browsing.
