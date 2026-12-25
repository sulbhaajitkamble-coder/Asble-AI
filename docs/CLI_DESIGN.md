# The `asble` command: design

Status: design of the multi-model terminal app. Sections marked *(planned)* are not built yet;
`docs/IMPLEMENTATION_STATUS.md` records what is built and what was tested.

## Goals

* One command, `asble`, that people enjoy using: it starts quickly and streams answers as
  formatted text with highlighted code. It is easy to switch models, and it says plainly
  that everything runs on the user's own computer.
* Several open models, in sizes for different machines. The Qwen family comes small,
  medium and big, plus coding and step-by-step "thinking" variants. Models from other
  publishers (DeepSeek, Hugging Face) are included too.
* Honesty. Every model shows who trained it, its licence and its exact source revision. None
  is presented as Asble's own training or as comparable with hosted frontier assistants.
* Safety. The app never runs what a model writes. Nothing is downloaded without the user's
  explicit yes, after it shows the size and licence. Every file is pinned to one reviewed
  revision and checked against its SHA-256.

## Command line

```text
asble                         chat with your default model
asble -small | -medium | -big | -huge | -coder | -think | -r1 | -smol
                              chat with that model (any catalog name works too: asble -qwen3-4b)
asble -m NAME | --model NAME  the same, explicit; NAME may also be a checkpoint directory
asble chat [NAME]             the same
asble run NAME "question"     answer once and exit; stdin is appended (cat app.py | asble run coder "review this")
asble models                  every catalog model: size, memory, licence, installed or not, fits this machine or not
asble pull NAME               download, verify and convert a model (shows size + licence, asks first; --yes)
asble rm NAME                 delete an installed model (asks first)
asble info NAME               publisher, licence, revision, files and hashes, memory, how it is stored
asble default NAME            the model plain `asble` starts with
asble doctor                  this machine: CPU, cores, memory, disk; which models fit
asble bench [NAME]            measure reading and writing speed (tokens per second) on this machine
```

`-NAME` is rewritten to `--model NAME` before argument parsing when NAME is a catalog name
or alias, so `asble -big` means `asble --model big`. It is never read as short options.

## Model catalog

The catalog is a reviewed, pinned list: `src/foundation_model/app/catalog.py`. Each entry
records:

* the name, aliases, publisher and Hugging Face repository;
* the **revision** (a commit hash), and every file it needs with its size and SHA-256. Weight
  files are pinned by their LFS SHA-256. Small files were downloaded, checked against their
  git blob SHA-1 and hashed with SHA-256;
* the licence (SPDX id and link), as stated by the publisher and checked against the licence
  file where the repository has one;
* the architecture, chat format and thinking mode;
* recommended sampling settings and the default precision.

The review for each entry covered the licence, gating, architecture and tokenizer type. It
also covered the safetensors **header** of every weight file: its tensor names, dtypes and
shapes, fetched with HTTP range requests and without the weights. A model that is gated,
non-commercial or not supported by the engine is not in the catalog:

| Left out | Why |
|---|---|
| Qwen2.5-3B-Instruct, Qwen2.5-Coder-3B-Instruct | "Qwen Research" licence (non-commercial) |
| Llama 3.2, Gemma 3 | gated: the user must accept the licence on Hugging Face first |
| Mistral 7B v0.3, TinyLlama | SentencePiece tokenizers, which the tokenizer wrapper does not read yet |
| Phi-4-mini, Granite 3.3, OLMo 2, SmolLM3 | architectures the engine does not run yet (LongRoPE, multipliers, post-norm, NoPE layers) |

### Sizes and aliases

| Alias | Model | Publisher | Licence | Parameters | Download |
|---|---|---|---|---|---|
| `small` | Qwen2.5-0.5B-Instruct | Qwen (Alibaba Cloud) | Apache-2.0 | 0.49 B | 1.0 GB |
| `medium` | Qwen2.5-1.5B-Instruct (the installed default) | Qwen | Apache-2.0 | 1.54 B | 3.1 GB |
| `big` | Qwen3-4B-Instruct-2507 | Qwen | Apache-2.0 | 4.0 B | 8.1 GB |
| `huge` | Qwen2.5-7B-Instruct | Qwen | Apache-2.0 | 7.6 B | 15.2 GB |
| `coder-small` | Qwen2.5-Coder-0.5B-Instruct | Qwen | Apache-2.0 | 0.49 B | 1.0 GB |
| `coder` | Qwen2.5-Coder-1.5B-Instruct | Qwen | Apache-2.0 | 1.54 B | 3.1 GB |
| `coder-big` | Qwen2.5-Coder-7B-Instruct | Qwen | Apache-2.0 | 7.6 B | 15.2 GB |
| `think` | Qwen3-1.7B (thinking on or off) | Qwen | Apache-2.0 | 1.72 B | 4.1 GB |
| `think-big` | Qwen3-4B-Thinking-2507 | Qwen | Apache-2.0 | 4.0 B | 8.1 GB |
| — | Qwen3-0.6B, Qwen3-8B | Qwen | Apache-2.0 | 0.60 B / 8.2 B | 1.5 / 16.4 GB |
| `r1` | DeepSeek-R1-Distill-Qwen-1.5B | DeepSeek | MIT | 1.8 B | 3.6 GB |
| `r1-big` | DeepSeek-R1-Distill-Qwen-7B | DeepSeek | MIT | 7.6 B | 15.2 GB |
| `tiny` | SmolLM2-135M-Instruct | Hugging Face | Apache-2.0 | 0.13 B | 0.27 GB |
| — | SmolLM2-360M-Instruct | Hugging Face | Apache-2.0 | 0.36 B | 0.72 GB |
| `smol` | SmolLM2-1.7B-Instruct | Hugging Face | Apache-2.0 | 1.7 B | 3.4 GB |

Qwen3-0.6B and Qwen3-1.7B store a copy of their embedding as the output layer although their
`config.json` ties the two. Hugging Face Transformers ignores that copy and uses the embedding for
both; the importer does the same and drops the copy, so the converted model is smaller than the
download (the parameter counts above are those of the converted model).

The Qwen2.5 and SmolLM2 chat templates insert a default system prompt when a conversation has
none ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant." and "You are a
helpful AI assistant named SmolLM, trained by Hugging Face"). The catalog records it, so
`asble --no-system` behaves as the publisher's own template does. By default the chat sends its
own system prompt, which says what the model is and who trained it; DeepSeek-R1 gets none,
because its publisher advises against one.

## Making bigger models fit: weight quantization

A 4B model needs about 8 GB in bf16, and a 7B model about 15 GB. That is too much for an
8 GB server. `asble pull` can therefore store a model's linear-layer weights in compressed form:

* **int8**: one signed byte per weight plus one scale per output row. Close to lossless;
  about half the memory of bf16.
* **int4**: 4 bits per weight, with a scale and zero point per group of 64 weights (for each
  group the importer tries a few clipping ranges and keeps the one with the smallest error).
  About a quarter of the memory of bf16; expect some loss of quality.

Embeddings and norms stay in bf16. Generating (a few tokens per call) uses PyTorch's CPU kernels
for quantized weights (`_weight_int8pack_mm`, `_weight_int4pack_mm_for_cpu`), up to 16 tokens per
call for int8 and 48 for int4. Their cost grows with every token, so a longer call (reading a
prompt) dequantizes the weight one block of rows at a time (about 4 million weights, 8 MB) into a
buffer that is reused, and multiplies each block with an ordinary matrix product; no copy of the
whole weight is made, and the values are exactly the dequantized weights. The int4 kernel reads
its own packed copy of each weight, built when the model loads; the blocks are decoded from that
copy too, once loading has checked that the decoding gives back every stored code, and the memory
of the stored copy is given back, so int4 weights are held once (a layer whose packed layout is not
recognised keeps both copies). The int8 kernel's
AVX-512 code crashes the process on memory that is not aligned (its input off a 32-byte boundary,
or, for 4 or more tokens, its weight off a 16-byte one), so the input is copied when needed and a
weight that is not aligned is read block by block instead. Checkpoint files with int8 or int4
weights written by this version start every tensor whose size is a multiple of 64 bytes on a
64-byte boundary (older ones aligned tensors to 8 bytes only). Other files keep the earlier layout
byte for byte, because an adapter recognises the exact weights it was trained on by the file's
SHA-256.

**bf16 on CPUs without native bf16 math.** PyTorch multiplies bf16 natively on a CPU with AMX or
AVX-512 BF16. On an x86 CPU with neither, it emulates those instructions, and a product over many
tokens runs 2 to 4 times slower than in float32. There, a call with 32 or more tokens (reading a
prompt, a training batch) converts one block of weight rows at a time to float32 in a reused
buffer and multiplies in float32 (`architecture/cpu_math.py`). The result is rounded once to
bf16, and the gradient to the input is computed the same way when the weight is frozen (LoRA
training). The quantized layers' blocks are float32 there too. Shorter calls keep PyTorch's bf16
path, which is as fast for them. `asble doctor` shows which path this CPU uses.
`FM_BF16_MATH=native|fp32` overrides the choice.

The precision is chosen at pull
time from the machine's memory (`--precision auto|bf16|int8|int4`): the most exact precision
whose estimated need (weights, an 8,192-token conversation and 700 MiB for the program) fits in
85% of the free memory. Above 60% it is marked "tight", and the download plan warns before asking. The tests check the quantized layers against
dequantized references; the effect on answer quality has not been measured on a real model yet.

## Import pipeline

`asble pull NAME` follows these steps:

1. It shows the publisher, licence, size, the memory needed and the free disk, then asks.
2. It downloads the pinned files with resume. Each file must match its size and SHA-256.
3. It converts the model in a stream, **one tensor at a time**: it renames, concatenates the
   q/k/v and gate/up projections, and quantizes if asked. Each tensor is written straight to its
   place in the output file, so a 15 GB model converts on an 8 GB machine.
4. It writes `<name>.partial/` first and renames it when complete. It records the provenance
   (who trained the weights, the revision, the hashes, the licence) and copies the licence
   file.
5. It deletes the raw download unless `--keep-download` is given.

The converted checkpoint is plain data (safetensors and JSON). Nothing from the publisher's code
is executed.

## Engine work this needs

| Piece | Why |
|---|---|
| Qwen3 importer | QK-norm, explicit `head_dim`, no attention bias |
| Llama-family importer | SmolLM2 (no bias, tied embeddings) |
| Tokenizer: special tokens inside the main vocabulary | SmolLM2 keeps `<|im_start|>` and the others at ids 0..16 |
| Chat formats | Qwen3 thinking on/off, Qwen3 Thinking-2507 (always thinks), DeepSeek-R1 |
| Quantized linear layers | int8 / int4 storage and kernels |
| **Prompt reuse between turns** | in a chat, each message re-sent the whole conversation, so the model re-read all of it every turn. The KV cache of the previous turn is now kept and only the new tokens are read |
| Chunked prompt reading with progress | long pasted files show "reading 1,200 / 3,000 tokens" instead of a frozen screen |

## The terminal interface

Rendering uses `rich` and input uses `prompt_toolkit`. Both are small pure-Python packages,
installed by the installers as the `cli` extra. Without them, or when the output is not a
terminal, `asble` falls back to plain line-by-line text, which scripts and tests use.

* A welcome panel shows the model, publisher, licence, precision and memory, with tips.
* Answers stream as Markdown: headings, lists, tables and syntax-highlighted code. Finished
  lines are printed once; only the last few lines are redrawn while they can still change, so
  long answers do not flicker.
* "Thinking" models show their reasoning dimmed and live, then fold it into one line
  ("thought for 14 s"). `/think show` prints the last reasoning in full.
* A status bar shows the model, the precision, the context used and the speed.
* Input has history (Up/Down), auto-suggestions from it, and tab completion for slash commands,
  model names and file paths. Alt-Enter (or a line ending in `\`) inserts a newline and pasted
  multi-line text stays one message; Ctrl-X Ctrl-E edits the message in `$EDITOR`. Ctrl-C stops
  an answer, keeping what was written; Ctrl-D quits.
* Slash commands:

  | Command | What it does |
  |---|---|
  | `/model NAME` | switch model |
  | `/models` | list models |
  | `/new` | start a new conversation |
  | `/clear` | clear the screen and the conversation |
  | `/system TEXT` | set the system prompt |
  | `/temp X` | set the temperature |
  | `/max N` | set the answer length |
  | `/think on\|off\|show` | thinking on, off, or show the last reasoning |
  | `/file PATH` | attach a text file to the next message |
  | `/save [PATH]` | save the chat as Markdown |
  | `/code [N] PATH` | save a code block from the last answer to a file, asking before overwriting |
  | `/copy [N]` | copy the last answer, or code block N, to the clipboard (OSC 52: only in terminals that allow it) |
  | `/retry` | ask the same question again |
  | `/undo` | remove the last exchange |
  | `/stats` | speed and token counts |
  | `/info` | where the model comes from |
  | `/help` | list commands |
  | `/exit` | quit (`/reset`, `/q` and `/?` also work, as in the first chat) |

* Safety: code in answers is shown and can be saved where the user says. It is **never**
  executed. `/file` reads a regular text file up to a size limit; the text stays on this computer.

## Where things are stored

`ASBLE_HOME` is the first of these that applies:

1. `$ASBLE_HOME`, if set.
2. The installers' folder, if the user can write to it: `$ASBLE_SHARED_HOME` (the installers'
   `asble` launcher sets it to the folder it installed into), else `/opt/asble`, or
   `%LOCALAPPDATA%\Asble` on Windows.
3. `~/.local/share/asble`.

When the store is not the installers' folder, the models in that folder are listed too and can
be used (read-only): on a server, the administrator installs a model once and every user can
chat with it. `asble rm` refuses to delete them. The LoRA adapter in the installers' folder is
applied the same way, and only to the model whose weights' SHA-256 it records.

`medium` carries the adapter this project published (Run 2): the catalog pins the commit of
the `adapter-run-002` branch that holds it and the size and SHA-256 of both files. `asble pull
medium` lists it in the plan and downloads it after the model; an int8 or int4 copy runs it on
its approximated weights (it was measured on bf16). For a model that is already installed, it
offers just the adapter. It goes into `ASBLE_HOME/adapter`, in `adapter.partial` until both files
match, and a different adapter that is already there is never replaced. `asble pull --no-adapter`
skips it, and `asble --no-adapter` answers without it.

Each model keeps its own adapter. An adapter published for another model will go into
`ASBLE_HOME/adapters/<model>` (the catalog entry names the folder), so installing it never
touches the Run 2 adapter. The chat looks in `adapter` and in every `adapters/<model>` folder,
in this store and then in the installers' one, and applies the first adapter that was trained on
the weights it loads or on another precision of the same model, trying the folder of the
adapter published for that model first; `--adapter DIR` still chooses one.

Downloads come from `https://huggingface.co`, or from the mirror that `HF_ENDPOINT` names
(https only; http only for localhost). The pinned SHA-256 of every file is checked whichever
host serves it.

```text
ASBLE_HOME/models/<name>/      converted models
ASBLE_HOME/downloads/<name>/   raw downloads (removed after conversion)
ASBLE_HOME/settings.json       default model
ASBLE_HOME/history             input history
```

The model the current installers put in `/opt/asble/model` is recognised as `qwen2.5-1.5b`
by its recorded source revision, so existing installs keep working.

## Testing

* **Unit tests:**
  * argument rewriting (`-big`);
  * catalog integrity: unique names and aliases, hash formats, sizes that agree with the
    headers;
  * the store layout and legacy detection;
  * each importer against an independent reference implementation, on tiny random models;
  * quantized layers against dequantized references;
  * prompt reuse giving the same tokens as a fresh prompt;
  * the streaming Markdown renderer;
  * the plain chat mode.
* **Header checks:** every catalog entry's real tensor names and shapes against what the
  converter expects, with no weights involved.
* **The interface:** `tests/app` drives the chat and every command through the plain-text
  screen, with scripted replies (to check what is sent and shown) and with tiny random-weight
  models of two catalog entries (to check loading, prompt reuse and that Ctrl-C releases the
  model). The coloured screen was checked in a pseudo-terminal with a terminal emulator.
* **Real-weight checks:** these run only for models whose download the owner approved. Each is
  pulled, converted and run, and its answers, speed and peak memory are recorded. So far only
  Qwen2.5-1.5B-Instruct (`medium`) has real-weight results.
