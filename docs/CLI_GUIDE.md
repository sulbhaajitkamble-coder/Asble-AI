# The `asble` command

`asble` is one command for everything: chatting with a model on this computer, running and managing the
server, and using that server from another computer. Status: **IMPLEMENTED**, except where a group says
otherwise.

```bash
asble help
```

`asble help` prints the command groups, each with its status. `asble help GROUP` (or `asble GROUP --help`)
shows one group, with a few example commands to start from and what each does, and `asble help LETTER`
shows the groups filed under that letter. Every command takes `--help`.

## Chat on this computer

| Command | What |
|---|---|
| `asble` | chat with your default model |
| `asble -small`, `-medium`, `-big`, `-coder`, `-think`, ... | chat with that model; any catalog name works (`asble -qwen3-4b`) |
| `asble run [MODEL] "question"` | answer once and exit; piped text is added (`cat app.py \| asble run coder "review this"`) |
| `asble code [FOLDER]` | coding mode, bounded to one folder (below) |
| `asble models` | the catalog: size, memory, licence, installed or not, fits this computer or not |
| `asble pull MODEL` / `asble rm MODEL` | download, verify and convert a model (asks first) / delete one (asks first) |
| `asble info MODEL` | where a model comes from: publisher, licence, revision, files and hashes |
| `asble default MODEL` | the model plain `asble` starts |
| `asble doctor` | this computer's processor, memory, swap and disk; each installed model against the free memory (fits, tight, only with swap, too big now); a warning when less than 10% of the disk is free; which catalog models fit |
| `asble bench [MODEL]` | measure reading and writing speed here (`--save` keeps the result, `--history` lists the saved ones) |
| `asble setup` | the first choice: run the models on this computer (pick a model), or on your server (`asble vps setup`, below) |

Useful options for `asble` and `asble run`:

* `--temperature`, `--top-p`, `--top-k`, `--seed`, `--greedy`;
* `--max-new-tokens`, `--max-seconds`, `--context`;
* `--system` or `--no-system`;
* `--think on|off`, `--hide-thinking`;
* `--no-adapter`, `--threads`, `--plain`;
* `--theme default|light|high-contrast` (every command above takes it; also `ASBLE_THEME`);
* `--tools` (`asble` and `asble code`): let the model ask for the built-in tools ([below](#tools-in-the-chat)).

`asble run` reads piped text only if it starts arriving within 2 seconds. Pass `--stdin` to wait for it
however long it takes.

### Benchmark history

`asble bench --save` keeps each result in `bench_history.jsonl` in the Asble home. A saved result
records when, the machine (its name, processor, threads, memory and system), the program, Python and
PyTorch versions, the model, precision and adapter, the token counts and the two speeds. It holds no
prompt or answer text. When an earlier result was measured the same way (same machine name, model,
precision, adapter and threads), the new one is compared with it, for example
`writing +23% against the result saved 2026-12-24 20:03 UTC`.

* `asble bench --history` lists the saved results, oldest first; `asble bench --history light` only
  that model's, `--label vps` only that machine's, `--json` as JSON. It loads no model.
* `--label NAME` names the machine (the default is its host name), so results from a laptop and a
  server can be told apart when you copy one file next to the other.
* `asble bench --json` prints one result as JSON; add `--save` to keep it as well.

Speeds depend on what else runs at the time, and a comparison says only what was measured, not why it
changed.

Every benchmark also puts the memory it measured next to the estimate the server decides by: the
most memory the process held (model loaded) and the estimate the server loads models by, for a
conversation of the same length (`estimated_memory_bytes` in the JSON; `GiB peak/est.` in the
history). The estimate counts the weights, the cache for that many tokens and 700 MiB for Python,
PyTorch and working buffers. When the process used more than 10% above it, the benchmark says so:
a load the estimate allows could then still run short of memory. On the development machine the
light model (bf16, 520 tokens, 1 thread) held 1.6 GiB against an estimate of 1.8 GiB (89%).

Inside the chat, type `/help` for the commands:

| Command | What |
|---|---|
| `/model NAME`, `/models` | switch model (it says so), list them |
| `/new`, `/clear` | start a new conversation (`/clear` also clears the screen) |
| `/retry`, `/undo` | ask the last question again, forget the last exchange |
| `/compact [N]` | replace all but the last N exchanges (1 if not given) with a summary the model writes; from then on the model is given the summary instead of them. It is used only if it makes the conversation shorter (or older messages were already left out to fit the context); it can leave out details, and `/save` still saves every message |
| `/system TEXT`, `/temp T`, `/max N`, `/think on\|off` | system prompt, temperature, answer length, reasoning |
| `/file PATH` | attach a file's text to your next message |
| `/save [PATH]`, `/copy [N]` | save the conversation as Markdown, copy the last answer (or its code block N) |
| `/code [N] PATH`, `/diff [N] PATH`, `/ls [FOLDER]` | save a code block of the last answer (asks first), show what it would change (writes nothing), list the workspace's files |
| `/code all`, `/code 1 3`, `/code 2=PATH`, `/diff all` | coding mode: save every code block that names its file (or the blocks you pick, to the files you give) as one change: each diff is shown and one yes writes them all, or none; `/diff all` only shows them |
| `/map [FOLDER]` | coding mode: attach a short map of the folder to your next message (its files and line counts, each Python module's classes and functions); shown to you first |
| `/git status`, `/git diff [PATH]` | coding mode: the folder's Git state (changed files, staged or not, and the branch), or what changed since the last commit; read-only, and the model does not see it |
| `/run`, `/run NAME` | coding mode: list the commands you allowed for the folder (`asble workspace allow`), or run one, word for word, after your yes; its output goes to the model only after a second yes |
| `/undo-write` | put back what the last `/code` or `/save` replaced, or remove the file it created; after `/code all`, every file of that change (shows the change, asks first; asks a second time before it deletes a file or loses edits made after the write) |
| `/tools`, `/tools on\|off` | list the built-in tools; let the model ask for them (each call asks you first) |
| `/theme`, `/theme default\|light\|high-contrast` | show or change the colours, now and for later chats ([TUI_GUIDE.md](TUI_GUIDE.md#colours-and-the-high-contrast-theme)) |
| `/stats`, `/info`, `/exit` | speed and token counts, the model's facts, leave |

The bottom toolbar shows the model, precision, context used, tokens per second, reasoning on or off, and
attachments. See [TUI_GUIDE.md](TUI_GUIDE.md).

## Coding mode

```bash
asble code ~/projects/myapp
```

* The model sees only the files you attach (`/file src/app.py`). `/ls` lists the folder; files that
  usually hold secrets (`.env`, keys, credentials) are marked, and never attached.
* `/map` gives the model an overview: it attaches a **short map** of the folder to your next message,
  and shows it to you first. The map lists the folders and files with their line counts, and for each
  Python file the first line of its docstring and its top-level classes and functions (test files: how
  many tests), for a Markdown file its first heading. Nothing is run: Python files are read with
  Python's own parser. Files that usually hold secrets are named but never opened, and dependency,
  build, version-control and secret folders are left out, and so is what Git ignores (`/map data`
  maps an ignored folder you name). The map takes about a quarter of the model's context (1,500 to
  12,000 characters); when the whole map would be longer, folders with less code show only their files'
  names or their counts, and `/map src/app` maps one folder in more detail. It looks at most at 5,000
  files, reads files of up to 1 MB (32 MB in all) and stops after 8 seconds. A second `/map` before you
  send replaces the first.
* With `/tools on` the model can also ask to **list, read and search** the folder's files
  (`list_files`, `read_file`, `search_files`). Each call is shown and runs only after you say yes, and
  the same limits apply: nothing outside the folder, no link leading out of it, never a secret file or
  `.git` (its config can hold a token in a remote's address). A call those limits refuse is refused
  before you are asked. A read returns at most 400 lines at a time of a text file up to 2 MB; a search
  is for plain text (not a regular expression), skips dependency and build folders, and stops after
  5,000 files or 8 seconds. On Linux each call runs in a sandbox that can read only the folder (and
  Python's own files), so even a link changed while it runs cannot take it outside; `/tools on` and
  `/tools` say so. On macOS and Windows the calls run inside the chat, with the same limits.
* Paths outside the folder, links leading out of it, and `.git` are refused.
* Saving a code block (`/code 1 src/app.py`) shows the diff and **asks before replacing** a file. A new
  file is written without asking only in a folder you trusted with `asble workspace trust FOLDER`.
* **Several files in one change.** When an answer changes several files, with each code block's file
  named just before it (`**src/app.py**`, `` Create `src/app.py`: ``, or `### src/app.py`), in the fence
  (`` ```python src/app.py ``) or in a first-line comment (`# src/app.py`), `/code all` saves them
  together. Every file is checked first (inside the folder, never a secret file or `.git`): if one is
  refused, nothing is written. Then each diff is shown, and **one yes writes all of them** (even in a
  trusted folder); a no writes none. `/code 1 3` saves only those blocks, `/code 3=src/helper.py` gives a
  block its file yourself, and the forms mix (`/code all 3=src/helper.py`). `/diff all` shows the same
  diffs and writes nothing. A block much shorter than the file it would replace gets a warning, since an
  answer sometimes gives only part of a file. If a file changes while you read the diffs, nothing is
  written; if a write fails half-way, the files already written get their earlier content back.
* `/undo-write` undoes the last write: it shows what it would change, asks, then puts the earlier
  content back byte for byte, or removes a file the write created. It warns when the file changed after
  the write (undoing also loses those changes). **A delete asks twice**, and so does an undo that would
  lose edits made after the write, because neither is kept anywhere. Only the last write is kept, for as
  long as the chat runs; after `/code all` that is the whole change, undone at once.
* `/git status` lists the folder's changed files (staged, not staged, new) and the branch; `/git diff`
  shows what changed since the last commit, staged or not, and `/git diff src/app.py` one file or folder.
  Both only show: they change nothing, the model does not see them, and the contents of files that
  usually hold secrets are never shown. They run `git` itself, read-only, with the folder's own Git
  settings unable to start a program (hooks, filters, fsmonitor and external diff programs are switched
  off for the call), and only a git from outside the folder.
* **The code is never run by itself**: there are no shell commands, and the model cannot start a
  program. With `--tools`, only the built-in tools and the read-only file tools can run, each after you
  say yes. Read the code before you run it.
* **Commands you allowed.** To run the tests from the chat, allow the command once, in a terminal:

  ```bash
  asble workspace allow ~/projects/myapp tests -- python -m pytest -q
  ```

  Everything after `--` is the command, word for word: no shell, so no pipes, wildcards or variables;
  put asble's own options (`--timeout SECONDS`, default 300, at most 3600; `--keep-env NAME`; and the
  sandbox's `--read PATH`, `--write PATH`, `--network`, `--no-sandbox`) before the `--`. In the chat, `/run` lists the folder's commands and `/run tests` shows the command, the program
  that starts and the time limit, and runs it only after your yes. `/run` takes a name and nothing
  else: neither the chat nor the model can add an argument or allow a command. The output is shown
  (colour codes removed; for a long one its first 8 KB and last 56 KB), and a second yes attaches it to
  your next message, so you can ask the model about a failing test. Ctrl+C or the time limit stops the
  command and everything it started. Environment variables that look like credentials (`GITHUB_TOKEN`,
  `OPENAI_API_KEY`, `AWS_SECRET_ACCESS_KEY`, `ASBLE_*`, a `DATABASE_URL` with a password, ...) are left
  out; `--keep-env NAME` passes one on. **On Linux the command runs in a sandbox**: it can change only the
  folder and a temporary folder of its own, read the system's programs and its program's own
  installation (a virtual environment, `/opt/node22`), and has no network; the rest of your home
  folder, Asble's home and other programs' sockets are closed. Give it more when you allow it:
  `--read PATH`, `--write PATH`, `--network`. On macOS and Windows, on a Linux kernel without Landlock,
  or with `--no-sandbox`, it runs with your rights and can change your files; `/run` says which before
  it asks. Either way, running the tests runs the project's code, including code the model wrote and you
  saved. `asble workspace list` shows the allowed commands and whether each runs in a sandbox,
  `asble workspace disallow FOLDER NAME` removes one.

  ```bash
  asble workspace allow ~/projects/myapp tests --read ~/data/fixtures -- python -m pytest -q
  ```
* `asble code` uses Qwen2.5-Coder-1.5B when it is installed and you named no model.

## Tools in the chat

`/tools on` (or `asble --tools`) tells the model about three built-in tools: a calculator, the current
UTC time and text statistics, and in coding mode the file tools above. They are local and read-only.
When the model asks for one:

* the chat shows the exact call, such as `calculator(expression="17*23")`, and asks **Run it? [y/N]**;
* only a yes runs it. The result is shown, then given to the model as data, marked untrusted, and the
  model goes on with its answer;
* a no, a tool that does not exist, arguments that do not fit, or a file the limits refuse: nothing runs,
  and the model is told why;
* Ctrl-C at the question stops the answer, and nothing more runs;
* a chat that cannot ask (piped input) answers no, so nothing runs. `asble run` never offers tools;
* at most 8 calls in one reply are offered, and 4 replies with calls in one answer. After that the chat
  stops asking;
* each tool runs at most 10 times in any minute of a chat. The eleventh call is refused without asking,
  and the model is told how long to wait.

Only models whose chat format has tool-call markers can be given tools: the Qwen models. Others, such as
DeepSeek-R1, say so and keep tools off. When you switch to one, it gets the conversation's answers
without the tool calls. `/save` writes each call and its result into the transcript. How well each model
calls tools has not been measured.

Each call is also recorded in the audit log, without its arguments or result: `asble tools log` lists
what ran, what you declined and what was refused, and `asble tools run` is recorded the same way.

## Command groups

| | Group | Commands | Status |
|---|---|---|---|
| A | MAIN (`dashboard`, alias `home`) | `chat`, `run`, `help`, `dashboard [--server NAME]` | IMPLEMENTED |
| B | SERVER | `server start`, `status`, `health`, `config`, `keys create\|list\|rotate\|revoke` (with `--expires`), `usage`, `logs` (`--kind`, `--since`, `--key`; `logs verify` checks the chain of hashes that shows a changed or removed line, `logs export FILE` writes a period for an auditor), `unit` | IMPLEMENTED |
| C | VPS | `vps setup ADDRESS` (on your computer: sets up a server over SSH after showing the plan, then saves it here; [VPS_DEPLOYMENT.md](VPS_DEPLOYMENT.md#the-easy-way-one-command-on-your-computer)), `vps tunnel [NAME]` (keeps the SSH tunnel open for the browser chat), `vps audit` (read-only; run it on the server) | IMPLEMENTED (setup not yet run on a real VPS) |
| C | UPDATE | `update` (`--check`, `--rollback`, `--reinstall`): the Linux installer's code, after showing what changes; run it with sudo | IMPLEMENTED |
| D | MODELS (`model`, alias `registry`) | `models`, `pull`, `rm`, `info`, `default`, `doctor`, `bench`, `model registry`, `model verify` | IMPLEMENTED |
| E | MODEL HUB | `hub search`, `trending`, `popular`, `recent` (`--license`, `--max-params`, `--max-size`), `inspect`, `providers`, `collections`, `favorites`; a 429 from the Hub is sent again once after the wait it asks for ([HUGGINGFACE_HUB.md](HUGGINGFACE_HUB.md)) | IMPLEMENTED |
| F | PROFILES (`profile`, alias `profiles`) | `profile list`, `show`, `use`, `configure`, `create`, `delete` | IMPLEMENTED |
| G | ROUTER | `router show`, `explain`, `set`, `external on\|off`, `kill-switch on\|off` | IMPLEMENTED |
| H | PROVIDERS | `providers list`, `add` (`--monthly-budget USD` for a provider's own limit, `--prices-checked DAY` for the day its prices were read), `remove`, `token`, `models`, `check` | PARTIALLY IMPLEMENTED (no live paid provider tested) |
| I | TRAINING (`train`) | `train status`, `monitor`, `logs`, `compare`, `report`; `train start` stays locked | PARTIALLY IMPLEMENTED |
| J | DATASETS | none here; dataset tools are in `fm data` | NOT IMPLEMENTED |
| K | CHECKPOINTS | `checkpoints list`, `verify` | IMPLEMENTED |
| L | CONVERSATIONS (alias `sessions`) | `conversations list` (`--tag TAG`), `search WORDS` (every word, in titles, messages and answers, on this computer; `--tag`), `show`, `title ID [TEXT]`, `tag ID TAG...`, `untag ID TAG...`, `export`, `export --all` (every conversation and your settings in one zip file), `delete`, `keep`, `clean` | IMPLEMENTED |
| M | TOOLS | `tools list`, `run`, `log` (calculator, time, text statistics; in the chat a model asks for them with `/tools on`, each call after a yes) | IMPLEMENTED |
| M | CODING MODE (`workspace`) | `code`, `workspace list`, `trust`, `untrust`, `allow` (a command `/run` may run after a yes), `disallow` | IMPLEMENTED |
| N | MEMORY | `memory add`, `list`, `search` (`--doc NAME` keeps to some documents), `refresh` (`--forget-missing`), `forget` (your documents, BM25 search, cited; a remote conversation uses all, some or none of them: `--memory`, `--memory-doc`, `/memory`; edited files are read again before each search; files over 20 MB are refused) | IMPLEMENTED |
| O | STORAGE | `storage status`, `clean` (what interrupted downloads left, after a yes), `manifest`, `verify` | IMPLEMENTED |
| O | BACKUPS (`backup`) | `backup create` (`--keep N`, `--encrypt`), `list`, `verify`, `restore` (`--dry-run` to see first), `timer` (each night, systemd), `new-passphrase` | IMPLEMENTED |
| P | API | `api endpoints`, `openapi`, `example` | IMPLEMENTED |
| Q | SECURITY | `security audit`, `deps` (known vulnerabilities of the installed Python packages, from PyPI) | IMPLEMENTED |
| R | MONITORING (`monitor`) | `monitor [--once] [--local] [--server NAME]`; for a server also its errors by status code, queue, last load time and latency per profile | IMPLEMENTED |
| S | REMOTE CLIENT | `remote add`, `list`, `use`, `remove`, `test`, `status`, `models`, `usage`, `chat`, `ask` (`--do-not-store`: the server keeps no line of the question in its usage ledger, and answers it with a model of its own); with an admin key `remote profile use`, `load`, `unload`, `logs`. A server that `vps setup` set up is reached through an SSH tunnel that these commands open by themselves | IMPLEMENTED |
| T | DEVELOPER (`dev`) | `dev completion`, `paths`, `version` | IMPLEMENTED |
| T | PLUGINS | `plugins list`, `trust`, `untrust`, `run` | EXPERIMENTAL |

Guides for the groups:

* B and C: [VPS_DEPLOYMENT.md](VPS_DEPLOYMENT.md);
* D and O: [MODEL_STORAGE.md](MODEL_STORAGE.md) and [BACKUPS.md](BACKUPS.md);
* E: [HUGGINGFACE_HUB.md](HUGGINGFACE_HUB.md);
* F: [PRODUCT_PROFILES.md](PRODUCT_PROFILES.md);
* G and H: [MODEL_ROUTING.md](MODEL_ROUTING.md) and [INFERENCE_PROVIDERS.md](INFERENCE_PROVIDERS.md);
* I and K: [TRAINING_GUIDE.md](TRAINING_GUIDE.md);
* P: [API_GUIDE.md](API_GUIDE.md);
* Q: [SECURITY.md](SECURITY.md);
* T: [PLUGINS.md](PLUGINS.md).

## Working with the commands

* **Read commands take `--json`**, for scripts: `asble profile list --json`, `asble server status --json`.
* **Misspellings get suggestions**: `asble serer status` answers "did you mean server?". Nothing is run
  on a guess.
* **Aliases**: `profiles`, `sessions`, `backups`, `registry`, `home`, `training` and the others in the table.
* **Shell completion**: completes groups and their commands, from the same registry, then what
  follows them: model names and aliases (`asble pull sm` Tab, `asble run --model th` Tab, `asble -cod`
  Tab), folders after `asble code`, the built-in profiles after `asble profile use`, `on` and `off`
  after `asble router external`, and the commands of `asble server keys`. Where no word fits, such as
  the file of `asble conversations import FILE`, bash offers file names. Names you made yourself
  (your own profiles, providers, servers) are not offered: the script is written once and does not
  run asble while you type.

  ```bash
  eval "$(asble completion bash)"
  ```

  `asble completion zsh` and `asble completion powershell` print the other two scripts. Add the line to
  your shell profile to keep it.
* **Another home**: every command takes `--home DIR` ([MODEL_STORAGE.md](MODEL_STORAGE.md)).
* **On a computer without the engine** (the Windows client install), the local chat commands are not
  available. `asble` says so and points to `asble remote chat`.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | done |
| 1 | the command ran into an error (the message says which) |
| 2 | a usage problem: unknown command or model, a missing argument, a refused path |
| 130 | stopped with Ctrl-C |
