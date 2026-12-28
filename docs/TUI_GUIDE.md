# The terminal screens

Asble's screens are made for an ordinary terminal, including Windows Terminal and an SSH session. They
are line-based: Rich draws the panels and colours, and prompt_toolkit gives input history, completion of
`/` commands and file names, and the bottom toolbar. There is no full-screen application, so output
stays in the terminal's scrollback and can be copied. In the local chat, `--plain` turns colours and
panels off; the other screens take `--json` instead, where a script needs plain data.

Status: **IMPLEMENTED**. A full-screen interface (Textual, with panes) is **NOT IMPLEMENTED**; it is on
the roadmap.

## Chat on this computer: `asble`

The local chat shows each answer as it is written, then a status line, and a bottom toolbar with:

* the model and its precision;
* how much of the context is used;
* the last answer's tokens per second;
* reasoning on or off;
* tools on, when the model may ask for the built-in tools (`/tools on`);
* the attachments waiting for your next message.

The status line after an answer counts its tool calls and how many ran.

`/help` lists the commands ([CLI_GUIDE.md](CLI_GUIDE.md)). Ctrl-C stops an answer, and Ctrl-D leaves.

When a model reasons before answering (Qwen3 with `/think on`, DeepSeek-R1), its reasoning is shown
under "Thinking" while it is written. It is kept apart from the answer: once the answer starts, the
reasoning folds into one line, `▸ Thought for 12s`, and `/think show` prints it again.
`--hide-thinking` does not show it at all.

## Chat with your server: `asble remote chat`

This is what a conversation with a server looked like, on the LIGHT profile:

```
Connected to local (http://127.0.0.1:8765). Answers are written there: server, profile light.
Type /help for commands; Ctrl-C stops an answer, Ctrl-D leaves. Conversations are saved on this computer.

you> Name a primary colour.
REMOTE local · server · qwen3-0.6b (light)
A primary colour is red, blue, and yellow.
MODEL qwen3-0.6b (light) | RUNTIME Asble engine · server | SPEED 11.6 tok/s | TOKENS 87→12 | CONTEXT 99/8192 | SERVER local (remote)
```

* **The first line of every answer says where it was written.** It names the server and its label: `vps`
  on a VPS install, `server` otherwise, and `external` with the provider when an outside provider
  answered. It also names the model and the profile, and adds `fallback` when the profile's first model
  could not be used. A second line then says why, for example: `fallback, because profile: qwen2.5-1.5b
  is not installed on this server (asble pull qwen2.5-1.5b)`.
* **The footer** after each answer has six fields:

  | Field | Shows |
  |---|---|
  | MODEL | the model and profile that answered |
  | RUNTIME | Asble's engine on the server, or the external provider |
  | SPEED | tokens written per second, measured on the server |
  | TOKENS | tokens read → tokens written |
  | CONTEXT | conversation length / limit |
  | SERVER | which server, marked `(remote)` |
* Remote chat commands: `/new`, `/model NAME` (for example `/model asble-max`), `/think on|off`,
  `/private`, `/file PATH`, `/memory`, `/title [TEXT]` and `/exit`. Conversations are saved on this
  computer: see `asble conversations list`.
* **Finding a conversation again.** `asble conversations search blue pot` lists the saved
  conversations that hold every word (in the title, your messages or the answers; case does not
  matter, and quotes keep a phrase together: `"blue pot"`), the most matches first, each with the
  place and a few words around it. It runs on this computer; nothing is sent anywhere.
  * A conversation is titled after its first question. `asble conversations title ID Garden plans`
    (or `/title Garden plans` in the chat, also before the first question) gives it a title by hand,
    which then stays.
  * `asble conversations tag ID garden 2027` gives it tags, `asble conversations untag ID 2027` takes
    one off, and `asble conversations list --tag garden` or `search WORDS --tag garden` keeps to the
    conversations with that tag. A tag is one word of letters (of any script) and digits, with `.`,
    `_` or `-` inside it; it is kept in lower case.
  * A new title or tag does not count as a save: `--resume last` still continues the conversation
    you used last, and the automatic clean-up still goes by when it was last saved.
* **Your documents.** `asble memory add notes/` reads text, Markdown and JSONL files on this computer
  into your document memory (`asble memory list` shows what is there). With `--memory`, passages
  from them that share words with your question go with it, marked as text to use as data, not as
  instructions. Each conversation can keep to some documents, so topics stay apart:
  * `asble remote chat --memory-doc garden.md --memory-doc house.md` uses only those two files;
    `asble remote ask --memory-doc garden.md "..."` does the same for one question.
  * In the chat, `/memory` shows which documents the conversation uses, `/memory house.md "my notes.md"`
    chooses others, `/memory all` uses every document and `/memory off` none.
  * A document is named by its file name, its path or the id that `asble memory list` shows (one
    record of a JSONL file is named by its id). A file name that two files share needs the path; in
    the folder where you are, a file name means the file there.
  * The conversation keeps its choice: `--resume` goes on with the same documents, unless
    `--memory` or `--memory-doc` chooses again. `/new` starts from what the command line chose.
  * Adding a file again replaces what was read from it before, and the conversations that chose it
    use the new text. A file added with an older Asble kept the path as you typed it, so adding it
    again may list it twice: `asble memory forget ID` removes the older one.
  * `asble memory search WORDS --doc NAME` shows what a question would find in those documents.
  * When you edit a file that is in memory, the next question that takes passages (and the next
    `asble memory search`) reads it again first, and a line says so: `(memory: notes.md changed, so
    its new text is used)`. Memory notices the change by the file's size and time; it reads only
    the files that changed. `asble memory refresh` does the same on request and also lists files that
    are gone; their text stays in memory until `asble memory refresh --forget-missing` or
    `asble memory forget NAME` removes it.
  * A file is read whole or not at all. A file over 20 MB is refused with its size and the limit
    (split it into smaller files), and so is a JSONL file with a line that is not a JSON object with
    a `text` field (the message names the line). Nothing is added then, and an edited file that can no
    longer be read keeps the text read before. Memory holds at most 50,000 passages.
* When a different model answers than the previous answer of the conversation, the chat says so under
  the route line, with the server's reason: for example
  `model changed: qwen2.5-coder-1.5b answers this time, not qwen2.5-1.5b (task rule: code ...)`, a
  fallback, the first choice available again, or another profile on the server. A model you chose
  with `/model` is not announced. A resumed conversation is compared with its last saved answer.
* `asble remote chat --private` (or `/private` during a chat) marks the conversation private: it is
  never sent to an external provider, whatever the server's routing allows, and it stays private,
  also when resumed. `asble remote ask --private` does the same for one question.
* `asble remote chat --resume ID` continues a saved conversation, and `--resume last` the one saved
  most recently. It first shows where the conversation stopped (the last question and answer); the
  earlier turns are sent again with each new message, so a long conversation fills the context.
  `--resume` alone lists the 20 conversations saved most recently, numbered, with when each was saved,
  its server, its length and whether it is private, and continues the one whose number you type
  (Enter starts a new conversation; Ctrl-D leaves without connecting).
* Saved conversations are kept until you delete them (`asble conversations delete ID`). To have old
  ones deleted for you, set an age: `asble conversations keep 90` deletes every conversation not
  saved for 90 days whenever `asble remote chat` starts, except the one it continues, and says how
  many it deleted. `asble conversations keep` shows the setting and `asble conversations keep off`
  turns it off again. `asble conversations clean` deletes the old ones at once, after asking
  (`--dry-run` only lists them, `--older-than DAYS` uses another age once). Export them first if you
  want a copy: `asble conversations export --all`.
* **Moving conversations to another computer.** `asble conversations import FILE` adds the
  conversations of an `export --all` archive, or of one conversation written with
  `asble conversations export ID --format json`. `--dry-run` says what it would add. It keeps only the
  questions and answers, never replaces a conversation that is here, and does not import the same
  conversation twice. How it treats the file's text is in [BACKUPS.md](BACKUPS.md#bring-conversations-to-another-computer).
* `asble remote ask "question"` answers once, with the same route line and footer.
  `asble remote ask --json-object "... as JSON with the keys name and year"` holds the answer to one
  JSON object and prints only that, for a script to read. It exits with an error when the answer was
  cut off before the object closed. The question must ask for JSON (see the API guide's JSON output).

## The main screen: `asble dashboard`

```
┌─ ASBLE AI ───────────────────────────────────────────────────────────────────────────┐
│ SERVER    local · http://127.0.0.1:8765 · up 254 s                                  │
│ WHERE     answers are written on that server (server), not on this computer         │
│ MODEL     qwen3-0.6b · profile light                                                │
│ RUNTIME   Asble engine (PyTorch, CPU) · int8                                        │
│ PROVIDER  external routing off                                                      │
│ LOCAL     models here: none                                                         │
│ STORAGE   0 B in ~/.local/share/asble · 22.1 GB free                                │
└──────────────────────────────────────────────────────────────────────────────────────┘
MODEL qwen3-0.6b | RUNTIME Asble engine · server | SPEED 16.22 tok/s | TOKENS 357→72 | CONTEXT 8192 | SERVER local ✓
```

Without a server added, it shows this computer's models and storage. `--server NAME` picks one of
several servers, and `--json` gives the same data for scripts. Here, the footer's TOKENS are the
server's totals since it started.

## Live figures: `asble monitor`

This reading followed one answered question and one refused one (a model that is not installed):

```
Asble monitor — remote server local — 2026-12-23T19:43:16Z
CPU      26.2% of 4 cores · load [0.52, 0.3, 0.54]
memory   15.0 GB free of 16.9 GB
process  1.4 GB in use (peak 1.4 GB)
server   up 9 s · 2 requests (1 error, 0 external)
model    qwen3-0.6b · int8 · context 8192
speed    reading 122.34 tok/s · writing 19.9 tok/s (averages of the answers so far)
```

Since this reading the monitor also sets each profile's model against the free memory, so you
can see before you ask whether MAX can load. This reading is from this project's container, where
no model is installed under `ASBLE_HOME`:

```
profiles estimates for each profile's context; a model loads only if it needs at most 90% of the free memory
  light    qwen3-0.6b bf16      needs 2.9 GB    not installed (asble pull qwen3-0.6b)
  pro      qwen2.5-1.5b bf16    needs 4.1 GB    not installed (asble pull qwen2.5-1.5b)
  max      qwen3-4b bf16        needs 10.0 GB   not installed (asble pull qwen3-4b)
```

The figure is the estimate the server loads by: the weights at the model's precision, the cache
for the profile's context and the runtime. For an installed model the verdict is `fits` (at most
60% of the free memory), `tight` (it loads, with little to spare), `too big now` (the server would
refuse to load it now) or `loaded`; on a server, the free memory counts what the loaded model
would give back when it is replaced. For a model that is not installed, the precision is the one
`asble pull` would choose here (on an 8 GB server, int8 for the 4B model). These are estimates,
not measurements.

It refreshes every few seconds until Ctrl-C:

* `--once` prints one reading;
* `--local` shows this computer instead of the server;
* `--interval N` sets the refresh, in seconds.

Every figure is measured: the server's own process and machine, and its counters. "Requests" counts
chat and completion requests, including those refused before a model was chosen (invalid, or no model
could take them), which also count as errors. Nothing is estimated or made up. A figure the server
cannot measure is shown as `-`.

## Colours and the high-contrast theme

There are three themes.

* **default**: gold and white, made for dark terminal backgrounds. The name and the accents are a
  metallic gold (#D4AF37), headings and the words you type are white, notes and hints are grey, inline
  code is a pale champagne gold, and borders and rules are a quieter gold (#B8962E). Each of its fixed
  colours has a contrast of at least 4.5:1, what WCAG asks of normal text, on black and on a dark grey
  (#1e1e1e). The lowest are the borders, 5.91:1 on #1e1e1e, and the grey of notes, the reasoning and
  the input line's hints, 6.22:1. On a white background the gold has only 2:1, so on a light
  background use the light theme.
* **light**: deep gold (#8B6508) and black, made for light (white) terminal backgrounds. Headings and
  your words are in the terminal's own text colour, notes are dark grey (#5F5F5F), and code blocks use
  a light colour scheme. Each fixed colour has at least 4.5:1 on white, on #fafafa and on the cream
  #fdf6e3: the lowest is the green of `✓` lines, 4.71:1 on #fdf6e3, then the gold, 4.91:1. It is
  chosen by itself when the terminal says its background is light (`$COLORFGBG` ending in `;7` or
  `;15`, which rxvt, Konsole, iTerm2 and some others set) and no theme was chosen; most terminals do
  not say, and then the default theme is used.
* **high-contrast**: no colour at all. Text is drawn in your terminal's own text and background
  colours, so it has the contrast you set there; emphasis is bold, italic, underline and reverse video
  (an error's `✗` is in reverse video), and nothing is ever dim. Code blocks have bold keywords and
  italic comments and strings, with no background of their own. The input line has no colours either:
  the chosen completion and the bottom toolbar are in reverse video, a suggestion from your history is
  underlined. In `asble remote chat` and `asble remote ask`, the route, the reasoning and the footer
  are in italic instead of dim.

In every theme a symbol or a word says what a line is (`✓`, `!`, `✗`; "yes", "tight", "no"), never a
colour alone, so no theme needs colour vision.

To choose one:

* in a chat: `/theme light` or `/theme high-contrast`, now and in later chats (`/theme default` goes
  back; `/theme` shows the current one);
* for one run: `asble --theme light` (`asble code`, `asble run`, `asble models` and the other
  commands of the local chat take it too);
* in your shell's settings: `ASBLE_THEME=light`.

`--theme` comes first, then `ASBLE_THEME`, then the theme `/theme` saved, then the light theme if the
terminal reports a light background. `--plain` and the `NO_COLOR` convention still turn colours off as
before; `--plain` also turns the panels off.

The tests draw every kind of output (the welcome panel, Markdown with a code block and a table,
tables, panels, a progress bar, each kind of line, the input line) in the high-contrast theme and
check that it writes no colour and no dim codes; they also measure the default and light themes'
contrast figures above, the input line's included.

## On Windows

The screens use box-drawing characters and `→`, `·`, `✓`, which Windows Terminal displays. An old
console window whose font lacks them shows boxes instead: use Windows Terminal, or the local chat's
`--plain`.
