# Model storage

Everything Asble keeps is inside one folder, **ASBLE_HOME**. On the VPS that is `/opt/asble`. Models are
by far the largest part, and nothing in Asble moves, renames or deletes them, except `asble rm NAME`
when you ask for it. Status: **IMPLEMENTED**.

## Where ASBLE_HOME is

The first of these that applies:

1. `$ASBLE_HOME`, if set;
2. the installers' folder, if you can write to it:
   * `$ASBLE_SHARED_HOME`, which the installers' `asble` launcher sets;
   * else `/opt/asble`;
   * on Windows, always `%LOCALAPPDATA%\Asble`;
3. `~/.local/share/asble` (or `$XDG_DATA_HOME/asble`).

Every command takes `--home DIR` to use another one. `asble dev paths` prints the folders in use.

## What is inside

```
ASBLE_HOME/
  models/NAME/        one folder per installed model: weights (model.safetensors), config, tokenizer,
                      metadata.json (where it came from: repository, revision, SHA-256 of every source
                      file, licence, who trained it, when it was imported, SHA-256 of the weights)
  adapter/            the Run 2 LoRA adapter for qwen2.5-1.5b (adapter_config.json, adapter.safetensors)
  adapters/NAME/      an adapter published later for the model NAME (none is published yet)
  model/              the first installers' model folder (still read; same layout as models/NAME)
  downloads/          files being downloaded; once a model is converted into models/NAME, they are deleted
  settings.json       the default model; history (the chat's input history)
  storage.json        the storage manifest (asble storage manifest --write)
  profiles.json       your profiles and the selected one          router.json    routing policy
  providers.json      external providers (no secrets)            remotes.json   servers this computer uses
  credentials/        0700: one 0600 file per secret (provider tokens, remote API keys)
  server/             server.json (settings), keys.json (SHA-256 of each key only), usage/, audit/
  cache/hub/          Hugging Face API answers, each with an expiry time
  hub/favorites.json  models you marked              memory/  your documents, for asble memory
  sessions/           saved remote conversations     workspaces.json  folders trusted for coding mode
  backups/            backup archives                plugins/  plugins (loaded only once trusted)
  plugin-data/        0700: each plugin's data folder, the one place its sandbox can always write
```

## See and check it

```bash
asble storage status
```

On a test home with four models (int8), `storage status` printed:

```
ASBLE_HOME ...: 7.4 GB used; disk 22.1 GB free of 270.6 GB
model             precision  weights   path
deepseek-r1-1.5b  int8       2.0 GB    .../models/deepseek-r1-1.5b
qwen3-0.6b        int8       752.4 MB  .../models/qwen3-0.6b
qwen3-4b          int8       4.4 GB    .../models/qwen3-4b
smollm2-135m      int8       163.2 MB  .../models/smollm2-135m
```

```bash
asble model registry
```

`model registry` gives every installed model's record: the repository and revision it came from, the
publisher, the licence, who trained the weights, the precision, the size, and the adapter. A third-party
model is always shown as the publisher's. The only weights this project trained are the Run 2 adapter.
It also names the converter that wrote each checkpoint and its version (`converter: hf-import version
1`). When this code converts with a later version, because the stored layout, rounding or quantized
format changed, the record says so and how to convert the model again; a checkpoint converted before
versions were recorded says that none was recorded, since which version wrote it cannot be known.

```bash
asble storage manifest --write
```

`storage manifest` lists every model with its source, revision, files, sizes and SHA-256 hashes, as
recorded when it was verified at download. `--write` saves it as `storage.json`, which backups include.

```bash
asble storage verify
```

`storage verify` hashes every model's weights again and compares them with the record, which takes a
while for big models. `asble storage verify qwen3-4b` checks one.

## Adding and removing models

* `asble models` lists the reviewed catalog: size, memory, licence, installed or not, and whether it fits
  this computer.
* `asble pull NAME` shows the size, licence and source, and **asks before downloading**. It then checks
  every file against the pinned SHA-256, converts the model (to int8 or int4 if that is what fits), and
  records where it came from.
* `asble rm NAME` deletes an installed model, after asking (`--yes` skips the question). Models installed for everyone (in the
  installers' folder of another user) can be used but not removed from a user account.

Disk needed per model, while downloading and once installed:

| Model | Download | Installed (bf16 / int8 / int4) |
|---|---:|---|
| qwen3-0.6b (LIGHT) | 1.5 GB | 1.2 / 0.8 / 0.6 GB |
| qwen2.5-1.5b (PRO) | 3.1 GB | 3.1 / 1.8 / 1.2 GB |
| qwen3-4b (MAX) | 8.1 GB | 8.0 / 4.4 / 2.8 GB |
| qwen2.5-coder-1.5b | 3.1 GB | 3.1 / 1.8 / 1.2 GB |

## Moving the store

Nothing moves it automatically. To move it yourself:

1. stop the server: `sudo systemctl stop asble-server`;
2. copy the folder;
3. point Asble at the new place (`ASBLE_HOME`, or reinstall with `--prefix`);
4. check it: `asble storage verify`;
5. start the server again;
6. delete the old copy only once the new one works.

## Updates never erase it

The installers' updates replace the program (`src/`, `venv/`), never the models, adapter, settings, keys,
usage, conversations or backups. `--uninstall` keeps them too. Only removing the folder yourself deletes
them.
