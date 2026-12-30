# Backups and restore

`asble backup` saves Asble's state: settings, profiles, routing policy, providers (without tokens),
servers this computer uses, API keys (their hashes), usage, the audit log, your memory documents, saved
conversations, trusted plugins and their data (without their temporary files) and the storage manifest.
Status: **IMPLEMENTED** (tested here on real homes, not yet on the VPS).

**Model weights are not in a backup.** They are large, and they are the publishers' published files,
which `asble pull` downloads and checks again by SHA-256. The storage manifest in the backup records
which models were installed, with their revisions.

**Credentials are not in a backup** (provider tokens, remote API keys) unless you ask for them.

**A backup can be encrypted with a passphrase** ([below](#encrypt-it)). Do that for every copy that
leaves the machine.

## Make one

```bash
asble backup create
```

On a client home, it printed:

```
backup ASBLE_HOME/backups/asble-state-20261223-194346.tar.gz (1.0 kB, 3 files)
sha256 43f1474205cf92fa3b3ee62879393acf5aed6b0081b17394215d122730352ce1
not included: model weights (reinstall with asble pull; the storage manifest lists them); credentials (provider tokens, remote keys)
```

On the server, run it as root (`sudo asble backup create`), because the state belongs to the `asble`
service user.

* `--to DIR` writes the archive somewhere else, for example a mounted disk.
* `--keep N` then removes all but the newest N backups in that folder. Only files named like Asble's
  backups are removed, never anything else there.
* `--include-credentials` adds tokens and keys. Such an archive holds secrets: keep it as safely as the
  machine itself, and never put it in a repository or a shared folder.

Keep a copy away from the machine, encrypted as described next. From your computer, with the
server's real address:

```bash
scp root@YOUR-SERVER:/opt/asble/backups/asble-state-*.tar.gz.gpg .
```

## Encrypt it

```bash
asble backup create --encrypt
```

It asks for a passphrase twice (at least 12 characters) and writes `asble-state-TIME.tar.gz.gpg`
instead. On a client home, it printed:

```
backup ASBLE_HOME/backups/asble-state-20261225-081405.tar.gz.gpg (621 B, 2 files, encrypted)
sha256 244440edcf12facc5129840bd3511b4178214b2399728d21b20288cc17fd7d3e
not included: model weights (reinstall with asble pull; the storage manifest lists them); credentials (provider tokens, remote keys)
it opens only with its passphrase: keep the passphrase somewhere other than this machine
```

* **Keep the passphrase away from the machine**, in a password manager. Nobody can restore the
  backup without it, Asble included, and a passphrase kept only on the server is lost with the server.
* `asble backup new-passphrase FILE` writes a new random passphrase (32 characters) to a new file
  that only you can read, and shows it once so you can save it.
* `--passphrase-file FILE` reads the passphrase from the first line of a file instead of asking. A
  file that other users can read is refused: `chmod 600 FILE` first.
* GnuPG (`gpg`) does the encryption. Ubuntu servers usually have it; if not, `sudo apt install gnupg`.
  The file is standard OpenPGP: AES-256, the key made from the passphrase with salted, iterated
  SHA-512 (the highest count OpenPGP allows), and an integrity check. Any gpg opens it without Asble:
  `gpg --decrypt FILE > backup.tar.gz`. Tested here with GnuPG 2.4.4, the version in Ubuntu 24.04;
  not yet with 2.2, the version in Ubuntu 22.04.
* The plain archive exists only for a moment, in a private folder inside ASBLE_HOME, where the state
  it holds already lives. It is never written to the `--to` folder, which may be a disk that leaves
  the machine.
* `--include-credentials` with `--encrypt` is the safe way to keep tokens and keys in a backup.

## Each night

On the server, a systemd timer can make the backup for you:

```bash
sudo asble backup timer --write /etc/systemd/system
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now asble-backup.timer
```

```bash
systemctl list-timers asble-backup.timer
```

* It backs up at 03:30, the machine's local time, up to 15 minutes later (`--at 02:00` picks another
  time). A run missed while the machine was off happens when it starts again.
* It keeps the newest 14 backups (`--keep N`), removed as `--keep` does above.
* The backup runs as the `asble` user, without network access, and writes only inside ASBLE_HOME. Like
  `asble backup create`, it holds state, not model weights or credentials.
* Run `asble backup timer` without `--write` to read the two files first. It does not replace a
  different unit of the same name unless you add `--force`.
* `journalctl -u asble-backup.service` shows the last run.

To encrypt each nightly backup, make the passphrase file first. It shows the passphrase once: save it
in your password manager.

```bash
sudo asble backup new-passphrase /etc/asble/backup-passphrase
```

```bash
sudo asble backup timer --encrypt --write /etc/systemd/system
```

The file stays readable by root only. systemd reads it and hands it to the backup as a credential
(`LoadCredential=`), which the `asble` user can read only while the backup runs.
`--passphrase-file FILE` names another file.

The units, with and without `--encrypt`, pass `systemd-analyze verify`. The timer has not yet run on
the VPS.

## Check and list them

```bash
asble backup list
```

```bash
asble backup verify ASBLE_HOME/backups/asble-state-20261223-194346.tar.gz
```

`verify` checks the archive against the SHA-256 recorded next to it, before opening it. It also checks
that the archive holds only Asble state files: no absolute paths, no `..`, no links and no model folders.
It answered:

```
ASBLE_HOME/backups/asble-state-20261223-194346.tar.gz: 3 files, sha256 matches; made 20261223-194346
```

An encrypted backup's contents are checked only with its passphrase: typed in a terminal, or
`--passphrase-file FILE`. Without one, `verify` checks the SHA-256 alone and says so:

```
ASBLE_HOME/backups/asble-state-20261225-081405.tar.gz.gpg: encrypted, sha256 matches; its contents were not checked (add --passphrase-file FILE, or run it in a terminal to type the passphrase)
```

## Restore

First see what a restore would change. `--dry-run` changes nothing:

```bash
asble backup restore FILE --dry-run
```

It lists each file the restore would add or replace, and counts the ones already the same. Real output
from a scratch home, after a note was edited, a key added and `profiles.json` removed since the backup:

```
change   file                      bytes
-------  ------------------------  -----
new      profiles.json             24
replace  server/audit/audit.jsonl  119
replace  server/keys.json          379
replace  memory/notes.txt          11

A restore of asble-state-20261225-083658.tar.gz into ASBLE_HOME would add 1 file and replace 3 files (each moved aside first); 2 files are the same already. Files the backup does not hold, and models, stay as they are. Nothing was changed.
```

`server/keys.json` in that list means the restore brings back the keys of the backup's day: a key made
since then would stop working. `--json` gives the same as data. For an encrypted backup the preview asks
for the passphrase (or takes `--passphrase-file FILE`) and decrypts into a private temporary folder,
removed afterwards.

Then restore:

```bash
asble backup restore FILE --yes
```

Without `--yes`, it refuses and changes nothing ("restore replaces state files; add --yes to confirm").
A restore checks the archive as `verify` does first. With `--yes`:

```
restored 3 files; the files they replaced are in ASBLE_HOME/.restore-previous-20261223-194354
restart the server to use them (sudo systemctl restart asble-server)
```

**Nothing is deleted.** Every file a restore replaces is first moved to `.restore-previous-TIME/`, so a
restore can be undone by moving those files back. Files the backup does not hold are left as they are.

An encrypted backup asks for its passphrase, or takes `--passphrase-file FILE`. A wrong passphrase, or
a file changed since it was made, is refused before anything is moved:

```
asble backup: the passphrase is wrong for asble-state-20261225-081405.tar.gz.gpg; nothing was read from it
```

## Move to a new server

1. Install the server there: `... | sudo bash -s -- --server` ([VPS_DEPLOYMENT.md](VPS_DEPLOYMENT.md)).
2. Copy the backup over, then restore it: `sudo asble backup restore FILE --yes`.
3. Install the same models again: `asble storage manifest` lists them; `sudo asble pull NAME` for each.
4. Restart the server: `sudo systemctl restart asble-server`.

The API keys come back with the backup (as hashes), so clients keep working once they point to the new
address (`asble remote add vps NEW-URL --key-stdin`).

## Take your data with you

A backup is for restoring Asble. To keep your own data, or to read it or move it somewhere else,
export it:

```bash
asble conversations export --all
```

writes one zip file in the current folder (`-o FILE.zip`, or `-o FOLDER` for a dated name in it), readable
by you only (mode 0600). Inside:

| Folder | What |
|---|---|
| `conversations/` | each saved conversation twice: as JSON, as Asble stores it, and as Markdown to read, with the model that wrote each answer |
| `settings/` | profiles, routing rules, providers (without tokens), servers (without keys), the model store's settings, favourite models, the kill switch |
| `memory/` | the documents you added with `asble memory add`, as passages |
| `history/` | what you typed in the chat, and the speeds measured with `asble bench --save` |
| `asble-export.json` | the list of files, each with its size and SHA-256; `README.txt` says the same in plain words |

Never in it: keys and tokens, model weights, plugins, and the server's own keys, usage ledger and audit
log (a backup keeps those). A symbolic link is not followed, an existing file is never replaced, and an
export cut short by an error leaves no file behind. A conversation file that cannot be read goes in as
it is, without its Markdown, and the summary names it. Nothing is sent anywhere. The conversations are
as you wrote them, so keep the file private. `--json` prints the summary as data.

### Bring conversations to another computer

```bash
asble conversations import asble-export-20261227-101500.zip
```

adds the conversations of that archive to this computer's. Its settings, memory documents and history
stay in the archive: nothing else is imported. One conversation can travel on its own as JSON:
`asble conversations export ID --format json` (or `-o FILE.json`) writes it as Asble saves it, readable
by you only, and `asble conversations import FILE.json` adds it. The Markdown copy is for reading and
is not imported. `--dry-run` says what would be added and writes nothing; `--json` prints the outcome
as data.

The file may come from someone else, so its text is not trusted:

* Only questions and answers are kept. A system prompt, tool output, or any other part of a message is
  left out (Asble's chat saves none of them), and the command says how many.
* Control characters are removed, line breaks and tabs aside, so that showing the conversation cannot
  send escape sequences to your terminal.
* The documents that document memory took passages from are not carried over: they would be another
  computer's. Choose this computer's with `asble remote chat --resume ID --memory`.
* A conversation marked private stays private.
* Sizes are limited: 16 MB for one conversation, 256 MB of conversations from one archive, at most
  10,000 of them. Each conversation in an archive must match the archive's list of files (size and
  SHA-256), which finds a damaged or changed one; the others are still imported, and the command ends
  with an error.

A conversation that is already here is not imported twice. A different conversation under an id that is
here gets a new id, and the one here is never replaced. An imported conversation counts as saved now,
so `asble conversations keep` will not delete it at once, and it records where it came from: the file,
its SHA-256 and when it was last saved before. `asble conversations list` marks it, and so does
`asble remote chat --resume` when it continues it.

When you continue an imported conversation, its earlier questions and answers go to the model with each
message, as any saved conversation's do, and the model reads the answers as its own. Continue one only if
you trust where the file came from.

## Updates are not backups

The installers' updates never touch the state or the models, and `--rollback` returns to the previous
program version. A backup protects against what updates do not: a lost disk, a mistaken command, or a
move to another machine.
