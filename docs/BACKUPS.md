# Backups and restore

`asble backup` saves Asble's state: settings, profiles, routing policy, providers (without tokens),
servers this computer uses, API keys (their hashes), usage, the audit log, your memory documents, saved
conversations, trusted plugins and the storage manifest. Status: **IMPLEMENTED** (tested here on real
homes, not yet on the VPS).

**Model weights are not in a backup.** They are large, and they are the publishers' published files,
which `asble pull` downloads and checks again by SHA-256. The storage manifest in the backup records
which models were installed, with their revisions.

**Credentials are not in a backup** (provider tokens, remote API keys) unless you ask for them.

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

Keep a copy away from the machine. From your computer, with the server's real address:

```bash
scp root@YOUR-SERVER:/opt/asble/backups/asble-state-*.tar.gz .
```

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

The two units pass `systemd-analyze verify`. The timer has not yet run on the VPS.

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

## Restore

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

## Move to a new server

1. Install the server there: `... | sudo bash -s -- --server` ([VPS_DEPLOYMENT.md](VPS_DEPLOYMENT.md)).
2. Copy the backup over, then restore it: `sudo asble backup restore FILE --yes`.
3. Install the same models again: `asble storage manifest` lists them; `sudo asble pull NAME` for each.
4. Restart the server: `sudo systemctl restart asble-server`.

The API keys come back with the backup (as hashes), so clients keep working once they point to the new
address (`asble remote add vps NEW-URL --key-stdin`).

## Updates are not backups

The installers' updates never touch the state or the models, and `--rollback` returns to the previous
program version. A backup protects against what updates do not: a lost disk, a mistaken command, or a
move to another machine.
