# VPS audit (Phase 0)

Written on 2026-12-23. The owner's server was inspected **read-only**, through the hosting
provider's API: no shell was opened and nothing was changed. Addresses, host names and account
identifiers are deliberately left out of this public document.

Some things cannot be seen without a shell on the server: processes and ports outside Docker,
systemd units, the guest firewall and the Asble install itself. `asble vps audit`, run on the
server, reports these read-only (see [VPS_DEPLOYMENT.md](VPS_DEPLOYMENT.md)).

## Hardware and system

| | |
|---|---|
| Virtualisation | KVM |
| Processor | 2 virtual cores (model not reported by the API) |
| Memory | 8 GiB |
| Disk | 100 GiB |
| Traffic | 8 TB a month |
| GPU | **none**: every model runs on the CPU |
| Operating system image | Ubuntu 24.04 with Docker and Traefik |

## Load over the last 24 hours (30-minute samples)

| | Before 16:00 UTC | After 16:00 UTC |
|---|---|---|
| CPU, average | 0.6 % | 0.7–6 % |
| Memory used | about 1.1 GiB | about 1.5 GiB |
| Disk used | 3.7 GiB | 8.2 GiB |

About 3.5 GB was downloaded at about 16:30 UTC. The disk growth and the download match an
installation of Asble's code, PyTorch and the 3.1 GB base model. Without a shell this cannot be
confirmed.

## Services already running (Docker projects)

| Project | What it is | Ports published on every address |
|---|---|---|
| VPN | OpenVPN Access Server | UDP 1194 (VPN), TCP 44199 (VPN over TCP), TCP 59032 (its admin web page) |
| Traefik | Reverse proxy; host network, ports 80 and 443; Let's Encrypt certificates (HTTP challenge); HTTP redirected to HTTPS; dashboard off | 80, 443 |

Traefik routes only the containers that opt in with labels (`exposedbydefault=false`), and at
the moment none does.

The reverse DNS name of the server's IPv4 address suggests a game server was planned or runs
there. None appears among the Docker projects. If one runs outside Docker, only a shell shows
it: `asble vps audit` lists the listening ports.

## Security observations

* **No provider-level firewall** is attached to the server, and none is defined in the account.
  Whether the guest firewall (ufw or nftables) is on is unknown without a shell.
* **No SSH keys** are registered through the hosting panel, so logins probably use the root
  password.
* **The VPN's admin web page is published on every address**, on a high port.
* **Backups:** the provider takes weekly backups. The latest is from 2026-12-21, the one before
  from 2026-12-14.

These are recommendations only. None was applied, because changing a firewall or another
service needs the owner's decision:

1. Create a provider firewall that accepts SSH, 80/443 and the VPN ports, and nothing else.
   Activating a firewall with no accept rule for SSH locks you out, so add that rule first.
2. Add an SSH key and turn off password logins.
3. Limit who can reach the VPN admin page, through the firewall or the VPN itself.

## What this means for the Asble server

* **CPU only, two cores.** Every profile must run on the CPU. The models that fit and answer at
  a usable speed are small: 0.5–1.5B parameters at bf16, or about 4B at int8. Speeds are
  measured with `asble bench` on the server itself, never assumed from another machine.
* **Memory budget.** The VPN, Traefik and the system use about 1.1 GiB, which leaves about
  6.5 GiB:

  | Profile | Model | Memory needed |
  |---|---|---|
  | Pro | 1.5B, bf16, with its adapter | about 3.5–4 GiB |
  | Max | 4B, int8, 8k context | about 5.5 GiB |

  Because of this the server **never loads two models at once**, checks free memory before
  loading, and its systemd unit caps its memory, so a model cannot push the VPN out.
* **Ports 80 and 443 belong to Traefik.** The Asble server listens on `127.0.0.1` only (port
  8000 by default; the installer first checks the port is free). There are two ways to reach it:
  * **An SSH tunnel** (the default): nothing new is exposed.
  * **HTTPS through the existing Traefik** (opt-in, it needs a domain name): a small container
    carries Traefik labels for one route. Traefik's own configuration is not edited. No Caddy or
    Nginx is installed beside it, because that would fight Traefik for ports 80 and 443.
* **The existing install is kept where it is.** Asble's files stay in `/opt/asble`, and the
  installer never moves or replaces a model it finds.
