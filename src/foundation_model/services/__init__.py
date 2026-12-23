"""The Asble AI platform: the permanent server, its clients and what they share.

* :mod:`.paths`: where the platform keeps its state, inside ``ASBLE_HOME``;
* :mod:`.keys`, :mod:`.ratelimit`, :mod:`.usage`, :mod:`.audit`: API keys stored as hashes,
  per-key rate limits, the usage ledger and the audit log;
* :mod:`.registry`, :mod:`.manager`: records of the installed models, and the manager that keeps
  at most one of them in memory;
* :mod:`.profiles`, :mod:`.router`, :mod:`.providers`: the Light, Pro and Max profiles, the
  rule-based router and the external providers it may use (off by default);
* :mod:`.api`, :mod:`.serverctl`: the server's HTTP API and how it is started;
* :mod:`.remote`, :mod:`.sessions`: the client that talks to a server, and its saved conversations;
* :mod:`.hub`: Hugging Face model discovery;
* :mod:`.memory`: the owner's documents, searched with BM25;
* :mod:`.storage`: the storage manifest, weight verification, backups and restore;
* :mod:`.training_status`: a read-only view of the training lock, runs and results;
* :mod:`.monitor`, :mod:`.plugins`, :mod:`.security`, :mod:`.vps`: monitoring, plugins (trusted
  only), security checks and the read-only server audit.

Importing this package starts nothing, loads no model and opens no connection.
"""

__all__: list[str] = []
