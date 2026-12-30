"""The remote client (``asble remote ...``) against a real Asble server on a loopback socket.

The server answers with the suite's tiny random-weight models through the real engine; these
tests check the connection, the key handling and the REMOTE labelling, never answer quality."""

from __future__ import annotations

import contextlib
import io
import json
import socket
import stat
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.remote import (
    RemoteClient,
    RemoteConfig,
    RemoteError,
    RemoteStore,
    check_remote_url,
    route_label,
)
from foundation_model.services.sessions import ConversationStore

HELLO = [{"role": "user", "content": "Say hello."}]


@contextlib.contextmanager
def running_server(home: Home) -> Iterator[str]:
    import uvicorn

    from foundation_model.services.serverctl import uvicorn_config

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    ctx = ServerContext(home, PlatformSettings(port=port, preload=False, location_label="vps"))
    server = uvicorn.Server(uvicorn_config(create_server_app(ctx), "127.0.0.1", port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=15)


@pytest.fixture()
def server_home(tiny_store: Any) -> Home:
    return Home(tiny_store.home, store=tiny_store)


@pytest.fixture()
def laptop(tmp_path: Path) -> Home:
    return Home(tmp_path / "laptop")


@pytest.fixture()
def token(server_home: Home) -> str:
    return KeyStore(server_home.keys_path).create("laptop", ["chat"])[1]


def test_connect_check_chat_and_stream(server_home: Home, laptop: Home, token: str) -> None:
    with running_server(server_home) as url:
        store = RemoteStore(laptop)
        store.add("vps", url, key=token)
        key_file = store.key_path("vps")
        assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
        assert token not in laptop.remotes_path.read_text()  # the URL file never holds the key
        client = store.client()
        assert client.health()["service"] == "asble-server"
        status = client.status()
        assert status["location"] == "vps" and status["key"]["name"] == "laptop"
        assert {"asble-light", "asble-pro", "asble-max", "qwen2.5-1.5b"} <= {m["id"] for m in client.models()}

        answer = client.chat(HELLO, model="qwen2.5-1.5b", max_tokens=4, temperature=0)
        route = answer["asble"]["route"]
        assert route["location"] == "vps" and route["model"] == "qwen2.5-1.5b"
        assert answer["asble"]["model"]["training_status"]  # the server says who trained the weights

        events = list(client.stream_chat(HELLO, model="qwen2.5-1.5b", max_tokens=4, temperature=0))
        assert events[0].kind == "route" and events[-1].kind == "done"
        assert events[-1].data["usage"]["prompt_tokens"] > 0  # the client asks for usage in the stream
        assert route_label(events[0].data, "vps").startswith("REMOTE vps · vps · qwen2.5-1.5b")


def test_cli_ask_labels_the_answer_as_remote(server_home: Home, laptop: Home, token: str,
                                             capsys: pytest.CaptureFixture[str],
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    with running_server(server_home) as url:
        RemoteStore(laptop).add("vps", url, key=token)
        code = dispatch(["remote", "ask", "Say", "hello.", "--model", "qwen2.5-1.5b", "--max-tokens", "4",
                         "--home", str(laptop.root)])
    out, err = capsys.readouterr()
    assert code == 0
    assert "REMOTE vps · vps · qwen2.5-1.5b" in err
    assert "MODEL qwen2.5-1.5b" in err and "SERVER vps (remote)" in err
    assert token not in out + err


def test_cli_ask_json_object_prints_only_the_json(server_home: Home, laptop: Home, token: str,
                                                 capsys: pytest.CaptureFixture[str],
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.generation.streaming import StreamChunk
    from foundation_model.runtime.inference import InferenceRuntime

    asked: dict[str, Any] = {}

    def answer(text: str, finish: str) -> Any:  # the model's answer, scripted (the test model is random)
        def stream(self: Any, prompt_ids: Any, chat_config: Any, **options: Any) -> Iterator[StreamChunk]:
            asked["json_object"] = chat_config.json_object
            yield StreamChunk(text, token_ids=[1], completion_tokens=1, finish_reason=finish)

        return stream

    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    with running_server(server_home) as url:
        RemoteStore(laptop).add("vps", url, key=token)
        command = ["remote", "ask", "Two", "colors", "as", "JSON.", "--json-object", "--model", "qwen2.5-1.5b",
                   "--max-tokens", "8", "--home", str(laptop.root)]
        monkeypatch.setattr(InferenceRuntime, "stream_prepared", answer('{"colors": ["red", ', "length"))
        cut_off = dispatch(command)  # out of tokens inside its object
        cut_out, cut_err = capsys.readouterr()
        monkeypatch.setattr(InferenceRuntime, "stream_prepared", answer('{"colors": ["red", "blue"]}', "stop"))
        code = dispatch(command)
        out, err = capsys.readouterr()
        refused = dispatch([*command[:2], "Two colors.", *command[6:]])  # the question does not ask for JSON
        refused_err = capsys.readouterr().err
    assert cut_off != 0 and "cut off before its JSON object closed" in cut_err
    assert cut_out == '{"colors": ["red",\n'  # what there was (the server trims an answer's ends), still printed
    assert code == 0 and asked["json_object"] is True
    assert out == '{"colors": ["red", "blue"]}\n' and json.loads(out) == {"colors": ["red", "blue"]}
    assert "REMOTE" not in out + err  # nothing but the JSON on stdout, and no route footer
    assert refused != 0 and "needs the messages to ask for JSON" in refused_err


def test_cli_chat_saves_the_conversation_with_its_route(server_home: Home, laptop: Home, token: str,
                                                        capsys: pytest.CaptureFixture[str],
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    lines = iter(["Say hello.", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    with running_server(server_home) as url:
        RemoteStore(laptop).add("vps", url, key=token)
        code = dispatch(["remote", "chat", "--model", "qwen2.5-1.5b", "--max-tokens", "4", "--home", str(laptop.root)])
    out = capsys.readouterr().out
    assert code == 0 and "saved as" in out
    conversations = ConversationStore(laptop)
    [saved] = conversations.list()
    conversation = conversations.get(saved["id"])
    assert [m["role"] for m in conversation.messages] == ["user", "assistant"]
    assert conversation.routes[0]["location"] == "vps"
    assert "## qwen2.5-1.5b (vps)" in conversation.markdown()


def test_cli_chat_resumes_a_saved_conversation(server_home: Home, laptop: Home, token: str,
                                               capsys: pytest.CaptureFixture[str],
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[int] = []
    from foundation_model.services import remote

    real_stream = remote.RemoteClient.stream_chat

    def counting_stream(self: Any, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        sent.append(len(messages))
        return real_stream(self, messages, **kwargs)

    monkeypatch.setattr(remote.RemoteClient, "stream_chat", counting_stream)
    conversations = ConversationStore(laptop)
    with running_server(server_home) as url:
        RemoteStore(laptop).add("vps", url, key=token)
        chat = ["remote", "chat", "--model", "qwen2.5-1.5b", "--max-tokens", "4", "--home", str(laptop.root)]
        for lines in (["Say hello.", "/exit"], ["Something else.", "/exit"]):
            answers = iter(lines)
            monkeypatch.setattr("builtins.input", lambda prompt="", answers=answers: next(answers))
            assert dispatch(chat) == 0
        first = next(c for c in conversations.list() if c["title"] == "Say hello.")
        assert conversations.latest().title == "Something else."  # the one saved most recently
        answers = iter(["And again.", "/exit"])
        monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
        assert dispatch([*chat, "--resume", first["id"]]) == 0
    out = capsys.readouterr().out
    assert f"(continuing {first['id']}, \"Say hello.\": 1 earlier question" in out
    assert "last you: Say hello." in out and f"--resume {first['id']} continues it" in out
    resumed = conversations.get(first["id"])
    assert [m["content"] for m in resumed.messages if m["role"] == "user"] == ["Say hello.", "And again."]
    assert len(resumed.routes) == 2 and sent[-1] == 3  # the earlier question and answer went with the new one
    assert len(conversations.list()) == 2  # no new file
    with pytest.raises(PlatformError, match="is not a conversation id"):
        conversations.get("../../etc/passwd")
    assert dispatch([*chat, "--resume", "not-an-id"]) != 0


def test_cli_chat_opens_the_conversation_chosen_from_the_list(server_home: Home, laptop: Home, token: str,
                                                             capsys: pytest.CaptureFixture[str],
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    conversations = ConversationStore(laptop)
    with running_server(server_home) as url:
        RemoteStore(laptop).add("vps", url, key=token)
        chat = ["remote", "chat", "--model", "qwen2.5-1.5b", "--max-tokens", "4", "--home", str(laptop.root)]
        for lines in (["Say hello.", "/exit"], ["Something else.", "/exit"]):
            answers = iter(lines)
            monkeypatch.setattr("builtins.input", lambda prompt="", answers=answers: next(answers))
            assert dispatch(chat) == 0
        first = next(c for c in conversations.list() if c["title"] == "Say hello.")
        capsys.readouterr()
        answers = iter(["2", "And again.", "/exit"])  # 2: the older of the two, listed second
        monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
        assert dispatch([*chat, "--resume"]) == 0
    out = capsys.readouterr().out
    assert out.index("Something else.") < out.index("Say hello.")  # the most recently saved is listed first
    assert f"(continuing {first['id']}, \"Say hello.\": 1 earlier question" in out
    resumed = conversations.get(first["id"])
    assert [m["content"] for m in resumed.messages if m["role"] == "user"] == ["Say hello.", "And again."]
    assert len(conversations.list()) == 2  # no new file


def test_wrong_key_and_a_stopped_server(server_home: Home, laptop: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("foundation_model.services.remote.time.sleep", lambda seconds: None)
    store = RemoteStore(laptop)
    with running_server(server_home) as url:
        store.add("vps", url, key="asb_not-a-real-key")
        client = store.client()
        assert client.health()["status"] == "ok"  # /health needs no key
        with pytest.raises(RemoteError, match="refused the API key") as refused:
            client.status()
        assert refused.value.status == 401
    with pytest.raises(RemoteError, match="cannot connect"):
        client.health()


def test_a_tunnel_url_needs_no_certificate_files(server_home: Home, laptop: Home, tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    # http:// (127.0.0.1, an SSH tunnel) uses no TLS, so an unreadable certificate setting must not stop it.
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "no-such-bundle.pem"))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    store = RemoteStore(laptop)
    with running_server(server_home) as url:
        store.add("vps", url, key="asb_not-a-real-key")
        assert store.client().health()["status"] == "ok"
    store.add("office", "https://office.example.org", key="asb_office")  # https:// still needs them
    with pytest.raises(RemoteError, match="cannot set up HTTPS"):
        store.client("office").health()
    # Only plain http:// skips them: wss:// is TLS too, and remotes.json is read back without check_remote_url.
    with pytest.raises(RemoteError, match="cannot set up HTTPS"):
        RemoteClient(RemoteConfig(name="ws", url="wss://office.example.org"), "asb_office")._client()


def test_server_urls_must_protect_the_key() -> None:
    assert check_remote_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    assert check_remote_url("https://asble.example.org") == "https://asble.example.org"
    for bad in ("http://203.0.113.5:8000", "https://user:secret@asble.example.org", "https://asble.example.org/v1",
                "ftp://asble.example.org"):
        with pytest.raises(PlatformError):
            check_remote_url(bad)


def test_a_key_from_the_environment_is_not_stored(laptop: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    store = RemoteStore(laptop)
    config = store.add("vps", "https://asble.example.org", key_env="ASBLE_VPS_KEY")
    assert not store.key_path("vps").exists()
    with pytest.raises(PlatformError, match="no API key"):
        store.client()
    monkeypatch.setenv("ASBLE_VPS_KEY", "asb_from-the-environment")
    assert store.key(config) == "asb_from-the-environment"
    store.add("office", "https://office.example.org", key="asb_office")
    store.use("office")
    assert store.selected_name() == "office"
    store.remove("office")
    assert not store.key_path("office").exists() and store.selected_name() == "vps"


def test_an_admin_key_changes_the_server_from_the_client(server_home: Home, laptop: Home, token: str,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    from foundation_model.services.profiles import ProfileStore

    admin = KeyStore(server_home.keys_path).create("owner", ["admin"])[1]
    with running_server(server_home) as url:
        store = RemoteStore(laptop)
        store.add("vps", url, key=token)
        store.add("vps-admin", url, key=admin)
        home = ["--home", str(laptop.root)]
        assert dispatch(["remote", "profile", "use", "max", *home]) == 1  # a chat key may not
        refused = capsys.readouterr().err
        assert "admin scope" in refused and f"asble remote add vps-admin {url} --key-stdin" in refused
        assert dispatch(["remote", "profile", "use", "max", "--server", "vps-admin", *home]) == 0
        assert "default profile is now max" in capsys.readouterr().out
        assert ProfileStore(server_home).selected_name() == "max"
        assert dispatch(["remote", "profile", "list", *home]) == 0  # listing needs only a chat key
        assert "* max" in capsys.readouterr().out
        assert dispatch(["remote", "load", "qwen2.5-1.5b", "--server", "vps-admin", *home]) == 0
        assert "loaded qwen2.5-1.5b" in capsys.readouterr().out
        assert store.client("vps").status()["model"]["model"] == "qwen2.5-1.5b"
        assert dispatch(["remote", "unload", "--server", "vps-admin", *home]) == 0
        assert "unloaded its model" in capsys.readouterr().out
        assert dispatch(["remote", "unload", "--server", "vps-admin", *home]) == 0
        assert "had no model loaded" in capsys.readouterr().out
        assert dispatch(["remote", "logs", "--server", "vps-admin", "--json", *home]) == 0
        events = [e["event"] for e in json.loads(capsys.readouterr().out)]
        assert {"profile_selected", "admin_load", "admin_unload", "scope_denied"} <= set(events)
        assert dispatch(["remote", "profile", "use", "nonexistent", "--server", "vps-admin", *home]) == 1
        assert "nonexistent" in capsys.readouterr().err
