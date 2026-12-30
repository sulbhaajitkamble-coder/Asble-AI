"""HTTP API (no model loaded) and `fm` CLI tests.  The server is exercised in-process only."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from foundation_model.cli import main
from foundation_model.core.errors import ConfigError, UnsafeOperationError
from foundation_model.runtime.inference import NOT_LOADED_MESSAGE, InferenceRuntime
from foundation_model.serving import ServerSettings
from foundation_model.serving.app import SECURITY_HEADERS, create_app
from foundation_model.tokenizer import ByteLevelTokenizer

LOCAL = "http://localhost"  # loopback Host header, as a local client sends


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(InferenceRuntime.without_model(ByteLevelTokenizer())), base_url=LOCAL)


def test_health_and_models_report_no_model(client: TestClient) -> None:
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["model_loaded"] is False
    models = client.get("/v1/models").json()
    assert models["data"] == []
    status = client.get("/v1/status").json()
    assert status["runtime"]["model_loaded"] is False
    assert status["runtime"]["warning"] == NOT_LOADED_MESSAGE


def test_tokenize_roundtrip(client: TestClient) -> None:
    text = "नमस्ते 🎉 hello"
    ids = client.post("/v1/tokenize", json={"text": text, "add_special_tokens": False}).json()["tokens"]
    assert client.post("/v1/detokenize", json={"tokens": ids}).json()["text"] == text


@pytest.mark.parametrize("path,body", [
    ("/v1/completions", {"model": "fm", "prompt": "hi"}),
    ("/v1/chat/completions", {"model": "fm", "messages": [{"role": "user", "content": "hi"}]}),
])
def test_generation_refused_without_model(client: TestClient, path: str, body: dict) -> None:
    response = client.post(path, json=body)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_not_loaded"


def test_request_limits_and_validation(client: TestClient) -> None:
    assert client.post("/v1/tokenize", content=b"x" * (2 * 1024 * 1024),
                       headers={"content-type": "application/json"}).status_code == 413
    assert client.post("/v1/tokenize", json={"text": "bad\x00"}).status_code == 400
    assert client.post("/v1/detokenize", json={"tokens": [10**6]}).status_code == 400
    assert client.post("/v1/tokenize", json={"text": "x", "unexpected": 1}).status_code == 400
    response = client.get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"


def test_every_kind_of_response_carries_the_security_headers_once() -> None:
    app = create_app(InferenceRuntime.without_model(ByteLevelTokenizer()))

    def boom() -> None:
        raise RuntimeError("something unexpected")

    app.add_api_route("/test-only/boom", boom)
    client = TestClient(app, base_url=LOCAL, raise_server_exceptions=False)
    responses = [client.get("/health"), client.get("/no/such/path"),
                 client.post("/v1/tokenize", json={"text": "x", "unexpected": 1}),
                 client.post("/v1/tokenize", content=b"x" * (2 * 1024 * 1024),
                             headers={"content-type": "application/json"}),
                 client.get("/health", headers={"host": "unknown.example"}),
                 client.get("/test-only/boom")]
    assert [r.status_code for r in responses] == [200, 404, 400, 413, 400, 500]
    for response in responses:
        for name, value in SECURITY_HEADERS.items():
            assert response.headers.get_list(name) == [value], (response.request.url.path, name)


def test_api_key_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FM_TEST_API_KEY", "k" * 40)  # synthetic key for this test only
    settings = ServerSettings(api_key_env="FM_TEST_API_KEY", require_auth=True)
    client = TestClient(create_app(InferenceRuntime.without_model(ByteLevelTokenizer()), settings), base_url=LOCAL)
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer " + "k" * 40}).status_code == 200
    assert client.get("/health").status_code == 200  # liveness stays open


def test_authentication_cannot_be_disabled_beyond_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FM_API_KEY", raising=False)
    for host in ("0.0.0.0", "192.168.1.10", "::"):
        with pytest.raises(UnsafeOperationError, match="only allowed on a loopback address"):
            ServerSettings(host=host, require_auth=False).validate()
        with pytest.raises(UnsafeOperationError, match="authentication is required"):
            ServerSettings(host=host).validate()  # no key set: refused rather than served openly
    ServerSettings(host="127.0.0.1", require_auth=False).validate()  # local development stays possible


def test_loopback_server_rejects_foreign_host_headers() -> None:
    """DNS-rebinding defence: a page on evil.example resolved to 127.0.0.1 must not reach the API."""
    client = TestClient(create_app(InferenceRuntime.without_model(ByteLevelTokenizer())), base_url=LOCAL)
    for host in ("localhost:8000", "LOCALHOST", "127.0.0.1:8000", "[::1]:8000"):
        assert client.get("/v1/models", headers={"Host": host}).status_code == 200, host
    for host in ("evil.example", "evil.example:8000", "localhost.evil.example", "127.0.0.1.nip.io", ""):
        response = client.get("/v1/models", headers={"Host": host})
        assert response.status_code == 400, host
        assert response.json()["error"]["code"] == "invalid_host"
    assert client.get("/health", headers={"Host": "evil.example"}).status_code == 400


def test_allowed_hosts_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FM_TEST_API_KEY", "k" * 40)  # synthetic key for this test only
    auth = {"Authorization": "Bearer " + "k" * 40}
    settings = ServerSettings(host="0.0.0.0", api_key_env="FM_TEST_API_KEY", allowed_hosts=["api.internal"])
    client = TestClient(create_app(InferenceRuntime.without_model(ByteLevelTokenizer()), settings), base_url=LOCAL)
    assert client.get("/v1/models", headers={"Host": "api.internal:8000", **auth}).status_code == 200
    assert client.get("/v1/models", headers={"Host": "other.internal", **auth}).status_code == 400
    # Bound beyond loopback with no list: any Host, but the API key is always required.
    open_settings = ServerSettings(host="0.0.0.0", api_key_env="FM_TEST_API_KEY")
    assert open_settings.effective_allowed_hosts() == ["*"]
    client = TestClient(create_app(InferenceRuntime.without_model(ByteLevelTokenizer()), open_settings), base_url=LOCAL)
    assert client.get("/v1/models", headers={"Host": "10.0.0.5"}).status_code == 401
    assert client.get("/v1/models", headers={"Host": "10.0.0.5", **auth}).status_code == 200
    with pytest.raises(UnsafeOperationError, match="rebinding"):
        ServerSettings(allowed_hosts=["*"]).validate()
    with pytest.raises(ConfigError, match="allowed_hosts"):
        ServerSettings(allowed_hosts=["http://api.internal"]).validate()


def test_non_loopback_bind_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FM_API_KEY", raising=False)
    with pytest.raises(UnsafeOperationError):
        ServerSettings(host="0.0.0.0").validate()
    assert ServerSettings().is_loopback and not ServerSettings().auth_required


# ------------------------------------------------------------------ CLI


def test_cli_info_reports_locks(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["safety_flags"] == {name: False for name in info["safety_flags"]}
    assert info["training_runs_started"] == 0


def test_cli_params_does_not_allocate(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["params", "--model", "scalable"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["profiles"][0]["parameters"] == 8_030_269_440
    assert "nothing was allocated" in out["note"]


def test_cli_tokenize(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["tokenize", "--no-special", "hi"]) == 0
    assert json.loads(capsys.readouterr().out)["ids"] == [64 + ord("h"), 64 + ord("i")]


def test_cli_generate_requires_explicit_weights_choice(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["generate", "hello"]) != 0
    assert "--checkpoint" in capsys.readouterr().err


def test_cli_data_download_does_not_exist() -> None:
    with pytest.raises(SystemExit):
        main(["data", "download", "https://example.com/x"])
