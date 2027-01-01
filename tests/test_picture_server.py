"""The picture store as a process: its settings, when it refuses to start, health, the sweep, how it stops."""

from __future__ import annotations

import io
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import grpc
import pytest
from app.picture_store import server as server_module
from app.picture_store.bucket import s3_client
from app.picture_store.config import ConfigError, Settings
from app.picture_store.v1 import pictures_pb2 as pb
from app.picture_store.v1 import pictures_pb2_grpc as pb_grpc
from app.pictures import Limits, PictureStepFault
from app.telemetry import Logger, use_logger
from botocore.awsrequest import AWSResponse
from PIL import Image

from picture_fakes import ALPHA, BETA, FakeStep, as_caller, wait_until


@pytest.fixture()
def lines() -> Iterator[list[str]]:
    written: list[str] = []
    before = use_logger(Logger(service="picture-store", sink=written.append))
    yield written
    use_logger(before)


def blank_png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (4, 4)).save(out, "PNG")
    return out.getvalue()


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class Mounted:
    """The folders as a deployment mounts them: one settings file and one key file per tenant."""

    def __init__(self, root: Path) -> None:
        self.tenants = root / "tenants"
        self.keys = root / "keys"
        self.tenants.mkdir()
        self.keys.mkdir()
        self.env = {
            "PICTURES_REPLICAS": "1",
            "PICTURES_TENANTS_DIR": str(self.tenants),
            "PICTURES_PORT": str(free_port()),
            "PICTURES_HEALTH_PORT": str(free_port()),
        }

    def key(self, name: str, mode: int = 0o440, **changed: Any) -> Path:
        path = self.keys / f"{name}.json"
        given = {
            "access_key": f"PLANTED-{name}",
            "secret_key": f"PLANTED-hidden-{name}",
            **changed,
        }
        path.write_text(json.dumps(given))
        path.chmod(mode)
        return path

    def tenant(self, name: str, identity: str, **changed: Any) -> Path:
        given = {
            "identities": [identity],
            "endpoint_url": "https://storage.test",
            "region": "nowhere",
            "bucket": f"made-up-{name}",
            "key_file": str(self.keys / f"{name}.json"),
            "decoder_socket": f"/run/pictures/{name}/decoder.sock",
            **changed,
        }
        path = self.tenants / f"{name}.json"
        path.write_text(json.dumps({k: v for k, v in given.items() if v is not None}))
        return path

    def settings(self) -> Settings:
        return Settings.from_env(self.env)


@pytest.fixture()
def one(tmp_path: Path) -> Mounted:
    """One tenant, as at first."""
    mounted = Mounted(tmp_path)
    mounted.key("alpha")
    mounted.tenant("alpha", ALPHA)
    return mounted


@pytest.fixture()
def two(one: Mounted) -> Mounted:
    one.key("alpha-x")
    one.tenant("alpha-x", BETA)
    return one


def refused(mounted: Mounted, match: str) -> None:
    with pytest.raises(ConfigError, match=match) as caught:
        mounted.settings()
    assert "PLANTED" not in str(caught.value)


# --- settings -----------------------------------------------------------------------------------


def test_a_second_tenant_is_two_more_files(one: Mounted) -> None:
    assert [t.name for t in one.settings().tenants] == ["alpha"]
    one.key("alpha-x")
    one.tenant("alpha-x", BETA)
    settings = one.settings()
    first, second = settings.tenants
    assert (first.name, first.identities, first.bucket) == ("alpha", (ALPHA,), "made-up-alpha")
    assert (second.name, second.identities, second.bucket) == (
        "alpha-x",
        (BETA,),
        "made-up-alpha-x",
    )
    assert (first.access_key, second.access_key) == ("PLANTED-alpha", "PLANTED-alpha-x")
    assert "PLANTED" not in repr(settings)


def test_the_ports_have_defaults(one: Mounted) -> None:
    del one.env["PICTURES_PORT"], one.env["PICTURES_HEALTH_PORT"]
    settings = one.settings()
    assert (settings.port, settings.health_port) == (50051, 8081)


def test_the_folder_of_a_mounted_config_has_links_of_its_own(one: Mounted) -> None:
    (one.tenants / "..data").mkdir()
    assert len(one.settings().tenants) == 1


@pytest.mark.parametrize("replicas", [None, "", "0", "2", "10", "1.0", "one", "-1"])
def test_more_than_one_replica_or_no_word_about_it_is_refused(
    one: Mounted, replicas: str | None
) -> None:
    del one.env["PICTURES_REPLICAS"]
    if replicas is not None:
        one.env["PICTURES_REPLICAS"] = replicas
    refused(one, "PICTURES_REPLICAS")


def test_an_empty_map_is_refused(one: Mounted) -> None:
    (one.tenants / "alpha.json").unlink()
    refused(one, "no tenant")


def test_a_missing_variable_is_named(one: Mounted) -> None:
    one.env["PICTURES_TENANTS_DIR"] = " "
    refused(one, "PICTURES_TENANTS_DIR")


def test_a_folder_that_is_not_there_is_refused(one: Mounted) -> None:
    one.env["PICTURES_TENANTS_DIR"] = str(one.tenants / "nowhere")
    refused(one, "PICTURES_TENANTS_DIR")


def test_two_tenants_on_one_bucket_are_refused(two: Mounted) -> None:
    two.tenant("alpha-x", BETA, bucket="made-up-alpha", endpoint_url="https://other.test")
    refused(two, "alpha and alpha-x share a bucket")


def test_two_tenants_on_one_key_file_are_refused(two: Mounted) -> None:
    two.tenant("alpha-x", BETA, key_file=str(two.keys / "alpha.json"))
    refused(two, "alpha and alpha-x share a key")


def test_one_key_copied_into_two_files_is_refused(two: Mounted) -> None:
    (two.keys / "alpha-x.json").unlink()
    two.key("alpha-x", access_key="PLANTED-alpha")
    refused(two, "alpha and alpha-x share a key")


@pytest.mark.parametrize("half", ["access_key", "secret_key"])
def test_half_a_key_in_common_is_a_shared_key(two: Mounted, half: str) -> None:
    given = json.loads((two.keys / "alpha.json").read_text())
    (two.keys / "alpha-x.json").unlink()
    two.key("alpha-x", **{half: given[half]})
    refused(two, "alpha and alpha-x share a key")


@pytest.mark.parametrize("half", ["access_key", "secret_key"])
@pytest.mark.parametrize("spelling", ["{} ", " {}", "{}\n", "{}\u00a0", "a {}", "{}\x00"])
def test_a_key_with_a_blank_in_it_is_refused(one: Mounted, half: str, spelling: str) -> None:
    (one.keys / "alpha.json").unlink()
    one.key("alpha", **{half: spelling.format("PLANTED-alpha")})
    refused(one, half)


@pytest.mark.parametrize("port", ["", ":9443"])
def test_an_endpoint_that_names_a_tenants_bucket_is_refused(two: Mounted, port: str) -> None:
    two.tenant("alpha-x", BETA, endpoint_url=f"https://made-up-alpha.storage.test{port}")
    refused(two, "alpha-x: endpoint_url names the bucket of alpha$")


def test_an_endpoint_may_have_a_port(one: Mounted) -> None:
    one.tenant("alpha", ALPHA, endpoint_url="https://storage.test:9443")
    assert one.settings().tenants[0].endpoint_url == "https://storage.test:9443"


@pytest.mark.parametrize(
    "path", ["alpha/decoder.sock", "alpha//decoder.sock", "x/../alpha/decoder.sock"]
)
def test_two_tenants_on_one_decoder_are_refused(two: Mounted, path: str) -> None:
    two.tenant("alpha-x", BETA, decoder_socket=f"/run/pictures/{path}")
    refused(two, "alpha and alpha-x share a decoder|alpha-x.json: decoder_socket")


def test_one_identity_for_two_tenants_is_refused(two: Mounted) -> None:
    two.tenant("alpha-x", ALPHA)
    refused(two, "alpha and alpha-x share an identity")


@pytest.mark.parametrize("mode", [0o444, 0o644, 0o441, 0o442, 0o460, 0o666])
def test_a_key_file_open_to_others_is_refused(one: Mounted, mode: int) -> None:
    (one.keys / "alpha.json").chmod(mode)
    refused(one, "others")


@pytest.mark.parametrize("mode", [0o400, 0o440, 0o600, 0o640])
def test_a_key_file_for_its_owner_and_group_is_fine(one: Mounted, mode: int) -> None:
    (one.keys / "alpha.json").chmod(mode)
    assert len(one.settings().tenants) == 1


@pytest.mark.parametrize(
    "changed",
    [
        {"identities": []},
        {"identities": ALPHA},
        {"identities": [1]},
        {"identities": [""]},
        {"identities": ["*"]},
        {"identities": ["*.alpha.test"]},
        {"identities": ["alpha"]},
        {"identities": [ALPHA.upper()]},
        {"identities": [f"{ALPHA} "]},
        {"identities": [f"{ALPHA}\n"]},
        {"identities": [f"{ALPHA},{BETA}"]},
        {"identities": ["a." * 127 + "ab"]},
        {"identities": [ALPHA, ALPHA]},
        {"identities": None},
        {"endpoint_url": "http://storage.test"},
        {"endpoint_url": ""},
        {"endpoint_url": "https://"},
        {"endpoint_url": "https://storage.test/"},
        {"endpoint_url": "https://storage.test/made-up"},
        {"endpoint_url": "https://a:b@storage.test"},
        {"endpoint_url": "https://storage.test?x=1"},
        {"endpoint_url": "https://storage.test#x"},
        {"endpoint_url": "https://Storage.test"},
        {"endpoint_url": "https://storage.test\n"},
        {"endpoint_url": "https://storage.test:0x"},
        {"region": 1},
        {"region": None},
        {"bucket": "Made-Up"},
        {"bucket": "a/b"},
        {"key_file": "/nowhere/key.json"},
        {"key_file": None},
        {"decoder_socket": None},
        {"decoder_socket": "decoder.sock"},
        {"decoder_socket": "/run/../run/decoder.sock"},
        {"replicas": 2},
    ],
)
def test_a_tenants_file_that_is_not_exact_is_refused(one: Mounted, changed: dict[str, Any]) -> None:
    one.tenant("alpha", ALPHA, **changed)
    refused(one, "alpha")


@pytest.mark.parametrize("name", ["alpha.yaml", "Alpha.json", "a b.json", ".json.json", "-a.json"])
def test_a_file_whose_name_is_no_tenant_is_refused(one: Mounted, name: str) -> None:
    (one.tenants / "alpha.json").rename(one.tenants / name.replace(".json.json", "a..json"))
    refused(one, "<tenant>.json")


@pytest.mark.parametrize("text", ["", "[]", "{", '{"bucket": "a", "bucket": "b"}', "\xff"])
def test_a_tenants_file_that_is_no_object_is_refused(one: Mounted, text: str) -> None:
    (one.tenants / "alpha.json").write_text(text, encoding="latin-1")
    refused(one, "alpha.json")


@pytest.mark.parametrize("changed", [{"access_key": ""}, {"secret_key": 5}, {"more": "x"}])
def test_a_key_file_that_is_not_exact_is_refused(one: Mounted, changed: dict[str, Any]) -> None:
    (one.keys / "alpha.json").unlink()
    one.key("alpha", **changed)
    refused(one, "key_file")


@pytest.mark.parametrize("port", ["0", "x", "70000", ""])
def test_a_port_must_be_one(one: Mounted, port: str) -> None:
    one.env["PICTURES_HEALTH_PORT"] = port
    refused(one, "PICTURES_HEALTH_PORT")


def test_health_has_a_port_of_its_own(one: Mounted) -> None:
    one.env["PICTURES_HEALTH_PORT"] = one.env["PICTURES_PORT"]
    refused(one, "PICTURES_HEALTH_PORT")


# --- the S3 client --------------------------------------------------------------------------------


def test_an_upload_asks_nothing_special_of_the_provider(one: Mounted) -> None:
    """No ACL (the object is the uploader's own, private by default), no checksum trailer, no wait of a minute."""
    client = s3_client(one.settings().tenants[0])
    sent: list[Any] = []

    def answer(request: Any, **_: Any) -> AWSResponse:
        sent.append(request)

        class Raw(io.BytesIO):
            def stream(self, **_: Any) -> Iterator[bytes]:
                yield b""

        return AWSResponse(request.url, 200, {}, Raw())

    client.meta.events.register("before-send.s3", answer)
    client.put_object(Bucket="b", Key="t/i/webp-512", Body=b"x", ContentType="image/webp")
    names = {name.lower() for name in sent[0].headers}
    assert not {n for n in names if "acl" in n or "checksum" in n or "trailer" in n}
    assert "content-encoding" not in names
    config = client.meta.config
    assert config.connect_timeout <= 5 and config.read_timeout <= 15
    assert config.retries["total_max_attempts"] == 2
    assert config.response_checksum_validation == "when_required"


# --- the process ----------------------------------------------------------------------------------


class NoPictures:
    """An empty bucket."""

    def __init__(self) -> None:
        self.listed = threading.Event()
        self.error: Exception | None = None

    def list_objects_v2(self, **_: Any) -> dict[str, Any]:
        self.listed.set()
        if self.error is not None:
            raise self.error
        return {"IsTruncated": False}


class Clients:
    """One made-up client per tenant, instead of ``s3_client``."""

    def __init__(self) -> None:
        self.of = {"alpha": NoPictures(), "alpha-x": NoPictures()}

    def __call__(self, tenant: Any) -> NoPictures:
        return self.of[tenant.name]


def health(mounted: Mounted, path: str = "/healthz") -> int:
    port = mounted.env["PICTURES_HEALTH_PORT"]
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as answer:
            return int(answer.status)
    except urllib.error.HTTPError as error:
        error.close()
        return error.code


def start(
    mounted: Mounted, clients: Clients, decoder: Any = lambda path: FakeStep(), **options: Any
) -> server_module.Running:
    return server_module.start(mounted.settings(), connect=clients, decoder=decoder, **options)


def test_each_tenant_gets_the_decoder_of_its_own_file(two: Mounted, lines: list[str]) -> None:
    asked: list[str] = []
    running = start(two, Clients(), decoder=lambda path: asked.append(path) or FakeStep())
    running.stop(grace=1)
    assert asked == ["/run/pictures/alpha/decoder.sock", "/run/pictures/alpha-x/decoder.sock"]
    made = {store.tenant: store._make for store in running._stores}
    assert made["alpha"] is not made["alpha-x"]


def test_the_real_decoder_client_is_given_that_path(monkeypatch: Any) -> None:
    said = server_module.decoder_at("/nowhere/decoder.sock")
    with pytest.raises(PictureStepFault, match="not reachable"):
        said(blank_png(), limits=Limits(), cancel=None)


def test_a_third_tenant_comes_and_goes_by_its_two_files_alone(
    two: Mounted, lines: list[str]
) -> None:
    guest = "acceptance.guest.serviceaccount.identity.linkerd.mesh.test"
    clients = Clients()
    clients.of["guest"] = NoPictures()

    def who_is_served() -> dict[str, str]:
        # With the decoders' real client: no socket is there, and that is no reason not to start.
        running = server_module.start(two.settings(), connect=clients)
        try:
            served = {}
            with grpc.insecure_channel(f"127.0.0.1:{two.env['PICTURES_PORT']}") as channel:
                stub = pb_grpc.PictureStoreServiceStub(channel)
                for who in (ALPHA, BETA, guest):
                    try:
                        request = pb.ListPicturesRequest()
                        stub.ListPictures(request, metadata=as_caller(who), timeout=5)
                        served[who] = "OK"
                    except grpc.RpcError as error:
                        served[who] = error.details()
            return served
        finally:
            running.stop(grace=1)

    before = {ALPHA: "OK", BETA: "OK", guest: "PERMISSION_DENIED"}
    assert who_is_served() == before
    two.key("guest")
    two.tenant("guest", guest)
    assert who_is_served() == {ALPHA: "OK", BETA: "OK", guest: "OK"}
    (two.tenants / "guest.json").unlink()
    (two.keys / "guest.json").unlink()
    assert who_is_served() == before


def test_it_serves_both_tenants_answers_health_and_sweeps_at_once(
    two: Mounted, lines: list[str]
) -> None:
    clients = Clients()
    running = start(two, clients)
    try:
        assert all(client.listed.wait(5) for client in clients.of.values())
        with grpc.insecure_channel(f"127.0.0.1:{two.env['PICTURES_PORT']}") as channel:
            stub = pb_grpc.PictureStoreServiceStub(channel)
            for who in (ALPHA, BETA):
                request = pb.ListPicturesRequest()
                answer = stub.ListPictures(request, metadata=as_caller(who), timeout=5)
                assert list(answer.picture_ids) == []
        assert health(two) == 200
        assert health(two, "/other") == 404
    finally:
        running.stop(grace=1)
    with pytest.raises(OSError):
        health(two)
    assert not running.sweeper.is_alive()
    events = [json.loads(line)["event"] for line in lines]
    assert events.count("app.counters") >= 2, "the counters are written once more at the end"


def test_health_says_no_while_it_stops(one: Mounted, lines: list[str]) -> None:
    clients = Clients()
    running = start(one, clients)
    hold = threading.Event()

    def sending() -> Iterator[Any]:
        hold.wait(10)
        yield pb.PutPictureRequest()

    try:
        with grpc.insecure_channel(f"127.0.0.1:{one.env['PICTURES_PORT']}") as channel:
            stub = pb_grpc.PictureStoreServiceStub(channel)
            call = stub.PutPicture.future(sending(), metadata=as_caller(ALPHA), timeout=9)
            time.sleep(0.2)
            stopping = threading.Thread(target=running.stop, kwargs={"grace": 5})
            stopping.start()
            wait_until(lambda: health(one) == 503)
            hold.set()
            # The call that was running gets its answer.
            assert call.exception(timeout=5).details() == "MALFORMED_REQUEST"
            stopping.join(5)
    finally:
        hold.set()


def test_the_sweep_repeats_and_one_tenants_trouble_is_not_the_others(
    two: Mounted, lines: list[str]
) -> None:
    clients = Clients()
    clients.of["alpha"].error = RuntimeError("PLANTED")
    running = start(two, clients, sweep_every=0.05)
    try:
        for _ in range(3):
            for client in clients.of.values():
                client.listed.clear()
                assert client.listed.wait(5)
    finally:
        running.stop(grace=1)
    failed = [json.loads(line) for line in lines if '"app.sweep_failed"' in line]
    assert {entry["tenant"] for entry in failed} == {"alpha"}
    assert "PLANTED" not in "".join(lines)


def test_the_sweep_is_hourly() -> None:
    assert server_module.SWEEP_EVERY == 3600


@pytest.mark.parametrize("taken", ["PICTURES_PORT", "PICTURES_HEALTH_PORT"])
def test_a_port_that_is_taken_is_an_error(one: Mounted, lines: list[str], taken: str) -> None:
    running = start(one, Clients())
    try:
        for name in ("PICTURES_PORT", "PICTURES_HEALTH_PORT"):
            if name != taken:
                one.env[name] = str(free_port())
        with pytest.raises((RuntimeError, OSError)):
            start(one, Clients())
    finally:
        running.stop(grace=1)


def test_wrong_settings_end_the_process_loudly(
    one: Mounted, capsys: pytest.CaptureFixture[str], lines: list[str]
) -> None:
    code = server_module.main({**one.env, "PICTURES_REPLICAS": "2"}, wait=lambda: None)
    entry = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert code == 2
    assert (entry["level"], entry["event"]) == ("error", "app.refused_to_start")
    assert "PICTURES_REPLICAS" in entry["msg"]


def test_a_taken_port_ends_the_process_loudly(
    one: Mounted, capsys: pytest.CaptureFixture[str], lines: list[str], monkeypatch: Any
) -> None:
    monkeypatch.setattr(server_module, "s3_client", Clients())
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", int(one.env["PICTURES_HEALTH_PORT"])))
        taken.listen()
        assert server_module.main(one.env, wait=lambda: None) == 2
    entry = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert entry["event"] == "app.refused_to_start" and "port" in entry["msg"]


def test_main_runs_until_it_is_told_to_stop(
    one: Mounted,
    capsys: pytest.CaptureFixture[str],
    lines: list[str],
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(server_module, "s3_client", Clients())
    during: list[int] = []
    code = server_module.main(
        {**one.env, "LOG_LEVEL": "debug"}, wait=lambda: during.append(health(one))
    )
    out = capsys.readouterr().out
    assert (code, during) == (0, [200])
    entries = [json.loads(line) for line in out.splitlines()]
    assert entries[0]["event"] == "app.started" and entries[-1]["event"] == "app.stopped"
    assert entries[0]["tenants"] == "alpha"
    assert "PLANTED" not in out
    # At debug the storage client would write headers and bodies.
    for name in ("botocore", "boto3", "urllib3"):
        assert logging.getLogger(name).getEffectiveLevel() >= logging.WARNING


KEEPS = """
import sys, threading
from pathlib import Path
from app.picture_store import server

def resident():
    lines = Path("/proc/self/status").read_text().splitlines()
    return next(int(line.split()[1]) // 1024 for line in lines if line.startswith("VmRSS"))

if sys.argv[1] == "main":
    server.main({}, wait=lambda: None)
def a_call():
    for _ in range(2):  # the first one freed is what raises glibc's own threshold
        together.wait()
        file = b"x" * (12 << 20)
        together.wait()
        del file
    done.wait()
    end.wait()

before, calls = resident(), 8
together, done, end = (threading.Barrier(n) for n in (calls, calls + 1, calls + 1))
for _ in range(calls):
    threading.Thread(target=a_call).start()
done.wait()
print(resident() - before, flush=True)
end.wait()
"""


@pytest.mark.skipif(sys.platform != "linux", reason="glibc only")
def test_a_freed_picture_goes_back_to_the_system(tmp_path: Path) -> None:
    def kept(how: str) -> int:
        env = {"PYTHONPATH": str(Path(__file__).parents[1]), "PATH": "/usr/bin:/bin"}
        run = subprocess.run(
            [sys.executable, "-c", KEEPS, how], capture_output=True, text=True, timeout=25, env=env
        )
        return int(run.stdout.splitlines()[-1])

    assert kept("nothing") > 60, "the control: without it, glibc keeps them"
    assert kept("main") < 20


def test_a_signal_ends_the_wait() -> None:
    kept = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGTERM)).start()
        began = time.monotonic()
        server_module.wait_for_signal()
        assert time.monotonic() - began < 5
    finally:
        for number, handler in kept.items():
            signal.signal(number, handler)
