"""Every GitHub workflow in this repository uses fixed versions.

- Each `uses:` names a full commit, with its release as a comment on the same
  line (Dependabot updates both).
- A job's container and service images, the image that builds ours and the images
  handed to a build are named by digest. So is the syntax image of a Dockerfile.
- Each file says at the top what its token may do.
- The scan action installs one fixed scanner version.
- Only the files in MAY_CACHE may use an Actions cache, and those can publish
  nothing: no write permission, no secret but the workflow's own token.
- A file these rules cannot read fails, so nothing is skipped in silence.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"

MAY_CACHE = {"build.yml", "codeql.yml"}

SCANNER = "aquasecurity/trivy-action"

# The actions a workflow outside MAY_CACHE may use, each with the input that
# turns its default cache off (None: it has no cache of its own). For a new
# action, read its action.yml first and then add it here.
CACHE_SWITCH: dict[str, str | None] = {
    "actions/checkout": None,
    "docker/build-push-action": None,
    "docker/login-action": None,
    "docker/metadata-action": None,
    "docker/setup-buildx-action": "cache-binary",
    "github/codeql-action/upload-sarif": None,
    SCANNER: "cache",
}

CACHE_IN_COMMAND = re.compile(r"--cache-(from|to)\b|\btype=gha\b")
IMAGE = r"[^@\s]+@sha256:[0-9a-f]{64}"


class Unreadable(Exception):
    """The file does not have the shape these rules read."""


def _load(text: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The workflow and all its steps; a job that calls a workflow is one step."""
    try:
        # BaseLoader keeps every scalar a string, as the runner hands it to an action.
        doc = yaml.load(text, Loader=yaml.BaseLoader)
    except yaml.YAMLError as exc:
        raise Unreadable(f"not valid YAML: {exc}") from exc
    jobs = doc.get("jobs") if isinstance(doc, dict) else None
    if not isinstance(jobs, dict) or not jobs:
        raise Unreadable("no jobs")
    steps: list[dict[str, Any]] = []
    for job_id, job in jobs.items():
        found = [job] if isinstance(job, dict) and "uses" in job else None
        if found is None:
            found = job.get("steps") if isinstance(job, dict) else None
        if not isinstance(found, list) or not found:
            raise Unreadable(f"job {job_id} has no steps")
        for step in found:
            if not isinstance(step, dict) or ("uses" in step) == ("run" in step):
                raise Unreadable(f"job {job_id} has a step without one of uses or run")
            if not isinstance(step.get("with") or {}, dict):
                raise Unreadable(f"job {job_id} has a step whose inputs are not a mapping")
            steps.append(step)
    return doc, steps


def _action(step: dict[str, Any]) -> str:
    return str(step.get("uses", "")).split("@")[0].lower()


def _inputs(step: dict[str, Any]) -> dict[str, str]:
    return {key.lower(): str(value).strip() for key, value in (step.get("with") or {}).items()}


def _pin_problems(text: str, step: dict[str, Any]) -> list[str]:
    ref = str(step["uses"])
    if ref.startswith("./.github/workflows/"):
        return []  # same commit as this file, and read by this test
    if not re.fullmatch(rf"[\w.-]+(/[\w.-]+)+@[0-9a-f]{{40}}|docker://{IMAGE}", ref):
        return [f"unpinned: {ref}"]
    pinned = re.compile(rf"uses: {re.escape(ref)} # v\d+\.\d+\.\d+$")
    lines = [line for line in text.splitlines() if ref in line]
    if lines and all(pinned.search(line) for line in lines):
        return []
    return [f"no release comment: {ref}"]


def _image_problems(job: dict[str, Any]) -> list[str]:
    services = job.get("services") or {}
    if not isinstance(services, dict):
        return [f"image not by digest: services {services}"]
    images = [*services.values(), *([job["container"]] if "container" in job else [])]
    names = [image.get("image") if isinstance(image, dict) else image for image in images]
    return [f"image not by digest: {n}" for n in names if not re.fullmatch(IMAGE, str(n))]


def _build_problems(step: dict[str, Any]) -> list[str]:
    inputs = _inputs(step)
    found: list[str] = []
    if _action(step) == "docker/setup-buildx-action":
        images = re.findall(r"^\s*image=(.*)$", inputs.get("driver-opts", ""), re.MULTILINE)
        if not images or not all(re.fullmatch(IMAGE, image.strip()) for image in images):
            found.append("builder image not by digest")
    for line in inputs.get("build-contexts", "").splitlines():
        source = line.partition("=")[2].strip()
        if not re.fullmatch(rf"docker-image://{IMAGE}|\.[^:@$]*", source):
            found.append(f"build context not fixed: {line}")
    return found


def _cache_problems(step: dict[str, Any]) -> list[str]:
    if "run" in step:
        return ["cache in a command"] if CACHE_IN_COMMAND.search(str(step["run"])) else []
    action, inputs = _action(step), _inputs(step)
    if action not in CACHE_SWITCH:
        return [f"cache behaviour of {action} not known, see CACHE_SWITCH"]
    problems = [
        f"cache: {action} sets {key}"
        for key, value in inputs.items()
        if "cache" in key and not key.startswith("no-cache") and value.lower() != "false"
    ]
    switch = CACHE_SWITCH[action]
    if switch and switch not in inputs:
        problems.append(f"cache: {action} needs {switch}: false")
    return problems


def _strings(node: Any) -> Iterator[str]:
    """Every key and every value below a node."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)
    else:
        yield str(node)


def _could_publish(doc: dict[str, Any]) -> list[str]:
    """What a file that may cache must not have."""
    found: list[str] = []
    for holder in [doc, *doc["jobs"].values()]:
        granted = holder.get("permissions")
        scopes = granted if isinstance(granted, dict) else {"permissions": granted}
        found += [
            f"may cache, but can write: {scope}"
            for scope, level in scopes.items()
            if level in ("write", "write-all") and scope != "security-events"
        ]
    for text in _strings(doc):
        rest = text.replace("secrets.GITHUB_TOKEN", "")
        if text == "secrets" or ("${{" in text and re.search(r"\bsecrets\b", rest, re.IGNORECASE)):
            found.append(f"may cache, but holds a secret: {text}")
    return found


def problems(text: str, may_cache: bool = False) -> list[str]:
    try:
        doc, steps = _load(text)
    except Unreadable as exc:
        return [f"cannot read: {exc}"]
    found: list[str] = []
    if not isinstance(doc.get("permissions"), dict):
        found.append("no list of permissions at the top")
    for job in doc["jobs"].values():
        found += _image_problems(job)
    for step in steps:
        if "uses" in step:
            found += _pin_problems(text, step) + _build_problems(step)
        if _action(step) == SCANNER and not re.fullmatch(
            r"v\d+\.\d+\.\d+", _inputs(step).get("version", "")
        ):
            found.append("scanner version not fixed")
        if not may_cache:
            found += _cache_problems(step)
    return found + (_could_publish(doc) if may_cache else [])


def _syntax_problems(dockerfile: str) -> list[str]:
    images = re.findall(r"^\s*(?:#|//)\s*syntax\s*=(.*)$", dockerfile, re.MULTILINE | re.IGNORECASE)
    return [f"syntax image not by digest:{i}" for i in images if not re.fullmatch(IMAGE, i.strip())]


def _dockerfiles() -> list[Path]:
    found = (p for p in ROOT.rglob("*") if p.is_file() and "dockerfile" in p.name.lower())
    return sorted(p for p in found if not p.relative_to(ROOT).parts[0].startswith("."))


def _files() -> list[Path]:
    return sorted(p for p in WORKFLOWS.iterdir() if p.suffix in {".yml", ".yaml"})


def test_the_workflow_files_are_found() -> None:
    assert {"ghcr-publish.yml", "security-scan.yml"} | MAY_CACHE <= {p.name for p in _files()}


def test_the_publish_and_scan_files_may_not_cache() -> None:
    assert not MAY_CACHE & {"ghcr-publish.yml", "security-scan.yml"}


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.name)
def test_workflow_follows_the_rules(path: Path) -> None:
    assert problems(path.read_text(encoding="utf-8"), path.name in MAY_CACHE) == []


def test_the_dockerfiles_are_found() -> None:
    assert {"Dockerfile.api", "Dockerfile.worker"} <= {p.name for p in _dockerfiles()}


@pytest.mark.parametrize("path", _dockerfiles(), ids=lambda p: p.name)
def test_dockerfile_follows_the_syntax_rule(path: Path) -> None:
    assert _syntax_problems(path.read_text(encoding="utf-8")) == []


# --- The rules themselves, on small made-up files ---

SHA = "0123456789abcdef0123456789abcdef01234567"
DIGEST = f"sha256:{'a' * 64}"
CHECKOUT = f"uses: actions/checkout@{SHA} # v7.0.1"
BUILD = f"uses: docker/build-push-action@{SHA} # v7.4.0"
BUILDX = f"uses: docker/setup-buildx-action@{SHA} # v4.4.1"
SCAN = f"uses: {SCANNER}@{SHA} # v0.36.0"
CACHE = f"uses: actions/cache@{SHA} # v5.0.5"
BUILDER = f"image=moby/buildkit:v0.35.2@{DIGEST}"
READ = "permissions: {contents: read}\n"


def _workflow(*steps: str, head: str = READ, job: str = "") -> str:
    body = "".join(f"      - {step}\n" for step in steps)
    return f"{head}jobs:\n  one:\n{job}    steps:\n{body}"


def _with(step: str, **inputs: str) -> str:
    lines = "".join(f"\n          {k.replace('_', '-')}: {v}" for k, v in inputs.items())
    return f"{step}\n        with:{lines}"


@pytest.mark.parametrize(
    "text",
    [
        _workflow(CHECKOUT, "run: make test"),
        _workflow(
            _with(BUILD, push="true", no_cache="true"), head="permissions: {packages: write}\n"
        ),
        _workflow(CHECKOUT, head="permissions: {}\n"),
        _workflow(_with(BUILDX, cache_binary="false", driver_opts=BUILDER)),
        _workflow(_with(BUILD, build_contexts=f"a=docker-image://alpine@{DIGEST}")),
        _workflow(_with(BUILD, build_contexts="|\n            a=.\n            b=../lib")),
        _workflow(_with(SCAN, version="v0.77.0", cache="'false'")),
        _workflow(CHECKOUT, job=f"    container: node:24@{DIGEST}\n"),
        _workflow(CHECKOUT, job=f"    services: {{db: {{image: 'postgres@{DIGEST}'}}}}\n"),
    ],
)
def test_a_good_workflow_passes(text: str) -> None:
    assert problems(text) == []


@pytest.mark.parametrize(
    "text",
    [
        _workflow(CACHE, _with(BUILDX, driver_opts=BUILDER)),
        _workflow(_with(BUILD, push="false", cache_from="type=gha")),
        _workflow(f"uses: docker://alpine@{DIGEST} # v3.22.0"),
        _workflow(CACHE, job="    permissions: read-all\n"),
        _workflow(CACHE, head="permissions: {contents: read, security-events: write}\n"),
        _workflow(CACHE, _with(CHECKOUT, token="${{ secrets.GITHUB_TOKEN }}")),
        _workflow(CACHE, "run: echo no secrets here"),
        f"{READ}jobs:\n  one:\n    uses: ./.github/workflows/build.yml\n",
    ],
)
def test_a_good_caching_workflow_passes(text: str) -> None:
    assert problems(text, may_cache=True) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Pins.
        (_workflow("uses: actions/checkout@v7"), "unpinned"),
        (_workflow("uses: actions/checkout@master"), "unpinned"),
        (_workflow("uses: actions/checkout"), "unpinned"),
        (_workflow(f"uses: actions/checkout@{SHA[:12]} # v7.0.1"), "unpinned"),
        (_workflow("uses: docker://alpine:3.22"), "unpinned"),
        (_workflow("uses: ./.github/actions/local"), "unpinned"),
        ("jobs:\n  one:\n    uses: some/repo/.github/workflows/x.yml@v1\n", "unpinned"),
        (_workflow(f"uses: actions/checkout@{SHA}"), "no release comment"),
        (_workflow(CHECKOUT, f"uses: actions/checkout@{SHA} # main"), "no release comment"),
        (_workflow(f'uses: "actions\\x2fcheckout@{SHA}"'), "no release comment"),
        # Images.
        (_workflow(CHECKOUT, job="    container: node:24\n"), "image not by digest"),
        (_workflow(CHECKOUT, job="    container: {image: node:24}\n"), "image not by digest"),
        (_workflow(CHECKOUT, job="    container: {options: --init}\n"), "image not by digest"),
        (_workflow(CHECKOUT, job="    container: node@sha256:abc\n"), "image not by digest"),
        (_workflow(CHECKOUT, job="    services: {db: {image: x:1}}\n"), "image not by digest"),
        (_workflow(CHECKOUT, job="    services: ${{ x }}\n"), "image not by digest"),
        (_workflow(BUILDX), "builder image not by digest"),
        (_workflow(_with(BUILDX, driver_opts="network=host")), "builder image not by digest"),
        (_workflow(_with(BUILDX, driver_opts="image=x/y:v1")), "builder image not by digest"),
        (
            _workflow(
                _with(BUILDX, driver_opts=f"|\n            {BUILDER}\n            image=x:1")
            ),
            "builder image not by digest",
        ),
        (_workflow(_with(BUILD, build_contexts="a=docker-image://x:1")), "context not fixed"),
        (_workflow(_with(BUILD, build_contexts="a=https://x.y/z.git")), "context not fixed"),
        (_workflow(_with(BUILD, build_contexts="a=github.com/x/y")), "context not fixed"),
        # Permissions.
        (_workflow(CHECKOUT, head=""), "no list of permissions"),
        (_workflow(CHECKOUT, head="permissions: read-all\n"), "no list of permissions"),
        (
            _workflow(CHECKOUT, head="", job="    permissions: {contents: read}\n"),
            "no list of permissions",
        ),
        # The scanner's own version.
        (_workflow(_with(SCAN, cache="false")), "scanner version not fixed"),
        (_workflow(_with(SCAN, cache="false", version="latest")), "scanner version not fixed"),
        # Caches.
        (_workflow(_with(BUILD, cache_from="type=gha")), "build-push-action sets cache-from"),
        (_workflow(_with(BUILD, cache_to="type=gha")), "build-push-action sets cache-to"),
        (_workflow(_with(BUILDX, cache_binary="true")), "setup-buildx-action sets cache-binary"),
        (_workflow(BUILDX), "setup-buildx-action needs cache-binary"),
        (_workflow(_with(SCAN, version="v0.77.0")), "trivy-action needs cache"),
        (_workflow("run: docker build --cache-from x ."), "cache in a command"),
        (_workflow("run: docker build --cache-to x ."), "cache in a command"),
        (_workflow("run: ./build.sh type=gha"), "cache in a command"),
        (_workflow(CACHE), "not known"),
        ("jobs:\n  one:\n    uses: ./.github/workflows/build.yml\n", "not known"),
        # Files the rules cannot read.
        ("jobs: [", "cannot read"),
        ("", "cannot read"),
        ("jobs: {}\n", "cannot read"),
        ("name: a\n---\nname: b\n", "cannot read"),
        ("jobs:\n  one: text\n", "cannot read"),
        ("jobs:\n  one:\n    runs-on: x\n", "cannot read"),
        (_workflow("name: neither uses nor run"), "cannot read"),
        (_workflow(f"{CHECKOUT}\n        with: text"), "cannot read"),
    ],
)
def test_a_bad_workflow_fails(text: str, expected: str) -> None:
    assert any(expected in problem for problem in problems(text)), problems(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (_workflow(CACHE, head="permissions: write-all\n"), "can write"),
        (_workflow(CACHE, head="permissions: {packages: write}\n"), "can write: packages"),
        (_workflow(CACHE, head="permissions: {contents: write}\n"), "can write: contents"),
        (_workflow(CACHE, head="permissions: {id-token: write}\n"), "can write: id-token"),
        (_workflow(CACHE, job="    permissions: {attestations: write}\n"), "can write: attest"),
        (_workflow(CACHE, job="    permissions: write-all\n"), "can write"),
        (_workflow(CACHE, "run: x ${{ secrets.OTHER }}"), "holds a secret"),
        (_workflow(CACHE, "run: x ${{ Secrets['OTHER'] }}"), "holds a secret"),
        (_workflow(CACHE, _with(CHECKOUT, token="${{ secrets.OTHER }}")), "holds a secret"),
        (_workflow(CACHE, head="env: {A: '${{ toJSON(secrets) }}'}\n"), "holds a secret"),
        (
            "jobs:\n  one:\n    uses: ./.github/workflows/x.yml\n    secrets: inherit\n",
            "holds a secret",
        ),
        # The other rules hold there too.
        (_workflow("uses: actions/cache@v5"), "unpinned"),
        (_workflow(CACHE, job="    container: node:24\n"), "image not by digest"),
    ],
)
def test_a_bad_caching_workflow_fails(text: str, expected: str) -> None:
    found = problems(text, may_cache=True)
    assert any(expected in problem for problem in found), found


@pytest.mark.parametrize(
    ("dockerfile", "bad"),
    [
        ("FROM scratch\n", 0),
        ("# the syntax of this file\nFROM scratch\n", 0),
        (f"# syntax=docker/dockerfile:1@{DIGEST}\nFROM scratch\n", 0),
        ("# syntax=docker/dockerfile:1\nFROM scratch\n", 1),
        ("# escape=`\n#Syntax = docker/dockerfile:1\nFROM scratch\n", 1),
        ("// syntax=docker/dockerfile:1\nFROM scratch\n", 1),
        (f"# syntax=x@{DIGEST}\n# syntax=docker/dockerfile:1\nFROM scratch\n", 1),
    ],
)
def test_the_syntax_rule(dockerfile: str, bad: int) -> None:
    assert len(_syntax_problems(dockerfile)) == bad
