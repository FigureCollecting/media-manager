"""Every GitHub workflow in this repository uses fixed versions.

- Each `uses:` names a full commit, with its release as a comment on the same
  line (Dependabot updates both).
- The scan action installs one fixed scanner version.
- A workflow that publishes or scans neither reads nor writes an Actions cache.
- A file these rules cannot read fails, so nothing is skipped in silence.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"

SCANNER = "aquasecurity/trivy-action"

# The actions a publishing or scanning workflow may use, each with the input
# that turns its default cache off (None: it has no cache of its own). For a
# new action, read its action.yml first and then add it here.
CACHE_SWITCH: dict[str, str | None] = {
    "actions/checkout": None,
    "docker/build-push-action": None,
    "docker/login-action": None,
    "docker/metadata-action": None,
    "docker/setup-buildx-action": "cache-binary",
    "github/codeql-action/upload-sarif": None,
    SCANNER: "cache",
}

PUBLISH_SCOPES = ("attestations", "contents", "id-token", "packages")
PUBLISH_COMMAND = re.compile(
    r"\b(docker|npm|pnpm|yarn|poetry|twine|uv|oras|skopeo|crane|gh release)\b"
    r".*\b(push|publish|upload|copy|create)\b|--push\b"
)
CACHE_IN_COMMAND = re.compile(r"--cache-(from|to)\b|\btype=gha\b")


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


def _off(value: str | None) -> bool:
    return value is not None and value.lower() == "false"


def _pin_problems(text: str, step: dict[str, Any]) -> list[str]:
    ref = str(step["uses"])
    if ref.startswith("./.github/workflows/"):
        return []  # same commit as this file, and read by this test
    if not re.fullmatch(
        r"[\w.-]+(/[\w.-]+)+@[0-9a-f]{40}|docker://[^@\s]+@sha256:[0-9a-f]{64}", ref
    ):
        return [f"unpinned: {ref}"]
    pinned = re.compile(rf"uses: {re.escape(ref)} # v\d+\.\d+\.\d+$")
    if all(pinned.search(line) for line in text.splitlines() if ref in line):
        return []
    return [f"no release comment: {ref}"]


def _publishes(doc: dict[str, Any], steps: list[dict[str, Any]]) -> bool:
    for holder in [doc, *doc["jobs"].values()]:
        granted = holder.get("permissions")
        if granted == "write-all":
            return True
        if isinstance(granted, dict) and any(granted.get(s) == "write" for s in PUBLISH_SCOPES):
            return True
    for step in steps:
        inputs = _inputs(step)
        if _action(step) == "docker/login-action" or not _off(inputs.get("push", "false")):
            return True
        if re.search(r"push=true|type=registry", inputs.get("outputs", "")):
            return True
        if PUBLISH_COMMAND.search(str(step.get("run", ""))):
            return True
    return False


def _cache_problems(step: dict[str, Any]) -> list[str]:
    if "run" in step:
        return ["cache in a command"] if CACHE_IN_COMMAND.search(str(step["run"])) else []
    action, inputs = _action(step), _inputs(step)
    if action not in CACHE_SWITCH:
        return [f"cache behaviour of {action} not known, see CACHE_SWITCH"]
    problems = [
        f"cache: {action} sets {key}"
        for key, value in inputs.items()
        if "cache" in key and not key.startswith("no-cache") and not _off(value)
    ]
    switch = CACHE_SWITCH[action]
    if switch and switch not in inputs:
        problems.append(f"cache: {action} needs {switch}: false")
    return problems


def problems(text: str) -> list[str]:
    try:
        doc, steps = _load(text)
    except Unreadable as exc:
        return [f"cannot read: {exc}"]
    found: list[str] = []
    for step in steps:
        if "uses" in step:
            found += _pin_problems(text, step)
        if _action(step) == SCANNER and not re.fullmatch(
            r"v\d+\.\d+\.\d+", _inputs(step).get("version", "")
        ):
            found.append("scanner version not fixed")
    if _publishes(doc, steps) or any(_action(step) == SCANNER for step in steps):
        for step in steps:
            found += _cache_problems(step)
    return found


def _files() -> list[Path]:
    return sorted(p for p in WORKFLOWS.iterdir() if p.suffix in {".yml", ".yaml"})


def test_the_workflow_files_are_found() -> None:
    assert {"build.yml", "codeql.yml", "ghcr-publish.yml", "security-scan.yml"} <= {
        p.name for p in _files()
    }


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.name)
def test_workflow_follows_the_rules(path: Path) -> None:
    assert problems(path.read_text(encoding="utf-8")) == []


def test_the_publishing_workflow_is_recognised() -> None:
    assert _publishes(*_load((WORKFLOWS / "ghcr-publish.yml").read_text(encoding="utf-8")))


# --- The rules themselves, on small made-up workflows ---

SHA = "0123456789abcdef0123456789abcdef01234567"
CHECKOUT = f"uses: actions/checkout@{SHA} # v7.0.1"
BUILD = f"uses: docker/build-push-action@{SHA} # v7.4.0"
BUILDX = f"uses: docker/setup-buildx-action@{SHA} # v4.4.1"
SCAN = f"uses: {SCANNER}@{SHA} # v0.36.0"
PUBLISH = "permissions: {packages: write}\n"


def _workflow(*steps: str, head: str = "") -> str:
    body = "".join(f"      - {step}\n" for step in steps)
    return f"{head}jobs:\n  one:\n    steps:\n{body}"


def _with(step: str, **inputs: str) -> str:
    lines = "".join(f"\n          {k.replace('_', '-')}: {v}" for k, v in inputs.items())
    return f"{step}\n        with:{lines}"


@pytest.mark.parametrize(
    "text",
    [
        _workflow(CHECKOUT, "run: make test"),
        _workflow(_with(BUILD, push="false", cache_from="type=gha")),
        _workflow(CHECKOUT, _with(BUILD, push="true", no_cache="true"), head=PUBLISH),
        _workflow(_with(BUILDX, cache_binary="false"), head=PUBLISH),
        _workflow(_with(SCAN, version="v0.77.0", cache="'false'")),
        _workflow(f"uses: docker://alpine@sha256:{'a' * 64} # v3.22.0"),
        "jobs:\n  one:\n    uses: ./.github/workflows/build.yml\n",
    ],
)
def test_a_good_workflow_passes(text: str) -> None:
    assert problems(text) == []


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
        # The scanner's own version.
        (_workflow(_with(SCAN, cache="false")), "scanner version not fixed"),
        (_workflow(_with(SCAN, cache="false", version="latest")), "scanner version not fixed"),
        # Caches, by each way a workflow can count as publishing.
        (_workflow(_with(BUILD, cache_from="type=gha"), head=PUBLISH), "cache:"),
        (_workflow(_with(BUILD, cache_to="type=gha"), head="permissions: write-all\n"), "cache:"),
        (_workflow(_with(BUILD, push="true", cache_from="type=gha")), "cache:"),
        (_workflow(_with(BUILD, outputs="type=registry", cache_from="type=gha")), "cache:"),
        (_workflow("run: npm publish", BUILDX), "cache:"),
        (_workflow(f"uses: docker/login-action@{SHA} # v4.8.0", BUILDX), "cache:"),
        (_workflow(_with(BUILDX, cache_binary="true"), head=PUBLISH), "cache:"),
        (_workflow(_with(SCAN, version="v0.77.0")), "cache:"),
        (_workflow("run: docker build --cache-from type=gha .", head=PUBLISH), "cache in a"),
        (_workflow(f"uses: actions/cache@{SHA} # v5.0.5", head=PUBLISH), "not known"),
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
