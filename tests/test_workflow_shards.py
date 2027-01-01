"""The unit tests run in shards side by side, and one job called "Unit Tests" speaks for all of them.

That name is a required check, so it must be red whenever a test did not run: a shard that failed, was cancelled or
was skipped, and a test file that no shard takes.
"""

from __future__ import annotations

import copy
import itertools
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
BUILD = yaml.load(
    (ROOT / ".github/workflows/build.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader
)
REQUIRED = "Unit Tests"
MATRIX, PICTURES, GATE = "test-shard", "test-pictures", "test"
RESULTS = {"SHARDS": MATRIX, "PICTURES": PICTURES}
#: What every shard runs; its own tests follow.
RUN = "poetry run pytest --cov=app --cov-report= --cov-fail-under=0 "
#: The gate runs this file too: a shard that loses it would lose the check of the shards. Only the last test needs the
#: application, which the gate does not install.
HERE = "tests/test_workflow_shards.py"
CHECK = (
    f"poetry run pytest --no-cov --noconftest {HERE}"
    f" --deselect {HERE}::test_the_shards_together_are_the_whole_suite"
)


def shards(doc: dict[str, Any]) -> dict[str, str]:
    """Each shard's name and what it hands to pytest."""
    entries = doc["jobs"][MATRIX]["strategy"]["matrix"]["include"]
    found = {str(one["shard"]): str(one["tests"]) for one in entries}
    return found | {"pictures": step(doc["jobs"][PICTURES], "pytest")["run"].removeprefix(RUN)}


def step(job: dict[str, Any], words: str) -> dict[str, Any]:
    found = [s for s in job["steps"] if words in f"{s.get('uses', '')} {s.get('run', '')}"]
    return found[0] if len(found) == 1 else {}


def problems(doc: dict[str, Any]) -> list[str]:
    found: list[str] = []
    jobs = doc["jobs"]
    gate = jobs[GATE]

    def must(holds: bool, what: str) -> None:
        if not holds:
            found.append(what)

    required = [job_id for job_id, job in jobs.items() if job.get("name") == REQUIRED]
    must(required == [GATE], "one required job")
    must(set(gate.get("needs", [])) == {MATRIX, PICTURES}, "the gate waits for the shards")
    must(gate.get("if") == "always()", "the gate runs also when a shard did not")
    first = gate["steps"][0]
    read = {name: f"${{{{ needs.{job}.result }}}}" for name, job in RESULTS.items()}
    must(first.get("env") == read, "it reads the results")
    must("if" not in first and first.get("continue-on-error", "false") == "false", "it counts")
    for results in itertools.product(["success", "failure", "cancelled", "skipped", ""], repeat=2):
        right = results == ("success", "success")
        must(verdict(first, *results) == right, f"the gate's verdict on {' and '.join(results)}")

    matrix = jobs[MATRIX]
    must(matrix["strategy"].get("fail-fast") == "false", "one red shard stops no other")
    for job_id, shard in ((MATRIX, "${{ matrix.shard }}"), (PICTURES, "pictures")):
        job, data = jobs[job_id], f".coverage.{shard}"
        must("if" not in job and "needs" not in job, "nothing can skip a shard")
        tests = step(job, "pytest")
        must(tests.get("run", "").startswith(RUN), "a shard runs its tests")
        must(5 <= int(tests.get("timeout-minutes", 360)) <= 25, "a deadlock ends soon")
        must(35 <= int(job.get("timeout-minutes", 360)) <= 45, "a slow download has time")
        must(tests.get("env", {}).get("COVERAGE_FILE") == data, "a shard keeps its coverage data")
        keep = step(job, "actions/upload-artifact").get("with", {})
        must(keep.get("path") == data, "a shard hands its data over")
        must(keep.get("name") == f"coverage-{shard}", "under a name of its own")
        must(keep.get("if-no-files-found") == "error", "no data is an error")
        must(keep.get("include-hidden-files") == "true", "the data file is a hidden one")
    must(step(matrix, "pytest")["run"] == RUN + "${{ matrix.tests }}", "the matrix names the tests")
    for job in (gate, matrix, jobs[PICTURES]):
        must(job.get("continue-on-error", "false") == "false", "a red job is red")
        must(all("continue-on-error" not in one for one in job["steps"]), "a red step is red")
    must(5 <= int(gate.get("timeout-minutes", 360)) <= 25, "the gate ends soon")
    check = {key: value for key, value in step(gate, "pytest").items() if key != "name"}
    must(check == {"run": CHECK}, "the gate checks the shards itself")

    fetch = step(gate, "actions/download-artifact").get("with", {})
    must(fetch.get("pattern") == "coverage-*", "the gate fetches all data")
    must(fetch.get("merge-multiple") == "true", "into one folder")
    must(step(gate, "coverage combine") != {}, "and puts it together")
    report = step(gate, "coverage report").get("run", "").strip()
    must(report.endswith("coverage report"), "the limit in pyproject.toml holds for the whole")
    return found


def verdict(gate_step: dict[str, Any], shards_result: str, pictures_result: str) -> bool:
    """What the gate's first step really does with these results, in the shell the runner uses."""
    shell = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]
    env = {"SHARDS": shards_result, "PICTURES": pictures_result, "PATH": "/usr/bin:/bin"}
    done = subprocess.run([*shell, gate_step.get("run", "false")], env=env, capture_output=True)
    return done.returncode == 0


def test_the_workflow_follows_the_rules() -> None:
    assert problems(BUILD) == []


def test_every_job_names_its_runner() -> None:
    """``ubuntu-latest`` moved to another release under us. The name fixes the libraries, not the kernel."""
    runners = {job_id: job.get("runs-on") for job_id, job in BUILD["jobs"].items()}
    assert runners == dict.fromkeys(BUILD["jobs"], "ubuntu-24.04")


def test_the_pictures_are_tested_on_the_system_that_ships() -> None:
    """Its libheif decides how much memory a HEIC takes, its C library which system calls are made."""
    dockerfile = (ROOT / "Dockerfile.api").read_text(encoding="utf-8")
    bases = {line.split()[1] for line in dockerfile.splitlines() if line.startswith("FROM ")}
    image = BUILD["jobs"][PICTURES]["container"]["image"]
    assert bases == {image.partition("@")[0]}
    assert "--no-install-recommends libvips" in step(BUILD["jobs"][PICTURES], "apt-get")["run"]


def change(*path: str, to: object = None) -> Callable[[dict[str, Any]], None]:
    """Set (or, without ``to``, remove) the entry at ``path``."""

    def spoil(doc: dict[str, Any]) -> None:
        *way, last = path
        place: Any = doc["jobs"]
        for key in way:
            place = place[int(key)] if isinstance(place, list) else place[key]
        if to is None:
            del place[last]
        else:
            place[last] = to

    return spoil


def spoil_step(job: str, words: str, key: str, value: str) -> Callable[[dict[str, Any]], None]:
    def spoil(doc: dict[str, Any]) -> None:
        step(doc["jobs"][job], words)["with"][key] = value

    return spoil


def spoil_tests(job: str, key: str, value: str | None) -> Callable[[dict[str, Any]], None]:
    """Set (or, with None, remove) an entry of the step that runs pytest."""

    def spoil(doc: dict[str, Any]) -> None:
        tests = step(doc["jobs"][job], "pytest")
        tests.pop(key, None)
        if value is not None:
            tests[key] = value

    return spoil


@pytest.mark.parametrize(
    ("spoil", "says"),
    [
        (change(GATE, "if"), "the gate runs also when a shard did not"),
        (change(GATE, "if", to="success()"), "the gate runs also when a shard did not"),
        (change(GATE, "needs", to=[MATRIX]), "the gate waits for the shards"),
        (change(GATE, "name", to="Tests"), "one required job"),
        (change(MATRIX, "name", to=REQUIRED), "one required job"),
        (
            change(GATE, "steps", "0", "run", to="true"),
            "the gate's verdict on success and skipped",
        ),
        (
            change(GATE, "steps", "0", "run", to='test "$SHARDS" = success'),
            "the gate's verdict on success and failure",
        ),
        (
            change(
                GATE, "steps", "0", "run", to='test "$SHARDS$PICTURES" != failure; test "$SHARDS"'
            ),
            "the gate's verdict on cancelled and success",
        ),
        (change(GATE, "steps", "0", "if", to="failure()"), "it counts"),
        (change(GATE, "steps", "0", "env", "PICTURES", to="success"), "it reads the results"),
        (change(MATRIX, "strategy", "fail-fast", to="true"), "one red shard stops no other"),
        (change(MATRIX, "if", to="github.event_name == 'push'"), "nothing can skip a shard"),
        (change(PICTURES, "needs", to=["lint"]), "nothing can skip a shard"),
        (change(PICTURES, "continue-on-error", to="true"), "a red job is red"),
        (change(PICTURES, "steps", "5", "continue-on-error", to="true"), "a red step is red"),
        (change(MATRIX, "timeout-minutes"), "a slow download has time"),
        (change(PICTURES, "timeout-minutes", to="20"), "a slow download has time"),
        (spoil_tests(MATRIX, "timeout-minutes", "40"), "a deadlock ends soon"),
        (spoil_tests(PICTURES, "timeout-minutes", None), "a deadlock ends soon"),
        (change(GATE, "timeout-minutes"), "the gate ends soon"),
        (spoil_tests(GATE, "run", None), "the gate checks the shards itself"),
        (spoil_tests(GATE, "run", f"{CHECK} || true"), "the gate checks the shards itself"),
        (spoil_tests(GATE, "if", "failure()"), "the gate checks the shards itself"),
        (spoil_step(MATRIX, "upload-artifact", "if-no-files-found", "warn"), "no data is an error"),
        (
            spoil_step(PICTURES, "upload-artifact", "include-hidden-files", "false"),
            "the data file is a hidden one",
        ),
        (spoil_step(GATE, "download-artifact", "pattern", "x"), "the gate fetches all data"),
    ],
)
def test_a_loosened_workflow_is_noticed(spoil: Callable[[dict[str, Any]], None], says: str) -> None:
    doc = copy.deepcopy(BUILD)
    spoil(doc)
    assert says in problems(doc)


def collected(arguments: list[str], tree: Path) -> dict[str, Counter[str]]:
    """What pytest collects for each of ``arguments``, asked side by side through the runner's shell."""
    pytest_here = f"{sys.executable} -m pytest --collect-only -q -p no:cacheprovider --no-cov"
    asked = {
        one: subprocess.Popen(
            ["bash", "--noprofile", "--norc", "-c", f"{pytest_here} {one}"],
            cwd=tree,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for one in arguments
    }
    found = {}
    for one, process in asked.items():
        said = process.communicate()[0]
        assert process.returncode == 0, said[-2000:]
        found[one] = Counter(line for line in said.splitlines() if "::" in line)
    return found


@pytest.mark.timeout(400)
def test_the_shards_together_are_the_whole_suite() -> None:
    parts = list(shards(BUILD).values())
    found = collected(["", *parts], ROOT)
    whole = found.pop("")
    assert len(whole) > 3000
    assert len(found) == 3 and all(found.values())
    assert sum(found.values(), Counter()) == whole


def made_up(tree: Path, names: list[str]) -> None:
    for name in names:
        file = tree / name
        file.parent.mkdir(parents=True, exist_ok=True)
        unique = name.replace("/", "_").removesuffix(".py")
        file.write_text(f"def test_in_{unique}() -> None: ...\n")


def test_a_new_file_falls_into_exactly_one_shard(tmp_path: Path) -> None:
    """Wherever it lies and whatever it is called."""
    names = [f"tests/test_{letter}new.py" for letter in "abcdefghijklmnopqrstuvwxyz0_A"]
    names += ["tests/test_picture_new.py", "tests/test_pictures.py", "tests/test_pic.py"]
    names += ["tests/deeper/test_zebra.py", "tests/deeper/test_apple.py", "tests/new_test.py"]
    made_up(tmp_path, names)
    found = collected(["", *shards(BUILD).values()], tmp_path)
    whole = found.pop("")
    assert len(whole) == len(names)
    assert sum(found.values(), Counter()) == whole


def test_a_missing_shard_is_noticed(tmp_path: Path) -> None:
    made_up(tmp_path, ["tests/test_apple.py", "tests/test_picture_x.py", "tests/test_zebra.py"])
    parts = list(shards(BUILD).values())
    found = collected(["", *parts], tmp_path)
    for left_out in parts:
        rest = sum((found[one] for one in parts if one != left_out), Counter())
        assert rest != found[""]
