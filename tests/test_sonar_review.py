"""Controller and workflow tests for fork-safe SonarQube Cloud pull request analysis.

GitHub and SonarQube Cloud are faked. Delivery of real events, token permissions, the scanner and
Sonar's pull request decoration need the workflow on the default branch and are not exercised here.
"""

import importlib.util
import io
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".github" / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("sonar_review", SCRIPTS / "sonar_review.py")
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)

REPO = "davidusb-geek/emhass"
HEAD, BASE, CONFIG = "a" * 40, "b" * 40, "c" * 64


class FakeGitHub:
    """Just enough of the REST API; posted statuses are listed newest first, as GitHub does."""

    def __init__(self, *, draft=False, coverage="completed", fork="contributor/emhass"):
        self.pull = {
            "number": 7,
            "state": "open",
            "draft": draft,
            "user": {"login": "contributor"},
            "head": {"sha": HEAD, "ref": "feature", "repo": {"full_name": fork}},
            "base": {"sha": BASE, "ref": "master", "repo": {"full_name": REPO}},
        }
        self.runs = [self.run(100, coverage, fork)] if coverage else []
        self.artifacts = [
            {"id": 55, "name": "sonar-coverage", "expired": False, "size_in_bytes": 1000}
        ]
        self.statuses = []
        self.others = []
        self.active_runs = set()
        self.permissions = {"maintainer": "write", "reader": "read"}

    def run(self, run_id=100, status="completed", fork="contributor/emhass"):
        owner = fork.split("/")[0]
        return {
            "id": run_id,
            "status": status,
            "event": "pull_request",
            "path": ".github/workflows/codecov.yaml",
            "head_sha": HEAD,
            "head_branch": "feature",
            "head_repository": {"full_name": fork, "owner": {"login": owner}},
        }

    def __call__(self, path, *, fields=None, raw=False):
        path = path.removeprefix(f"repos/{REPO}/")
        if fields:
            self.statuses.insert(0, {**fields, "creator": {"login": "github-actions[bot]"}})
            return {}
        if path.startswith("collaborators/"):
            user = path.split("/")[1]
            if user not in self.permissions:
                raise subprocess.CalledProcessError(1, "gh")
            return {"permission": self.permissions[user]}
        if path.startswith("pulls?"):
            return [self.pull, *self.others]
        if path.startswith("pulls/"):
            return self.pull
        if path.startswith("commits/"):
            return self.statuses
        if path.startswith("actions/workflows/"):
            return {"workflow_runs": self.runs}
        if path.endswith("/artifacts?per_page=100"):
            return {"artifacts": self.artifacts}
        run_id = int(path.rsplit("/", 1)[-1])
        return {"status": "in_progress" if run_id in self.active_runs else "completed"}


def resolve(
    api, event="coverage", *, actor="contributor", comment="/sonar review", run_id=200, **kw
):
    events = {
        "coverage": ("workflow_run", {"workflow_run": api.run()}),
        "comment": (
            "issue_comment",
            {
                "issue": {"number": 7, "pull_request": {}},
                "comment": {"body": comment, "user": {"login": actor}},
            },
        ),
        "dispatch": ("workflow_dispatch", {"inputs": {"pr": "7"}}),
    }
    name, payload = events[event]
    kw = {"config": CONFIG, **kw}
    return review.resolve(api, name, payload, repo=REPO, actor=actor, run_id=run_id, **kw)


def states(api):
    return [(s["state"], s["description"].rsplit(" ", 1)[1]) for s in reversed(api.statuses)]


def finish(api, outcome="passed", run_id=200, **env):
    review.report(
        api,
        {
            "GITHUB_REPOSITORY": REPO,
            "GITHUB_RUN_ID": str(run_id),
            "PR": "7",
            "HEAD_SHA": HEAD,
            "BASE_SHA": BASE,
            "CONFIG": CONFIG,
            "OUTCOME": outcome,
            "SCAN_RESULT": "success",
            **env,
        },
    )


@pytest.mark.parametrize("fork", ["contributor/emhass", REPO])
def test_a_covered_ready_pull_request_is_analysed_from_forks_and_branches(fork):
    api = FakeGitHub(fork=fork)
    result = resolve(api)
    assert (result["start"], result["pr"], result["head"], result["artifact"]) == (
        "true",
        7,
        HEAD,
        55,
    )
    assert states(api) == [("pending", "running")]


def test_drafts_are_analysed_only_on_request():
    api = FakeGitHub(draft=True)
    assert resolve(api) is None
    assert api.statuses == []
    assert resolve(api, "comment")["start"] == "true"


@pytest.mark.parametrize(
    "actor, comment",
    [
        ("stranger", "/sonar review"),
        ("reader", "/sonar review"),
        ("renovate[bot]", "/sonar review"),
        ("maintainer", "/sonar review please"),
        ("maintainer", "> /sonar review"),
        ("maintainer", "/SONAR REVIEW"),
    ],
)
def test_unauthorised_or_malformed_comments_do_nothing(actor, comment):
    api = FakeGitHub()
    assert resolve(api, "comment", actor=actor, comment=comment) is None
    assert api.statuses == []


def test_maintainers_may_comment_and_only_they_may_dispatch():
    assert resolve(FakeGitHub(draft=True), "comment", actor="maintainer")["start"] == "true"
    assert resolve(FakeGitHub(draft=True), "dispatch", actor="maintainer")["start"] == "true"
    assert resolve(FakeGitHub(), "dispatch", actor="contributor") is None


@pytest.mark.parametrize("outcome", ["passed", "failed_gate"])
def test_a_finished_gate_is_reused_until_head_base_or_configuration_changes(outcome):
    api = FakeGitHub()
    resolve(api)
    finish(api, outcome)
    assert resolve(api, run_id=300) is None, "ready_for_review re-run reuses the analysis"
    assert resolve(api, run_id=301, config="d" * 64)["start"] == "true"
    api.pull["base"]["sha"] = "e" * 40
    assert resolve(api, run_id=302)["start"] == "true"


@pytest.mark.parametrize("outcome", ["unavailable", "cancelled", ""])
def test_an_incomplete_analysis_is_retried(outcome):
    api = FakeGitHub()
    resolve(api)
    finish(api, outcome)
    assert resolve(api, run_id=300)["start"] == "true"


def test_duplicate_requests_coalesce_while_a_run_is_active():
    api = FakeGitHub()
    resolve(api)
    api.active_runs.add(200)
    assert resolve(api, "comment", run_id=201) is None
    api.active_runs.clear()  # the run died without reporting
    assert resolve(api, "comment", run_id=202)["start"] == "true"


def test_statuses_written_by_anyone_else_are_ignored():
    api = FakeGitHub()
    resolve(api)
    finish(api)
    for status in api.statuses:
        status["creator"] = {"login": "contributor"}
    assert resolve(api, run_id=300)["start"] == "true"


def test_a_request_waits_for_coverage_and_is_honoured_once_for_a_draft():
    api = FakeGitHub(draft=True, coverage="in_progress")
    assert resolve(api, "comment") is None
    assert states(api) == [("pending", "waiting")]
    api.runs = [api.run()]
    assert resolve(api, run_id=300)["start"] == "true"
    finish(api, run_id=300)
    assert resolve(api, run_id=400) is None, "the request was already answered"


@pytest.mark.parametrize(
    "artifacts",
    [
        [],
        [{"id": 1, "name": "sonar-coverage", "expired": True, "size_in_bytes": 1}],
        [{"id": 1, "name": "sonar-coverage", "expired": False, "size_in_bytes": 10**9}],
        [{"id": 1, "name": "other", "expired": False, "size_in_bytes": 1}],
    ],
)
def test_missing_or_oversized_coverage_is_reported_as_unavailable(artifacts):
    api = FakeGitHub()
    api.artifacts = artifacts
    assert resolve(api) is None
    assert states(api) == [("error", "unavailable")]


@pytest.mark.parametrize(
    "change",
    [
        {"event": "push"},
        {"path": ".github/workflows/evil.yaml"},
        {"head_sha": "f" * 40},
    ],
)
def test_coverage_events_from_other_workflows_or_stale_heads_are_ignored(change):
    api = FakeGitHub()
    run = {**api.run(), **change}
    payload = {"workflow_run": run}
    assert (
        review.resolve(
            api, "workflow_run", payload, repo=REPO, actor="x", config=CONFIG, run_id=200
        )
        is None
    )
    assert api.statuses == []


@pytest.mark.parametrize("change", [{"state": "closed"}, {"base": {"ref": "other"}}])
def test_closed_or_differently_targeted_pull_requests_are_ignored(change):
    api = FakeGitHub()
    api.pull = {**api.pull, **{k: v for k, v in change.items() if k == "state"}}
    if "base" in change:
        api.pull["base"] = {**api.pull["base"], **change["base"]}
    assert resolve(api, "comment") is None
    assert api.statuses == []


@pytest.mark.parametrize(
    "outcome, state", [("passed", "success"), ("failed_gate", "failure"), ("junk", "error")]
)
def test_the_result_is_reported_on_the_pull_request_head(outcome, state):
    api = FakeGitHub()
    resolve(api)
    finish(api, outcome)
    assert api.statuses[0]["state"] == state


@pytest.mark.parametrize("field", ["head", "base"])
def test_a_superseded_result_is_not_published(field):
    api = FakeGitHub()
    resolve(api)
    api.pull[field] = {**api.pull[field], "sha": "e" * 40}
    finish(api)
    assert states(api)[-1] == ("error", "cancelled")


def test_a_cancelled_run_does_not_overwrite_a_newer_run():
    api = FakeGitHub()
    resolve(api, run_id=200)
    api.active_runs.add(200)
    api.pull["base"]["sha"] = "e" * 40
    resolve(api, run_id=300)
    before = list(api.statuses)
    finish(api, "", run_id=200, SCAN_RESULT="cancelled")
    assert api.statuses == before


def report_xml(*classes):
    body = "".join(
        f'<class filename="{name}"><lines>'
        '<line number="1" hits="1"/><line number="2" hits="0" condition-coverage="50% (1/2)"/>'
        '<line number="x" hits="1"/></lines></class>'
        for name in classes
    )
    return f"<coverage><sources><source>/etc</source></sources>{body}</coverage>".encode()


@pytest.fixture(name="sources")
def fixture_sources(tmp_path):
    (tmp_path / "src" / "emhass").mkdir(parents=True)
    (tmp_path / "src" / "emhass" / "utils.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "secret.py").write_text("", encoding="utf-8")
    return tmp_path


def test_coverage_is_rebuilt_from_line_data_for_known_source_files_only(sources):
    data = report_xml("utils.py", "../secret.py", "secret.py", "/etc/passwd.py", "missing.py")
    built = ET.fromstring(review.sanitize_coverage(data, sources))
    assert [c.get("filename") for c in built.iter("class")] == ["src/emhass/utils.py"]
    assert [s.text for s in built.iter("source")] == [str(sources.resolve())]
    assert [line.get("number") for line in built.iter("line")] == ["1", "2"]


def test_fabricated_coverage_is_accepted_because_it_cannot_be_detected(sources):
    """Negative control: a well-formed lie passes. The documentation must say so."""
    built = review.sanitize_coverage(report_xml("utils.py"), sources)
    assert b'hits="1"' in built


def test_a_dtd_is_refused_even_in_an_otherwise_usable_report(sources):
    data = b'<!DOCTYPE coverage [<!ENTITY a "b">]>' + report_xml("utils.py")
    with pytest.raises(review.Unavailable, match="DTD"):
        review.sanitize_coverage(data, sources)


@pytest.mark.parametrize(
    "data",
    [
        b'<!DOCTYPE coverage [<!ENTITY a "b">]><coverage/>',
        "<!DOCTYPE coverage []><coverage/>".encode("utf-16"),
        b"<other/>",
        b"not xml",
        b"<coverage/>",
    ],
)
def test_hostile_or_empty_coverage_reports_are_unavailable(data, sources):
    with pytest.raises(review.Unavailable):
        review.sanitize_coverage(data, sources)


def git(directory, *args):
    command = ["git", "-C", str(directory), "-c", "user.name=t", "-c", "user.email=t@t"]
    return subprocess.run(
        [*command, *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def commit(repo, name, content):
    (repo / name).write_text(content, encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-qm", name)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture(name="remote")
def fixture_remote(tmp_path):
    repo = tmp_path / "remote"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "master")
    start = commit(repo, "a.py", "a\n")
    git(repo, "checkout", "-qb", "pr")
    head = commit(repo, "b.py", "b\n")
    git(repo, "update-ref", "refs/pull/7/head", head)
    git(repo, "checkout", "-q", "master")
    base = commit(repo, "c.py", "c\n")
    return repo, start, base, head


def test_the_merge_is_computed_from_the_verified_base_and_head(remote, tmp_path):
    repo, _, base, head = remote
    checkout = tmp_path / "checkout"
    review.checkout_merge(checkout, str(repo), 7, head, base)
    assert sorted(p.name for p in checkout.glob("*.py")) == ["a.py", "b.py", "c.py"]
    assert git(checkout, "log", "-1", "--format=%P").split() == [base, head]


@pytest.mark.parametrize("case", ["base not on master", "head moved", "option as base"])
def test_an_unverifiable_revision_is_not_checked_out(case, remote, tmp_path):
    repo, start, base, head = remote
    wanted = {
        "base not on master": (head, head),
        "head moved": (start, base),
        "option as base": (head, "--upload-pack=x"),
    }[case]
    with pytest.raises(review.Unavailable):
        review.checkout_merge(tmp_path / "checkout", str(repo), 7, *wanted)


def test_contributor_sonar_settings_are_replaced(tmp_path):
    sources = tmp_path / "pr"
    sources.mkdir()
    (sources / "sonar-project.properties").write_text(
        "sonar.host.url=https://evil.example\nsonar.scanner.javaExePath=./x\n", encoding="utf-8"
    )
    (sources / ".scannerwork").mkdir()
    review.write_settings(
        ROOT, sources, pr="7", head=HEAD, head_ref="feature", coverage=b"<coverage/>"
    )
    settings = (sources / "sonar-project.properties").read_text(encoding="utf-8")
    assert "evil" not in settings and "javaExePath" not in settings
    for line in ("key=7", "branch=feature", "base=master"):
        assert f"sonar.pullrequest.{line}" in settings
    assert f"sonar.scm.revision={HEAD}" in settings
    assert not (sources / ".scannerwork").exists()


def test_prepare_rejects_a_malformed_artifact(tmp_path):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../coverage.xml", "<coverage/>")
    env = {"GITHUB_REPOSITORY": REPO, "SOURCES": str(tmp_path / "pr"), "ARTIFACT_ID": "1"}
    with pytest.raises(review.Unavailable):
        review.prepare(lambda *a, **k: archive.getvalue(), env, ROOT)


@pytest.mark.parametrize(
    "task, gate, expected",
    [
        ({"status": "SUCCESS", "pullRequest": "7", "analysisId": "x"}, "OK", "passed"),
        ({"status": "SUCCESS", "pullRequest": "7", "analysisId": "x"}, "ERROR", "failed_gate"),
        ({"status": "SUCCESS", "pullRequest": "7", "analysisId": "x"}, "NONE", "unavailable"),
        ({"status": "SUCCESS", "analysisId": "x"}, "OK", "unavailable"),
        ({"status": "SUCCESS", "pullRequest": "8", "analysisId": "x"}, "OK", "unavailable"),
        ({"status": "FAILED", "pullRequest": "7"}, "OK", "unavailable"),
        ({"status": "PENDING"}, "OK", "unavailable"),
    ],
)
def test_only_a_finished_analysis_of_this_pull_request_has_a_verdict(
    task, gate, expected, tmp_path
):
    report_task = tmp_path / "report-task.txt"
    report_task.write_text("projectKey=k\nceTaskId=t=1\n", encoding="utf-8")

    def fetch(url, token):
        return {"task": task} if "/ce/task" in url else {"projectStatus": {"status": gate}}

    assert review.verdict(report_task, "7", "token", fetch, lambda _: None) == expected


def test_a_scanner_that_never_submitted_is_unavailable(tmp_path):
    assert review.verdict(tmp_path / "none", "7", "token") == "unavailable"


def test_the_quality_gate_is_part_of_the_fingerprint():
    gate = {"conditions": []}
    assert review.fingerprint(ROOT, gate) == review.fingerprint(ROOT, dict(gate))
    assert review.fingerprint(ROOT, gate) != review.fingerprint(ROOT, {"conditions": [1]})


def test_an_unreadable_quality_gate_prevents_reuse_but_still_coalesces():
    api = FakeGitHub()
    resolve(api, reusable=False)
    api.active_runs.add(200)
    assert resolve(api, run_id=201, reusable=False) is None
    api.active_runs.clear()
    finish(api)
    assert resolve(api, run_id=300, reusable=False)["start"] == "true"


@pytest.mark.parametrize("change", ["base", "config"])
def test_a_waiting_draft_request_survives_a_base_or_settings_change(change):
    api = FakeGitHub(draft=True, coverage="in_progress")
    resolve(api, "comment")
    api.runs = [api.run()]
    config = CONFIG
    if change == "base":
        api.pull["base"]["sha"] = "e" * 40
    else:
        config = "d" * 64
    assert resolve(api, run_id=300, config=config)["start"] == "true"


def test_a_head_shared_with_another_open_pull_request_gets_no_status():
    api = FakeGitHub()
    api.others = [{**api.pull, "number": 8}]
    assert resolve(api, "comment") is None
    assert api.statuses == []


def test_a_head_that_becomes_shared_during_the_scan_is_not_reported_as_passed():
    api = FakeGitHub()
    resolve(api)
    api.others = [{**api.pull, "number": 8}]
    finish(api)
    assert states(api)[-1] == ("error", "cancelled")


def test_actions_match_the_pins_used_by_the_coverage_workflow(workflow):
    coverage = (ROOT / ".github" / "workflows" / "codecov.yaml").read_text(encoding="utf-8")
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            if "uses" in step:
                assert step["uses"] in coverage


@pytest.fixture(name="workflow", scope="module")
def fixture_workflow():
    text = (ROOT / ".github" / "workflows" / "sonar-pr.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


def test_the_scanner_job_has_no_write_permission_and_only_it_sees_the_token(workflow):
    assert workflow["permissions"] == {}
    scan = workflow["jobs"]["scan"]
    assert set(scan["permissions"].values()) == {"read"}
    for name, job in workflow["jobs"].items():
        for step in job["steps"]:
            if "SONAR_TOKEN" in str(step):
                assert name == "scan"
                assert step["id" if "run" in step else "uses"].startswith(
                    ("verdict", "SonarSource/sonarqube-scan-action@")
                )


def test_nothing_untrusted_is_interpolated_or_executed(workflow):
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            if "run" in step:
                assert "${{" not in step["run"]
                assert step["run"].startswith("python3 -I ")
                assert "pr-sources" not in step["run"]
            if "uses" in step:
                assert len(step["uses"].split("@")[1]) == 40
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False
                assert "ref" not in step["with"] and "repository" not in step["with"]


def test_events_and_cancellation(workflow):
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"workflow_run", "issue_comment", "workflow_dispatch"}
    assert triggers["workflow_run"]["workflows"] == ["CodeCov"]
    assert workflow["jobs"]["scan"]["concurrency"]["cancel-in-progress"] is True
    assert "refs/heads/master" in workflow["jobs"]["resolve"]["if"]
    args = workflow["jobs"]["scan"]["steps"][2]["with"]["args"]
    assert "-Dsonar.qualitygate.wait=true" in args
    assert "-Dsonar.host.url=https://sonarcloud.io" in args
    assert "github.event" not in args and "needs." not in args
