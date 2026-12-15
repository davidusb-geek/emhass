"""Controller and workflow tests for SonarQube Cloud analysis of fork and Dependabot pull requests.

GitHub is faked. Event delivery, token permissions, the scan and quality-gate actions and Sonar's
pull request decoration need the workflows on the default branch and are not exercised here.
"""

import importlib.util
import inspect
import io
import os
import re
import subprocess
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
SPEC = importlib.util.spec_from_file_location(
    "sonar_review", ROOT / ".github" / "scripts" / "sonar_review.py"
)
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)

REPO = "davidusb-geek/emhass"
HEAD, BASE = "a" * 40, "b" * 40
FORK = "contributor/emhass"


class FakeGitHub:
    """Just enough of the REST API; statuses are listed newest first, as GitHub does."""

    def __init__(self, *, draft=False, coverage="completed"):
        self.pull = {
            "number": 7,
            "state": "open",
            "draft": draft,
            "user": {"login": "contributor", "id": 1},
            "head": {"sha": HEAD, "ref": "feature", "repo": {"full_name": FORK}},
            "base": {"ref": "master"},
            "mergeable": True,
        }
        self.runs = [self.run(100, coverage)] if coverage else []
        self.artifacts = [
            {"id": 55, "name": "sonar-coverage", "expired": False, "size_in_bytes": 9}
        ]
        self.statuses, self.comments, self.reactions, self.active_runs = [], [], [], set()

    def run(self, run_id=100, status="completed", **extra):
        return {
            "id": run_id,
            "status": status,
            "conclusion": "success",
            "event": "pull_request",
            "path": ".github/workflows/codecov.yaml",
            "head_sha": HEAD,
            "head_branch": "feature",
            "created_at": "2026-12-14T00:00:00Z",
            "head_repository": {"full_name": FORK, "owner": {"login": "contributor"}},
            **extra,
        }

    def __call__(self, path, *, fields=None, method=None, raw=False):
        path = path.removeprefix(f"repos/{REPO}/")
        if path.startswith("statuses/"):
            self.statuses.insert(0, {**fields, "creator": {"login": review.BOT}})
        elif path.endswith("/reactions"):
            self.reactions.append(fields["content"])
        elif path.startswith("issues/"):
            if method == "PATCH":
                self.comments[int(path.rsplit("/", 1)[-1])]["body"] = fields["body"]
            elif fields:
                user = {"login": review.BOT}
                self.comments.append(
                    {"id": len(self.comments), "user": user, "body": fields["body"]}
                )
            else:
                return self.comments
        elif path.startswith("pulls?"):
            return [self.pull]
        elif path.startswith("pulls/"):
            return self.pull
        elif path.startswith("commits/"):
            return self.statuses
        elif path.startswith("actions/workflows/"):
            return {"workflow_runs": self.runs}
        elif path.endswith("/artifacts?per_page=100"):
            return {"artifacts": self.artifacts}
        else:
            run_id = review.url_run_id(path)
            return {"status": "in_progress" if run_id in self.active_runs else "completed"}
        return {}

    @property
    def states(self):
        return [(s["state"], s["description"].split()[0]) for s in reversed(self.statuses)]


def resolve(api, event="auto", *, run_id=200, user=1, association="NONE", body="/sonar review"):
    name, payload = {
        "auto": ("workflow_run", {"workflow_run": api.run()}),
        "comment": (
            "issue_comment",
            {
                "issue": {"number": 7, "pull_request": {}},
                "comment": {
                    "id": 9,
                    "body": body,
                    "user": {"id": user},
                    "author_association": association,
                },
            },
        ),
        "dispatch": ("workflow_dispatch", {"inputs": {"pr": "7"}}),
    }[event]
    return review.resolve(api, name, payload, repo=REPO, run_id=run_id)


def finish(api, gate="PASSED", *, run_id=200, **env):
    review.report(
        api,
        {
            "GITHUB_REPOSITORY": REPO,
            "GITHUB_RUN_ID": str(run_id),
            "PR": "7",
            "HEAD_SHA": HEAD,
            "BASE_SHA": BASE,
            "COVERAGE_RUN": "100",
            "GATE": gate,
            "SCAN_RESULT": "success",
            **env,
        },
    )


def test_a_ready_fork_pull_request_is_analysed_without_commenting():
    api = FakeGitHub()
    result = resolve(api)
    assert (result["start"], result["run"], result["artifact"]) == ("true", 100, 55)
    assert api.states == [("pending", "running")]
    assert api.statuses[0]["context"] == "sonar/pr-7"
    assert api.comments == []


def test_branches_of_the_repository_are_left_to_the_trusted_codecov_job():
    api = FakeGitHub()
    api.pull["head"]["repo"]["full_name"] = REPO
    assert resolve(api) is None
    assert api.statuses == [] and api.comments == []
    assert resolve(api, "comment") is None
    assert "CodeCov" in api.comments[0]["body"]


def test_dependabot_branches_are_analysed_here():
    api = FakeGitHub()
    api.pull["head"]["repo"]["full_name"] = REPO
    api.pull["user"]["login"] = "dependabot[bot]"
    api.runs = [api.run(head_repository={"full_name": REPO})]
    assert resolve(api)["start"] == "true"


def test_drafts_are_analysed_only_on_request():
    api = FakeGitHub(draft=True)
    assert resolve(api) is None
    assert api.statuses == []
    assert resolve(api, "comment")["start"] == "true"


@pytest.mark.parametrize("association", ["NONE", "CONTRIBUTOR", "FIRST_TIMER"])
def test_strangers_get_a_thumbs_down_and_nothing_else(association):
    api = FakeGitHub()
    assert resolve(api, "comment", user=2, association=association) is None
    assert (api.reactions, api.statuses, api.comments) == (["-1"], [], [])


@pytest.mark.parametrize("association", ["OWNER", "MEMBER", "COLLABORATOR"])
def test_maintainers_may_request_an_analysis(association):
    assert resolve(FakeGitHub(draft=True), "comment", user=2, association=association)


@pytest.mark.parametrize("body", ["/sonar review please", "> /sonar review", "/SONAR REVIEW"])
def test_only_the_exact_command_counts(body):
    api = FakeGitHub()
    assert resolve(api, "comment", body=body) is None
    assert api.statuses == [] and api.comments == []


def test_marking_a_draft_ready_reuses_the_verdict_for_the_same_coverage():
    api = FakeGitHub(draft=True)
    resolve(api, "comment")
    finish(api)
    api.pull["draft"] = False
    assert resolve(api, run_id=300) is None
    api.runs = [api.run(101)]  # the tests ran again, so there is something new to analyse
    assert resolve(api, run_id=301)["run"] == 101


def test_repeated_requests_reuse_one_reply_and_start_nothing():
    api = FakeGitHub()
    resolve(api, "comment")
    api.active_runs.add(200)
    for run_id in (201, 202):
        assert resolve(api, "comment", run_id=run_id) is None
    assert "already [running]" in api.comments[0]["body"]
    api.active_runs.clear()
    finish(api, "FAILED")
    assert resolve(api, "comment", run_id=203) is None
    assert "Already analysed: **failed**" in api.comments[0]["body"]
    assert len(api.comments) == 1


def test_only_a_dispatch_repeats_a_finished_analysis():
    api = FakeGitHub()
    resolve(api)
    finish(api)
    assert resolve(api, "dispatch", run_id=300)["start"] == "true"


def test_unavailable_attempts_are_capped_and_a_dead_run_does_not_block():
    api = FakeGitHub()
    resolve(api, "comment")  # run 200 dies without reporting
    for run_id in (201, 202, 203):
        assert resolve(api, "comment", run_id=run_id)["start"] == "true"
        finish(api, "", run_id=run_id)
    assert resolve(api, "comment", run_id=204) is None
    assert "Refused after 3" in api.comments[0]["body"]
    assert resolve(api, "dispatch", run_id=205)["start"] == "true"


@pytest.mark.parametrize(
    "run", [{"status": "in_progress"}, {"conclusion": "action_required"}, None]
)
def test_a_request_waits_for_the_tests_and_is_honoured_once_for_a_draft(run):
    api = FakeGitHub(draft=True)
    api.runs = [api.run(**run)] if run else []
    assert resolve(api, "comment") is None
    assert api.states == [("pending", "waiting")]
    assert "Queued" in api.comments[0]["body"]
    api.runs = [api.run()]
    assert resolve(api, run_id=300)["start"] == "true"
    finish(api, run_id=300)
    assert resolve(api, run_id=400) is None


@pytest.mark.parametrize("mergeable", [False, None])
def test_a_request_that_can_never_be_tested_is_not_queued(mergeable):
    api = FakeGitHub(coverage=None)
    api.pull["mergeable"] = mergeable
    assert resolve(api, "comment") is None
    assert api.statuses == []
    assert "conflicts" in api.comments[0]["body"]


def test_asking_again_while_queued_posts_no_second_status():
    api = FakeGitHub(coverage="in_progress")
    resolve(api, "comment")
    resolve(api, "comment", run_id=201)
    assert api.states == [("pending", "waiting")]
    assert len(api.comments) == 1


@pytest.mark.parametrize(
    "artifacts",
    [
        [],
        [{"id": 1, "name": "sonar-coverage", "expired": True, "size_in_bytes": 1}],
        [{"id": 1, "name": "sonar-coverage", "expired": False, "size_in_bytes": 10**9}],
    ],
)
def test_missing_coverage_is_explained_to_the_requester(artifacts):
    api = FakeGitHub()
    api.artifacts = artifacts
    assert resolve(api, "comment") is None
    assert api.states == [("error", "unavailable")]
    assert "close and reopen" in api.comments[0]["body"]


@pytest.mark.parametrize(
    "change", [{"event": "push"}, {"path": ".github/workflows/x.yaml"}, {"head_sha": "f" * 40}]
)
def test_other_workflows_and_stale_heads_are_ignored(change):
    api = FakeGitHub()
    payload = {"workflow_run": api.run(**change)}
    assert review.resolve(api, "workflow_run", payload, repo=REPO, run_id=200) is None
    assert api.statuses == []


@pytest.mark.parametrize(
    "gate, state", [("PASSED", "success"), ("FAILED", "failure"), ("WARN", "error"), ("", "error")]
)
def test_the_verdict_is_reported_on_the_pull_request(gate, state):
    api = FakeGitHub()
    resolve(api, "comment")
    finish(api, gate)
    status = api.statuses[0]
    assert status["state"] == state
    assert f"base {BASE[:7]}" in status["description"]
    assert ("self-reported" in status["description"]) == (state != "error")
    assert len(status["description"]) <= 140
    assert len(api.comments) == 1


@pytest.mark.parametrize(
    "change", [{"state": "closed"}, {"base": {"ref": "other"}}, {"head": {"sha": "e" * 40}}]
)
def test_a_superseded_result_is_not_published(change):
    api = FakeGitHub()
    resolve(api)
    api.pull |= change
    finish(api)
    assert api.states[-1] == ("error", "superseded")


def test_a_cancelled_run_does_not_overwrite_a_newer_run():
    api = FakeGitHub()
    resolve(api, run_id=200)
    api.runs = [api.run(101)]
    resolve(api, run_id=300)
    before = list(api.statuses)
    finish(api, "", run_id=200, SCAN_RESULT="cancelled")
    assert api.statuses == before


def test_pull_requests_sharing_a_commit_keep_separate_results():
    api = FakeGitHub()
    resolve(api)
    finish(api)
    api.pull["number"] = 8
    assert resolve(api, run_id=300)["start"] == "true"
    assert {s["context"] for s in api.statuses} == {"sonar/pr-7", "sonar/pr-8"}


def test_statuses_written_by_anyone_else_are_ignored():
    api = FakeGitHub()
    resolve(api)
    finish(api)
    for status in api.statuses:
        status["creator"] = {"login": "contributor"}
    assert resolve(api, run_id=300)["start"] == "true"


def test_coverage_paths_are_pointed_at_the_fetched_sources():
    data = b"<coverage><sources><source>/work/src/emhass</source></sources></coverage>"
    assert "<source>/work/pr/src/emhass<" in review.check_coverage(data, "/work", "/work/pr")


@pytest.mark.parametrize(
    "data",
    [
        b'<!DOCTYPE coverage [<!ENTITY a "b">]><coverage/>',
        "<!DOCTYPE coverage []><coverage/>".encode("utf-16"),
        b"<other/>",
        b"not xml",
    ],
)
def test_hostile_coverage_reports_are_unavailable(data):
    with pytest.raises(review.Unavailable):
        review.check_coverage(data, "/work", "/work/pr")


def git(directory, *args, day=None):
    command = ["git", "-C", str(directory), "-c", "user.name=t", "-c", "user.email=t@t"]
    env = os.environ | ({"GIT_COMMITTER_DATE": f"2026-01-0{day}T00:00:00Z"} if day else {})
    done = subprocess.run([*command, *args], check=True, capture_output=True, text=True, env=env)
    return done.stdout.strip()


def commit(repo, name, day):
    (repo / name).write_text(name, encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-qm", name, day=day)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture(name="remote")
def fixture_remote(tmp_path):
    """master: a (1st), c (3rd), merge of side (5th), d (7th). side was committed on the 4th."""
    repo = tmp_path / "remote"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "master")
    commits = {"a": commit(repo, "a.py", 1)}
    git(repo, "checkout", "-qb", "pr")
    commits["head"] = commit(repo, "b.py", 2)
    git(repo, "update-ref", "refs/pull/7/head", commits["head"])
    git(repo, "checkout", "-q", "master")
    commits["c"] = commit(repo, "c.py", 3)
    git(repo, "checkout", "-qb", "side")
    commits["side"] = commit(repo, "side.py", 4)
    git(repo, "checkout", "-q", "master")
    git(repo, "merge", "-q", "--no-ff", "-m", "merge side", "side", day=5)
    commits["merge"] = git(repo, "rev-parse", "HEAD")
    commits["d"] = commit(repo, "d.py", 7)
    return repo, commits


@pytest.mark.parametrize(
    "day, base, files",
    [
        (4, "c", ["a.py", "b.py", "c.py"]),  # the side commit is newer, but master was at c
        (6, "merge", ["a.py", "b.py", "c.py", "side.py"]),  # d came after the test run
    ],
)
def test_the_base_is_master_as_it_was_when_the_tests_ran(day, base, files, remote, tmp_path):
    repo, commits = remote
    checkout = tmp_path / "checkout"
    tested = f"2026-01-0{day}T12:00:00Z"
    assert review.checkout_merge(checkout, str(repo), 7, commits["head"], tested) == commits[base]
    assert sorted(p.name for p in checkout.glob("*.py")) == files
    parents = git(checkout, "log", "-1", "--format=%P").split()
    assert parents == [commits[base], commits["head"]]


def test_a_symlink_in_the_pull_request_is_checked_out_as_a_plain_file(tmp_path):
    """With symlinks enabled the scanner could be pointed at files outside the sources."""
    repo = tmp_path / "remote"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "master")
    commit(repo, "a.py", 1)
    git(repo, "checkout", "-qb", "pr")
    blob = subprocess.run(
        ["git", "-C", str(repo), "hash-object", "-w", "--stdin"],
        input="/etc/hostname",
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    git(repo, "update-index", "--add", "--cacheinfo", f"120000,{blob},link.py")
    git(repo, "commit", "-qm", "symlink", day=2)
    head = git(repo, "rev-parse", "HEAD")
    git(repo, "update-ref", "refs/pull/7/head", head)
    git(repo, "checkout", "-q", "master")
    checkout = tmp_path / "checkout"
    review.checkout_merge(checkout, str(repo), 7, head, "2026-01-06T00:00:00Z")
    link = checkout / "link.py"
    assert not link.is_symlink()
    assert link.read_text(encoding="utf-8") == "/etc/hostname"


def test_git_runs_without_hooks_symlinks_or_user_configuration(tmp_path, monkeypatch):
    """Checks the command itself: Git on Windows never materialises symlinks anyway."""
    seen = {}

    def fake_run(command, **kwargs):
        seen.update(command=command, env=kwargs["env"])
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(review.subprocess, "run", fake_run)
    review.git(tmp_path, "status")
    assert "core.symlinks=false" in seen["command"]
    assert "core.hooksPath=" + os.devnull in seen["command"]
    assert seen["env"]["GIT_CONFIG_NOSYSTEM"] == "1"
    assert seen["env"]["GIT_CONFIG_GLOBAL"] == os.devnull
    assert seen["env"]["GIT_TERMINAL_PROMPT"] == "0"


@pytest.mark.parametrize(
    "head, tested",
    [
        ("a", "2026-01-06T00:00:00Z"),  # not the pull request head
        ("head", "2025-01-01T00:00:00Z"),  # before master existed
        ("head", "--all"),
        ("head", ""),
    ],
)
def test_an_unverifiable_revision_is_not_checked_out(head, tested, remote, tmp_path):
    repo, commits = remote
    with pytest.raises(review.Unavailable):
        review.checkout_merge(tmp_path / "checkout", str(repo), 7, commits[head], tested)


def test_contributor_sonar_settings_are_replaced(tmp_path):
    (tmp_path / "sonar-project.properties").write_text(
        "sonar.host.url=https://evil.example\nsonar.scanner.javaExePath=./x\n", encoding="utf-8"
    )
    (tmp_path / ".scannerwork").mkdir()
    review.write_settings(
        ROOT, tmp_path, pr="7", head=HEAD, head_ref="feature", coverage="<coverage/>"
    )
    settings = (tmp_path / "sonar-project.properties").read_text(encoding="utf-8")
    assert "evil" not in settings and "javaExePath" not in settings
    for line in ("key=7", "branch=feature", "base=master"):
        assert f"sonar.pullrequest.{line}" in settings
    assert f"sonar.scm.revision={HEAD}" in settings
    assert not (tmp_path / ".scannerwork").exists()


def test_prepare_rejects_an_artifact_without_the_expected_files(tmp_path):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../coverage.xml", "<coverage/>")
    env = {"GITHUB_REPOSITORY": REPO, "SOURCES": str(tmp_path / "pr"), "ARTIFACT_ID": "1"}
    with pytest.raises(review.Unavailable):
        review.prepare(lambda *a, **k: archive.getvalue(), env, ROOT)


def load(name):
    document = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    document["on"] = document.pop(True, document.get("on"))  # YAML 1.1 reads `on` as true
    return document


@pytest.fixture(name="workflow", scope="module")
def fixture_workflow():
    return load("sonar-pr.yaml")


def test_only_the_scan_job_sees_the_token_and_it_cannot_write(workflow):
    assert workflow["permissions"] == {}
    assert set(workflow["jobs"]["scan"]["permissions"].values()) == {"read"}
    holders = [
        (name, step.get("run", step.get("uses", "")).split("@")[0])
        for name, job in workflow["jobs"].items()
        for step in job["steps"]
        if "SONAR_TOKEN" in str(step)
    ]
    assert holders == [
        ("scan", "SonarSource/sonarqube-scan-action"),
        ("scan", "SonarSource/sonarqube-quality-gate-action"),
    ]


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
    args = workflow["jobs"]["scan"]["steps"][2]["with"]["args"]
    assert "-Dsonar.host.url=https://sonarcloud.io" in args
    assert "-Dsonar.sca.enabled=false" in args
    assert "github.event" not in args and "needs." not in args


def test_shared_actions_use_the_same_pins_as_the_coverage_workflow(workflow):
    coverage = (WORKFLOWS / "codecov.yaml").read_text(encoding="utf-8")
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            if "uses" in step and "quality-gate" not in step["uses"]:
                assert step["uses"] in coverage


def test_events_cancellation_and_the_secretless_ready_trigger(workflow):
    assert set(workflow["on"]) == {"workflow_run", "issue_comment", "workflow_dispatch"}
    assert workflow["jobs"]["scan"]["concurrency"]["cancel-in-progress"] is True
    assert "refs/heads/master" in workflow["jobs"]["resolve"]["if"]
    ready = load("sonar-pr-ready.yaml")
    assert ready["name"] in workflow["on"]["workflow_run"]["workflows"]
    assert ready["on"] == {"pull_request": {"branches": ["master"], "types": ["ready_for_review"]}}
    assert ready["permissions"] == {}
    assert "secrets." not in str(ready) and "uses" not in str(ready["jobs"])
    assert "if" not in ready["jobs"]["ready"], "a skipped job reads as a failed check"


def test_the_script_and_the_workflow_agree_on_outputs_and_environment(workflow):
    """The workflow cannot run before it is merged, so check the interface statically."""
    result = resolve(FakeGitHub())
    jobs = workflow["jobs"]
    assert set(jobs["resolve"]["outputs"]) == set(result)
    text = (WORKFLOWS / "sonar-pr.yaml").read_text(encoding="utf-8")
    assert set(re.findall(r"needs\.resolve\.outputs\.(\w+)", text)) <= set(result)
    assert "steps.prepare.outputs.base" in text
    commands = {"prepare": review.prepare, "report": review.report}
    checked = set()
    for job in jobs.values():
        for step in job["steps"]:
            match = re.search(r"sonar_review\.py (\w+)$", step.get("run", ""))
            if match and match.group(1) in commands:
                source = inspect.getsource(commands[match.group(1)])
                read = set(re.findall(r"env(?:\[|\.get\()[\"'](\w+)[\"']", source))
                supplied = set(step["env"]) | {n for n in read if n.startswith("GITHUB_")}
                assert read <= supplied, read - supplied
                checked.add(match.group(1))
    assert checked == set(commands)


def test_scanner_metadata_stays_outside_the_pull_request_sources(workflow):
    steps = workflow["jobs"]["scan"]["steps"]
    args = steps[2]["with"]["args"]
    assert "-Dsonar.scanner.metadataFilePath=${{ runner.temp }}/report-task.txt" in args
    assert "-Dsonar.working.directory=${{ runner.temp }}/scannerwork" in args
    assert steps[3]["with"]["scanMetadataReportFile"] == "${{ runner.temp }}/report-task.txt"
