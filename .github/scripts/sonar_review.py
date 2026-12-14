"""Trusted controller for SonarQube Cloud pull request analysis (.github/workflows/sonar-pr.yaml).

Runs from the default branch only. Pull request sources, artifacts and event text are data: nothing
from them is imported or executed. Sub-commands: resolve, prepare, verdict, report.
"""

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sonar_review_policy import Decision, Event, Outcome, Record, Revision, can_publish, decide

CONTEXT = "sonar/pr-analysis"
STATUS_AUTHOR = "github-actions[bot]"
ARTIFACT = "sonar-coverage"
COVERAGE_WORKFLOW = ".github/workflows/codecov.yaml"
SONAR_HOST = "https://sonarcloud.io"
ORGANIZATION = "davidusb-geek"
PROJECT = "davidusb-geek_emhass"
MAX_ARTIFACT = 20 * 1024 * 1024
MAX_COVERAGE = 50 * 1024 * 1024
TRUSTED_FILES = (
    ".github/workflows/sonar-pr.yaml",
    ".github/scripts/sonar_review.py",
    ".github/scripts/sonar_review_policy.py",
    "sonar-project.properties",
)
_SHA = re.compile(r"[0-9a-f]{40}")
_RECORD = re.compile(r"pr=(\d+) base=([0-9a-f]{40}) cfg=([0-9a-f]{64}) (\w+)")


class Unavailable(Exception):
    """The analysis cannot be completed for this revision."""


def gh(path, *, fields=None, raw=False):
    """Call the GitHub API with the gh CLI. Arguments are passed as a list, never to a shell."""
    command = ["gh", "api", path]
    for key, value in (fields or {}).items():
        command += ["-f", f"{key}={value}"]
    done = subprocess.run(command, capture_output=True, check=True)
    return done.stdout if raw else json.loads(done.stdout)


def output(**values):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def public_json(url, token=None):
    request = urllib.request.Request(url)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def quality_gate():
    """The effective gate of the public project, or None when it cannot be read."""
    query = urllib.parse.urlencode({"project": PROJECT, "organization": ORGANIZATION})
    try:
        gate = public_json(f"{SONAR_HOST}/api/qualitygates/get_by_project?{query}")["qualityGate"]
        query = urllib.parse.urlencode({"id": gate["id"], "organization": ORGANIZATION})
        return public_json(f"{SONAR_HOST}/api/qualitygates/show?{query}")
    except (OSError, KeyError, ValueError):
        return None


def fingerprint(root, gate):
    """Digest of everything trusted that decides a verdict."""
    digest = hashlib.sha256()
    for name in TRUSTED_FILES:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    digest.update(json.dumps(gate, sort_keys=True).encode())
    return digest.hexdigest()


def run_url(repo, run_id):
    return f"https://github.com/{repo}/actions/runs/{run_id}"


def latest_statuses(api, repo, sha):
    """Newest controller status of each run; the API returns statuses newest first."""
    seen = {}
    for status in api(f"repos/{repo}/commits/{sha}/statuses?per_page=100"):
        if status["context"] != CONTEXT or status["creator"]["login"] != STATUS_AUTHOR:
            continue
        seen.setdefault(status["target_url"], status)
    return list(seen.values())


def read_records(api, revision):
    """Policy records for this PR, and whether a request is waiting for coverage."""
    records, waiting, newest = [], False, True
    for status in latest_statuses(api, revision.repository, revision.head):
        match = _RECORD.fullmatch(status["description"] or "")
        if not match or int(match[1]) != revision.pr:
            continue
        seen = Revision(revision.repository, revision.pr, revision.head, match[2], match[3])
        # A request is unanswered only while nothing newer was recorded for this PR and head.
        waiting = waiting or (newest and match[4] == "waiting")
        newest = False
        if match[4] == "waiting":
            continue
        try:
            outcome = Outcome(match[4])
        except ValueError:
            continue
        if outcome == Outcome.RUNNING:
            run_id = run_id_of(status)
            if api(f"repos/{revision.repository}/actions/runs/{run_id}")["status"] == "completed":
                outcome = Outcome.CANCELLED
        records.append(Record(seen, outcome))
    return tuple(records), waiting


def run_id_of(status):
    return int(status["target_url"].rsplit("/", 1)[-1])


def post_status(api, revision, outcome, state, run_id):
    text = f"pr={revision.pr} base={revision.base} cfg={revision.analysis_config} {outcome}"
    api(
        f"repos/{revision.repository}/statuses/{revision.head}",
        fields={
            "state": state,
            "context": CONTEXT,
            "description": text,
            "target_url": run_url(revision.repository, run_id),
        },
    )


def is_maintainer(api, repo, user):
    if not re.fullmatch(r"[A-Za-z0-9-]+(\[bot\])?", user) or user.endswith("[bot]"):
        return False
    try:
        permission = api(f"repos/{repo}/collaborators/{user}/permission")["permission"]
    except subprocess.CalledProcessError:
        print(f"Permission of {user} unreadable; treated as not a maintainer")
        return False
    return permission in ("admin", "write")


def shared_head(api, repo, number, sha):
    """Whether another open PR has this head. Its status would then show on both."""
    for page in range(1, 11):
        pulls = api(f"repos/{repo}/pulls?state=open&base=master&per_page=100&page={page}")
        if any(p["head"]["sha"] == sha and p["number"] != number for p in pulls):
            return True
        if len(pulls) < 100:
            return False
    return True


def coverage_runs(api, repo, pull):
    """Unprivileged coverage runs of the PR head, newest first."""
    workflow = COVERAGE_WORKFLOW.rsplit("/", 1)[-1]
    runs = api(
        f"repos/{repo}/actions/workflows/{workflow}/runs"
        f"?event=pull_request&head_sha={pull['head']['sha']}&per_page=20"
    )["workflow_runs"]
    source = pull["head"]["repo"]["full_name"]
    return sorted(
        (r for r in runs if (r["head_repository"] or {}).get("full_name") == source),
        key=lambda r: r["id"],
        reverse=True,
    )


def find_pull(api, repo, run):
    """The open PR whose current head is the head of a coverage run, or None if it is stale."""
    head = run["head_repository"]
    query = urllib.parse.urlencode(
        {
            "state": "open",
            "base": "master",
            "head": f"{head['owner']['login']}:{run['head_branch']}",
        }
    )
    for pull in api(f"repos/{repo}/pulls?{query}"):
        if pull["head"]["sha"] == run["head_sha"]:
            return pull
    return None


def resolve(api, event_name, payload, *, repo, actor, config, run_id, reusable=True):
    """Decide whether to analyse. Returns outputs for the scan job, or None."""
    comment, run = "", None
    if event_name == "workflow_run":
        run = payload["workflow_run"]
        if run["event"] != "pull_request" or run["path"].split("@")[0] != COVERAGE_WORKFLOW:
            return None
        pull = find_pull(api, repo, run)
        if pull is None:
            return None
        event = Event.SYNCHRONIZE
    elif event_name == "issue_comment":
        comment = payload["comment"]["body"]
        if "pull_request" not in payload["issue"] or comment.strip() != "/sonar review":
            return None
        actor = payload["comment"]["user"]["login"]
        pull = api(f"repos/{repo}/pulls/{int(payload['issue']['number'])}")
        event = Event.COMMENT
    elif event_name == "workflow_dispatch":
        pull = api(f"repos/{repo}/pulls/{int(payload['inputs']['pr'])}")
        event = Event.DISPATCH
    else:
        return None

    if pull["base"]["ref"] != "master" or pull["base"]["repo"]["full_name"] != repo:
        return None
    if pull["head"]["repo"] is None:
        return None
    if shared_head(api, repo, pull["number"], pull["head"]["sha"]):
        print(f"PR #{pull['number']} shares its head commit with another open PR: not analysed")
        return None

    revision = Revision(repo, pull["number"], pull["head"]["sha"], pull["base"]["sha"], config)
    records, waiting = read_records(api, revision)
    draft = pull["draft"]
    if not reusable:  # the quality gate is unreadable, so no earlier verdict can be trusted
        records = tuple(r for r in records if r.outcome == Outcome.RUNNING)
    # A requested draft analysis that was waiting for coverage continues when coverage completes.
    requested = event == Event.SYNCHRONIZE and waiting
    if requested:
        event, comment = Event.COMMENT, "/sonar review"
    decision = decide(
        revision,
        event,
        is_open=pull["state"] == "open",
        draft=draft,
        actor_is_author=requested
        or (event == Event.COMMENT and actor.lower() == pull["user"]["login"].lower()),
        actor_is_maintainer=event in (Event.COMMENT, Event.DISPATCH)
        and not requested
        and is_maintainer(api, repo, actor),
        comment=comment,
        records=records,
    )
    print(f"PR #{revision.pr} {revision.head}: {event} -> {decision}")
    if decision != Decision.START:
        return None

    if run is None:
        runs = coverage_runs(api, repo, pull)
        run = runs[0] if runs else None
        if run is None or run["status"] != "completed":
            post_status(api, revision, "waiting", "pending", run_id)
            return None
    artifacts = api(f"repos/{repo}/actions/runs/{run['id']}/artifacts?per_page=100")["artifacts"]
    usable = [a for a in artifacts if a["name"] == ARTIFACT and not a["expired"]]
    if len(usable) != 1 or usable[0]["size_in_bytes"] > MAX_ARTIFACT:
        post_status(api, revision, Outcome.UNAVAILABLE, "error", run_id)
        print("No usable coverage artifact")
        return None
    post_status(api, revision, Outcome.RUNNING, "pending", run_id)
    return {
        "start": "true",
        "pr": revision.pr,
        "head": revision.head,
        "base": revision.base,
        "config": revision.analysis_config,
        "artifact": usable[0]["id"],
        "head_ref": re.sub(r"[^A-Za-z0-9._/-]", "-", pull["head"]["ref"])[:200],
    }


def read_member(archive, name, limit):
    with archive.open(name) as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise Unavailable(f"{name} is too large")
    return data


def sanitize_coverage(data, sources):
    """Rebuild a Cobertura report from line data only, for files that exist under ``sources/src``.

    The numbers are reported by the pull request's own test run and cannot be proven truthful.
    """
    try:
        text = data.decode("utf-8")
        if "<!DOCTYPE" in text or "<!ENTITY" in text:
            raise Unavailable("coverage report declares a DTD")
        parsed = ET.fromstring(text)  # a str is always read as UTF-8, whatever it declares
    except (UnicodeDecodeError, ET.ParseError) as error:
        raise Unavailable("coverage report is not valid XML") from error
    if parsed.tag != "coverage":
        raise Unavailable("coverage report has an unexpected root")

    root = sources.resolve()
    files = {}
    for item in parsed.iter("class"):
        name = item.get("filename", "")
        if not re.fullmatch(r"[A-Za-z0-9_./-]+\.py", name) or ".." in name.split("/"):
            continue
        for candidate in (f"src/emhass/{name}", name):
            path = (root / candidate).resolve()
            if (
                candidate.startswith("src/")
                and path.is_relative_to(root / "src")
                and path.is_file()
            ):
                lines = files.setdefault(candidate, {})
                for line in item.iter("line"):
                    number, hits = line.get("number", ""), line.get("hits", "")
                    if not re.fullmatch(r"[1-9]\d{0,6}", number):
                        continue
                    if not re.fullmatch(r"\d{1,12}", hits):
                        continue
                    attributes = {"number": number, "hits": hits}
                    condition = line.get("condition-coverage", "")
                    if re.fullmatch(r"\d{1,3}% \(\d{1,6}/\d{1,6}\)", condition):
                        attributes |= {"branch": "true", "condition-coverage": condition}
                    lines[int(number)] = attributes
                break
    if not any(files.values()):
        raise Unavailable("coverage report covers no source file of this pull request")

    report = ET.Element("coverage", version="1")
    ET.SubElement(ET.SubElement(report, "sources"), "source").text = str(root)
    package = ET.SubElement(ET.SubElement(report, "packages"), "package", name="emhass")
    classes = ET.SubElement(package, "classes")
    for filename, lines in sorted(files.items()):
        item = ET.SubElement(classes, "class", name=filename, filename=filename)
        holder = ET.SubElement(item, "lines")
        for number in sorted(lines):
            ET.SubElement(holder, "line", lines[number])
    return ET.tostring(report, encoding="utf-8", xml_declaration=True)


def git(directory, *args):
    """Git with no user or system configuration, hooks, credentials or symlink materialisation."""
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(directory),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_AUTHOR_NAME": "sonar",
        "GIT_AUTHOR_EMAIL": "sonar@invalid",
        "GIT_COMMITTER_NAME": "sonar",
        "GIT_COMMITTER_EMAIL": "sonar@invalid",
    }
    if "SYSTEMROOT" in os.environ:  # needed only to run the tests on Windows
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    command = ["git", "-c", "core.hooksPath=" + os.devnull, "-c", "core.symlinks=false"]
    done = subprocess.run(
        [*command, "-C", str(directory), *args], env=env, capture_output=True, text=True
    )
    if done.returncode:
        raise Unavailable(f"git {args[0]} failed: {done.stderr.strip()[:300]}")
    return done.stdout.strip()


def checkout_merge(directory, remote, pr, head, base):
    """Check out the merge of ``head`` into ``base``, computed here rather than taken on trust.

    Forks share the object store of the repository, so a merge commit named by an artifact could
    hold any tree. Only ``base`` is taken from the artifact, and only if it is on master.
    """
    if not _SHA.fullmatch(base) or not _SHA.fullmatch(head):
        raise Unavailable("invalid commit identifier")
    directory.mkdir(parents=True)
    git(directory, "init", "-q")
    git(
        directory,
        "fetch",
        "-q",
        "--no-tags",
        remote,
        "+refs/heads/master:refs/remotes/origin/master",
    )
    git(directory, "fetch", "-q", "--no-tags", remote, f"refs/pull/{int(pr)}/head")
    if git(directory, "rev-parse", "FETCH_HEAD") != head:
        raise Unavailable("the pull request head moved")
    git(directory, "merge-base", "--is-ancestor", base, "refs/remotes/origin/master")
    tree = git(directory, "merge-tree", "--write-tree", base, head).splitlines()[0]
    merged = git(directory, "commit-tree", tree, "-p", base, "-p", head, "-m", "analysis merge")
    git(directory, "checkout", "-q", "--detach", merged)


def write_settings(trusted, sources, *, pr, head, head_ref, coverage):
    """Replace any contributor Sonar settings with the trusted ones plus the PR identity."""
    for name in ("sonar-project.properties", ".scannerwork", "coverage.xml"):
        target = sources / name
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        else:
            target.unlink(missing_ok=True)
    (sources / "coverage.xml").write_bytes(coverage)
    settings = (trusted / "sonar-project.properties").read_text(encoding="utf-8").rstrip()
    settings += (
        f"\nsonar.pullrequest.key={int(pr)}"
        f"\nsonar.pullrequest.branch={head_ref}"
        "\nsonar.pullrequest.base=master"
        f"\nsonar.scm.revision={head}\n"
    )
    (sources / "sonar-project.properties").write_text(settings, encoding="utf-8")


def prepare(api, env, trusted):
    repo, sources = env["GITHUB_REPOSITORY"], Path(env["SOURCES"]).resolve()
    data = api(f"repos/{repo}/actions/artifacts/{int(env['ARTIFACT_ID'])}/zip", raw=True)
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        base = read_member(archive, "sonar-base.txt", 100).decode("ascii").strip()
        report = read_member(archive, "coverage.xml", MAX_COVERAGE)
    except (zipfile.BadZipFile, KeyError, UnicodeDecodeError) as error:
        raise Unavailable("coverage artifact is malformed") from error
    checkout_merge(sources, f"https://github.com/{repo}.git", env["PR"], env["HEAD_SHA"], base)
    write_settings(
        trusted,
        sources,
        pr=env["PR"],
        head=env["HEAD_SHA"],
        head_ref=env["HEAD_REF"],
        coverage=sanitize_coverage(report, sources),
    )


def verdict(report_task, pr, token, fetch=public_json, sleep=time.sleep):
    """passed or failed_gate only for a finished server analysis of this pull request."""
    try:
        lines = report_task.read_text(encoding="utf-8").splitlines()
        task_id = dict(line.split("=", 1) for line in lines if "=" in line)["ceTaskId"]
        query = urllib.parse.urlencode({"id": task_id})
        for _ in range(60):
            task = fetch(f"{SONAR_HOST}/api/ce/task?{query}", token)["task"]
            if task["status"] not in ("PENDING", "IN_PROGRESS"):
                break
            sleep(5)
        if task["status"] != "SUCCESS" or str(task.get("pullRequest")) != str(pr):
            return Outcome.UNAVAILABLE
        query = urllib.parse.urlencode({"analysisId": task["analysisId"]})
        gate = fetch(f"{SONAR_HOST}/api/qualitygates/project_status?{query}", token)
        status = gate["projectStatus"]["status"]
    except (OSError, KeyError, ValueError):
        return Outcome.UNAVAILABLE
    return {"OK": Outcome.PASSED, "ERROR": Outcome.FAILED_GATE}.get(status, Outcome.UNAVAILABLE)


def report(api, env):
    """Publish the result on the original PR, unless it was superseded."""
    repo, head, run_id = env["GITHUB_REPOSITORY"], env["HEAD_SHA"], env["GITHUB_RUN_ID"]
    revision = Revision(repo, int(env["PR"]), head, env["BASE_SHA"], env["CONFIG"])
    for status in latest_statuses(api, repo, head):
        match = _RECORD.fullmatch(status["description"] or "")
        if match and int(match[1]) == revision.pr and run_id_of(status) > int(run_id):
            return  # a later run owns the status of this head
    try:
        outcome = Outcome(env.get("OUTCOME") or "")
    except ValueError:
        outcome = Outcome.UNAVAILABLE
    if env.get("SCAN_RESULT") == "cancelled":
        outcome = Outcome.CANCELLED
    pull = api(f"repos/{repo}/pulls/{revision.pr}")
    current = Revision(repo, revision.pr, pull["head"]["sha"], pull["base"]["sha"], env["CONFIG"])
    states = {Outcome.PASSED: "success", Outcome.FAILED_GATE: "failure"}
    is_open = pull["state"] == "open" and not shared_head(api, repo, revision.pr, head)
    if can_publish(Record(revision, outcome), current, is_open=is_open):
        post_status(api, revision, outcome, states.get(outcome, "error"), run_id)
    else:
        post_status(api, revision, Outcome.CANCELLED, "error", run_id)


def main(command):
    env = os.environ
    trusted = Path(__file__).resolve().parents[2]
    if command == "resolve":
        payload = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        gate = quality_gate()
        result = resolve(
            gh,
            env["GITHUB_EVENT_NAME"],
            payload,
            repo=env["GITHUB_REPOSITORY"],
            actor=env["GITHUB_ACTOR"],
            config=fingerprint(trusted, gate),
            reusable=gate is not None,
            run_id=env["GITHUB_RUN_ID"],
        )
        output(**(result or {"start": "false"}))
    elif command == "prepare":
        prepare(gh, env, trusted)
    elif command == "verdict":
        outcome = verdict(Path(env["REPORT_TASK"]), env["PR"], env["SONAR_TOKEN"])
        output(outcome=outcome)
        print(f"Quality gate: {outcome}")
        if outcome != Outcome.PASSED:
            sys.exit(1)
    elif command == "report":
        report(gh, env)
    else:
        sys.exit(f"unknown command {command}")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Unavailable as error:
        sys.exit(f"Sonar analysis unavailable: {error}")
