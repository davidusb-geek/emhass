"""SonarQube Cloud analysis of pull requests the CodeCov job cannot scan (forks and Dependabot).

Called by .github/workflows/sonar-pr.yaml with code from the default branch. Pull request sources,
artifacts and event text are data: nothing from them is imported or executed.
"""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

MARK = "<!-- sonar-pr -->"
BOT = "github-actions[bot]"
TRIGGERS = (".github/workflows/codecov.yaml", ".github/workflows/sonar-pr-ready.yaml")
TRUSTED_ASSOCIATIONS = ("OWNER", "MEMBER", "COLLABORATOR")
STATES = {"waiting": "pending", "running": "pending", "passed": "success", "failed": "failure"}
MAX_ATTEMPTS = 3
MAX_ARTIFACT = 20 * 1024 * 1024
MAX_COVERAGE = 50 * 1024 * 1024


class Unavailable(Exception):
    """The analysis cannot be completed for this revision."""


def gh(path, *, fields=None, method=None, raw=False):
    """Call the GitHub API with the gh CLI. Arguments are passed as a list, never to a shell."""
    command = ["gh", "api", path] + (["--method", method] if method else [])
    for key, value in (fields or {}).items():
        command += ["-f", f"{key}={value}"]
    done = subprocess.run(command, capture_output=True, check=True)
    return done.stdout if raw else json.loads(done.stdout)


def run_url(repo, run_id):
    return f"https://github.com/{repo}/actions/runs/{run_id}"


def url_run_id(url):
    return int(url.rsplit("/", 1)[-1])


def history(api, repo, head, pr):
    """This controller's statuses for one PR head, newest first, as (word, coverage run, url)."""
    found = []
    for status in api(f"repos/{repo}/commits/{head}/statuses?per_page=100"):
        if status["context"] == f"sonar/pr-{pr}" and status["creator"]["login"] == BOT:
            word, _, rest = (status["description"] or "").partition(" ")
            run = re.search(r"\brun (\d+)", rest)
            found.append((word, run and int(run[1]), status["target_url"]))
    return found


def post(api, repo, head, pr, word, url, *, run=None, base=None):
    """One context per PR, so PRs sharing a head commit cannot overwrite each other."""
    description = word
    if run:
        description += f" | run {run}"
    if base:
        description += f" | base {base[:7]}"
    if word in ("passed", "failed"):
        description += " | coverage self-reported"
    api(
        f"repos/{repo}/statuses/{head}",
        fields={
            "state": STATES.get(word, "error"),
            "context": f"sonar/pr-{pr}",
            "description": description,
            "target_url": url,
        },
    )


def say(api, repo, pr, text, *, create=True):
    """Keep one reply per PR, edited in place, so repeated requests add no comments."""
    body = f"{MARK}\n**SonarQube:** {text}"
    for page in range(1, 11):
        comments = api(f"repos/{repo}/issues/{pr}/comments?per_page=100&page={page}")
        for comment in comments:
            if comment["user"]["login"] == BOT and comment["body"].startswith(MARK):
                path = f"repos/{repo}/issues/comments/{comment['id']}"
                api(path, fields={"body": body}, method="PATCH")
                return
        if len(comments) < 100:
            break
    if create:
        api(f"repos/{repo}/issues/{pr}/comments", fields={"body": body})


def is_external(pull, repo):
    """Whether the CodeCov job has no secrets for this PR, so this workflow has to analyse it."""
    source = pull["head"]["repo"]
    if source is None:
        return False
    return source["full_name"] != repo or pull["user"]["login"] == "dependabot[bot]"


def find_pull(api, repo, run):
    """The open PR whose current head is the head of a finished workflow run, or None if stale."""
    owner = run["head_repository"]["owner"]["login"]
    query = {"state": "open", "base": "master", "head": f"{owner}:{run['head_branch']}"}
    for pull in api(f"repos/{repo}/pulls?{urllib.parse.urlencode(query)}"):
        if pull["head"]["sha"] == run["head_sha"]:
            return pull
    return None


def coverage_run(api, repo, pull):
    """The newest unprivileged test run of the PR head, or None."""
    runs = api(
        f"repos/{repo}/actions/workflows/codecov.yaml/runs"
        f"?event=pull_request&head_sha={pull['head']['sha']}&per_page=20"
    )["workflow_runs"]
    source = pull["head"]["repo"]["full_name"]
    mine = [r for r in runs if (r["head_repository"] or {}).get("full_name") == source]
    return max(mine, key=lambda r: r["id"], default=None)


def requested_pull(api, event_name, payload, repo):
    """The PR an event is about, or None when the event must be ignored."""
    if event_name == "workflow_run":
        run = payload["workflow_run"]
        if run["event"] != "pull_request" or run["path"].split("@")[0] not in TRIGGERS:
            return None
        return find_pull(api, repo, run)
    if event_name == "workflow_dispatch":
        return api(f"repos/{repo}/pulls/{int(payload['inputs']['pr'])}")
    comment = payload.get("comment", {})
    if "pull_request" not in payload.get("issue", {}) or comment["body"].strip() != "/sonar review":
        return None
    pull = api(f"repos/{repo}/pulls/{int(payload['issue']['number'])}")
    author = comment["user"]["id"] == pull["user"]["id"]
    if author or comment["author_association"] in TRUSTED_ASSOCIATIONS:
        return pull
    reactions = f"repos/{repo}/issues/comments/{int(comment['id'])}/reactions"
    api(reactions, fields={"content": "-1"})
    return None


def resolve(api, event_name, payload, *, repo, run_id):
    """Decide whether to analyse, answering manual requests. Returns scan job inputs or None."""
    pull = requested_pull(api, event_name, payload, repo)
    if pull is None:
        return None
    pr, head = pull["number"], pull["head"]["sha"]
    manual = event_name != "workflow_run"
    force = event_name == "workflow_dispatch"  # only users with write access can dispatch
    here = run_url(repo, run_id)

    def answer(text):
        if manual:
            say(api, repo, pr, text)

    if pull["state"] != "open" or pull["base"]["ref"] != "master":
        return answer("Refused: only open pull requests into `master` are analysed.")
    if not is_external(pull, repo):
        return answer(
            "The `CodeCov` check already runs Sonar for this branch. Re-run it to repeat."
        )

    past = history(api, repo, head, pr)
    word, analysed, url = past[0] if past else (None, None, None)
    if not manual and pull["draft"] and word != "waiting":
        return None
    if word == "running":
        if api(f"repos/{repo}/actions/runs/{url_run_id(url)}")["status"] != "completed":
            return answer(f"An analysis of this commit is already [running]({url}).")

    run = coverage_run(api, repo, pull)
    if run is None or run["status"] != "completed" or run["conclusion"] == "action_required":
        # A conflicted PR never gets a test run; GitHub reports that late, so require a clean one.
        if run is None and pull.get("mergeable") is not True:
            return answer(
                "No `CodeCov` run exists for this commit. Resolve any conflicts with `master`, "
                "then comment `/sonar review` again."
            )
        if word != "waiting":
            post(api, repo, head, pr, "waiting", here)
        return answer(
            "Queued until the `CodeCov` tests of this commit finish. "
            "A first-time contributor's run needs a maintainer's approval."
        )
    if not force and word in ("passed", "failed") and analysed == run["id"]:
        return answer(
            f"Already analysed: **{word}** ([run]({url})). "
            "A maintainer can force a repeat from the Actions page."
        )
    attempts = sum(w == "unavailable" and r == run["id"] for w, r, _ in past)
    if not force and attempts >= MAX_ATTEMPTS:
        return answer(
            f"Refused after {MAX_ATTEMPTS} unavailable attempts. "
            "A maintainer can force another from the Actions page."
        )

    artifacts = api(f"repos/{repo}/actions/runs/{run['id']}/artifacts?per_page=100")["artifacts"]
    usable = [a for a in artifacts if a["name"] == "sonar-coverage" and not a["expired"]]
    if len(usable) != 1 or usable[0]["size_in_bytes"] > MAX_ARTIFACT:
        post(api, repo, head, pr, "unavailable", here, run=run["id"])
        return answer(
            "Unavailable: the `CodeCov` run of this commit has no saved coverage (tests failed, it "
            "expired, or it predates this workflow). Push a commit, or close and reopen the pull "
            "request, to run the tests again."
        )
    post(api, repo, head, pr, "running", here, run=run["id"])
    say(api, repo, pr, f"Analysis of `{head[:7]}` is [running]({here}).", create=manual)
    return {
        "start": "true",
        "pr": pr,
        "head": head,
        "run": run["id"],
        "artifact": usable[0]["id"],
        "tested": run["created_at"],
        "head_ref": re.sub(r"[^A-Za-z0-9._/-]", "-", pull["head"]["ref"])[:200],
    }


def check_coverage(data, workspace, sources):
    """Accept a plain Cobertura report and point its source paths at the fetched sources.

    The numbers come from the pull request's own test run and cannot be proven truthful.
    """
    try:
        text = data.decode("utf-8")
        if "<!DOCTYPE" in text or "<!ENTITY" in text:
            raise Unavailable("coverage report declares a DTD")
        if ET.fromstring(text).tag != "coverage":
            raise Unavailable("coverage report has an unexpected root")
    except (UnicodeDecodeError, ET.ParseError) as error:
        raise Unavailable("coverage report is not valid XML") from error
    return text.replace(f"<source>{workspace}", f"<source>{sources}")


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


def checkout_merge(directory, remote, pr, head, tested_at):
    """Check out the merge of ``head`` into the ``master`` of the test run, and return that base.

    CodeCov measured coverage on such a merge. The base is inferred, not recorded: the last
    first-parent commit on master dated before the run was created, so nothing the pull request
    writes can choose it. It can differ from the base the tests used (for example a commit made
    before the run but pushed to master after it).
    """
    stamp = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"
    if not re.fullmatch(r"[0-9a-f]{40}", head) or not re.fullmatch(stamp, tested_at):
        raise Unavailable("invalid commit or test time")
    directory.mkdir(parents=True)
    git(directory, "init", "-q")
    master = "+refs/heads/master:refs/remotes/origin/master"
    git(directory, "fetch", "-q", "--no-tags", remote, master)
    git(directory, "fetch", "-q", "--no-tags", remote, f"refs/pull/{int(pr)}/head")
    if git(directory, "rev-parse", "FETCH_HEAD") != head:
        raise Unavailable("the pull request head moved")
    newest = ["rev-list", "-1", "--first-parent", f"--before={tested_at}"]
    base = git(directory, *newest, "refs/remotes/origin/master")
    if not base:
        raise Unavailable("master has no commit from before the test run")
    tree = git(directory, "merge-tree", "--write-tree", base, head).splitlines()[0]
    merged = git(directory, "commit-tree", tree, "-p", base, "-p", head, "-m", "analysis merge")
    git(directory, "checkout", "-q", "--detach", merged)
    return base


def write_settings(trusted, sources, *, pr, head, head_ref, coverage):
    """Replace any contributor Sonar settings with the trusted ones plus the PR identity."""
    for name in ("sonar-project.properties", ".scannerwork", "coverage.xml"):
        target = sources / name
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        else:
            target.unlink(missing_ok=True)
    (sources / "coverage.xml").write_text(coverage, encoding="utf-8")
    settings = (trusted / "sonar-project.properties").read_text(encoding="utf-8").rstrip()
    settings += (
        f"\nsonar.pullrequest.key={int(pr)}"
        f"\nsonar.pullrequest.branch={head_ref}"
        "\nsonar.pullrequest.base=master"
        f"\nsonar.scm.revision={head}\n"
    )
    (sources / "sonar-project.properties").write_text(settings, encoding="utf-8")


def prepare(api, env, trusted):
    """Fetch the artifact and sources. Returns the base commit that is being analysed."""
    repo, sources = env["GITHUB_REPOSITORY"], Path(env["SOURCES"]).resolve()
    data = api(f"repos/{repo}/actions/artifacts/{int(env['ARTIFACT_ID'])}/zip", raw=True)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(item.file_size for item in archive.infolist()) > MAX_COVERAGE:
                raise Unavailable("coverage artifact is too large")
            report = archive.read("coverage.xml")
    except (zipfile.BadZipFile, KeyError) as error:
        raise Unavailable("coverage artifact is malformed") from error
    remote = f"https://github.com/{repo}.git"
    base = checkout_merge(sources, remote, env["PR"], env["HEAD_SHA"], env["TESTED_AT"])
    write_settings(
        trusted,
        sources,
        pr=env["PR"],
        head=env["HEAD_SHA"],
        head_ref=env["HEAD_REF"],
        coverage=check_coverage(report, env["GITHUB_WORKSPACE"], sources),
    )
    return base


def report(api, env):
    """Publish the result on the original PR, unless it was superseded."""
    repo, head, pr = env["GITHUB_REPOSITORY"], env["HEAD_SHA"], int(env["PR"])
    run_id = int(env["GITHUB_RUN_ID"])
    past = history(api, repo, head, pr)
    if past and url_run_id(past[0][2]) > run_id:
        return  # a later run owns this status
    pull = api(f"repos/{repo}/pulls/{pr}")
    current = (pull["state"], pull["base"]["ref"], pull["head"]["sha"]) == ("open", "master", head)
    word = {"PASSED": "passed", "FAILED": "failed"}.get(env.get("GATE"), "unavailable")
    if env.get("SCAN_RESULT") == "cancelled" or not current:
        word = "superseded"
    url = run_url(repo, run_id)
    post(api, repo, head, pr, word, url, run=env["COVERAGE_RUN"], base=env.get("BASE_SHA"))
    if word in ("passed", "failed"):
        advice = "Coverage comes from the pull request's own tests, so treat it as advisory."
    else:
        advice = "Comment `/sonar review` to retry."
    text = f"**{word}** for `{head[:7]}` ([run]({url})). {advice}"
    say(api, repo, pr, text, create=False)


def main(command):
    env = os.environ
    trusted = Path(__file__).resolve().parents[2]
    if command == "report":
        report(gh, env)
        return
    if command == "resolve":
        payload = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        outputs = resolve(
            gh,
            env["GITHUB_EVENT_NAME"],
            payload,
            repo=env["GITHUB_REPOSITORY"],
            run_id=env["GITHUB_RUN_ID"],
        ) or {"start": "false"}
    elif command == "prepare":
        outputs = {"base": prepare(gh, env, trusted)}
    else:
        sys.exit(f"unknown command {command}")
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
        handle.writelines(f"{key}={value}\n" for key, value in outputs.items())


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Unavailable as error:
        sys.exit(f"Sonar analysis unavailable: {error}")
