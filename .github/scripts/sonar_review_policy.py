"""Trigger, deduplication and publication decisions for sonar_review.py; no API calls."""

import re
from dataclasses import dataclass
from enum import StrEnum

_SHA = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


class Decision(StrEnum):
    START = "start"
    WAIT = "wait"
    REUSE = "reuse"
    IN_PROGRESS = "in_progress"
    IGNORE = "ignore"
    CANCEL = "cancel"


class Event(StrEnum):
    OPENED = "opened"
    REOPENED = "reopened"
    SYNCHRONIZE = "synchronize"
    READY = "ready_for_review"
    BASE_CHANGED = "base_changed"
    COMMENT = "comment"
    DISPATCH = "dispatch"
    CLOSED = "closed"


class Outcome(StrEnum):
    RUNNING = "running"
    PASSED = "passed"
    FAILED_GATE = "failed_gate"
    UNAVAILABLE = "unavailable"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class Revision:
    repository: str
    pr: int
    head: str
    base: str
    analysis_config: str

    def __post_init__(self):
        if not self.repository or type(self.pr) is not int or self.pr <= 0:
            raise ValueError("invalid repository or PR number")
        if not _SHA.fullmatch(self.head) or not _SHA.fullmatch(self.base):
            raise ValueError("head and base must be full Git commit SHAs")
        if not _DIGEST.fullmatch(self.analysis_config):
            raise ValueError("analysis configuration must be a SHA-256 fingerprint")


@dataclass(frozen=True)
class Record:
    """Only accepted controller-owned records may be supplied, never fork artifacts."""

    revision: Revision
    outcome: Outcome


def decide(
    revision: Revision,
    event: Event,
    *,
    is_open: bool,
    draft: bool,
    actor_is_author: bool = False,
    actor_is_maintainer: bool = False,
    comment: str = "",
    records: tuple[Record, ...] = (),
) -> Decision:
    """Evaluate an event using fresh API facts and trusted controller records.

    This is not a scheduler or authorisation boundary. The caller must authenticate the
    event, resolve the actor's identity and permissions, serialize decisions, and recheck
    the revision immediately before publication. A completed gate is reusable even if red.
    """
    if not isinstance(event, Event):
        return Decision.IGNORE
    if event == Event.CLOSED or not is_open:
        return Decision.CANCEL

    manual = event in (Event.COMMENT, Event.DISPATCH)
    if event == Event.COMMENT and (
        comment.strip() != "/sonar review" or not (actor_is_author or actor_is_maintainer)
    ):
        return Decision.IGNORE
    if event == Event.DISPATCH and not actor_is_maintainer:
        return Decision.IGNORE
    if not manual and draft:
        return Decision.WAIT

    matching = [record.outcome for record in records if record.revision == revision]
    if Outcome.RUNNING in matching:
        return Decision.IN_PROGRESS
    if not manual and any(outcome in (Outcome.PASSED, Outcome.FAILED_GATE) for outcome in matching):
        return Decision.REUSE
    return Decision.START


def can_publish(record: Record, current: Revision, *, is_open: bool) -> bool:
    """Never publish a superseded or non-terminal record as the current verdict."""
    return (
        is_open
        and record.revision == current
        and record.outcome in (Outcome.PASSED, Outcome.FAILED_GATE, Outcome.UNAVAILABLE)
    )
