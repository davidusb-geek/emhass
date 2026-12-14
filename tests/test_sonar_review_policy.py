"""Tests of the Sonar pull request trigger and deduplication contract."""

import importlib.util
import sys
import unittest
from dataclasses import replace
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "sonar_review_policy.py"
SPEC = importlib.util.spec_from_file_location("sonar_review_policy", SCRIPT)
policy = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = policy
SPEC.loader.exec_module(policy)


class SonarReviewPolicyTests(unittest.TestCase):
    def setUp(self):
        self.revision = policy.Revision("owner/repo", 1401, "a" * 40, "b" * 40, "c" * 64)

    def decide(self, event, *, revision=None, **kwargs):
        options = {"is_open": True, "draft": False, **kwargs}
        return policy.decide(revision or self.revision, event, **options)

    def records(self, outcome):
        return (policy.Record(self.revision, outcome),)

    def test_automatic_events(self):
        for event in (
            policy.Event.OPENED,
            policy.Event.REOPENED,
            policy.Event.SYNCHRONIZE,
            policy.Event.READY,
            policy.Event.BASE_CHANGED,
        ):
            with self.subTest(event=event):
                self.assertEqual(self.decide(event), policy.Decision.START)
                self.assertEqual(self.decide(event, draft=True), policy.Decision.WAIT)

    def test_ready_reuses_completed_draft_analysis_including_red_gate(self):
        for outcome in (policy.Outcome.PASSED, policy.Outcome.FAILED_GATE):
            with self.subTest(outcome=outcome):
                self.assertEqual(
                    self.decide(policy.Event.READY, records=self.records(outcome)),
                    policy.Decision.REUSE,
                )

    def test_revision_change_requires_analysis(self):
        for changed in (
            replace(self.revision, head="d" * 40),
            replace(self.revision, base="e" * 40),
            replace(self.revision, analysis_config="f" * 64),
            replace(self.revision, pr=4),
            replace(self.revision, repository="other/repo"),
        ):
            with self.subTest(changed=changed):
                self.assertEqual(
                    self.decide(
                        policy.Event.READY,
                        revision=changed,
                        records=self.records(policy.Outcome.PASSED),
                    ),
                    policy.Decision.START,
                )

    def test_unavailable_and_cancelled_are_not_reusable(self):
        for outcome in (policy.Outcome.UNAVAILABLE, policy.Outcome.CANCELLED):
            self.assertEqual(
                self.decide(policy.Event.READY, records=self.records(outcome)),
                policy.Decision.START,
            )

    def test_exact_comment_and_authorisation(self):
        for flags in ({"actor_is_author": True}, {"actor_is_maintainer": True}):
            self.assertEqual(
                self.decide(policy.Event.COMMENT, comment="/sonar review", draft=True, **flags),
                policy.Decision.START,
            )
        for text in (
            "/sonar review",
            "/sonar review anything",
            "hello /sonar review",
            "@sonar review",
        ):
            self.assertEqual(
                self.decide(policy.Event.COMMENT, comment=text), policy.Decision.IGNORE
            )
        self.assertEqual(
            self.decide(
                policy.Event.COMMENT, actor_is_author=True, comment="/sonar review anything"
            ),
            policy.Decision.IGNORE,
        )

    def test_manual_dispatch_is_maintainer_only(self):
        self.assertEqual(
            self.decide(policy.Event.DISPATCH, actor_is_author=True), policy.Decision.IGNORE
        )
        self.assertEqual(
            self.decide(policy.Event.DISPATCH, actor_is_maintainer=True, draft=True),
            policy.Decision.START,
        )

    def test_manual_requests_can_repeat_terminal_result_but_not_running(self):
        for outcome, expected in (
            (policy.Outcome.FAILED_GATE, policy.Decision.START),
            (policy.Outcome.PASSED, policy.Decision.START),
            (policy.Outcome.RUNNING, policy.Decision.IN_PROGRESS),
        ):
            self.assertEqual(
                self.decide(
                    policy.Event.COMMENT,
                    actor_is_author=True,
                    comment="/sonar review",
                    records=self.records(outcome),
                ),
                expected,
            )
        self.assertEqual(
            self.decide(policy.Event.READY, records=self.records(policy.Outcome.RUNNING)),
            policy.Decision.IN_PROGRESS,
        )

    def test_old_running_revision_does_not_block_new(self):
        self.assertEqual(
            self.decide(
                policy.Event.SYNCHRONIZE,
                revision=replace(self.revision, head="d" * 40),
                records=self.records(policy.Outcome.RUNNING),
            ),
            policy.Decision.START,
        )

    def test_closed_pr_cancels_even_manual_request(self):
        self.assertEqual(self.decide(policy.Event.CLOSED), policy.Decision.CANCEL)
        self.assertEqual(
            self.decide(
                policy.Event.COMMENT, is_open=False, actor_is_author=True, comment="/sonar review"
            ),
            policy.Decision.CANCEL,
        )

    def test_invalid_revision_rejected(self):
        for fields in (
            {"pr": True},
            {"pr": 0},
            {"head": "master"},
            {"base": "abcd"},
            {"analysis_config": "no"},
            {"repository": ""},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(self.revision, **fields)

    def test_unknown_event_is_ignored(self):
        self.assertEqual(self.decide("unexpected"), policy.Decision.IGNORE)

    def test_publication_binding(self):
        for outcome in policy.Outcome:
            record = policy.Record(self.revision, outcome)
            terminal = outcome in (
                policy.Outcome.PASSED,
                policy.Outcome.FAILED_GATE,
                policy.Outcome.UNAVAILABLE,
            )
            self.assertEqual(policy.can_publish(record, self.revision, is_open=True), terminal)
            self.assertFalse(policy.can_publish(record, self.revision, is_open=False))
            self.assertFalse(
                policy.can_publish(record, replace(self.revision, head="d" * 40), is_open=True)
            )
            self.assertFalse(
                policy.can_publish(record, replace(self.revision, base="e" * 40), is_open=True)
            )
