coderabbitai Bot
commented
2 hours ago
• 
Explain Change →

Automatic approval withheld

1 CodeRabbit review thread is still open and must be resolved first:

Thread 1
Resolve them on the pull request, or post @coderabbitai approve as a new top-level comment to resolve them and request approval.

Commit: 393f959c6179.

No actionable comments were generated in the recent review.

Summary
Merge Risk:  Low · up to 393f9
Pre-merge checks: Passed 4
Finishing Touches
 Autofix · Keep fixing CodeRabbit findings and required CI, and resolving merge conflicts
Thanks for using CodeRabbit! It's free for OSS, and your support helps us grow. If you like it, consider giving us a shout-out.

Share
 Recent review info
coderabbitai[bot]
coderabbitai Bot requested changes 2 hours ago
coderabbitai Bot
left a comment
Review comments
Inline Comments
  Major · 1
Align the matching message with the log-contract tests.
  Minor · 1
Compare discharge efficiency before declaring both efficiencies matched.
 Ask CodeRabbit to fix comments on this review
 Prompt to fix all issues
 Review info
src/emhass/command_line.py
    )
    eta_matches = False
    try:
        eta_matches = round(float(configured_eta), 4) == round(float(identified_eta), 4)
@coderabbitai
coderabbitai Bot
2 hours ago
 Minor · Functional Correctness · Quick win

Compare discharge efficiency before declaring both efficiencies matched.

With configured charge efficiency 0.9747, discharge efficiency 0.90, and identified symmetric efficiency 0.9747, this comparison returns true. These independent settings remain distinct during configuration normalization (src/emhass/utils.py:3163-3176, src/emhass/utils.py:9216-9270).

If capacity also matches, the helper incorrectly says no change is recommended. If capacity differs, the capacity-only branch incorrectly says both efficiencies match. Previously, the helper recommended updating both efficiencies for this input.

Require both configured efficiencies to match before setting eta_matches. Apply the check to scalar and per-battery configurations. Publishing is unaffected; the defect is incorrect advisory text.

 Prompt to fix issue
@JoshC1994	Reply...
src/emhass/command_line.py
Resolved
Comment on lines +1706 to +1708
            "Battery%s identification: configured battery_nominal_energy_capacity "
            "(%.2f kWh) and battery_charge_efficiency / battery_discharge_efficiency "
            "(%s) already match the identified values; no change recommended.",
@coderabbitai
coderabbitai Bot
2 hours ago
• 
 Major · Functional Correctness · Quick win

Align the matching message with the log-contract tests.

For the matching fixture, this branch emits Battery identification: configured ...; no change recommended. The new exact-string test expects Battery identification recommendation: no change needed, configured ... already match the identified values.

This also breaks the existing prefix assertion at tests/test_battery_identification_log_safety.py:270 and the malformed-RTE subtests at tests/test_battery_identification_log_safety.py:126-149. Both inspected CI workflows collect these tests.

Use the expected matching message here. This preserves the recommendation prefix without recommending an unnecessary update. These failures follow from static string comparison; tests were not executed.

 Prompt to fix issue
✅ Addressed in commit 393f959

