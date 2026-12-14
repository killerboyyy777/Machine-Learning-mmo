#!/usr/bin/env bash
# Re-apply the master branch protection ruleset (#96, spec in #132).
# Run after repo creation, transfer, or settings reset:
#     bash scripts/enable-protection.sh
# Requires: gh CLI authenticated as a repo admin, repo public or Pro.
# Notes (learned applying it):
# - Inline -f values do NOT work: the API needs real JSON objects, so the
#   payload goes through a file.
# - Status-check contexts are BARE job names ("Unit, ..."), not
#   "Workflow / Job" -- the prefixed form never matches and merges stay
#   blocked forever.
# - No pull_request rule on purpose: the owner cannot approve their own
#   PRs, so any approval requirement deadlocks solo-dev merges. Re-add
#   required_approving_review_count when a second human joins.
# - Security workflow jobs (CodeQL, Dependency review, Secret scan) stay
#   NON-required on purpose (#138): dependency-review SKIPs on push and the
#   weekly jobs SKIP on PRs, so requiring them would block every merge.
#   Do not add them to required_status_checks below.
set -euo pipefail
PAYLOAD="$(mktemp)"
trap 'rm -f "$PAYLOAD"' EXIT
cat > "$PAYLOAD" <<'JSON'
{
  "name": "Master Branch Protection",
  "target": "branch",
  "enforcement": "active",
  "conditions": {"ref_name": {"include": ["refs/heads/master"], "exclude": []}},
  "rules": [
    {"type": "required_status_checks", "parameters": {
      "strict_required_status_checks_policy": true,
      "required_status_checks": [
        {"context": "Unit, grind, conductor (py3.12)"},
        {"context": "Unit, grind, conductor (py3.14)"},
        {"context": "Live protocol + ML env (py3.12)"},
        {"context": "Live protocol + ML env (py3.14)"},
        {"context": "Checkpoint save/load round-trip (needs torch)"},
        {"context": "Dependency audit (pip-audit)"},
        {"context": "Full-repository Ruff + Black"},
        {"context": "Dashboard smoke (node stub + headless Firefox)"},
        {"context": "Opt-in Redis client (in-process RESP, no service)"},
        {"context": "Docker image build + container health"}
      ]}},
    {"type": "non_fast_forward"},
    {"type": "deletion"}
  ]
}
JSON
# The ruleset id is per repository and gone after a transfer or settings
# reset, so look it up by name. Update it in place when it exists; a POST for
# an existing name would create a second active ruleset.
REPO="killerboyyy777/Machine-Learning-mmo"
RULESET_NAME="Master Branch Protection"
RULESET_ID="$(gh api "repos/$REPO/rulesets?per_page=100" \
  --jq "first(.[] | select(.name == \"$RULESET_NAME\") | .id)")"
if [ -n "$RULESET_ID" ] && [ "$RULESET_ID" != "null" ]; then
  gh api --method PUT "repos/$REPO/rulesets/$RULESET_ID" \
    --input "$PAYLOAD" --jq '{id, name, enforcement}'
else
  gh api --method POST "repos/$REPO/rulesets" \
    --input "$PAYLOAD" --jq '{id, name, enforcement}'
fi
echo "Branch protection ruleset applied."
