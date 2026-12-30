# AGENTS.md: Machine-Learning-mmo contributor notes

This file is for humans and agents working in this repo.

## Stack

- The Python server (`src/server.py`) runs the text MMO over WebSocket: port 8765 for the game, 8766 for dashboard HTTP, and 8767 for the GM loopback. The dashboard binds loopback by default; `TEXTMMO_HTTP_HOST` or `--http-host` opts into LAN exposure. The only hard dependency is `websockets`.
- The dashboard is static HTML (`src/dashboard.html`) with no build step and no CDN.
- The ML code lives in `src/ml/` (environment and conductor) and `src/torch_agents/` (CPU DQN farm).
- Tests in `tests/` are script-style suites plus fixtures and helpers. Not every `.py` file there is a standalone test. Use the explicit entrypoints in `.github/workflows/tests.yml`. Some need a live server, torch, Node, or Firefox.

## Rules

- Use ASCII only in code and code comments, with no emoji. Docs may use normal punctuation. Keep diffs tight and avoid drive-by refactors.
- Branch with the prefix `agent/<issue>-<slug>`, or `fix/` or `test/` by kind. Never commit to `master`. Open PRs and never merge them without the main-account review and green checks.
- Assign every unassigned PR to `killerboyyy777-agent` and take it over, regardless of who authored it. A PR explicitly assigned to the main account stays with the main account; leave that one alone. Case decision from 2026-11-25 (#861): take over unassigned agent PRs so no PR stalls without an owner.
- Do not merge a base branch of a stacked PR with `gh pr merge --delete-branch`. The delete closes the child PR, and GitHub then refuses both `gh pr reopen` and a base change on a closed PR. Retarget the child to `master` first. To recover, recreate the ref at the merge SHA with `git push origin <sha>:refs/heads/<branch>`, reopen, and retarget.
- Prove changes before pushing. Name the suites and exit codes in the report.
- Keep black and ruff clean on changed files; CI also runs both across the repository, so a touched legacy file must be clean too.
- Workflows under `.github/workflows/` may be edited when the change requires it; think through the consequences first. Market buy orders and standing bids are real (`cmd_market_buy_order`). Do not add new buy-side trading to agent code unless asked.
- Audit the repo when needed and keep it fully functional, configured, and free of open issues. File verified findings as issues and track them to resolution.
- Clean up unneeded local branches and temp scripts as soon as possible, but never delete without a reason; keep artifacts that live work still needs.
- End a finished wave by pruning its leftovers: `python scripts/prune_worktrees.py worktree <path>` for each worktree, `python scripts/prune_worktrees.py campaign <out-dir>` once the campaign index is published, and `git gc` after a large merge batch. The helper keeps the campaign index and the measurements beside it, drops caches, and refuses any path a running process holds.
- Keep the issue tracker current: update, close, delete, or split issues as work changes. Prefer subagents for research and audits, and keep going without check-in questions.
- Every new pull request needs a subagent review before it is merged, in addition to the main-account review and green CI. Address any requested changes first.
- Rebase a PR once onto current master and push once, then wait for active or queued workflow runs to finish. A new push cancels in-flight required jobs under the concurrency group and leaves stale cancelled checks blocking merge. Rule added 2026-12-30 (#2587) after cancelled required checks blocked a merge.
- Never add Co-Authored-By or any other commit trailer unless asked. Dependabot PRs need a rebase request before merge.
- When you add a rule here, give the date and the incident behind it. Review dated rules when that case ends, and narrow or retire them while keeping real safety boundaries intact.

## Shared work across agents and machines

Multiple agents and machines may work in this repository at once. Keep coordination state in GitHub, where every agent can read it.

- Before starting an issue, search open issues by title and check recent commits for the base SHA, then comment `CLAIM <agent-name> <base-sha>` on the issue and apply `doing`. Move the issue out of `doing` when you open the PR, using `bot-queue` or `done` as fits. Do not claim an issue that another agent already holds.
- Put handoff notes, partial measurements, and decisions in issue comments or plans committed to the repo's plans folder. Notes stored only on one machine do not travel to the next agent.
- Keep machine paths, tokens, local service addresses, and private agent instructions out of this public repository. Put them in private agent config or memory.

## Wiki

The GitHub wiki is the documentation home and a separate repository, pushed directly without a PR. The quick starts, guides, reference pages, glossary, deep dives and release plans live there. Keep it in sync with every release and update. Clone `https://github.com/killerboyyy777/Machine-Learning-mmo.wiki.git` to a local directory, commit there, and push.

The README stays in this repository as a short landing page, because PyPI renders it and it is the package's front door. Keep the facts that tests read from it, and link to the wiki for everything deeper. Keep environment-, machine-, and harness-specific details out of this public repository; put them in private agent config or memory instead.

Keep only the newest release plan page in the wiki, such as `v0.49.1-plan.md`. Older plans bloat the wiki but stay recoverable from the wiki repository's git history. When you publish a new plan, delete the previous one in the same push.

## Comments

Do not sign your work. No `// agent-name:`, `# overlord:`, `# killerboy:`, or similar signature comments anywhere in the codebase.

Write a comment only when it helps the next agent or human understand something the code alone does not say. A comment explains why the code exists, never what it does. If the what needs explaining, rename instead of commenting.

Ask these questions before writing a comment:

- Would an agent reading this cold misunderstand the intent without it?
- Does it record a decision, a trap, or a reason, such as a WebSocket protocol quirk, tick-loop timing, an agent training constraint, or a save format version?
- Will it still be true in six months?

If any answer is no, delete the comment.

The target is zero unnecessary comments. A harmless comment is still an unnecessary comment: if it fails any test above, delete it rather than leaving it in place. `tests/test_source_policy.py` enforces the mechanical subset (signature comments and commented-out code); the rest is enforced in review.

## Writing

All text in this project follows the unslop skill. Apply it to everything an agent writes before committing, publishing, or posting: README, docs, wiki pages, release notes, issue and PR bodies, commit messages, comments, and user-facing strings. Run the skill one line at a time.

Remove em dashes and hyphen dashes used as dashes, AI vocabulary, filler phrases, vague attributions, forced rules of three, passive voice when the actor is known, mid-sentence colons, title-case headings, and generic conclusions. Use straight quotes and sentence case. Name the actor and state facts instead of hedging.

## Proof bar

State what you ran, the exit codes, and what you did not run. In the report, give the branch, the base SHA, the head SHA, a one-line summary of each item, and the files changed.
