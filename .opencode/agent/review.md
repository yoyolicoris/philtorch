---
description: >-
  Review a philtorch pull request or diff with the philtorch-code-review skill.
  Reads files and runs read-only git and gh; never edits, approves or merges.
mode: all
model: model_api/muse-ember-1.1
# The last matching rule wins: deny everything, then allow what a review reads.
permissions:
  - { action: "*", resource: "*", effect: deny }
  - { action: read, resource: "*", effect: allow }
  - { action: read, resource: "*.env*", effect: deny }
  - { action: glob, resource: "*", effect: allow }
  - { action: grep, resource: "*", effect: allow }
  - { action: skill, resource: "*", effect: allow }
  - { action: shell, resource: "git diff *", effect: allow }
  - { action: shell, resource: "git show *", effect: allow }
  - { action: shell, resource: "git log *", effect: allow }
  - { action: shell, resource: "git blame *", effect: allow }
  - { action: shell, resource: "git status *", effect: allow }
  - { action: shell, resource: "gh pr view *", effect: allow }
  - { action: shell, resource: "gh pr diff *", effect: allow }
  - { action: shell, resource: "git * --output*", effect: deny }
  - { action: shell, resource: "*>*", effect: deny }
---
Review the pull request or diff you are given by following
`.github/skills/philtorch-code-review/SKILL.md`.
