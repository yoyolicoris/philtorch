---
name: philtorch-feature
description: Use when asked to work on a philtorch issue or feature, such as "start working on #N", "implement X" or "add Y".
---

# Developing a philtorch feature

The rules are in `AGENTS.md`; this skill is the order in which to apply them, from the request to a reviewed pull request that the maintainer checks and merges.
Load `philtorch-docstring` for every docstring edit and `philtorch-code-review` for every review.
An agent that has the `pytorch-docstring` skill may also load it for PyTorch's docstring form.

## The plan gate

No branch, commit or edit under `philtorch/`, `tests/` or `docs/` before the maintainer approves the plan.
"Get it done", "open the PR tonight" or a maintainer in meetings approve nothing: they set the pace once the plan is agreed.
Until then the work is reading, and prototypes and benchmarks in a scratch directory outside the repository.

## The CI gate

Every push starts CI: Ruff on any branch, the wheel builds on a pull request, and, when a changed file is on the path filter of `build-cuda-wheels.yml`, a paid GPU job on Modal.
Colab runs bill too.
So each push, the opening of the pull request and each Colab run waits for the maintainer's yes to that action, asked with the runs it starts, the paid ones named.
Neither an approved plan nor an earlier yes covers a later push.
Batch the commits, so that one push carries a round of fixes.

| Thought | Reality |
|---|---|
| "They're away; I'll post the plan and start coding meanwhile." | Post the plan with its questions, and stop. |
| "This default is obvious; I'll state it and go on." | A default users see is a question, with your recommendation. |
| "A draft pull request keeps the open questions safe." | A draft built on a guess is work done on the wrong reading. |
| "The plan is approved, so this push is covered." | Each push gets its own yes, asked with the runs it starts. |
| "The app's Auto-fix is on, so this fix can go up." | That setting only alerts you to failures and reviews; the push still needs its own yes. |

## Steps

1. **Read** the issue and its comments, related open issues and pull requests (`gh issue list`, `gh pr list --search`), the code to change and its neighbours, and any SciPy, MATLAB or PyTorch counterpart, for ideas.
2. **Measure, when speed or memory decides the design.** Prototype the options in a scratch directory and benchmark them against `dev`, as "Commands" in `AGENTS.md` says.
   Time the grid of paths the change can affect, not one case: CPU and GPU, small and large sizes, one and many inputs, and optional arguments absent, shared and batched.
   The tables and the script go on the issue as a `generic` artifact.
3. **Ask** every open decision: scope, signatures, defaults, dtypes, devices, shapes, and designs with trade-offs.
   Ask in one round where the tool has a question dialog; each question stands on its own, and its options start with your recommendation.
   Two sources of open decisions:
   - **The interface against its neighbours.** Write each argument and returned value beside its counterpart in the neighbouring philtorch functions, such as `lfilter`'s `b` and `a`, and in the reference library.
     A quantity the neighbour can express and the new function can't, such as a gain, is an open decision.
     So is an argument whose meaning depends on its Python type or value, such as a number that selects a structure.
     The neighbours decide; a reference library is a source of ideas, not a contract, and PhilTorch keeps differences that suit it better.
     Its idioms, such as MATLAB's options and scalar arguments, are choices to ask about.
   - **Related issues in order of use.** When issues depend on each other, such as a filter and the conversions to and from its parameters, design the one that uses the parameters first, usually the filter, and derive the others from its decisions.
4. **Plan.** Write the `plan` artifact on the issue, or the plan in the session when there is no issue, with the decisions taken: what changes, what stays, the trade-offs and the tests.
   Point the maintainer to it and stop until they approve it.
   Later decisions revise the same plan.
5. **Build.** Branch from an up-to-date `dev`.
   Delegate as "Delegating work" in `AGENTS.md` says, review every diff, and commit locally.
   Docstrings go through `philtorch-docstring`, its fresh reader included.
   Run the tests the change exercises, by name, then `ruff check`, `ruff format --check`, `pixi run cycles` and `pixi run docs`.
6. **Verify the claims.** Every claim the pull request will make, such as unchanged outputs, a speed-up, a memory figure or the coverage of a removed test, has a run on the final code behind it.
   Read each sentence of the body against its own tables.
7. **Review.** A fresh reviewer subagent loads `philtorch-code-review` and gets the diff and the issue, not your conclusions.
   Check every finding against the code.
   Fix the 🔴 and 🟡 ones; take the 🟢 and 💡 ones, and any fix that changes behaviour users see, to the maintainer.
   Review again after fixing, until only 🟢 and 💡 remain.
8. **Open the pull request**, after the CI gate.
   Compare the remote branch with your last push, push (never force without asking), and open the pull request against `dev`.
   Its body follows `.github/pull_request_template.md`, says `Closes #N`, and names the hardware of every table.
   If a changed file is on the CUDA workflow's path filter, the Colab A100 and L4 tests ("Tests and CI" in `AGENTS.md`) are due before the merge: ask for them with the push.
9. **Answer the reviews.** Wait for CI in the background, and for the reviews the pull request has: request none, and check `gh pr view <N> --json reviewRequests,reviews` rather than assume one.
   Read the logs of failed jobs, and each review's summary as well as its threads.
   Check each finding as in step 7 and fix it in a local commit; push the round of fixes after the CI gate, then reply in each thread with the fixing commit or the reason, and resolve it.
   A finding that needs the maintainer gets a reply saying so and stays open.
10. **Hand over** in the session, and stop: merging is the maintainer's.

## Hand-over

- **Pull request:** its link, head commit, CI state, and the reviews it has, if any.
- **Changes:** what it does, in two or three lines.
- **Decisions:** each one the maintainer took, and any you took, with why.
- **Departures from the plan.**
- **Checked:** the tests, builds and benchmarks run, with their numbers.
- **Not checked:** what didn't run, such as MPS, other GPUs or the full suite.
- **Open:** the findings left, and the questions for the maintainer.
