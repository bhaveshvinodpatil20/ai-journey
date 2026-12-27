# 2026-12-26: Hindi texts that follow restricted documents were public

- **Project:** 09 Kisan Mitra
- **Status:** the repository is clean; one action item is waiting for GitHub Support, one is not started
- **Written by:** Raj

This is a blameless postmortem. It asks how our process let this happen, not who did it.

## Summary

Kisan Mitra answers from 65 sections of government documents on four farm schemes. For each one we wrote a simple Hindi
version in our own words, and committed all 65 to this public repository. A day later we read the terms of the source
websites again. 46 of our versions follow their documents so closely that we now treat them like the documents, and those
may not be published without permission. We removed them from the history of `main` and of the open branch, and put a
check in front of every upload.

## Impact

- 46 Hindi texts, and some of the same text in the saved output of one notebook, were public in the repository from
  2026-12-25 to 2026-12-26.
- The other 19 follow pages of PIB and RBI, whose terms allow exact copies with the source named. They stay public.
- The public Space never had the 46 texts.
- No personal data, password or key was involved.
- The tests of Kisan Mitra failed on `main` from the rewrite until the next pull request was merged. We knew that
  beforehand and accepted it.

## Timeline

| Step | What happened |
|---|---|
| **Before,** 2026-12-25 | A pull request with all 65 Hindi versions is merged to `main` |
| **1. Find,** 2026-12-26 | Before the next merge we read the terms again. We clean the open branch, and then notice that `main` has the same file |
| **2. Rehearse** | We rebuild `main` in a scratch clone and push nothing. The file is in no commit; authors, dates and messages are unchanged; besides the file, only the notebook output that repeated its text is gone. All tests pass except those of Kisan Mitra, whose code still opens the file. The fix for that is in the next pull request |
| **3. Unlock** | Bhavesh, who owns the repository, switches off the protection of `main` |
| **4. Rewrite** | Raj replaces the history of `main` with the rehearsed one. The push would have stopped if anybody had changed `main` in the meantime |
| **5. Verify** | A fresh clone from GitHub has the file in no commit |
| **6. Lock again** | Bhavesh switches the protection on, and we check that every rule is back |
| **7. Merge the fix** | The next pull request is merged, and the tests on `main` pass again |

## Root cause

**We took "in our own words" to mean "free to publish".** We had checked the terms for the official text and kept that out
of git. We didn't ask the same question about texts that we had made from it.

What helped it along:

- The licence check was a habit, not a step that could stop a merge.
- The review looked at the code and the answers, not at where each text came from.

## What went well

- We found it ourselves, by reading the terms again before the next release.
- The rehearsal showed that the tests would fail, so that was a decision and not a surprise.
- It took two people. The one who pushed couldn't unlock `main`, and the one who unlocked it didn't push.
- We kept a backup outside the repository, and lost no work.

## What didn't go well

- **We cleaned the branch before we noticed `main`.** We should have asked first: where is this text everywhere?
- The same text was also in the saved output of a notebook. Removing the file alone would have missed it.
- Rewriting history doesn't reach everything. GitHub can keep old commits in caches and in pull requests, and only GitHub
  can clear those.

## Action items

| Action | Owner | Status |
|---|---|---|
| Keep the 46 texts in a folder that git ignores; the public app links to the official website instead | Raj | done |
| The upload script checks every file for restricted text and stops if it finds any; a test checks the check | Raj | done |
| Ask GitHub Support to clear the cached copies | Bhavesh, as the owner | the request is written; not confirmed as sent |
| A licence scan in CI before anything is published: every text file names its source, and a source without permission fails the build | both | not started |

The rules on what may be published are in [ADR 0006](../adr/0006-kisan-mitra-public-and-private-index.md) and in the
[README of Kisan Mitra](../../09-kisan-mitra/README.md#what-may-be-published).
