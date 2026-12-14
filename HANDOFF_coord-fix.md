# Handoff: read/graph coordinate fix (branch `karyotyping/coord-fix`)

Status, 2026-12-14: **on hold, do not merge yet.** The fix was built and tested on the Figure 2 long-read dataset, which used SvABA junctions. A new dataset with a different junction caller is being loaded on the original cluster. Rerun on that data first, then decide which of the fixes below carry over.

This branch is `karyotyping/fig2-helpers` (matools long-read helpers ported to fastKar, opened as a PR separately) plus the six fix commits listed below. Everything is in `R/longreads.R`, its `man/` pages and `tests/testthat/test-longreads.R`. This note is the only extra file, and it is excluded via `.Rbuildignore`.

```
git log --oneline karyotyping/fig2-helpers..karyotyping/coord-fix-handoff
git diff karyotyping/fig2-helpers..karyotyping/coord-fix-handoff -- R/longreads.R
```

## The problem it fixes

In Figure 2 the observed log-likelihood ratio (LLR) often fell below every rank-1 simulation. The number of simulated reads was not the cause. Observed reads lost their rank-1-only words because read coordinates and graph coordinates disagree by a few bp. The read-to-node mapping (`map.fine`) has zero tolerance, so a 1 bp disagreement creates tiny extra nodes ("slivers"). No karyotype produces the resulting word, so the read scores 0. There were three causes:

1. **The graph's '+' breakends are 1 bp late.** In the event graphs, '+' breakends sit at p+1 relative to the SvABA VCF. All 42 of 42 `[p[` mates are affected, while all 41 of 41 `]p]` mates agree with the VCF. The long reads agree with the VCF. The +1 is added upstream of fastKar, somewhere in VCF -> junctions -> JaBbA graph, and the exact step was not found. **Not fixed here**; the snapping below works around it. It could affect any analysis that compares reads to these graphs at bp resolution.
2. **Imprecise anchors combined with a 250 bp snap window.** IMPRECISE (discordant-pair-only) SvABA calls sit a median 63 bp from where the reads put the junction, and the graph is cut at the imprecise anchor.
3. **`smooth.cigar` end drift.** Merged runs kept the query length (M+I) instead of the reference length (M+D). As a result, about 95% of stored alignments had their ends moved (median -4 bp; 5th to 95th percentile -60 to +22).

## Commits and whether they should carry over to the new caller

| Commit | Change | Carries over? |
|---|---|---|
| `dbd4d73` | `smooth.cigar`: merged runs keep the reference span (M+D); asserts the reference width is preserved | **Yes, independent of the caller.** It is a straight bug fix to read coordinates. |
| `c684679` | `compare_kars_data`: `N.mapped` computed directly (reads whose word rank 1 or rank 2 produces); same value as before in all 76 checks | **Yes, independent of the caller.** It only cleans up the definition. |
| `2daa6b7` | Snaps the junction-side ends of reads onto their anchor cut. `read_snap_windows` uses 30 bp (`snap.precise`) at precise anchors and the full `snap` (250 bp) only where every ALT junction at the anchor is IMPRECISE or discordant-only. `snap_read_ends` never empties a segment and never moves a read's outer ends; novel cuts never attract read ends. `snap.reads = FALSE` gives the old behaviour. | **Check first.** The precise/imprecise split relies on SvABA's IMPRECISE flags, so check what the new caller writes. If the new graphs lack the +1 offset and the new caller's anchors are precise, the gain may be small. |
| `45722c4` | `score_others` (the supplementary specificity matrix) maps reads with the same snapping as `build_event` | **Goes with 2daa6b7.** Keep the two consistent. |
| `9e58c9d`, `c798e70` | Review fixes: docs; `snap.precise` capped at `snap`; a warning if the stored snap windows differ from the recomputed ones | Goes with 2daa6b7. |

## Checks to run on the new data, before deciding

1. **Is the +1 still there?** Compare the '+' breakend positions in the new event graphs with the new caller's VCF, and with where split long reads put the junction (look at the mode of read start minus graph position at precise anchors). The original analysis is in karyotyping report `20261210-1252_karyotyping_fig2-refactor` (the read-simulation / root-cause sections).
2. **How far are the anchors from the reads?** Measure how far the caller's anchors sit from read-defined junctions, separately for precise and imprecise calls. Use that to set `snap.precise` and `snap`.
3. **Run with and without the fix.** Use `snap.reads = TRUE` vs `FALSE` and compare: rank 1 per event (match on arrangement, not on junction set, because node labels and cuts differ between runs); how many separating events have an observed LLR below every rank-1 simulation; and how sharp the specificity matrix is.

## Results on the Figure 2 (SvABA) data

Full report: `20261210-1822_karyotyping_fig2-fix`; outputs in the karyotyping project at `claude/results/fig2_fix`.

- Rank 1 keeps its arrangement in 34 of 38 events, and 15 of the 16 separating events keep it. The four events that change:
  - events 13 and 14 were ties or near-ties before;
  - event 20 (not separating) flips on a single read;
  - event 38 (separating): a different karyotype now leads by 0.41, so its top pair is a near-tie. It leaves the top-right corner of panel C.
- Separating events whose observed LLR is below every rank-1 simulation: 11 -> 4 of 16.
- The supplementary specificity matrix becomes clearly sharper. This is the main reason to keep the fix for the next version.
- Events 28, 31, 32 and 38 are still below every rank-1 simulation. Their reads contain transitions that no sampled karyotype makes, for example read-supported deletions that are cut but never added as edges. Two events still fail the karyotype comparison (`identical(names(p), names(q))`), as in the current run.

Tests at handoff: `devtools::test(filter = "longreads")` gives 123 passed, 0 failed, and 4 skipped. The four skipped tests are the matools-equivalence checks, which run only when matools is loaded. A focused opus review passed with notes, and all notes were fixed.
