# REFUGE test verification

The portable implementation was checked on 400 REFUGE test photographs (40 positive, 360 negative). The images were decoded again, then passed through the frozen disc locator, vessel segmenter, RETFound-Green and the two classifiers. This is a repeat evaluation on the same photographs.

| Model | AUC | TP at 18 FP | TP / FP at source cutoff |
|---|---:|---:|---:|
| Original image baseline | 0.951736 | 29 | 19 / 0 |
| Locked short-range DAPVE | 0.956458 | 32 | 20 / 1 |
| First refit | 0.956250 | 32 | 20 / 1 |
| Second refit | 0.956458 | 32 | 20 / 1 |

Each refit trained six image heads and three path branches on the existing development features for the three study seeds. Across the two refits the largest absolute deviation from the recorded final logit was 0.00619. With locked weights it was below 0.000003. All 400 decisions at the source cutoffs agreed for both classifiers. The paper reports the locked run. Small changes in ordering can affect AUC even when all binary decisions agree.

The CFP preparation path was checked on five photographs. The full eight-cohort comparison and all control fits were not rerun for this distribution.
