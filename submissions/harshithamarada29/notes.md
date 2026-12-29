# Week 1 Notes

## Before and After Scores

1. Preprocessing before split:
   - Before (script-2.py): 0.9737 accuracy
   - After (script-10.py): 0.9737 accuracy
   - Fix: Used a Pipeline so the scaler is fitted only on training data.

2. Group leakage:
   - Before (script-7.py): 0.62 accuracy
   - After (script-12.py): 0.115 accuracy
   - Fix: Used GroupShuffleSplit to keep groups separate.

## Observations

1. Hardest leak to identify: Group leakage, because the issue depends on how related samples are split.
2. Most surprising result: The preprocessing leak and clean version produced the same accuracy.
3. The group-based split produced much lower accuracy than the random split.
4. Same-bar trading produced an unusually high return because it used information from the current bar.
5. No additional flaw types outside the nine specified categories were identified.