# Ablation Study

Summary of test results in `ablation_summary.csv`. Models available for each test in the appropriate `ablation_modes/{object}` directory.

## Rows 1-50: 400 iterations

Each of the objects has 10 unique tests.

These are: 
1. Levels of quality (convexes, planes): (4, 6), (16, 15), (32, 25), (64, 25), (128, 50)
2. Sweep over number of planes with fixed number of convexes (16 convexes): 6, *(15 - already done)*, 25, 50
3. Sweep over number of convexes with fixed number of planes (25 planes): 4, *(16, 32, 64 - already done)*, 128

## Rows 51-100: 2000 iterations

Same 10 unique tests for each object

## Rows 101-150: 4000 iterations

Same 10 unique tests for each object

## Rows 151-175: Temperature testing, 2000 iterations

The temperature controls steepness of sigmoid function - I've noticed this improving model quality for some objects like pot and rod.

Tested with 2000 iterations, 16 convexes, 15 planes for each: Temp = *(1.0 - already done in rows 51-100)*, 1.25, 1.5, 2.0, 4.0, 6.0