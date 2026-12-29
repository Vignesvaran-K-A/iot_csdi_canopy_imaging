# Results text for the report

Draft. Check every number against the CSV files in the `results` folders before you use it.

## Harvest status from organ stage

Okra pods on one plant ripen at different times and are picked repeatedly, so one harvest date for the field does not fit the crop. Each detected organ was given a harvest status from its stage, and each photo was given the most urgent status of its organs.

| Organ | Status |
|---|---|
| Bud | Not ready |
| Flower | Due in 4 to 7 days |
| Pre-mature pod | Harvest soon |
| Mature pod | Harvest now |
| Post-mature pod | Overdue |

Mature pods were defined as pods at the right time for harvest, and post-mature pods as pods that had passed it. "Harvest now" and "Overdue" were joined as "Harvest due" for the photo, because Model 2 often confuses the two stages.

| Measure | Test, 54 photos | Validation, 55 photos |
|---|---|---|
| Correct status | 43 (79.6%) | 48 (87.3%) |
| Always answering the commonest status | 46.3% | 54.5% |
| Harvest due photos found | 23 of 25 (92.0%) | 28 of 30 (93.3%) |
| Harvest due answers that were right | 23 of 26 (88.5%) | 28 of 31 (90.3%) |

The test result is the main result, because the checkpoint and confidence limits of Model 2 were chosen on the validation photos.

## CSDI

On the 54 test photos, CSDI from Model 2 agreed with the hand labels with an RMSE of 1.22 points and an R2 of 0.87.

CSDI alone does not show when to harvest. Its highest mean was on 9 October (8.7%), when no mature pod was labelled. All 17 photos of that date show an open flower, and large flowers raise CSDI.

## Short-interval matching

The base paper follows shoots with a fixed camera. In this project different plants were photographed on each date, so growth could not be followed. The matching methods of the base paper were tested on five pairs of photos of the same plant, taken 12 to 37 seconds apart, with 24 organs visible in both photos.

| Method | Correct, no alignment | Correct, with alignment | Wrong, with alignment |
|---|---|---|---|
| IoU, greedy | 12 | 20 | 0 |
| IoU and Hungarian | 13 | 20 | 0 |
| IoU, Hu moments and Hungarian | 21 | 21 | 4 |

Image alignment gave the largest gain for IoU. The test used hand-drawn outlines, and the true matches were decided by eye.

## Season summary

Buds were first labelled on 16 September. Flowers and pods first appeared in the photos of 21 September. Post-mature pods were most common on 28 October, in 54% of the photos. See `season/results/organs_by_date.png`.

## New date, 28 September

Model 2 was run on 72 photos of 28 September 2026, a date with no photos in the training, validation or test sets. Every third photo (24) was labelled by hand and used for the check.

| Measure | 28 September, 24 photos |
|---|---|
| Correct harvest status | 18 (75.0%) |
| Always answering the commonest status | 50.0% |
| Harvest due photos found | 10 of 10 (100%) |
| Harvest due answers that were right | 10 of 14 (71.4%) |
| CSDI RMSE | 0.72 points |
| CSDI R2 | 0.57 |
| Mean CSDI, labels and model | 2.11% and 2.01% |

How the labels were made: 28 outlines of leaves, stems, duplicates and scraps were removed from the first export. The stage of the 9 longest pods, first drawn as pre-mature, was then set by size: up to 51% of the photo height mature, longer post-mature. The limit lies midway between the median lengths of mature and post-mature pods in the earlier labels. It was fixed before the predictions were compared with the labels.

The harvest status depends strongly on this step. With the stages as first drawn, 10 of 24 photos (41.7%) are correct. If the size rule is used for all pods, 18 of 24 (75.0%) are correct. CSDI does not depend on the stage of a pod, so its error is the same in all three cases and is the firmer result for this date.

## Limits

- The harvest check compares stages in the same photo. No plant was followed until picking, so an error in days cannot be given.
- The score is per photo. For single pods Model 2 is weak on the late stages: it finds 36% of mature pods and 24% of post-mature pods in the test photos.
- Only 4 test photos had the flower status, and 1 of them was correct.
- In 6 of the 18 wrong photos Model 2 marked a pod that is visible but was not labelled by hand. These were counted as errors.
- The photos of one date were often taken seconds apart, so they are not independent.
- The 4 to 7 days comes from published studies and was not measured in this field.
- CSDI is divided by the whole photo, while the base paper divides by the canopy.
- For 28 September, the stage of 9 pods was set by their size in the photo. Size alone is a weak sign of the stage, because the distance to the camera varies: the same rule agrees with only 58% of the earlier hand labels.
- The 28 September check has 24 photos, so its accuracy is uncertain (about 58% to 92%).

## Sources

- Base paper: Chen et al. (2026), Computers and Electronics in Agriculture 241, 111251. https://doi.org/10.1016/j.compag.2025.111251
- Picking 4 to 5 days after full bloom: Chutichudet (1991). https://agris.fao.org/search/en/records/6471faf877fd37171a726e0b
- Picking 6 days after flowering: Agricultural and Food Science Journal of Ghana 3 (2004), 227-235. https://ajol.info/index.php/afsjg/article/view/37514
- Poorer quality more than 7 days after pod set: Iremiren, Osara and Okiy (1991), Experimental Agriculture.

Only the abstracts of the last three were read. Read the papers before you cite them.
