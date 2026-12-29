# Harvest status from organ stage

Gives each okra photo a harvest status from the organs found by the frozen Model 2.

| Organ | Status |
|---|---|
| Bud | Not ready |
| Flower | Due in 4 to 7 days |
| Pre-mature pod | Harvest soon |
| Mature pod | Harvest now |
| Post-mature pod | Overdue |

The photo gets the most urgent status of any organ in it. "Harvest now" and "Overdue" are joined as "Harvest due" for the photo, because Model 2 often confuses mature and post-mature pods.

In the annotation, `mature_pod` means the right time to harvest and `post_mature_pod` means the pod has passed its harvest time.

## Run

From the repository root:

```bash
pip install -r harvest/requirements.txt
python harvest/harvest.py
```

No GPU or images are needed for the test set. Results are saved in `harvest/results/test`.

Other photos:

```bash
python harvest/harvest.py --split val --pred predictions_val.json
python harvest/harvest.py --new --pred predictions_new.json
```

`predict.py` makes the predictions file for new photos (needs the weights and a GPU). `new_date.py` gives CSDI and harvest status for a new date and checks them against hand labels. `app.py` is a web page for one photo at a time.

## Results

| Measure | Test, 54 photos | Validation, 55 photos |
|---|---|---|
| Correct status | 43 (79.6%) | 48 (87.3%) |
| Always answering the commonest status | 46.3% | 54.5% |
| Harvest due photos found | 23 of 25 (92.0%) | 28 of 30 (93.3%) |
| Harvest due answers that were right | 23 of 26 (88.5%) | 28 of 31 (90.3%) |

The test set is the main result. Model 2's checkpoint and confidence limits were chosen on the validation set.

## Limits

- The check compares with stages labelled by hand in the same photo. No plant was followed until picking, so there is no error in days.
- The score is per photo. A photo can be correct even if one of its pods was missed or put in the wrong stage.
- The 4 to 7 days comes from published okra studies, not from this field.
- The test photos come from four dates and many were taken seconds apart.
- Some pods are visible but not labelled by hand. In 6 of the 18 wrong photos (3 test, 3 validation) Model 2 marked such a pod. These still count as errors here.
