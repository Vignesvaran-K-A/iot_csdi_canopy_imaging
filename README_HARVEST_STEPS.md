# Okra harvest prediction: what is here and how to run it

## Run everything in Colab

1. Open `colab/Harvest_All_Steps_Colab.ipynb` in Colab (File > Upload notebook).
2. Choose Runtime > Change runtime type > T4 GPU.
3. Run the cells from top to bottom. The first cell asks for `okra_harvest_all_steps.zip`.

Use the Google account that has the folder `canopy_model2/runs/model2_seed42`.

In this branch the scripts are already in the repository. To run without the zip, change `feat/csdi` to `feat/harvest-prediction` in the setup cell.

## Steps

| Step | Script | Status |
|---|---|---|
| 1. Harvest status from organ stage | `harvest/harvest.py` | Done, results included |
| 2. Check on the validation photos | `harvest/harvest.py --split val` | Done, results included |
| 3. New date, 28 September | `harvest/predict.py`, `harvest/new_date.py` | Done, results included. See the command below |
| 4. Short-interval matching test | `tracking/matching.py` | Done, results included |
| 5. Season summary | `season/season_summary.py` | Done, results included |
| 6. Web page | `harvest/app.py` | Needs your Colab run with the weights |
| 7. Report text | `RESULTS.md` | Draft |

Repeat the 28 September check without a GPU:

```bash
python harvest/new_date.py --pred harvest/results/2026-09-28/predictions_28sep.json --name 2026-09-28 --xml harvest/results/2026-09-28/labels_28sep.xml
```

## What was and was not tested

Steps 1, 2, 4 and 5 and the check of step 3 were run with the real data. Step 6 was run with stand-in detections, because the real weights are only in Google Drive. In step 3 the notebook first compares 6 test photos with the frozen Model 2 result, so a wrong setup shows before the new date is run. The "Normal photo" option of the web page was not tested with the real Depth Anything V2 model.

## Not in the repository

The Model 2 weights, the full-size photos and the Drive zips are only in Google Drive.
