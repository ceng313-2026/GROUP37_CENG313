
# GROUP37_CENG313 – Image Matching Challenge 2025

**Group ID:** 37

## Team Members

| Name | Student ID | GitHub |
|---|---|---|
| Kayra Orbay | 23118080017 | KayraOrbay |
| Ayşegül Pınar Yılmaz | 23118080004 | aysegul08 |

## Competition

[Image Matching Challenge 2025](https://www.kaggle.com/competitions/image-matching-challenge-2025)

## Repository

| File | Content |
|---|---|
| `assignment1_eda_baseline.ipynb` | Assignment 1: EDA, preprocessing and the SIFT baseline |
| `assignment2_solution.ipynb` | Assignment 2: three improvement steps, comparison and conclusion |
| `src/data.py` | Loading the competition data |
| `src/models.py` | The baseline and the Assignment 2 methods |
| `src/evaluation.py` | The held-out split and the local score |
| `src/utils.py` | A helper that prepares our predictions for the local score |
| `submissions/` | Screenshot of our Kaggle score |

## Method (Assignment 2)

In Assignment 1 we matched image pairs with SIFT and chained the pairwise poses. The main problem was the pose estimation, so in Assignment 2 we improved the baseline in three steps:

1. **Structure-from-Motion:** we replaced the pose chaining with COLMAP (pycolmap), which builds each scene with bundle adjustment. The features are still SIFT.
2. **Stronger features:** we replaced SIFT with DISK features and the LightGlue matcher (kornia). The COLMAP part stays the same.
3. **Inlier threshold:** Step 2 also connected photos of different buildings. Now two images stay connected only if their match has at least 300 inliers. We chose 300 on development images, not on the held-out ones.

## Scores

**Local held-out evaluation.** Following the course rules, we held out 20% of the training images (389 of 1945) with seed 42, stratified by dataset and scene. All methods are measured on the same images. The values are means over the 13 datasets. The score is calculated with our local implementation of the competition metric, so it can differ from the official Kaggle score.

| Model | Pose mAA | Clustering precision | Score |
|---|---|---|---|
| Assignment 1: SIFT pairwise baseline | 0.0089 | 0.5775 | 0.0169 |
| Assignment 2, Step 1: SIFT + SfM | 0.1445 | 0.6154 | 0.2081 |
| Assignment 2, Step 2: DISK + LightGlue + SfM | 0.2163 | 0.6667 | 0.2045 |
| Assignment 2, Step 3: Step 2 + inlier threshold | 0.1951 | 0.7308 | **0.2453** |

Step 3 is our final method. It works well on the four phototourism datasets (mean score 0.6333), but it is still weak on the other nine (0.0729). The scores of every dataset and the full discussion are in the notebook.

**Kaggle.** We submitted the Assignment 1 baseline as a late submission on 13.11.2026 ([submission notebook](https://www.kaggle.com/code/kayraorbay/notebookf452731e5f?scriptVersionId=369238802)). It got 3.20 / 100 on the public and 2.32 / 100 on the private leaderboard ([screenshot](submissions/assignment1_kaggle_score.png)). For comparison, the winning team reported 52.64 on the public leaderboard ([1st place write-up](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/ns64-1st-place-solution)). The Assignment 2 scores are only local.

## How to Run

All tables, charts and outputs are saved in the notebooks, so nothing has to be run to read the results.

### Assignment 1

1. Download the data from the [Kaggle Data page](https://www.kaggle.com/competitions/image-matching-challenge-2025/data). Create a `data/` folder in the repository root and put `train_labels.csv`, `train_thresholds.csv`, `sample_submission.csv` and the extracted `train/` folder in it (`data/train/<dataset>/<image>`). The data is not committed because of Kaggle rules and file size.
2. Open `assignment1_eda_baseline.ipynb` in Colab: [Open in Colab](https://colab.research.google.com/github/ceng313-2026/GROUP37_CENG313/blob/main/assignment1_eda_baseline.ipynb)
3. Run all cells. The first cell clones the repository and installs `requirements.txt`. If the CSV files are missing, the notebook asks you to upload them. The images must be extracted under `data/train/` before running the baseline cells.

### Assignment 2

This notebook is written for Google Colab with a GPU (we used a T4).

1. Accept the competition rules on [Kaggle](https://www.kaggle.com/competitions/image-matching-challenge-2025/rules). Download `train_labels.csv`, `train_thresholds.csv` and `sample_submission.csv` from the [Data page](https://www.kaggle.com/competitions/image-matching-challenge-2025/data), and create a `kaggle.json` file with "Create Legacy API Key" in your [Kaggle API settings](https://www.kaggle.com/settings/api).
2. Open the notebook: [Open in Colab](https://colab.research.google.com/github/ceng313-2026/GROUP37_CENG313/blob/main/assignment2_solution.ipynb). Select a GPU in Runtime > Change runtime type.
3. **Google Drive is optional.** Step 3 saves its results to the Drive of the person who runs the notebook, so it can continue if Colab disconnects. To run without Drive, change `use_drive = True` to `use_drive = False` in the first code cell of Step 3. The results are then kept only until the Colab session ends.
4. Run all cells. The notebook asks for the three CSV files first and then for `kaggle.json`. It installs the packages and downloads the training images (4.84 GB) by itself. If Drive is on, it also asks for permission at the start of Step 3.

**Running time.** Our last full run took about 75 minutes on a T4, but Step 3 only read the results that we had already saved on Drive. Without these saved results it should take several hours, because Step 3 tries many thresholds. On the held-out images Step 1 took about 21 minutes and Step 2 about 37 minutes. Steps 1 and 2 do not need Drive.

**Different results.** The scores can change a little between runs. We ran Steps 1 and 2 two times on the held-out images: Step 1 got 0.1913 and then 0.2081, and Step 2 got 0.2021 and then 0.2045. The table above shows the last run. Step 3 was measured only once. The thresholds 300, 400 and 500 were very close on the tuning images (0.2682, 0.2651 and 0.2657), so a new run can also choose a different threshold.
