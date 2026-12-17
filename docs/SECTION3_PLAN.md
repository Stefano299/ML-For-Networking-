# Section 3 — Work plan (parts 3A, 3B, 3C and the integration)

> Written on 2026-12-16. Read it together with the assignment (`docs/project/project-instructions.pdf`, Section 3)
> and `docs/SECTION3_CONTROLLABLE_FEATURES.md` (which features the attacker controls, used by 3.3).
> It does not change anything in Sections 1, 2 and 4.
>
> In short: two people do the three parts on three separate notebooks (`03a`, `03b`, `03c`): one of them does 3A and
> one of 3B and 3C, the other the remaining part. All the notebooks are built on the shared code of `src/attacks.py`.
> A third person, the **integration**, wrote the shared code (step 0) and, at the end, checks the code and the data
> of every part, writes a small summary notebook (`03d`) with the results of all the parts and merges the four
> notebooks into the single notebook of Section 3, `notebooks/03_adversarial.ipynb`, with a merge script (section 11).

## 1. What the assignment asks

The detector of the group's app (`APP = "YOUTUBE"`; the choice of the app is free, so the code must keep working
if `APP` changes) is the MLP of Section 2.3, saved in `results/models/mlp_youtube.*`. It is attacked at test time.

| Point | What the PDF asks | Part |
| --- | --- | --- |
| 3.0 | Check that the detector really detects the app (recall well above 0) | step 0 (`load_detector`: recall 0.939) |
| 3.1 | Random noise with L2 norm ε on the test set, several ε: robust accuracy on the whole test set and on the app's flows (recall of class 1) | 3A |
| 3.1 | Noise on individual features: sensitivity, the most vulnerable features | 3A |
| 3.1 | Minimum ε that frequently deceives the classifier | 3A |
| 3.2 | At least two ART attacks (FGSM and PGD) at different ε, following ART's `get_started_pytorch.py` | 3B |
| 3.2 | "Is the distance similar to the one you obtained?" (ε of the attacks against ε of the noise) | 3B (reads 3A's results) |
| 3.2 | "Which features are affected more on average?" | 3B |
| 3.3 | The same ART attacks only on the controllable features and directions (`mask` + clip) | 3B |
| 3.3 | Robust accuracy constrained vs unconstrained at the same ε; ε now required; implications | 3B |
| 3.4 | A countermeasure, e.g. adversarial training (`art.defences.trainer`) | 3C |
| 3.4 | New classifier on clean data and on new adversarial data crafted against it: clean accuracy, robust accuracy, detection rate of the app | 3C |
| — | One notebook for Section 3 with all the results | integration (checks, `03d` and merge) |

## 2. The split, and why

| Part | Who | Topic | Notebooks | Results (`results/section3/`) | Estimated work |
| --- | --- | --- | --- | --- | --- |
| **3A** | | 3.1 random noise | `03a_random_noise.ipynb` | `noise.csv`, `noise_per_feature.csv` | ~6 h |
| **3B** | | 3.2 ART attacks + 3.3 constrained attacks | `03b_art_attacks.ipynb` | `attacks.csv`, `attack_features.csv` | ~6 h + ~5 h |
| **3C** | | 3.4 adversarial training | `03c_adversarial_training.ipynb` | `advtrain.csv`, `advtrain_clean.csv`, models in `results/models/` | ~10 h (plus training time on the GPU) |
| **Integration** | | Step 0 (shared code, done); at the end the checks of the code and the data of every part, the summary and the merge | at the end `03d_summary.ipynb`, `03_adversarial.ipynb` | none of its own (the final run rewrites all of them) | ~4 h (done) + ~3 h + ~2 h |

The same person does 3A and one of 3B, 3C, but with one notebook and one branch per part, as if they were two
people: the rules for the merge (section 4) do not change. The integration writes only the summary (`03d`).

Why this split:

- **It follows the dependencies of the assignment.** 3.1 is a baseline; 3.3 says "repeat the ART attacks" of 3.2
  with a mask, so 3.2 and 3.3 are the same code with one more argument, and they are compared "for the same ε":
  one person does both, with the same attack settings. 3.4 retrains the detector: it is a different job (training
  loop, class weights, early stopping) and the only part with long computations.
- **Nobody waits for anybody** after step 0. The attacks are cheap (PGD with 40 steps on the whole test set takes
  ~5 s on the GPU), so every part computes what it needs by itself with the shared functions. The comparisons
  between parts (noise vs attacks, original vs adversarially trained detector) read the CSV files.
- **It is safe for git.** Every part has its own notebook, its own CSV files and its own plot names. The only shared
  code (`src/attacks.py`) is written in step 0, before the split. Notebooks are never edited by two people.
- **The final merge is mechanical.** The notebooks follow the rules of section 4, so the merge script only
  concatenates their cells into `03_adversarial.ipynb`; nothing has to be rewritten by hand.
- **It is balanced.** 3A is the lightest analysis, so its person also does one of the other two parts. Step 0, the
  checks, the summary and the merge go to the integration, which has no part of its own.

Alternatives that we rejected:

- 3.2 and 3.3 to two different people: both would write the same attack loop, with the risk of different PGD
  settings, and "the same ε" would be compared across two notebooks written separately.
- One attack per person (one FGSM, one PGD, ...): every person would touch 3.1–3.4, and the notebooks would overlap.
- One shared notebook from the start: merge conflicts on `.ipynb` files are very hard to solve (outputs, execution
  counts, cell ids).

## 3. Git and files: who touches what

1. Step 0 is committed on `main`. Then everybody does `git checkout main && git pull` and creates their branch:
   `section3-a`, `section3-b`, `section3-c` (section 7).
2. Every part commits only its own files:

   | Part | Files it creates or changes |
   | --- | --- |
   | 3A | `notebooks/03a_random_noise.ipynb`, `results/section3/noise*.csv` |
   | 3B | `notebooks/03b_art_attacks.ipynb`, `results/section3/attack*.csv` |
   | 3C | `notebooks/03c_adversarial_training.ipynb`, `results/section3/advtrain*.csv`, `results/models/mlp_youtube_advtrain_*` |
   | Integration | `src/attacks.py` and this plan (step 0 and the agreed fixes), at the end `notebooks/03d_summary.ipynb`, `notebooks/03_adversarial.ipynb` and the CSV files rewritten by its run |

3. **Shared files are frozen after step 0:** `src/attacks.py`, `src/constraints.py`, `src/models.py`,
   `src/data.py`, `src/evaluation.py`. A bug fix or a new shared function goes in a small separate commit on `main`,
   announced to the group; the others then run `git merge main` on their branch (text files merge without problems).
   Code needed by one part only stays in that part's notebook.
4. **Notebooks:** only the owner edits a notebook (at the end, the integration can make small fixes, telling the owner:
   section 11). Before every commit: restart the kernel, run all, save, and check that the outputs are on disk (VS Code
   can keep an old version in memory: close the tab with "Don't Save" if a file was changed outside VS Code). The
   outputs are committed, as in Section 2.
5. **`results/models/mlp_youtube.*` must never change.** It is the detector attacked by Section 3 and used by
   Section 4. If a notebook overwrites it by mistake: `git restore results/models/`. Never `git add -A` or
   `git commit -a`: add the files by name.
6. **Merging the branches:** they touch different files, so they merge into `main` in any order without conflicts. Then
   the integration checks the parts and builds `03_adversarial.ipynb` (section 11). The notebooks of the parts stay in
   the repo as the record of the work; the single notebook of Section 3 is `03_adversarial.ipynb`.
7. Results computed on the GPU can differ in the last digits from one machine to another (we saw it in Section 2). Each
   owner runs their notebook and commits their CSVs. The final run of `03_adversarial.ipynb` rewrites the CSVs on the
   integration's machine: those are the numbers of the report. The adversarially trained models are not trained again:
   `03_adversarial.ipynb` loads the ones committed by 3C.

## 4. Rules for the notebooks, so that they can be merged into one

The merge script (section 11) puts the cells of `03a`, `03b`, `03c` and `03d` one after the other in a single
notebook and runs them in that order in one kernel. These rules make sure that the result works and gives the same
numbers as the separate notebooks.

1. **Structure.** Cell 1: a markdown title (`# Section 3 - part 3A: random noise`), dropped by the merge. Cell 2:
   the shared first code cell of section 7, **copied exactly, never changed** (the merge keeps it once and stops if
   one notebook has a different one). Then the content of the part, starting with its `##` heading (`## 3.1 Random
   noise`, `## 3.2 ...` and `## 3.3 ...`, `## 3.4 ...`, `## Summary of Section 3`) and `###` for the steps.
   Nothing else before the shared cell.
2. **Imports.** The shared cell imports what every part needs. Anything else (e.g. `torch`, `json`, `nbformat`) is
   imported in the first code cell of the part.
3. **Names.** Every variable or function used in more than one cell starts with the prefix of the part: `noise_`
   (3A), `atk_` (3B), `adv_` (3C), `sum_` (`03d`); constants in capitals with the same prefix (e.g. `NOISE_EPS`,
   `ADV_EPOCHS`). Short names (`eps`, `m`, `X_adv`, `fig`, `ax`, `lo`, `hi`) only inside one cell. Never reassign
   the names of the shared cell (`d`, `EPS_GRID`, `predict`, ...).
4. **`d` is read-only.** Never change `d` or its arrays in place (e.g. `d.X_test_s[:, j] = ...`): work on a copy
   (`X = d.X_test_s.copy()`). The functions of `src/attacks.py` always return new arrays. Never call
   `load_detector()` again.
5. **Between parts, only files.** A part never uses a variable of another part. It reads another part's results only
   from `results/section3/*.csv`, and only if the file exists (`03b` reads `noise.csv`; `03d` reads everything). In
   the merged notebook the writer always runs before the reader (order a, b, c, d).
6. **Randomness.** Set the seed right before every random operation (`random_noise(..., seed)`,
   `adversarial_training(..., seed=...)`, `np.random.seed(...)` before an ART attack with random starts). Never rely
   on the state left by earlier cells: in the merged notebook the earlier cells are different.
7. **Long computations run once.** 3C trains a model only if its file is not in `results/models/`, otherwise it
   loads it, so `03c` and `03_adversarial.ipynb` can be rerun in minutes.
8. **Outputs.** Plots saved as `PLOTS_DIR / "sec3a_<name>.png"` (`sec3b_`, `sec3c_`, `sec3d_`) and shown with
   `plt.show()`; no long prints (tables with `.round(4)`, at most a few dozen rows). Text in English, as the other
   notebooks.
9. **Restart & Run All** before every commit: the notebook must run from the top in a new kernel.

## 5. Decisions shared by all the parts

Fixed in `src/attacks.py` (step 0): only what the parts compare with each other, i.e. the ε grid, how every metric
is computed, the CSV columns, the attack settings and the constraints. Free for each part, decided while working:
which metrics to show and comment, extra ε values (as extra rows, keeping the grid), extra attacks and plots; the
"frequently deceive" threshold below can also be discussed once the first curves are out (`eps_90` is already
there). A fixed decision can still change: agreed by the group, one small commit on `main`, then everyone pulls and
reruns. At the end the integration can rerun everything: the merged notebook rewrites all the CSV files with the current
`src/attacks.py`. Exceptions: the models of 3C are loaded if their files exist, so when the training changes delete
`results/models/mlp_youtube_advtrain_*` to retrain them; the numbers written in the comment cells are updated by hand.

- **Data and detector.** `load_train_test()` (shared split, scikit-learn 1.7.2), the saved detector and its scaler.
  Only the **test set** (101,091 flows, 34,299 YouTube) is attacked. 3C trains on the training set only.
- **Space and budget.** Perturbations are added to the **scaled** features (in [0, 1], what the detector sees). ε is
  the **L2 norm** of the perturbation in that space. The result is clipped to [0, 1] (`clip_values=(0, 1)` in ART),
  so the real distance can be smaller than ε: every result also reports the measured L2 distance.
- **ε grid** (logarithmic, factor ~2–2.5): `EPS_GRID = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0]`. ε = 0 is
  the clean test set. The diagonal of the cube [0, 1]^36 is 6, so 3 is already a very large change.
- **Labels for the attacks:** the true labels, as one-hot (`y=` of ART's `generate`). Attacks are **untargeted** and
  run on **all** the test flows: the robust accuracy needs all of them. The attacker's metric is computed on the
  YouTube flows of the same run.
- **Metrics** (`attack_metrics`):
  - `robust_accuracy`: accuracy on the whole perturbed test set;
  - `recall_1`: share of the YouTube test flows still detected (the **detection rate**, "the recall of class 1");
  - `evasion_rate` = 1 − `recall_1` (6.1% already without attack);
  - `false_alarm_rate`: share of the other flows predicted as YouTube (the untargeted attack also pushes them);
  - `precision_1`, `f1_1`;
  - `mean_l2`, `mean_l2_1`, `max_l2`: measured L2 distance (all flows, YouTube flows, maximum); `time_s`.
- **"Frequently deceive":** an attack frequently deceives the detector when `evasion_rate` ≥ 50%. `eps_50` is the
  smallest ε of the grid that reaches it (`eps_90` for 90%). The per-flow minimal ε is the smallest ε of the grid at
  which that YouTube flow is no longer detected; its median is reported.
- **Attack settings:** FGSM = `FastGradientMethod(norm=2, eps=ε)`; PGD = `ProjectedGradientDescent(norm=2, eps=ε,
  eps_step=ε/10, max_iter=40, num_random_init=0)`; `batch_size=4096`. Random noise: Gaussian direction normalized to
  norm ε (uniform on the sphere), 5 draws (seeds 0–4), mean ± std with `ddof=0`.
- **Constraints (3.3):** the client attacker of `docs/SECTION3_CONTROLLABLE_FEATURES.md`:
  `feature_directions(["fwd"], ["pad", "delay", "set"])` (12 features), `feasible_bounds` → `lo`, `hi`,
  `attack_mask(lo, hi)` → `mask` for ART, then `np.clip(x_adv, lo, hi)`. In `src/attacks.py` they are the keys of
  `CONSTRAINTS`: `"none"` (3.1, 3.2), `"client"` (3.3), `"client_no_set"` (client without the TCP window, 11
  features, extra of 3B); `run_attack` and `random_noise` apply them with `constraint=...` and `d.features`.
- **Style** (`docs/CODING_STYLE_GUIDE.md`): no loops over flows, `np.random.default_rng(seed)`, `.to_numpy()`.

**Orientation from a first probe** (2026-12-16, 20,000 test flows, one run: only to check the scale of ε, these are
not results). Recall of class 1 (clean: 0.937):

| ε | 0.01 | 0.03 | 0.1 | 0.3 | 1 | 3 |
| --- | --- | --- | --- | --- | --- | --- |
| random noise | 0.936 | 0.932 | 0.891 | 0.733 | 0.438 | 0.371 |
| FGSM | 0.879 | 0.732 | 0.401 | 0.206 | 0.170 | 0.162 |
| PGD (40 steps) | 0.872 | 0.643 | 0.084 | 0.001 | 0.000 | 0.000 |
| PGD, client constraints (mask + clip) | 0.924 | 0.878 | 0.660 | 0.342 | 0.140 | 0.087 |

So `eps_50` is around 1 for the noise, ~0.05 for PGD and ~0.2–0.5 for the constrained PGD. In the same probe, the
median L2 distance between a YouTube test flow and the nearest non-YouTube flow was ~0.18.

## 6. Step 0 — shared code (integration, before the split)

`src/attacks.py`: the constants of section 5 (`APP`, `EPS_GRID`, `NOISE_DRAWS`, `FGSM_PARAMS`, `PGD_PARAMS`,
`PGD_STEP_FRACTION`, `CONSTRAINTS`, `RESULTS_DIR`, `MODELS_DIR`) and these functions. The comments in the file
explain every argument.

| Function | What it does | Used by |
| --- | --- | --- |
| `load_detector(app=APP)` | Data (`load_train_test`), detector and scaler of Section 2.3, scaled test set (float32), ART classifier; stops if the test metrics are not the ones of Section 2.3 or if ART and `predict` disagree. Returns `d` with `d.X_test_s`, `d.y_test_bin`, `d.features`, `d.model`, `d.scaler`, `d.params`, `d.classifier`, `d.clean_metrics`, `d.X_train`, `d.y_train`, `d.groups_train`, `d.app`, ... | all |
| `make_classifier(model, loss=None, optimizer=None)` | Any MLP of `src/models.py` as an ART classifier (`TwoLogits`, `clip_values=(0, 1)`). With a loss and an optimizer it can be trained through ART; it moves the loss (and its class weights) to the GPU, which ART does not do | 3C |
| `random_noise(X, eps, seed, features=None, constraint="none")` | Random noise with L2 norm ε (uniform direction), only on the values the constraint lets change, clipped to the allowed range. The same seed gives the same directions at every ε | 3A |
| `l2_noise(n, d, eps, rng, mask=None)` | The noise alone, without clipping (used by `random_noise`) | 3A |
| `make_attack(classifier, attack, eps, **overrides)` | `FastGradientMethod` / `ProjectedGradientDescent` with the shared settings; `overrides` change one setting (e.g. `max_iter=100`, `num_random_init=5`, `minimal=True`) | 3B, 3C |
| `run_attack(classifier, attack, eps, X, y_bin, features=None, constraint="none", **overrides)` | Untargeted attack with the true labels on all the flows; with a constraint: ART `mask`, then clip to `[lo, hi]`. ε = 0 returns the clean flows | 3B, 3C |
| `constraint_bounds(X, features, constraint)` | `lo`, `hi` of every value for a constraint (`[0, 1]` for `"none"`) | 3B |
| `adversarial_training(X_tr, y_tr, X_es, y_es, params, eps_train, constraint="none", features=None, ...)` | Adversarial training with the algorithm of ART's `AdversarialTrainer` (`ratio` of every batch replaced by PGD flows against the current model), plus the constraints of the attacker, which `AdversarialTrainer` can't pass; early stopping as `train_mlp`. ε = 0: clean training through ART | 3C |
| `attack_metrics(model, X, X_adv, y_bin)` | The metrics of section 5 for any model | all |
| `result_row(...)`, `save_results(rows, filename)` | One row with the shared columns; write rows (or a DataFrame) to `results/section3/<filename>` (the folder is created if missing) | all |
| `eps_at(eps_grid, evasion_rates, target=0.5)` | `eps_50` (or `eps_90` with `target=0.9`) of one curve | all |
| `eps_summary(results, by=("model", "attack", "constraint"))` | `eps_50` and `eps_90` of every group of a results table (noise: mean over the draws first) | all |
| `min_eps_per_flow(eps_grid, evaded)` | Per-flow minimal ε on the grid (`evaded`: one row per ε, True = not detected) | 3A, 3B |
| `perturbation_by_feature(X, X_adv, features, rows=None)` | Per feature: mean \|δ\|, mean δ (sign), share of flows changed, share of the squared norm | 3A, 3B |
| `plot_vs_eps(results, metric="recall_1", by=..., ax=None, title=None)` | One line per group: metric against ε (mean ± std over the noise draws), ε = 0 included (symlog axis) | all |
| `to_raw(scaler, X_s, features=None)` | Inverse of `LogMinMaxScaler`: scaled values back to bytes, microseconds, ... (exact inside the training range) | 3B |

The CSV columns written by `result_row` are: `part, model, attack, constraint, eps, draw, n_flows, n_app_flows,
robust_accuracy, recall_1, evasion_rate, false_alarm_rate, precision_1, f1_1, mean_l2, mean_l2_1, max_l2, time_s`.

Checks done on 2026-12-16, with scripts outside the repo (nothing written in the repo's `results/`):

- `load_detector()` gives the Section 2.3 metrics (recall 0.9389, accuracy 0.8975, F1 0.8615) and ART = `predict`;
  most of its ~45 s is `load_train_test`, as in every notebook;
- `attack_metrics` at ε = 0 gives the same precision and F1 as `compute_metrics`;
- FGSM and PGD on the whole test set, for `"none"`, `"client"` and `"client_no_set"`, at ε = 0.05 and 0.5:
  float32, inside [0, 1] and `[lo, hi]`, distance never above ε, fixed features never changed, "only up" features
  never decreased and "only down" never increased. PGD takes ~5 s on the whole test set, FGSM < 1 s;
- `random_noise`: norm ε before the clip, same seed = same noise, constraints respected;
- `eps_at`, `min_eps_per_flow` on small known cases; `to_raw` gives back the raw training flows (relative error
  ~1e-14);
- `adversarial_training` with `constraint="none"` gives exactly the same weights as ART's `AdversarialTrainer` (same
  seeds, one epoch, difference 0.0), and the same weights on a second run;
- starter cells for the four notebooks (kept by the integration, they are not part of this plan), built into the
  notebooks and run with `jupyter nbconvert --execute` on a copy of the repo, `03b` first (so without `noise.csv`, as on
  3B's branch), with 3C at 2 epochs instead of 100 to keep it short: no errors, no warnings. Times with `load_detector`:
  `03a` 79 s, `03b` 226 s, `03c` 569 s, `03d` 50 s. A static check of the cells found no name used across cells without
  the prefix of its part (rule 3 of section 4) and no reassigned shared name. Then the merge script merged the four
  notebooks (37 cells, kernel metadata kept, no outputs) and the merged notebook ran in 725 s, loading the models of 3C:
  all six CSV files are identical to the ones of the separate notebooks.

## 7. Starting point for every part (after step 0)

The common base is `main` after step 0: the code in `src/` (`attacks.py`, `constraints.py`, `models.py`, ...) and the
detector in `results/models/`. Nobody copies `03_adversarial.ipynb`: copies of a notebook keep the same cell ids and
the same setup in several places, and `03_adversarial.ipynb` is rebuilt by the merge at the end.

1. Create your branch from the updated `main`:

   ```bash
   git checkout main
   git pull
   git checkout -b section3-a      # or section3-b / section3-c
   ```

2. Create a new, empty notebook (`notebooks/03a_random_noise.ipynb`, `03b_art_attacks.ipynb` or
   `03c_adversarial_training.ipynb`; the integration later `03d_summary.ipynb`) with the project's `.venv` kernel.
   Cell 1, markdown: the title, e.g. `# Section 3 - part 3B: attacks with ART (3.2, 3.3)`. Cell 2: this shared first
   cell, copied exactly (rule 1 of section 4):

   ```python
   import os
   import sys
   import time
   from pathlib import Path

   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd

   # move to the project root, otherwise the relative paths in src/ don't work
   ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
   os.chdir(ROOT)
   sys.path.insert(0, str(ROOT))
   PLOTS_DIR = Path("results/plots")
   PLOTS_DIR.mkdir(parents=True, exist_ok=True)

   from src.attacks import (CONSTRAINTS, EPS_GRID, NOISE_DRAWS, RESULTS_DIR, attack_metrics, constraint_bounds,
                            eps_at, eps_summary, load_detector, min_eps_per_flow, perturbation_by_feature,
                            plot_vs_eps, random_noise, result_row, run_attack, save_results, to_raw)
   from src.models import predict

   d = load_detector()  # data, detector, scaled test set, ART classifier; checks the metrics of Section 2.3
   ```

3. Then the cells of your part, following the steps of your section (8: 3A, 9: 3B, 10: 3C, 11: `03d`) and the rules
   of section 4, with the markdown explanations and the comments of the results.
4. Commit only your own files, by name, e.g.:

   ```bash
   git add notebooks/03a_random_noise.ipynb results/section3/noise.csv results/section3/noise_per_feature.csv
   git commit -m "feat(section3/noise): ..."
   git push -u origin section3-a
   ```

   If a shared file changes on `main` in the meantime: `git checkout section3-a && git merge main`.

## 8. Part 3A — Random noise (3.1)

Notebook `03a_random_noise.ipynb`. It runs in ~1.5 minutes (with `load_detector`).

1. **Noise on all the features.** For every ε of `EPS_GRID` and every draw of `NOISE_DRAWS`:
   `random_noise(d.X_test_s, eps, seed)` on all the test flows, `attack_metrics`. Save `noise.csv`
   (`attack="noise"`, `constraint="none"`, `draw=seed`). Plot: `recall_1` and `robust_accuracy` against ε, mean ± std
   over the draws. Report also `mean_l2`: with large ε the clip makes the real distance smaller than ε.
2. **Noise on one feature at a time.** In one dimension the L2 sphere of radius ε is {−ε, +ε}: random noise
   of norm ε on a single feature is a change of +ε or −ε. Both signs are measured separately, then clip, for ε in
   {0.1, 0.2, 0.5, 1.0}. Save `noise_per_feature.csv` (feature, sign, then the shared columns). Heatmap features × ε
   of the evasion rate (worse sign). Note that on the 0/1 features (ports, flags, protocol) a change of ε gives values
   that no flow has: it is a measure of sensitivity, not a realistic attack.
3. **Most vulnerable features.** Rank the features by evasion rate at the same ε; compare with the most important
   features of the EDA (`01_eda.ipynb`) and of the tree (`02b_tree.ipynb`). One paragraph: are the features the
   detector relies on also the ones where noise hurts most?
4. **Minimum ε.** `eps_50` and `eps_90` of the curve of step 1 (`eps_summary`); per-flow minimal ε
   (`min_eps_per_flow`, draw 0) with its median and the share of flows never evaded; the smallest ε that makes a
   single feature reach 50% evasion, if any.
5. **Extra (baseline for 3.3)**, in the same loop as step 1: the same noise only on the client's controllable features
   and directions, `random_noise(..., d.features, constraint="client")`. It tells whether random padding and delays
   alone evade the detector, and it is the random baseline of the constrained attacks (rows with `constraint="client"`).
6. **Comments cell** answering: how fast the detector degrades with noise; which features are vulnerable; the
   minimum ε. Write `eps_50` of the noise clearly: 3B compares its attacks with it.

Done when: `noise.csv` and `noise_per_feature.csv` committed, the notebook runs from the top, comments written.

## 9. Part 3B — ART attacks, unconstrained (3.2) and constrained (3.3)

Notebook `03b_art_attacks.ipynb`. It runs in ~4 minutes (with `load_detector`).

**3.2 — unconstrained**

1. **FGSM and PGD on the grid.** `run_attack` for both attacks and every ε of the grid: metrics, and which YouTube
   flows are not detected at each ε (for the per-flow minimal ε) → `attacks.csv`. Plot: `recall_1` and
   `robust_accuracy` against ε for noise (from `noise.csv`, when 3A has committed it), FGSM and PGD.
2. **Is PGD strong enough?** At ε = 0.05 and 0.1: PGD with `max_iter=100` and with `num_random_init=5`. If the
   evasion rate does not change much, the shared settings are enough; say so in one sentence.
3. **Minimum ε and comparison with the noise** ("Is the distance similar to the one you obtained?"): `eps_50`,
   `eps_90` and the median per-flow minimal ε for FGSM and PGD, next to the ones of the noise (3A). Optional:
   `run_attack(..., "fgsm", eps_max, ..., minimal=True, eps_step=...)` stops every flow at the smallest multiple of
   `eps_step` that evades, so the distance of an evaded flow is its minimal ε (the flows still detected keep the
   perturbation of `eps_max`: count only the evaded ones). A useful reference for the discussion: the median L2
   distance between a YouTube flow and the nearest non-YouTube flow (~0.18 in the probe).
4. **Which features are affected more on average?** `perturbation_by_feature` on the YouTube flows, for FGSM
   and PGD at ε = 0.1 and 0.5 → `attack_features.csv`. Bar plot of the 10 features with the
   largest share of the norm; compare with 3A's most vulnerable features and with the tree's importances.

**3.3 — constrained**

5. **Same attacks with the client constraints.** The same grid with `constraint="client"` → `attacks.csv` gets the
   rows with `constraint="client"`. Check in a cell that no fixed feature changes and that every change is in an allowed
   direction (`lo <= x_adv <= hi`).
6. **Constrained vs unconstrained at the same ε:** plot and table of `robust_accuracy` and `recall_1`. "Which ε
   is now required?": `eps_50` and `eps_90` with constraints. Also report the measured distance: the clip removes
   part of the perturbation, so the constrained flows are closer than ε.
7. **Which controllable features the attack uses:** padding, delays or the TCP window? Translate (`to_raw`) the
   change of a few evaded flows into raw units (bytes, microseconds for the times) to judge if the attack is cheap for a
   real client.
8. **Extras (in order of usefulness, if there is time):**
   - client without `set` (only padding and delays): the same grid with `constraint="client_no_set"`: how much of
     the evasion comes from the TCP window alone;
   - PGD projected on `[lo, hi]` at every step (a short custom loop with `classifier.loss_gradient`, projection on the
     box and on the L2 ball): `docs/SECTION3_CONTROLLABLE_FEATURES.md` notes that clipping only at the end makes the
     attack weaker; this measures by how much.
9. **Comments cell:** answers to every question of 3.2 and 3.3, and the implications: what a real client needs to do
   to evade, and what this means for the detector (e.g. if the TCP window alone is enough, the detector relies on a
   feature the attacker sets for free).

Done when: `attacks.csv` and `attack_features.csv` committed, the notebook runs from the top, comments written.

## 10. Part 3C — Adversarial training (3.4)

Notebook `03c_adversarial_training.ipynb`. Do not change `src/models.py`; the detector
`mlp_youtube.*` is only read. The first run trains the models: on an RTX 5070 an epoch takes ~2 s without PGD flows
and ~14 s with them, so at most ~25 minutes per adversarial model (100 epochs; early stopping usually stops
earlier). After that the notebook loads them and runs in ~8 minutes.

1. **Data as in Section 2.3.** `group_sample(d.X_train, d.y_train, d.groups_train, fraction=0.1)` with seed 42:
   the same 90% for training and 10% for early stopping as the detector, scaled with `d.scaler` (fitted on that same
   90%: check it, a scaler fitted on that 90% must have the same minimum and maximum).
2. **Choose ε for training without looking at the test set.** PGD curve of the detector on the 10%
   early-stopping set (training data): `eps_50` without constraints and with the client's constraints. Choosing them
   on the test set would make the test a validation set (Lecture 7).
3. **Training** with `adversarial_training` (`src/attacks.py`), the algorithm of ART's `AdversarialTrainer`:
   every batch has half clean flows and half PGD flows crafted against the current model (PGD with 10 steps of
   ε/4), class weights and early stopping as the detector (patience 5, at most 100 epochs, loss on the 10% set with
   the same half of PGD flows). The function is used instead of `AdversarialTrainer` because `AdversarialTrainer`
   can't pass ART's `mask`; without constraints it gives exactly the same weights (section 6). Three models:
   - `advtrain_none_eps0`: no PGD flows, the same training path. Check: its metrics on the 10% set must be close
     to the detector's; otherwise something in the ART path is wrong, stop and fix it;
   - `advtrain_none_eps<ε>`: PGD without constraints at the unconstrained `eps_50` (~0.05 in the probe), the classic
     adversarial training;
   - `advtrain_client_eps<ε>`: PGD with the client's constraints at the constrained `eps_50` (~0.2–0.5), the
     realistic attacker of 3.3. Not with the unconstrained PGD at that ε: with ε ≥ ~0.18 an unconstrained attacker
     can move many YouTube flows onto real flows of other apps, so no detector can be robust there, and training
     against it would only destroy the clean accuracy.
4. **Save**: `results/models/mlp_youtube_advtrain_<constraint>_eps<ε>` (no "." in the name: `eps0p05`) with
   `save_mlp`, plus `_params.json` (settings, best epoch, loss per epoch). They are in git (`!results/models/mlp_*`):
   commit them, the merged notebook loads them.
5. **Evaluation on the test set** (only now), for the detector and the three new models:
   - clean: `compute_metrics` → `advtrain_clean.csv` (accuracy, precision, recall = detection rate, F1, AUC-ROC);
   - new adversarial data, crafted against **each** model: FGSM and PGD, unconstrained and with the client
     constraints, on `EPS_GRID` → `advtrain.csv` (`model` column: `detector`, `advtrain_none_eps0p05`, ...).
   Plot: `recall_1` and `robust_accuracy` against ε for PGD, one line per model, unconstrained and constrained.
6. **Extra:** transfer, i.e. the adversarial flows crafted against the old detector given to the new models.
7. **Comments cell:** cost of robustness on clean data (accuracy, precision, recall); robust accuracy and detection
   rate under attack; the new `eps_50`; whether the realistic (constrained) attacker is stopped; limits (the
   defence is tuned for one ε and one attack, an attacker that knows it can adapt).

Done when: the three models, `advtrain.csv` and `advtrain_clean.csv` committed, the notebook runs from the top
(loading the saved models), comments written.

## 11. Checks, summary (`03d_summary.ipynb`) and the single notebook (`03_adversarial.ipynb`) — integration

When the three branches are merged into `main`:

1. **Checks** (integration), on `main` with all the parts:
   - code: every notebook follows section 4 (shared cell identical, prefixes, `d` never changed, other parts read
     only from the CSV files, seeds) and runs from the top in a new kernel; `src/` changed only by agreed commits;
     `results/models/mlp_youtube.*` never changed (`git log -- results/models/mlp_youtube.pt` has no Section 3
     commit);
   - data: `noise.csv`, `attacks.csv` and `advtrain.csv` have the columns of `result_row` and every ε of `EPS_GRID`; at
     ε = 0 the detector has the metrics of Section 2.3 (accuracy 0.8975, `recall_1` 0.9389); `max_l2` ≤ ε (up to float32
     rounding, ~1e-5 relative); the rows of the detector in `advtrain.csv` equal the ones in `attacks.csv` for the same
     attack, constraint and ε (up to the last digits); the models of 3C are committed and `advtrain_none_eps0` is close
     to the detector on clean data;
   - plausibility, to look into if it fails: PGD at least as strong as FGSM, the constrained attacks weaker than the
     unconstrained ones at the same ε, the comments agree with the numbers.
   A problem goes back to the owner of the notebook, who fixes it and commits; a small fix can be done directly by
   the integration, telling the owner.
2. **`03d_summary.ipynb`** (integration), on the checked results: the shared first cell, then it only reads the CSV
   files: one plot with the detection rate of the detector against ε for noise, FGSM and PGD (unconstrained and
   constrained), the table of `eps_50` / `eps_90` for every model, attack and constraint, the clean metrics of the
   adversarially trained models, and short answers to all the questions of the PDF (section 12).
3. **Merge** (integration) with a short `nbformat` script (kept by the integration, run from the project root): it
   rebuilds `notebooks/03_adversarial.ipynb` with the introduction already in it (its first markdown cell, by Stefano),
   the shared first cell once, then the cells of `03a`, `03b`, `03c`, `03d` without their titles, without outputs. It
   keeps the notebook's metadata (kernel). It stops if a notebook has a different shared first cell.
4. Open `03_adversarial.ipynb`, **Restart & Run All**, save, check that the outputs are on disk. The run rewrites the
   CSV files of `results/section3/` (same numbers as the parts, up to the last digits on another GPU) and loads the
   models of 3C. Expected time: about 12 minutes (725 s in the test of section 6).
   The CSV files must stay the same as the ones of the parts, apart from `time_s` and the last digits.
5. Commit `notebooks/03d_summary.ipynb`, `notebooks/03_adversarial.ipynb` and the CSV files.

If a part changes after the merge, its owner updates their notebook and the integration runs the script again: the merge
can be repeated at any time, it never edits the notebooks of the parts.

## 12. Questions the report must answer

| Question (PDF) | Where |
| --- | --- |
| Does the detector detect the app before the attacks? | `load_detector` (first cell) |
| How does robust accuracy (whole test set and YouTube recall) degrade with the noise ε? | 3A, step 1 |
| Which features are the most vulnerable to noise? | 3A, steps 2–3 |
| What is the minimum ε that frequently deceives the classifier? | 3A, step 4 |
| How do FGSM and PGD degrade the detector at different ε? | 3B, step 1 |
| Is the distance (ε) similar to the one obtained with the noise? | 3B, step 3 |
| Which features are affected more on average? | 3B, step 4 |
| Which features can a real attacker control, and in which direction? | `SECTION3_CONTROLLABLE_FEATURES.md` |
| Robust accuracy of constrained vs unconstrained attacks at the same ε | 3B, step 6 |
| Which ε is now required? Implications? | 3B, steps 6–9 |
| Clean accuracy, robust accuracy and detection rate after the countermeasure, on new adversarial data | 3C, step 5 |

## 13. Order of work and sync points

1. The group reads this plan and agrees on section 5 (ε grid, metrics, "frequently deceive" = 50%) and section 4.
2. The integration commits step 0 on `main` (done). 3B and 3C can meanwhile read ART's `get_started_pytorch.py` and the
   docs of `FastGradientMethod`, `ProjectedGradientDescent` and `AdversarialTrainer`.
3. Everybody creates their branch from the updated `main` (section 7) and works in parallel.
4. Sync: 3A shares the `eps_50` of the noise (for 3B, step 3); 3B shares the `eps_50` of PGD on the test set (3C
   chooses its ε on the early-stopping set, but the two should be close).
5. Each part merges its branch into `main` when its "done when" is met.
6. The integration checks the parts, writes `03d` and runs the merge (section 11); the group writes the report of
   Section 3.

