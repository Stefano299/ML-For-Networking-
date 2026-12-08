# ML4N — Part 10: Supervised Learning Techniques
**Course:** Machine Learning for Networking (ML4N) — Prof. Luca Vassio (Politecnico di Torino)  
**Source:** `10_ML4N_SupervisedTechniques.pdf` (74 slides)  
**Purpose:** Concise lecture summary for Claude / LLMs covering the supervised models, design choices, key intuitions, and `scikit-learn` notes discussed in class.

---

## 1. Recap & Overview
- **ERM framework:** Data + Model (hypothesis space $\mathcal{H}$) + Loss function, tuned via a **validation set** and minimized with iterative methods (e.g., Gradient Descent).
- **Algorithms covered in this lecture:**
  - **Regression:** LASSO, Decision Trees, Random Forests, $k$-NN (Neural Networks in future lectures).
  - **Classification:** SVM, Naive Bayes, Decision Trees, Random Forests, $k$-NN (Neural Networks in future lectures).

---

## 2. LASSO Regressor
- **What it is:** Linear regression with an **$L_1$ regularization penalty** ($\lambda \|\mathbf{w}\|_1$) on the squared loss.
- **Why use it:** Standard linear regression overfits when $m < n$ (fewer samples than features) or fails to generalize even when $m > n$.
- **Key behavior:** Increasing $\lambda$ drives more weights to **exact zero**, effectively performing **automatic feature selection**.
- **Preprocessing requirement:** **Standardize features** before LASSO so penalties don't depend on feature units/scales.
- **sklearn:** `sklearn.linear_model.Lasso` — minimized via **coordinate descent** (one partial derivative at a time).

---

## 3. Support Vector Machines (SVM)
- **What it is:** Binary classifier ($y \in \{-1, +1\}$) on numeric features using linear maps (or kernels) with **regularized hinge loss** ($L_2$ penalty).
- **Core intuition:** Find a separating hyperplane that **maximizes the margin** (distance to the closest points of each class), trading off margin width against margin violations/mistakes.
  - Hinge loss is `0` for points on or beyond the margin, `0 < L < 1` inside the margin, `1` on the boundary, and `> 1` when misclassified.
  - More robust to small data perturbations than logistic regression.
- **Non-linear boundaries:** Use **kernels** (e.g., **Gaussian/RBF kernel**) to implicitly map data into a higher-dimensional space where nearby points have similarity near `1` and distant points near `0`.
- **sklearn:** `sklearn.svm` (`SVC`, `LinearSVC`) — solved via Quadratic Programming (QP) or gradient descent. Hyperparameter `C` is inversely proportional to regularization strength $\lambda$ (smaller `C` = stronger regularization).

---

## 4. Naive Bayes Classifiers
- **What it is:** Probabilistic generative classifier supporting **multiclass** classification on numeric and categorical features, targeting 0/1 loss via the Bayes-optimal rule (pick class $y$ with highest posterior $p(y \mid \mathbf{x})$).
- **Naive assumption:** Features are conditionally independent given the class: $p(x_1, \dots, x_d \mid y) = \prod_\alpha p(x_\alpha \mid y)$.
- **Gaussian Naive Bayes:** Models each feature $x_i$ given class $y$ as a Gaussian whose mean and variance are estimated directly via Maximum Likelihood (sample mean and variance per class).
  - With shared feature variances across binary classes, it is a **linear classifier**; with class-dependent variances, boundaries are generally **quadratic**.
- **sklearn:** `sklearn.naive_bayes.GaussianNB` — no iterative ERM optimization; directly estimates class priors, means, and variances from training data.

---

## 5. Decision Trees (DT)
- **What it is:** **Piece-wise constant** flowchart model for **classification and regression** with numeric and categorical features.
  - Internal nodes test a condition on a feature; branches represent outcomes; leaves output a class label (classification) or scalar value (regression).
- **Training:** Built **locally and greedily** (CART, ID3, C4.5, etc.) by picking the split that maximizes **impurity reduction** (e.g., **Gini index** or **Information gain / entropy**). Does not guarantee the globally optimal tree.
- **Complexity & trade-offs:**
  - Handles non-linear boundaries, very fast at inference ($O(d)$ comparisons for depth $d$), and interpretable when small.
  - Deep trees overfit; shallow trees underfit (tune via validation curve).
- **Key sklearn hyperparameters:** `max_depth`, `max_leaf_nodes`, `min_samples_leaf`, `min_samples_split`, `criterion`, `ccp_alpha` (pruning). Can export via `tree.export_graphviz`.

---

## 6. Random Forests (RF)
- **What it is:** **Ensemble of $K$ decision trees** for **classification and regression**.
  - Aggregates predictions via **majority voting** (classification) or **averaging** (regression).
- **Why it works:** Averaging diverse trees **reduces variance** and mitigates single-tree overfitting.
- **How diversity is created:** Each tree is trained on a random subset of samples (or **bootstrap** sample with replacement) and considers a random subset of candidate features at each split.
- **sklearn:** `RandomForestClassifier`, `RandomForestRegressor` — key parameters: `n_estimators` ($K$, tune until validation error plateaus), `max_samples`, `max_features`. Also provides feature importance rankings.

---

## 7. $k$-Nearest Neighbors ($k$-NN)
- **What it is:** **Instance-based (lazy) learning** for **classification and regression** on numeric features.
  - **No loss function and no training/parameter fitting:** simply stores the training set and finds the $k$ closest points at prediction time (cheap to fit, expensive to deploy).
- **Prediction:**
  - Classification: majority vote (uniform) or distance-weighted vote.
  - Regression: average (uniform) or distance-weighted average of neighbors' targets.
- **Key caveats:**
  - **Choosing $k$:** Too small $\rightarrow$ sensitive to noise; too large $\rightarrow$ includes points from other classes.
  - **Feature scaling is mandatory** (normalize/standardize) so large-scale features don't dominate distances.
  - Suffers from the **curse of dimensionality** when $n$ is large.
- **sklearn:** `KNeighborsClassifier`, `KNeighborsRegressor` in `sklearn.neighbors`.

---

## 8. Quick Comparison

| Method | Task | Features | Scaling Needed? | Key Hyperparameters |
| :--- | :--- | :--- | :---: | :--- |
| **LASSO** | Regression | Numeric | **Yes** | $\lambda$ (`alpha`) |
| **SVM** | Classification (or Reg.) | Numeric | **Yes** | `C`, kernel, `gamma` |
| **Naive Bayes** | Classification | Numeric / Categorical | No | Distribution choice |
| **Decision Tree** | Class. & Regression | Numeric / Categorical | No | `max_depth`, `min_samples_leaf`, `ccp_alpha` |
| **Random Forest** | Class. & Regression | Numeric / Categorical | No | `n_estimators`, `max_features`, `max_samples` |
| **$k$-NN** | Class. & Regression | Numeric | **Yes** | `n_neighbors` ($k$), metric, `weights` |

---

## 9. Self-Assessment Quiz (Slide 72 / #84)
- **Task 1:** Build a zero-RMSE decision tree regressor on 7 given 3D training points (achieved by splitting until each leaf isolates a single sample) and evaluate it on 2 test points.
- **Task 2:** Compute 1-NN regression predictions on the same 2 test points using Euclidean distance.
