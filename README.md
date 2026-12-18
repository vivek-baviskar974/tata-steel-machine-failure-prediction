# Tata Steel Machine Failure Prediction

I built this project to predict machine failures from industrial sensor logs before a breakdown actually stops the line. Most runs in the plant are normal, so the real challenge here is catching rare failures without flooding the maintenance team with false alerts.

## Link
- Colab Notebook: [Open in Google Colab](https://colab.research.google.com/drive/1bc73Ce9aKnaQFGbe4ZUWG1BuREoLyr8u?usp=sharing)

## About the Data
The dataset is split into `data/train.csv` (136,429 labeled rows) and `data/test.csv` (90,954 unlabeled rows). Both files have zero missing values.

One quick catch from the data check: if you look for duplicates with `id` included, it shows 0 because every row has a unique ID. Once I ignored `id`, I found 1,134 repeated sensor rows in train (about 0.8%) and 523 in test. I kept them because the sensor numbers are rounded, so identical readings can happen naturally.

The main headache is class imbalance. Only 2,148 out of 136,429 training rows are failures (1.57%, roughly a 63:1 split). A lazy model that always guesses "no failure" would score over 98% accuracy and still miss every single breakdown. Because of that, I ignored accuracy when picking models and looked at PR-AUC, F1-score, Precision, Recall, and ROC-AUC instead.

## What I Did
First, I checked the five failure-mode columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) against `Machine failure`. They line up closely, though not perfectly (1,641 failures have a flag, 507 failures have none, and 315 flagged rows are normal). Since those flags explain the cause after a failure has already happened, I dropped all five along with `id` and `Product ID` so nothing leaks into training.

From the raw readings, I made two physics-based columns: `Temp_Diff [K]` (process temperature minus air temperature) and `Power [W]` (torque times angular speed). After running 15 EDA charts and 3 hypothesis tests with effect sizes (Cohen's d and Cramér's V), `Torque [Nm]` clearly stood out as the strongest single signal (around 50 Nm on failed runs vs 40 Nm on normal runs, Cohen's d = 1.18). `Tool wear [min]` came next (133 vs 104 min, d = 0.45), with failure risk climbing steadily past 180 minutes. `Type` gave a tiny p-value only because there are 136k rows; its Cramér's V is just 0.012.

For preprocessing:
- I checked failure rates inside the IQR outliers instead of blindly capping them. Torque outliers fail 32.26% of the time (more than 20x the baseline rate) and Power outliers fail 19.51% of the time. I left them untouched because those spikes are real stress events, not typos.
- A VIF check showed heavy overlap across `Process temperature [K]`, `Temp_Diff [K]`, `Torque [Nm]`, and `Power [W]`. Dropping `Process temperature [K]` and `Power [W]` brought all remaining VIF values under 5.
- That left 6 clean features: `Air temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `Temp_Diff [K]`, and ordinally encoded `Type` (L=0, M=1, H=2).
- I used an 80/20 stratified split, fit `StandardScaler` on `X_train` only (for Logistic Regression), and handled imbalance with class weights computed from `y_train` (`62.53:1`) rather than oversampling with SMOTE.

## Model Results
Tested on the 27,286-row validation split (430 real failures), sorted by PR-AUC:

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost (Base) | 0.1804 | 0.7302 | 0.2893 | 0.9216 | 0.4266 |
| Random Forest (Tuned) | 0.4720 | 0.5488 | 0.5075 | 0.9190 | 0.4228 |
| XGBoost (Tuned) | 0.1175 | 0.8093 | 0.2052 | 0.9254 | 0.4187 |
| Random Forest (Base) | 0.6214 | 0.2977 | 0.4025 | 0.9005 | 0.4012 |
| Logistic Regression (Tuned) | 0.0505 | 0.7093 | 0.0943 | 0.8172 | 0.1537 |
| Logistic Regression (Base) | 0.0508 | 0.7093 | 0.0948 | 0.8172 | 0.1531 |

Logistic Regression stayed flat around 0.15 PR-AUC even after tuning, which makes sense since the torque vs speed failure zone is curved, not a straight line.

Between the two tree models, I kept **Random Forest (Tuned)** as the default pick. It gives the best balance (0.5075 F1, 0.4228 PR-AUC) without triggering constant false alarms. Coming from a pharma manufacturing background, this feels a lot like setting alert limits on Critical Process Parameters: you want to catch equipment drifting out of spec early, just not so aggressively that you halt good batches all day. I also saved **XGBoost (Tuned)** alongside it because it catches more breakdowns (0.8093 recall, 0.9254 ROC-AUC), though its aggressive class weight pushes false alarms up until you tune the probability threshold. You can even see that in the Section 8 sanity check, where a normal validation run scores 0.0469 under Random Forest vs 0.6192 under XGBoost.

## What Drove the Predictions
In both tuned tree models, the top three features are `Torque [Nm]`, `Rotational speed [rpm]`, and `Tool wear [min]`. Random Forest leans hardest on torque (about 0.30) and speed (about 0.29), while XGBoost puts rotational speed well in front (about 0.40). `Temp_Diff [K]` lands fourth at about 0.12 in both models, beating raw `Air temperature [K]`, and `Type` barely registers (0.01 to 0.03).

## Files in This Repo
- `TATA_Steel_Machine_Failure_Prediction.ipynb` - full Colab notebook with EDA, hypothesis tests, preprocessing, tuning, feature importance, and model saving
- `data/` - `train.csv` and `test.csv`
- `README.md` - this write-up

## How to Run It
Open `TATA_Steel_Machine_Failure_Prediction.ipynb` in Google Colab and hit **Runtime -> Restart and run all**. It pulls both CSVs straight from `data/` on `main`, so no manual upload is needed. Section 8 exports `rf_best_model.joblib`, `xgb_best_model.joblib`, and `feature_names.joblib` into an `artifacts/` folder inside Colab.

One note on runtime: the Random Forest 3-fold CV loop in Section 7 takes about 5 minutes on Colab's free CPU, while everything else finishes in seconds.

## What I'd Do Next
- Tune the decision threshold on XGBoost so we can keep high recall without so many false stops.
- Run SHAP or permutation importance to check feature interactions, not just split counts.
- Score `test.csv` and wrap the saved `.joblib` model in a small Streamlit app so plant engineers can test sensor inputs directly.
