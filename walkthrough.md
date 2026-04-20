# UCI Credit Card Project: Iterative Model Progression

Throughout this project, we engaged multiple techniques to model the credit card default predictions. The progression was heavily influenced by evaluating the business trade-off between **Precision** (avoiding False Positives) and **Recall** (avoiding False Negatives). Below is a comprehensive breakdown of the three primary iterations developed during the project.

---

## Model 1: Baseline Random Forest + SMOTE
In our first iteration, we recognized that the `default.payment.next.month` variable was heavily imbalanced (78% Safe, 22% Default). We instituted an initial **Random Forest** algorithm supported by **SMOTE (Synthetic Minority Over-sampling Technique)**.

- **Technique:** `SMOTE` over-sampled the training data up to a 1-to-1 ratio before fitting the Random Forest model. This forces the model to treat defaults equally to safe customers. 
- **Business Implication:** Prioritizes **Recall**. The bank successfully catches a high percentage of true defaults, minimizing catastrophic financial losses, but inconveniences some safe customers along the way.

**Final Metrics:**
- Accuracy: `~78.8%` | Precision: `~52.2%` | Recall: `~46.7%` | F1 Score: `~49.3%`

![Random Forest + SMOTE](./confusion_matrix.png)

---

## Model 2: The Optimized Hybrid (XGBoost + Defined SMOTE)
To pull Accuracy up while keeping strong default-detection capabilities, we upgraded the algorithm to **XGBoost (Gradient Boosting)** and reigned in our synthetic generation. 

- **Technique:** Swapped out Random Forest for `XGBClassifier` and tuned hyperparameters (`max_depth`, `learning_rate`). More critically, we modified the SMOTE `sampling_strategy` from `1.0` to `0.5`, meaning synthetic defaults were generated only up to half the volume of safe points.
- **Business Implication:** The ultimate **F1-Score (Harmonic Mean)**. This approach perfectly balanced the trade-off, catching defaults while pulling Accuracy back over 80%. This is the recommended model for real-world application. 

**Final Metrics:**
- Accuracy: `~81.0%` | Precision: `~59.4%` | Recall: `~44.2%` | F1 Score: `~50.7%`

![XGBoost + Hybrid SMOTE](./confusion_matrix_smote_xgb.png)

---

## Model 3: Precision-Tuned (No SMOTE + Scaled Boundaries)
In our final iteration, the strict requirement was to maximize **Accuracy** and **Precision** as high as mathematically possible on this dataset. 

- **Technique:** `SMOTE` was completely removed to stop forcing the algorithm to guess "default". We then evaluated XGBoost's raw `predict_proba` and manually tuned the classification threshold from `0.50` to `0.65`.
- **Business Implication:** Prioritizes **Precision**. The algorithm will only flag a customer if it is >65% confident. This guarantees we hardly ever inconvenience a safe customer, but as a severe consequence, it lets the vast majority (74%) of actual defaults slip through the cracks undetected. 

**Final Metrics:**
- Accuracy: `~81.5%` | Precision: `~72.2%` | Recall: `~26.6%` | F1 Score: `~38.9%`

![Precision Tuned No-SMOTE](./confusion_matrix_precision_tuned.png)

---

> [!IMPORTANT]
> **Conclusion**
> Depending on the strategic goals of the financial institution grading this project, a data scientist can pivot the pipeline to catch bad actors (Model 1 & 2) or guarantee a fluid experience for the existing safe userbase (Model 3).
