# Income Classification using LightGBM

**Team:** DS Explorers  
**Members:** Rishov Paul, Parama Dey, and Prithujit Ghosh  

---

## 1. Problem Definition

The Income Classification task is a **supervised binary classification** problem aimed at predicting whether an individual's annual income exceeds \$50,000 based on census-derived demographic, educational, and employment factors.

Derived from the U.S. Census Bureau **"Adult"** database, the target variable (`Income`) is split into two discrete classes:
- **Class `0`:** Annual income is less than or equal to \$50,000.
- **Class `1`:** Annual income is strictly greater than \$50,000.

From a business, economic, and policy perspective, predicting income levels allows organizations and government entities to analyze key socio-economic drivers of wealth, evaluate wage disparities across demographic groups, and optimize resource allocation. This project utilizes **LightGBM (Light Gradient Boosting Machine)** to learn the non-linear decision boundary separating the two income brackets.

---

## 2. Concepts Used

- **Supervised Binary Classification:** Mapping quantitative and qualitative census variables to a binary income outcome (0 for <= \$50,000, 1 for > \$50,000).
- **Gradient Boosting Framework (LightGBM):** Leveraging leaf-wise tree growth with **Gradient-based One-Side Sampling (GOSS)** and **Exclusive Feature Bundling (EFB)** for fast, scalable ensemble learning.
- **Missing Value Imputation:** Identifying and handling systemic missing values (e.g., hidden as `'?'` or `NaN`) in categorical attributes like `Workclass`, `Occupation`, and `Country`.
- **Exploratory Data Analysis (EDA):** Statistical profiling of continuous numerical distributions (`Age`, `Capital Gain`, `Hours per week`) and categorical breakdown patterns.
- **Feature Engineering & Categorical Encoding:** Encoding text categories (`Education`, `Occupation`, `Marital status`) into numeric formats optimized for LightGBM's native categorical handling or standard machine learning pipelines.
- **Hyperparameter Tuning (Randomized & Grid Search):** Optimizing model hyperparameters (`num_leaves`, `learning_rate`, `max_depth`, `n_estimators`, `subsample`) via randomized exploration followed by exhaustive search over cross-validation folds.

---

## 3. Tech Stack Used

- **Language:** Python
- **Data Manipulation & Analysis:** `pandas`, `numpy`
- **Data Visualization:** `matplotlib`, `seaborn`
- **Machine Learning Frameworks:**
  - `lightgbm` (`LGBMClassifier`)
  - `scikit-learn` (`RandomizedSearchCV`, `GridSearchCV`, `train_test_split`, `StandardScaler`, `LabelEncoder` / `OneHotEncoder`, classification metrics)
- **Development Environment:** Jupyter Notebook / Google Colab

---

## 4. Data Description

The dataset consists of demographic, occupational, and financial features from the U.S. Census Adult database:

| Feature | Description |
| :--- | :--- |
| **`Age`** | The age of the individual, measured in years |
| **`Workclass`** | The type of employer the individual works for |
| **`fnlwgt`** | Final weight, representing the number of people the census believes the entry represents |
| **`Education`** | The highest level of education achieved by the individual |
| **`Education-Num`** | A numerical representation of the highest level of education achieved |
| **`Marital status`** | Marital status of the individual |
| **`Occupation`** | The type of occupation/job of the individual |
| **`Relationship`** | The familial relationship of the individual to others in the household |
| **`Sex`** | The biological sex of the individual |
| **`Capital Gain`** | Monetary profits of the individual in the past 12 months |
| **`Capital Loss`** | Monetary losses of the individual in the past 12 months |
| **`Hours per week`** | Number of hours the individual works per week |
| **`Country`** | Country of origin of the individual |
| **`Income` *(Target)*** | Annual income level of the individual (`<=50K` : `0`, `>50K` : `1`) |

---

## 5. Implementation Workflow

1. **Import Necessary Libraries:** Load modules for numerical processing (`pandas`, `numpy`), visualization (`matplotlib`, `seaborn`), model implementation (`lightgbm`), and parameter tuning (`scikit-learn`).
2. **Import the Dataset:** Read the U.S. Census Adult dataset containing demographic, occupational, financial, and target (`Income`) features.
3. **Identify and Handle Missing Values:** Locate missing data points across features (specifically `Workclass`, `Occupation`, and `Country`) and apply imputation techniques or clean non-standard representations (`'?'`).
4. **Exploratory Data Analysis (EDA):** Analyze distributions, correlations, and feature relationships:
   - *Continuous Metrics:* Inspect right-skewed variables (`Capital Gain`, `Capital Loss`), age distributions, `Hours per week`, and census weights (`fnlwgt`).
   - *Categorical Drivers:* Examine income breakdowns across `Education` / `Education-Num`, `Occupation`, `Workclass`, `Marital status`, `Relationship`, `Sex`, and `Country`.
5. **Data Preprocessing & Feature Engineering:**
   - Align `Education` strings with ordered `Education-Num` representations.
   - Transform categorical attributes via categorical encoding.
   - Format the target variable (`Income`: `<=50K` : `0`, `>50K` : `1`).
   - Split the dataset into training and testing sets.
6. **Building the Base Model:** Instantiate and train an initial baseline `LGBMClassifier` using default parameters to record baseline precision, recall, F1-score, and ROC-AUC.
7. **Hyperparameter Optimization using Random Search CV:** Perform broad parameter exploration using `RandomizedSearchCV` across tree structures, learning rates, and sampling parameters.
8. **Hyperparameter Optimization using Grid Search CV:** Conduct fine-tuned, exhaustive grid searches using `GridSearchCV` focused around the optimal parameter region identified by the randomized search.
9. **Final Evaluation & Model Assessment:** Evaluate the optimized LightGBM model on unseen test data to output finalized performance metrics and feature importances.

---


## 6. How to Run the Project

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd <repository-folder>
   ```
2. **Install the required dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn lightgbm scikit-learn jupyter
   ```
3. **Launch the notebook:**
   Open `<notebook-name>.ipynb` in **Jupyter Notebook** or upload it to **Google Colab** along with the dataset CSV file, then run all cells sequentially.

---

## 7. Contributors

- **Rishov Paul**
- **Parama Dey**
- **Prithujit Ghosh**

*Developed with curiosity by **Team DS Explorers**.*
