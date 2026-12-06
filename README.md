# Machine Learning Coursework

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Jupyter Notebook](https://img.shields.io/badge/jupyter-%23FA0F00.svg?style=for-the-badge&logo=jupyter&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black)

Fifth-semester coursework for Machine Learning (UE24CS352A) at PES University. The labs progress from data preparation and classical models to neural networks, probabilistic sequence models, and image classification. The completed notebooks include the implementations and recorded results.

---

## Repository Structure

| Module | Topic | Lab Coverage |
| :--- | :--- | :--- |
| **[lab-01](lab-01/)** | **Exploratory Data Analysis** | Profile the StayEase hotel bookings dataset, check for missing or inconsistent values, and analyze how cancellation rates vary across booking channels and lead times. |
| **[lab-02](lab-02/)** | **PyTorch Fundamentals** | Practice tensor indexing, reshaping, broadcasting, and batched matrix multiplication. Use automatic differentiation to update parameters and move tensors to a GPU when available. |
| **[lab-03](lab-03/)** | **Decision Trees** | Train decision trees on the Wisconsin Breast Cancer dataset. Compare Gini impurity and entropy, measure overfitting as tree depth increases, and evaluate cost-complexity pruning and grid search. |
| **[lab-04](lab-04/)** | **K-Nearest Neighbors and Model Evaluation** | Compare KNN, decision trees, and a voting classifier on Wine Quality and Banknote Authentication. Tune model settings with manual and built-in searches and evaluate the results with confusion matrices and ROC curves. |
| **[lab-05](lab-05/)** | **Linear and Logistic Regression** | Compare how linear and logistic regression respond to outliers in a toy dataset. Build a Wine Quality classification pipeline and measure how probability thresholds change precision and recall. |
| **[lab-06](lab-06/)** | **Multilayer Perceptrons** | Implement forward propagation, backpropagation, and Xavier initialization in NumPy for nonlinear regression. Compare the effects of learning rate, batch size, and activation functions using loss curves and prediction plots. |
| **[lab-07](lab-07/)** | **Support Vector Machines** | Fit linear, polynomial, and radial basis function kernels on the Moons and Banknote Authentication datasets. Plot decision boundaries and compare how the penalty parameter `C` affects the margin. |
| **[lab-08](lab-08/)** | **Naive Bayes and Bayesian Model Averaging** | Implement Multinomial Naive Bayes on PubMed 20k RCT, compare count and TF-IDF features, and measure how smoothing affects macro F1. Combine classifier predictions using posterior weights. |
| **[lab-09](lab-09/)** | **Hidden Markov Models** | Implement Viterbi decoding and the forward algorithm in PyTorch. Use the supplied test harness to check the most likely state sequence and observation likelihood. |
| **[lab-10](lab-10/)** | **Convolutional Neural Networks** | Train a three-stage CNN in PyTorch to classify rock, paper, and scissors images. Evaluate it on a held-out test split and try individual images. The saved notebook run reports **97.26% test accuracy**. |

---

## Internal Module Layout

Each lab directory contains a completed notebook. Instructions, starter notebooks, and datasets are included where supplied.

```text
lab-XX/
├── lab-xx-instructions.pdf      # Exercise instructions
├── lab_xx_boilerplate.ipynb     # Starter notebook
├── pes1ug25cs843_lab_xx.ipynb   # Completed implementation and saved output
└── dataset/                     # Local data files or splits
```

Lab 04 contains separate notebooks for Wine Quality and Banknote Authentication. Lab 09 adds a standalone implementation and test harness.

---

## Technologies Used

- The labs use **Python** and **Jupyter Notebook**.
- **Modeling and numerical computing** use PyTorch, Torchvision, scikit-learn, NumPy, and SciPy.
- **Data preparation and visualization** use Pandas, Matplotlib, and Seaborn.

---

## Setup & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/shakthi-raja/ml-lab-coursework.git
cd ml-lab-coursework
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt notebook
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open a completed notebook and run its cells in order. For a local Jupyter session, update the notebook’s dataset paths where needed.

- In **Lab 01**, replace the Colab CSV path with the bundled file. [StayEase dataset](lab-01/stayease-cleaned-dataset.csv)
- In **Lab 08**, point the train, development, and test paths to the files in the bundled `dataset/` directory. [PubMed data splits](lab-08/dataset/)
- In **Lab 10**, set `src_root` to the directory containing the downloaded `rock/`, `paper/`, and `scissors/` folders. Replace the notebook’s `/content/dataset` paths with a writable local dataset directory. [CNN notebook](lab-10/pes1ug25cs843_lab_10.ipynb)

### 4. Running Algorithm Verification Tests (Lab 09 HMM)

From the repository root with the virtual environment active, run the HMM test harness against the included solution module.

```bash
cd lab-09
python3 test.py --ID rr_l_pes1ug25cs843_week11
```

---

## License

This repository is licensed under the [MIT License](LICENSE).
