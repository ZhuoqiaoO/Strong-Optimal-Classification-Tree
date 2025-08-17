# Strong-Optimal-Classification-Tree

### Overview

Decision trees are widely utilized machine learning tools for addressing classification problems. Given a dataset $X$ with $p$ features and corresponding labels $Y$ with $K$ distinct classes, decision trees typically operate by recursively applying binary tests at each internal node. These tests route data points through branches based on feature thresholds, ultimately classifying them at leaf nodes.

Common decision tree-based methods with high predictive accuracy, such as Random Forest and XGBoost, generally sacrifice interpretability, making it challenging to discern which features significantly influence decisions. The Classification and Regression Tree (CART) method is a widely used interpretable tree algorithm; however, CART employs greedy, top-down heuristics that can result in suboptimal predictive performance.

The Optimal Classification Tree (OCT) approach, introduced by Bertsimas and Dunn (2017) $1$, presents a novel alternative. OCT formulates the entire decision tree construction as a single mixed-integer programming (MIP) problem, enabling the generation of interpretable decision trees with optimal predictive performance. The Strong Optimal Classification Tree (SOCT) introduced by Aghaei et al. (2023) $2$ further improves the OCT method by reformulating the problem as a min-cut/max-flow problem and applying the Bender's Decomposition technique to fully leverage the power of MIO. 

### Project Description

This project, a collaborative effort by Xiaoyan Lin and Zhuoqiao Ouyang, aims to replicate and understand the SOCT methodology through numerical experimentation. We implemented an SOCT class in Python using the Gurobi optimization solver. The implementation includes:

* **SOCT fitting models: Flow OCT and Benders' OCT**: Formulated as MIP consistent with the original SOCT paper. The Flow OCT corresponds to the original OCT problem after being reformulated as a min-cut/max-flow problem and the Bendes' OCT corresponds to the Flow OCT problem after the Benders' Decomposition technique. 
* **Prediction function**: Outputs predictive accuracy on testing datasets.
* **Additional utilities**: Data extraction and preprocessing functions tailored for datasets sourced from the UCI Machine Learning Repository and for cross-validation.

### Numerical Experiments

We evaluated our implementation using 5 real-world datasets. Each dataset was partitioned into 5 folds, comprising a training set (50%), validation set (25%), and testing set (25%). We used the training set and validation set to tune the hyperparameter $\lambda$; after obtaining the optimal lambda, we combined the training set and validation set as one training set and report the prediction accuracy on the testing set. We trained depth 2 and depth 3 trees for both the Flow and Benders OCT and compared their results with the OCT tree of depth 2 (we also implemented an OCT class in Python, see $3$ for details). 

### References

$1$ Bertsimas, D., & Dunn, J. (2017). Optimal Classification Trees. *Machine Learning, 106*(7), 1039–1082. $arXiv:2103.15965$

$2$ Aghaei, A., Gómez, J., & Vazirani, V. V. (2023). Strong Optimal Classification Trees. *arXiv preprint arXiv:2103.15965*. [https://arxiv.org/abs/2103.15965](https://arxiv.org/abs/2103.15965)

$3$ https://github.com/ZhuoqiaoO/Optimal-Classification-Tree

For more information on the Gurobi optimization solver: [Gurobi Optimization](https://www.gurobi.com).
