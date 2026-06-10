# Applied Statistics — Open Book Exam Reference

> **Exam topics:** PCA · Hierarchical Clustering · Linear Regression Diagnostics

---

## 0. Standard Imports

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# PCA
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Clustering
from scipy.cluster.hierarchy import dendrogram, linkage, cut_tree, cophenet, fcluster
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

# Regression
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
```

---

## 1. PCA

### 1.1 Full Workflow (standardised data — always do this)

```python
# 1. Standardise
scaler = StandardScaler()
X_std = scaler.fit_transform(X_df)          # fit on train, transform on test

# 2. Fit PCA
pca = PCA()                                  # keeps all components
scores = pca.fit_transform(X_std)            # n×p scores matrix

# 3. Explained variance
print(pca.explained_variance_ratio_)
cum_var = np.cumsum(pca.explained_variance_ratio_)
print(cum_var)                               # choose k where cum_var >= 0.80

# 4. Loadings  (p × p, rows = original vars, cols = PCs)
loadings = pca.components_.T                 # shape: (n_features, n_components)

# 5. Project new data (after fitting scaler + pca on train)
scores_new = pca.transform(X_std_new)
```

### 1.2 Scree Plot + Cumulative Variance

```python
p = X_df.shape[1]
fig, axs = plt.subplots(1, 3, figsize=(15, 5))

axs[0].plot(np.arange(1, p+1), pca.explained_variance_, marker='o')
axs[0].set_title('Scree plot (variances)')
axs[0].set_xlabel('Component')

axs[1].bar(X_df.columns, X_df.var(ddof=1))
axs[1].set_title('Original variances')
axs[1].tick_params(axis='x', rotation=45)

axs[2].plot(np.arange(1, p+1), cum_var, marker='o')
axs[2].axhline(0.8, color='blue', linestyle='--', label='80%')
axs[2].axhline(1.0, color='blue')
axs[2].set_ylim(0, 1)
axs[2].set_xlabel('Number of components')
axs[2].set_ylabel('Cumulative explained variance')
axs[2].legend()

plt.tight_layout(); plt.show()
```

### 1.3 Loading Bar Plots (first 3 PCs)

```python
fig, axs = plt.subplots(3, 1, figsize=(8, 12))
for i in range(3):
    axs[i].bar(X_df.columns, loadings[:, i])
    axs[i].set_ylim([-1, 1])
    axs[i].set_title(f'Loadings PC{i+1}')
    axs[i].tick_params(axis='x', rotation=45)
plt.tight_layout(); plt.show()
```

### 1.4 Score Scatter Plot (PC1 vs PC2)

```python
plt.figure(figsize=(6, 6))
plt.scatter(scores[:, 0], scores[:, 1], c='black', marker='o')
plt.axhline(0, linestyle='--', color='grey')
plt.axvline(0, linestyle='--', color='grey')
plt.xlabel('PC1'); plt.ylabel('PC2')
plt.title('PC1 vs PC2 Scores'); plt.show()
```

### 1.5 Score Plot Coloured by Category

```python
# Map a categorical column to colours
categories = df['Category'].unique()
color_map = {c: col for c, col in zip(categories, plt.cm.tab10.colors)}
colors = df['Category'].map(color_map)

plt.figure(figsize=(8, 6))
plt.scatter(scores[:, 0], scores[:, 1], c=colors, marker='o')
plt.xlabel('PC1'); plt.ylabel('PC2')
# Legend
handles = [plt.Line2D([0],[0], marker='o', color='w',
           markerfacecolor=color_map[c], markersize=8, label=c)
           for c in categories]
plt.legend(handles=handles, title='Category')
plt.show()
```

---

## 2. Hierarchical Clustering

### 2.1 Build Linkages

```python
# method options: 'single', 'complete', 'average', 'ward'
Z_single   = linkage(X, method='single')
Z_complete = linkage(X, method='complete')
Z_average  = linkage(X, method='average')
Z_ward     = linkage(X, method='ward')
```

### 2.2 Plot Dendrogram

```python
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
dendrogram(Z_single,   ax=axs[0], no_labels=True)
dendrogram(Z_complete, ax=axs[1], no_labels=True, color_threshold=2)
dendrogram(Z_average,  ax=axs[2], no_labels=True)
for ax, title in zip(axs, ['Single', 'Complete', 'Average']):
    ax.set_title(title)
plt.tight_layout(); plt.show()
```

### 2.3 Cut Tree into k Clusters

```python
k = 3
labels = cut_tree(Z_complete, n_clusters=k).flatten()   # returns 0-based labels
# OR using fcluster (same result, different API):
labels = fcluster(Z_complete, k, criterion='maxclust')  # returns 1-based labels
```

### 2.4 Evaluate Quality

```python
# Cophenetic Correlation Coefficient (higher = better preserved distances)
c, coph_dists = cophenet(Z_complete, pdist(X))
print(f'Cophenetic correlation: {c:.4f}')

# Silhouette score  (-1..1, higher = better)
sil = silhouette_score(X, labels)
print(f'Silhouette: {sil:.4f}')

# WSS (within-cluster sum of squares) — manual
def wss(X, labels):
    total = 0
    for cluster in np.unique(labels):
        Xc = X[labels == cluster]
        total += ((Xc - Xc.mean(axis=0))**2).sum()
    return total
```

### 2.5 Cluster Description (Standardised Mean Profile)

```python
from sklearn.preprocessing import StandardScaler
X_std = StandardScaler().fit_transform(X)
X_std_df = pd.DataFrame(X_std, columns=X.columns)
X_std_df['cluster'] = labels

profile = X_std_df.groupby('cluster').mean()
profile.T.plot(figsize=(10, 5))
plt.title('Cluster profiles (standardised)')
plt.xticks(rotation=45); plt.show()
```

---

## 3. Linear Regression Diagnostics

### 3.1 Fit OLS Model

```python
X_const = sm.add_constant(X_train)          # adds intercept column
model   = sm.OLS(y_train, X_const)
results = model.fit()
print(results.summary())                     # Durbin-Watson & Jarque-Bera inside
```

### 3.2 VIF — Collinearity

```python
# Rule of thumb: VIF > 5 is problematic
data = X_train.copy()
vif_df = pd.DataFrame()
vif_df['Feature'] = data.columns
vif_df['VIF'] = [variance_inflation_factor(data.values, i)
                 for i in range(data.shape[1])]
print(vif_df)
```

### 3.3 Independence — Durbin-Watson

```python
dw = durbin_watson(results.resid)
print(f'Durbin-Watson: {dw:.4f}')
# ~2 → no autocorrelation, <2 → positive, >2 → negative
```

### 3.4 Linearity & Homoscedasticity

```python
# Visual
fitted   = results.fittedvalues
residuals = results.resid

plt.figure(figsize=(8, 6))
sns.residplot(x=fitted, y=residuals, lowess=True,
              line_kws={'color': 'red', 'lw': 1.5})
plt.axhline(0, color='black', linestyle='--')
plt.xlabel('Fitted values'); plt.ylabel('Residuals')
plt.title('Residuals vs Fitted (linearity + homoscedasticity)')
plt.show()

# Breusch-Pagan test  (H0: homoscedastic)
bp_stat, bp_pvalue, _, _ = het_breuschpagan(results.resid, X_const)
print(f'Breusch-Pagan p-value: {bp_pvalue:.4f}')
# p < 0.05 → reject H0 → heteroscedastic
```

### 3.5 Normality of Residuals

```python
# 1. From summary
print(f"Jarque-Bera p-value:  {results.diagn['jbpv']:.4f}")
print(f"Skewness:             {results.diagn['skew']:.4f}")
print(f"Kurtosis:             {results.diagn['kurtosis']:.4f}")  # Gaussian ≈ 3

# 2. Shapiro-Wilk (best for n < 2000)
sw_stat, sw_pvalue = stats.shapiro(results.resid)
print(f'Shapiro-Wilk p-value: {sw_pvalue:.4f}')
# p < 0.05 → non-normal

# 3. QQ plot
fig = plt.figure(figsize=(6, 6))
stats.probplot(results.resid, dist='norm', plot=plt)
plt.title('QQ plot of residuals'); plt.show()
```

### 3.6 Leverage & Cook's Distance

```python
# Quick influence plot
fig, ax = plt.subplots(figsize=(10, 10))
sm.graphics.influence_plot(results, criterion='cooks', ax=ax)
plt.show()

# Table: Cook's D, studentised residual, leverage
influence = results.get_influence()
inf_df = (influence.summary_frame()[['cooks_d', 'student_resid', 'hat_diag']]
          .rename(columns={'hat_diag': 'leverage'})
          .sort_values('cooks_d', ascending=False))
print(inf_df.head(10))

# Manual access
leverage = influence.hat_matrix_diag          # h_ii ∈ (0,1)
cooks_d  = influence.cooks_distance[0]        # [0] = values, [1] = p-values
```

### 3.7 Transform y (if residuals non-normal)

```python
y_log   = np.log(y_train + 1)    # log-transform
y_sqrt  = np.sqrt(y_train)       # square root
y_cbrt  = np.cbrt(y_train)       # cube root (handles negatives)
# Re-fit the model with the transformed y
```

### 3.8 Quick Evaluation on Test Set

```python
from sklearn.metrics import r2_score, mean_squared_error

y_pred = results.predict(sm.add_constant(X_test))
r2     = r2_score(y_test, y_pred)
mse    = mean_squared_error(y_test, y_pred)
n, p   = X_test.shape
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print(f'R²={r2:.4f}  adj-R²={adj_r2:.4f}  MSE={mse:.4f}')
```

---

## Quick Decision Reference

| Goal | Code |
|------|------|
| Choose # of PCs | `np.cumsum(pca.explained_variance_ratio_)` ≥ 0.80 |
| Best linkage | Max cophenetic correlation |
| Best k clusters | Max silhouette or elbow of WSS |
| Collinearity | VIF > 5 → remove/combine variable |
| Autocorrelation | DW ≈ 2 → OK |
| Homoscedasticity | Breusch-Pagan p > 0.05 → OK |
| Normality | Shapiro-Wilk p > 0.05 → OK |
| Influential point | Cook's D > 1 (rule of thumb) |

