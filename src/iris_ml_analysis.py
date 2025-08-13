# %%
# Librairies
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import numpy as np
from joblib import dump

# %%
# Chargement des données
iris = load_iris()
iris

# %%
# Features et Target
X = iris.data
y = iris.target
print(X)
print(y)

# %%
# Train/Test Split
seed = 13
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size = 0.2,
    random_state = seed
)

print(X_train.shape)
print(y_train.shape)
print(X_test.shape)
print(y_test.shape)

# %%
# Formation du modèle
logreg = LogisticRegression(
    multi_class="auto",
    max_iter=500
)
logreg.fit(X_train, y_train)

# %%
logreg.score(X_train, y_train)

# %%
# Prédictions
y_pred = logreg.predict(X_test)
y_pred

# %%
from sklearn.metrics import accuracy_score
accuracy_score(
    y_test, y_pred
)

# %%
# Sauvegarde du modèle
dump(logreg, '../models/logreg.joblib')
