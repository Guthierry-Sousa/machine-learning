from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import accuracy_score

def cross_validation_score(model, X_tr, y_tr, n_splits = 3):

    scores = []

    skfolds = StratifiedKFold(n_splits=n_splits)

    for train_idx, test_idx in skfolds.split(X_tr, y_tr):

        model_clone = clone(model)

        X_tr_folds = X_tr[train_idx]
        X_val_folds = X_tr[test_idx]
        y_tr_folds = y_tr[train_idx]
        y_val_folds = y_tr[test_idx]

        model_clone.fit(X_tr_folds, y_tr_folds)
        y_pred = model_clone.predict(X_val_folds)

        scores.append(accuracy_score(y_val_folds, y_pred))

    return scores
        



    
