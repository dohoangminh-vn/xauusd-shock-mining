"""Level 2 — interpretable models. Owner: TV4 — Hoàng Tuấn Anh (24022249)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from src.config import RANDOM_SEED


def build_decision_tree(params: Dict[str, Any], class_weight: Optional[str] = None, seed: int = RANDOM_SEED) -> Any:
    """``SimpleImputer(median) -> DecisionTreeClassifier(**params, class_weight, random_state=seed)``.

    Keep ``max_depth <= 5`` so the IF-THEN rules stay readable in the report.
    """
    return Pipeline([("imputer",SimpleImputer(strategy="median")),("model",DecisionTreeClassifier(**params,class_weight=class_weight,random_state=seed))])


def build_logistic_regression(params: Dict[str, Any], class_weight: Optional[str] = None, seed: int = RANDOM_SEED) -> Any:
    """``SimpleImputer(median) -> StandardScaler -> LogisticRegression(max_iter=2000, ...)``.

    Standardised coefficients (sign + magnitude) go into the report.
    """
    return Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("model",LogisticRegression(**params,class_weight=class_weight,max_iter=2000,random_state=seed))])


def extract_tree_rules(fitted_tree_pipeline: Any, feature_names: List[str], min_precision: float = 0.0) -> pd.DataFrame:
    """One row per leaf predicting shock: ``rule`` ("range_atr > 1.8 AND volume_ratio > 2.1"),
    ``n_samples, positive_rate, lift`` (= positive_rate / base_rate). Sorted by lift.
    Use ``tree_.feature``, ``tree_.threshold``, ``tree_.value`` (or ``sklearn.tree.export_text``).
    """
    from sklearn.tree import _tree
    tree=fitted_tree_pipeline.named_steps["model"].tree_; names=list(feature_names); base=tree.value[0][0,1]/tree.value[0].sum()
    rules=[]
    def walk(node,parts):
        left,right=tree.children_left[node],tree.children_right[node]
        if left==_tree.TREE_LEAF:
            counts=tree.value[node][0]; total=counts.sum(); rate=counts[1]/total if total else 0.
            if rate>0 and rate>=min_precision:
                rules.append({"rule":" AND ".join(parts) if parts else "ALL", "n_samples":int(tree.n_node_samples[node]),"positive_rate":float(rate),"lift":float(rate/base) if base else np.nan})
            return
        f=names[tree.feature[node]]; t=tree.threshold[node]
        walk(left,parts+[f"{f} <= {t:.4g}"]); walk(right,parts+[f"{f} > {t:.4g}"])
    import numpy as np
    walk(0,[])
    return pd.DataFrame(rules).sort_values("lift",ascending=False).reset_index(drop=True) if rules else pd.DataFrame(columns=["rule","n_samples","positive_rate","lift"])
