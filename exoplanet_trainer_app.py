
import io
import json
import pickle
import time
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay, PrecisionRecallDisplay
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance

# Try optional XGBoost
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

st.set_page_config(page_title="Exoplanet Trainer", page_icon="🪐", layout="wide")
st.title("🪐 Exoplanet Trainer — CSV → Model → Predictions")

st.write(
    "Upload a CSV of exoplanet **features** + a **target label** (binary or multi‑class). "
    "We’ll split, train, show metrics & importances, then let you **export** a ready‑to‑use model."
)

# ---------------- Sidebar controls ----------------
st.sidebar.header("Training Settings")

model_name = st.sidebar.selectbox(
    "Model",
    (["XGBoost (preferred)"] if HAS_XGB else []) + ["RandomForest", "LogisticRegression"],
    index=0 if HAS_XGB else 0,
)

test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random seed", value=42, step=1)
scale_numeric = st.sidebar.checkbox("Scale numeric features", value=True)
balance_classes = st.sidebar.checkbox("Balance classes (class_weight='balanced')", value=True)

st.sidebar.caption("Tip: For the hackathon, keep it simple and fast. XGBoost/RandomForest are robust defaults.")

# ---------------- File upload ----------------
st.subheader("1) Upload training data (CSV)")
file = st.file_uploader("CSV with a target column", type=["csv"])

if file is not None:
    df = pd.read_csv(file)
    st.write("Shape:", df.shape)
    st.dataframe(df.head(), use_container_width=True)
    # Choose target column
    target_col = st.selectbox("Select the target (label) column", df.columns, index=len(df.columns)-1)
    # Identify feature columns
    feature_cols = [c for c in df.columns if c != target_col]
    st.write("Detected feature columns:", feature_cols)

    # Identify numeric & categorical
    numeric_cols = [c for c in feature_cols if np.issubdtype(df[c].dtype, np.number)]
    cat_cols = [c for c in feature_cols if c not in numeric_cols]

    # Filter out high-cardinality categoricals to keep training light
    max_card = 50
    low_card_cats = [c for c in cat_cols if df[c].nunique(dropna=True) <= max_card]
    dropped_cats = [c for c in cat_cols if c not in low_card_cats]

    if dropped_cats:
        st.info(f"Dropping high-cardinality categorical columns (>{max_card} unique): {dropped_cats}")

    # Label encoding
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[target_col].astype(str))

    # Preprocess
    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler() if scale_numeric else "passthrough", numeric_cols))
    if low_card_cats:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), low_card_cats))

    pre = ColumnTransformer(transformers, remainder="drop")

    # Choose model
    if model_name.startswith("XGBoost") and HAS_XGB:
        clf = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
            objective="multi:softprob" if len(label_encoder.classes_)>2 else "binary:logistic",
            eval_metric="mlogloss" if len(label_encoder.classes_)>2 else "logloss",
            random_state=random_state,
        )
    elif model_name == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=400, max_depth=None, n_jobs=-1, random_state=random_state,
            class_weight="balanced" if balance_classes else None,
        )
    else:
        clf = LogisticRegression(max_iter=2000, n_jobs=-1, class_weight="balanced" if balance_classes else None)

    pipe = Pipeline([("pre", pre), ("clf", clf)])

    # Split & train
    X = df[feature_cols]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    with st.spinner("Training model..."):
        pipe.fit(X_train, y_train)
    st.success("Training complete")

    # Metrics
    st.subheader("2) Evaluation")
    y_pred = pipe.predict(X_test)
    try:
        y_proba = pipe.predict_proba(X_test)
    except Exception:
        y_proba = None

    report = classification_report(y_test, y_pred, target_names=list(label_encoder.classes_), output_dict=True, zero_division=0)
    st.write("**Classification report**")
    st.json(report)

    cm = confusion_matrix(y_test, y_pred)
    st.write("**Confusion matrix**")
    st.write(pd.DataFrame(cm, index=[f"true_{c}" for c in label_encoder.classes_], columns=[f"pred_{c}" for c in label_encoder.classes_]))

    # ROC/PR curves (if probs available)
    if y_proba is not None and y_proba.ndim == 2:
        st.write("**Curves**")
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")
        col1, col2 = st.columns(2)
        with col1:
            fig1, ax1 = plt.subplots(figsize=(4,3))
            if y_proba.shape[1] == 2:
                RocCurveDisplay.from_predictions(y_test, y_proba[:,1], name="ROC", ax=ax1)
            else:
                # macro-average ROC (one-vs-rest)
                from sklearn.preprocessing import label_binarize
                y_test_bin = label_binarize(y_test, classes=np.arange(y_proba.shape[1]))
                for k in range(y_proba.shape[1]):
                    RocCurveDisplay.from_predictions(y_test_bin[:,k], y_proba[:,k], name=f"Class {k}", ax=ax1)
            st.pyplot(fig1, clear_figure=True)
        with col2:
            fig2, ax2 = plt.subplots(figsize=(4,3))
            if y_proba.shape[1] == 2:
                PrecisionRecallDisplay.from_predictions(y_test, y_proba[:,1], name="PR", ax=ax2)
            else:
                from sklearn.preprocessing import label_binarize
                y_test_bin = label_binarize(y_test, classes=np.arange(y_proba.shape[1]))
                for k in range(y_proba.shape[1]):
                    PrecisionRecallDisplay.from_predictions(y_test_bin[:,k], y_proba[:,k], name=f"Class {k}", ax=ax2)
            st.pyplot(fig2, clear_figure=True)

    # Feature importances
    st.subheader("3) Explainability")
    importances = None
    try:
        if hasattr(clf, "feature_importances_"):
            # Need to get transformed feature names
            def get_feature_names(ct):
                names = []
                for name, trans, cols in ct.transformers_:
                    if name == "remainder" and trans == "drop":
                        continue
                    if hasattr(trans, "get_feature_names_out"):
                        try:
                            names += list(trans.get_feature_names_out(cols))
                        except Exception:
                            names += list(cols)
                    else:
                        names += list(cols)
                return names
            feature_names = get_feature_names(pipe.named_steps["pre"])
            # After fit, clf.feature_importances_ is aligned with transformed X
            importances = pd.DataFrame({
                "feature": feature_names,
                "importance": pipe.named_steps["clf"].feature_importances_
            }).sort_values("importance", ascending=False).head(25)
    except Exception:
        importances = None

    if importances is not None:
        st.write("**Top features (model-based)**")
        st.dataframe(importances, use_container_width=True)
    else:
        with st.spinner("Running permutation importance (may be slow)..."):
            r = permutation_importance(pipe, X_test, y_test, n_repeats=5, random_state=random_state, n_jobs=-1)
            # We don't have transformed names here; fall back to original numeric col names
            names = []
            # Try to expand OneHot names if possible
            try:
                names = pipe.named_steps["pre"].get_feature_names_out()
            except Exception:
                names = [f"f{i}" for i in range(r.importances_mean.shape[0])]
            importances = pd.DataFrame({"feature": names, "importance": r.importances_mean}).sort_values("importance", ascending=False).head(25)
            st.dataframe(importances, use_container_width=True)

    # Export artifacts
    st.subheader("4) Export")
    meta = {
        "model": model_name,
        "classes": list(label_encoder.classes_),
        "target_col": target_col,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols_low_card": low_card_cats,
        "dropped_categoricals": dropped_cats,
        "test_size": test_size,
        "random_state": random_state,
        "scale_numeric": scale_numeric,
        "balance_classes": balance_classes,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # Bundle: model.pkl + label_encoder.pkl + meta.json
    model_bytes = io.BytesIO()
    pickle.dump(pipe, model_bytes)
    model_bytes.seek(0)

    label_bytes = io.BytesIO()
    pickle.dump(label_encoder, label_bytes)
    label_bytes.seek(0)

    st.download_button("Download model.pkl", data=model_bytes, file_name="model.pkl")
    st.download_button("Download label_encoder.pkl", data=label_bytes, file_name="label_encoder.pkl")
    st.download_button("Download meta.json", data=json.dumps(meta, indent=2), file_name="meta.json", mime="application/json")

    # Inference section
    st.subheader("5) Try inference on new data")
    st.caption("Upload CSV with **the same feature columns** (no target). We'll return predictions with probabilities.")
    unlabeled = st.file_uploader("Upload new samples CSV", type=["csv"], key="unlabeled")
    if unlabeled is not None:
        new_df = pd.read_csv(unlabeled)
        # Keep only known feature columns
        missing = [c for c in feature_cols if c not in new_df.columns]
        if missing:
            st.error(f"Missing columns in uploaded file: {missing}")
        else:
            probs = None
            try:
                probs = pipe.predict_proba(new_df[feature_cols])
            except Exception:
                pass
            preds = pipe.predict(new_df[feature_cols])
            out = new_df.copy()
            out["prediction"] = [label_encoder.classes_[p] for p in preds]
            if probs is not None:
                # add top class and prob
                top_prob = probs.max(axis=1)
                out["confidence"] = top_prob
                # optional: class-wise probabilities
                for i, cls in enumerate(label_encoder.classes_):
                    out[f"proba_{cls}"] = probs[:, i]
            st.write(out.head())
            st.download_button("Download predictions.csv", data=out.to_csv(index=False).encode("utf-8"), file_name="predictions.csv", mime="text/csv")

else:
    st.info("Upload a CSV to begin. For a quick test, try the sample template on the project README.")
