"""Model builders: logistic-regression baseline, XGBoost, and DistilBERT.

Class imbalance is handled without SMOTE for the sparse text models: on
high-dimensional TF-IDF, synthetic interpolation between documents produces
points that correspond to no real sentence. ``class_weight`` /
``scale_pos_weight`` reweight the loss instead, which is both cheaper and
better behaved. SMOTE is exposed in :func:`resample_smote` for the dense
embedding features, where interpolation is meaningful.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def build_logreg(cfg):
    lc = cfg["models"]["logistic_regression"]
    return LogisticRegression(
        C=float(lc["C"]),
        max_iter=int(lc["max_iter"]),
        class_weight=lc["class_weight"],
        solver="liblinear",
        random_state=int(cfg["project"]["random_seed"]),
    )


def build_xgboost(cfg, y_train):
    from xgboost import XGBClassifier

    xc = cfg["models"]["xgboost"]
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    return XGBClassifier(
        n_estimators=int(xc["n_estimators"]),
        max_depth=int(xc["max_depth"]),
        learning_rate=float(xc["learning_rate"]),
        subsample=float(xc["subsample"]),
        colsample_bytree=float(xc["colsample_bytree"]),
        scale_pos_weight=(neg / pos) if pos else 1.0,
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=-1,
        random_state=int(cfg["project"]["random_seed"]),
    )


def resample_smote(x, y, seed: int = 42):
    """SMOTE oversampling - only meaningful on dense feature spaces."""
    from imblearn.over_sampling import SMOTE

    return SMOTE(random_state=seed).fit_resample(x, y)


def fit_predict(model, x_train, y_train, x_val, x_test):
    """Fit once and return calibrated-ish probabilities for val and test."""
    model.fit(x_train, y_train)
    return model, model.predict_proba(x_val)[:, 1], model.predict_proba(x_test)[:, 1]


def cross_val_probs(model, x, y, cfg):
    """Stratified k-fold out-of-fold probabilities for CV-based reporting."""
    folds = int(cfg["evaluate"]["cv_folds"])
    skf = StratifiedKFold(
        n_splits=folds, shuffle=True, random_state=int(cfg["project"]["random_seed"])
    )
    return cross_val_predict(model, x, y, cv=skf, method="predict_proba", n_jobs=1)[:, 1]


# --------------------------------------------------------------------------- #
# DistilBERT fine-tuning
# --------------------------------------------------------------------------- #
def finetune_distilbert(splits: dict, cfg, log=print):
    """Fine-tune DistilBERT end-to-end on raw text.

    A plain PyTorch loop is used rather than ``Trainer`` so the behaviour is
    explicit and stable across transformers versions. Class imbalance is
    handled with a weighted cross-entropy loss.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dc = cfg["models"]["distilbert"]
    seed = int(cfg["project"]["random_seed"])
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"    device={device}")

    tokeniser = AutoTokenizer.from_pretrained(dc["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        dc["model_name"], num_labels=2
    ).to(device)

    def make_loader(split, shuffle: bool):
        enc = tokeniser(
            [str(t) for t in split["raw_text"]],
            padding="max_length",
            truncation=True,
            max_length=int(dc["max_length"]),
            return_tensors="pt",
        )
        labels = torch.tensor(split["churn_risk"].to_numpy(), dtype=torch.long)
        ds = TensorDataset(enc["input_ids"], enc["attention_mask"], labels)
        return DataLoader(ds, batch_size=int(dc["batch_size"]), shuffle=shuffle)

    train_loader = make_loader(splits["train"], True)
    val_loader = make_loader(splits["val"], False)
    test_loader = make_loader(splits["test"], False)

    y_train = splits["train"]["churn_risk"].to_numpy()
    counts = np.bincount(y_train, minlength=2).astype(float)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)),
                           dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    epochs = int(dc["epochs"])
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=float(dc["lr"]), weight_decay=float(dc["weight_decay"])
    )
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser,
        max_lr=float(dc["lr"]),
        total_steps=total_steps,
        pct_start=float(dc["warmup_ratio"]),
        anneal_strategy="linear",
    )

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for ids, mask, labels in train_loader:
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            optimiser.zero_grad()
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            scheduler.step()
            running += loss.item()
        log(f"    epoch {epoch + 1}/{epochs}  train_loss={running / len(train_loader):.4f}")

    @torch.no_grad()
    def predict(loader) -> np.ndarray:
        model.eval()
        probs: list[np.ndarray] = []
        for ids, mask, _ in loader:
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(probs)

    return model, tokeniser, predict(val_loader), predict(test_loader)
