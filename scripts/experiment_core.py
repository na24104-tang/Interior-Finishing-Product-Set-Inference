from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import json
import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder
from sklearn.model_selection import KFold, train_test_split
from feature_pipeline import GeometryPreprocessor
from src.preprocessing import normalize_none, parse_numeric_series, split_labels

warnings.filterwarnings("ignore", message="X does not have valid feature names")

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TASKS = ("Ceiling", "Floor", "SkirtingBoard", "WallCovering")
SEM = ("SL", *(f"Ss_{task}" for task in TASKS))
EARLY = ["SL_L1", "SL_L2"]
GROUPS = ("G1", "G2", "G3", "G4")
GEOMETRY = ["Area max", "Area total", "Volume", "Bounding Box Length",
            "Bounding Box Width", "Bounding Box Height"]
XYZ = ["Global X", "Global Y", "Global Z"]
FEATURES = ("All", "noXYZ", "Shape", "Relative", "Shape+Storey")
FAMILIES = ("RF", "ExtraTrees", "CatBoost", "LightGBM")
CRITERIA = {"Accuracy": ("accuracy", "macro_f1"), "Macro-F1": ("macro_f1", "accuracy")}
UNKNOWN = "<UNKNOWN>"


def save_csv(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def save_json(data, path):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def absent(task):
    return f"No_Pr_{task}"


def read_data(path):
    d = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    if d.empty:
        raise ValueError("The public sl-pr file contains column headers only. Supply an authorized local dataset before running the experiment.")
    for col in SEM:
        d[col] = d[col].map(normalize_none).replace("", UNKNOWN)
    hierarchy = d.SL.str.extract(r"^SL_(\d{2})_(\d{2})_(\d{2})$")
    if hierarchy.isna().any(axis=1).ne(d.SL.eq(UNKNOWN)).any():
        raise ValueError("Unexpected SL hierarchy; inspect codes before training")
    d[EARLY[0]] = ("SL_" + hierarchy[0]).fillna(UNKNOWN)
    d[EARLY[1]] = ("SL_" + hierarchy[0] + "_" + hierarchy[1]).fillna(UNKNOWN)
    refs, statuses = {}, {}
    for task in TASKS:
        cols = [c for c in d if c == f"Pr_{task}" or c.startswith(f"Pr_{task}") and c[-1].isdigit()]
        if not cols:
            raise ValueError(f"No source columns for {task}")
        values, status = [], []
        no = absent(task)
        for row in d[[*cols, f"Ss_{task}"]].itertuples(index=False, name=None):
            tokens = {token.replace("No Pr_", "No_Pr_") for cell in row[:-1]
                      for token in split_labels(cell)}
            products = {token for token in tokens if token.startswith("Pr_")}
            if tokens - products - {no} or (products and no in tokens):
                raise ValueError(f"Unrecognized or contradictory Pr tokens for {task}: {tokens}")
            if task == "SkirtingBoard" and len(products) > 1:
                raise ValueError(f"Multiple values in single-label task: {products}")
            if products:
                values.append(tuple(sorted(products)))
                status.append("recorded_products")
            elif no in tokens or row[-1] == f"No_Ss_{task}":
                values.append((no,))
                status.append("explicit_absence")
            else:
                values.append(())
                status.append("unknown_missing")
        refs[task] = pd.Series(values, index=d.index)
        statuses[task] = pd.Series(status, index=d.index)
    return d, refs, statuses


def split_data(d):
    assignment = pd.DataFrame({"sample_id": d.index, "Project": d.Project,
                               "dataset": "J", "fold": -1})
    for project, part in d.groupby("Project", sort=True):
        if project == "J":
            continue
        train, internal = train_test_split(part.index.to_numpy(), test_size=.2, random_state=SEED)
        assignment.loc[internal, "dataset"] = "Internal Test"
        assignment.loc[train, "dataset"] = "Train"
        for fold, (_, val) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(train)):
            assignment.loc[train[val], "fold"] = fold
    assert assignment.loc[assignment.dataset.eq("J"), "Project"].eq("J").all()
    assert assignment.loc[assignment.dataset.eq("Train"), "fold"].ge(0).all()
    return assignment


def feature_frames(d):
    x = d[GEOMETRY + XYZ].apply(parse_numeric_series)
    storey = parse_numeric_series(d.Storey)
    roof = d.Storey.str.casefold().eq("roof")
    storey_type = pd.Series(np.where(roof, "Roof", np.where(storey.isna(), UNKNOWN, "Floor")),
                            index=d.index, name="StoreyType")
    x["Storey"] = storey
    shape = x[["Area max", "Area total", "Volume", "Bounding Box Height"]].copy()
    plan = x[["Bounding Box Length", "Bounding Box Width"]]
    short, long = plan.min(axis=1, skipna=False), plan.max(axis=1, skipna=False)
    h = x["Bounding Box Height"]
    shape["Plan Short"], shape["Plan Long"] = short, long
    shape["Plan Aspect"] = long / short.replace(0, np.nan)
    shape["Height to Short"] = h / short.replace(0, np.nan)
    shape["Total to Max Area"] = x["Area total"] / x["Area max"].replace(0, np.nan)
    shape["Volume per Max Area"] = x.Volume / x["Area max"].replace(0, np.nan)
    shape["Volume to BBox"] = x.Volume / (short * long * h / 1e9).replace(0, np.nan)
    return {"All": x, "noXYZ": x.drop(columns=XYZ), "Shape": shape,
            "Shape+Storey": shape.assign(Storey=storey),
            "Relative": shape.assign(Storey=storey)}, d[EARLY].assign(StoreyType=storey_type)


class Preprocessor:
    def __init__(self, feature, transform, early):
        self.feature, self.transform_kind, self.early = feature, transform, early

    def numeric(self, frame):
        x = frame.copy()
        if self.feature == "Relative":
            # One training-only coordinate reference for all spaces, including J.
            for col in XYZ:
                x[f"Relative {col[-1]}"] = (x.pop(col) - self.origin[col]) / self.extent[col]
        return x

    def categories(self, early, semantics):
        cols = EARLY.copy() if self.early else []
        if self.feature != "Shape":
            cols.append("StoreyType")
        parts = [early[cols]]
        if semantics is not None:
            parts.append(semantics.add_prefix("Pred_"))
        return pd.concat(parts, axis=1)

    def fit(self, frame, early, semantics=None):
        if self.feature == "Relative":
            self.origin = frame[XYZ].median()
            spread = frame[XYZ].quantile(.75) - frame[XYZ].quantile(.25)
            self.extent = spread.replace(0, 1)
        self.geo = GeometryPreprocessor(log=self.transform_kind == "Log").fit(self.numeric(frame))
        cats = self.categories(early, semantics)
        self.onehot = (OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
                       .fit(cats) if cats.shape[1] else None)
        return self

    def transform(self, frame, early, semantics=None):
        x = self.geo.transform(self.numeric(frame)).astype(np.float32)
        if self.onehot is not None:
            x = np.hstack((x, self.onehot.transform(self.categories(early, semantics))))
        return x


def raw_frame(frames, feature):
    return (frames["Relative"].join(frames["All"][XYZ]) if feature == "Relative"
            else frames[feature])


@dataclass(frozen=True)
class Candidate:
    family: str
    variant: str
    feature: str
    transform: str
    weight: str
    method: str = "Single"

    @property
    def id(self):
        return "__".join((self.family, self.variant, self.feature,
                          self.transform, self.weight, self.method))

    def params(self):
        a = self.variant == "A"
        if self.variant == "Fixed":
            return dict(n_estimators=160, max_features="sqrt", random_state=SEED, n_jobs=1)
        if self.family in ("RF", "ExtraTrees"):
            return dict(n_estimators=48 if a else 80, max_depth=None if a else
                        (12 if self.family == "RF" else 16), min_samples_leaf=1 if a else 3,
                        max_features="sqrt" if a else .7, random_state=SEED, n_jobs=1)
        if self.family == "CatBoost":
            return dict(iterations=55 if a else 85, depth=4 if a else 5, learning_rate=.12 if a else .09,
                        l2_leaf_reg=5 if a else 10, random_seed=SEED, thread_count=1,
                        verbose=False, allow_writing_files=False)
        return dict(n_estimators=60 if a else 95, num_leaves=15 if a else 31,
                    learning_rate=.1 if a else .07, min_child_samples=20 if a else 10,
                    reg_lambda=2 if a else 5, random_state=SEED, n_jobs=1, verbosity=-1)

    def estimator(self, classes, multilabel=False):
        p = self.params()
        if self.variant == "Fixed":
            p["class_weight"] = "balanced_subsample"
        if self.family == "RF":
            return RandomForestClassifier(**p)
        if self.family == "ExtraTrees":
            return ExtraTreesClassifier(**p)
        if self.family == "CatBoost":
            from catboost import CatBoostClassifier
            loss = "MultiLogloss" if multilabel else "MultiClass" if classes > 2 else "Logloss"
            return CatBoostClassifier(**p, loss_function=loss)
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**p)


def semantic_candidates():
    result = []
    # Balanced fractional grid. The four core runs per family cross parameter
    # and transform; geometry and weight rotate, followed by paired weight probes.
    for i, family in enumerate(FAMILIES):
        for j, (variant, transform) in enumerate((("A", "Raw"), ("A", "Log"),
                                                 ("B", "Raw"), ("B", "Log"))):
            feature = FEATURES[(i + j) % len(FEATURES)]
            weight = ("None", "SqrtBalanced", "Balanced")[(i + j) % 3]
            result.append(Candidate(family, variant, feature, transform, weight))
        anchor = result[-3]
        for weight in ("None", "SqrtBalanced", "Balanced"):
            if weight != anchor.weight:
                result.append(Candidate(family, anchor.variant, anchor.feature, anchor.transform, weight))
    return result


def product_candidates(task):
    for family in FAMILIES:
        for variant in ("A", "B"):
            for feature in ("All", "noXYZ", "Shape"):
                method = ("Single" if task == "SkirtingBoard" else
                          "Native" if family in ("ExtraTrees", "CatBoost") else "BR")
                weight = "SqrtBalanced" if variant == "A" and method != "Native" else "None"
                yield Candidate(family, variant, feature, "Log", weight, method)


def sample_weights(values, weight):
    if weight in ("None", "BalancedSubsample"):
        return None
    _, codes, count = np.unique(values, return_inverse=True, return_counts=True)
    exponent = .5 if weight == "SqrtBalanced" else 1
    w = (len(values) / (len(count) * count[codes])) ** exponent
    return w / w.mean()


class SingleModel:
    def fit(self, x, y, config):
        self.classes, code = np.unique(np.asarray(y, dtype=str), return_inverse=True)
        self.model = None
        if len(self.classes) > 1:
            self.model = config.estimator(len(self.classes)).fit(
                x, code, sample_weight=sample_weights(code, config.weight))
        return self

    def proba(self, x):
        return self.model.predict_proba(x) if self.model is not None else np.ones((len(x), 1))

    def predict(self, x):
        return self.classes[self.proba(x).argmax(axis=1)]


class ProductModel:
    def fit(self, x, refs, config):
        self.method = config.method
        if self.method == "Single":
            self.single = SingleModel().fit(x, [r[0] for r in refs], config)
            self.classes = list(self.single.classes)
            return self
        mlb = MultiLabelBinarizer()
        y = mlb.fit_transform(refs)
        self.classes = list(mlb.classes_)
        self.constants = y[0].astype(float)
        self.varying = np.flatnonzero(np.ptp(y, axis=0))
        self.models = []
        if self.method == "BR":
            self.models = [SingleModel().fit(x, y[:, i], config) for i in self.varying]
        elif len(self.varying):
            z = y[:, self.varying]
            self.native = config.estimator(2, multilabel=z.shape[1] > 1).fit(
                x, z if z.shape[1] > 1 else z.ravel())
        return self

    def proba(self, x):
        if self.method == "Single":
            return self.single.proba(x)
        out = np.tile(self.constants, (len(x), 1))
        if not len(self.varying):
            return out
        if self.method == "BR":
            for i, model in zip(self.varying, self.models):
                out[:, i] = model.proba(x)[:, 1]
        else:
            p = self.native.predict_proba(x)
            if isinstance(p, list):
                p = np.column_stack([col[:, 1] for col in p])
            elif len(self.varying) == 1:
                p = p[:, 1:2]
            out[:, self.varying] = p
        return out


def decode(prob, classes, task, threshold):
    if task == "SkirtingBoard":
        return [(classes[i],) for i in prob.argmax(axis=1)]
    no = absent(task)
    no_idx = classes.index(no) if no in classes else None
    products = [(i, c) for i, c in enumerate(classes) if c != no]
    predictions = []
    for row in prob:
        best_product = max((row[i] for i, _ in products), default=-1)
        if no_idx is not None and row[no_idx] >= threshold and row[no_idx] >= best_product:
            predictions.append((no,))
        else:
            selected = tuple(c for i, c in products if row[i] >= threshold)
            predictions.append(selected or (classes[int(row.argmax())],))
    return predictions


def class_counts(y, p, domain):
    tr, pr, tp = Counter(y), Counter(p), Counter(a for a, b in zip(y, p) if a == b)
    return np.array([[tp[c], pr[c] - tp[c], tr[c] - tp[c]] for c in domain])


def set_counts(y, p, domain):
    tr, pr, tp = Counter(), Counter(), Counter()
    for a, b in zip(y, p):
        tr.update(a)
        pr.update(b)
        tp.update(set(a) & set(b))
    return np.array([[tp[c], pr[c] - tp[c], tr[c] - tp[c]] for c in domain])


def rates(counts, n):
    tp, fp, fn = counts.T
    precision = np.divide(tp, np.maximum(tp + fp, 1))
    recall = np.divide(tp, np.maximum(tp + fn, 1))
    f1 = np.divide(2 * tp, np.maximum(2 * tp + fp + fn, 1))
    support = tp + fn
    details = dict(precision=precision, recall=recall, f1=f1, support=support, tp=tp, fp=fp, fn=fn,
                   accuracy=(n - fp - fn) / max(n, 1))
    metrics = dict(n=n, macro_precision=precision.mean(), macro_recall=recall.mean(),
                   macro_f1=f1.mean(), weighted_f1=(f1 * support).sum() / max(support.sum(), 1),
                   micro_f1=2 * tp.sum() / max((2 * tp + fp + fn).sum(), 1))
    return metrics, details


def semantic_metrics(y, p, domain):
    m, detail = rates(class_counts(y, p, domain), len(y))
    m["accuracy"] = np.mean(np.asarray(y) == np.asarray(p))
    return m, detail


def product_metrics(y, p, domain):
    m, detail = rates(set_counts(y, p, domain), len(y))
    common = np.fromiter((len(set(a) & set(b)) for a, b in zip(y, p)), dtype=int)
    total = np.fromiter((len(a) + len(b) for a, b in zip(y, p)), dtype=int)
    m.update(exact_match=np.mean([a == b for a, b in zip(y, p)]),
             jaccard=np.mean(np.divide(common, total - common, out=np.ones(len(y)), where=total != 0)),
             samples_f1=np.mean(np.divide(2 * common, total, out=np.ones(len(y)), where=total != 0)))
    return m, detail


def subsets(folds, sizes):
    return [subset for size in sizes for subset in combinations(folds, size)]
