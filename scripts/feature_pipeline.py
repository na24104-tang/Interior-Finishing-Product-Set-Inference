"""Train-only log, conservative outer-fence winsorization, scale, KNN."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer


class GeometryPreprocessor:
    def __init__(self, log=True):
        self.log = log

    def fit(self, frame):
        self.columns = list(frame.columns)
        x = frame.astype(float).replace([np.inf, -np.inf], np.nan).copy()
        if x.isna().all().any():
            raise ValueError('An entirely missing training feature requires explicit resolution.')
        self.rules = []
        for c in self.columns:
            v = x[c]
            skew = float(v.skew())
            # Floor is discrete; signed project coordinates are not arbitrarily shifted.
            use_log = self.log and c not in ['Storey','Global X','Global Y','Global Z'] and v.min() >= 0 and skew > 1.0
            z = np.log1p(v) if use_log else v.copy()
            q1, q3 = z.quantile([.25, .75])
            iqr = q3 - q1
            lower, upper = float(q1 - 3 * iqr), float(q3 + 3 * iqr)
            flags = (z < lower) | (z > upper)
            count = int(flags.sum())
            # A broad tail is not treated as a handful of extreme observations.
            clip = c != 'Storey' and iqr > 0 and 0 < count / len(x) <= .005
            out = z.clip(lower, upper) if clip else z
            self.rules.append(dict(feature=c, train_skew=skew, log1p=bool(use_log),
                                   after_log_skew=float(z.skew()), clip=bool(clip),
                                   lower=lower, upper=upper, outer_count=count,
                                   training_clipped=count if clip else 0,
                                   transformed_skew=float(out.skew())))
            x[c] = out
        self.scaler = StandardScaler().fit(x)
        self.imputer = KNNImputer(n_neighbors=5).fit(self.scaler.transform(x))
        self.n_fit_rows = len(x)
        return self

    def transformed_frame(self, frame):
        x = frame[self.columns].astype(float).replace([np.inf, -np.inf], np.nan).copy()
        for r in self.rules:
            c = r['feature']
            if r['log1p']:
                # No silent clipping of invalid negative geometry.
                if (x[c].dropna() < 0).any():
                    raise ValueError('Negative geometry in log-transformed field: ' + c)
                x[c] = np.log1p(x[c])
            if r['clip']:
                x[c] = x[c].clip(r['lower'], r['upper'])
        return x

    def transform(self, frame):
        return self.imputer.transform(self.scaler.transform(self.transformed_frame(frame)))

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)

    def changed_cells(self, frame):
        rows = []
        for r in self.rules:
            if not r['clip']:
                continue
            c = r['feature']
            v = frame[c].astype(float)
            z = np.log1p(v) if r['log1p'] else v
            for idx in frame.index[(z < r['lower']) | (z > r['upper'])]:
                clipped = float(np.clip(z.loc[idx], r['lower'], r['upper']))
                rows.append(dict(source_row_id=int(idx), feature=c, original=float(v.loc[idx]),
                                 processed_original_units=float(np.expm1(clipped) if r['log1p'] else clipped),
                                 treatment='outer_fence_winsorization_not_verified_data_error'))
        return rows
