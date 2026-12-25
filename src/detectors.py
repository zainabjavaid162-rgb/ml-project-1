"""Part C: baseline shift detectors on the classifier's embeddings and softmax outputs.

All detectors compare a fixed *reference* sample (ID-test: patients the model never
saw) with a *target* batch, and return a p-value (small = shift detected).

  mmd      : kernel two-sample test (RBF, median bandwidth) on embeddings, permutation p-value
  ks_pca   : KS test on each of the top-k PCA components of the embeddings, Bonferroni
  c2st     : classifier two-sample test, logistic regression reference-vs-target,
             5-fold CV accuracy, one-sided binomial test against 0.5
  bbsd     : black-box shift detection, KS test on each softmax dimension, Bonferroni
  bbse     : black-box shift estimation: the confusion matrix gives the target class mix
             (solved over valid mixes); its test is a chi-square test on predicted-label counts
  mlls     : (estimate only) EM maximum-likelihood class mix on temperature-calibrated softmax

Rabanser et al. (Failing Loudly, 2019); Lipton et al. (BBSE, 2018).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

ALPHA = 0.05
DETECTORS = ["mmd", "ks_pca", "c2st", "bbsd", "bbse"]
DETECTOR_LABELS = {"mmd": "MMD (embeddings)", "ks_pca": "KS on PCA (embeddings)",
                   "c2st": "Classifier 2-sample test", "bbsd": "BBSD (softmax KS)",
                   "bbse": "BBSE (label counts)"}


def _sqdist(A, B):
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0)


def _mmd2_unbiased(K, n):
    m = K.shape[0] - n
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    return ((Kxx.sum() - np.trace(Kxx)) / (n * (n - 1))
            + (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1)) - 2 * Kxy.mean())


class BaselineDetectors:
    """Fit once on the reference sample, then call .test(target) for each batch."""

    def __init__(self, ref_emb, ref_prob, ref_labels=None, fit_emb=None, n_pca: int = 16,
                 n_perm: int = 200, seed: int = 42):
        """fit_emb: a separate in-distribution sample (Part B's ID-val) used to fit the
        standardisation, the PCA and the kernel bandwidth. Fitting them on the reference
        itself makes reference points look different from any new point (PCA overfits
        them), which inflates the false-positive rate."""
        from sklearn.decomposition import PCA
        self.ref_emb = np.asarray(ref_emb, np.float64)
        self.ref_prob = np.asarray(ref_prob, np.float64)
        self.n_perm, self.seed = n_perm, seed
        self.n_classes = self.ref_prob.shape[1]
        fit = self.ref_emb if fit_emb is None else np.asarray(fit_emb, np.float64)

        self.mu, self.sd = fit.mean(0), fit.std(0) + 1e-8
        zf = (fit - self.mu) / self.sd
        k = min(n_pca, zf.shape[0] - 1, zf.shape[1])
        self.pca = PCA(n_components=k, random_state=seed).fit(zf)
        d = _sqdist(zf, zf)
        self.bw = float(np.median(d[np.triu_indices_from(d, 1)]))   # RBF bandwidth (median heuristic)
        self.ref_z = self._z(self.ref_emb)
        self.ref_pc = self.pca.transform(self.ref_z)

        # BBSE: joint confusion matrix C[i, j] = P(pred = i, y = j) on the labelled reference
        self.ref_pred = self.ref_prob.argmax(1)
        self.ref_pred_counts = np.bincount(self.ref_pred, minlength=self.n_classes)
        if ref_labels is not None:
            y = np.asarray(ref_labels, int)
            K = self.n_classes
            self.C = np.zeros((K, K))
            np.add.at(self.C, (self.ref_pred, y), 1)
            self.C /= len(y)
            self.p_ref = np.bincount(y, minlength=K) / len(y)
            self.C_cond = self.C / np.maximum(self.p_ref, 1e-12)      # P(pred = i | y = j)
            self.cond_number = float(np.linalg.cond(self.C_cond))
            self.T = fit_temperature(self.ref_prob, y)                   # calibration for MLLS
        else:
            self.C = None

    # -- embedding tests ---------------------------------------------------
    def _z(self, emb):
        return (np.asarray(emb, np.float64) - self.mu) / self.sd

    def mmd(self, emb, rng):
        Z = np.vstack([self.ref_z, self._z(emb)])
        K = np.exp(-_sqdist(Z, Z) / max(self.bw, 1e-12))
        n = len(self.ref_z)
        stat = _mmd2_unbiased(K, n)
        null = np.empty(self.n_perm)
        for i in range(self.n_perm):
            pi = rng.permutation(len(Z))
            null[i] = _mmd2_unbiased(K[np.ix_(pi, pi)], n)
        return float((1 + (null >= stat).sum()) / (1 + self.n_perm)), float(stat)

    def ks_pca(self, emb):
        pc = self.pca.transform(self._z(emb))
        ps = [stats.ks_2samp(self.ref_pc[:, j], pc[:, j]).pvalue for j in range(pc.shape[1])]
        return float(min(1.0, min(ps) * len(ps))), float(np.argmin(ps))

    def c2st(self, emb, rng, folds: int = 5):
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        pc = self.pca.transform(self._z(emb))
        # balanced classes, no duplicated images (duplicates leak across CV folds)
        n = min(len(pc), len(self.ref_pc))
        pc = pc[rng.choice(len(pc), size=n, replace=False)]
        ref = self.ref_pc[rng.choice(len(self.ref_pc), size=n, replace=False)]
        X = np.vstack([ref, pc])
        y = np.r_[np.zeros(n), np.ones(n)]
        k = int(min(folds, n))
        if k < 2:
            return 1.0, 0.5
        pred = cross_val_predict(LogisticRegression(C=0.1, max_iter=500), X, y,
                                 cv=StratifiedKFold(k, shuffle=True, random_state=int(rng.integers(1e9))))
        correct = int((pred == y).sum())
        p = stats.binomtest(correct, len(y), 0.5, alternative="greater").pvalue
        return float(p), correct / len(y)

    # -- black-box tests on the classifier's outputs ---------------------------
    def bbsd(self, prob):
        prob = np.asarray(prob, np.float64)
        ps = [stats.ks_2samp(self.ref_prob[:, j], prob[:, j]).pvalue for j in range(self.n_classes)]
        return float(min(1.0, min(ps) * len(ps)))

    def bbse(self, prob):
        """Returns (p-value of the predicted-label chi-square test, estimated target class mix)."""
        pred = np.asarray(prob).argmax(1)
        cnt = np.bincount(pred, minlength=self.n_classes)
        table = np.vstack([self.ref_pred_counts, cnt])
        table = table[:, table.sum(0) > 0]
        p = 1.0 if table.shape[1] < 2 else float(stats.chi2_contingency(table, correction=False)[1])
        q_hat = None
        if self.C is not None:
            # P_t(pred = i) = sum_j P(pred = i | y = j) q_j   (Lipton et al. 2018).
            # Solved as least squares over valid class mixes (q >= 0, sum q = 1) instead of
            # inverting C and clipping: with a weak classifier C is badly conditioned and the
            # plain inverse puts all the mass on one class.
            q_hat = simplex_lstsq(self.C_cond, cnt / cnt.sum())
        return p, q_hat

    def mlls(self, prob, iters: int = 500, tol: float = 1e-8):
        """Maximum-likelihood label-shift estimate (EM; Saerens et al. 2002) on
        temperature-calibrated probabilities. Returns the estimated target class mix."""
        if self.C is None:
            return None
        P = calibrate(prob, self.T)
        q = self.p_ref.copy()
        for _ in range(iters):
            post = P * (q / np.maximum(self.p_ref, 1e-12))
            post /= post.sum(1, keepdims=True)
            q_new = post.mean(0)
            if np.abs(q_new - q).sum() < tol:
                q = q_new
                break
            q = q_new
        return q

    # -- all at once ------------------------------------------------------------
    def test(self, emb, prob, seed: int = 0) -> dict:
        rng = np.random.default_rng(seed)
        p_mmd, mmd_stat = self.mmd(emb, rng)
        p_ks, _ = self.ks_pca(emb)
        p_c2st, c2st_acc = self.c2st(emb, rng)
        p_bbsd = self.bbsd(prob)
        p_bbse, q_hat = self.bbse(prob)
        out = {"mmd": p_mmd, "ks_pca": p_ks, "c2st": p_c2st, "bbsd": p_bbsd, "bbse": p_bbse,
               "mmd_stat": mmd_stat, "c2st_acc": c2st_acc}
        if q_hat is not None:
            q_ml = self.mlls(prob)
            for k in range(self.n_classes):
                out[f"q_hat_{k}"] = float(q_hat[k])
                out[f"q_mlls_{k}"] = float(q_ml[k])
        return out


def simplex_lstsq(A, b, lam: float = 100.0):
    """argmin ||A q - b||^2 subject to q >= 0 and sum(q) = 1 (sum enforced by a heavy row)."""
    from scipy.optimize import nnls
    k = A.shape[1]
    q = nnls(np.vstack([A, lam * np.ones((1, k))]), np.r_[b, lam])[0]
    return q / q.sum() if q.sum() > 0 else np.full(k, 1.0 / k)


def calibrate(prob, T: float):
    """Temperature scaling applied to probabilities (via their logs)."""
    lg = np.log(np.clip(np.asarray(prob, np.float64), 1e-12, 1)) / T
    lg -= lg.max(1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(1, keepdims=True)


def fit_temperature(prob, y) -> float:
    """Temperature that minimises the negative log-likelihood on labelled data."""
    from scipy.optimize import minimize_scalar
    y = np.asarray(y, int)
    nll = lambda T: -np.log(calibrate(prob, T)[np.arange(len(y)), y] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def draw_batch(pool_size: int, n: int, rng) -> np.ndarray:
    """Indices of a target batch of nominal size n from a pool.

    n <= pool: sampled without replacement. n > pool: sampled with replacement and then
    de-duplicated, because repeated images would make every two-sample test reject even
    with no shift (duplicates exist only on the target side). The batch's effective size
    is then smaller than n, and is recorded.
    """
    if n <= pool_size:
        return rng.choice(pool_size, size=n, replace=False)
    return np.unique(rng.choice(pool_size, size=n, replace=True))
