"""Part D: shift identification for the LUMOS osteoporosis classifier.

    detect(reference, target, model, labelled_target=None) -> dict

Method: factor tests on P(X, Y) = P(Y|X) P(X), summarised by a meta-classifier.

1. Factor statistics, target batch vs reference sample
   P(X)      MMD on classifier embeddings (RBF, permutation p-value); six interpretable
             image statistics (brightness, contrast, sharpness, noise, corner intensity,
             content width): standardised mean difference + KS p-value each.
   P(Y)      MLLS (EM) estimate of the target class mix on temperature-calibrated softmax
             and its likelihood ratio (features); chi-square test on predicted-label counts
             (the calibrated test used for the decision); BBSD KS test on softmax.
   P(X)|P(Y) MMD after re-weighting the reference by the estimated class mix: if the
             embedding shift disappears, the class mix explains it (label shift); if it
             stays, P(X|Y) changed too (covariate / mixed).
   P(Y|X)    only with labelled target images: accuracy drop (binomial test against the
             reference accuracy), calibrated log-loss gap, signed error direction,
             confidence on wrong predictions, class mix of the labels.
2. Detection is decided by the factor tests themselves: their p-values are combined
   with Bonferroni, targeting nominal error control for valid p-values (no learned
   threshold that could overfit the simulated pools).
3. Type and severity: a small linear model (multinomial logistic regression for the type,
   ridge regression for severity 0-3) on a compact set of robust statistics, trained on
   many Part B batches. Two versions: with and without labelled target images. Low
   capacity on purpose: a flexible model memorised the few simulated pools (version 1).
4. The limit the brief points out: with no labelled target images a pure concept shift
   (and a spurious-correlation break) leaves P(X) unchanged and cannot be seen. The
   unlabelled model therefore only chooses among none / covariate / label / mixed, and
   its output says that concept or spurious shift cannot be ruled out.

No DXA-derived value is used anywhere: inputs are images, the classifier's outputs and
(optionally) the diagnostic labels of a few target images.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import stats

ALPHA = 0.05
TYPES = ["none", "covariate", "label", "concept", "spurious", "mixed"]
TYPES_UNLABELLED = ["none", "covariate", "label", "mixed"]
IMG_STATS = ["brightness", "contrast", "sharpness", "noise", "corner_max", "content_width"]
IMG_STAT_TEXT = {"brightness": "image brightness", "contrast": "image contrast",
                 "sharpness": "image sharpness (blur)", "noise": "high-frequency noise",
                 "corner_max": "bright corner region (marker)", "content_width": "content layout / width"}
CLASS_NAMES = ["Normal", "Osteopenia", "Osteoporosis"]

FEATURES_UNLAB = ["log_n", "mmd_stat", "mmd_logp", "mmd_ratio", "lr_logp", "bbse_logp", "bbsd_logp", "img_logp",
                  "mlls_tv", "pred_tv", "conf_shift", "entropy_shift", "img_absmax", "q2_shift"]
FEATURES_LAB = FEATURES_UNLAB + ["log_k", "acc_drop", "acc_logp", "nll_gap", "nll_logp", "dir_logp", "labmix_logp",
                                 "signed_err_shift", "conf_wrong", "lab_tv", "lab_os_shift"]
LOGP_CAP = 12.0


# ---------------------------------------------------------------------------
# Image statistics (interpretable P(X) attributes)
# ---------------------------------------------------------------------------
def image_stats(img: Image.Image) -> np.ndarray:
    im = img.convert("L").resize((256, 256))
    x = np.asarray(im, np.float32) / 255.0
    lap = np.asarray(im.filter(ImageFilter.FIND_EDGES), np.float32) / 255.0
    med = np.asarray(im.filter(ImageFilter.MedianFilter(3)), np.float32) / 255.0
    resid = x - med
    c = int(0.13 * 256)
    corners = [x[:c, :c], x[:c, -c:], x[-c:, :c], x[-c:, -c:]]
    colmean = x.mean(0)
    return np.array([
        x.mean(),                                        # brightness
        x.std(),                                         # contrast
        lap.var(),                                       # sharpness (edge energy)
        np.median(np.abs(resid - np.median(resid))),     # noise (MAD of high-pass residual)
        max(k.mean() for k in corners),                  # brightest corner (marker)
        (colmean > 0.1).mean(),                          # content width
    ], np.float32)


def image_stats_for(df, image_fn=None) -> np.ndarray:
    """Stats for every row of a DataFrame with png_path (image_fn as in common.PngDataset)."""
    out = []
    for _, r in df.iterrows():
        img = Image.open(r["png_path"]).convert("L")
        if image_fn is not None:
            img = image_fn(img, r)
        out.append(image_stats(img))
    return np.vstack(out)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sqdist(A, B):
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0)


def _mmd2_u(K, n):
    m = K.shape[0] - n
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    return ((Kxx.sum() - np.trace(Kxx)) / (n * (n - 1))
            + (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1)) - 2 * Kxy.mean())


def _mmd_perm_pvalue(K, m, n_perm, rng, chunk: int = 500):
    """Permutation p-value for the unbiased MMD^2, vectorised (RBF kernel: diag(K) = 1).
    Many permutations are cheap, so the smallest p-value (1 / (n_perm + 1)) is far below
    any Bonferroni cut-off."""
    N = K.shape[0]
    n = N - m

    def stat(A):
        B = 1.0 - A
        KA, KB = A @ K, B @ K
        sxx = (KA * A).sum(1) - m
        syy = (KB * B).sum(1) - n
        sxy = (KA * B).sum(1)
        return sxx / (m * (m - 1)) + syy / (n * (n - 1)) - 2 * sxy / (m * n)

    a0 = np.zeros((1, N)); a0[0, :m] = 1.0
    obs = float(stat(a0)[0])
    exceed, done = 0, 0
    while done < n_perm:
        b = min(chunk, n_perm - done)
        A = (np.argsort(rng.random((b, N)), axis=1) < m).astype(np.float64)
        exceed += int((stat(A) >= obs).sum())
        done += b
    return obs, (1 + exceed) / (1 + n_perm)


def _calibrate(prob, T):
    lg = np.log(np.clip(np.asarray(prob, np.float64), 1e-12, 1)) / T
    lg -= lg.max(1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(1, keepdims=True)


def _fit_temperature(prob, y):
    from scipy.optimize import minimize_scalar
    y = np.asarray(y, int)
    f = lambda T: -np.log(_calibrate(prob, T)[np.arange(len(y)), y] + 1e-12).mean()
    return float(minimize_scalar(f, bounds=(0.05, 20.0), method="bounded").x)


def _logp(p):
    return float(-np.log10(max(p, 1e-12)))


def _entropy(P):
    return -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)


# ---------------------------------------------------------------------------
# Reference: everything that depends only on the reference sample
# ---------------------------------------------------------------------------
class Reference:
    """reference: dict with emb (n x d), prob (n x 3), label (n,), imgstats (n x 6),
    and optionally fit_emb: a separate in-distribution sample for the embedding
    standardisation and kernel bandwidth (Part B's ID-val)."""

    def __init__(self, reference: dict, n_perm: int = 2000, seed: int = 42):
        self.emb = np.asarray(reference["emb"], np.float64)
        self.prob = np.asarray(reference["prob"], np.float64)
        self.y = np.asarray(reference["label"], int)
        self.imgstats = np.asarray(reference["imgstats"], np.float64)
        fit = np.asarray(reference.get("fit_emb", self.emb), np.float64)
        self.n_perm, self.seed = n_perm, seed
        self.mu, self.sd = fit.mean(0), fit.std(0) + 1e-8
        zf = (fit - self.mu) / self.sd
        d = _sqdist(zf, zf)
        self.bw = float(np.median(d[np.triu_indices_from(d, 1)]))
        self.z = self._z(self.emb)
        self.Kref = np.exp(-_sqdist(self.z, self.z) / self.bw)
        self.p_ref = np.bincount(self.y, minlength=3) / len(self.y)
        self.T = _fit_temperature(self.prob, self.y)
        self.P = _calibrate(self.prob, self.T)
        self.pred = self.prob.argmax(1)
        self.acc = float((self.pred == self.y).mean())
        self.pred_mix = np.bincount(self.pred, minlength=3) / len(self.pred)
        self.conf = float(self.prob.max(1).mean())
        self.entropy = float(_entropy(self.prob).mean())
        self.nll_vec = -np.log(self.P[np.arange(len(self.y)), self.y] + 1e-12)
        self.nll = float(self.nll_vec.mean())
        self.signed_err = float((self.y - self.pred).mean())
        # floor on the spread: some statistics are almost constant in the reference (black
        # padded corners), which would make every standardised difference explode
        self.img_mu = self.imgstats.mean(0)
        self.img_sd = np.maximum(self.imgstats.std(0), np.maximum(0.02, 0.05 * np.abs(self.img_mu)))

    def _z(self, emb):
        return (np.asarray(emb, np.float64) - self.mu) / self.sd

    def mlls(self, prob, iters=500, tol=1e-8):
        P = _calibrate(prob, self.T)
        q = self.p_ref.copy()
        for _ in range(iters):
            post = P * (q / np.maximum(self.p_ref, 1e-12))
            post /= post.sum(1, keepdims=True)
            q_new = post.mean(0)
            if np.abs(q_new - q).sum() < tol:
                return q_new, P
            q = q_new
        return q, P


# ---------------------------------------------------------------------------
# Batch statistics
# ---------------------------------------------------------------------------
def batch_features(ref: Reference, target: dict, labelled: dict | None = None, seed: int = 0) -> dict:
    """All factor statistics for one target batch. target: emb, prob, imgstats.
    labelled: emb, prob, label (a few labelled target images) or None."""
    rng = np.random.default_rng(seed)
    emb = np.asarray(target["emb"], np.float64)
    prob = np.asarray(target["prob"], np.float64)
    n = len(prob)
    f = {"log_n": np.log(n)}

    # P(X): MMD on embeddings, plain and after label re-weighting
    zt = ref._z(emb)
    Kxt = np.exp(-_sqdist(ref.z, zt) / ref.bw)
    Ktt = np.exp(-_sqdist(zt, zt) / ref.bw)
    K = np.block([[ref.Kref, Kxt], [Kxt.T, Ktt]])
    m = len(ref.z)
    stat, p_mmd = _mmd_perm_pvalue(K, m, ref.n_perm, rng)
    f["mmd_stat"], f["mmd_logp"] = float(stat), _logp(p_mmd)

    q_hat, Pt = ref.mlls(prob)
    w = (q_hat / np.maximum(ref.p_ref, 1e-12))[ref.y]
    w = w / w.sum()
    u = np.full(m, 1.0 / m)
    v_u = u @ ref.Kref @ u - 2 * u @ Kxt.mean(1) + Ktt.mean()     # biased MMD^2 (V-statistic)
    v_w = w @ ref.Kref @ w - 2 * w @ Kxt.mean(1) + Ktt.mean()
    f["mmd_w_stat"] = float(v_w)
    f["mmd_ratio"] = float(v_w / max(v_u, 1e-12))

    # P(Y) and the classifier's outputs
    ps = [stats.ks_2samp(ref.prob[:, j], prob[:, j]).pvalue for j in range(3)]
    p_bbsd = min(1.0, 3 * min(ps))
    f["bbsd_logp"] = _logp(p_bbsd)
    f["conf_shift"] = float(prob.max(1).mean() - ref.conf)
    f["entropy_shift"] = float(_entropy(prob).mean() - ref.entropy)
    f["mlls_tv"] = float(0.5 * np.abs(q_hat - ref.p_ref).sum())
    ll = lambda q: np.log((Pt * (q / np.maximum(ref.p_ref, 1e-12))).sum(1) + 1e-12).sum()
    lr = max(0.0, 2 * (ll(q_hat) - ll(ref.p_ref)))
    p_lr = float(stats.chi2.sf(lr, df=2))
    f["lr_logp"] = _logp(p_lr)
    for k in range(3):
        f[f"q{k}_shift"] = float(q_hat[k] - ref.p_ref[k])
    pred_cnt = np.bincount(prob.argmax(1), minlength=3)
    pred_mix = pred_cnt / n
    f["pred_tv"] = float(0.5 * np.abs(pred_mix - ref.pred_mix).sum())
    # calibrated P(Y) test for the decision: chi-square on predicted-label counts (BBSE test).
    # The likelihood-ratio statistic above is kept only as a feature: its chi-square
    # approximation was badly anti-conservative on no-shift batches.
    table = np.vstack([np.bincount(ref.pred, minlength=3), pred_cnt])
    table = table[:, table.sum(0) > 0]
    p_bbse = 1.0 if table.shape[1] < 2 else float(stats.chi2_contingency(table, correction=False)[1])
    f["bbse_logp"] = _logp(p_bbse)

    # interpretable image statistics
    ist = np.asarray(target["imgstats"], np.float64)
    img_p = []
    for j, s in enumerate(IMG_STATS):
        f[f"smd_{s}"] = float(np.clip((ist[:, j].mean() - ref.img_mu[j]) / ref.img_sd[j], -50, 50))
        img_p.append(stats.ks_2samp(ref.imgstats[:, j], ist[:, j]).pvalue)
    p_img = min(1.0, len(img_p) * min(img_p))
    f["img_logp"] = _logp(p_img)
    f["img_absmax"] = float(max(abs(f[f"smd_{s}"]) for s in IMG_STATS))

    # decision tests. The image-statistics KS test is NOT among them: it also fires on small,
    # real differences between patient groups (30% of no-shift OOD-val batches); it is kept
    # as a feature and to explain which image attributes changed.
    pvals = {"P(X) embeddings (MMD)": p_mmd, "P(Y) predicted-label mix (chi-square)": p_bbse,
             "classifier outputs (BBSD)": p_bbsd}
    f["p_value_unlab"] = combined_pvalue(pvals)          # label-free tests only

    # P(Y|X): a few labelled target images
    if labelled is not None and len(labelled["label"]) > 0:
        yl = np.asarray(labelled["label"], int)
        pl = np.asarray(labelled["prob"], np.float64)
        k = len(yl)
        predl = pl.argmax(1)
        correct = int((predl == yl).sum())
        f["log_k"] = np.log(k)
        f["acc_drop"] = float(ref.acc - correct / k)
        p_acc = float(stats.binomtest(correct, k, min(max(ref.acc, 1e-6), 1 - 1e-6),
                                      alternative="less").pvalue)
        f["acc_logp"] = _logp(p_acc)
        Pl = _calibrate(pl, ref.T)
        nll_l = -np.log(Pl[np.arange(k), yl] + 1e-12)
        f["nll_gap"] = float(nll_l.mean() - ref.nll)
        p_nll = (float(stats.ttest_ind(nll_l, ref.nll_vec, equal_var=False, alternative="greater").pvalue)
                 if k >= 3 else 1.0)
        f["nll_logp"] = _logp(p_nll if np.isfinite(p_nll) else 1.0)
        f["signed_err_shift"] = float((yl - predl).mean() - ref.signed_err)
        wrong = predl != yl
        f["conf_wrong"] = float(pl.max(1)[wrong].mean()) if wrong.any() else 0.0
        lab_cnt = np.bincount(yl, minlength=3)
        lab_mix = lab_cnt / k
        f["lab_tv"] = float(0.5 * np.abs(lab_mix - ref.p_ref).sum())
        f["lab_os_shift"] = float(lab_mix[2] - ref.p_ref[2])
        # error direction: (true - predicted) class on labelled target vs reference.
        # A stricter labelling rule makes labels systematically more severe than predictions.
        d_l, d_r = yl - predl, ref.y - ref.pred
        p_dir = (float(stats.mannwhitneyu(d_l, d_r, alternative="two-sided").pvalue)
                 if np.ptp(np.r_[d_l, d_r]) > 0 else 1.0)
        f["dir_logp"] = _logp(p_dir)
        # class mix of the labelled images vs the reference labels
        tab = np.vstack([np.bincount(ref.y, minlength=3), lab_cnt])
        tab = tab[:, tab.sum(0) > 0]
        p_lmix = 1.0 if tab.shape[1] < 2 else float(stats.chi2_contingency(tab, correction=False)[1])
        f["labmix_logp"] = _logp(p_lmix)
        pvals["P(Y|X) labelled accuracy (binomial)"] = p_acc
        pvals["P(Y|X) labelled log-loss (t-test)"] = p_nll if np.isfinite(p_nll) else 1.0
        pvals["P(Y|X) error direction (Mann-Whitney)"] = p_dir
        pvals["P(Y) labelled class mix (chi-square)"] = p_lmix

    for c in [c for c in f if c.endswith("_logp")]:
        f[c] = float(min(f[c], LOGP_CAP))
    f["mmd_ratio"] = float(np.clip(f["mmd_ratio"], 0, 3))
    f["p_value_lab"] = combined_pvalue(pvals)            # all tests (= unlab when no labels)
    f["_pvals"] = pvals
    f["_q_hat"] = q_hat
    return f


def combined_pvalue(pvals: dict) -> float:
    """Bonferroni over the factor tests."""
    return float(min(1.0, len(pvals) * min(pvals.values())))


# ---------------------------------------------------------------------------
# Meta-models
# ---------------------------------------------------------------------------
class MetaModel:
    """Detection by the combined p-value of the factor tests; type and severity by small
    linear models on robust statistics (one MetaModel per feature set)."""

    def __init__(self, features: list[str], types: list[str], pkey: str, alpha: float = ALPHA,
                 seed: int = 42):
        self.features, self.types, self.pkey, self.alpha, self.seed = features, types, pkey, alpha, seed

    def _X(self, rows):
        return np.array([[float(r[c]) for c in self.features] for r in rows], np.float64)

    def fit(self, rows, type_labels, severity, C: float = 0.3, ridge_alpha: float = 3.0):
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        X = self._X(rows)
        t = np.asarray(type_labels)
        shifted = t != "none"
        self.shift_types = [c for c in self.types if c != "none"]
        y = np.array([self.shift_types.index(v) for v in t[shifted]])
        # the type model only has to choose among shift types: whether there is a shift at
        # all is decided by the calibrated tests
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        self.clf.fit(X[shifted], y)
        self.reg = make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
        self.reg.fit(X, np.asarray(severity, float))
        return self

    def predict(self, feats: dict) -> dict:
        X = self._X([feats])
        p = float(feats[self.pkey])
        detected = p < self.alpha
        proba_s = np.zeros(len(self.shift_types))
        proba_s[self.clf.classes_] = self.clf.predict_proba(X)[0]
        t = self.shift_types[int(np.argmax(proba_s))] if detected else "none"
        sev = float(np.clip(self.reg.predict(X)[0], 0, 3))
        sev = max(sev, 0.5) if detected else min(sev, 0.5)
        score = float(min(-np.log10(max(p, 1e-300)), 50.0))
        probs = {"none": float(not detected)}
        probs.update({c: float(v) * float(detected) for c, v in zip(self.shift_types, proba_s)})
        return {"shift_detected": bool(detected), "shift_type": t, "score": score, "severity": sev,
                "p_value": p, "type_probabilities": probs, "type_probabilities_if_shifted":
                dict(zip(self.shift_types, map(float, proba_s)))}


class ShiftDetector:
    """Frozen detector: two meta-models (with / without labelled target images)."""

    def __init__(self, unlabelled: MetaModel, labelled: MetaModel, n_perm: int = 2000):
        self.unlabelled, self.labelled, self.n_perm = unlabelled, labelled, n_perm

    def save(self, path):
        import joblib
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        import joblib
        return joblib.load(path)


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------
def implicated(feats: dict, ref: Reference, shift_type: str) -> list[str]:
    out = []
    pv = feats["_pvals"]
    if pv["P(X) embeddings (MMD)"] < ALPHA:
        out.append(f"P(X): image embeddings differ (MMD p = {pv['P(X) embeddings (MMD)']:.3f})")
        if feats["mmd_ratio"] < 0.5:
            out.append("most of the embedding shift is explained by the class mix (label re-weighting)")
        else:
            out.append("the embedding shift remains after re-weighting by class mix: P(X|Y) changed")
    for s in IMG_STATS:
        d = feats[f"smd_{s}"]
        if abs(d) >= 0.5:
            out.append(f"{IMG_STAT_TEXT[s]} {'higher' if d > 0 else 'lower'} than reference ({d:+.1f} SD)")
    if pv["P(Y) predicted-label mix (chi-square)"] < ALPHA or shift_type in ("label", "mixed"):
        q = feats["_q_hat"]
        out.append("P(Y): estimated class mix " + "/".join(f"{v:.2f}" for v in q)
                   + " vs reference " + "/".join(f"{v:.2f}" for v in ref.p_ref)
                   + " (" + ", ".join(f"{CLASS_NAMES[k]} {q[k] - ref.p_ref[k]:+.2f}" for k in range(3)) + ")")
    if "acc_drop" in feats:
        acc_l = ref.acc - feats["acc_drop"]
        if pv.get("P(Y|X) labelled accuracy (binomial)", 1) < ALPHA or shift_type in ("concept", "spurious"):
            out.append(f"P(Y|X): accuracy on labelled target images {acc_l:.2f} vs {ref.acc:.2f} on reference")
        if shift_type == "concept" and feats["signed_err_shift"] > 0:
            out.append("labels are systematically more severe than the model predicts (stricter labelling rule?)")
        if shift_type == "spurious":
            out.append(f"the model is confidently wrong (confidence on errors {feats['conf_wrong']:.2f}): "
                       "it may rely on a feature whose link to the label has changed")
    return out


# ---------------------------------------------------------------------------
# The required function
# ---------------------------------------------------------------------------
DEFAULT_DETECTOR = None   # set by the notebook, or pass detector=... / detector_path=...


def _as_dict(data, model, image_fn, img_size, device, need_label):
    """Accept a dict of precomputed arrays, or a DataFrame of images (png_path, label, ...)."""
    if isinstance(data, dict):
        d = dict(data)
    else:
        import pandas as pd
        import common as C
        assert isinstance(data, pd.DataFrame), "reference/target must be a dict or a DataFrame"
        emb, prob = C.embed(model, data, img_size=img_size, device=device, image_fn=image_fn,
                            num_workers=0)
        d = {"emb": emb, "prob": prob, "imgstats": image_stats_for(data, image_fn)}
        if "label" in data:
            d["label"] = data["label"].to_numpy()
    if need_label:
        assert "label" in d, "this sample needs labels"
    return d


def detect(reference, target, model=None, labelled_target=None, *, fit_sample=None, detector=None,
           detector_path=None, image_fn=None, img_size=256, device=None, seed=0) -> dict:
    """Detect and name a dataset shift between `reference` and `target`.

    reference        labelled in-distribution sample: dict (emb, prob, label, imgstats[, fit_emb]),
                     a DataFrame of images (png_path, label) embedded with `model`, or a
                     prebuilt detector.Reference (to reuse one reference across many batches).
    target           unlabelled target batch: dict (emb, prob, imgstats) or DataFrame (png_path).
    model            the classifier (needed only when DataFrames are passed).
    labelled_target  optional: a few labelled target images, same formats with 'label'.
    fit_sample       optional second in-distribution sample (array of embeddings, or DataFrame
                     of images) used for the kernel bandwidth, as in training (Part B's ID-val).

    Returns shift_detected (combined p-value < 0.05), p_value (Bonferroni over the factor
    tests), severity (0 none ... 3 strong), implicated_attributes, shift_type (none /
    covariate / label / concept / spurious / mixed), plus score (-log10 p), the type
    probabilities and notes.
    """
    det = detector or DEFAULT_DETECTOR or (ShiftDetector.load(detector_path) if detector_path else None)
    assert det is not None, "load the frozen detector: detector=ShiftDetector.load(path)"
    tgt_d = _as_dict(target, model, image_fn, img_size, device, need_label=False)
    lab_d = (_as_dict(labelled_target, model, image_fn, img_size, device, need_label=True)
             if labelled_target is not None else None)
    if isinstance(reference, Reference):          # precomputed reference (reused across batches)
        ref = reference
    else:
        ref_d = _as_dict(reference, model, image_fn, img_size, device, need_label=True)
        if fit_sample is not None:
            ref_d["fit_emb"] = (_as_dict(fit_sample, model, image_fn, img_size, device, need_label=False)["emb"]
                                if not isinstance(fit_sample, np.ndarray) else fit_sample)
        ref = Reference(ref_d, n_perm=det.n_perm)

    feats = batch_features(ref, tgt_d, lab_d, seed=seed)
    meta = det.labelled if lab_d is not None else det.unlabelled
    out = meta.predict(feats)
    notes = []
    if lab_d is None:
        notes.append("No labelled target images: concept shift (P(Y|X)) and a broken spurious "
                     "correlation leave P(X) unchanged and cannot be ruled out. Label a few target "
                     "images and pass labelled_target to test them.")
    return {
        "shift_detected": out["shift_detected"],
        "p_value": out["p_value"],
        "severity": round(out["severity"], 3),
        "implicated_attributes": implicated(feats, ref, out["shift_type"]) if out["shift_detected"] else [],
        "shift_type": out["shift_type"],
        "score": out["score"],
        "type_probabilities": out["type_probabilities"],
        "factor_pvalues": {k: float(v) for k, v in feats["_pvals"].items()
                           if lab_d is not None or not (k.startswith("P(Y|X)") or "labelled" in k)},
        "estimated_class_mix": [float(v) for v in feats["_q_hat"]],
        "notes": notes,
    }
