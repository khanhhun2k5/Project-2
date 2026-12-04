r"""Hồi quy phạt cho SEM tuyến tính theo thứ tự nhân quả: OLS, Ridge, Lasso, Elastic Net.

Mục tiêu thống nhất (dữ liệu đã trừ trung bình $X_c, y_c$; chặn $c = \bar y - \bar X^\top b$ không bị phạt):

* Lasso: $F(b) = \frac{1}{2n}\lVert y_c - X_c b\rVert_2^2 + \lambda\lVert b\rVert_1$
  $\equiv$ ``sklearn.Lasso(alpha=lam)``;
* Ridge: $\frac{1}{2n}\lVert\cdot\rVert^2 + \frac{\lambda}{2}\lVert b\rVert^2$ $\equiv$ ``Ridge(alpha=n*lam)``;
* Elastic Net: $\frac{1}{2n}\lVert\cdot\rVert^2 + \lambda\rho\lVert b\rVert_1
  + \frac{\lambda(1-\rho)}{2}\lVert b\rVert^2$
  $\equiv$ ``ElasticNet(alpha=lam, l1_ratio=rho)``.

Không chuẩn hoá cột (để $\beta$ diễn giải được trên thang của $Z$). Sáu solver L1 (ISTA, FISTA, ADMM, CD tự cài,
CD của sklearn, LARS) tối ưu **cùng một** $F$ và trả ``SolverResult`` có lịch sử mục tiêu, dùng cho phân tích
thuật toán; ``fit_ordered_sem`` mặc định dùng CD của sklearn.
"""
from __future__ import annotations

import inspect
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, enet_path, lars_path, lasso_path


@dataclass(frozen=True)
class SolverResult:
    """Kết quả một solver L1. ``objective[k]`` là $F$ sau $k$ vòng ($k = 0$: điểm khởi đầu); ``times`` là
    thời gian tích luỹ (giây). ``info`` chứa số liệu riêng của solver (vd. residual của ADMM)."""

    coef: np.ndarray
    intercept: float
    objective: np.ndarray
    times: np.ndarray
    n_iter: int
    converged: bool
    solver: str
    info: dict[str, np.ndarray] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Hàm cơ bản
# ---------------------------------------------------------------------------

def center(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Trừ trung bình: ($X_c$, $y_c$, trung bình cột của X, trung bình của y)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    return X - x_mean, y - y_mean, x_mean, y_mean


def soft_threshold(v: np.ndarray, t: float) -> np.ndarray:
    r"""$S_t(v) = \operatorname{sign}(v)\max(|v| - t, 0)$."""
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def lasso_objective(Xc: np.ndarray, yc: np.ndarray, b: np.ndarray, lam: float) -> float:
    r"""$F(b) = \frac{1}{2n}\lVert y_c - X_c b\rVert^2 + \lambda\lVert b\rVert_1$ (dữ liệu đã trừ trung bình)."""
    res = yc - Xc @ b
    return float(0.5 * np.mean(res ** 2) + lam * np.abs(b).sum())


def lipschitz(Xc: np.ndarray) -> float:
    r"""Hằng Lipschitz của gradient phần trơn: $L = \lVert X_c\rVert_2^2 / n$."""
    return float(np.linalg.norm(Xc, 2) ** 2 / Xc.shape[0])


def lambda_max(X: np.ndarray, y: np.ndarray) -> float:
    r"""$\lambda_{\max} = \lVert X_c^\top y_c\rVert_\infty / n$: từ giá trị này trở lên nghiệm Lasso bằng 0."""
    Xc, yc, _, _ = center(X, y)
    return float(np.max(np.abs(Xc.T @ yc)) / len(yc))


class _Quad:
    r"""Dạng Gram của bài toán đã trừ trung bình:
    $F(b) = \frac12 b^\top G b - c^\top b + \frac{1}{2n}y^\top y + \lambda\lVert b\rVert_1$."""

    def __init__(self, X: np.ndarray, y: np.ndarray, lam: float):
        self.Xc, self.yc, self.x_mean, self.y_mean = center(X, y)
        n, self.p = self.Xc.shape
        self.n = n
        self.lam = float(lam)
        self.G = self.Xc.T @ self.Xc / n
        self.c = self.Xc.T @ self.yc / n
        self.const = 0.5 * float(self.yc @ self.yc) / n
        self.L = float(np.linalg.eigvalsh(self.G).max()) if self.p else 1.0

    def require_positive_L(self, solver: str) -> None:
        """Các solver bước cố định cần $L > 0$; $L = 0$ khi mọi cột đều hằng (sau khi trừ trung bình)."""
        if self.p and not self.L > 1e-14:
            raise ValueError(f"{solver}: hằng số Lipschitz L = {self.L:.3g} <= 0 — mọi cột của X đều hằng "
                             "(phương sai bằng 0), không thể đặt bước lặp; hãy loại các cột hằng")

    def smooth(self, b: np.ndarray) -> float:
        return float(0.5 * b @ self.G @ b - self.c @ b + self.const)

    def obj(self, b: np.ndarray) -> float:
        return self.smooth(b) + self.lam * float(np.abs(b).sum())

    def intercept(self, b: np.ndarray) -> float:
        return float(self.y_mean - self.x_mean @ b)


def _result(q: _Quad, b: np.ndarray, obj: list[float], times: list[float], converged: bool, solver: str,
            info: dict[str, np.ndarray] | None = None) -> SolverResult:
    return SolverResult(coef=b, intercept=q.intercept(b), objective=np.asarray(obj), times=np.asarray(times),
                        n_iter=len(obj) - 1, converged=converged, solver=solver, info=info or {})


# ---------------------------------------------------------------------------
# Solver L1
# ---------------------------------------------------------------------------

def lasso_ista(X: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 5000, tol: float = 1e-10,
               backtracking: bool = False, b0: np.ndarray | None = None) -> SolverResult:
    r"""ISTA (proximal gradient): $b^{k+1} = S_{\lambda/L}(b^k - \nabla f(b^k)/L)$.

    ``backtracking``: bắt đầu từ $L_0 = L/8$ rồi nhân đôi $L_k$ tới khi bất đẳng thức majorization thoả."""
    q = _Quad(X, y, lam)
    q.require_positive_L("ista")
    b = np.zeros(q.p) if b0 is None else np.asarray(b0, dtype=float).copy()
    Lk = q.L / 8.0 if backtracking else q.L
    t0 = time.perf_counter()
    obj, times, converged = [q.obj(b)], [0.0], False
    for _ in range(max_iter):
        g = q.G @ b - q.c
        fb = q.smooth(b)
        while True:
            b_new = soft_threshold(b - g / Lk, lam / Lk)
            d = b_new - b
            if not backtracking or q.smooth(b_new) <= fb + g @ d + 0.5 * Lk * d @ d + 1e-15:
                break
            Lk *= 2.0
        done = np.max(np.abs(d)) < tol if q.p else True
        b = b_new
        obj.append(q.obj(b))
        times.append(time.perf_counter() - t0)
        if done:
            converged = True
            break
    return _result(q, b, obj, times, converged, "ista")


def lasso_fista(X: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 5000, tol: float = 1e-10,
                restart: bool = False, b0: np.ndarray | None = None) -> SolverResult:
    r"""FISTA (Beck–Teboulle): ISTA tại điểm ngoại suy $y^k$, $t_{k+1} = (1 + \sqrt{1 + 4t_k^2})/2$.

    ``restart=True``: nếu $F$ tăng thì bỏ bước, đặt lại động lượng ($t = 1$, $y = b^k$) và đi một bước ISTA từ $b^k$
    (dạng đơn điệu của restart theo hàm mục tiêu của O'Donoghue–Candès) nên $F$ không bao giờ tăng."""
    q = _Quad(X, y, lam)
    q.require_positive_L("fista")
    b = np.zeros(q.p) if b0 is None else np.asarray(b0, dtype=float).copy()
    yk, tk = b.copy(), 1.0
    Fb = q.obj(b)
    t0 = time.perf_counter()
    obj, times, converged = [Fb], [0.0], False
    for _ in range(max_iter):
        b_new = soft_threshold(yk - (q.G @ yk - q.c) / q.L, lam / q.L)
        F_new = q.obj(b_new)
        if restart and F_new > Fb:
            yk, tk = b.copy(), 1.0
            b_new = soft_threshold(b - (q.G @ b - q.c) / q.L, lam / q.L)
            F_new = q.obj(b_new)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
        yk = b_new + (tk - 1.0) / t_new * (b_new - b)
        done = np.max(np.abs(b_new - b)) < tol if q.p else True
        b, tk, Fb = b_new, t_new, F_new
        obj.append(Fb)
        times.append(time.perf_counter() - t0)
        if done:
            converged = True
            break
    return _result(q, b, obj, times, converged, "fista")


def lasso_admm(X: np.ndarray, y: np.ndarray, lam: float, rho: float | None = None, max_iter: int = 5000,
               tol_abs: float = 1e-8, tol_rel: float = 1e-6) -> SolverResult:
    r"""ADMM cho Lasso (Boyd et al. 2011, dạng dual co giãn): $b = (G + \rho I)^{-1}(c + \rho(z - u))$,
    $z = S_{\lambda/\rho}(b + u)$, $u \leftarrow u + b - z$. Cholesky một lần; $\rho$ mặc định $= L$.
    Dừng theo residual nguyên thuỷ/đối ngẫu; mục tiêu ghi trên $z$ (nghiệm trả về)."""
    q = _Quad(X, y, lam)
    if rho is None:
        q.require_positive_L("admm")
    rho = q.L if rho is None else float(rho)
    if rho <= 0:
        raise ValueError("rho phải dương")
    p = q.p
    chol = linalg.cho_factor(q.G + rho * np.eye(p))
    z, u = np.zeros(p), np.zeros(p)
    t0 = time.perf_counter()
    obj, times, converged = [q.obj(z)], [0.0], False
    prim, dual = [], []
    for _ in range(max_iter):
        b = linalg.cho_solve(chol, q.c + rho * (z - u))
        z_old = z
        z = soft_threshold(b + u, lam / rho)
        u = u + b - z
        r_norm = float(np.linalg.norm(b - z))
        s_norm = float(rho * np.linalg.norm(z - z_old))
        prim.append(r_norm)
        dual.append(s_norm)
        obj.append(q.obj(z))
        times.append(time.perf_counter() - t0)
        eps_pri = np.sqrt(p) * tol_abs + tol_rel * max(np.linalg.norm(b), np.linalg.norm(z))
        eps_dual = np.sqrt(p) * tol_abs + tol_rel * rho * np.linalg.norm(u)
        if r_norm < eps_pri and s_norm < eps_dual:
            converged = True
            break
    return _result(q, z, obj, times, converged, "admm",
                   {"primal_residual": np.asarray(prim), "dual_residual": np.asarray(dual)})


def lasso_cd(X: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 5000, tol: float = 1e-12) -> SolverResult:
    r"""Coordinate descent tuần hoàn: $b_j \leftarrow S_\lambda(c_j - \sum_{k\ne j} G_{jk}b_k)/G_{jj}$.
    Một "vòng" là một lượt qua mọi toạ độ; dừng khi thay đổi lớn nhất $<$ ``tol``."""
    q = _Quad(X, y, lam)
    G, c = q.G, q.c
    diag = np.diag(G).copy()
    b = np.zeros(q.p)
    t0 = time.perf_counter()
    obj, times, converged = [q.obj(b)], [0.0], False
    for _ in range(max_iter):
        delta = 0.0
        for j in range(q.p):
            if diag[j] <= 0:
                continue
            rho_j = c[j] - G[j] @ b + diag[j] * b[j]
            bj = np.sign(rho_j) * max(abs(rho_j) - lam, 0.0) / diag[j]
            delta = max(delta, abs(bj - b[j]))
            b[j] = bj
        obj.append(q.obj(b))
        times.append(time.perf_counter() - t0)
        if delta < tol:
            converged = True
            break
    return _result(q, b, obj, times, converged, "cd")


def lasso_sklearn_cd(X: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 5000, tol: float = 1e-12,
                     record: bool = True) -> SolverResult:
    """``sklearn.Lasso`` (CD). ``record=True``: lịch sử bằng vòng lặp ``warm_start`` với ``max_iter=1``
    (cảnh báo hội tụ được chặn); ``record=False``: một lần fit duy nhất, chỉ trả mục tiêu cuối."""
    q = _Quad(X, y, lam)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if not record:
            m = Lasso(alpha=lam, tol=tol, max_iter=max_iter).fit(X, y)
            b = m.coef_.copy()
            return _result(q, b, [q.obj(np.zeros(q.p)), q.obj(b)], [0.0, time.perf_counter() - t0],
                           bool(m.n_iter_ < max_iter), "sklearn_cd")
        m = Lasso(alpha=lam, tol=tol, max_iter=1, warm_start=True)
        b = np.zeros(q.p)
        obj, times, converged = [q.obj(b)], [0.0], False
        for _ in range(max_iter):
            m.fit(X, y)
            b_new = m.coef_.copy()
            delta = float(np.max(np.abs(b_new - b))) if q.p else 0.0
            b = b_new
            obj.append(q.obj(b))
            times.append(time.perf_counter() - t0)
            if delta < tol:
                converged = True
                break
    return _result(q, b, obj, times, converged, "sklearn_cd")


def lasso_lars(X: np.ndarray, y: np.ndarray, lam: float) -> SolverResult:
    r"""LARS-Lasso (``lars_path``): đường nghiệm tuyến tính từng khúc, nội suy tuyến tính theo $\lambda$ tại giá trị
    mục tiêu. "Vòng" là điểm gãy; ``objective`` là $F$ (tại $\lambda$ mục tiêu) của nghiệm ở mỗi điểm gãy nên
    không đơn điệu. Chính xác sau hữu hạn bước."""
    q = _Quad(X, y, lam)
    t0 = time.perf_counter()
    if lam >= lambda_max(X, y) or q.p == 0:
        b = np.zeros(q.p)
        return _result(q, b, [q.obj(b)], [0.0], True, "lars")
    alphas, _, coefs = lars_path(q.Xc, q.yc, method="lasso", alpha_min=lam)
    # alphas giảm dần; coefs có dạng (p, n_alphas); alphas[0] = lambda_max
    obj = [q.obj(coefs[:, k]) for k in range(coefs.shape[1])]
    if lam >= alphas[-1]:
        k = int(np.searchsorted(-alphas, -lam, side="right")) - 1       # alphas[k] >= lam > alphas[k+1]
        k = min(max(k, 0), len(alphas) - 2)
        w = (alphas[k] - lam) / (alphas[k] - alphas[k + 1])
        b = (1 - w) * coefs[:, k] + w * coefs[:, k + 1]
    else:
        b = coefs[:, -1]
    elapsed = time.perf_counter() - t0
    return _result(q, np.asarray(b, dtype=float), obj, [elapsed] * len(obj), True, "lars")


LASSO_SOLVERS: dict[str, Callable[..., SolverResult]] = {
    "ista": lasso_ista, "fista": lasso_fista, "admm": lasso_admm, "cd": lasso_cd,
    "sklearn_cd": lasso_sklearn_cd, "lars": lasso_lars,
}


def compare_lasso_solvers(X: np.ndarray, y: np.ndarray, lam: float, solvers: tuple[str, ...] = tuple(LASSO_SOLVERS),
                          **kw) -> tuple[pd.DataFrame, dict[str, SolverResult], float]:
    r"""Chạy các solver và đối chiếu với nghiệm tham chiếu (CD tự cài, ``tol=1e-14``).

    Trả (bảng ``coef_maxdiff``, ``obj_gap``, ``n_iter``, ``time``, ``converged``; kết quả từng solver; $F^\star$ =
    min của $F$ trên mọi nghiệm). ``kw`` (``max_iter``, ``tol``, ...) chỉ được chuyển cho solver nào nhận tham số đó."""
    unknown = set(solvers) - set(LASSO_SOLVERS)
    if unknown:
        raise ValueError(f"solver không tồn tại: {sorted(unknown)}")
    Xc, yc, _, _ = center(X, y)
    ref = lasso_cd(X, y, lam, max_iter=100000, tol=1e-14)
    results: dict[str, SolverResult] = {}
    for name in solvers:
        fn = LASSO_SOLVERS[name]
        accepted = set(inspect.signature(fn).parameters)
        results[name] = fn(X, y, lam, **{k: v for k, v in kw.items() if k in accepted})
    f_all = {name: lasso_objective(Xc, yc, r.coef, lam) for name, r in results.items()}
    fstar = min([lasso_objective(Xc, yc, ref.coef, lam), *f_all.values()])
    rows = {name: {"coef_maxdiff": float(np.max(np.abs(r.coef - ref.coef))) if r.coef.size else 0.0,
                   "obj_gap": f_all[name] - fstar, "n_iter": r.n_iter, "time": float(r.times[-1]),
                   "converged": r.converged} for name, r in results.items()}
    return pd.DataFrame.from_dict(rows, orient="index"), results, float(fstar)


# ---------------------------------------------------------------------------
# Ridge và đường nghiệm
# ---------------------------------------------------------------------------

def ridge_closed_form(X: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    r"""Ridge nghiệm kín $b = (X_c^\top X_c/n + \lambda I)^{-1}X_c^\top y_c/n$ ($\equiv$ ``Ridge(alpha=n*lam)``)."""
    Xc, yc, xm, ym = center(X, y)
    n = Xc.shape[0]
    b = np.linalg.solve(Xc.T @ Xc / n + lam * np.eye(Xc.shape[1]), Xc.T @ yc / n)
    return b, float(ym - xm @ b)


def penalized_path(X: np.ndarray, y: np.ndarray, method: str, lambdas: np.ndarray | None = None,
                   n_lambdas: int = 60, eps: float = 1e-3, l1_ratio: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    r"""Đường nghiệm theo lưới $\lambda$ giảm dần: trả ($\lambda$ có dạng ($m$,), hệ số có dạng ($m$, $p$)).

    ``method`` $\in$ {``"lasso"``, ``"ridge"``, ``"enet"``}. Lưới mặc định: ``n_lambdas`` giá trị log từ
    $\lambda_{\max}$ đến ``eps`` $\cdot \lambda_{\max}$ (Ridge dùng lưới rộng hơn 100 lần ở đầu trên vì Ridge
    không bao giờ cho nghiệm 0, nên đoạn $\lambda \le \lambda_{\max}$ chỉ co rất nhẹ)."""
    if method not in ("lasso", "ridge", "enet"):
        raise ValueError("method phải thuộc {'lasso', 'ridge', 'enet'}")
    Xc, yc, _, _ = center(X, y)
    if lambdas is None:
        lmax = max(lambda_max(X, y), 1e-12) * (100.0 if method == "ridge" else 1.0)
        lambdas = np.geomspace(lmax, lmax * eps / (100.0 if method == "ridge" else 1.0), n_lambdas)
    lambdas = np.sort(np.asarray(lambdas, dtype=float))[::-1]
    if method == "ridge":
        return lambdas, np.vstack([ridge_closed_form(X, y, lam)[0] for lam in lambdas])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if method == "lasso":
            _, coefs, _ = lasso_path(Xc, yc, alphas=lambdas, tol=1e-10, max_iter=20000)
        else:
            _, coefs, _ = enet_path(Xc, yc, l1_ratio=l1_ratio, alphas=lambdas, tol=1e-10, max_iter=20000)
    return lambdas, coefs.T


# ---------------------------------------------------------------------------
# Chọn lambda
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LambdaSelection:
    """Kết quả chọn $\\lambda$: ``cv_mean``/``cv_se`` là MSE kiểm tra (CV) hoặc giá trị BIC (``cv_se`` = 0)."""

    lam: float
    lambdas: np.ndarray
    cv_mean: np.ndarray
    cv_se: np.ndarray
    rule: str
    criterion: str


def time_series_folds(n: int, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Các fold ``TimeSeriesSplit(n_splits)``: huấn luyện luôn nằm trước kiểm tra (không rò rỉ tương lai)."""
    from sklearn.model_selection import TimeSeriesSplit
    return [(tr, te) for tr, te in TimeSeriesSplit(n_splits=n_splits).split(np.arange(n))]


def _fit_penalized(X: np.ndarray, y: np.ndarray, method: str, lam: float, l1_ratio: float = 0.5,
                   solver: str = "sklearn_cd") -> tuple[np.ndarray, float]:
    """Hệ số và chặn của một mô hình phạt tại $\\lambda$ cho trước (``method`` $\\in$ ols/ridge/lasso/enet)."""
    if method in ("lasso", "enet") and lam <= 0:      # lam = 0 (vd. BIC chọn không phạt) thì là OLS
        method = "ols"
    if method == "ols":
        Xc, yc, xm, ym = center(X, y)
        b = np.linalg.lstsq(Xc, yc, rcond=None)[0]
        return b, float(ym - xm @ b)
    if method == "ridge":
        return ridge_closed_form(X, y, lam)
    if method == "lasso":
        fn = LASSO_SOLVERS[solver]
        res = fn(X, y, lam, record=False) if solver == "sklearn_cd" else fn(X, y, lam)
        return res.coef, res.intercept
    if method == "enet":
        from sklearn.linear_model import ElasticNet
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = ElasticNet(alpha=lam, l1_ratio=l1_ratio, tol=1e-10, max_iter=20000).fit(X, y)
        return m.coef_.copy(), float(m.intercept_)
    raise ValueError("method phải thuộc {'ols', 'ridge', 'lasso', 'enet'}")


def select_lambda_cv(X: np.ndarray, y: np.ndarray, method: str, lambdas: np.ndarray | None = None,
                     n_splits: int = 5, rule: str = "min", l1_ratio: float = 0.5, eps: float = 1e-4,
                     n_lambdas: int = 80) -> LambdaSelection:
    r"""Chọn $\lambda$ bằng CV chuỗi thời gian (``TimeSeriesSplit``), tiêu chí MSE kiểm tra.

    ``rule="min"``: $\lambda$ có MSE nhỏ nhất; ``"1se"``: $\lambda$ lớn nhất có MSE $\le$ min $+$ SE tại min.
    Lưới mặc định: ``n_lambdas`` giá trị log từ $\lambda_{\max}$ xuống ``eps`` $\cdot\lambda_{\max}$ (``eps = 1e-4``: lưới cũ
    $10^{-3}$ làm $\lambda_\mathrm{CV}$ chạm biên dưới ở phần lớn các nút)."""
    if rule not in ("min", "1se"):
        raise ValueError("rule phải là 'min' hoặc '1se'")
    if method not in ("ridge", "lasso", "enet"):
        raise ValueError("select_lambda_cv chỉ áp dụng cho ridge / lasso / enet")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    lambdas, _ = penalized_path(X, y, method, lambdas=lambdas, n_lambdas=n_lambdas, eps=eps, l1_ratio=l1_ratio)
    folds = time_series_folds(len(y), n_splits)
    mse = np.empty((len(folds), lambdas.size))
    for f, (tr, te) in enumerate(folds):
        _, coefs = penalized_path(X[tr], y[tr], method, lambdas=lambdas, l1_ratio=l1_ratio)
        xm, ym = X[tr].mean(axis=0), y[tr].mean()
        pred = ym + (X[te] - xm) @ coefs.T                      # (n_test, n_lambdas)
        mse[f] = np.mean((y[te][:, None] - pred) ** 2, axis=0)
    cv_mean = mse.mean(axis=0)
    cv_se = mse.std(axis=0, ddof=1) / np.sqrt(len(folds)) if len(folds) > 1 else np.zeros(lambdas.size)
    k = int(np.argmin(cv_mean))
    if rule == "1se":
        ok = np.nonzero(cv_mean <= cv_mean[k] + cv_se[k])[0]
        k = int(ok.min())                                       # lambdas giảm dần: chỉ số nhỏ nhất = λ lớn nhất
    return LambdaSelection(lam=float(lambdas[k]), lambdas=lambdas, cv_mean=cv_mean, cv_se=cv_se, rule=rule,
                           criterion="cv_mse")


def select_lambda_bic(X: np.ndarray, y: np.ndarray) -> LambdaSelection:
    r"""Chọn $\lambda$ của Lasso theo BIC (``LassoLarsIC``, cùng thang $\alpha$ với ``Lasso``)."""
    from sklearn.linear_model import LassoLarsIC
    m = LassoLarsIC(criterion="bic").fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
    lambdas = np.asarray(m.alphas_, dtype=float)
    return LambdaSelection(lam=float(m.alpha_), lambdas=lambdas, cv_mean=np.asarray(m.criterion_, dtype=float),
                           cv_se=np.zeros(lambdas.size), rule="min", criterion="bic")


# ---------------------------------------------------------------------------
# SEM theo thứ tự
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SemFit:
    r"""SEM tuyến tính theo thứ tự: $Z = \mathbf 1 c^\top + ZB + \varepsilon$ ($B$: hàng = nguyên nhân, cột = kết quả).

    ``lambdas``: $\lambda$ đã dùng cho từng nút (NaN: nút gốc hoặc OLS); ``pvalues``: p-value HC3 (chỉ OLS)."""

    B: pd.DataFrame
    intercept: pd.Series
    residuals: pd.DataFrame
    order: np.ndarray
    method: str
    lambdas: pd.Series
    pvalues: pd.DataFrame | None

    def support(self, tol: float = 0.0, alpha: float = 0.01) -> pd.DataFrame:
        r"""Mặt nạ cạnh: OLS dùng p-value HC3 $< \alpha$; các phương pháp khác dùng $|b| > $ ``tol``."""
        if self.method == "ols" and self.pvalues is not None:
            return (self.pvalues < alpha).fillna(False).astype(bool)
        return (self.B.abs() > tol).astype(bool)


def _ols_hc3(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """OLS: (hệ số, chặn, p-value HC3 của hệ số)."""
    import statsmodels.api as sm
    fit = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit(cov_type="HC3")
    return np.asarray(fit.params[1:]), float(fit.params[0]), np.asarray(fit.pvalues[1:])


def fit_ordered_sem(data: pd.DataFrame, order: np.ndarray, method: str = "ols",
                    lam: str | float | dict[str, float] = "cv", n_splits: int = 5, rule: str = "min",
                    l1_ratio: float = 0.5, solver: str = "sklearn_cd") -> SemFit:
    r"""Ước lượng SEM theo thứ tự ``order`` (vị trí cột, từ nguyên nhân đến kết quả): nút $\pi_m$ hồi quy lên
    $\{\pi_1,\ldots,\pi_{m-1}\}$. ``lam``: ``"cv"`` (``select_lambda_cv``), ``"bic"`` (chỉ Lasso), một số, hoặc
    ``dict`` theo tên biến. ``solver`` chỉ áp dụng cho Lasso (xem ``LASSO_SOLVERS``)."""
    if method not in ("ols", "ridge", "lasso", "enet"):
        raise ValueError("method phải thuộc {'ols', 'ridge', 'lasso', 'enet'}")
    order = np.asarray(order, dtype=int)
    p = data.shape[1]
    if sorted(order.tolist()) != list(range(p)):
        raise ValueError("order phải là hoán vị của 0..p-1")
    if method == "lasso" and solver not in LASSO_SOLVERS:
        raise ValueError(f"solver không tồn tại: {solver}")
    if isinstance(lam, str) and lam not in ("cv", "bic"):
        raise ValueError("lam chuỗi phải là 'cv' hoặc 'bic'")
    if lam == "bic" and method != "lasso":
        raise ValueError("lam='bic' chỉ áp dụng cho Lasso")
    names = list(data.columns)
    Z = data.to_numpy(dtype=float)
    B = np.zeros((p, p))
    P = np.full((p, p), np.nan)
    c = np.zeros(p)
    eps = np.empty_like(Z)
    lams = np.full(p, np.nan)
    for m, j in enumerate(order):
        parents = order[:m]
        y = Z[:, j]
        if parents.size == 0:
            c[j] = y.mean()
            eps[:, j] = y - c[j]
            continue
        X = Z[:, parents]
        if method == "ols":
            b, c[j], pv = _ols_hc3(X, y)
            P[parents, j] = pv
        else:
            if isinstance(lam, dict):
                if names[j] not in lam:
                    raise ValueError(f"lam thiếu khoá cho nút {names[j]!r}")
                lam_j = float(lam[names[j]])
            elif lam == "cv":
                lam_j = select_lambda_cv(X, y, method, n_splits=n_splits, rule=rule, l1_ratio=l1_ratio).lam
            elif lam == "bic":
                lam_j = select_lambda_bic(X, y).lam
            else:
                lam_j = float(lam)
            lams[j] = lam_j
            b, c[j] = _fit_penalized(X, y, method, lam_j, l1_ratio, solver)
        B[parents, j] = b
        eps[:, j] = y - c[j] - X @ b
    return SemFit(B=pd.DataFrame(B, index=names, columns=names), intercept=pd.Series(c, index=names),
                  residuals=pd.DataFrame(eps, index=data.index, columns=names), order=order, method=method,
                  lambdas=pd.Series(lams, index=names),
                  pvalues=pd.DataFrame(P, index=names, columns=names) if method == "ols" else None)


def oos_r2(data: pd.DataFrame, order: np.ndarray, methods: tuple[str, ...] = ("ols", "ridge", "lasso", "enet"),
           n_splits: int = 5, **kw) -> pd.DataFrame:
    r"""$R^2$ ngoài mẫu theo nút (hàng) và phương pháp (cột), trung bình các fold ``TimeSeriesSplit``:
    $R^2 = 1 - \mathrm{SSE}/\sum(y_\text{test} - \bar y_\text{train})^2$. Nút gốc (không có cha) là NaN; fold có $y$ hằng (SST = 0) bị bỏ qua.

    $\lambda$ được chọn lại **chỉ trên phần huấn luyện** của mỗi fold. ``kw`` chuyển cho ``fit_ordered_sem``.
    Lưu ý: tổng log-likelihood Gauss của SEM đầy đủ như nhau với mọi thứ tự, nên $R^2$ ngoài mẫu đánh giá độ
    thưa / điều chuẩn chứ **không** kiểm chứng chiều nhân quả."""
    order = np.asarray(order, dtype=int)
    names = list(data.columns)
    Z = data.to_numpy(dtype=float)
    folds = time_series_folds(len(data), n_splits)
    out = pd.DataFrame(np.nan, index=names, columns=list(methods))
    for method in methods:
        r2 = np.full((len(folds), len(names)), np.nan)
        for f, (tr, te) in enumerate(folds):
            fit = fit_ordered_sem(data.iloc[tr], order, method, **kw)
            for m, j in enumerate(order):
                if m == 0:
                    continue
                parents = order[:m]
                pred = fit.intercept.iloc[j] + Z[te][:, parents] @ fit.B.to_numpy()[parents, j]
                sse = float(np.sum((Z[te, j] - pred) ** 2))
                sst = float(np.sum((Z[te, j] - Z[tr, j].mean()) ** 2))
                if sst <= 0.0:                       # y hằng trên fold kiểm tra: R^2 không xác định, bỏ qua fold
                    continue
                r2[f, j] = 1.0 - sse / sst
        with warnings.catch_warnings():              # cột của nút gốc toàn NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            out[method] = np.nanmean(r2, axis=0)
    out.loc[[names[j] for j in order[:1]]] = np.nan
    return out


def edge_metrics(B_hat: np.ndarray, B_true: np.ndarray, tol: float = 1e-8) -> dict[str, float]:
    r"""So $\hat B$ với $B$ thật (hàng = nguyên nhân): precision / recall / F1 của tập cạnh ($|B_{ij}| > $ ``tol``,
    bỏ đường chéo), ``mse`` $= \lVert\hat B - B\rVert_F^2/p^2$ và SHD (một cạnh bị đảo chiều tính là **một** lỗi).
    Quy ước $0/0 = 0$."""
    B_hat = np.asarray(B_hat, dtype=float)
    B_true = np.asarray(B_true, dtype=float)
    p = B_true.shape[0]
    off = ~np.eye(p, dtype=bool)
    e_hat = (np.abs(B_hat) > tol) & off
    e_true = (np.abs(B_true) > tol) & off
    tp = int((e_hat & e_true).sum())
    prec = tp / e_hat.sum() if e_hat.any() else 0.0
    rec = tp / e_true.sum() if e_true.any() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    diff = e_hat != e_true
    # cặp (i, j), i < j: số lỗi = 1 nếu hai ô khác nhau ở ít nhất một chiều (đảo chiều cũng chỉ tính 1)
    iu = np.triu_indices(p, k=1)
    shd = float(np.sum(diff[iu] | diff.T[iu]))
    mse = float(np.sum((B_hat - B_true) ** 2) / p ** 2)
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "mse": mse, "shd": shd}
