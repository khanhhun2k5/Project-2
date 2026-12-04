r"""Mô phỏng SCM tuyến tính đuôi nặng (port ``causalXtreme::simulate_data``) và các kịch bản
vi phạm giả định của EASE dùng cho thí nghiệm có đáp án biết trước.

Quy ước: ``dag[i, j] = 1`` nghĩa là $i \to j$; ``adj[i, j]`` là hệ số cạnh; dữ liệu sinh theo
$X = \varepsilon (I - A)^{-1}$ (mỗi hàng là một quan sát), tức $X_j = \sum_i A_{ij} X_i + \varepsilon_j$.

Vì dự án chỉ dùng hệ số đuôi nhân quả bên trái $\Gamma^L$ (Định lý 1 của bài báo cần hệ số dương),
hệ số cạnh mặc định lấy đều trên $[0.1, 0.9]$ (``POSITIVE_COEFFS``). Bản R lấy đều trên
$[-0.9, -0.1] \cup [0.1, 0.9]$ vì dùng $\Psi$ hai đuôi.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ease import compute_caus_order

POSITIVE_COEFFS = True      # hệ số cạnh dương (yêu cầu của Gamma^L); False = như causalXtreme


# ---------------------------------------------------------------------------
# Port các hàm sinh của causalXtreme
# ---------------------------------------------------------------------------

def random_dag(p: int, prob_connect: float, rng: np.random.Generator,
               caus_order: np.ndarray | None = None) -> np.ndarray:
    """DAG ngẫu nhiên: mỗi cặp (trước, sau) trong thứ tự nhân quả nối với xác suất ``prob_connect``."""
    if p < 1:
        raise ValueError(r"p phải >= 1")
    order = rng.permutation(p) if caus_order is None else np.asarray(caus_order)
    if order.size != p:
        raise ValueError("Độ dài caus_order khác p")
    dag = np.zeros((p, p), dtype=int)
    for i in range(p - 1):
        later = order[i + 1:]
        dag[order[i], later[rng.random(later.size) < prob_connect]] = 1
    return dag


def sample_uniform_mirror(size: int, low: float, high: float, rng: np.random.Generator) -> np.ndarray:
    r"""Đều trên [-high, -low] $\cup$ [low, high] (``sample_uniform(mirror = TRUE)``)."""
    if not 0 < low < high:
        raise ValueError("Cần 0 < low < high")
    mag = rng.uniform(low, high, size)
    return np.where(rng.random(size) < 0.5, -mag, mag)


def random_coeff(dag: np.ndarray, rng: np.random.Generator, low: float = 0.1, high: float = 0.9,
                 two_intervals: bool | None = None) -> np.ndarray:
    r"""Hệ số cạnh: đều trên $[low, high]$ (mặc định, ``POSITIVE_COEFFS``) hoặc thêm đoạn đối xứng âm."""
    if two_intervals is None:
        two_intervals = not POSITIVE_COEFFS
    adj = np.zeros(dag.shape, dtype=float)
    m = int(dag.sum())
    adj[dag == 1] = (sample_uniform_mirror(m, low, high, rng) if two_intervals
                     else rng.uniform(low, high, m))
    return adj


def add_random_confounders(dag: np.ndarray, prob_confound: float,
                           rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Thêm nút ẩn là cha chung của các cặp nút được chọn ngẫu nhiên (mỗi cặp một nút ẩn)."""
    p = dag.shape[0]
    pairs = np.argwhere(np.triu(np.ones((p, p), dtype=bool), k=1))
    n_conf = rng.binomial(pairs.shape[0], prob_confound)
    if n_conf == 0:
        return dag.copy(), np.array([], dtype=int)
    chosen = pairs[rng.choice(pairs.shape[0], n_conf, replace=False)]
    big = np.zeros((p + n_conf, p + n_conf), dtype=int)
    big[:p, :p] = dag
    for h, (a, b) in enumerate(chosen):
        big[p + h, [a, b]] = 1
    return big, np.arange(p, p + n_conf)


def simulate_noise(n: int, p: int, rng: np.random.Generator, distr: str = "student_t",
                   tail_index: float | np.ndarray = 1.5) -> np.ndarray:
    """Nhiễu độc lập: Student-t(df = tail_index) / chuẩn / log-chuẩn. ``tail_index`` có thể theo cột."""
    if distr == "student_t":
        df = np.broadcast_to(np.asarray(tail_index, dtype=float), (p,))
        return rng.standard_t(df, size=(n, p))
    if distr == "gaussian":
        return rng.standard_normal((n, p))
    if distr == "log_normal":
        return rng.lognormal(size=(n, p))
    raise ValueError(f"distr không hợp lệ: {distr}")


def broken_hockeystick(v: np.ndarray, q_low: float = 0.05, q_high: float = 0.95) -> np.ndarray:
    """Hàm phi tuyến của causalXtreme: đặt 0 cho phần thân, giữ nguyên hai đuôi."""
    n = v.size
    r = np.argsort(np.argsort(v, kind="stable"), kind="stable") + 1
    out = v.copy()
    out[(r > np.floor(n * q_low)) & (r <= np.ceil(n * q_high))] = 0.0
    return out


def linear_scm(adj: np.ndarray, noise: np.ndarray) -> np.ndarray:
    p = adj.shape[0]
    return np.linalg.solve((np.eye(p) - adj).T, noise.T).T


def nonlinear_scm(adj: np.ndarray, noise: np.ndarray) -> np.ndarray:
    n, p = noise.shape
    data = np.zeros((n, p))
    transf = np.zeros((n, p))
    for i in compute_caus_order((adj != 0).astype(int)):
        data[:, i] = transf @ adj[:, i] + noise[:, i]
        transf[:, i] = broken_hockeystick(data[:, i])
    return data


def garch_volatility(n: int, rng: np.random.Generator, omega: float = 0.02, a: float = 0.08,
                     b: float = 0.90, burn: int = 500) -> tuple[np.ndarray, np.ndarray]:
    r"""GARCH(1,1) với đổi mới chuẩn: trả ($\sigma_t$, z_t). Chuỗi $\varepsilon_t$ = $\sigma_t$ z_t có đuôi lũy thừa."""
    if a + b >= 1:
        raise ValueError("Cần a + b < 1 (dừng hiệp phương sai)")
    z = rng.standard_normal(n + burn)
    sig2 = np.empty(n + burn)
    sig2[0] = omega / (1 - a - b)
    for t in range(1, n + burn):
        sig2[t] = omega + a * (sig2[t - 1] * z[t - 1] ** 2) + b * sig2[t - 1]
    return np.sqrt(sig2[burn:]), z[burn:]


# ---------------------------------------------------------------------------
# Kịch bản thí nghiệm
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Scenario:
    """Một kịch bản mô phỏng: tên, giả định bị vi phạm, mô tả."""

    name: str
    violated: str
    description: str


SCENARIOS: dict[str, Scenario] = {s.name: s for s in (
    Scenario("baseline", "—", r"Mọi giả định thoả: SCM tuyến tính, nhiễu $t(\alpha)$ độc lập, i.i.d."),
    Scenario("gaussian", "A1 đuôi nặng", "Nhiễu chuẩn (đuôi nhẹ, không biến thiên chính quy)"),
    Scenario("unequal_alpha", "A2 cùng chỉ số đuôi", r"Nửa số nhiễu $t(\alpha)$, nửa còn lại $t(2.5\alpha)$"),
    Scenario("clipped", "A1 cắt cụt (biến bị chặn)",
             "Cắt mỗi biến tại phân vị 1% và 99%: đuôi bị chặn, có hoà ở đuôi"),
    Scenario("hidden_confounders", "A4 không có biến ẩn",
             r"Thêm nút ẩn là cha chung của các cặp ngẫu nhiên (như causalXtreme, xác suất 2/(3(p-1)))"),
    Scenario("market_factor", "A4 không có biến ẩn",
             r"Một nhân tố thị trường ẩn $t(\alpha)$ tác động lên mọi biến với hệ số U(0.5, 1)"),
    Scenario("garch_indep", "A5 i.i.d. theo thời gian",
             "Mỗi nhiễu là GARCH(1,1) riêng (cụm biến động, cực trị theo cụm)"),
    Scenario("garch_common", "A3/A5 nhiễu độc lập + i.i.d.",
             "Mọi nhiễu chung một quá trình biến động GARCH(1,1) — cực trị đồng thời"),
    Scenario("nonlinear", "A6 tuyến tính", "SCM phi tuyến dạng 'broken hockey-stick' của causalXtreme"),
)}


@dataclass
class SimulatedData:
    r"""``censored``: mặt nạ $n \times p$ các giá trị bị cắt cụt ở thang gốc (None nếu không cắt)."""

    data: np.ndarray
    dag: np.ndarray
    scenario: str
    meta: dict[str, float] = field(default_factory=dict)
    censored: np.ndarray | None = None


def simulate_scenario(name: str, n: int, p: int, rng: np.random.Generator, alpha: float = 3.0,
                      prob_connect: float | None = None, clip_prob: float = 0.01) -> SimulatedData:
    """Sinh một bộ dữ liệu theo kịch bản ``name`` (xem ``SCENARIOS``). ``dag`` chỉ gồm biến quan sát."""
    if name not in SCENARIOS:
        raise ValueError(f"Kịch bản không tồn tại: {name}")
    prob_connect = min(1.0, 2.0 / (p - 1)) if prob_connect is None else prob_connect
    dag = random_dag(p, prob_connect, rng)
    n_gen = n

    if name == "hidden_confounders":
        big, hidden = add_random_confounders(dag, 2.0 / (3.0 * (p - 1)), rng)
        adj = random_coeff(big, rng)
        x = linear_scm(adj, simulate_noise(n_gen, big.shape[0], rng, "student_t", alpha))
        return SimulatedData(np.delete(x, hidden, axis=1), dag, name, {"n_hidden": float(hidden.size)})

    adj = random_coeff(dag, rng)
    if name == "gaussian":
        noise = simulate_noise(n_gen, p, rng, "gaussian")
    elif name == "unequal_alpha":
        df = np.where(np.arange(p) % 2 == 0, alpha, 2.5 * alpha)
        noise = simulate_noise(n_gen, p, rng, "student_t", rng.permutation(df))
    elif name == "market_factor":
        factor = rng.standard_t(alpha, size=(n_gen, 1))
        noise = simulate_noise(n_gen, p, rng, "student_t", alpha) + factor * rng.uniform(0.5, 1, p)
    elif name == "garch_indep":
        noise = np.column_stack([np.prod(garch_volatility(n_gen, rng), axis=0) for _ in range(p)])
    elif name == "garch_common":
        sigma, _ = garch_volatility(n_gen, rng)
        noise = sigma[:, None] * rng.standard_normal((n_gen, p))
    else:  # baseline, clipped, nonlinear
        noise = simulate_noise(n_gen, p, rng, "student_t", alpha)

    x = nonlinear_scm(adj, noise) if name == "nonlinear" else linear_scm(adj, noise)
    censored = None
    if name == "clipped":
        lo, hi = np.quantile(x, [clip_prob, 1 - clip_prob], axis=0)
        x = np.clip(x, lo, hi)
        censored = (x <= lo) | (x >= hi)
    return SimulatedData(x, dag, name, censored=censored)


# ---------------------------------------------------------------------------
# SCM + GARCH + kiểm duyệt (có đáp án) cho Monte Carlo của CGEASE
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CensoredScmSample:
    r"""Mẫu mô phỏng $X^* = \sigma \odot Z$ (tiềm ẩn) bị chặn thành $X$ (quan sát).

    ``b_true``: hệ số của $Z$ sau chuẩn hoá phương sai (hàng = nguyên nhân); ``censored``: mặt nạ $n \times p$."""

    x_obs: np.ndarray
    x_latent: np.ndarray
    z: np.ndarray
    sigma: np.ndarray
    dag: np.ndarray
    b_true: np.ndarray
    censored: np.ndarray


def garch_scale_paths(z: np.ndarray, rng: np.random.Generator, a_range: tuple[float, float],
                      b_range: tuple[float, float], target_vol: float, burn: int) -> np.ndarray:
    r"""Đường độ lệch chuẩn có điều kiện $\sigma_{jt}$ của GARCH(1,1) điều khiển bởi $Z$ cho trước.

    $\sigma^2_{jt} = \omega_j + a_j\sigma^2_{j,t-1}Z^2_{j,t-1} + b_j\sigma^2_{j,t-1}$ với $a_j \sim U(\text{a\_range})$,
    $b_j \sim U(\text{b\_range})$ (cắt để $a_j + b_j \le 0.995$), $\omega_j = v(1 - a_j - b_j)$,
    $v = \text{target\_vol}^2$ (phương sai vô điều kiện khi $E Z^2 = 1$). ``z`` có $n + \text{burn}$ hàng; trả về
    $\sigma$ của $n$ hàng sau ``burn`` hàng đầu."""
    z = np.asarray(z, dtype=float)
    total, p = z.shape
    if not 0 <= burn < total:
        raise ValueError("burn phải thuộc [0, số hàng của z)")
    a = rng.uniform(*a_range, size=p)
    b = np.minimum(rng.uniform(*b_range, size=p), 0.995 - a)
    v = target_vol ** 2
    omega = v * (1.0 - a - b)
    sig2 = np.empty((total, p))
    sig2[0] = v
    for t in range(1, total):
        sig2[t] = omega + (a * z[t - 1] ** 2 + b) * sig2[t - 1]
    return np.sqrt(sig2[burn:])


def simulate_censored_garch_scm(n: int, p: int, rng: np.random.Generator, noise_df: float = 3.0,
                                prob_connect: float = 0.3, coef: tuple[float, float] = (0.1, 0.9),
                                positive: bool = True,
                                garch: tuple[tuple[float, float], tuple[float, float]] = ((0.05, 0.12), (0.82, 0.90)),
                                target_vol: float = 0.02,
                                limits: tuple[float, float] | None = None) -> CensoredScmSample:
    r"""SCM tuyến tính nhiễu $t_\nu$ $\to$ chuẩn hoá phương sai $\to$ nhân với GARCH(1,1) $\to$ chặn tại ``limits``.

    $Z^\circ = \varepsilon(I-B)^{-1}$, $d_j^2 = \frac{\nu}{\nu-2}\sum_h A_{hj}^2$, $Z = Z^\circ D^{-1}$ và
    $B^{\text{true}}_{ij} = B_{ij}d_i/d_j$; $X^* = \sigma\odot Z$; $X = \operatorname{clip}(X^*, \text{lo}, \text{hi})$
    (``limits=None``: không kiểm duyệt). Cần $\nu > 2$ và $p \ge 2$."""
    if noise_df <= 2:
        raise ValueError("noise_df phải > 2 (cần phương sai hữu hạn để chuẩn hoá)")
    if p < 2:
        raise ValueError("p phải >= 2")
    if limits is not None and not limits[0] < limits[1]:
        raise ValueError("limits phải có dạng (lo, hi) với lo < hi")
    burn = 500
    dag = random_dag(p, prob_connect, rng)
    B = random_coeff(dag, rng, coef[0], coef[1], two_intervals=not positive)
    eps = simulate_noise(n + burn, p, rng, "student_t", noise_df)
    z0 = linear_scm(B, eps)
    A = np.linalg.inv(np.eye(p) - B)
    d = np.sqrt(noise_df / (noise_df - 2.0) * np.sum(A ** 2, axis=0))
    z = z0 / d
    b_true = B * d[:, None] / d[None, :]
    sigma = garch_scale_paths(z, rng, garch[0], garch[1], target_vol, burn)
    z = z[burn:]
    x_latent = sigma * z
    if limits is None:
        x_obs, censored = x_latent.copy(), np.zeros(x_latent.shape, dtype=bool)
    else:
        x_obs = np.clip(x_latent, limits[0], limits[1])
        censored = (x_latent <= limits[0]) | (x_latent >= limits[1])
    return CensoredScmSample(x_obs=x_obs, x_latent=x_latent, z=z, sigma=sigma, dag=dag, b_true=b_true,
                             censored=censored)
