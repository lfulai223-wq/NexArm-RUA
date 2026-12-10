"""评测用的几个小样本统计量，只用标准库（这台机器没装 scipy；试验次数是十次量级，精确算法就够）。

用在 scripts/analyze_trials.py。写法的规矩在全局说明里：没到 p < 0.05 不说"显著"。
"""

from __future__ import annotations

from itertools import combinations
from math import comb


def binom_cdf(k: int, n: int, p: float) -> float:
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(0, k + 1))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """n 次里成功 k 次，成功率的精确（Clopper–Pearson）置信区间。n = 0 时是 (0, 1)。"""
    if n <= 0:
        return 0.0, 1.0
    if not 0 <= k <= n:
        raise ValueError(f"k = {k} 不在 0..{n}")

    def solve(f) -> float:              # f 在 [0, 1] 上从 False 变 True，找变的地方
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if f(mid) else (mid, hi)
        return (lo + hi) / 2

    low = 0.0 if k == 0 else solve(lambda p: 1 - binom_cdf(k - 1, n, p) >= alpha / 2)
    high = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p) <= alpha / 2)
    return low, high


def fisher_two_sided(a: int, n1: int, b: int, n2: int) -> float:
    """两组成功次数 a/n1 对 b/n2 的 Fisher 精确检验，双侧 p（把概率不超过观察到的那张表的都加起来）。"""
    if not (0 <= a <= n1 and 0 <= b <= n2):
        raise ValueError("成功次数超出了试验次数")
    total, succ = n1 + n2, a + b
    if total == 0:
        return 1.0

    def prob(x: int) -> float:
        return comb(n1, x) * comb(n2, succ - x) / comb(total, succ)

    p0 = prob(a)
    return min(1.0, sum(prob(x) for x in range(max(0, succ - n2), min(n1, succ) + 1) if prob(x) <= p0 * (1 + 1e-9)))


EXACT_MAX = 22          # 两组合起来不超过这么多个数时，把所有分法都列出来算（C(22, 11) ≈ 70 万）


def mann_whitney_exact(xs: list[float], ys: list[float]) -> dict:
    """两组数（例如耗时）谁普遍更大：Mann–Whitney U，双侧精确 p（并列的取平均秩，照样逐一列举）。
    返回 {u: xs 这边的 U, p, n1, n2}；两组合起来超过 EXACT_MAX 个就不算（p = None），不拿近似值顶上。"""
    n1, n2 = len(xs), len(ys)
    if not n1 or not n2:
        return dict(u=None, p=None, n1=n1, n2=n2)
    allv = sorted([*xs, *ys])
    rank_of: dict[float, float] = {}
    i = 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j] == allv[i]:
            j += 1
        rank_of[allv[i]] = (i + 1 + j) / 2
        i = j
    ranks = [rank_of[v] for v in [*xs, *ys]]
    mean_u = n1 * n2 / 2

    def u_of(idx) -> float:
        return sum(ranks[k] for k in idx) - n1 * (n1 + 1) / 2

    u = u_of(range(n1))
    if n1 + n2 > EXACT_MAX:
        return dict(u=u, p=None, n1=n1, n2=n2)
    dev = abs(u - mean_u)
    hits = total = 0
    for idx in combinations(range(n1 + n2), n1):
        total += 1
        hits += abs(u_of(idx) - mean_u) >= dev - 1e-9
    return dict(u=u, p=hits / total, n1=n1, n2=n2)


def quantiles(xs: list[float]) -> dict | None:
    """中位数、四分位（线性插值）、最小、最大。没有数就是 None。"""
    if not xs:
        return None
    s = sorted(xs)

    def q(f: float) -> float:
        pos = f * (len(s) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(s) - 1)
        return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 2)

    return dict(n=len(s), median=q(0.5), q1=q(0.25), q3=q(0.75), min=round(s[0], 2), max=round(s[-1], 2))
