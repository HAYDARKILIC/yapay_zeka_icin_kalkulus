"""Forward-mode automatic differentiation via dual numbers.

A dual number is a + b*eps where eps != 0 but eps**2 = 0. Feeding x + 1*eps
through an analytic f yields f(x) + f'(x)*eps, so the eps-coefficient *is* the
derivative -- exactly, with no step size and no cancellation.
"""
import numpy as np


class Dual:
    """Dual number a + b*eps with eps**2 = 0. `val` = value, `der` = derivative."""

    __slots__ = ("val", "der")

    def __init__(self, val, der=0.0):
        self.val = val
        self.der = der

    # ---- arithmetic (each rule is a calculus identity) ----
    def __add__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.val + o.val, self.der + o.der)

    __radd__ = __add__

    def __sub__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.val - o.val, self.der - o.der)

    def __rsub__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return o - self

    def __mul__(self, o):  # product rule
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.val * o.val, self.der * o.val + self.val * o.der)

    __rmul__ = __mul__

    def __truediv__(self, o):  # quotient rule
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.val / o.val,
                    (self.der * o.val - self.val * o.der) / o.val ** 2)

    def __rtruediv__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return o / self

    def __pow__(self, p):  # power rule (constant exponent)
        return Dual(self.val ** p, p * self.val ** (p - 1) * self.der)

    def __neg__(self):
        return Dual(-self.val, -self.der)

    def __repr__(self):
        return f"Dual(val={self.val:.6f}, der={self.der:.6f})"


# ---- elementary functions (chain rule baked in) ----
def sin(x):
    return Dual(np.sin(x.val), np.cos(x.val) * x.der)


def cos(x):
    return Dual(np.cos(x.val), -np.sin(x.val) * x.der)


def exp(x):
    e = np.exp(x.val)
    return Dual(e, e * x.der)


def log(x):
    return Dual(np.log(x.val), x.der / x.val)


def tanh(x):
    t = np.tanh(x.val)
    return Dual(t, (1 - t ** 2) * x.der)


def sqrt(x):
    s = np.sqrt(x.val)
    return Dual(s, x.der / (2 * s))


def derivative(f, x0):
    """Tek ileri gecisle skaler f'nin x0'daki tam birinci turevi."""
    return f(Dual(x0, 1.0)).der


def jacobian(F, x):
    """F: R^n -> R^m icin her seferinde bir girdi tohumlayarak Jacobian (m x n)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    cols = []
    for i in range(n):
        seed = [Dual(x[j], 1.0 if j == i else 0.0) for j in range(n)]
        y = F(seed)
        cols.append(np.array([yi.der for yi in y]))
    return np.stack(cols, axis=1)
