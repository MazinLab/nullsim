"""Dense BFGS with an O(n^2) symmetric rank-two inverse-Hessian update.

``scipy.optimize.minimize(method="BFGS")`` forms each inverse-Hessian update
as two dense ``n x n`` matrix products, O(n^3): 2 to 3 ms per iteration at the
576 phases of a 24-mode Clements mesh, comparable to the objective itself.
The same update is a symmetric rank-two correction,

    H+ = H + u s^T + s u^T,  u = (rho^2 y^T H y + rho) s / 2 - rho H y,

which BLAS ``dsyr2`` applies in O(n^2) on the upper triangle (``dsymv`` gives
``H g``). Everything else is scipy's ``_minimize_bfgs`` for a fused
``(f, grad)`` objective: the same Wolfe line search, step rules, termination
tests, and messages, so the iterates agree with scipy's to rounding.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import blas
from scipy.optimize import OptimizeResult, minimize

FunAndGrad = Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]]


def minimize_bfgs(
    fun: FunAndGrad,
    x0: NDArray[np.float64],
    *,
    maxiter: int,
    callback: Callable[..., Any] | None = None,
    implementation: str = "blas",
    gtol: float = 1.0e-5,
    c1: float = 1.0e-4,
    c2: float = 0.9,
) -> OptimizeResult:
    """Minimize ``fun`` (returning ``(f, grad)``) by BFGS from ``x0``.

    ``implementation="scipy"`` calls ``scipy.optimize.minimize`` instead, for
    comparison. ``callback`` is called as ``callback(intermediate_result=r)``
    after each iteration, with ``r.x`` and ``r.fun`` (scipy's new-style
    callback, so both implementations accept it).
    """

    if implementation == "scipy":
        return minimize(
            fun,
            x0,
            jac=True,
            method="BFGS",
            options={"maxiter": int(maxiter), "gtol": gtol, "c1": c1, "c2": c2},
            callback=callback,
        )
    if implementation != "blas":
        raise ValueError(f"Unknown BFGS implementation {implementation!r}.")
    # Private scipy names (checked against scipy 1.18), loaded only on this
    # path so the "scipy" comparison path survives a scipy that moves them.
    from scipy.optimize._optimize import (
        _LineSearchError,
        _line_search_wolfe12,
        _status_message,
        vecnorm,
    )

    # scipy's ScalarFunction evaluates the fused objective once per new x and
    # serves f and grad from that evaluation.
    last: dict[str, Any] = {"x": None}
    nfev = [0]

    def _evaluate(x: NDArray[np.float64]) -> None:
        if last["x"] is None or not np.array_equal(last["x"], x):
            f, g = fun(x)
            nfev[0] += 1
            last.update(x=np.array(x, dtype=np.float64), f=float(f), g=np.asarray(g, dtype=np.float64))

    def f(x: NDArray[np.float64]) -> float:
        _evaluate(x)
        return last["f"]

    def fprime(x: NDArray[np.float64]) -> NDArray[np.float64]:
        _evaluate(x)
        return last["g"]

    xk = np.asarray(x0, dtype=np.float64).flatten()
    old_fval = f(xk)
    gfk = fprime(xk)
    hk = np.asfortranarray(np.eye(xk.size))  # upper triangle is authoritative
    old_old_fval = old_fval + np.linalg.norm(gfk) / 2.0
    k = 0
    warnflag = 0
    callback_stopped = False
    gnorm = vecnorm(gfk, ord=np.inf)
    while gnorm > gtol and k < maxiter:
        pk = -blas.dsymv(1.0, hk, gfk, lower=0)
        try:
            alpha_k, _fc, _gc, old_fval, old_old_fval, gfkp1 = _line_search_wolfe12(
                f, fprime, xk, pk, gfk, old_fval, old_old_fval,
                amin=1.0e-100, amax=1.0e100, c1=c1, c2=c2,
            )
        except _LineSearchError:
            warnflag = 2
            break
        sk = alpha_k * pk
        xk = xk + sk
        if gfkp1 is None:
            gfkp1 = fprime(xk)
        yk = gfkp1 - gfk
        gfk = gfkp1
        k += 1
        if callback is not None:
            try:
                callback(intermediate_result=OptimizeResult(x=xk, fun=old_fval))
            except StopIteration:
                callback_stopped = True
                break
        gnorm = vecnorm(gfk, ord=np.inf)
        if gnorm <= gtol:
            break
        if alpha_k * vecnorm(pk) <= 0.0:  # scipy's xrtol test at xrtol = 0
            break
        if not np.isfinite(old_fval):
            warnflag = 2
            break
        rhok_inv = float(np.dot(yk, sk))
        rhok = 1000.0 if rhok_inv == 0.0 else 1.0 / rhok_inv
        hy = blas.dsymv(1.0, hk, yk, lower=0)
        u = 0.5 * (rhok * rhok * float(np.dot(yk, hy)) + rhok) * sk - rhok * hy
        hk = blas.dsyr2(1.0, u, sk, a=hk, lower=0, overwrite_a=1)

    if warnflag == 2:
        message = _status_message["pr_loss"]
    elif k >= maxiter:
        warnflag = 1
        message = _status_message["maxiter"]
    elif np.isnan(gnorm) or np.isnan(old_fval) or np.isnan(xk).any():
        warnflag = 3
        message = _status_message["nan"]
    else:
        message = _status_message["success"]
    if callback_stopped:  # as scipy.optimize.minimize reports it
        warnflag = 99
        message = "`callback` raised `StopIteration`."
    upper = np.triu(hk)
    return OptimizeResult(
        fun=old_fval,
        jac=gfk,
        hess_inv=upper + np.triu(hk, 1).T,
        nfev=nfev[0],
        njev=nfev[0],
        status=warnflag,
        success=warnflag == 0,
        message=message,
        x=xk,
        nit=k,
    )


__all__ = ["minimize_bfgs"]
