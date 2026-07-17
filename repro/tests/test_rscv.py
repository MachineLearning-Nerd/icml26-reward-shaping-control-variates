#!/usr/bin/env python3
"""Exact-identity tests for reward-shaping control variates (potpaozpjv)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import rscv as rs


def mdp(seed=0, nS=3, nA=2, T=3, sparsity=0.15):
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(nS), size=(nS, nA))
    mu = rng.dirichlet(np.ones(nA), size=nS); mu /= mu.sum(1, keepdims=True)
    pi = rng.dirichlet(np.ones(nA) * 1.5, size=nS); pi /= pi.sum(1, keepdims=True)
    p0 = rng.dirichlet(np.ones(nS)); p0 /= p0.sum()
    r = np.zeros((nS, nA, nS))
    for _ in range(max(1, int(sparsity * nS * nA * nS))):
        r[rng.integers(nS), rng.integers(nA), rng.integers(nS)] = rng.standard_normal()
    Phi = rng.standard_normal(nS)
    return dict(nS=nS, nA=nA, T=T, P=P.tolist(), mu=mu.tolist(), pi=pi.tolist(),
                p0=p0.tolist(), r=r.tolist(), gamma=0.9, Phi=Phi.tolist())


def test_shaping_cv_is_zero_mean():
    """E_mu[C_Phi] == 0 (the Phi(s_0) prefix + boundary makes it telescope to zero)."""
    for seed in range(6):
        m = mdp(seed=seed)
        mom = rs.exact_moments(m["nS"], m["nA"], m["T"], m["P"], m["mu"], m["pi"], m["p0"], m["r"], m["gamma"], m["Phi"])
        assert abs(mom["EC"]) < 1e-12


def test_optimal_lambda_universal_variance_reduction():
    """Var(Y - lambda* C) = Var(Y) - Cov^2/Var(C) <= Var(Y), two methods agree."""
    for seed in range(6):
        m = mdp(seed=seed)
        mom = rs.exact_moments(m["nS"], m["nA"], m["T"], m["P"], m["mu"], m["pi"], m["p0"], m["r"], m["gamma"], m["Phi"])
        lam = mom["Cov"] / mom["VarC"]
        direct = float(np.sum(mom["probs"] * (mom["Y"] - lam * mom["C"]) ** 2)) - (mom["EY"] - lam * mom["EC"]) ** 2
        closed = mom["VarY"] - mom["Cov"] ** 2 / mom["VarC"]
        assert abs(direct - closed) < 1e-9
        assert direct <= mom["VarY"] * (1 + 1e-9)


def test_nonpotential_shaping_breaks_unbiasedness():
    """A non-potential shaping Psi(s,a) does NOT have zero mean (negative control)."""
    m = mdp(seed=0)
    rng = np.random.default_rng(99)
    Psi = rng.standard_normal((m["nS"], m["nA"])).tolist()
    mom = rs.exact_moments(m["nS"], m["nA"], m["T"], m["P"], m["mu"], m["pi"], m["p0"], m["r"], m["gamma"], Psi,
                           cv_fn=rs.nonpotential_cv)
    assert abs(mom["EC"]) > 1e-6


def test_shaping_cv_expands_subspace():
    """Combined (Q-CV + shaping-CV) strictly reduces variance beyond Q-only (rank 1->2)."""
    def value_cv(traj, pom, V, gamma):
        T = (len(traj) - 1) // 2
        s = [traj[2 * t] for t in range(T + 1)]; a = [traj[2 * t + 1] for t in range(T)]
        C = 0.0; cum = 1.0
        for t in range(T):
            cum *= pom[s[t]][a[t]]; C += (gamma ** t) * cum * (gamma * V[s[t + 1]] - V[s[t]])
        return C
    m = mdp(seed=1, sparsity=0.12)
    nS, nA, T, g = m["nS"], m["nA"], m["T"], m["gamma"]
    pom = [[m["pi"][s][a] / m["mu"][s][a] for a in range(nA)] for s in range(nS)]
    V = np.random.default_rng(7).standard_normal(nS)
    probs, Y, CQ, CPhi = [], [], [], []
    for traj in rs.enumerate_trajectories(nS, nA, T):
        p = rs.traj_prob_mu(traj, m["P"], m["mu"], m["p0"])
        if p <= 0: continue
        probs.append(p); Y.append(rs.pdis_return(traj, m["P"], pom, m["r"], g))
        CQ.append(value_cv(traj, pom, V, g)); CPhi.append(rs.shaping_cv(traj, pom, m["Phi"], g))
    probs, Y, CQ, CPhi = map(np.array, (probs, Y, CQ, CPhi))
    E = lambda x: float(np.sum(probs * x))
    sred = (E(Y*CQ)-E(Y)*E(CQ))**2 / (E(CQ*CQ)-E(CQ)**2)
    c = np.array([E(Y*CQ)-E(Y)*E(CQ), E(Y*CPhi)-E(Y)*E(CPhi)])
    Sig = np.array([[E(CQ*CQ)-E(CQ)**2, E(CQ*CPhi)-E(CQ)*E(CPhi)],
                    [E(CQ*CPhi)-E(CQ)*E(CPhi), E(CPhi*CPhi)-E(CPhi)**2]])
    cred = float(c @ np.linalg.solve(Sig + 1e-15*np.eye(2), c))
    assert cred > sred
    assert np.linalg.matrix_rank(np.stack([CQ, CPhi], axis=1)) == 2


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
