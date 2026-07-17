#!/usr/bin/env python3
"""Clean-room reward-shaping control variates for off-policy evaluation (OPE)
under sparse rewards (ICML 2026, "Reward Shaping Control Variates for OPE Under
Sparse Rewards"; OpenReview potpaozpjv).

Core objects (clean-room, exact enumeration over finite-horizon MDP trajectories):
  - PDIS return  Y(traj) = sum_{t=0}^{T-1} gamma^t * rho_{0:t} * r_t,
        rho_{0:t} = prod_{k<=t} pi(a_k|s_k)/mu(a_k|s_k)   (cumulative importance ratio)
  - Reward-shaping control variate (Lemma 4.2):
        C_Phi(traj) = Phi(s_0) + sum_{t=0}^{T-1} gamma^t * rho_{0:t} * [gamma*Phi(s_{t+1}) - Phi(s_t)]
        with boundary Phi(s_T) = 0.
    The Phi(s_0) prefix plus the boundary makes the inner sum telescope to -Phi(s_0)
    in expectation (policy-independent s_0), so E_mu[C_Phi] = 0 EXACTLY (unbiased CV).

Exact identities verified here (C1, Theorem 4.3 / Lemma 4.2):
  (i)   E_mu[C_Phi] == 0          (zero-mean CV -> shaped estimator Y - lambda*C is unbiased)
  (ii)  Var(Y - lambda* C) = Var(Y) - Cov(Y,C)^2 / Var(C)  with lambda* = Cov(Y,C)/Var(C)
        => Var(shaped) <= Var(Y)   (universal variance reduction, equality iff Cov=0)
"""
from __future__ import annotations
import itertools
import numpy as np


def enumerate_trajectories(S, A, T):
    """All state-action trajectories (s_0,a_0,s_1,...,s_{T-1},a_{T-1},s_T): |S|*(|A|*|S|)^T."""
    segs = [list(range(S))] + [list(range(A)), list(range(S))] * T
    for traj in itertools.product(*segs):
        yield traj  # length 2T+1: s0,a0,s1,a1,...,sT


def traj_prob_mu(traj, P, mu, p0):
    """Probability of trajectory under behavior policy mu."""
    T = (len(traj) - 1) // 2
    s = [traj[2 * t] for t in range(T + 1)]
    a = [traj[2 * t + 1] for t in range(T)]
    p = p0[s[0]]
    for t in range(T):
        p *= mu[s[t]][a[t]] * P[s[t]][a[t]][s[t + 1]]
    return p


def pdis_return(traj, P, pi_over_mu, r, gamma):
    """Y = sum_t gamma^t rho_{0:t} r_t  (per-decision IS return). pi_over_mu[s][a]=pi(a|s)/mu(a|s)."""
    T = (len(traj) - 1) // 2
    s = [traj[2 * t] for t in range(T + 1)]
    a = [traj[2 * t + 1] for t in range(T)]
    Y = 0.0; cum = 1.0
    for t in range(T):
        cum *= pi_over_mu[s[t]][a[t]]
        Y += (gamma ** t) * cum * r[s[t]][a[t]][s[t + 1]]
    return Y


def shaping_cv(traj, pi_over_mu, Phi, gamma):
    """C_Phi = Phi(s_0) + sum_t gamma^t rho_{0:t}[gamma Phi(s_{t+1}) - Phi(s_t)], boundary Phi(s_T)=0."""
    T = (len(traj) - 1) // 2
    s = [traj[2 * t] for t in range(T + 1)]
    a = [traj[2 * t + 1] for t in range(T)]
    PhiT = [Phi[s[t]] for t in range(T + 1)]
    PhiT[-1] = 0.0  # boundary Phi(s_T) = 0
    C = PhiT[0]; cum = 1.0
    for t in range(T):
        cum *= pi_over_mu[s[t]][a[t]]
        C += (gamma ** t) * cum * (gamma * PhiT[t + 1] - PhiT[t])
    return C


def nonpotential_cv(traj, pi_over_mu, Psi, gamma):
    """NEGATIVE CONTROL: a NON-potential shaping Psi(s,a) (depends on action) breaks telescoping."""
    T = (len(traj) - 1) // 2
    s = [traj[2 * t] for t in range(T + 1)]
    a = [traj[2 * t + 1] for t in range(T)]
    PsiT = [Psi[s[t]][a[t]] for t in range(T)] + [0.0]
    C = PsiT[0]; cum = 1.0
    for t in range(T):
        cum *= pi_over_mu[s[t]][a[t]]
        C += (gamma ** t) * cum * (gamma * PsiT[t + 1] - PsiT[t])
    return C


def exact_moments(S, A, T, P, mu, pi, p0, r, gamma, Phi, cv_fn=None):
    """Enumerate all trajectories; return arrays of (prob, Y, C) and moments. cv_fn defaults to shaping_cv."""
    pi_over_mu = [[pi[s][a] / mu[s][a] for a in range(A)] for s in range(S)]
    probs, ys, cs = [], [], []
    for traj in enumerate_trajectories(S, A, T):
        p = traj_prob_mu(traj, P, mu, p0)
        if p <= 0:
            continue
        Y = pdis_return(traj, P, pi_over_mu, r, gamma)
        C = (shaping_cv(traj, pi_over_mu, Phi, gamma) if cv_fn is None else cv_fn(traj, pi_over_mu, Phi, gamma))
        probs.append(p); ys.append(Y); cs.append(C)
    probs = np.array(probs); ys = np.array(ys); cs = np.array(cs)
    EY = float(np.sum(probs * ys)); EC = float(np.sum(probs * cs))
    VarY = float(np.sum(probs * ys * ys)) - EY * EY
    VarC = float(np.sum(probs * cs * cs)) - EC * EC
    Cov = float(np.sum(probs * ys * cs)) - EY * EC
    return dict(probs=probs, Y=ys, C=cs, EY=EY, EC=EC, VarY=VarY, VarC=VarC, Cov=Cov)
