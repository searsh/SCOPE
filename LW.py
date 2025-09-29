import numpy as np

from numpy import matlib as mtl

def LW_Linear_Estimator(Sigma_hat, data_set, sample_size):
    p = len(Sigma_hat)
    n = sample_size

    m_n = np.trace(Sigma_hat)/p
    d_n2 = np.linalg.norm(Sigma_hat-m_n*np.identity(p))**2
    b_n2 = 0
    for i in range(sample_size):
        b_n2 += np.linalg.norm(np.outer(data_set[i], data_set[i]) - Sigma_hat)**2/n**2
    b_n2 = min(b_n2, d_n2)
    a_n2 = d_n2 - b_n2

    return b_n2/d_n2*m_n*np.identity(p) + a_n2/d_n2*Sigma_hat

def LW_nl_shrinkage(Sigma_hat, sample_size):
    N = sample_size
    p = len(Sigma_hat)
    sample_cov = Sigma_hat
    values, vectors = np.linalg.eig(sample_cov)
    sort_idx = np.argsort(values)
    values = values[sort_idx]
    vectors = vectors[:, sort_idx]
    values = np.real(values[np.maximum(0, p - N):])
    vectors = np.real(vectors)
    L = mtl.repmat(values[..., np.newaxis], 1, np.minimum(N, p))
    h = N**(-1 / 3)
    H = h * L.T
    x = (L - L.T) / H
    f_tilde = 3 / (4 * np.sqrt(5)) * np.mean(np.maximum(1 - x**2 / 5, 0) / H, 1)
    Hftemp = -3 / (10 * np.pi) * x + 3 / (4 * np.sqrt(5) * np.pi) * (1 - x**2 / 5) * np.log(np.abs((np.sqrt(5) - x) / (np.sqrt(5) + x)))
    np.putmask(Hftemp, np.abs(x) == np.sqrt(5), -3 / (10 * np.pi) * x)
    H_ftilde = np.mean(Hftemp / H, axis=1)
    if p <= N:
        d_tilde = values / ((np.pi * p / N * values * f_tilde)**2 + (1 - p / N - np.pi * p / N * values * H_ftilde)**2)
    else:
        H_ftilde0 = (1 / np.pi) * (3 / (10 * h**2)
                                   + 3 / (4 * np.sqrt(5) * h) * (1 - 1 / (5 * h**2)) * np.log((1 + np.sqrt(5) * h) / (1 - np.sqrt(5) * h))) * \
                                   np.mean(1 / values)
        d_tilde0 = 1 / (np.pi * (p - N) / N * H_ftilde0)
        d_tilde1 = values / (np.pi**2 * values**2 * (f_tilde**2 + H_ftilde**2))
        d_tilde = np.hstack((d_tilde0 * np.ones(p - N), d_tilde1))
    sigmatilde = vectors @ np.diag(d_tilde) @ vectors.T
    return sigmatilde