import numpy as np
from LW import *
from utils import *
import scipy.stats as stats
import matlab.engine
import matlab
import covariance_DRO

np.random.seed(1317)

import numpy as np

def trace_logdet_loss(X: np.ndarray, Y: np.ndarray) -> float:
    val_trace = np.trace(X @ Y)

    sign, logdet = np.linalg.slogdet(Y)
    if sign <= 0:
        raise ValueError("Matrix Y must be positive definite to compute logdet.")

    return float(val_trace - logdet)



def select_rho_wise(p, sample_size, rho_list, matlab_eng):
    avg_err = []
    mu = np.zeros(p)
    C = np.random.randn(p,p)
    Sigma_0 = C.T @ C

    repeat = 10
    for rho in rho_list:
        err = []
        for _ in range(repeat):
            data_set = np.random.multivariate_normal(mu, Sigma_0, sample_size)
            Sigma_hat = data_set.T @ data_set / sample_size
            inv_W_struct = matlab_eng.wise(matlab.double(Sigma_hat.tolist()), float(rho))
            inv_W = np.array(inv_W_struct['value']).reshape(p,p)
            err.append(trace_logdet_loss(Sigma_0, inv_W))

        avg_err.append(np.mean(err))


    best_idx = int(np.argmin(avg_err))
    best_rho = rho_list[best_idx]
    return best_rho, avg_err[best_idx]

def select_rho_covdro(p, sample_size, rho_list):
    avg_err = []
    mu = np.zeros(p)
    C = np.random.randn(p, p)
    Sigma_0 = C.T @ C

    repeat = 10
    for rho in rho_list:
        err = []
        for _ in range(repeat):
            data_set = np.random.multivariate_normal(mu, Sigma_0, sample_size)
            Sigma_hat = data_set.T @ data_set / sample_size
            cov_dro_tr = covariance_DRO.estimate_cov(Sigma_hat, rho, 'Wasserstein')
            err.append(np.linalg.norm(Sigma_0 - cov_dro_tr, 'fro'))
        avg_err.append(np.mean(err))

    best_idx = int(np.argmin(avg_err))
    best_rho = rho_list[best_idx]
    return best_rho, avg_err[best_idx]


p = 100
mu = np.zeros(p)

generator = stats.special_ortho_group(p)
orthogonal_matrix = generator.rvs()
diag = [i+1 for i in range(p)]
Sigma_0 = orthogonal_matrix @ np.diag(diag) @ orthogonal_matrix.T

M = 100

fro_err_sample = np.zeros((10,M))
fro_err_W = np.zeros((10,M))
fro_err_LW_nl = np.zeros((10,M))
fro_err_LW_linear = np.zeros((10,M))
fro_err_inv_W = np.zeros((10,M))
fro_err_cov_dro = np.zeros((10,M))

logdet_err_sample   = np.zeros((10, M))
logdet_err_W        = np.zeros((10, M))
logdet_err_LW_nl    = np.zeros((10, M))
logdet_err_LW_linear= np.zeros((10, M))
logdet_err_inv_W    = np.zeros((10, M))
logdet_err_cov_dro  = np.zeros((10, M))

cond_err_sample   = np.zeros((10, M))
cond_err_W        = np.zeros((10, M))
cond_err_LW_nl    = np.zeros((10, M))
cond_err_LW_linear= np.zeros((10, M))
cond_err_inv_W    = np.zeros((10, M))
cond_err_cov_dro  = np.zeros((10, M))

matlab_eng = matlab.engine.start_matlab()

rho_list = [2 ** _ for _ in range(-10, 6)]

sample_size_list = [150, 200, 300, 400, 500, 600, 700, 800, 900, 1000]

for i in range(len(sample_size_list)):
    sample_size = sample_size_list[i]
    best_rho_wise, _ = select_rho_wise(
        p, sample_size, rho_list, matlab_eng
    )

    best_rho_covdro, _ = select_rho_covdro(
        p, sample_size, rho_list
    )

    for j in range(M):

        data_set = np.random.multivariate_normal(mu, Sigma_0, sample_size)
        Sigma_hat = data_set.T @ data_set / sample_size


        fro_err_sample[i, j] = np.linalg.norm(Sigma_0 - Sigma_hat, 'fro')
        logdet_err_sample[i, j] = trace_logdet_loss(Sigma_0, np.linalg.inv(Sigma_hat))
        cond_err_sample[i, j]  = abs(np.linalg.cond(Sigma_hat) - p)

        LW_linear = LW_Linear_Estimator(Sigma_hat, data_set, sample_size)
        fro_err_LW_linear[i, j] = np.linalg.norm(Sigma_0 - LW_linear, 'fro')
        logdet_err_LW_linear[i, j] = trace_logdet_loss(Sigma_0, np.linalg.inv(LW_linear))
        cond_err_LW_linear[i, j] = abs(np.linalg.cond(LW_linear) - p)

        nl_W = Nonlinear_Estimator_opt(Sigma_hat, sample_size, Wasserstein_distance())
        fro_err_W[i, j] = np.linalg.norm(Sigma_0 - nl_W, 'fro')
        logdet_err_W[i, j] = trace_logdet_loss(Sigma_0, np.linalg.inv(nl_W))
        cond_err_W[i, j] = abs(np.linalg.cond(nl_W) - p)

        LW_nl = LW_nl_shrinkage(Sigma_hat, sample_size)
        fro_err_LW_nl[i, j] = np.linalg.norm(Sigma_0 - LW_nl, 'fro')
        logdet_err_LW_nl[i, j] = trace_logdet_loss(Sigma_0, np.linalg.inv(LW_nl))
        cond_err_LW_nl[i, j] = abs(np.linalg.cond(LW_nl) - p)



        inv_W_full = matlab_eng.wise(matlab.double(Sigma_hat.tolist()), float(best_rho_wise))
        inv_W = np.array(inv_W_full['value']).reshape(p,p)
        fro_err_inv_W[i, j] = np.linalg.norm(Sigma_0 - np.linalg.inv(inv_W), 'fro')
        logdet_err_inv_W[i, j] = trace_logdet_loss(Sigma_0, inv_W)
        cond_err_inv_W[i, j] = abs(np.linalg.cond(inv_W) - p)


        cov_dro = covariance_DRO.estimate_cov(Sigma_hat, best_rho_covdro, 'Wasserstein')
        fro_err_cov_dro[i, j] = np.linalg.norm(Sigma_0 - cov_dro, 'fro')
        logdet_err_cov_dro[i, j] = trace_logdet_loss(Sigma_0, np.linalg.inv(cov_dro))
        cond_err_cov_dro[i, j] = abs(np.linalg.cond(cov_dro) - p)

matlab_eng.quit()

print(np.mean(fro_err_sample, axis=1))
print(np.mean(fro_err_LW_linear, axis=1))
print(np.mean(fro_err_LW_nl, axis=1))
print(np.mean(fro_err_W, axis=1))
print(np.mean(fro_err_inv_W, axis=1))
print(np.mean(fro_err_cov_dro, axis=1))
print('-----------------------------------')
print(np.mean(logdet_err_sample, axis=1))
print(np.mean(logdet_err_LW_linear, axis=1))
print(np.mean(logdet_err_LW_nl, axis=1))
print(np.mean(logdet_err_W, axis=1))
print(np.mean(logdet_err_inv_W, axis=1))
print(np.mean(logdet_err_cov_dro, axis=1))


print('-----------------------------------')
print(np.mean(cond_err_sample, axis=1))
print(np.mean(cond_err_LW_linear, axis=1))
print(np.mean(cond_err_LW_nl, axis=1))
print(np.mean(cond_err_W, axis=1))
print(np.mean(cond_err_inv_W, axis=1))
print(np.mean(cond_err_cov_dro, axis=1))
