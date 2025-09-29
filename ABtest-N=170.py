import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.optimize import minimize
import covariance_DRO
from sklearn.metrics import roc_auc_score

from LW import *
from utils import *

np.random.seed(177)

import numpy as np

def make_psd(matrix, epsilon=1e-10):

    sym_matrix = (matrix + matrix.T) / 2

    eigvals, eigvecs = np.linalg.eigh(sym_matrix)

    eigvals_clipped = np.clip(eigvals, epsilon, None)

    psd_matrix = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T

    psd_matrix = (psd_matrix + psd_matrix.T) / 2

    return psd_matrix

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

def data_gen(N, eff, numb_met, Sigma_1, Sigma_2):
    y = multivariate_normal(mean=np.zeros(numb_met), cov=Sigma_2).rvs(size=N)
    x = multivariate_normal(mean=np.array(eff), cov=Sigma_1).rvs(size=N)
    return x, y


# Sample size and time are often linked, ensure Time is set appropriately
N = 170  # Adjust according to your specific setup

alpha_p = 0.05  # Primary alpha level used in testing
beta = 0.2  # Type II error rate

num_metrics = 200  # Example number of metrics

roc_sample = np.zeros(10)
roc_linear = np.zeros(10)
roc_nlinear = np.zeros(10)
roc_wa = np.zeros(10)
roc_kl = np.zeros(10)
roc_ss = np.zeros(10)
roc_dro = np.zeros(10)
rho_list = [2 ** _ for _ in range(-10, 6)]

best_rho_covdro, _ = select_rho_covdro(
            num_metrics, N, rho_list
        )


for k in range(10):
    S = np.random.normal(size=(num_metrics, num_metrics))

    c = 1

    Sigma_1 = S @ S.T  # Assuming independence for simplicity

    Sigma_1 = c*Sigma_1 / np.linalg.norm(Sigma_1)

    assert np.linalg.matrix_rank(Sigma_1) == num_metrics

    S = np.random.normal(size=(num_metrics, num_metrics))

    Sigma_2 = S @ S.T

    Sigma_2 = c*Sigma_2 / np.linalg.norm(Sigma_2)

    assert np.linalg.matrix_rank(Sigma_2) == num_metrics
    # Set the effects vector for the treatment group
    # effects = np.concatenate([np.full(int(num_metrics / 2), MDE), np.full(int(num_metrics / 2), NIM)])
    # effects = 0.004 * np.ones(num_metrics)
    effects = np.random.normal(size=(num_metrics)) / 300
    train_experiment_num = 100

    train_experiment = [{} for i in range(train_experiment_num)]

    for i in range(train_experiment_num):
        x, y = data_gen(N=N, eff=effects, numb_met=num_metrics, Sigma_1=Sigma_1, Sigma_2=Sigma_2)
        train_experiment[i]['x'] = x
        train_experiment[i]['y'] = y


    test_experiment_AB_num = 120
    test_experiment_AA_num = 80
    test_experiment_num = test_experiment_AB_num + test_experiment_AA_num
    test_experiment = [{} for i in range(test_experiment_num)]

    for i in range(test_experiment_AB_num):
        x, y = data_gen(N=200, eff=effects, numb_met=num_metrics, Sigma_1=Sigma_1, Sigma_2=Sigma_2)
        test_experiment[i]['x'] = x
        test_experiment[i]['y'] = y

    for i in range(test_experiment_AB_num, test_experiment_num):
        x, y = data_gen(N=200, eff=0*effects, numb_met=num_metrics, Sigma_1=Sigma_2, Sigma_2=Sigma_2)
        test_experiment[i]['x'] = x
        test_experiment[i]['y'] = y


    w_sample = np.zeros((num_metrics,1))
    w_lw_linear = np.zeros((num_metrics,1))
    w_lw_nlinear = np.zeros((num_metrics,1))
    w_wa = np.zeros((num_metrics,1))
    w_kl = np.zeros((num_metrics,1))
    w_ss = np.zeros((num_metrics,1))
    w_dro = np.zeros((num_metrics,1))

    for i in range(train_experiment_num):
        x = train_experiment[i]['x']
        y = train_experiment[i]['y']
        f_a = np.average(x, axis=0).reshape((num_metrics,1))
        f_b = np.average(y, axis=0).reshape((num_metrics,1))
        Z_a = make_psd(np.cov(x,rowvar=False))
        Z_b = make_psd(np.cov(y,rowvar=False))

        w_sample += np.linalg.inv(Z_a+Z_b).dot(f_a-f_b) / train_experiment_num

        w_lw_linear += np.linalg.inv(Z_a+Z_b+0.1*np.eye(num_metrics)).dot(f_a-f_b) / train_experiment_num

        nlinear_Z_a = LW_nl_shrinkage(Z_a, len(x))
        nlinear_Z_b = LW_nl_shrinkage(Z_b, len(y))

        w_lw_nlinear += np.linalg.inv(nlinear_Z_a+nlinear_Z_b).dot(f_a-f_b) / train_experiment_num

        Z_a_wa = Nonlinear_Estimator_opt(Z_a, len(x), Wasserstein_distance())
        Z_b_wa = Nonlinear_Estimator_opt(Z_b, len(y), Wasserstein_distance())

        w_wa += np.linalg.inv(Z_a_wa+Z_b_wa).dot(f_a-f_b) / train_experiment_num

        if N >= num_metrics:
            Z_a_kl = Nonlinear_Estimator_opt(Z_a, len(x), KL_divergence())
            Z_b_kl = Nonlinear_Estimator_opt(Z_b, len(y), KL_divergence())

            w_kl += np.linalg.inv(Z_a_kl + Z_b_kl).dot(f_a - f_b) / train_experiment_num

            Z_a_ss = Nonlinear_Estimator_opt(Z_a, len(x), Symmetrized_Stein())
            Z_b_ss = Nonlinear_Estimator_opt(Z_b, len(y), Symmetrized_Stein())

            w_ss += np.linalg.inv(Z_a_ss + Z_b_ss).dot(f_a - f_b) / train_experiment_num

        Z_a_dro = covariance_DRO.estimate_cov(Z_a, best_rho_covdro, 'Wasserstein')
        Z_b_dro = covariance_DRO.estimate_cov(Z_b, best_rho_covdro, 'Wasserstein')
        w_dro += np.linalg.inv(Z_a_dro + Z_b_dro).dot(f_a - f_b) / train_experiment_num


    z_score_sample = []
    z_score_linear = []
    z_score_nlinear = []
    z_score_wa = []
    z_score_kl = []
    z_score_ss = []
    z_score_dro = []
    for i in range(test_experiment_num):
        x = test_experiment[i]['x']
        y = test_experiment[i]['y']
        f_a = np.average(x, axis=0).reshape((num_metrics,1))
        f_b = np.average(y, axis=0).reshape((num_metrics,1))
        assert len(f_a) == num_metrics
        Z_a = make_psd(np.cov(x,rowvar=False))
        Z_b = make_psd(np.cov(y,rowvar=False))

        z_score = np.dot(w_sample.T, f_a-f_b)/np.sqrt(np.dot(w_sample.T,np.dot(Z_a, w_sample))+np.dot(w_sample.T,np.dot(Z_b, w_sample)))
        z_score_sample.append(z_score[0,0])

        z_score = np.dot(w_lw_linear.T, f_a - f_b) / np.sqrt(
            np.dot(w_lw_linear.T, np.dot(Z_a, w_lw_linear)) + np.dot(w_lw_linear.T, np.dot(Z_b, w_lw_linear)))
        z_score_linear.append(z_score[0,0])

        z_score = np.dot(w_lw_nlinear.T, f_a - f_b) / np.sqrt(
            np.dot(w_lw_nlinear.T, np.dot(Z_a, w_lw_nlinear)) + np.dot(w_lw_nlinear.T, np.dot(Z_b, w_lw_nlinear)))
        z_score_nlinear.append(z_score[0,0])

        z_score = np.dot(w_wa.T, f_a - f_b) / np.sqrt(
            np.dot(w_wa.T, np.dot(Z_a, w_wa)) + np.dot(w_wa.T, np.dot(Z_b, w_wa)))
        z_score_wa.append(z_score[0,0])

        if N >= num_metrics:
            z_score = np.dot(w_kl.T, f_a - f_b) / np.sqrt(
                np.dot(w_kl.T, np.dot(Z_a, w_kl)) + np.dot(w_kl.T, np.dot(Z_b, w_kl)))
            z_score_kl.append(z_score[0,0])

            z_score = np.dot(w_ss.T, f_a - f_b) / np.sqrt(
                np.dot(w_ss.T, np.dot(Z_a, w_ss)) + np.dot(w_ss.T, np.dot(Z_b, w_ss)))
            z_score_ss.append(z_score[0,0])

        z_score = np.dot(w_dro.T, f_a - f_b) / np.sqrt(
            np.dot(w_dro.T, np.dot(Z_a, w_dro)) + np.dot(w_dro.T, np.dot(Z_b, w_dro)))
        z_score_dro.append(z_score[0,0])



    #%%

    groundtruth = [1 if i < test_experiment_AB_num else 0 for i in range(test_experiment_num)]

    roc_sample[k] = roc_auc_score(groundtruth, z_score_sample)
    roc_linear[k] = roc_auc_score(groundtruth, z_score_linear)
    roc_nlinear[k] = roc_auc_score(groundtruth, z_score_nlinear)
    roc_wa[k] = roc_auc_score(groundtruth, z_score_wa)
    roc_dro[k] = roc_auc_score(groundtruth, z_score_dro)
    if N >= num_metrics:
        roc_kl[k] = roc_auc_score(groundtruth, z_score_kl)
        roc_ss[k] = roc_auc_score(groundtruth, z_score_ss)

print(np.mean(roc_sample), np.std(roc_sample))
print(np.mean(roc_linear), np.std(roc_linear))
print(np.mean(roc_nlinear), np.std(roc_nlinear))
print(np.mean(roc_wa), np.std(roc_wa))
if N >= num_metrics:
    print(np.mean(roc_kl), np.std(roc_kl))
    print(np.mean(roc_ss), np.std(roc_ss))
print(np.mean(roc_dro), np.std(roc_dro))
