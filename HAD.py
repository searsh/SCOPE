from scipy.io import loadmat
import numpy as np
from LW import *
from utils import *
from sklearn.metrics import roc_auc_score
import matlab.engine
import matlab
import covariance_DRO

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

rho_list = [2 ** _ for _ in range(-10, 6)]

abu_beach = './HyperspectralAnomalyDetection/abu-beach-4.mat'
abu_urban = './HyperspectralAnomalyDetection/abu-urban-1.mat'
HYDICE = './HyperspectralAnomalyDetection/HYDICE.mat'
SanDiego = './HyperspectralAnomalyDetection/San Diego-I.mat'
Spec = './HyperspectralAnomalyDetection/SpecTIR.mat'


def Nonlinear_Estimator_opt_Linear_target(Sigma_hat, sample_size, divergence):
    p = len(Sigma_hat)
    tau = p**2 / np.trace(Sigma_hat)**2
    epsilon = divergence.eps_opt(Sigma_hat, tau) / sample_size**2
    assert (epsilon > 0 and tau > 0)
    return Nonlinear_Estimator(Sigma_hat, tau, epsilon, divergence)

def cov_estimator(image_vector, type):
    sample_size, dim = image_vector.shape
    Sigma_hat = np.cov(image_vector, rowvar=False)
    if type == 'sample':
        return Sigma_hat
    if type == 'LW_Linear':
        return LW_Linear_Estimator(Sigma_hat, image_vector, sample_size)
    if type == 'LW_nl':
        return LW_nl_shrinkage(Sigma_hat, sample_size)
    if type == 'Wasserstein':
        return Nonlinear_Estimator_opt(Sigma_hat, sample_size, Wasserstein_distance())
    if type == 'KL':
        return Nonlinear_Estimator_opt(Sigma_hat, sample_size, KL_divergence())
    if type == 'SS':
        return Nonlinear_Estimator_opt(Sigma_hat, sample_size, Symmetrized_Stein())
    if type == 'W-COE':
        best_rho_covdro, _ = select_rho_covdro(
            dim, sample_size, rho_list
        )
        return covariance_DRO.estimate_cov(Sigma_hat, best_rho_covdro, 'Wasserstein')
    else:
        return Sigma_hat


def rx_detector(image, type, eng=None):
    rows, cols, bands = image.shape
    image_vector = image.reshape((rows * cols, bands))
    sample_size, dim = image_vector.shape
    mean_vector = np.mean(image_vector, axis=0)
    if type == 'W-PE':
        best_rho_wise, _ = select_rho_wise(
            dim, sample_size, rho_list, eng
        )
        cov_matrix_inv = matlab_eng.wise(matlab.double(Sigma_hat.tolist()), float(best_rho_wise))
    else:
        cov_matrix = cov_estimator(image_vector, type)
        cov_matrix_inv = np.linalg.inv(cov_matrix)

    anomaly_scores = np.zeros((rows * cols))

    for i in range(rows * cols):
        diff = image_vector[i] - mean_vector
        anomaly_scores[i] = np.dot(diff.T, np.dot(cov_matrix_inv, diff))

    anomaly_scores = anomaly_scores.reshape((rows, cols))
    return anomaly_scores


matfile = loadmat(SanDiego)

n, m, dim = matfile['data'].shape

image = matfile['data'][70:90,20:40]
map = matfile['map'][70:90,20:40]
groundtruth = map.reshape(-1)

# matfile = loadmat(abu_urban)
#
# n, m, dim = matfile['data'].shape
#
# image = matfile['data'][25:50,25:50]
# map = matfile['map'][25:50,25:50]
# groundtruth = map.reshape(-1)


# matfile = loadmat(Spec)
#
# n, m, dim = matfile['data'].shape
#
# image = matfile['data'][135:150,105:120]
# map = matfile['map'][135:150,105:120]
# groundtruth = map.reshape(-1)


# matfile = loadmat(abu_beach)
#
# n, m, dim = matfile['data'].shape
#
# image = matfile['data'][65:80,0:25]
# map = matfile['map'][65:80,0:25]
# groundtruth = map.reshape(-1)


# matfile = loadmat(HYDICE)
#
# n, m, dim = matfile['data'].shape
#
# image = matfile['data'][60:80,:50]
# map = matfile['map'][60:80,:50]
# groundtruth = map.reshape(-1)

####################################################

matlab_eng = matlab.engine.start_matlab()

anomaly_map_sample = rx_detector(image, 'sample').reshape(-1)
anomaly_map_LW_Linear = rx_detector(image, 'LW_Linear').reshape(-1)
anomaly_map_LW_nl = rx_detector(image, 'LW_nl').reshape(-1)
anomaly_map_Wasserstein = rx_detector(image, 'Wasserstein').reshape(-1)
anomaly_map_KL = rx_detector(image, 'KL').reshape(-1)
anomaly_map_SS = rx_detector(image, 'SS').reshape(-1)
anomaly_map_WCOE = rx_detector(image, 'W-COE').reshape(-1)
anomaly_map_WPE = rx_detector(image, 'WPE', matlab_eng).reshape(-1)

print('----------------------')

print(roc_auc_score(groundtruth, anomaly_map_sample))
print(roc_auc_score(groundtruth, anomaly_map_LW_Linear))
print(roc_auc_score(groundtruth, anomaly_map_LW_nl))
print(roc_auc_score(groundtruth, anomaly_map_Wasserstein))
print(roc_auc_score(groundtruth, anomaly_map_KL))
print(roc_auc_score(groundtruth, anomaly_map_SS))
print(roc_auc_score(groundtruth, anomaly_map_WCOE))
print(roc_auc_score(groundtruth, anomaly_map_WPE))


matlab_eng.quit()

