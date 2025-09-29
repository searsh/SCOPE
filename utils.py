import numpy as np

from LW import *

def find_gamma(divergence, x, tau, epsilon, lb=0, ub=1e4, tol=1e-5, maxit=int(1e5)):
    # print('UB:', ub)
    # ub = min(ub, 1e2)
    for i in range(maxit):
        if ub - lb <= tol * ub:
            break
        middle = (ub + lb) / 2
        if divergence.bisection_function(x, tau, middle, epsilon) < 0:
            ub = middle
        else:
            lb = middle
    # print('UB:', ub)
    return (ub + lb) / 2


def Nonlinear_Estimator(Sigma_hat, tau, epsilon, divergence):
    U, x, V = np.linalg.svd(Sigma_hat)
    gamma = find_gamma(divergence, x, tau, epsilon, ub=divergence.ub(x, epsilon, tau))
    for i in range(len(x)):
        x[i] = divergence.phi(tau, gamma, x[i])
    return np.dot(U * x, V)

def Nonlinear_Estimator_opt(Sigma_hat, sample_size, divergence):
    p = len(Sigma_hat)
    tau = p / np.linalg.norm(Sigma_hat)**2
    # print(np.sqrt(1/tau))
    epsilon = divergence.eps_opt(Sigma_hat, tau) / sample_size**2
    # print('epsilon:', epsilon)
    # print(epsilon)
    assert (epsilon > 0 and tau > 0)
    return Nonlinear_Estimator(Sigma_hat, tau, epsilon, divergence)


class KL_divergence:
    def d(self, x, y):
        return 0.5 * (x / y - 1 - np.log(x / y))

    def d_vector(self, x, y):
        assert len(x) == len(y)
        s = 0
        for i in range(len(x)):
            s += self.d(x[i], y[i])
        return s

    def D_matrix(self, X, Y):
        U, x, V = np.linalg.svd(X)
        U, y, V = np.linalg.svd(Y)
        return self.d_vector(x, y)

    def phi(self, tau, gamma, x):
        return 2*(2+gamma)*x/(gamma+np.sqrt(gamma**2+8*tau*(2+gamma)*x**2))

    def bisection_function(self, x, tau, gamma, epsilon):
        s = 0
        for i in range(len(x)):
            s += self.d(self.phi(tau, gamma, x[i]), x[i])
        s -= epsilon
        return s

    def ub(self, x, epsilon, tau):
        p = len(x)
        lam_p = max(x)
        lam_1 = min(x)
        return max(2*p/epsilon, (2*tau*lam_p**2+1)/(np.exp(epsilon/p)-1))

    def eps_opt(self, Sigma_hat, tau_opt):
        p = len(Sigma_hat)
        eigens = np.linalg.eigvals(Sigma_hat)
        c = 0
        for i in range(p):
            c += (1-tau_opt*eigens[i]**2)**2
        c = c*(p+1)**2*np.linalg.norm(np.linalg.inv(Sigma_hat+1e-10*np.eye(p)))**4/(16*(np.linalg.norm(np.linalg.inv(Sigma_hat+1e-10*np.eye(p)))**2-tau_opt*p)**2)
        return c


class Frobenius_distance:
    def d(self, x, y):
        return (x-y)**2

    def d_vector(self, x, y):
        assert len(x) == len(y)
        s = 0
        for i in range(len(x)):
            s += self.d(x[i], y[i])
        return s

    def D_matrix(self, X, Y):
        U, x, V = np.linalg.svd(X)
        U, y, V = np.linalg.svd(Y)
        return self.d_vector(x, y)

    def phi(self, tau, gamma, x):
        return gamma/(tau+2*gamma) * x + 1/(tau+2*gamma) * np.sqrt(gamma**2*x**2+tau+2*gamma)

    def bisection_function(self, x, tau, gamma, epsilon):
        s = 0
        for i in range(len(x)):
            s += self.d(self.phi(tau, gamma, x[i]), x[i])
        s -= epsilon
        return s


class Wasserstein_distance:
    def d(self, x, y):
        return x + y - 2*np.sqrt(x*y)

    def d_vector(self, x, y):
        assert len(x) == len(y)
        s = 0
        for i in range(len(x)):
            s += self.d(x[i], y[i])
        return s

    def D_matrix(self, X, Y):
        U, x, V = np.linalg.svd(X)
        U, y, V = np.linalg.svd(Y)
        return self.d_vector(x, y)

    def root_finding_function(self, tau, gamma, x, y):
        return tau * x**2 + gamma * x - gamma * np.sqrt(x*y)

    def phi(self, tau, gamma, x):
        lb = min(x, np.sqrt(1 / tau))
        ub = max(x, np.sqrt(1 / tau))
        tol = 1e-10
        maxit = int(10)
        # print(np.sqrt(1 / tau), gamma)
        for i in range(maxit):
            # print(ub, lb)
            middle = (ub + lb) / 2
            if self.root_finding_function(tau, gamma, middle, x) < 1:
                lb = middle
            else:
                ub = middle
            if ub - lb <= tol:
                break
        return (ub + lb) / 2

    def bisection_function(self, x, tau, gamma, epsilon):
        s = 0
        for i in range(len(x)):
            s += self.d(self.phi(tau, gamma, x[i]), x[i])
        s -= epsilon
        return s

    def ub(self, x, epsilon, tau):
        p = len(x)
        lam_p = max(x)
        lam_1 = min(x)
        s1 = p*(1-tau*lam_1**2)**2/(epsilon*lam_1)
        s2 = p*(1-tau*lam_p**2)**2/(epsilon*lam_1)
        return np.sqrt(max(s1, s2))

    def eps_opt(self, Sigma_hat, tau_opt):
        p = len(Sigma_hat)
        eigens = np.linalg.eigvals(Sigma_hat)
        c = 0
        for i in range(p):
            c += (1-tau_opt*eigens[i])**2/max(eigens[i], 1e-10)
        # print((256*(np.trace(np.linalg.inv(Sigma_hat+1e-3*np.eye(p)))-tau_opt*np.trace(Sigma_hat))**2))
        c = c*(p+1)**2*p**2/(256*(np.trace(np.linalg.inv(Sigma_hat+1e-10*np.eye(p)))-tau_opt*np.trace(Sigma_hat))**2)
        return c

class Symmetrized_Stein:
    def d(self, x, y):
        return 0.5*(y/x+x/y-2)

    def d_vector(self, x, y):
        assert len(x) == len(y)
        s = 0
        for i in range(len(x)):
            s += self.d(x[i], y[i])
        return s

    def D_matrix(self, X, Y):
        U, x, V = np.linalg.svd(X)
        U, y, V = np.linalg.svd(Y)
        return self.d_vector(x, y)

    def root_finding_function(self, tau, gamma, x, y):
        return 2*tau*y*x**3+gamma*x**2-2*y*x-gamma*y**2

    def phi(self, tau, gamma, x):
        lb = min(x, np.sqrt(1/tau))
        ub = max(x, np.sqrt(1/tau))
        tol = 1e-10
        maxit = int(1e5)
        for i in range(maxit):
            middle = (ub + lb) / 2
            if self.root_finding_function(tau, gamma, middle, x) < 0:
                lb = middle
            else:
                ub = middle
            if ub - lb <= tol:
                break
        return (ub + lb) / 2

    def bisection_function(self, x, tau, gamma, epsilon):
        s = 0
        for i in range(len(x)):
            s += self.d(self.phi(tau, gamma, x[i]), x[i])
        s -= epsilon
        return s

    def ub(self, x, epsilon, tau):
        p = len(x)
        lam_p = max(x)
        lam_1 = min(x)
        s1 = p*(1-tau*lam_1**2)**2/(4*epsilon*lam_1**4)
        s2 = p*(1-tau*lam_p**2)**2/(4*epsilon*lam_1**4)
        return np.sqrt(max(s1, s2))

    def eps_opt(self, Sigma_hat, tau_opt):
        p = len(Sigma_hat)
        eigens = np.linalg.eigvals(Sigma_hat)
        c = 0
        for i in range(p):
            c += (1-tau_opt*eigens[i]**2)**2
        c = c*(p+1)**2*np.linalg.norm(np.linalg.inv(Sigma_hat+1e-10*np.eye(p)))**4/(32*(np.linalg.norm(np.linalg.inv(Sigma_hat+1e-10*np.eye(p)))**2-tau_opt*p)**2)
        return c
