import yfinance as yf
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.covariance import LedoitWolf
import matplotlib.pyplot as plt
from LW import *
from utils import *
from scipy.optimize import minimize
from cvxopt import matrix, solvers
import matlab.engine
import matlab
import covariance_DRO

np.random.seed(137)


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

cryptos = ['BTC-USD', 'ETH-USD', 'XRP-USD', 'ADA-USD', 'LTC-USD',
           'BCH-USD', 'LINK-USD', 'XLM-USD', 'BNB-USD', 'XMR-USD']

def compute_quarterly_avg_return(returns, window=16):
    avg = []
    for i in range(0, len(returns), window):
        avg.append(np.mean(returns[i:i+window]))
    return avg

def compute_quarterly_cum_return(returns, window=16):
    cum = []
    for i in range(0, len(returns), window):
        cum.append(np.prod(returns[i:i + window]))
    return cum

def compute_quarterly_std(returns, window=16):
    std = []
    for i in range(0, len(returns), window):
        std.append(np.std(returns[i:i+window]))
    return std

def compute_quarterly_downside_dev(returns, window=16):
    ds_dev = []
    for i in range(0, len(returns), window):
        r = returns[i:i+window]
        downside_returns = r[r < 0]
        ds_dev.append(downside_returns.std())
    return ds_dev

def compute_quarterly_sortino(returns, window=16, risk_free_rate=0):
    sortino_ratios = []

    for i in range(0, len(returns), window):
        chunk = returns[i:i+window]
        if len(chunk) < window:
            break  

        excess_returns = chunk - risk_free_rate / 52
        downside = excess_returns[excess_returns < 0]

       
        if len(downside) >= 2 and downside.std() != 0:
            sortino = (excess_returns.mean() / downside.std())
        else:
            sortino = np.nan  

        sortino_ratios.append(sortino)

    return sortino_ratios


def compute_quarterly_sharpe(returns, window=16, risk_free_rate=0):
    sharpe_ratios = []

    for i in range(0, len(returns), window):
        chunk = returns[i:i+window]
        if len(chunk) < window:
            break  

        
        excess_returns = chunk - risk_free_rate / 52
        print(excess_returns)
        
        if chunk.std() == 0:
            sharpe = np.nan
        else:
            sharpe = (excess_returns.mean() / chunk.std())  # 年化Sharpe

        sharpe_ratios.append(sharpe)

    return sharpe_ratios

#%%

def get_full_year_data(symbols, start_date, end_date=None):
    if end_date is None:
        end_date = datetime.now()

    start_date = start_date - timedelta(days=1)

    data = yf.download(
        tickers=symbols,
        start=start_date.strftime('%Y-%m-%d'),
        end=end_date.strftime('%Y-%m-%d'),
        interval='1d',
        group_by='ticker',
        progress=False
    )
    data.to_pickle("stock_data.pkl")
    # data.to_csv("stock_data.csv")
    # data = pd.read_pickle("stock_data.pkl")

    net_return = pd.DataFrame()
    for crypto in symbols:
        if crypto in data:
            net_return[crypto] = data[crypto]['Close'].pct_change()[1:]
        else:
            print(f"Warning: {crypto} data not available")

    return net_return.dropna()



def min_var_portfolio(cov_matrix):
    n = cov_matrix.shape[0]
    ones = np.ones(n)
    inv_cov = np.linalg.pinv(cov_matrix)
    denominator = ones.T @ inv_cov @ ones
    weights = (inv_cov @ ones) / denominator
    return weights


def min_var_portfolio_no_short(cov_matrix, expected_returns, min_return=0.0):
    

    n = cov_matrix.shape[0]


    P = matrix(cov_matrix)  
    q = matrix(np.zeros(n))  


    A = matrix(np.ones((1, n)))
    b = matrix([1.0])


    G = matrix(np.vstack([-expected_returns, -np.eye(n)]))
    h = matrix(np.hstack([-min_return, np.zeros(n)]))


    solvers.options['solver'] = 'mosek'
    solvers.options['show_progress'] = False  
    solution = solvers.qp(P, q, G, h, A, b)

    if solution['status'] != 'optimal':
        raise ValueError("Fail: " + solution['status'])

    weights = np.array(solution['x']).flatten()
    return weights



def rolling_portfolio_backtest(data, train_window=14, test_window=7):
    results = []
    n_periods = (len(data)-14) // test_window

    for i in range(n_periods):

        train_start = i * test_window
        train_end = train_start + train_window
        test_start = train_end
        test_end = train_end + test_window

        if test_end > len(data):
            break

        train_data = data.iloc[train_start:train_end]
        test_data = data.iloc[train_end:test_end]

        best_rho_wise, _ = select_rho_wise(
            10, len(train_data), rho_list, matlab_eng
        )

        best_rho_covdro, _ = select_rho_covdro(
            10, len(train_data), rho_list
        )


        expected_return = train_data.mean()
        sample_cov = train_data.cov().values  
        lw = LedoitWolf().fit(train_data)
        lw_cov = lw.covariance_  
        lw_nl_cov = LW_nl_shrinkage(sample_cov, len(train_data))
        wa_cov = Nonlinear_Estimator_opt(sample_cov, len(train_data), Wasserstein_distance())
        kl_cov = Nonlinear_Estimator_opt(sample_cov, len(train_data), KL_divergence())
        ss_cov = Nonlinear_Estimator_opt(sample_cov, len(train_data), Symmetrized_Stein())
        dro_cov = covariance_DRO.estimate_cov(sample_cov, best_rho_covdro, 'Wasserstein')
        inv_W_full = matlab_eng.wise(matlab.double(sample_cov.tolist()), float(best_rho_wise))
        wise_cov = np.linalg.inv(np.array(inv_W_full['value']).reshape(10, 10))
        try:
            sample_weights = min_var_portfolio(sample_cov)
            lw_weights = min_var_portfolio(lw_cov)
            nl_weights = min_var_portfolio(lw_nl_cov)
            wa_weights = min_var_portfolio(wa_cov)
            kl_weights = min_var_portfolio(kl_cov)
            ss_weights = min_var_portfolio(ss_cov)
            dro_weights = min_var_portfolio(dro_cov)
            wise_weights = min_var_portfolio(wise_cov)
        except:
            print(f"Error in period {i}, using equal weights")
            sample_weights = np.ones(len(cryptos)) / len(cryptos)
            lw_weights = np.ones(len(cryptos)) / len(cryptos)
            nl_weights = np.ones(len(cryptos)) / len(cryptos)
            wa_weights = np.ones(len(cryptos)) / len(cryptos)
            kl_weights = np.ones(len(cryptos)) / len(cryptos)
            ss_weights = np.ones(len(cryptos)) / len(cryptos)
            dro_weights = np.ones(len(cryptos)) / len(cryptos)
            wise_weights = np.ones(len(cryptos)) / len(cryptos)


        test_returns = test_data
        total_growth = np.prod(test_returns + 1, axis=0)
        sample_returns = total_growth @ sample_weights
        lw_returns = total_growth @ lw_weights
        nl_returns = total_growth @ nl_weights
        wa_returns = total_growth @ wa_weights
        kl_returns = total_growth @ kl_weights
        ss_returns = total_growth @ ss_weights
        dro_returns = total_growth @ dro_weights
        wise_returns = total_growth @ wise_weights

        period_result = {
            'period': i + 1,
            'start_date': train_data.index[0].strftime('%Y-%m-%d'),
            'end_date': train_data.index[-1].strftime('%Y-%m-%d'),
            'test_start': test_data.index[0].strftime('%Y-%m-%d'),
            'test_end': test_data.index[-1].strftime('%Y-%m-%d'),
            'sample_weights': sample_weights,
            'lw_weights': lw_weights,
            'nl_weights': nl_weights,
            'wa_weights': wa_weights,
            'kl_weights': kl_weights,
            'ss_weights': ss_weights,
            'dro_weights': dro_weights,
            'wise_weights': wise_weights,
            'sample_returns': sample_returns,
            'lw_returns': lw_returns,
            'nl_returns': nl_returns,
            'wa_returns': wa_returns,
            'kl_returns': kl_returns,
            'ss_returns': ss_returns,
            'dro_returns': dro_returns,
            'wise_returns': wise_returns,
        }
        results.append(period_result)


        if (i + 1) % 4 == 0:
            print(f"Completed {i + 1}/{n_periods} periods")

    return pd.DataFrame(results)


year = 4
end_date = datetime(2024, 12, 31)
start_date = end_date - timedelta(days=year*365+14)
print("Downloading...")
full_data = get_full_year_data(cryptos, start_date, end_date)
print("Done.")



matlab_eng = matlab.engine.start_matlab()

results = rolling_portfolio_backtest(full_data)
matlab_eng.quit()
#%%


if not results.empty:
    return_sample = results['sample_returns'] - 1
    return_lw = results['lw_returns'] - 1
    return_nl = results['nl_returns'] - 1
    return_wa = results['wa_returns'] - 1
    return_kl = results['kl_returns'] - 1
    return_ss = results['ss_returns'] - 1
    return_dro = results['dro_returns'] - 1
    return_wise = results['wise_returns'] - 1

    cum_return_sample = np.cumprod(results['sample_returns'].clip(lower=0))
    cum_return_lw = np.cumprod(results['lw_returns'].clip(lower=0))
    cum_return_nl = np.cumprod(results['nl_returns'].clip(lower=0))
    cum_return_wa = np.cumprod(results['wa_returns'].clip(lower=0))
    cum_return_kl = np.cumprod(results['ss_returns'].clip(lower=0))
    cum_return_ss = np.cumprod(results['kl_returns'].clip(lower=0))
    cum_return_dro = np.cumprod(results['dro_returns'].clip(lower=0))
    cum_return_wise = np.cumprod(results['wise_returns'].clip(lower=0))

    window = 16
    sortino_ratio_sample = compute_quarterly_sortino(results['sample_returns'].values-1, window=window)
    sortino_ratio_lw = compute_quarterly_sortino(results['lw_returns'].values-1, window=window)
    sortino_ratio_nl = compute_quarterly_sortino(results['nl_returns'].values-1, window=window)
    sortino_ratio_wa = compute_quarterly_sortino(results['wa_returns'].values-1, window=window)
    sortino_ratio_kl = compute_quarterly_sortino(results['kl_returns'].values-1, window=window)
    sortino_ratio_ss = compute_quarterly_sortino(results['ss_returns'].values-1, window=window)
    sortino_ratio_dro = compute_quarterly_sortino(results['dro_returns'].values-1, window=window)
    sortino_ratio_wise = compute_quarterly_sortino(results['wise_returns'].values-1, window=window)


    avg_return_sample = compute_quarterly_avg_return(results['sample_returns'].values-1, window=window)
    avg_return_lw = compute_quarterly_avg_return(results['lw_returns'].values-1, window=window)
    avg_return_nl = compute_quarterly_avg_return(results['nl_returns'].values-1, window=window)
    avg_return_wa = compute_quarterly_avg_return(results['wa_returns'].values-1, window=window)
    avg_return_kl = compute_quarterly_avg_return(results['kl_returns'].values-1, window=window)
    avg_return_ss = compute_quarterly_avg_return(results['ss_returns'].values-1, window=window)
    avg_return_dro = compute_quarterly_avg_return(results['dro_returns'].values-1, window=window)
    avg_return_wise = compute_quarterly_avg_return(results['wise_returns'].values-1, window=window)

    qua_cum_return_sample = compute_quarterly_cum_return(results['sample_returns'].values, window=window)
    qua_cum_return_lw = compute_quarterly_cum_return(results['lw_returns'].values, window=window)
    qua_cum_return_nl = compute_quarterly_cum_return(results['nl_returns'].values, window=window)
    qua_cum_return_wa = compute_quarterly_cum_return(results['wa_returns'].values, window=window)
    qua_cum_return_kl = compute_quarterly_cum_return(results['kl_returns'].values, window=window)
    qua_cum_return_ss = compute_quarterly_cum_return(results['ss_returns'].values, window=window)
    qua_cum_return_dro = compute_quarterly_cum_return(results['dro_returns'].values, window=window)
    qua_cum_return_wise = compute_quarterly_cum_return(results['wise_returns'].values, window=window)


    std_sample = compute_quarterly_std(results['sample_returns'].values-1, window=window)
    std_lw = compute_quarterly_std(results['lw_returns'].values-1, window=window)
    std_nl = compute_quarterly_std(results['nl_returns'].values-1, window=window)
    std_wa = compute_quarterly_std(results['wa_returns'].values-1, window=window)
    std_kl = compute_quarterly_std(results['kl_returns'].values-1, window=window)
    std_ss = compute_quarterly_std(results['ss_returns'].values-1, window=window)
    std_dro = compute_quarterly_std(results['dro_returns'].values-1, window=window)
    std_wise = compute_quarterly_std(results['wise_returns'].values-1, window=window)

    ds_dev_sample = compute_quarterly_downside_dev(results['sample_returns'].values-1, window=window)
    ds_dev_lw = compute_quarterly_downside_dev(results['lw_returns'].values-1, window=window)
    ds_dev_nl = compute_quarterly_downside_dev(results['nl_returns'].values-1, window=window)
    ds_dev_wa = compute_quarterly_downside_dev(results['wa_returns'].values-1, window=window)
    ds_dev_kl = compute_quarterly_downside_dev(results['kl_returns'].values-1, window=window)
    ds_dev_ss = compute_quarterly_downside_dev(results['ss_returns'].values-1, window=window)
    ds_dev_dro = compute_quarterly_downside_dev(results['dro_returns'].values-1, window=window)
    ds_dev_wise = compute_quarterly_downside_dev(results['wise_returns'].values-1, window=window)


    # plt.figure(figsize=(12, 6))
    # plt.plot([i+1 for i in range(len(sharpe_ratio_sample))], sharpe_ratio_sample, label='Sample Covariance', marker='o')
    # plt.plot([i+1 for i in range(len(sharpe_ratio_sample))], sharpe_ratio_lw, label='LW-L', marker='o')
    # plt.plot([i+1 for i in range(len(sharpe_ratio_sample))], sharpe_ratio_nl, label='LW-NL', marker='o')
    # plt.plot([i+1 for i in range(len(sharpe_ratio_sample))], sharpe_ratio_wa, label='Wasserstein', marker='o')
    # plt.plot([i+1 for i in range(len(sharpe_ratio_sample))], sharpe_ratio_kl, label='KL Divergence', marker='o')
    # plt.plot([i+1 for i in range(len(sharpe_ratio_sample))], sharpe_ratio_ss, label='Symmetric Stein', marker='o')
    # plt.legend()
    # plt.grid(True)
    # plt.title('Sharpe Ratios')
    # plt.xlabel('4 Weeks')
    # plt.ylabel('Sharpe Ratio')
    # plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot([i + 1 for i in range(len(std_sample))], std_sample, label='S-CO',
             marker='o')
    plt.plot([i + 1 for i in range(len(std_sample))], std_lw, label='LW-L', marker='o')
    plt.plot([i + 1 for i in range(len(std_sample))], std_nl, label='LW-NL', marker='o')
    plt.plot([i + 1 for i in range(len(std_sample))], std_wa, label='W-SCOPE', marker='o')
    plt.plot([i + 1 for i in range(len(std_sample))], std_kl, label='KL-SCOPE', marker='o')
    plt.plot([i + 1 for i in range(len(std_sample))], std_ss, label='SS-SCOPE', marker='o')
    plt.plot([i + 1 for i in range(len(std_sample))], std_dro, label='W-DRCOE', marker='o')
    plt.plot([i + 1 for i in range(len(std_sample))], std_wise, label='W-DRPE', marker='o')

    plt.xlim(left=0.5)
    plt.legend(fontsize=10)
    plt.grid(True)
    # plt.title('Standard Deviations',fontsize=12)
    plt.xlabel('Quarter',fontsize=12)
    plt.ylabel('Standard Deviation',fontsize=12)
    plt.xticks(np.arange(1, 208/window+1, 1))
    # plt.tight_layout()
    plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.15)
    plt.savefig('portfolio_std_devs.pdf')
    # plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot([i + 1 for i in range(len(ds_dev_sample))], ds_dev_sample, label='S-CO',
             marker='o')
    plt.plot([i + 1 for i in range(len(ds_dev_sample))], ds_dev_lw, label='LW-L', marker='o')
    plt.plot([i + 1 for i in range(len(ds_dev_sample))], ds_dev_nl, label='LW-NL', marker='o')
    plt.plot([i + 1 for i in range(len(ds_dev_sample))], ds_dev_wa, label='W-SCOPE', marker='o')
    plt.plot([i + 1 for i in range(len(ds_dev_sample))], ds_dev_kl, label='KL-SCOPE', marker='o')
    plt.plot([i + 1 for i in range(len(ds_dev_sample))], ds_dev_ss, label='SS-SCOPE', marker='o')
    plt.plot([i + 1 for i in range(len(ds_dev_sample))], ds_dev_dro, label='W-DRCOE', marker='o')
    plt.plot([i + 1 for i in range(len(ds_dev_sample))], ds_dev_wise, label='W-DRPE', marker='o')


    plt.xlim(left=0.5)
    plt.legend(fontsize=10)
    plt.grid(True)
    # plt.title('Downside Deviations',fontsize=12)
    plt.xlabel('Quarter',fontsize=12)
    plt.ylabel('Downside Deviation',fontsize=12)
    plt.xticks(np.arange(1, 208/window+1, 1))
    # plt.tight_layout()
    plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.15)
    plt.savefig('portfolio_downs_dev.pdf')
    # plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot([i + 1 for i in range(len(sortino_ratio_sample))], sortino_ratio_sample, label='S-CO',
             marker='o')
    plt.plot([i + 1 for i in range(len(sortino_ratio_sample))], sortino_ratio_lw, label='LW-L', marker='o')
    plt.plot([i + 1 for i in range(len(sortino_ratio_sample))], sortino_ratio_nl, label='LW-NL', marker='o')
    plt.plot([i + 1 for i in range(len(sortino_ratio_sample))], sortino_ratio_wa, label='W-SCOPE', marker='o')
    plt.plot([i + 1 for i in range(len(sortino_ratio_sample))], sortino_ratio_kl, label='KL-SCOPE', marker='o')
    plt.plot([i + 1 for i in range(len(sortino_ratio_sample))], sortino_ratio_ss, label='SS-SCOPE', marker='o')
    plt.plot([i + 1 for i in range(len(sortino_ratio_sample))], sortino_ratio_dro, label='W-DRCOE', marker='o')
    plt.plot([i + 1 for i in range(len(sortino_ratio_sample))], sortino_ratio_wise, label='W-DRPE', marker='o')
    plt.xlim(left=0.5)
    plt.legend(fontsize=10)
    plt.grid(True)
    # plt.title('Sortino Ratios',fontsize=12)
    plt.xlabel('Quarter',fontsize=12)
    plt.ylabel('Sortino Ratio',fontsize=12)
    plt.xticks(np.arange(1, 208/window+1, 1))
    # plt.tight_layout()
    plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.15)
    plt.savefig('portfolio_sortino_ratios.pdf')
    # plt.show()

    strategies = {
        'S-CO': cum_return_sample,
        'LW-L': cum_return_lw,
        'LW-NL': cum_return_nl,
        'W-SCOPE': cum_return_wa,
        'KL-SCOPE': cum_return_kl,
        'SS-SCOPE': cum_return_ss,
        'W-DRCOE': cum_return_dro,
        'W-DRPE': cum_return_wise
    }

    # 给每种策略一个不同的偏移值（用于错开标注）
    offset_map = {
        'S-CO': 0.05,
        'LW-L': 0.1,
        'LW-NL': 0.15,
        'W-SCOPE': 0.2,
        'KL-SCOPE': 0.25,
        'SS-SCOPE': 0.3,
        'W-DRCOE': 0.35,
        'W-DRPE': 0.4,
    }

    plt.figure(figsize=(12, 6))

    for name, cum_return in strategies.items():
        line, = plt.plot([i+1 for i in range(len(cum_return))], cum_return, label=name)
        color = line.get_color()
        offset = offset_map[name]

        # 最后一个值（期末）
        end_idx = cum_return.index[-1]
        end_val = cum_return.iloc[-1]
        plt.annotate(f"{end_val*100:.2f}%",
                     xy=(end_idx, end_val),
                     xytext=(end_idx, end_val+offset),
                     fontsize=12, color=color)
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.xticks(np.arange(0, 208 + 1, window))
    plt.legend(fontsize=10)
    # plt.title('Cumulative Returns',fontsize=12)
    plt.xlabel('Week',fontsize=12)
    plt.ylabel('Cumulative Net Value', fontsize=12)
    plt.grid(True)
    # plt.tight_layout()
    plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.15)
    plt.savefig('portfolio_cumulative_returns.pdf')
    # plt.show()

    # plt.figure(figsize=(12, 6))
    # plt.plot([i + 1 for i in range(len(return_sample))], return_sample, label='Sample Covariance')
    # plt.plot([i + 1 for i in range(len(return_sample))], return_lw, label='LW-L')
    # plt.plot([i + 1 for i in range(len(return_sample))], return_nl, label='LW-NL')
    # plt.plot([i + 1 for i in range(len(return_sample))], return_wa, label='Wasserstein')
    # plt.plot([i + 1 for i in range(len(return_sample))], return_kl, label='KL Divergence')
    # plt.plot([i + 1 for i in range(len(return_sample))], return_ss, label='Symmetric Stein')
    # plt.xlim(left=0)
    # plt.legend(fontsize=12)
    # plt.grid(True)
    # plt.title('Weekly returns', fontsize=12)
    # plt.xlabel('Week', fontsize=12)
    # plt.ylabel('Weekly return', fontsize=12)
    # plt.xticks(np.arange(0, 208 + 1, window))
    # # plt.tight_layout()
    # plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.15)
    # # plt.savefig('portfolio_weekly_returns.pdf')
    # plt.show()

    # plt.figure(figsize=(12, 6))
    # plt.plot([i + 1 for i in range(len(avg_return_sample))], avg_return_sample, label='Sample Covariance',
    #          marker='o')
    # plt.plot([i + 1 for i in range(len(avg_return_sample))], avg_return_lw, label='LW-L', marker='o')
    # plt.plot([i + 1 for i in range(len(avg_return_sample))], avg_return_nl, label='LW-NL', marker='o')
    # plt.plot([i + 1 for i in range(len(avg_return_sample))], avg_return_wa, label='Wasserstein', marker='o')
    # plt.plot([i + 1 for i in range(len(avg_return_sample))], avg_return_kl, label='KL Divergence', marker='o')
    # plt.plot([i + 1 for i in range(len(avg_return_sample))], avg_return_ss, label='Symmetric Stein', marker='o')
    # plt.xlim(left=0.5)
    # plt.legend(fontsize=12)
    # plt.grid(True)
    # plt.title('Average Returns', fontsize=12)
    # plt.xlabel('Quarter', fontsize=12)
    # plt.ylabel('Average Return', fontsize=12)
    # plt.xticks(np.arange(1, 208 / window + 1, 1))
    # # plt.tight_layout()
    # plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.15)
    # # plt.savefig('portfolio_sortino_ratios.pdf')
    # plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot([i + 1 for i in range(len(qua_cum_return_sample))], np.log(qua_cum_return_sample), label='S-CO',
             marker='o')
    plt.plot([i + 1 for i in range(len(qua_cum_return_sample))], np.log(qua_cum_return_lw), label='LW-L', marker='o')
    plt.plot([i + 1 for i in range(len(qua_cum_return_sample))], np.log(qua_cum_return_nl), label='LW-NL', marker='o')
    plt.plot([i + 1 for i in range(len(qua_cum_return_sample))], np.log(qua_cum_return_wa), label='W-SCOPE', marker='o')
    plt.plot([i + 1 for i in range(len(qua_cum_return_sample))], np.log(qua_cum_return_kl), label='KL-SCOPE', marker='o')
    plt.plot([i + 1 for i in range(len(qua_cum_return_sample))], np.log(qua_cum_return_ss), label='SS-SCOPE', marker='o')
    plt.plot([i + 1 for i in range(len(qua_cum_return_sample))], np.log(qua_cum_return_dro), label='W-DRCOE', marker='o')
    plt.plot([i + 1 for i in range(len(qua_cum_return_sample))], np.log(qua_cum_return_wise), label='W-DRPE', marker='o')
    plt.xlim(left=0.5)
    plt.legend(fontsize=10)
    plt.grid(True)
    # plt.title('Average Log Returns', fontsize=12)
    plt.xlabel('Quarter', fontsize=12)
    plt.ylabel('Average Log Return', fontsize=12)
    plt.xticks(np.arange(1, 208 / window + 1, 1))
    # plt.tight_layout()
    plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.15)
    plt.savefig('portfolio_avg_log.pdf')
    # plt.show()