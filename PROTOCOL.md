# Reproduction notes

## Sampling and evaluation

The synthetic experiments in Sections 5.1–5.4 use independent Gaussian rows with known zero mean. In Sections 5.2–5.4, orthogonal equivariance allows us to sample in the population eigenbasis. All estimators in each comparison use the same observations. The random streams depend on the experimental setting and replication index, so changing the number of workers preserves the draws.

For fitted eigenvalues $a_i$ and fitted eigenvectors $v_i$, let $d_i=v_i^\top\Sigma_0v_i$. The mean excess risk per dimension is obtained by averaging the following quantity over replications.

$$
\frac{1}{p}\left[
\sum_i\left(\frac{d_i}{a_i}-1+\log a_i\right)-\log\det\Sigma_0
+\frac{\omega}{2}\left(\sum_i (a_i^2-2a_i d_i)+\|\Sigma_0\|_F^2\right)
\right].
$$

The evaluation weight is $p/\|\Sigma_0\|_F^2$ in Sections 5.2 and 5.4 and one in Section 5.3. The population matrix is used for simulation and scoring. Section 5.2 estimates its validation weight from training data in each fold.

## 5.1 — Radius validation

For $p=5$ and each $n$ from 10 through 150, estimate the target scale by the root mean square of the sample eigenvalues. Evaluate 25 log-spaced radii on $[10^{-5},2000]$, then 20 on a refined grid within half a decade of the best coarse candidate, clipped to the original interval. Each candidate uses 50 replications. Minimize the mean combined loss and regress the log of the selected radius on $\log n$ with an intercept.

The orthogonal basis uses seed 3117. The KL, Wasserstein and symmetrized Stein panels use the same 50 draws across radii at each sample size (seed 3117). These panels reproduce the scaling experiment with fixed random streams. The original panel draws were not retained, so individual points and fitted coefficients may differ. The weighted Frobenius panel uses fixed seed 3219 and independent batches for each radius and stage. Its seed was chosen after inspecting preliminary fits. Interpret the displayed fit as descriptive. All 141 sample sizes enter each regression, including points outside the displayed axis limits.

## 5.2 — Estimation error

For each of the 18 $(p,n)$ pairs in Table 4, simulate 600 samples from the spectrum $1,\ldots,p$. Section 5.4 uses the same sampling function. The NumPy seed sequence is `[910377, p, n, 10, replication, 1]`, with an additional 1 for the independent fold permutation. The replication index starts at zero.

With $m$ training degrees of freedom and nominal eigenvalues $b_i$, the corrected scalar target is

$$
r=\sqrt{\max\left\{\frac{m[m\sum_i b_i^2-(\sum_i b_i)^2]}{p(m-1)(m+2)},\ \left(\frac{\sum_i b_i}{p}\right)^2\right\}}.
$$

Choose a coefficient $\alpha$ for W-SCOPE, WISE and W-DRCOE separately by five-fold cross-validation. Each training fold fits the path at $z=\alpha p/m$. For the final fit use $z=\widehat\alpha p/n$. The candidate grid is $2^{j/4}$ for integers $-88\leq j\leq 32$. W-SCOPE also includes the scalar target. For W-SCOPE the normalized dual multiplier is $1/z$. The same $\alpha$ can induce different absolute radii on different folds.

For WISE and W-DRCOE, let $\bar b$ be the mean nominal eigenvalue, $y_i=\sqrt{b_i/\bar b}$ and $u_i=\sqrt{a_i/\bar b}$. WISE uses $u_i=(y_i+\sqrt{y_i^2+4z})/2$. W-DRCOE uses the nonnegative solution of $u_i+zu_i^3=y_i$. For all three estimators, the absolute radius is $\sum_i(\sqrt{a_i}-\sqrt{b_i})^2$.

Validation uses the held-out second moment and the training-fold weight $1/r^2$. At $n=p$, W-DRCOE retains zero eigenvalues on training folds, so its validation score uses the covariance part alone. For $n<p$, its full fit is singular and the joint risk is unavailable. All reported risks use the same evaluation criterion and arithmetic means. Near $n=p$, inversion of very small sample eigenvalues can make these means sensitive to numerical precision.

## 5.3 — Conditioning

The population spectrum has 50 eigenvalues equal to one and 50 equal to $1/\kappa$. Use $n=300$, 400 paired draws per condition number and $\kappa=4^j$ for $0\leq j\leq8$. Reuse the same standard normal innovations across condition numbers using the seed sequence `[26121709, 0, 0, p, n, replication, 0]`. The four SCOPE estimators use the sample RMS target and the plug-in constants in Corollary 2 divided by $n^2$.

## 5.4 — Radius sensitivity

Use $p=30$, $n\in\{20,50\}$, 600 replications and the Gaussian target from Section 5.2. Keep the data and target fixed within each replication. Profile the mean risk at common absolute radii. Refine the minimum by bounded scalar minimization and solve for the intersections with the lower of the two benchmark mean risks. The right panels normalize by the minimizer of the simulated mean risk.

## 5.5 — Hyperspectral images

Use the [five fixed regions](data/README.md) and a centered sample covariance. For a crop containing $N$ pixels the RX calculation uses $m=N-1$ degrees of freedom in both the target correction and the denominator $m^2$ of the plug-in radii. WISE and W-DRCOE use five contiguous row strips for validation. Recenter each validation strip using the training mean and minimize Gaussian validation loss. The coefficient grid extends the Section 5.2 grid down to $2^{-64}$ in quarter powers of two and includes zero. Compute the squared Mahalanobis scores on the full crop after refitting.

## 5.6 — Minimum variance portfolios

Calibrate WISE and W-DRCOE once on the first 60 months. Hold out each calendar year in turn, fit on the other 48 months, and minimize the standard deviation of the pooled validation returns. The grid includes zero and $2^{j/2}$ for integers $-48\leq j\leq24$. The long-only quadratic program on singular training folds is solved on the active support. Each subsequent monthly fit uses the chosen coefficient and the most recent 60 observations, all preceding the test month.

The corrected target uses 59 degrees of freedom. The plug-in radius for SCOPE divides the estimated constant by $60^2$. Portfolio weights are nonnegative and sum to one. Monthly returns are measured before costs. Report the arithmetic mean multiplied by 12, the zero-rate Sharpe ratio multiplied by $\sqrt{12}$ and the compounded return over the 416 months. Returns in Table 7 are percentages.

## Appendix — A/B tests

For each $n\in\{55,60,70,100,120\}$, run 400 independent replications with $p=50$ features and $K=10$ training experiments. In each replication generate independent standard Gaussian matrices $G_A,G_B$ of size $p\times 2p$ and a standard Gaussian vector $\xi$ of length $p$. Hold the following population parameters fixed across the training and test experiments in that replication.

$$
\Sigma_i=\frac{G_iG_i^\top}{\|G_iG_i^\top\|_F},\quad i\in\{A,B\},\qquad \mu=\xi/90.
$$

Each training experiment draws $n$ observations per group from $A\sim\mathcal N(0,\Sigma_A)$ and $B\sim\mathcal N(\mu,\Sigma_B)$. Center the groups separately. For the four SCOPE estimators use the Gaussian target correction from Section 5.2 with $m=n-1$ and divide the fitted constant in Corollary 2 by $n^2$. For each estimator $f$, fit the two covariance matrices in each experiment and form the direction

$$
u_k=(\widehat\Sigma_{A,k}^f+\widehat\Sigma_{B,k}^f)^{-1}(\bar X_{B,k}-\bar X_{A,k}),\qquad
w=\frac{1}{K}\sum_{k=1}^K \frac{u_k}{\|u_k\|_2}.
$$

WISE and W-DRCOE use the grid from Section 5.6. Select one coefficient per estimator by five-fold cross-validation on whole training experiments. Each coefficient applies to both groups, with the group-specific scale and $z=\alpha p/(n-1)$ in the paths of Section 5.2. For each fold, average the unit directions from eight experiments and score the remaining two. Maximize the mean signed validation score over the ten held-out experiments, taking the smallest coefficient in a tie. Refit on all ten experiments.

For each test pair, the first group is drawn from A. The second group $Y$ is drawn independently from B for the 120 A/B pairs and from A for the 80 A/A pairs. Use 200 observations per group. The score for both validation and testing uses ordinary sample covariances $S_A,S_Y$ and the relevant group sizes.

$$
Z(w,A,Y)=\frac{w^\top(\bar X_Y-\bar X_A)}
{\sqrt{w^\top(S_A/n_A+S_Y/n_Y)w}}.
$$

Compute the area under the ROC curve (AUC) for these 200 test pairs, assigning half credit for ties, and average the AUCs across replications. All methods share the same observations. NumPy uses the seed sequence `[18057, n, replication]`, with replications starting at zero. The test draws start at a fixed offset of $200np$ standard normals after the population draws. Only the first $2Knp$ normals in that block are used for fitting and validation, alternating between groups A and B.
