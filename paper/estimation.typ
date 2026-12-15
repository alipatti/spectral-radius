#import "@ali/template:0.3.0" as ali

= Estimation <sec:estimation>

== Naive Approach

Let $tilde(sigma)_j^2$ be the variance of the coded responses, the naive counterpart of $sigma_j^2$.
For a binary item coded $plus.minus 1$,
$
  tilde(sigma)_j^2 approx exp(-2 kappa_j^2 slash pi)
  quad "with" quad
  kappa_j := (tau_j - mu_j) slash sigma_j.
$
So the bias in the naive growth rate is
$
  dif log tilde(sigma)_j^2 - dif log sigma_j^2
  approx (2 kappa_j^2 slash pi - 1) dot dif log sigma_j^2
  - 2 / pi sigma_j^(-2) dot dif (tau_j - mu_j)^2.
$
The two terms are separate biases:

+ _Rescaling_: Only a proportion $2 kappa_j^2 slash pi$ of true growth passes through.

+ _Drift_: Naive growth increases whenever the mean moves toward the cut.

== Scale Random Walk

I condition on the correlations and the gap and let growth covary in proportion to squared correlation:
$
  a_t = { R_t, h_t }
  quad "and" quad
  K(a_t) = omega^2 / h_t dot R_t dot.o R_t,
$
where $omega$ sets how far individual items stray from the common growth in one year.
The variance falls with the gap because $g_t$ averages $h_t$ annual steps.
#footnote[Conditioning on $R_t$ makes it a generated regressor. Need to make sure this doesn't introduce bias from "using the data twice".]
With this kernel, the two scale assumptions make the log variances of all items a correlated random walk.
The walk applies to every item.
For non-binary items the likelihood also identifies the scale, so their fit is a check on the walk.

== Pooling Across Years

I partially pool the common growth rates:
$
  delta_t ~ cal(N)(macron(delta), psi^2 slash h_t),
$
independently across years.
#footnote[A random walk on $delta_t$ would make the log scales twice integrated. Revisit if growth rates look persistent.]
The scale $psi$ sets how far growth rates stray from $macron(delta)$, from constant growth at zero to unrestricted growth in the limit.
#footnote[The dispersion $omega$ could also vary by year.]

== Two-Stage Estimator

I condition the walk on per-year estimates, for now using only the GSS items asked in every survey year from 1988 through 2018:

+ Estimate each year's correlations $R_t$ and the non-binary entries $s_o$ of the log scales
  $
    s := vec(log sigma_2^2, dots.v, log sigma_T^2)
  $
  by weighted maximum likelihood on the univariate and bivariate margins, each over the respondents who answered.
  Thresholds are fit under invariance and held fixed for the correlations, group shares $p_g$, and standardized group means $d_g$.
  Each correlation's log likelihood has the penalty $n^(-1) log(1 - rho^2)$, where $n$ is the pair's weighted count.
  The penalty keeps tables with an empty cell off the boundary and moves an interior estimate by $O(n^(-2))$.
  Let $hat(s)_o$ be the estimate and $V$ its sampling covariance, a sandwich over the non-binary items jointly and clustered by primary sampling unit within strata.
  The joint form matters because scale errors of two items covary roughly with their squared correlation, the shape of the kernel.

+ Estimate $R_t dot.o R_t$ by $hat(K)_t$, with unit diagonal and off-diagonal entries
  $
    hat(r)_(t j k)^2 - hat(v)_(t j k),
  $
  where $hat(v)_(t j k)$ is the sampling variance of $hat(r)_(t j k)$ from the clustered scores.
  Squaring a noisy correlation overstates its square by this variance, which changes with sample size.
  This subtraction is the correction of @sec:bias-correction applied to $hat(r)^2$.

+ Condition the walk on these estimates through
  $
    hat(s)_o mid(|) s ~ cal(N)(s_o, V),
  $
  where the walk sets $log sigma_(t + 1)^2 = log sigma_t^2 + h_t g_t$.
  The kernel is the nearest correlation matrix to $hat(K)_t$, which need not be positive semidefinite.

+ Approximate the marginal posterior of $(log omega, log psi)$ by a Gaussian at its mode and correct its draws with importance weights.
  The priors on $macron(delta)$, $omega$, and $psi$ are flat.

+ Report posterior quantiles of functionals of $Sigma_t = D_t R_t D_t$, averaging over these draws.
  #footnote[Under the flat priors, the posterior means of the trace and the norm need not exist.]
  The functionals depend on $R_t$ only through $R_t dot.o R_t$, so I evaluate them at $hat(K)_t$ without forming a valid $R_t$.
  Each functional is corrected for first-stage noise as in @sec:bias-correction.

== Bias Correction <sec:bias-correction>

Every reported functional $f$ is a plug-in function of the scales and the first-stage estimates $hat(theta)_t = (hat(r)_t, hat(p)_t, hat(d)_t)$.
Noise in $hat(theta)_t$ biases it, as with plug-in variance components in matched employer-employee data @andrews-gill-schank-upward-2008-limited-mobility @kline-saggio-solvsten-2020-leave-out.
I draw first-stage noise with a multiplier bootstrap on the clustered influence functions @kline-santos-2012-score-bootstrap:
$
  theta_t^* = hat(theta)_t + sum_c e_c psi_(t c),
  quad e_c ~ cal(N)(0, 1),
$
where $psi_(t c)$ is the influence of cluster $c$, centered within strata.
One draw moves the correlations, shares, and means together, since they come from the same respondents.
The one-step bias correction $2 f(hat(theta)_t) - EE^*(f(theta_t^*))$ @efron-tibshirani-1993-bootstrap[ch. 10] is exact only for quadratic $f$, but $norm(B)^2$ is quartic in the group means.
I therefore iterate it once @hall-martin-1988-iteration @hall-1992-bootstrap.
With $theta_t^(**)$ a draw whose noise is scaled by $sqrt(2)$, the corrected estimate is
$
  tilde(f) = 3 f(hat(theta)_t) - 3 EE^*(f(theta_t^*)) + EE^(**)(f(theta_t^(**))),
$
which is unbiased for polynomials of degree four under Gaussian noise.
It coincides with SIMEX under quadratic extrapolation @cook-stefanski-1994-simex.
I compute the shift $f(hat(theta)_t) - tilde(f)$ at each scale draw, average it within year, and report the draws $f(theta_t^*)$ moved to center on $tilde(f)$.
@sec:robustness replaces the shift with a jackknife.
