#import "@ali/template:0.3.0" as ali
#import ali: iid

= Model <sec:model>

The data are repeated cross-sections of survey responses:

- $t = 1, ..., T$: survey years, each an independent cross-section of respondents $i$.
- $j = 1, ..., q$: items, where item $j$ has $c_j$ ordered categories.
- $x_(t i j) in {1, ..., c_j}$: the observed response.
- $z_(t i) in RR^q$: the latent opinion.

Responses coarsen latent opinions at thresholds:
$
  x_(t i j) = k "iff" tau_(t j, k - 1) < z_(t i j) <= tau_(t j, k),
$
with $tau_(t j, 0) := -infinity$ and $tau_(t j, c_j) := infinity$.
This multivariate ordered probit makes two assumptions:

#ali.assumption(title: [Gaussian Copula])[
  Latent opinions are Gaussian:
  $
    z_(t i) iid cal(N)(mu_t, Sigma_t).
  $
] <asm:copula>

Within one year, the normal margins are only a normalization, because free thresholds absorb any monotone transformation of a latent opinion.
The data reject the copula, mostly through matching middle and extreme answers to related questions, though the misfit in the dependence is small and changes little over time (@fig:copula).
Even so, $R_t$ summarizes each pair's association by its best Gaussian fit, and with invariant thresholds this summary is comparable across years.

#ali.assumption(title: [Measurement Invariance])[
  Thresholds are constant across years:
  $
    tau_(t j, k) = tau_(j, k).
  $
] <asm:invariance>

Invariance puts latent opinion in the same units every year.
Together with normal margins, it is also what identifies scale: Each year's margin must be a location-scale shift of the base year's on the probit scale.

I normalize the base year to $mu_1 = 0$ and $"diag"(Sigma_1) = 1$.
Write
$
  Sigma_t = D_t R_t D_t
  quad "with" quad
  D_t := "diag"(sigma_(t 1), ..., sigma_(t q)),
$
so that $R_t$ is the latent correlation matrix and $sigma_(t j)$ is the scale of item $j$ relative to the base year.
The object of interest is the path of latent covariances $Sigma_1, ..., Sigma_T$.
