#import "@ali/template:0.3.0" as ali
#import ali: cov, iid, inner, var
#show: ali.paper
#set document(title: [Latent Opinion Covariance], author: "Alistair Pattison", date: datetime.today())
// footnotes flag open issues. this rule must come before any page content
#show footnote.entry: set text(fill: red)
#title()

= Notation and Data

- $t = 1, ..., T$: survey years, each an independent cross-section of respondents $i$.
- $j = 1, ..., q$: items, where item $j$ has $c_j$ ordered categories.
- $x_(t i j) in {1, ..., c_j}$: the observed response.
- $z_(t i) in RR^q$: the latent opinion.

= Model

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
The dependence structure is a substantive restriction.
It is testable for any pair of items that are not both binary, since the table for items $j$ and $k$ has $c_j c_k - 1$ free cells against $c_j + c_k - 1$ parameters.

#ali.assumption(title: [Measurement Invariance])[
  Thresholds are constant across years:
  $
    tau_(t j, k) = tau_(j, k).
  $
] <asm:invariance>

Invariance puts latent opinion in the same units every year.
#footnote[This needs a test.]
Together with normal margins, it is also what identifies scale: Each year's margin must be a location-scale shift of the base year's on the probit scale.
Another latent family, such as the logistic, would imply different variance ratios from the same responses.

I normalize the base year to $mu_1 = 0$ and $"diag"(Sigma_1) = 1$.
Write
$
  Sigma_t = D_t R_t D_t
  quad "with" quad
  D_t := "diag"(sigma_(t 1), ..., sigma_(t q)),
$
so that $R_t$ is the latent correlation matrix and $sigma_(t j)$ is the scale of item $j$ relative to the base year.
The object of interest is the path of latent covariances $Sigma_1, ..., Sigma_T$.

= Estimands

The full object $Sigma_t$ is too high-dimensional to be the headline estimand, so I focus on its Frobenius norm $norm(Sigma_t)$.
#footnote[This relies on the binary scales, so we better believe them!]
This is (1) a convenient summary measure of "size", (2) has some appealing properties that I exploit below, and (3) has a direct interpretation as the spread of similarity between two random respondents:
$
  norm(Sigma_t)^2 & = var(inner(z_(t i) - mu_t, z_(t i') - mu_t)). \
  // & = EE(inner(z_(t i) - mu_t, z_(t i') - mu_t)^2).
$
This spread is large when two random respondents tend to be allies or opponents and small when they tend to be unrelated.

== Concentration Versus Scale

The squared norm factors exactly as
$
  norm(Sigma)^2 = tr(Sigma)^2 dot P(R) dot gamma,
$
where
$
  tr(Sigma) & = sum sigma_j^2                && #h(1in) #[(scale)] \
       P(R) & := tr(R^2) dot tr(R)^(-2)      && #h(1in) #[(concentration,] \
            & = sum (lambda_i slash tr(R))^2 && #h(1in) #[#hide[(]or Herfindahl index of eigenvalues $lambda_i$,] \
            & = q^(-2) sum r_(j k)^2         && #h(1in) #[#hide[(]or mean squared correlation)] \
      gamma & := P(Sigma) slash P(R)         && #h(1in) #[(reinforcement)]
$
All three factors depend on $R$ only through its squared entries, since
$
  norm(Sigma)^2 = sum_(j, k) sigma_j^2 sigma_k^2 r_(j k)^2.
$
Reinforcement is one when all scales are equal.
It rises when scales become unequal and rises further when the high-variance items correlate with each other.

== Between Versus Within Groups

For a respondent with opinion $z$ in group $g$, the covariance decomposes as
$
          Sigma & = W + B, \
  norm(Sigma)^2 & = norm(W)^2 + norm(B)^2 + 2 norm(W) norm(B) cos theta,
$
where
$
          B & := cov(EE(z mid(|) g))                       && #h(1in) #[(covariance between groups)] \
          W & := EE(cov(z mid(|) g))                       && #h(1in) #[(covariance within groups)] \
  cos theta & := tr(W B) slash (norm(W) norm(B)) in [0, 1] && #h(1in) #[(alignment)]
$
The alignment rises as within-group disagreement rotates onto between-group disagreement.

= Identification

A single cross-section identifies only $R_t$ and the standardized thresholds $(tau_(j k) - mu_(t j)) slash sigma_(t j)$.
Across years, invariance adds the margins
$
  PP(x_(t j) <= k) = Phi((tau_(j k) - mu_(t j)) / sigma_(t j)),
$
which give $c_j - 1$ equations per year in the two unknowns $(mu_(t j), sigma_(t j))$.
So the answer depends on the number of categories:

- $c_j = 2$: only the ratio $(tau_j - mu_(t j)) slash sigma_(t j)$ is identified, in the joint distribution as well as the margin.
- $c_j = 3$: the mean and scale are just identified.
- $c_j >= 4$: the model is overidentified, so invariance is testable.

So each correlation is identified in any year in which some respondents answer both items, but the scale $sigma_(t j)$ only for items with more than two responses.

== Scale of Binary Items

Let $h_t$ be the number of years between surveys $t$ and $t + 1$.
Define the annualized growth in scale as
$
  g_t := (log sigma_(t + 1)^2 - log sigma_t^2) / h_t.
$
Only the elements of $g_t in RR^q$ corresponding to non-binary items are identified.
To identify the binary items' growth, I assume the following.

#ali.assumption(title: [Exclusion])[
  Growth is independent of the number of categories given item attributes:
  $
    g_t tack.tt c mid(|) a_t.
  $
  Here, $a_t$ could include things like the correlations $R_t$, provided categories or tags, and embeddings of the question and response text.
] <asm:exclusion>
// TODO: note why unconditional is unreasonable

#ali.assumption(title: [Similarity])[
  Conditional on item attributes, growth is Gaussian with a common mean and a covariance of known form:
  $
    g_t mid(|) a_t ~ cal(N)(delta_t bold(1), K(a_t)).
  $
  Here, $delta_t$ is the common growth and the kernel $K$ is known up to finitely many parameters.
  #footnote[The mean could vary with item characteristics such as topic.]
] <asm:similarity>
Exclusion says which items we may learn from, and similarity says how we learn from them.
#footnote[Normality is stronger than needed. A linear conditional mean with constant error variance may suffice up to higher-order terms.]
Both assumptions are testable only among the non-binary items.

Items with more than two responses identify $delta_t$ and the kernel parameters.
For the binary items, the assumptions deliver only the distribution of their growth given the growth of the other items.
So the binary scales are identified up to the part of their growth that is orthogonal to the observed growth.

= Estimation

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
  K(a_t) = omega_t^2 / h_t dot R_t dot.o R_t,
$
where $omega_t$ sets how far individual items stray from the common growth in one year.
The variance falls with the gap because $g_t$ averages $h_t$ annual steps.
#footnote[Conditioning on $R_t$ makes it a generated regressor. Need to make sure this doesn't introduce bias from "using the data twice".]
With this kernel, the two scale assumptions make the log variances of all items a correlated random walk.
The walk applies to every item.
For non-binary items the likelihood also identifies the scale, so their fit is a check on the walk.

== Pooling Across Years

I partially pool growth rates and dispersions:
$
    delta_t & ~ cal(N)(macron(delta), psi^2 slash h_t), \
  omega_t^2 & ~ "Inv-"chi^2 (nu, macron(omega)^2),
$
independently across years.
#footnote[A random walk on $delta_t$ would make the log scales twice integrated. Revisit if growth rates look persistent.]
The scale $psi$ sets how far growth rates stray from $macron(delta)$, from constant growth at zero to unrestricted growth in the limit, and $nu$ sets how much dispersion varies across years.
I set $nu = infinity$ for now, which fixes $omega_t = macron(omega)$.

== Two-Stage Estimator

I condition the walk on per-year estimates, for now using only the GSS items asked in every survey year from 1988 through 2018:

+ Estimate each year's correlations $R_t$ and the non-binary entries $s_o$ of the log scales
  $
    s := vec(log sigma_2^2, dots.v, log sigma_T^2)
  $
  by weighted maximum likelihood on the univariate and bivariate margins, each over the respondents who answered.
  Thresholds are fit under invariance and held fixed for the correlations.
  Each correlation has the weak prior $p(rho) prop 1 - rho^2$, which keeps tables with an empty cell off the boundary.
  Let $hat(s)_o$ be the estimate and $V$ its sampling covariance, a sandwich over the non-binary items jointly and clustered by primary sampling unit within strata.
  The joint form matters because scale errors of two items covary roughly with their squared correlation, the shape of the kernel.

+ Estimate $R_t dot.o R_t$ by $hat(K)_t$, with unit diagonal and off-diagonal entries
  $
    hat(r)_(t j k)^2 - hat(v)_(t j k),
  $
  where $hat(v)_(t j k)$ is the sampling variance of $hat(r)_(t j k)$ from the same clustered scores.
  Squaring a noisy correlation overstates its square by this variance, which changes with sample size.
  To first order, the correction equals replacing each square with the product of estimates from two balanced half-samples.

+ Condition the walk on these estimates through
  $
    hat(s)_o mid(|) s ~ cal(N)(s_o, V),
  $
  where the walk sets $log sigma_(t + 1)^2 = log sigma_t^2 + h_t g_t$.
  The kernel is the nearest correlation matrix to $hat(K)_t$, which need not be positive semidefinite.

+ Approximate the marginal posterior of $(log macron(omega), log psi)$, with $s$ and the growth rates integrated out, by a Gaussian at its mode, and correct draws from a Student $t$ proposal of the same shape with importance weights.
  The priors on $macron(delta)$, $macron(omega)$, and $psi$ are flat.

+ Report posterior quantiles of functionals of $Sigma_t = D_t R_t D_t$, averaging over these draws.
  #footnote[Under the flat priors, the posterior means of the trace and the norm need not exist.]
  The functionals depend on $R_t$ only through $R_t dot.o R_t$, so I evaluate them at $hat(K)_t$ without forming a valid $R_t$.
  Sampling error in $hat(K)_t$ enters through multiplier draws of the clustered scores.
