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

Latent opinions are Gaussian and responses coarsen them at fixed thresholds:
$
  z_(t i) iid cal(N)(mu_t, Sigma_t),
  quad
  x_(t i j) = k "iff" tau_(j, k - 1) < z_(t i j) <= tau_(j, k),
$
with $tau_(j, 0) := -infinity$ and $tau_(j, c_j) := infinity$.
This multivariate ordered probit makes two assumptions:

+ _Gaussian copula_:
  The normal margins are only a normalization, but the dependence structure is a substantive restriction.
  It is testable for any pair of items that are not both binary, since the table for items $j$ and $k$ has $c_j c_k - 1$ free cells against $c_j + c_k - 1$ parameters.

+ _Measurement invariance_:
  The thresholds $tau_j$ do not vary across years, which puts latent opinion in the same units every year.
  #footnote[This needs a test.]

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
      gamma & := P(Sigma) slash P(R)           && #h(1in) #[(reinforcement)]
$
Reinforcement is large when the high-variance items correlate with each other and small when they do not.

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

A single cross-section identifies only $R_t$ and the thresholds.
Across years, invariance adds the margins
$
  PP(x_(t j) <= k) = Phi((tau_(j k) - mu_(t j)) / sigma_(t j)),
$
which give $c_j - 1$ equations per year in the two unknowns $(mu_(t j), sigma_(t j))$.
So the answer depends on the number of categories:

- $c_j = 2$: only the ratio $(tau_j - mu_(t j)) slash sigma_(t j)$ is identified, in the joint distribution as well as the margin.
- $c_j = 3$: the mean and scale are just identified.
- $c_j >= 4$: the model is overidentified, so invariance is testable.

So the correlation $R_t$ is always identified, but the scale $sigma_(t j)$ only for items with more than two responses.

== Scale of Binary Items

Because the scale of binary items is not identified, we need to impose some structure to make progress.
A simple fix would be to sort the items into topics and let each topic have a shared scale shift, pinned down by the items with many responses.
I do a softer, data-driven version of this, loosely summarized as "similar items move similarly".
#footnote[Need to make sure this doesn't introduce bias from "using the data twice".]
Precisely, the log variances take steps
$
  log sigma_(t + 1)^2 - log sigma_t^2 ~ cal(N)(delta_t bold(1), omega_t^2 R_t dot.o R_t),
$
where $delta_t$ is the common growth in scale and $omega_t$ sets how far individual items stray from it.
#footnote[The mean could vary with item characteristics such as topic.]
Items with more than two responses identify $delta_t$ and $omega_t$, and in turn pin down the scales of the binary items they correlate with.
#footnote[Applying the same principle to the means, with steps $mu_(t + 1) - mu_t ~ cal(N)(0, nu^2 R_t)$, would let binary items inform scale themselves. This extension matters most for all-binary data.]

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

