#import "@ali/template:0.3.0" as ali
#import ali: cov, inner, var

// name a figure's items and their labels inline, as written by the figures command
#let items(name) = (
  json("/output/figures/" + name + ".json")
    .pairs()
    .map(((item, label)) => [“#item” (#label)])
    .join(", ", last: ", and ")
)

= Estimands <sec:estimands>

The full object $Sigma_t$ is too high-dimensional to be the headline estimand, so I focus on its Frobenius norm, which is the spread of similarity between two random respondents:
$
  norm(Sigma_t)^2 = var(inner(z_(t i) - mu_t, z_(t i') - mu_t)).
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

#figure(
  {
    image("/output/figures/gss-factor-ellipses.pdf")
    ali.figure-notes[
      One-standard-deviation contours of latent covariances for GSS item pairs in 2018, in 1988 units.
      Each panel names its vertical item first.
      Items are #items("gss-factor-ellipses").
    ]
  },
  caption: [Scale, Concentration, and Reinforcement in Item Pairs],
) <fig:factor-ellipses>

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

#figure(
  {
    image("/output/figures/gss-party-ellipses.pdf")
    ali.figure-notes[
      Within-party covariance $W_t$ around each party's mean, as in @fig:factor-ellipses.
      Values are plug-in estimates.
      Items are #items("gss-party-ellipses").
    ]
  },
  caption: [Within, Cross-Cutting, and Aligned Party Differences],
) <fig:party-ellipses>
