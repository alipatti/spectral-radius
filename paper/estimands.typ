#import "@ali/template:0.3.0" as ali
#import ali: cov, inner, var

// the year, base year, and items of a figure, as written by the figures command
#let figure-data(name) = json("/output/figures/" + name + ".json")

// name a figure's items and their labels inline
#let items(name) = {
  let entries = figure-data(name).items.pairs().map(((item, label)) => [“#item” (#label)])
  if entries.len() == 2 { entries.join(" and ") } else { entries.join(", ", last: ", and ") }
}

// the figure's years in its base year's units
#let years(name) = {
  let data = figure-data(name)
  [in #data.years.map(str).join(" and "), in #data.base units]
}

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
      One-standard-deviation contours of latent covariances for GSS item pairs #years("gss-factor-ellipses").
      Pairs are illustrative, chosen from all pairs for showing each factor most clearly.
      Each panel names its vertical item first.
      Items are #items("gss-factor-ellipses").
    ]
  },
  caption: [Scale, Concentration, and Reinforcement in Item Pairs],
) <fig:factor-ellipses>

#figure(
  {
    image("/output/figures/gss-endpoint-ellipses.pdf")
    ali.figure-notes[
      One item pair #years("gss-endpoint-ellipses"), as in @fig:factor-ellipses.
      Bubbles are the weighted shares of each pair of responses, placed at the responses' latent means.
      Items are #items("gss-endpoint-ellipses").
    ]
  },
  caption: [One Item Pair in the First and Last Years],
) <fig:endpoint-ellipses>

#figure(
  {
    image("/output/figures/gss-model-ellipses.pdf")
    ali.figure-notes[
      The latent covariance of one item pair #years("gss-model-ellipses"), estimated from each year alone and drawn around that year's latent mean, on axes that are not centered.
      White lines are the estimated cuts between response categories, which are the same in every year.
      Each region is shaded by the weighted share giving that pair of responses.
      Items are #items("gss-model-ellipses").
    ]
  },
  caption: [Latent Distribution and Responses for One Item Pair],
) <fig:model-ellipses>

== Between Versus Within Groups

For a respondent with opinion $z$ in group $g$, the covariance decomposes as
$
          Sigma & = W + B, \
  norm(Sigma)^2 & = norm(W)^2 + norm(B)^2 + 2 norm(W) norm(B) cos theta,
$
where
$
          B & := cov(EE(z mid(|) g))                          && #h(1in) #[(covariance between groups)] \
          W & := EE(cov(z mid(|) g))                          && #h(1in) #[(covariance within groups)] \
  cos theta & := inner(W, B) / (norm(W) norm(B)) in [0, 1] && #h(1in) #[(alignment)]
$
The alignment rises as within-group disagreement rotates onto between-group disagreement.

#figure(
  {
    image("/output/figures/gss-party-ellipses.pdf")
    ali.figure-notes[
      Within-party covariance $W_t$ around each party's mean, as in @fig:factor-ellipses.
      Values are shares of $norm(Sigma_t)^2$, with between covariances corrected for noise in the group means.
      Items are #items("gss-party-ellipses").
    ]
  },
  caption: [Within, Cross-Cutting, and Aligned Party Differences],
) <fig:party-ellipses>
