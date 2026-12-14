#import "@ali/template:0.3.0" as ali
#import ali: cov
#show: ali.paper
#set document(title: [Reconciling Literature], author: "Alistair Pattison", date: datetime.today())
// footnotes flag open issues. this rule must come before any page content
#show footnote.entry: set text(fill: red)
#title()

Existing papers disagree about whether mass opinion has polarized.
Each paper's statistic is a functional of the latent model in `latent.typ`: the thresholds $tau$, the means $mu_t$, and the covariances $Sigma_t = D_t R_t D_t$.
#footnote[The functionals are my reading of each method. Check every subsection against the full text.]
For groups $g$, the covariance splits as $Sigma_t = W_t + B_t$ with
$
  B_t := cov(EE(z_t mid(|) g))
  quad "and" quad
  W_t := EE(cov(z_t mid(|) g)).
$
The margins depend only on the standardized thresholds
$
  kappa_(t j k) := (tau_(j k) - mu_(t j)) / sigma_(t j).
$
Tildes denote coded-scale counterparts, e.g. $tilde(R)_t$ is the correlation matrix of the coded responses $tilde(x)_(t i)$.

= Known Results

== #ali.tcite(<dimaggio-evans-bryson-1996-polarized>)

Opinion is polarized if it is far apart (dispersion), massed at the poles (bimodality), predictable across items (constraint), and different across groups (divergence).
From the GSS and the ANES they compute
$
  "dispersion" & = tilde(Sigma)_(t, j j), \
  "bimodality" & = "kurt"(tilde(x)_(t j)), \
  "divergence" & = EE(tilde(x)_(t j) mid(|) g) - EE(tilde(x)_(t j) mid(|) h), \
  "constraint" & = (q_cal(J) macron(r)_t) / (1 + (q_cal(J) - 1) macron(r)_t),
$
where $macron(r)_t$ is the mean off-diagonal entry of $tilde(R)_t$ over a domain $cal(J)$ of $q_cal(J)$ items (@...). // CLAUDE: add cronb cite
On the latent scale, kurtosis depends only on $kappa_(t j)$, constraint increases with the mean correlation in $R_t$ over the domain, and divergence aggregates to $B_(t, j j)$.

Little changes from 1972 to 1994 except abortion.
#ali.tcite(<evans-2003-update>) finds the same through 2000, and #ali.tcite(<fiorina-abrams-pope-2005-culture-war>) make the same case from item margins.

== #ali.tcite(<abramowitz-saunders-2008-polarization-myth>)

Sum each respondent's issue positions into one liberal--conservative scale.
The public is polarized if this scale is spread out and the parties sit far apart on it, especially among the engaged.
From the ANES they compute
$
  "spread" & = bold(1)^top tilde(Sigma)_t bold(1), \
     "gap" & = bold(1)^top (EE(tilde(x)_t mid(|) D) - EE(tilde(x)_t mid(|) R)),
$
for Democrats $D$ and Republicans $R$, overall and among the engaged.

Both grow through 2004, most among the engaged.
#footnote[Choose GSS items that match their ANES scale.]

== #ali.tcite(<baldassarri-gelman-2008-partisans-without-constraint>)

Issue partisanship is how well party predicts an issue position, and issue alignment is how well one issue predicts another.
For a two-party split, these are
$
    rho_(t j) & := "corr"(z_(t j), bold(1){g = D}), \
  macron(r)_t & := 2 / (q (q - 1)) sum_(j < k) R_(t, j k),
$
which they compute from Pearson correlations of coded ANES responses.
Partisanship squared is the between-party share of variance:
$
  rho_(t j)^2 = B_(t, j j) / Sigma_(t, j j).
$

Partisanship rises from 1972 to 2004 while alignment barely moves.
#ali.tcite(<kozlowski-murphy-2021-issue-alignment>) extend the series to 2016 and find that alignment rises after 2004.
#footnote[Check whether Kozlowski and Murphy use the same statistic and data.]

== #ali.tcite(<dellaposta-2020-pluralistic-collapse>)

Treat each GSS item as a node and link items by the strength of their correlation.
Polarization is consolidation: Separate clusters of opinion merge into a few large ones.
The network has weights
$
  A_(t, j k) = abs(tilde(R)_(t, j k)), quad j != k,
$
and the statistics are graph functionals of $A_t$, such as its mean and its cluster structure.
#footnote[Check how the edges are built (thresholds, partial correlations) and which graph statistics carry the result.]

Beliefs consolidate from 1972 to 2016, though alignment among the most politicized issues does not rise.

== #ali.tcite(<desmet-wacziarg-2021-cultural-divide>)

Heterogeneity is the chance that two random respondents answer differently, and the divide between groups is the share of it that group membership explains (the fixation index).
They compute
$
     H_(t j) & := 1 - sum_k PP(tilde(x)_(t j) = k)^2, \
  H_(t j)(g) & := 1 - sum_k PP(tilde(x)_(t j) = k mid(|) g)^2, \
     F_(t j) & := 1 - EE(H_(t j)(g)) / H_(t j),
$
averaged over GSS items.
Under the model, $PP(tilde(x)_(t j) <= k) = Phi(kappa_(t j k))$, and the latent analog of $F_(t j)$ is
$
  B_(t, j j) / Sigma_(t, j j).
$

Heterogeneity rises recently, and the between-group share is tiny (0.5 to 3 percent) but rising for religion and politics.

== #ali.tcite(<bertrand-kamenica-2023-coming-apart>)

Groups are distant when attitudes predict membership, measured by a classifier's out-of-sample accuracy.
With a common within-group covariance and equal group sizes, the Bayes classifier gives
$
  "accuracy" & = Phi(1 / 2 sqrt(d_t^top W_t^(-1) d_t)), \
         d_t & := EE(z_t mid(|) g) - EE(z_t mid(|) h),
$
a monotone function of the Mahalanobis distance between the group means.
#footnote[Confirm that their social-attitudes data are the GSS.]

Distance is mostly constant, except that social attitudes predict ideology better over time.

= Disagreements

All of these papers use coded responses, which carry the rescaling and drift biases of the naive estimator, and Pearson correlations of skewed items shrink as margins drift.
Comparing each coded statistic with its latent version removes this channel first.

== Flat Margins Versus Spreading Scales

#ali.tcite(<dimaggio-evans-bryson-1996-polarized>) find flat item variances and #ali.tcite(<abramowitz-saunders-2008-polarization-myth>) a spreading summed scale.
Both can hold, since
$
  bold(1)^top Sigma bold(1) = tr(Sigma) + sum_(j != k) Sigma_(j k),
$
and the second term grows with correlations even when every variance is fixed.
We split the growth of the scale into these two terms.

== Rising Partisanship Versus Tiny Between-Group Shares

#ali.tcite(<baldassarri-gelman-2008-partisans-without-constraint>) find strong partisanship and #ali.tcite(<desmet-wacziarg-2021-cultural-divide>) tiny between-group shares.
For a party split these are one object, since $rho_(t j)^2 = B_(t, j j) slash Sigma_(t, j j)$: A correlation of 0.2 is a share of 4 percent.
Both are also per-item.
The joint share is
$
  norm(B) / norm(Sigma) = tr(B) / tr(Sigma) dot (P(B) / P(Sigma))^(1 slash 2)
  quad "with" quad
  P(A) := tr(A^2) / tr(A)^2,
$
and with two groups $B$ has rank one, so $P(B) = 1$ while $P(Sigma)$ is small.
We report the joint share next to the per-item one.

== Flat Alignment Versus Consolidation

#ali.tcite(<baldassarri-gelman-2008-partisans-without-constraint>) find flat alignment, while #ali.tcite(<dellaposta-2020-pluralistic-collapse>) and #ali.tcite(<kozlowski-murphy-2021-issue-alignment>) find consolidation and rising alignment.
Mean correlation is first order in the off-diagonal entries of $R$, while concentration is second order:
$
  P(R) = 1 / q + 1 / q^2 sum_(j != k) R_(j k)^2.
$
A few strengthening correlations can move concentration and network structure without moving the mean.
The papers also differ in items (a few ANES issues versus all GSS items) and end year (2004 versus 2016).
We compute both statistics on the same items and years.

== Flat Predictability Versus Growing Gaps

#ali.tcite(<bertrand-kamenica-2023-coming-apart>) find flat predictability and #ali.tcite(<abramowitz-saunders-2008-polarization-myth>) a growing party gap.
The gap is measured along a fixed axis, and predictability relative to $W_t$.
If within-group disagreement rotates onto the between-group axis ($cos theta$ rises), the gap can grow while the Mahalanobis distance stays flat.
We report that distance next to $cos theta$.

= Other Data

- _Elites_:
  #ali.tcite(<hill-tausanovitch-2015-disconnect>) compare ideal-point dispersion $v^top Sigma_t v$ in the public and Congress, #ali.tcite(<mccarty-poole-rosenthal-2006-polarized-america>) measure congressional polarization, and #ali.tcite(<gentzkow-shapiro-taddy-2019-congressional-speech>) measure it in speech.

- _ANES_:
  #ali.tcite(<mouw-sobel-2001-abortion>) and #ali.tcite(<hare-2022-constrained-citizens>) fit ordinal latent models close to ours, #ali.tcite(<ansolabehere-rodden-snyder-2008-strength-of-issues>) show that measurement error attenuates item correlations, and #ali.tcite(<bonomi-gennaioli-tabellini-2021-identity-beliefs>) study the cultural--economic block of $R_t$.

- _Other countries_:
  #ali.tcite(<draca-schwarz-2024-ground-up>) and #ali.tcite(<desmet-ortuno-wacziarg-2025-latent-polarization>) find latent ideology types in values surveys, and #ali.tcite(<boxell-gentzkow-shapiro-2024-cross-country>) compare affective polarization across countries.

- _Affect_:
  #ali.tcite(<iyengar-etal-2019-affective-polarization>) review polarization in feelings toward the other party rather than in opinions.

#bibliography("literature.yaml")
