#import "@ali/template:0.3.0" as ali
#show: ali.paper
#set document(title: [Reconciling Literature], author: "Alistair Pattison", date: datetime.today())
// footnotes flag open issues. this rule must come before any page content
#show footnote.entry: set text(fill: red)
#title()

Existing papers disagree about whether mass opinion has polarized.
Each paper's statistic is a functional of the objects in the latent model, $(tau, mu_t, Sigma_t)$ and the group split $Sigma_t = W_t + B_t$.

Tildes denote coded-scale counterparts of latent objects (e.g. $tilde(R)_t$ is the correlation matrix of coded responses).

= Core Papers

#figure(
  placement: none,
  {
    set text(size: 0.85em)
    set par(justify: false)
    table(
      columns: (1.1fr, 1.2fr, 1.4fr, 1.5fr),
      align: left,
      table.header[Paper][Statistic][Functional][Finding],
      [DiMaggio, Evans, and Bryson (1996, AJS)],
      [Item variance, kurtosis, scale reliability, and group gaps],
      [$tilde(sigma)_(t j)^2$, the margins, the mean off-diagonal of $tilde(R)_t$, and $"diag"(B_t)$],
      [Little change from 1972 to 1994 outside abortion and party gaps],

      [Fiorina, Abrams, and Pope (2005)],
      [Item margins and party gaps],
      [$kappa_(t j)$ and $"diag"(B_t)$],
      [The public is moderate and has sorted, not polarized],

      [Abramowitz and Saunders (2008, JOP)],
      [Spread of a summed issue scale and party gaps],
      [$bold(1)^top tilde(Sigma)_t bold(1)$ and $bold(1)^top tilde(B)_t bold(1)$],
      [Polarization is real and growing among the engaged],

      [Baldassarri and Gelman (2008, AJS)],
      [Pairwise correlations of issues with party and with each other],
      [Entries of $tilde(R)_t$, split into party--issue and issue--issue blocks],
      [Issue partisanship rises from 1972 to 2004 but issue alignment barely moves],

      [Hill and Tausanovitch (2015, JOP)],
      [Variance of one-dimensional ideal points],
      [$v^top Sigma_t v$ for a fixed axis $v$],
      [Dispersion barely rises from 1956 to 2012 and sorting rises from about 1980],

      [DellaPosta (2020, ASR)],
      [Structure of the belief correlation network],
      [Graph functional of $abs(tilde(R)_t)$],
      [Beliefs consolidate into broader clusters from 1972 to 2016],

      [Desmet and Wacziarg (2021, EJ)],
      [Item-level heterogeneity and its between-group share],
      [$kappa_(t j)$ and the average of $B_(t, j j) slash Sigma_(t, j j)$],
      [Heterogeneity rises recently and the between-group share is tiny but growing by religion and politics],

      [Bertrand and Kamenica (2023, AEJ Applied)],
      [Predictability of group membership from attitudes],
      [$(m_g - m_h)^top W_t^(-1) (m_g - m_h)$ for group means $m_g$],
      [Mostly constant, but rising by ideology and income],
    )
  },
  caption: [Statistics as Functionals of the Latent Model],
) <tab:core>

The first four rows are the canonical debate.
The last four use the same data as we do (the GSS) or the closest method (latent scaling), so they are the sharpest comparisons.
#footnote[The functionals are my reading of each method. Only the findings of the last five rows are checked against abstracts. Check every row against the full text.]

= Disagreements to Explain

+ _Fiorina versus Abramowitz and Saunders_:
  The variance of a summed scale is
  $
    bold(1)^top Sigma bold(1) = tr(Sigma) + sum_(j != k) Sigma_(j k),
  $
  so the scale spreads out when correlations rise even if every margin stays fixed.
  Both sides can be right: the margins are flat and the sum polarizes.
  In our terms, this dispute is scale versus concentration.

+ _Baldassarri and Gelman versus DellaPosta_:
  Mean pairwise correlation is first order in the off-diagonals of $R$, while concentration is second order:
  $
    P(R) = 1 / q + 1 / q^2 sum_(j != k) R_(j k)^2.
  $
  A few correlations can strengthen a lot and move concentration and network structure while the mean barely moves.
  The studies also differ in data (ANES versus GSS) and end year (2004 versus 2016).

+ _Flat dispersion versus rising scale_:
  Hill and Tausanovitch measure variance along one axis, which misses growth of $tr(Sigma_t)$ off that axis.
  Their dispersion is also only comparable across years under an invariance assumption like ours.
  #footnote[Find out how they link scales across years.]

+ _Small between-group shares versus strong sorting_:
  Desmet and Wacziarg average a per-item share, which is close to $tr(B) slash tr(Sigma)$.
  The norm share is
  $
    norm(B) / norm(Sigma) = tr(B) / tr(Sigma) dot (P(B) / P(Sigma))^(1 slash 2).
  $
  Between-group covariance is nearly rank one, so $P(B)$ is near one while $P(Sigma)$ is small.
  A tiny trace share is therefore consistent with a large norm share.

+ _Flat predictability versus growing gaps_:
  Predictability depends on the gap between group means relative to $W$.
  If within-group disagreement rotates onto the between-group axis, i.e. $cos theta$ rises, then the gap can grow while predictability stays flat.

+ _Coding_:
  Every coded-scale statistic inherits the rescaling and drift biases of the naive estimator.
  Pearson correlations of skewed items are also attenuated, and the attenuation changes as the margins drift.

= Second Tier

- Kozlowski and Murphy (2021, Soc Sci Res): extends Baldassarri and Gelman to 2016 and finds that alignment rises after about 2004.
- Park (2018, Social Forces): correlations between domain scales, a block average of $tilde(R)_t$.
- Hare (2022, BJPS): ordinal IRT with year-varying discriminations, the closest model to ours.
- Bonomi, Gennaioli, and Tabellini (2021, QJE): one off-diagonal block of $R_t$ (cultural versus economic).
- Draca and Schwarz (2024, EJ): LDA ideology types, which a Gaussian model cannot nest.
- Broockman (2016, LSQ): one-dimensional ideal points conflate consistency with extremity, the same point as the first disagreement above.
- Ansolabehere, Rodden, and Snyder (2008, APSR): measurement error attenuates item correlations, a caveat for every $tilde(R)_t$ row.
#footnote[This list is from memory and subagent reports. Verify each entry, then add all cited papers to `paper/refs.bib`.]
