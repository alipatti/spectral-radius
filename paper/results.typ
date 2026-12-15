#import "@ali/template:0.3.0" as ali
#import ali: inner

= Results <sec:results>

#figure(
  {
    image("/output/figures/gss-total.pdf")
    ali.figure-notes[
      Change since 1988 in the squared norm of the latent covariance, for GSS items asked in every year from 1988 through 2018.
      The vertical axis is logarithmic.
      The line is the posterior median and the band is a 90% interval.
    ]
  },
  caption: [Polarization],
) <fig:total>

#figure(
  {
    image("/output/figures/gss-decomposition.pdf")
    ali.figure-notes[
      Change since 1988 in each factor of the squared norm in @fig:total, on the same logarithmic axis, so the three changes add up to the total's.
      Lines are posterior medians and bands are 90% intervals.
    ]
  },
  caption: [Decomposition of Polarization],
) <fig:decomposition>

#figure(
  {
    image("/output/figures/gss-party.pdf")
    ali.figure-notes[
      Shares of the squared norm in @fig:total from the within-party term $norm(W_t)^2$, the between-party term $norm(B_t)^2$, and their cross term $2 inner(W_t, B_t)$, which add up to one.
      Each panel has its own vertical axis.
      Lines are posterior medians and bands are 90% intervals.
    ]
  },
  caption: [Between and Within Parties],
) <fig:between-within>
