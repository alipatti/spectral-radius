#import "@ali/template:0.3.0" as ali

= Results <sec:results>

#figure(
  {
    image("/output/figures/gss-decomposition.pdf")
    ali.figure-notes[
      Change since 1988 in the squared norm of the latent covariance and in its three factors, for GSS items asked in every year from 1988 through 2018.
      The vertical axis is logarithmic, so the factors' changes add up to the total's in every draw.
      Lines are posterior medians and bands are 90% intervals.
    ]
  },
  caption: [Decomposition of Polarization],
) <fig:decomposition>

#figure(
  {
    image("/output/figures/gss-party.pdf")
    ali.figure-notes[
      Shares of the squared norm from the between-party covariance $B_t$ and from its cross term with the within-party covariance $W_t$, and their alignment $cos theta_t$, for the GSS items in @fig:decomposition.
      Estimates are corrected for noise in the party means.
      Lines are posterior medians and bands are 90% intervals.
    ]
  },
  caption: [Between and Within Parties],
) <fig:between-within>
