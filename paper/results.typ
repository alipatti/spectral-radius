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
      The log change since 1988 in the squared norm in @fig:total, split two ways on one logarithmic axis.
      The top row is the change in each factor.
      The bottom row credits each term of $norm(Sigma_t)^2 = norm(W_t)^2 + norm(B_t)^2 + 2 inner(W_t, B_t)$ with its change over the logarithmic mean of the 1988 and current squared norms.
      Each row adds up to the total's change.
      Lines are posterior medians and bands are 90% intervals.
    ]
  },
  caption: [Decomposition of Polarization],
) <fig:decomposition>

#figure(
  {
    image("/output/figures/gss-levels.pdf")
    ali.figure-notes[
      Levels behind @fig:decomposition.
      The top row is each factor of the squared norm, with scale as the mean latent variance in 1988 units.
      The bottom row is each term's share of $norm(Sigma_t)^2 = norm(W_t)^2 + norm(B_t)^2 + 2 inner(W_t, B_t)$, and the shares add up to one.
      Each panel has its own vertical axis.
      Lines are posterior medians and bands are 90% intervals.
    ]
  },
  caption: [Levels of the Factors and Party Terms],
) <fig:levels>
