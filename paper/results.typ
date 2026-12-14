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
