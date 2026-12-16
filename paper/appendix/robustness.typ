#import "@ali/template:0.3.0" as ali

= Robustness <sec:robustness>

#figure(
  {
    image("/output/figures/gss-robustness.pdf")
    ali.figure-notes[
      Log growth from 1988 to 2018 in the squared norm and its factors, as in @fig:decomposition, under fits that each change one choice.
      Points are posterior medians and bars are 90% intervals.
      The colored line and band are the headline's median and 90% interval.
      Each panel has its own axis, labeled in percent changes.
    ]
  },
  caption: [Robustness of Growth],
  placement: none,
) <fig:robustness>

#figure(
  {
    image("/output/figures/gss-copula.pdf")
    ali.figure-notes[
      For each year and each pair of GSS items with at least three categories, the best bivariate normal $tilde(p)$ for the weighted table of joint answers $hat(p)$, fit with free cuts for that pair and year.
      Its likelihood ratio statistic and degrees of freedom are
      $
        G^2 = 2 n_"eff" sum_(k l) hat(p)_(k l) log(hat(p)_(k l) / tilde(p)_(k l)),
        quad
        "df" = c_j c_(j') - c_j - c_(j'),
      $
      where $n_"eff"$ matches the trace of the multinomial covariance of $hat(p)$ to its design-based estimate.
      The vertical axis is the misfit per degree of freedom,
      $
        "RMSEA" = sqrt(max(G^2 - "df", 0) / ("df" dot n_"eff")),
      $
      which unlike $G^2$ does not grow with the sample.
      Points are pair-years and the line is their median regression on year.
    ]
  },
  caption: [Misfit of the Gaussian Copula],
) <fig:copula>

== Jackknife Bias Correction <sec:jackknife>

The bootstrap of @sec:bias-correction draws first-stage noise from a linearization, as Gaussian.
As a check, I replace its shift, in the kernel and in every reported functional, with a delete-a-group jackknife that refits every first-stage estimate @kott-2001-delete-a-group.
Each year's primary sampling units, or its respondents in a survey without them, go at random into $K = 15$ groups.
Replicate $g$ drops group $g$ in every year and reweights the rest of each year by $K slash (K - 1)$.
The bias estimate is
$
  (K - 1) (1 / K sum_(g = 1)^K f(hat(theta)_((g))) - f(hat(theta)_t)).
$
