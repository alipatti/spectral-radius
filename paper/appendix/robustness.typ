#import "@ali/template:0.3.0" as ali

= Robustness <sec:robustness>

== Jackknife Bias Correction

The bootstrap of @sec:bias-correction treats first-stage noise as Gaussian around fixed cuts.
As a check, I replace its shift with a delete-a-group jackknife that refits every first-stage estimate @kott-2001-delete-a-group.
Each year's primary sampling units, or its respondents in a survey without them, go at random into $K = 15$ groups.
Replicate $g$ drops group $g$ in every year and reweights the rest of each year by $K slash (K - 1)$.
The bias estimate is
$
  (K - 1) (1 / K sum_(g = 1)^K f(hat(theta)_((g))) - f(hat(theta)_t)).
$
