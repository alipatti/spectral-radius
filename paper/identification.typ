#import "@ali/template:0.3.0" as ali

= Identification <sec:identification>

A single cross-section identifies only $R_t$ and the standardized thresholds $(tau_(j k) - mu_(t j)) slash sigma_(t j)$.
Across years, invariance adds the margins
$
  PP(x_(t j) <= k) = Phi((tau_(j k) - mu_(t j)) / sigma_(t j)),
$
which give $c_j - 1$ equations per year in the two unknowns $(mu_(t j), sigma_(t j))$.
So identification depends on the number of categories:

- $c_j = 2$: only the ratio $(tau_j - mu_(t j)) slash sigma_(t j)$ is identified, in the joint distribution as well as the margin.
- $c_j = 3$: the mean and scale are just identified.
- $c_j >= 4$: the model is overidentified, so invariance is testable.

So each correlation is identified in any year in which some respondents answer both items, but the scale $sigma_(t j)$ only for items with more than two responses.

== Scale of Binary Items

Let $h_t$ be the number of years between surveys $t$ and $t + 1$.
Define the annualized growth in scale as
$
  g_t := (log sigma_(t + 1)^2 - log sigma_t^2) / h_t.
$
Only the elements of $g_t in RR^q$ corresponding to non-binary items are identified.
To identify the binary items' growth, I assume the following.

#ali.assumption(title: [Exclusion])[
  Growth is independent of the number of categories given item attributes:
  $
    g_t tack.tt c mid(|) a_t.
  $
  Here, $a_t$ could include things like the correlations $R_t$, provided categories or tags, and embeddings of the question and response text.
] <asm:exclusion>

#ali.assumption(title: [Similarity])[
  Conditional on item attributes, growth is Gaussian with a common mean and a covariance of known form:
  $
    g_t mid(|) a_t ~ cal(N)(delta_t bold(1), K(a_t)).
  $
  Here, $delta_t$ is the common growth and the kernel $K$ is known up to finitely many parameters.
  #footnote[The mean could vary with item characteristics such as topic.]
] <asm:similarity>
Exclusion says which items we may learn from, and similarity says how we learn from them.
Both assumptions are testable only among the non-binary items.

Items with more than two responses identify $delta_t$ and the kernel parameters.
For the binary items, the assumptions deliver only the distribution of their growth given the growth of the other items.
So the binary scales are identified up to the part of their growth that is orthogonal to the observed growth.
