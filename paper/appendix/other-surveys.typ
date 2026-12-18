#import "@ali/template:0.3.0" as ali

= Other Surveys <sec:other-surveys>

#figure(
  {
    image("/output/figures/other-surveys.pdf")
    ali.figure-notes[
      As in @fig:decomposition, the columns show changes in squared trace, concentration $P(R_t)$, and reinforcement since each row's first year.
      The vertical axis is logarithmic.
      Each survey uses a fixed set of questions. Lines show medians and bands show 90% intervals.
      The ESS row covers Germany.
      The House and Senate lines show descriptive estimates for all contested roll calls in each Congress from 1989 to 2024, plotted at its opening year.
      The seven CES questions and the roll calls are binary, so only concentration is identified.
    ]
  },
  caption: [Decomposition of Polarization Across Surveys and Roll Calls],
  placement: none,
) <fig:other-surveys>
