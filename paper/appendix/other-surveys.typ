#import "@ali/template:0.3.0" as ali

= Other Surveys <sec:other-surveys>

#figure(
  {
    image("/output/figures/other-surveys.pdf")
    ali.figure-notes[
      As in @fig:decomposition, the columns show changes in squared trace, concentration $P(R_t)$, and reinforcement since each row's first year.
      The vertical axis is logarithmic.
      The GSS, ANES, CES, and ESS each use a fixed set of questions.
      Survey lines show medians and bands show 90% intervals.
      The ESS row covers Germany.
      The House and Senate lines cover all contested roll calls in the 101st through 118th Congresses (1989–2024).
      Each Congress has its own set of rolls.
      We treat participating members as a census and plot each chamber's estimate at the opening year of each Congress.
      The seven CES questions and the roll calls are binary, so only concentration is identified.
    ]
  },
  caption: [Decomposition of Polarization Across Surveys and Roll Calls],
  placement: none,
) <fig:other-surveys>
