#import "@ali/template:0.3.0" as ali

= Data Sources <sec:data-sources>

#let sources = yaml("data-sources.yaml")

The first panel lists the sources I use and their coverage before sample restrictions.
The last two panels give approximate counts for other candidate surveys.
Binary questions identify latent correlations under the Gaussian copula.
Estimating changes in scale requires questions with at least three categories, and testing threshold invariance requires at least four.

#figure(
  placement: none,
  {
    set text(size: 0.85em)
    set par(justify: false)
    ali.make-table(
      sources.map(source => {
        let row = source
        let _ = row.remove("Notes")
        row
      }),
      facet: "Group",
      columns: (1fr, 1.1fr, 1.7fr, 0.9fr, 1fr, 1.2fr),
    )
  },
  caption: [Data Sources],
)

== Notes

#list(
  tight: false,
  ..sources.map(source => [#emph(source.Source): #eval(source.Notes, mode: "markup")]),
)
