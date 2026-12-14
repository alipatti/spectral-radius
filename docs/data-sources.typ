#import "@ali/template:0.3.0" as ali
#show: ali.paper
#set document(title: [Data Sources], author: "Alistair Pattison", date: datetime.today())
// footnotes flag open issues. this rule must come before any page content
#show footnote.entry: set text(fill: red)
#title()

#let sources = yaml("data-sources.yaml")

Requiring design variables rules out more candidates than anything else.
Among the candidates, only the European Social Survey and British Social Attitudes have both design variables and many items with four or more categories, which are the only items that test scale.
#footnote[Counts for candidate sources come from agent reports, not questionnaires. Verify them when writing a loader.]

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

= Notes

#list(
  tight: false,
  ..sources.map(source => [#emph(source.Source): #eval(source.Notes, mode: "markup")]),
)
