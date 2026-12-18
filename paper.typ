#import "@ali/template:0.3.0" as ali
#show: ali.paper
#set document(
  title: [Public Ideological Polarization],
  author: "Alistair Pattison",
  date: datetime.today(),
)
// footnotes flag open issues. this rule must come before any page content
#show footnote.entry: set text(fill: red)
#title()

// working draft: sections live in paper/ and are ported from paper/latex/ as needed
#include "paper/model.typ"
#include "paper/estimands.typ"
#include "paper/identification.typ"
#include "paper/data.typ"
#include "paper/estimation.typ"
#include "paper/results.typ"

#bibliography("paper/references.yaml")

#show: ali.appendix
#include "paper/appendix/literature.typ"
#include "paper/appendix/data-sources.typ"
#include "paper/appendix/robustness.typ"
#include "paper/appendix/other-surveys.typ"
