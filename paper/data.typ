#import "@ali/template:0.3.0" as ali

= Data <sec:data>

I use two repeated cross-sections of US adults, the General Social Survey (GSS) and the American National Election Studies (ANES).
Both release primary sampling units and strata, which give design-based standard errors, and both can be downloaded by script.
#footnote[The ANES 2008 strata are missing. Add them from the ANES errata spreadsheet.]
The headline sample is the GSS items asked in every survey year from 1988 through 2018.
The ANES sample starts in 2004.
@sec:data-sources describes both surveys, three additional data sources, and candidates for further analysis.
#footnote[Port the item selection and coding from `paper/latex/gss.tex`.]
