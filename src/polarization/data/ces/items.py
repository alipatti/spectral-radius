"""Code Policy Responses in the Order Given by Dagonel's Guide, Section 5.

Keep 1 for support and 2 for opposition on binary proposals. On the gun
law scale, move the status quo between stricter and less strict laws.
Exclude undecided answers and shift the 0–100 sliders to 1–101.
"""

import polars as pl

_LABELS = {
    "Abortion": {
        "abortion_scale": "Access to abortion, from never to always permitted",
        "abortion_always": "Always allow abortion as a matter of choice",
        "abortion_conditional": "Allow abortion only for rape, incest, or danger to the woman's life",
        "abortion_20weeks": "Ban abortion after 20 weeks",
        "abortion_coverage": "Allow employers to exclude abortion from insurance coverage",
        "abortion_expenditures": "Prohibit federal spending on abortions",
        "abortion_prohibition": "Prohibit all abortions",
    },
    "Environment": {
        "enviro_scale_4": "Climate change, from immediate action to no action",
        "enviro_scale": "Climate change, from immediate action to denying its occurrence",
        "enviro_airwateracts": "Strengthen enforcement of clean air or water laws even at a cost to jobs",
        "enviro_carbon": "Allow the EPA to regulate carbon dioxide emissions",
        "enviro_mpg_raise": "Raise vehicle fuel efficiency requirements",
        "enviro_mpg_lower": "Lower vehicle fuel efficiency requirements",
        "enviro_renewable_20pct": "Require at least 20 percent renewable electricity",
        "enviro_renewable": "Require minimum renewable electricity use even if prices rise",
        "enviro_vs_jobs": "Prioritize environmental protection versus jobs",
    },
    "Guns": {
        "guns_scale": "Gun sale laws, from stricter to less strict",
        "guns_bgchecks": "Require background checks for all gun sales",
        "guns_names": "Prevent state and local governments from publishing gun owners' names",
        "guns_assaultban": "Ban assault rifles",
        "guns_permits": "Ease access to concealed carry permits",
    },
    "Health Care": {
        "healthcare_aca": "Repeal the Affordable Care Act",
        "healthcare_acamandate": "Restore the individual insurance mandate",
        "healthcare_medicare": "Provide Medicare for all Americans",
        "healthcare_medicareage": "Lower the Medicare eligibility age to 50",
    },
    "Immigration": {
        "immig_border": "Increase border patrols along the Mexican border",
        "immig_deport": "Identify and deport undocumented immigrants",
        "immig_employer": "Penalize employers hiring undocumented immigrants",
        "immig_legalize": "Grant conditional legal status to undocumented immigrants",
        "immig_police": "Allow police to question suspected undocumented immigrants",
        "immig_reduce": "Halve legal immigration",
        "immig_report": "Withhold funding from police who fail to report undocumented immigrants",
        "immig_services": "Deny public services to undocumented immigrants",
        "immig_wall": "Fund border security including a wall",
    },
    "Military": {
        "military_democracy": "Use military force to spread democracy",
        "military_genocide": "Intervene militarily in genocide or civil war",
        "military_helpun": "Help the UN enforce international law militarily",
        "military_oil": "Use military force to ensure oil supplies",
        "military_protectallies": "Use military force to defend allies under attack",
        "military_terroristcamp": "Use military force to destroy a terrorist camp",
    },
    "Civil Rights": {
        "affirmativeaction": "Support to opposition for affirmative action",
        "affirmativeaction_scale": "Support to opposition for affirmative action on a seven-point scale",
        "gaymarriage_ban": "Ban same-sex marriage by constitutional amendment",
        "gaymarriage_legalize": "Legalize same-sex marriage",
        "gaymarriage_scale": "Support to opposition for a same-sex marriage ban",
    },
    "Budget": {
        "incometax_vs_salestax": "Income versus sales tax increases",
        "spending_vs_tax": "Tax increases versus spending cuts",
        "spending_education": "Increase to decrease education spending",
        "spending_healthcare": "Increase to decrease health care spending",
        "spending_infrastructure": "Increase to decrease infrastructure spending",
        "spending_police": "Increase to decrease law enforcement spending",
        "spending_welfare": "Increase to decrease welfare spending",
    },
    "Trade": {
        "trade_china": "Impose tariffs on Chinese imports",
        "trade_canmex_except": "Impose steel and aluminum tariffs exempting Canada and Mexico",
        "trade_canmex_include": "Impose steel and aluminum tariffs including Canada and Mexico",
    },
}

_CODES = {
    "abortion_scale": range(1, 5),
    "enviro_scale_4": range(1, 5),
    "enviro_scale": range(1, 6),
    "enviro_vs_jobs": range(1, 6),
    "guns_scale": (1, 3, 2),
    "affirmativeaction_scale": range(1, 8),
    "affirmativeaction": range(1, 5),
    "gaymarriage_scale": range(1, 5),
    "spending_vs_tax": range(101),
    "incometax_vs_salestax": range(101),
    **{
        name: range(1, 6)
        for name in _LABELS["Budget"]
        if name.startswith("spending_") and name != "spending_vs_tax"
    },
}


def item_metadata() -> pl.DataFrame:
    """List Ordered Questions and Their Substantive Response Codes."""
    return pl.DataFrame(
        [
            (name, label, None, topic, list(_CODES.get(name, (1, 2))))
            for topic, labels in _LABELS.items()
            for name, label in labels.items()
        ],
        schema=["item", "label", "text", "topic", "codes"],
        schema_overrides={"text": pl.String},
        orient="row",
    )


def split_versions(policy: pl.LazyFrame) -> pl.LazyFrame:
    """Separate the Four-Option Climate Scale and the Reversed 2018 Proposal."""
    early = pl.col("year") < 2010
    lower = pl.col("year") == 2018
    return policy.with_columns(
        enviro_scale_4=pl.when(early).then("enviro_scale"),
        enviro_scale=pl.when(~early).then("enviro_scale"),
        enviro_mpg_lower=pl.when(lower).then("enviro_mpg_raise"),
        enviro_mpg_raise=pl.when(~lower).then("enviro_mpg_raise"),
    )
