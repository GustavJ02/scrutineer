"""Synthetic rulebook text in the pdftotext -layout format (no real rulebook text)."""

FOOT = "Formula Student Rules 2099                Version 9.9                {n} / 4"

SYNTHETIC = f"""\
Formula Student Rules 2099
Changelog . . . . . . . . . . . . . . . . . . . . . 2
Abbreviations . . . . . . . . . . . . . . . . . . . 3
A Administrative Regulations . . . . . . . . . . . . . . . . . . . 4
A 1 Widgets . . . . . . . . . . . . . . . . . . . . 4
EV Electric Things . . . . . . . . . . . . . . . . . 4
EV 1 Batteries . . . . . . . . . . . . . . . . . . . 4

{FOOT.format(n=1)}
Changelog
Rule         Version    Change
A 1.1.2      1.0        Clarified rule
EV 1.1       1.1        Reorganized section
             1.0        Global wording change
A 1.1.3      1.0        Added a long
                        wrapped description

{FOOT.format(n=2)}
Abbreviations
FOO   Foo Bar Baz
BAR   Bar Qux

{FOOT.format(n=3)}
A 1 Widgets



A           Administrative Regulations
A 1         Widgets
A 1.1       Basics
A 1.1.1     First rule that is long enough to wrap onto a second line of text and
            continues here, see A 1.1.2 and EV 1.1.1.
A 1.1.2     Second rule. Table 1 lists values. A 1.5 mm plate is fine.
              Item        Value     Unit
              Alpha       10        mm
              Beta        20        mm
                       Table 1: Values
A 1.1.3     Perfor­
            mance rule, see Figure 2.
              ▪   a bullet   with gaps

{FOOT.format(n=4)}
EV 1 Batteries



EV Electric Things
  Vehicles (EVs)
EV 1 Batteries
EV 1.1 [EV ONLY] Cells
EV 1.1.1    Cells are glued, see the FOO.
EV 1.1.10A glued-on id.
"""
