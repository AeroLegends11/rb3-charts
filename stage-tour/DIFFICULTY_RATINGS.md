# Displayed guitar difficulty

Installed songs now have a display-only difficulty summary. This does not create Easy, Medium or Hard note charts; the current adapter still repeats Expert across menu difficulties.

Ratings use a 1–7 scale. When available, the rating comes from the source guitar part: Rock Band/Onyx guitar tiers 1–7, or Clone Hero `diff_guitar` 0–6 shifted to 1–7. Band ratings are not substituted for guitar ratings. The source rating is approximate when mapped to Stage Tour, especially after open notes have been omitted; those entries are labeled `adapted`.

Where the source has no guitar rating, the summary is marked `est.`. This deterministic heuristic combines active-span attack density (35%), peak two-second attack density (35%), chord frequency (15%), interval variation (10%) and sustain frequency (5%). Density saturates at 8 attacks/second and peak at 14; the other categories are fractions. The weighted result is rounded upward to a 1–7 tier. These are comparison aids, not official ratings or human playtest results. They do not fully model technique, stamina, hand movement or musical complexity.

Stage Tour receives per-song five-lane radar values instead of a copied template radar. The F8 library panel and the companion's installed library show the numeric tier and whether it is sourced or estimated. Category radar values are estimates even when the overall tier comes from the source. All current menu difficulties share the same rating because their charts are identical.
