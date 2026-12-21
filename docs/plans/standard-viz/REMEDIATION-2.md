# Remediation 2 (verification attempt 2)

Gaps from the verifier:
1. S1: the sim-overlay mockup titles the orientation panel "EE orientation error vs goal"; the real-page mockup says "EE orientation vs goal". Built page used one title for both.
2. S1: both mockups show a visible "3D view: arm, EE path, goal" header with an "always" tag over the 3D view; the built page had it only in the section metadata.

Fixes (sub-lead, `viz/page_figure.py`): the orientation title is "EE orientation error vs goal" when a sim replay is drawn and "EE orientation vs goal" otherwise; two annotations draw the 3D header and the "always" tag over the scene.
