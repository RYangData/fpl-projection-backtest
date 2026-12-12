# archive — superseded first-generation engine

Kept for provenance, not used by anything.

- `fpl_model.py`, `optimize.py`, `simulate.py` — the original hand-rolled EP model and
  optimiser, written before the Benchwarmers teardown. Superseded by `bw_model/`.
- `gw_model.py` — a transitional engine that first introduced Poisson clean sheets and DC.
  Superseded by `bw_model/project.py`.

Why they are archived rather than deleted: the validation work compares against these, and
`decisions/2026-08-20-validation-findings.md` refers to their behaviour. Do not extend them.
