"""NIH-NLM-ThickBloodSmearsPV adapter (registry entry nlm_malaria_thick_pv, download group of the same name).

Shares the thick-smear crop logic of nlm_malaria_thick_pf.py (see its docstring); adapter_args select this layout:
'NIH-NLM-ThickBloodSmearsPV/All_PvTk/PvTk<k>/<stem>.jpg' (3,014; 150 patients) with 'All_annotations/PvTk<k>/<stem>.txt'
(names matched on alphanumerics because PvTk21-80 drop the underscore). Only parasites are annotated ('Parasitized',
Circle 43,042 / Polygon 59), so records are parasite crops (detection + counting); WBCs are not a class here and no
blob check runs. Group = the PvTk folder.
"""
from data_engine.adapters.custom.nlm_malaria_thick_pf import iter_records  # noqa: F401
