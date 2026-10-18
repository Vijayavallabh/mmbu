"""NIH-NLM-ThickBloodSmearsU adapter (registry entry nlm_malaria_thick_uninfected, download group of the same name).

Shares the thick-smear crop logic of nlm_malaria_thick_pf.py (see its docstring); adapter_args select this layout:
'NIH-NLM-ThickBloodSmearsU/Uninfected Patients/<folder>/tiled/<stem>.tiff' (1,141; 50 patients) with
'Annotations/<folder>/<stem>.txt' (WBC points only). Records are WBC counting crops (no boxes: points give none);
the dark-blob check rejects crops touching an unannotated WBC, and the seven '0'-header files (unannotated fields
that show WBCs) are skipped. Group = the folder's patient token (normalized, so TF239_15_78 and TF243_15_78R match).
"""
from data_engine.adapters.custom.nlm_malaria_thick_pf import iter_records  # noqa: F401
