"""Shared parameters for the four v0.4 lesion experiments."""
import os
from morpho import MorphoTissueParams


T = float(os.environ.get("TNF_T", 5 * 3600.0))
N, SEED, A_SRC = 40, 2, 1000.0
TP = MorphoTissueParams(A_src=A_SRC)
SCEN = {
    "Full loop": dict(),
    "TNF blocked": dict(tnf_on=False),
    "TNF made but inert": dict(w_tnf_z=0.0, w_tnf_s4=0.0, w_tnf_12=0.0),
    "Uniform P2Y12 (no localization)": dict(loc12=(0.6, 0.6, 0.6)),
}


def run_filename(nm):
    return nm.split(" (")[0].replace(" ", "_") + ".npz"
