"""Typeset the manuscript equations as vector PDF and a high-resolution Word fallback."""
from io import BytesIO
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib.mathtext import MathTextParser
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
out=HERE/'equations'
out.mkdir(exist_ok=True)
plt.rcParams.update({'mathtext.fontset':'stix','font.family':'STIXGeneral','pdf.fonttype':42})
parser=MathTextParser('path')
from sections import formulas as eqs
for i,eq in enumerate(eqs,1):
    eq='$'+eq+'$'
    size=12.
    w,h,depth,*_=parser.parse(eq,dpi=72,prop=FontProperties(size=size))
    size=min(12.,12.*423/w)
    w,h,depth,*_=parser.parse(eq,dpi=72,prop=FontProperties(size=size))
    if w>=432 or size<=9:
        raise ValueError(f"Equation A{i} is too long for one readable line. Split this display in appendix.md. {eq}")
    H=max(19,h+6)
    f=plt.figure(figsize=(470/72,H/72),dpi=150)
    f.text(.47,.5,eq,ha='center',va='center',fontsize=size,color='#10171A')
    f.text(.992,.5,f'(A{i})',ha='right',va='center',fontsize=10.25,color='#344D5D')
    for ext in ['pdf','png']:
        b=BytesIO()
        f.savefig(b,format=ext,dpi=440,facecolor='white')
        (out/f'eq_{i:02d}.{ext}').write_bytes(b.getvalue())
    plt.close(f)
    print(i,round(size,1),w,H)
