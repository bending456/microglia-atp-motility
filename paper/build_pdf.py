"""Compose the preprint with selectable text, embedded fonts and vector figures.
Python 3 with reportlab, pypdf and four Times New Roman TTF files (set FONT_DIR if needed).
"""
import html, io, os, re
from copy import copy
from pathlib import Path

from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import NameObject, TextStringObject
from sections import (BASE as HERE, texts, main_end, breaks, supp_start, labels, equations,
                      table_rows, column_proportions, links)

OUTPUT=HERE/'Microglial_process_speed_and_convergence_bioRxiv.pdf'
for suffix,name in [('', 'TNR'),('bd','TNRB'),('i','TNRI'),('bi','TNRBI')]:
    pdfmetrics.registerFont(TTFont(name,str(Path(os.getenv('FONT_DIR','C:/Windows/Fonts'))/('times'+suffix+'.ttf'))))
pdfmetrics.registerFontFamily('TNR',normal='TNR',bold='TNRB',italic='TNRI',boldItalic='TNRBI')
W,H=612,792
X=68
width=W-2*X
top=H-58
bottom=53
room=top-bottom
main='#131A1E'
head='#122F40'
def style(n,sz,leading,face='TNR',color=main,**kw):
    return ParagraphStyle(n,fontName=face,fontSize=sz,leading=leading,
             textColor=colors.HexColor(color),spaceBefore=0,spaceAfter=0,
             splitLongWords=1,allowWidows=0,allowOrphans=0,**kw)
app=style('appendix',10.9,12.85)
normal=style('body',11.65,14.15)
prose=style('prose',11.65,14.35)
title=style('title',19.8,22.8,'TNRB',head)
h1=style('h1',15,17,'TNRB',head)
h2=style('h2',12.8,15.1,'TNRB',head)
cap=style('caption',10.65,12.45)
note=style('note',10.55,12.15)
reference=style('cite',10.65,13.0,leftIndent=15,firstLineIndent=-15)
author=style('name',13,15.5,'TNRB')
details=style('details',11.5,13.6)
refs=texts.index('## References')
discussion=texts.index('## Discussion') if '## Discussion' in texts else refs

def rich(s):
    s=html.escape(s, quote=False)
    s=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',s)
    return re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'<link href="\2" color="#185774">\1</link>',s)

def make_table(s):
    rows=table_rows(s)
    commands=[('VALIGN',(0,0),(-1,-1),'MIDDLE'),
              ('TOPPADDING',(0,0),(-1,-1),2.45),('BOTTOMPADDING',(0,0),(-1,-1),2.45),
              ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F3F6F7')]),
              ('LINEBELOW',(0,0),(-1,-1),.35,colors.HexColor('#CFD8DD')),
              ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#DEE7ED'))]
    size,leading=(10.65,11.85) if rows[0][0]=='Study and model' else (9.8,11.1)
    def cell(v,i,j):
        align=2 if j and len(rows[0])>3 else 0
        return Paragraph(rich(v),style('cell',size,leading,'TNR' if i else 'TNRB',
                                        main if i else head,alignment=align))
    cells=[[cell(v,i,j) for j,v in enumerate(row)] for i,row in enumerate(rows)]
    return Table(cells,colWidths=[width*x for x in column_proportions(rows)],
                 style=TableStyle(commands),repeatRows=1)

class Piece:
    def __init__(self,i,s):
        self.idx=i
        self.graph=None
        self.space=6.5
        self.pre=0
        self.w=width
        self.figure=self.formula=False
        self.heading=s.startswith('#')
        self.keep=self.heading or s.startswith('**Table ') or i<4
        self.forced=i in breaks
        f=normal if i<discussion else prose
        if main_end<=i<supp_start:
            f=app
            self.space=4.4
        if s.startswith('!['):
            fname=Path(s.rsplit('](',1)[1][:-1]).with_suffix('.pdf')
            self.formula=fname.parent.name=='equations'
            self.figure=not self.formula
            self.keep=self.figure
            self.graph=PdfReader(HERE/fname).pages[0]
            b=self.graph.mediabox
            self.w=470 if self.formula else 447 if fname.name=='figure_5.pdf' else width
            self.h=self.w*float(b.height)/float(b.width)
            self.space=2 if self.formula else 4
            self.pre=0 if self.formula else 3
            return
        if s.startswith('|'):
            self.obj=make_table(s)
            self.keep=i+1<len(texts) and texts[i+1].startswith('*') and not texts[i+1].startswith('**')
            self.space=4
        else:
            if s.startswith('# '): f=title; s=s[2:]; self.space=11
            elif s.startswith('## '): f=h1; s=s[3:]; self.space=5; self.pre=5
            elif s.startswith('### '): f=h2; s=s[4:]; self.space=5; self.pre=3.5
            elif s.startswith('**Figure '): f=cap; self.space=10
            elif s.startswith('**Table '): f=cap; self.space=5; self.pre=2
            elif s.startswith('*') and not s.startswith('**') and s.endswith('*'):
                f=note; s=s[1:-1]; self.space=8
            elif i==1: f=author; self.space=2
            elif 2<=i<=3: f=details; self.space=2 if i==2 else 7
            elif refs<i<main_end: f=reference; self.space=6
            self.obj=Paragraph(rich(s),f)
        self.h=self.obj.wrap(width,10000)[1]

def height(group):
    return sum(p.h+p.pre+p.space for p in group)-group[0].pre-group[-1].space

def fit_figure(group):
    """Keep a figure with its caption and any immediately preceding heading."""
    for idx,p in enumerate(group):
        if not p.figure:
            continue
        first=idx
        while first>0 and group[first-1].heading:
            first-=1
        last=idx+2
        if idx+1>=len(group) or not texts[group[idx+1].idx].startswith('**Figure '):
            raise ValueError(f'Missing caption after {texts[p.idx]}')
        # One supplementary figure with commentary was intended per source page.
        if p.idx>=supp_start and sum(v.figure for v in group)==1:
            if height(group)-room<=p.h*.20:
                first,last=0,len(group)
        excess=max(0,height(group[first:last])-room)
        if excess:
            if excess>=p.h*.40:
                raise ValueError(f'Caption too long for {texts[p.idx]}')
            p.w*=1-excess/p.h
            p.h-=excess

def split_large(p):
    """Use native line or row boundaries for exceptionally long blocks."""
    if p.h<room-94 or p.graph:
        return [p]
    parts=p.obj.split(width,min(room-100,p.h*.55))
    if len(parts)<2:
        return [p]
    result=[]
    for index,part in enumerate(parts):
        f=copy(p)
        f.obj=part
        f.forced=p.forced and index==0
        f.keep=p.keep and index==len(parts)-1
        f.h=part.wrap(width,10000)[1]
        if index: f.pre=0
        if index<len(parts)-1: f.space=0
        result.extend(split_large(f))
    return result

def paginate(group):
    """Minimise page count and balance white space over whole blocks.

    Explicit source breaks are handled by the caller. Headings, figure captions
    and table titles stay with their content. Only a short appendix overrun may
    shrink an entire page, by at most five percent.
    """
    fit_figure(group)
    if main_end<=group[0].idx<supp_start and height(group)<=room/.95:
        return [group]
    n=len(group)
    scores={n:(0.,None)}
    for i in reversed(range(n)):
        for j in range(i+1,n+1):
            available=room-height(group[i:j])
            if available<-1e-6: break
            if j not in scores or (j<n and group[j-1].keep): continue
            penalty=(available/room)**2
            if j<n:
                after=group[j]
                if after.heading: penalty-=.02
                if after.formula: penalty+=.22
                if group[j-1].formula and after.formula: penalty+=.1
            cost=1+penalty+scores[j][0]
            if i not in scores or cost<scores[i][0]:
                scores[i]=(cost,j)
    if 0 not in scores:
        raise ValueError(f'Cannot fit manuscript blocks {group[0].idx}–{group[-1].idx} on pages')
    result=[]
    i=0
    while i<n:
        j=scores[i][1]
        result.append(group[i:j])
        i=j
    return result

def pages():
    group=[]
    for i,t in enumerate(texts):
        p=Piece(i,t)
        if group and p.forced:
            yield from paginate(group)
            group=[]
        group.extend(split_large(p))
    if group: yield from paginate(group)

def compose():
    sections=list(pages())
    base=io.BytesIO()
    doc=canvas.Canvas(base,pagesize=(W,H),initialFontName="TNR",pageCompression=1)
    places=[]
    bookmarks=[]
    for page,group in enumerate(sections):
        needed=height(group)
        scale=min(1.,room/needed)
        print(page+1,group[0].idx,group[-1].idx,round(needed,1),'pt, scale',round(scale,3))
        assert scale>=.95-1e-6
        doc.setFont('TNR',9.2)
        doc.setFillColor(colors.HexColor('#445963'))
        if page:
            doc.drawString(X,H-33,'Chun')
            doc.drawRightString(W-X,H-33,'Microglial motility and convergence')
        doc.drawCentredString(W/2,29,str(page+1))
        doc.saveState()
        doc.translate(W*(1-scale)/2,top*(1-scale))
        doc.scale(scale,scale)
        y=top
        for j,piece in enumerate(group):
            i=piece.idx
            if j:y-=piece.pre
            y-=piece.h
            assert top+(y-top)*scale>=bottom-1e-5
            if piece.graph:
                places.append((page,piece.graph,(W-piece.w*scale)/2,top+(y-top)*scale,
                               piece.w*scale/float(piece.graph.mediabox.width)))
            else:
                piece.obj.drawOn(doc,X,y)
            if texts[i].startswith('## '):bookmarks.append((texts[i][3:],page))
            if re.match(r'^### [AS]\d+\.',texts[i]) and i>=main_end:bookmarks.append((texts[i][4:],page))
            y-=piece.space
        doc.restoreState()
        doc.showPage()
    doc.save()
    base.seek(0)
    pdf=PdfReader(base)
    writer=PdfWriter()
    for page in pdf.pages:writer.add_page(page)
    for p,fig,x,y,scale in places:
        writer.pages[p].merge_transformed_page(fig,Transformation().scale(scale).translate(x,y))
    for k,p in bookmarks:writer.add_outline_item(k,p)
    for p in writer.pages:p.compress_content_streams()
    assert len(places)==len(labels)+equations
    writer.pdf_header='%PDF-1.7'
    writer.add_metadata({'/Title':texts[0][2:],'/Author':'Byeong Jae Chun','/Subject':'Computational neuroscience','/Creator':'ReportLab and Matplotlib'})
    writer.root_object[NameObject('/Lang')]=TextStringObject('en-GB')
    buf=io.BytesIO()
    writer.write(buf)
    result=PdfReader(io.BytesIO(buf.getvalue()))
    combined='\n'.join(p.extract_text() for p in result.pages)
    assert all(f'Figure {i}.' in combined for i in labels)
    assert len(result.pages)==len(sections)
    uris={x.get_object()['/A']['/URI'] for pg in result.pages for x in pg.get('/Annots',[]) if '/A' in x.get_object()}
    assert uris==links,(uris-links,links-uris)
    OUTPUT.write_bytes(buf.getvalue())
    print(len(links),'distinct links in',OUTPUT.name)

if __name__=='__main__':
    compose()
