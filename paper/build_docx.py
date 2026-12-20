"""Create a native Word manuscript from the common source and high-resolution plots. Python 3, python-docx."""
from pathlib import Path
import re,zipfile
from sections import texts,main_end,breaks,supp_start,labels,equations,table_rows,column_proportions,links
from io import BytesIO
from docx import Document
from docx.shared import Pt,Inches,RGBColor
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from lxml import etree as ET
BASE=Path(__file__).resolve().parent
DEST=BASE/'Microglial_process_speed_and_convergence_bioRxiv.docx'
def element(x,**at):
    tag=OxmlElement('w:'+x)
    for k,v in at.items():tag.set(qn('w:'+k),str(v))
    return tag

def font(s,sz,bold=False,italic=False):
    s.font.name='Times New Roman'
    s.font.size=Pt(sz)
    s.font.color.rgb=RGBColor.from_string('000000')
    s.font.bold=bold
    s.font.italic=italic
    p=s.element.get_or_add_rPr()
    r=p.find(qn('w:rFonts'))
    r.attrib.clear()
    for z in ('ascii','hAnsi','cs','eastAsia'):r.set(qn('w:'+z),'Times New Roman')
def style(name,sz,bold=False,italic=False,before=0,after=6,leading=1.1,keep=False):
    s=d.styles[name] if name in d.styles else d.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
    if name!='Normal': s.base_style=d.styles['Normal']
    font(s,sz,bold,italic)
    p=s.paragraph_format
    p.line_spacing=leading
    p.space_before=Pt(before)
    p.space_after=Pt(after)
    p.keep_with_next=keep
    p.keep_together=keep
    p.widow_control=True
    for v in s.element.xpath('./w:pPr/w:pBdr'):v.getparent().remove(v)
    return s
def link(p,title,url):
    tag=OxmlElement('w:hyperlink')
    tag.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    r=p.add_run(title)
    r.font.color.rgb=RGBColor.from_string('1F5470')
    tag.append(r._r)
    p._p.append(tag)
def para(text,sty='Normal'):
    p=d.add_paragraph(style=sty)
    for part in re.split(r'(\*\*[^*]+\*\*|\[[^]]+\]\([^)]+\))',text):
        if not part:continue
        if part.startswith('**'):
            p.add_run(part[2:-2]).bold=True
        elif part.startswith('['):
            a,b=part[1:-1].split('](',1)
            link(p,a,b)
        else:p.add_run(part)
    return p
def table(block):
    rows=table_rows(block)
    small=len(rows[0])==3
    widths=[6.62*f for f in column_proportions(rows)]
    tab=d.add_table(rows=len(rows),cols=len(widths))
    tab.autofit=False
    tab.alignment=WD_TABLE_ALIGNMENT.CENTER
    pr=tab._tbl.tblPr
    edges=element('tblBorders')
    for k in ['top','bottom','insideH','insideV','left','right']:
        edges.append(element(k,val='single',sz=4,color='D9D9D9'))
    pr.append(edges)
    padding=element('tblCellMar')
    for k,t in [('top',52),('bottom',52),('left',72),('right',72)]:padding.append(element(k,w=t,type='dxa'))
    pr.append(padding)
    for j,w in enumerate(widths):tab.columns[j].width=Inches(w)
    for i,rr in enumerate(rows):
        row=tab.rows[i]
        props=row._tr.get_or_add_trPr()
        props.append(element('cantSplit'))
        if i==0:props.append(element('tblHeader'))
        for j,cell in enumerate(row.cells):
            cell.width=Inches(widths[j])
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            shade='DEE7ED' if i==0 else 'F3F6F7' if i%2==0 else 'FFFFFF'
            cell._tc.get_or_add_tcPr().append(element('shd',fill=shade))
            p=cell.paragraphs[0]
            p.style='Parameter' if small else 'Table body'
            p.alignment=WD_ALIGN_PARAGRAPH.RIGHT if j and not small else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.keep_with_next=i==0 or (len(rows)<=10 and i<len(rows)-1)
            p.add_run(rr[j]).bold=not i

d=Document()
sec=d.sections[0]
sec.page_width=Inches(8.5)
sec.page_height=Inches(11)
sec.left_margin=sec.right_margin=Inches(.93)
sec.top_margin=sec.bottom_margin=Inches(.82)
sec.header_distance=sec.footer_distance=Inches(.48)
style('Normal',12,leading=1.05)
style('Author name',13,True,after=2,keep=True)
style('Affiliation',11,after=2,keep=True)
style('Contact',11,after=6,keep=True)
style('Title',18,True,after=10,leading=1.05,keep=True)
style('Heading 1',15,True,before=11,after=6,leading=1.05,keep=True)
style('Heading 2',13,True,before=8,after=5,leading=1.05,keep=True)
style('Caption',10.5,leading=1.04,after=7)
style('Graphic',10,leading=1,after=3,before=4,keep=True)
style('Table title',11,before=4,after=5,leading=1.03,keep=True)
style('Parameter',9.65,after=0,leading=1.0)
style('Appendix',10.8,after=4,leading=1.01)
style('Formula',9,after=1,leading=1.)
style('Table body',10.5,after=0,leading=1.04)
style('Table note',10.5,before=4,after=7,leading=1.04)
rstyle=style('Reference',11,after=5,leading=1.04)
rstyle.paragraph_format.left_indent=Inches(.22)
rstyle.paragraph_format.first_line_indent=Inches(-.22)
style('Footer',10,after=0,leading=1)
style('Header',9,after=0,leading=1)
for key in ['Header','Footer']:
    d.styles[key].paragraph_format.tab_stops.clear_all()
footer=sec.footer.paragraphs[0]
footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
footer._p.append(element('fldSimple',instr='PAGE'))
header=sec.header.paragraphs[0]
header.alignment=WD_ALIGN_PARAGRAPH.RIGHT
header.add_run('Chun     /     Microglial motility and convergence').font.color.rgb=RGBColor.from_string('4D606D')
d.core_properties.author='Byeong Jae Chun'
d.core_properties.last_modified_by=''
d.core_properties.subject='Computational neuroscience'
d.core_properties.comments=''
refs=False
for index,text in enumerate(texts):
    if text.startswith('# '):
        d.core_properties.title=text[2:]
        para(text[2:],'Title')
    elif index==1:para(text,'Author name')
    elif index==2:para(text,'Affiliation')
    elif text.startswith('Correspondence to'):para(text,'Contact')
    elif text.startswith('## '):
        p=para(text[3:],'Heading 1')
        refs=text=='## References'
    elif text.startswith('### '):
        p=para(text[4:],'Heading 2')
    elif text.startswith('!['):
        alt,src=text[2:-1].rsplit('](',1)
        p=d.add_paragraph(style='Formula' if src.startswith('equations/') else 'Graphic')
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        img=p.add_run().add_picture(str(BASE/src),width=Inches(6.10 if src.endswith(('figure_3.png','figure_5.png')) else 6.45))
        img._inline.docPr.set('descr',alt)
    elif text.startswith('**Figure'):
        p=para(text,'Caption')
        if text.startswith('**Figure 2.'):p.paragraph_format.space_after=Pt(13)
        p.paragraph_format.keep_together=True
    elif text.startswith('**Table'):
        p=para(text,'Table title')
        # Some renderers ignore keep-with-next between successive table rows.
        # A large results table following a full figure needs a fresh page.
        if index<main_end and texts[index-1].startswith('**Figure ') and len(table_rows(texts[index+1]))>5:
            p.paragraph_format.page_break_before=True
    elif text.startswith('|'):table(text)
    elif text.startswith('*') and not text.startswith('**') and text.endswith('*'):
        p=para(text[1:-1],'Table note')
        p.paragraph_format.keep_together=True
    elif refs:
        p=para(text,'Reference')
        p.paragraph_format.keep_together=True
    else:
        p=para(text,'Appendix' if main_end<=index<supp_start else 'Normal')
        if len(text)<600:p.paragraph_format.keep_together=True
    if text.startswith(('### Prediction across other assays', '## Discussion', '## Data and code availability')):
        d.paragraphs[-1].paragraph_format.page_break_before=True
    if index in breaks and not text.startswith('|'):
        d.paragraphs[-1].paragraph_format.page_break_before=True
buffer=BytesIO()
d.save(buffer)
with zipfile.ZipFile(BytesIO(buffer.getvalue())) as z:
    root=ET.fromstring(z.read('word/document.xml'))
    rel=ET.fromstring(z.read('word/_rels/document.xml.rels'))
    urls={r.get('Target') for r in rel if r.get('TargetMode')=='External'}
    assert urls==links,(urls-links,links-urls)
    assert len(root.findall('.//'+qn('w:drawing')))==len(labels)+equations
    assert len(root.findall('.//'+qn('w:tr')))==sum(len(table_rows(t)) for t in texts if t.startswith('|'))
    assert not z.testzip()
DEST.write_bytes(buffer.getvalue())
check=DEST.read_bytes()
assert check==buffer.getvalue() and len(Document(BytesIO(check)).paragraphs)==len(d.paragraphs)
print('Verified',DEST,len(d.paragraphs),'paragraphs and',len(urls),'links')
