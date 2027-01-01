"""Generate the four-page pilot report. Requires reportlab."""
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
base = json.loads((ROOT / "reports/private-pilot-baselines.json").read_text())
models = {"Rules": base["models"]["Rules"]["micro"], "CRF": base["models"]["CRF"]["micro"]}
for label, filename in [("DziriBERT", "private-pilot-dziribert.json"), ("XLM-R", "private-pilot-xlmr.json")]:
    path = ROOT / "reports" / filename
    if path.exists():
        models[label] = json.loads(path.read_text())["test"]["micro"]
c = canvas.Canvas(str(ROOT / "reports/pilot.pdf"), pagesize=A4)
c.setTitle("SOURCY NLP | Preliminary experiment")
W,H = A4
ink = colors.HexColor("#172A3A")
muted = colors.HexColor("#526777")
accent = colors.HexColor("#007F86")
light = colors.HexColor("#E8F4F2")
line = colors.HexColor("#D7E1E5")

def txt(x,y,s,size=11,font="Helvetica",color=ink):
    c.setFillColor(color); c.setFont(font,size); c.drawString(x,H-y,s)

def para(s,y, size=11, width=485, x=52, leading=16, color=ink):
    for row in simpleSplit(s, "Helvetica", size, width):
        txt(x,y,row,size,color=color); y += leading
    return y

def heading(s,y):
    txt(52,y,s,17,"Helvetica-Bold"); return y+26

def page(n,kicker,title):
    c.setFillColor(accent); c.rect(0,H-8,W,8,fill=1,stroke=0)
    txt(52,42,"SOURCY  /  NLP RESEARCH NOTE",10,"Helvetica-Bold",accent)
    txt(52,79,kicker.upper(),9,"Helvetica-Bold",muted)
    txt(52,111,title,25,"Helvetica-Bold")
    c.setStrokeColor(line); c.line(52,48,W-52,48)
    txt(52,H-32,"Preliminary pilot  •  January 2027",9,color=muted)
    txt(W-81,H-32,f"{n} / 4",9,color=muted)

page(1,"01 / Problem","Extracting fields from besoins")
y=para("Automotive requests on SOURCY mix French, Algerian Arabic and Latin-script spellings. This pilot tests whether small labelled samples can support exact extraction of explicit fields.",151)
y=heading("Task definition",y+32)
y=para("The model identifies spans for part, make, model, year, engine, side and condition. It returns evidence from the original text. Missing information stays absent.",y)
c.setFillColor(light); c.roundRect(52,H-350,491,76,9,fill=1,stroke=0)
txt(68,299,"Illustrative synthetic example",10,"Helvetica-Bold",accent)
txt(68,319,"Khasni parchoc Toyota Fortuner 2018",12,"Helvetica-Bold")
txt(68,337,"PART  /  MAKE  /  MODEL  /  YEAR",9,color=muted)
y=heading("Research question",390)
para("How does a training-only lexicon compare with a conditional random field and pretrained language encoders when only a small number of titles are labelled?",y)
y=heading("Scope",480)
para("The pilot uses request titles only. It does not evaluate compatibility, sales, demand forecasting or translation. Output values are copied spans, with no canonical catalogue mapping.",y)
c.showPage()

page(2,"02 / Method","Data and evaluation")
y=heading("Sample",151)
y=para("The export contains 347 posts, including 331 requests. A seeded permutation selected 120 request titles. Common contact patterns were removed. Descriptions were excluded. The private titles and annotations are withheld from the public repository.",y)
y=heading("Annotation",y+24)
y=para("The pilot uses 80 initial AI-assisted annotations, 37 second-pass AI annotations and 3 user-saved reviews. The AI passes are not independent human annotations. No human-human agreement or adjudication is available. All labels remain provisional.",y)
y=heading("Split and metrics",y+24)
y=para("A fixed seed of 42 produced 84 training, 18 validation and 18 test titles. Titles with normalized character similarity of at least 0.88 were grouped before splitting. This can miss paraphrases and transliterations.",y)
y=para("Precision, recall and F1 require an exact label and character-boundary match. The test split contains 61 annotated spans. Transformer checkpoints were selected by validation F1 over three epochs.",y+12)
y=heading("Methods",y+24)
para("Rules use a training-only lexicon and a year pattern. The CRF uses local token features. DziriBERT and XLM-R are fine-tuned as token classifiers with first-subtoken supervision.",y)
c.showPage()

page(3,"03 / Results","Exact-span performance")
y=para("Held-out micro F1 on 18 titles. These are exploratory single-split results.",151)
for i,(name,m) in enumerate(models.items()):
    yy=200+i*51
    txt(52,yy+11,name,11,"Helvetica-Bold")
    c.setFillColor(light); c.roundRect(145,H-yy-16,340,16,5,fill=1,stroke=0)
    c.setFillColor(accent); c.roundRect(145,H-yy-16,340*m["f1"],16,5,fill=1,stroke=0)
    txt(496,yy+11,f'{m["f1"]:.3f}',10,color=muted)
y=heading("CRF learning curve",435)
curve=base["crf_learning_curve"]
for i,(frac,v) in enumerate(curve.items()):
    txt(52, y+i*21, f'{float(frac):.0%} of training groups  ·  {v["training_records"]} titles  ·  F1 {v["test"]["f1"]:.3f}',11)
y=heading("Interpretation",530)
para("The CRF leads on this particular split. The learning curve uses nested training groups and the same test set. Small counts and provisional labels make rankings unstable. The test set contains no CONDITION spans, so performance on that field is unmeasured.",y)
c.showPage()

page(4,"04 / Next steps","Reproduce and extend")
y=heading("Reproduce the workflow",151)
y=para("The repository includes synthetic examples, a tokenizer, the baseline and transformer training code, tests and a local annotation editor. Run the synthetic workflow first. Reproducing the private pilot requires the local annotated JSONL file.",y)
y=heading("Improve the evidence",y+26)
y=para("Have a second annotator label an independent subset. Measure agreement and adjudicate differences. Ten exploratory grouped holdouts gave mean F1 of 0.536 for rules and 0.669 for the CRF. The overlapping holdouts are dependent. Expand the sample before making language-specific claims.",y)
y=heading("Product use",y+26)
y=para("A local demo displays extracted fields and their character offsets. Predictions should be reviewed before being used as structured product data. Automatic redaction can miss identifiers, so review any data before sharing it.",y)
y=heading("References",y+26)
for title,url in [
    ("Touileb, NERDz (2022)","https://aclanthology.org/2022.aacl-short.13/"),
    ("DziriBERT project","https://github.com/alger-ia/dziribert"),
    ("XLM-RoBERTa model card","https://huggingface.co/FacebookAI/xlm-roberta-base")]:
    txt(52,y,title,11,color=accent)
    c.linkURL(url,(52,H-y-3,400,H-y+12),relative=0)
    y+=20
c.showPage()
c.save()
