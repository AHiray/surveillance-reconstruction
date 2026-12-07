"""Build the 24 x 36 inch poster and shared example figure from the supplied final report."""
from pathlib import Path
import json,html,textwrap
from reportlab.pdfgen import canvas
from reportlab.pdfbase.pdfmetrics import stringWidth
ROOT=Path(__file__).resolve().parents[2]; W=1728;H=2592
OUT=ROOT/'website/downloads';c=canvas.Canvas(str(OUT/'poster.pdf'),pagesize=(W,H));c.setTitle('From Forecasting to Reconstruction — research poster draft')
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="24in" height="36in" viewBox="0 0 {W} {H}">']
INK='#122e3b';TEAL='#137c83';GRAY='#526973';LIGHT='#edf5f5';GOLD='#b96c32'
def rect(x,y,w,h,color):
 c.setFillColor(color);c.rect(x,H-y-h,w,h,stroke=0,fill=1);svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
def line(x,y,x2,y2,color=INK,lw=2):
 c.setStrokeColor(color);c.setLineWidth(lw);c.line(x,H-y,x2,H-y2);svg.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{lw}"/>')
def txt(x,y,s,size=28,color=INK,bold=False):
 font='Helvetica-Bold' if bold else 'Helvetica';c.setFont(font,size);c.setFillColor(color);c.drawString(x,H-y-size,s);svg.append(f'<text x="{x}" y="{y+size*.86}" font-family="Arial,Helvetica,sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{html.escape(s)}</text>')
def para(x,y,s,width,size=27,color=INK,bold=False,leading=1.32):
 words=s.split();row='';yy=y
 for word in words:
  q=(row+' '+word).strip()
  if stringWidth(q,'Helvetica-Bold' if bold else 'Helvetica',size)>width and row:
   txt(x,yy,row,size,color,bold);yy+=size*leading;row=word
  else:row=q
 if row:txt(x,yy,row,size,color,bold);yy+=size*leading
 return yy
rect(0,0,W,H,'#ffffff');rect(0,0,W,16,TEAL)
txt(72,48,'GEORGIA TECH  /  CSE 8803 EPI  /  FALL 2026',23,TEAL,True)
txt(72,100,'From Forecasting to Reconstruction',66,INK,True)
txt(72,190,'Evaluating time series foundation models',43)
txt(72,247,'for epidemic surveillance',43)
txt(72,325,'Lucheng Fu  &  Arnav Hiray',30,INK,True)
txt(72,371,'Georgia Institute of Technology',25,GRAY)
rect(72,437,1584,180,INK)
txt(104,462,'THE TAKEAWAY',21,'#9ddbd3',True)
para(104,503,'Using both sides helps reconstruct historical gaps. Filling a sparse history does not necessarily improve its next forecast.',1500,37,'#ffffff',True,1.2)
# question and scope
x1=72;x2=900;cw=756
for x,title,body in [(x1,'Two questions, two evaluations','Can we recover a report hidden inside a historical gap? And does that reconstruction help a later forecast? We test these separately.'),(x2,'A measured target, not latent infections','Mask observed weekly case reports to score reconstruction. Return to naturally sparse wastewater to evaluate future forecasts, not unmeasured past concentrations.')]:
 txt(x,663,title,30,TEAL,True);para(x,713,body,cw,27)
# method band
txt(72,865,'METHOD  /  Predict from both sides, then use visible errors',32,INK,True)
for x,n,title,body in [(72,'1','Bidirectional forecasts','Run frozen Chronos-Bolt Small on the left prefix and reversed right suffix.'),(616,'2','Observable residuals','Extend each forecast to known reports on the opposite side. Keep the gap hidden.'),(1160,'3','Joint correction','Use learned error correlations to adjust missing horizons, then blend the paths.')]:
 txt(x,934,n,45,TEAL,True);txt(x+55,945,title,28,INK,True);para(x,1006,body,490,26)
rect(72,1140,1584,100,LIGHT)
txt(100,1157,'Corrected forecast = directional median + scale x K_GO solve(K_OO, observed standardized errors)',25)
txt(100,1201,'Learn K on training reports; preserve observations. Later reports are allowed only within the reconstruction window.',22,GRAY)
# results two panels
txt(72,1290,'RECONSTRUCTION  /  The correction helps selectively',32,INK,True)
txt(72,1360,'US measles: most gains come from two directions',28,TEAL,True)
txt(72,1410,'Long internal-gap MAE, weekly reported cases',23,GRAY)
cols=[72,475,657]; yy=1463
txt(cols[0],yy,'Method',23,GRAY,True);txt(cols[1],yy,'1966-67',23,GRAY,True);txt(cols[2],yy,'1968-69',23,GRAY,True)
for j,(name,a,b) in enumerate([('Forward only','17.01','7.05'),('Bidirectional','13.93','6.02'),('Joint correction','13.70','6.02'),('Kalman smoother','13.35','5.59')]):
 y=1510+j*51
 if j==2:rect(64,y-6,710,47,LIGHT)
 txt(72,y,name,25,bold=j==2);txt(475,y,a,25,bold=j==2);txt(657,y,b,25,bold=j==2)
para(72,1744,'Joint correction has uncertain gains over bidirectional Chronos on measles. Kalman leads on long gaps in both periods.',710,25)
line(838,1360,838,1887,'#d9e4e6')
txt(900,1360,'Chickenpox: transfer without refitting',28,TEAL,True)
txt(900,1410,'2011-2014, 20 Hungarian regions; long-gap MAE',23,GRAY)
for y,label,v,color in [(1474,'Bidirectional',17.59,'#9ab5bd'),(1569,'Joint correction',16.84,TEAL),(1664,'Kalman',17.14,'#6d7e89')]:
 txt(900,y,label,24);rect(900,y+38,560*v/20,24,color);txt(1480,y+30,f'{v:.2f}',27,INK,True)
para(900,1760,'Joint minus bidirectional: -0.75 cases; paired 95% interval [-1.255, -0.260]. Improvement in 17 of 20 regions; the difference from Kalman remains uncertain.',740,24)
# wastewater
rect(72,1942,1584,308,LIGHT)
txt(102,1968,'WASTEWATER  /  Raw sparse histories forecast best',32,TEAL,True)
para(102,2024,'12 new CDC sites. Same frozen forecaster, 56-day histories and 14-day forecasts; 381 origins and 1,746 measured targets.',690,27)
para(102,2157,'Raw beats joint filling at 10 of 12 sites.',710,28,INK,True)
for y,label,v,color in [(2022,'Raw history',.353,TEAL),(2090,'Joint fill',.377,'#9ab5bd'),(2158,'Linear fill',.398,'#9ab5bd')]:
 txt(875,y,label,23);rect(1070,y+8,410*v/.42,24,color);txt(1500,y,f'{v:.3f}',27,INK,True)
txt(875,2221,'Forecast MAE in log10(1 + copies/L); lower is better.',20,GRAY)
# final takeaway and limitations
txt(72,2298,'Recovering the average is easier than locating the peak.',31,INK,True)
para(72,2351,'In the later measles period where Chronos gained, 82% of the MSE reduction came from gap level. Artificial masks and reported counts limit inference about real missingness or infections. No earlier outbreak-detection benefit is established.',1575,25)
line(72,2476,1656,2476,'#d9e4e6')
txt(72,2492,'Full methods, references and uncertainty: final report, Sections 4-6 and Tables 2-4.',20,GRAY)
txt(72,2527,'github.com/AHiray/surveillance-reconstruction',22,TEAL,True);txt(1330,2527,'POSTER DRAFT',20,GRAY,True)
c.save();svg.append('</svg>');(OUT/'poster.svg').write_text('\n'.join(svg))
# Website figure: archived example, in report coordinates
p=json.loads((ROOT/'paper/final_study/8803_project_final_report/software/SRC/example.json').read_text());v=p['window'];hidden=p['hidden_weeks'];truth=p['hidden_truth'];joint=p['archived_joint']
# JSON joint may be full window; plot available hidden positions only.
if len(joint)==26: joint=[joint[i] for i in hidden]
def X(i):return 65+i*32
def Y(a):return 292-a/700*240
s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 370" role="img">','<rect width="940" height="370" fill="#eff6f6"/>',f'<rect x="{X(min(hidden))}" y="40" width="{32*(max(hidden)-min(hidden)+1)}" height="252" fill="#deebed"/>']
for a in [0,200,400,600]:s +=[f'<line x1="65" y1="{Y(a)}" x2="865" y2="{Y(a)}" stroke="#cedde0"/>',f'<text x="15" y="{Y(a)+5}" fill="#536973" font-family="Arial" font-size="16">{a}</text>']
s.append('<polyline fill="none" stroke="#137c83" stroke-width="4" points="'+' '.join(f'{X(i)},{Y(a)}' for i,a in zip(hidden,joint))+'"/>')
for i,a in enumerate(v):
 if a is not None:s.append(f'<circle cx="{X(i)}" cy="{Y(a)}" r="5" fill="#122e3b"/>')
for i,a in zip(hidden,truth):s.append(f'<circle cx="{X(i)}" cy="{Y(a)}" r="5" fill="none" stroke="#b96c32" stroke-width="2"/>')
for i in [0,5,10,15,20,25]:s.append(f'<text x="{X(i)}" y="318" font-family="Arial" font-size="16" fill="#536973">{i}</text>')
s +=['<text x="65" y="23" font-family="Arial" font-size="17" fill="#122e3b">Reported measles cases · Connecticut, 1950</text>','<text x="65" y="352" font-family="Arial" font-size="16" fill="#122e3b">Filled dots: visible reports</text>','<text x="340" y="352" font-family="Arial" font-size="16" fill="#b96c32">Open dots: hidden reports</text>','<text x="620" y="352" font-family="Arial" font-size="16" fill="#137c83">Line: joint estimate</text>','</svg>']
(ROOT/'website/assets/example.svg').write_text('\n'.join(s));print('Created exact-size poster PDF, editable SVG and example figure.')
