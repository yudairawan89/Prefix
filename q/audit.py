import html,json,csv,re,glob,pandas as pd,openpyxl,os,hashlib,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
url="https://downloads.ctfassets.net/o78em1y1w4i4/7xtaTxNiNcWRTeZkV86eNy/8df9934a6138c7e15817214c098deaf2/ext_list_Jul_2026.xlsx"
if not Path('q/Scopus.xlsx').exists():subprocess.run(['curl','-fsSL',url,'-o','q/Scopus.xlsx'],check=True)
refs=pd.read_csv('references.tsv',sep='\t')
def record(d):
 fn=Path('q/meta')/(d.replace('/','_')+'.json')
 if not fn.exists():subprocess.run(['curl','-fsSL','--retry','2','https://api.crossref.org/works/'+d,'-o',str(fn)],check=True)
 return json.load(open(fn))['message']
Path('q/meta').mkdir(exist_ok=True)
D=list(refs.doi)+['10.1214/20-AOS1991','10.1257/aer.97.5.1774']
for x in glob.glob('doi/*.json')+['q/20-AOS1991.json','q/aer.97.5.1774.json']:
 if Path(x).exists():
  rec=json.load(open(x))['message']
  for a in D:
   if rec['DOI'].lower()==a.lower():(Path('q/meta')/(a.replace('/','_')+'.json')).write_bytes(Path(x).read_bytes())
with ThreadPoolExecutor(5) as pool:met=list(pool.map(record,D))
iss=set(v.replace('-','') for m in met for v in m['ISSN'])
sc={}
for r in openpyxl.load_workbook('q/Scopus.xlsx',read_only=True).worksheets[0].iter_rows(min_row=2,max_col=7,values_only=True):
 for x in r[2:4]:
  if str(x) in iss or r[1]=='Decision Support Systems':sc[str(x)]=r[:7]
norm=lambda t:re.sub('[^a-z0-9]','',html.unescape(t.lower()))
out=[]
for i,m in enumerate(met):
 x=refs.iloc[i] if i<len(refs) else None
 y=m.get('published-print',m['published'])['date-parts'][0][0]
 journal=html.unescape(m['container-title'][0]);title=html.unescape(m['title'][0])
 r=next((sc[t.replace('-','')] for t in m['ISSN'] if t.replace('-','') in sc),['']*7)
 assert D[i].lower()==m['DOI'].lower()
 out.append([x.number if x is not None else 52+i-len(refs),D[i],title,journal,y,x is None or norm(x.article)==norm(title),x is None or int(x.year)==int(y),*r])
z=pd.DataFrame(out,columns='source_no doi article journal print_year title_match year_match scopus_id source_title issn eissn status coverage discontinued'.split())
z.to_csv('q/journal_audit.csv',index=False)
print(z.status.value_counts(),z.journal.nunique(),len(z[z.print_year>=2024]))
print(z[(z.status!='Active')|~z.year_match|~z.title_match].to_string())
print(sc.get('01679236'))
print('sha',hashlib.sha256(Path('q/Scopus.xlsx').read_bytes()).hexdigest())
