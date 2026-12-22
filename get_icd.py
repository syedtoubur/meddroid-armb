# CPU only. Official ICD-10-CM 2027 files (CDC/NCHS, public domain) -> one small table: tabular list, alphabetical index, neoplasm table.
import base64, gzip, hashlib, io, json, re, zipfile, collections
import requests
import xml.etree.ElementTree as ET
URL = 'https://ftp.cdc.gov/pub/health_statistics/nchs/publications/ICD10CM/2027/icd10cm-table-and-index-2027.zip'
b = requests.get(URL, timeout=300, headers={'User-Agent': 'Mozilla/5.0'}); print('status', b.status_code, len(b.content), hashlib.sha256(b.content).hexdigest()); b.raise_for_status()
z = zipfile.ZipFile(io.BytesIO(b.content)); print([(i.filename, i.file_size) for i in z.infolist()])
def root(key):
    n = [x for x in z.namelist() if x.lower().endswith('.xml') and key in x.lower()]; print(key, n)
    return ET.fromstring(z.read(n[0]))
def txt(e): return re.sub(r'\s+', ' ', ''.join(e.itertext())).strip() if e is not None else ''
def title(e):
    t = e.find('title'); full = txt(t); opt = [txt(x) for x in t.iter('nemod')] if t is not None else []
    req = full
    for o in opt: req = req.replace(o, ' ')
    return re.sub(r'\s+', ' ', req).strip(), ' '.join(opt)
index, neo = [], []
def walk(e, path, out, table):
    p = path + [title(e)]
    if table: out.append([p, {c.get('col'): txt(c) for c in e.findall('cell')}])
    else: out.append([p, txt(e.find('code')), ' | '.join(txt(x) for x in e.findall('see')), ' | '.join(txt(x) for x in e.findall('seeAlso'))])
    for k in e.findall('term'): walk(k, p, out, table)
names = [x for x in z.namelist() if x.lower().endswith('.xml')]; print('all xml', names)
def load(match, out, table):
    n = [x for x in names if re.search(match, x.lower())]; print(match, n)
    for m in ET.fromstring(z.read(n[0])).iter('mainTerm'): walk(m, [], out, table)
load(r'/icd10cm-index-\d{4}\.xml$', index, False)
load(r'neoplasm', neo, True)
tab = []
for d in ET.fromstring(z.read([x for x in names if 'tabular' in x.lower()][0])).iter('diag'):
    inc = [txt(n) for k in ('inclusionTerm',) for g in d.findall(k) for n in g.findall('note')]
    tab.append([txt(d.find('name')), txt(d.find('desc')), inc])
print('index', len(index), 'neoplasm', len(neo), 'tabular', len(tab)); print(index[:4]); print(neo[:3])
for w in ('Chordoma', 'Neuroblastoma', 'Favus', 'Pseudogout', 'Leiomyosarcoma', 'Ameloblastoma'): print(w, [x for x in index if x[0][0][0].startswith(w)][:3])
out = {'source': URL, 'sha256': hashlib.sha256(b.content).hexdigest(), 'index': index, 'neoplasm': neo, 'tabular': tab}
json.dump(out, open('/kaggle/working/icd10cm_2027.json', 'w'), ensure_ascii=False, separators=(',', ':'))
import lzma
s = base64.b64encode(lzma.compress(json.dumps({k: out[k] for k in ('index', 'neoplasm', 'tabular')}, ensure_ascii=False, separators=(',', ':')).encode(), preset=9)).decode(); print('packed', len(s))
for i in range(0, len(s), 50000): print('B64 ' + s[i:i + 50000])
print('END')
