import sys, zipfile, csv
from xml.etree import ElementTree as ET
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
z=zipfile.ZipFile(sys.argv[1]); root=ET.fromstring(z.read('word/document.xml'))
def ct(c): return "".join(t.text or "" for t in c.iter(W+'t')).strip()
tabs=list(root.iter(W+'tbl'))
for idx,out in ((0,sys.argv[2]),(1,sys.argv[3])):
    rows=[[ct(tc) for tc in tr.findall(W+'tc')] for tr in tabs[idx].iter(W+'tr')]
    with open(out,'w',newline='',encoding='utf-8') as fh:
        csv.writer(fh).writerows(rows)
    print(f"table {idx} -> {out} ({len(rows)} rows)")
