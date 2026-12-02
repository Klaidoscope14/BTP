"""Tidy a python-pptx file: drop printer settings, fix app.xml slide count/format, [Content_Types].xml first."""
import zipfile, re, sys
src, dst = sys.argv[1], sys.argv[2]
zi = zipfile.ZipFile(src)
parts = {n: zi.read(n) for n in zi.namelist() if not n.endswith('/')}
drop = [n for n in parts if 'printerSettings' in n]
for n in drop: del parts[n]
rels = parts['ppt/_rels/presentation.xml.rels'].decode()
rels = re.sub(r'<Relationship [^>]*printerSettings[^>]*/>', '', rels)
parts['ppt/_rels/presentation.xml.rels'] = rels.encode()
ct = parts['[Content_Types].xml'].decode()
ct = re.sub(r'<Default Extension="bin"[^>]*/>', '', ct)
parts['[Content_Types].xml'] = ct.encode()
n = len([p for p in parts if re.fullmatch(r'ppt/slides/slide\d+\.xml', p)])
app = parts['docProps/app.xml'].decode()
app = app.replace('<Slides>0</Slides>', f'<Slides>{n}</Slides>')
app = app.replace('On-screen Show (4:3)', 'Widescreen')
app = app.replace('Microsoft Macintosh PowerPoint', 'Microsoft Office PowerPoint')
parts['docProps/app.xml'] = app.encode()
order = ['[Content_Types].xml', '_rels/.rels'] + sorted(p for p in parts if p not in ('[Content_Types].xml', '_rels/.rels'))
with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as zo:
    for p in order:
        zo.writestr(zipfile.ZipInfo(p, (2026, 12, 2, 10, 0, 0)), parts[p], zipfile.ZIP_DEFLATED)
print(n, "slides; dropped", drop)
