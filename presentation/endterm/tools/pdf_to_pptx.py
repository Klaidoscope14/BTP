"""Build an image-only .pptx from the Beamer PDF (one picture per slide, 16:9).

Usage:
  pdftoppm -png -scale-to-x 2560 -scale-to-y -1 presentation/presentation.pdf /tmp/png/s
  python pdf_to_pptx.py /tmp/png /tmp/raw.pptx      (needs python-pptx)
  python clean_pptx.py /tmp/raw.pptx Submission/presentation.pptx
"""
import glob, sys
from pptx import Presentation
from pptx.util import Emu
W, H = 12192000, 6858000                      # 16:9, PowerPoint's own widescreen size
prs = Presentation()
prs.slide_width, prs.slide_height = Emu(W), Emu(H)
prs.part._element.find('{http://schemas.openxmlformats.org/presentationml/2006/main}sldSz').attrib.pop('type', None)
blank = prs.slide_layouts[6]
pngs = sorted(glob.glob(sys.argv[1] + "/s-*.png"))
for i, f in enumerate(pngs, 1):
    s = prs.slides.add_slide(blank)
    pic = s.shapes.add_picture(f, 0, 0, W, H)
    pic.name = f"Slide {i}"
prs.core_properties.title = "End-term presentation"
prs.core_properties.author = "Chaitanya Saagar"
prs.save(sys.argv[2])
print(len(pngs), "slides")
