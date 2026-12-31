"""A single coordinate system for the printable PDF and grouped, editable SVG."""
from base64 import b64encode
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from matplotlib import get_data_path
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab import rl_config

MM = 72 / 25.4
INK = '#151d25'
MUTED = '#425260'
W = 170 * MM
FONTS = Path(get_data_path()) / 'fonts/ttf'
for face in ('DejaVuSans', 'DejaVuSans-Bold'):
    pdfmetrics.registerFont(TTFont(face, str(FONTS / (face+'.ttf'))))
rl_config.useA85 = False


class Page:
    """Lengths are points. Top origin, downward y and alphabetic text baselines."""

    def __init__(self, number, dest, title, *, basename=None):
        self.n = number
        self.h = (195 if number == 1 else 185) * MM
        self.name = basename or f'Figure_{number}_M1'
        self.pdf = dest / 'Figures' / (self.name+'.pdf')
        self.svg = dest / 'Editable' / (self.name+'.svg')
        self.canvas = Canvas(str(self.pdf), pagesize=(W, self.h), invariant=1, pageCompression=1)
        self.canvas.setTitle(f'Figure {number}. {title}')
        self.canvas.setAuthor('DMD 1×')
        self.canvas.setLineJoin(1)
        self.xml = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="170mm" height="{self.h/MM:g}mm" viewBox="0 0 {W:.5f} {self.h:.5f}" '
            'font-family="DejaVu Sans, sans-serif" stroke-linejoin="round">',
            f'<title>Figure {number}. {escape(title)}</title>',
            '<rect width="100%" height="100%" fill="white"/>',
        ]
        self.texts = []
        self.ids = set()

    @contextmanager
    def group(self, name):
        assert name not in self.ids
        self.ids.add(name)
        self.xml.append(f'<g id="{name}">')
        yield
        self.xml.append('</g>')

    def text(self, x, y, label, size=7, bold=False, color=INK, align='start', limit=None):
        label = str(label)
        font = 'DejaVuSans-Bold' if bold else 'DejaVuSans'
        width = pdfmetrics.stringWidth(label, font, size)
        if limit and width > limit + .02:
            raise ValueError(f'Figure {self.n} {label!r} too wide ({width:.1f} > {limit:.1f})')
        x0 = x - {'start': 0, 'middle': .5, 'end': 1}[align] * width
        b = x0, y - size*.76, x0 + width, y + size*.18
        assert min(b[:2]) > 0 and b[2] < W and b[3] < self.h, (label, b)
        for tx, ty, x1, y1, other in self.texts:
            if min(b[2], x1) - max(b[0], tx) > .3 and min(b[3], y1) - max(b[1], ty) > .3:
                raise ValueError(f'Text overlap in {self.name} between {label!r} and {other!r}')
        self.texts.append((*b, label))
        self.canvas.setFillColor(color)
        self.canvas.setFont(font, size)
        self.canvas.drawString(x0, self.h-y, label)
        self.xml.append(f'<text x="{x:.4f}" y="{y:.4f}" font-size="{size}" '
                        f'font-weight="{700 if bold else 400}" fill="{color}" '
                        f'text-anchor="{align}">{escape(label)}</text>')
        return width

    def path(self, vertices, color=INK, lw=.5, fill=None, closed=False):
        pts = list(vertices)
        c = self.canvas
        p = c.beginPath()
        p.moveTo(pts[0][0], self.h-pts[0][1])
        for x, y in pts[1:]:
            p.lineTo(x, self.h-y)
        if closed:
            p.close()
        if color:
            c.setStrokeColor(color)
            c.setLineWidth(lw)
        if fill:
            c.setFillColor(fill)
        c.drawPath(p, stroke=int(bool(color)), fill=int(bool(fill)))
        points = ' '.join(f'{x:.3f},{y:.3f}' for x, y in pts)
        tag = 'polygon' if closed else 'polyline'
        self.xml.append(f'<{tag} points="{points}" stroke="{color or "none"}" '
                        f'stroke-width="{lw}" fill="{fill or "none"}"/>')

    def line(self, x1, y1, x2, y2, color=INK, lw=.5):
        self.path([(x1,y1),(x2,y2)], color, lw)

    def dot(self, x, y, r, color=INK):
        self.canvas.setFillColor(color)
        self.canvas.circle(x, self.h-y, r, fill=1, stroke=0)
        self.xml.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def image(self, im, x, y, w, h, alt):
        assert min(x,y) >= 0 and x+w <= W and y+h <= self.h
        assert min(im.width/w, im.height/h)*72 >= 349.98, (im.size, w, h)
        self.canvas.drawImage(ImageReader(im), x, self.h-y-h, width=w, height=h)
        png = BytesIO()
        im.save(png, 'PNG', compress_level=4)
        src = b64encode(png.getvalue()).decode('ascii')
        self.xml.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" '
                        f'preserveAspectRatio="none" xlink:href="data:image/png;base64,{src}">'
                        f'<title>{escape(alt)}</title></image>')

    def save(self):
        self.canvas.showPage()
        self.canvas.save()
        self.xml.append('</svg>')
        self.svg.write_text('\n'.join(self.xml), encoding='utf-8')
        if self.pdf.stat().st_size >= 10_000_000:
            raise ValueError(f'{self.pdf} exceeds 10 MB')
        print(self.name, self.pdf.stat().st_size, 'bytes', flush=True)
