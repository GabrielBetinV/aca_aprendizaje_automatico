"""Crea un póster con enlaces y QR sin realizar peticiones a los destinos."""
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
from ipaddress import ip_address

import qrcode
from reportlab.pdfgen import canvas
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.lib.colors import HexColor
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link

BASE = Path(__file__).resolve().parent / 'recursos' / 'base_poster.pdf'
TITULOS = ['Repositorio y notebook','Aplicación Streamlit','Video en YouTube']

def revisar(valor,i):
    url = valor.strip()
    try:
        datos=urlsplit(url)
        host=(datos.hostname or '').lower()
        puerto=datos.port
    except ValueError:
        raise ValueError(f'Revisa la dirección de {TITULOS[i]}.') from None
    try:
        local=not ip_address(host).is_global
    except ValueError:
        local=host.endswith(('.local','.localhost','.invalid','.test')) or '.' not in host
    if (len(url)>300 or datos.scheme!='https' or not host or local or datos.username
        or datos.password or puerto not in [None,443] or any(c.isspace() for c in url)):
        raise ValueError(f'Usa una URL HTTPS pública válida para {TITULOS[i]} de hasta 300 caracteres.')
    if i==2 and (not (host in ['youtu.be','youtube.com'] or host.endswith('.youtube.com'))
                 or datos.path in ('','/')):
        raise ValueError('Indica la dirección del video en YouTube.')
    return url

def crear_pdf(autor,urls):
    """Incorpora tres destinos HTTPS al PDF base. No modifica el original."""
    autor=' '.join(autor.split())
    if not autor or len(autor)>155 or len(urls)!=3:
        raise ValueError('Ingresa los integrantes y los tres enlaces públicos.')
    enlaces=[revisar(url,i) for i,url in enumerate(urls)]
    base=PdfReader(BASE).pages[0]
    w,h=float(base.mediabox.width),float(base.mediabox.height)
    buf=BytesIO()
    cv=canvas.Canvas(buf,pagesize=(w,h))
    cv.setFillColor(HexColor('#FFFFFF'))
    size=18
    while stringWidth(autor,'Helvetica',size)>735 and size>14:
        size-=1
    lines=simpleSplit(autor,'Helvetica',size,735)
    if len(lines)>2:
        raise ValueError('Acorta los nombres para que quepan en dos líneas.')
    cv.setFont('Helvetica',size)
    for j,s in enumerate(lines):
        cv.drawString(47,h-(213 if len(lines)==1 else 204)-j*18,s)
    rects=[]
    for i,(nombre,url) in enumerate(zip(TITULOS,enlaces)):
        x=47+i*373
        qr=qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M,box_size=9,border=4)
        qr.add_data(url)
        qr.make(fit=True)
        png=BytesIO()
        qr.make_image(fill_color='#061E2C',back_color='white').save(png,format='PNG')
        png.seek(0)
        cv.drawImage(ImageReader(png),x,h-1602,82,82)
        cv.setFont('Helvetica-Bold',18)
        cv.setFillColor(HexColor('#80E9CD'))
        cv.drawString(x+97,h-1553,nombre)
        cv.setFont('Helvetica',14)
        cv.setFillColor(HexColor('#FFFFFF'))
        cv.drawString(x+97,h-1578,'Haz clic o escanea el código')
        rects.append((x,h-1602,x+344,h-1520))
    cv.save()
    buf.seek(0)
    base.merge_page(PdfReader(buf).pages[0])
    writer=PdfWriter()
    writer.add_page(base)
    writer.add_metadata({'/Title':'ACA 1 · Retención a 90 días','/Author':autor})
    for rect,url in zip(rects,enlaces):
        writer.add_annotation(page_number=0,annotation=Link(rect=rect,url=url))
    out=BytesIO()
    writer.write(out)
    return out.getvalue()
