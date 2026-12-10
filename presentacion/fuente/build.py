"""Genera la presentación autocontenida (HTML) y su PDF.

Uso:  python build.py
Salida (en la carpeta presentacion/):
  - Presentacion_YOLO_OCR.html  -> un solo archivo con imágenes y fuentes incrustadas
  - Presentacion_YOLO_OCR.pdf   -> impreso con Microsoft Edge o Chrome en modo headless
"""
import base64
import pathlib
import re
import shutil
import subprocess
import tempfile

SRC = pathlib.Path(__file__).resolve().parent
OUT = SRC.parent
NOMBRE = "Presentacion_YOLO_OCR"
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".woff2": "font/woff2"}

# Chrome primero: el lanzador de Edge a veces se desacopla y no escribe el PDF en modo headless
NAVEGADORES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def data_uri(ruta: str) -> str:
    p = SRC / ruta
    return f"data:{MIME[p.suffix.lower()]};base64," + base64.b64encode(p.read_bytes()).decode()


def construir_html() -> pathlib.Path:
    html = (SRC / "index.html").read_text(encoding="utf-8")
    # fuentes y la imagen estática
    html = re.sub(r"url\((fonts/[^)]+)\)", lambda m: f"url({data_uri(m.group(1))})", html)
    html = re.sub(r'src="(assets/[^"]+)"', lambda m: f'src="{data_uri(m.group(1))}"', html)
    # facturas: se cargan una sola vez en un mapa y el JS las reutiliza
    usadas = sorted(set(re.findall(r'data-src="(assets/[^"]+)"', html)))
    mapa = ",".join(f'"{u}":"{data_uri(u)}"' for u in usadas)
    html = html.replace("/*ASSETS*/", "window.ASSETS={" + mapa + "};", 1)
    destino = OUT / f"{NOMBRE}.html"
    destino.write_text(html, encoding="utf-8")
    print(f"HTML: {destino} ({destino.stat().st_size / 1024:.0f} KB)")
    return destino


def imprimir_pdf(html: pathlib.Path) -> None:
    exe = next((n for n in NAVEGADORES if pathlib.Path(n).exists()), None)
    if not exe:
        print("No se encontró Edge ni Chrome: abre el HTML y usa Imprimir > Guardar como PDF.")
        return
    pdf = OUT / f"{NOMBRE}.pdf"
    perfil = tempfile.mkdtemp(prefix="pdf-perfil-")
    try:
        subprocess.run([
            exe, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
            f"--user-data-dir={perfil}", "--no-pdf-header-footer", "--virtual-time-budget=4000",
            f"--print-to-pdf={pdf}", html.as_uri(),
        ], check=True, timeout=180, capture_output=True)
    finally:
        shutil.rmtree(perfil, ignore_errors=True)
    print(f"PDF:  {pdf} ({pdf.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    imprimir_pdf(construir_html())
