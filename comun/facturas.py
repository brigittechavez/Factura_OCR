"""Funciones compartidas por los 3 notebooks: dataset FATURA, recortes, metricas del OCR y mejoras."""
import difflib
import re

import cv2
import numpy as np

# 8 campos que detecta YOLO (estan en las 3 particiones y tienen texto)
CLASES = ["TITLE", "NUMBER", "DATE", "DUE_DATE", "SELLER_NAME", "BUYER", "SUB_TOTAL", "TOTAL"]
MULTILINEA = {"BUYER"}                         # bloque de varias lineas (Tesseract --psm 6)
CAMPOS_CLAVE = ["NUMBER", "DATE", "DUE_DATE", "TOTAL"]   # datos que se extraen por factura
ANCHO_PDF, ALTO_PDF = 595, 841                 # Original_Format usa puntos PDF con el eje y hacia arriba


def tipo_lectura(campo):
    return "bloque" if campo in MULTILINEA else "linea"


def caja_pdf_a_px(bbox, ancho_img=ANCHO_PDF, alto_img=ALTO_PDF):
    """[[x, y], [x, y]] en puntos PDF (y hacia arriba) -> (x1, y1, x2, y2) en pixeles (y hacia abajo)."""
    (xa, ya), (xb, yb) = bbox
    sx, sy = ancho_img / ANCHO_PDF, alto_img / ALTO_PDF
    return (min(xa, xb) * sx, (ALTO_PDF - max(ya, yb)) * sy,
            max(xa, xb) * sx, (ALTO_PDF - min(ya, yb)) * sy)


def recortar(img, caja, margen=0):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = caja
    x1, y1 = max(int(np.floor(x1 - margen)), 0), max(int(np.floor(y1 - margen)), 0)
    x2, y2 = min(int(np.ceil(x2 + margen)), w), min(int(np.ceil(y2 + margen)), h)
    return img[y1:y2, x1:x2]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy + 1e-9)


def emparejar(reales, predichas, iou_min=0.5):
    """reales: [(id, clase, caja)]; predichas: [(clase, caja, conf)].
    Devuelve {id_real: (indice_pred, iou)} emparejando por clase, de mayor a menor confianza."""
    usados, pares = set(), {}
    for j in sorted(range(len(predichas)), key=lambda j: -predichas[j][2]):
        clase, caja, _ = predichas[j]
        candidatos = [(iou(caja, c), i) for i, cl, c in reales if cl == clase and i not in usados]
        if candidatos:
            v, i = max(candidatos)
            if v >= iou_min:
                usados.add(i)
                pares[i] = (j, v)
    return pares


# ---------------------------------------------------------------- metricas
def normalizar(texto):
    """Solo letras y digitos en mayuscula: 'TOTAL : 734.33 EUR' -> 'TOTAL73433EUR'."""
    return re.sub(r"[^A-Z0-9]", "", texto.upper()) if isinstance(texto, str) else ""


def distancia(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(leido, real):
    """Proporcion de caracteres errados (0 = perfecto), tope 1."""
    r, l = normalizar(real), normalizar(leido)
    return min(distancia(l, r) / max(len(r), 1), 1.0)


def lineas_encontradas(leido, real):
    """Fraccion de lineas del texto real que aparecen dentro de lo leido."""
    lineas = [normalizar(x) for x in str(real).splitlines() if normalizar(x)]
    salida = normalizar(leido)
    return sum(x in salida for x in lineas) / max(len(lineas), 1)


def evaluar(leido, real, recorte=True):
    """encontrado: todas las lineas del campo aparecen en la salida.
    exacto y cer solo tienen sentido cuando la salida es un recorte del campo (1.0 = si, 0.0 = no)."""
    fila = {"encontrado": float(lineas_encontradas(leido, real) == 1.0), "largo_salida": len(normalizar(leido))}
    if recorte:
        fila.update(exacto=float(normalizar(leido) == normalizar(real)), cer=cer(leido, real))
    return fila


# ---------------------------------------------------------------- mejora: preprocesado
def preprocesar(img, escala=3, borde=10):
    """Ampliar x3, contraste local (CLAHE) y un borde del color del fondo."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    g = cv2.copyMakeBorder(g, borde, borde, borde, borde, cv2.BORDER_CONSTANT, value=int(np.median(g)))
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------- mejora: postproceso por formato
MESES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
A_DIGITO = {"O": "0", "o": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "l": "1", "i": "1", "|": "1",
            "!": "1", "J": "1", "L": "1", "Z": "2", "z": "2", "A": "4", "S": "5", "s": "5", "G": "6",
            "T": "7", "B": "8", "g": "9", "q": "9"}
A_LETRA = {"0": "o", "1": "l", "5": "s", "8": "b", "6": "g", "|": "l", "!": "l", "$": "s"}
PARECIDAS = [{"V", "Y"}, {"M", "N"}, {"V", "W"}]
_D = r"[0-9OoQDIli|!JLZzASsGTBgq]"
RE_FECHA = re.compile(rf"(?P<d>{_D}{{1,2}})\s*[-–—~._/,]?\s*(?P<m>[A-Za-z0-9|!$]{{3}})\s*[-–—~._/,]?\s*(?P<y>{_D}{{4}})")
RE_MONTO = re.compile(rf"(?P<e>{_D}{{1,5}})\s*[.,]\s*(?P<c>{_D}{{2}})(?![0-9])")
RE_FECHA_ESTRICTA = re.compile(r"\d{2}-[A-Z][a-z]{2}-\d{4}")
RE_MONTO_ESTRICTO = re.compile(r"\d+\.\d{2}")


def _digitos(s):
    return "".join(A_DIGITO.get(ch, ch) for ch in s)


def _reales(s):
    return sum(ch.isdigit() for ch in s)


def _parecido(a, b):
    return difflib.SequenceMatcher(None, normalizar(a), normalizar(b)).ratio()


def _etiqueta(texto, opciones, minimo=0.6):
    """Etiqueta conocida ('Invoice Date:') que mejor calza con el final del texto; None si ninguna se parece.
    Se compara con el final porque la etiqueta va justo antes del valor (lo de antes puede ser texto vecino)."""
    n, candidatos = normalizar(texto), []
    for o in opciones:
        on = normalizar(o)
        if on:
            sm = difflib.SequenceMatcher(None, n[-len(on):], on)
            candidatos.append((sum(b.size for b in sm.get_matching_blocks()), sm.ratio(), o))
    buenos = [c for c in candidatos if c[1] >= 0.75]
    if buenos:            # la que mas caracteres explica; a igualdad, la mas parecida
        return max(buenos)[2]
    mejor = max(candidatos, key=lambda c: c[1], default=None)
    return mejor[2] if mejor and mejor[1] >= minimo else None


def aprender_formatos(verdad):
    """Etiquetas y formatos de valor de cada campo, aprendidos SOLO del texto real de train."""
    f = {"TITLE": sorted(verdad[verdad.campo == "TITLE"].texto.unique())}
    num = verdad[verdad.campo == "NUMBER"].texto
    f["NUMBER"] = {"etiquetas": sorted({t.rsplit(maxsplit=1)[0] for t in num}),
                   "formatos": sorted({re.sub(r"\d", "9", t.rsplit(maxsplit=1)[1]) for t in num})}
    for c in ("DATE", "DUE_DATE"):
        ts = verdad[verdad.campo == c].texto
        f[c] = {"etiquetas": sorted({t[:RE_FECHA_ESTRICTA.search(t).start()].strip() for t in ts})}
    for c in ("SUB_TOTAL", "TOTAL"):
        ts = verdad[verdad.campo == c].texto
        m = [RE_MONTO_ESTRICTO.search(t) for t in ts]
        f[c] = {"etiquetas": sorted({t[:x.start()].strip() for t, x in zip(ts, m)}),
                "monedas": sorted({t[x.end():].strip() for t, x in zip(ts, m)})}
    return f


def _post_fecha(t, f):
    ms = list(RE_FECHA.finditer(t))
    for m in reversed(ms):
        d, y = _digitos(m["d"]), _digitos(m["y"])
        mes = "".join(A_LETRA.get(ch, ch) for ch in m["m"]).capitalize()
        cerca = difflib.get_close_matches(mes, MESES, n=1, cutoff=0.6)
        if not (d.isdigit() and y.isdigit() and cerca and 1 <= int(d) <= 31 and _reales(m["d"] + m["y"]) >= 3):
            continue
        valor = f"{int(d):02d}-{cerca[0]}-{y}"
        et = _etiqueta(t[:m.start()], f["etiquetas"]) or t[:m.start()].strip()
        iso = f"{y}-{MESES.index(cerca[0]) + 1:02d}-{int(d):02d}"
        return {"texto": f"{et} {valor}".strip(), "valido": True, "valor": iso}
    return None


def _post_monto(t, f):
    for m in reversed(list(RE_MONTO.finditer(t))):
        e, c = _digitos(m["e"]), _digitos(m["c"])
        if not (e.isdigit() and c.isdigit() and _reales(m["e"] + m["c"]) >= (len(e) + 2) / 2):
            continue
        resto = t[m.end():]
        moneda = _etiqueta(resto, [x for x in f["monedas"] if normalizar(x)], minimo=0.6)
        if moneda is None:
            moneda = "$" if "$" in resto or "$" in f["monedas"] and not normalizar(resto) else ""
        et = _etiqueta(t[:m.start()], f["etiquetas"]) or t[:m.start()].strip()
        valor = f"{int(e)}.{c}"
        return {"texto": f"{et} {valor} {moneda}".strip(), "valido": True, "valor": valor}
    return None


def _compatible(fmt, valor):
    """fmt normalizado ('INV9999999') contra lo leido; devuelve (digitos corregidos, puntaje) o None."""
    digitos, exactos = [], 0
    for a, b in zip(fmt, valor):
        if a == "9":
            dig = A_DIGITO.get(b, b)
            if not dig.isdigit():
                return None
            digitos.append(dig); exactos += b.isdigit()
        else:
            if not (a == b or A_DIGITO.get(a, a) == A_DIGITO.get(b, b) or {a, b} in PARECIDAS):
                return None
            exactos += a == b
    return digitos, exactos / max(len(fmt), 1)


def _post_numero(t, f):
    n, mejor = normalizar(t), None
    for fmt in f["formatos"]:
        fn = normalizar(fmt)
        if len(n) < len(fn):
            continue
        ok = _compatible(fn, n[len(n) - len(fn):])
        if ok is None:
            continue
        digitos, puntos = ok
        prefijo = n[:len(n) - len(fn)]
        et = max(f["etiquetas"], key=lambda o: _parecido(prefijo, o))
        puntos += _parecido(prefijo, et)
        if mejor is None or puntos > mejor[0]:
            it = iter(digitos)    # rellenar el formato original: 'INV/99-99/999' -> 'INV/30-14/832'
            valor = "".join(next(it) if ch == "9" else ch for ch in fmt)
            et = et if _parecido(prefijo, et) >= 0.6 else prefijo
            mejor = (puntos, {"texto": f"{et} {valor}".strip(), "valido": True, "valor": valor})
    return mejor[1] if mejor else None


def postprocesar(campo, texto, formatos):
    """Corrige el texto segun el formato esperado del campo.
    Devuelve {'texto', 'valido' (se reconocio el formato), 'valor' (dato limpio o '')}."""
    texto = texto if isinstance(texto, str) else ""
    lineas = [" ".join(x.split()) for x in texto.splitlines()]
    lineas = [x for x in lineas if len(normalizar(x)) > 1]           # quita restos de lineas vecinas
    limpio = "\n".join(lineas)
    una = " ".join(lineas)
    r = None
    if campo == "TITLE":
        et = _etiqueta(una, formatos["TITLE"])
        r = {"texto": et, "valido": True, "valor": et} if et else None
    elif campo == "NUMBER":
        r = _post_numero(una, formatos["NUMBER"])
    elif campo in ("DATE", "DUE_DATE"):
        r = _post_fecha(una, formatos[campo])
    elif campo in ("SUB_TOTAL", "TOTAL"):
        r = _post_monto(una, formatos[campo])
    else:   # SELLER_NAME y BUYER: texto libre, no hay formato que validar
        return {"texto": limpio, "valido": bool(limpio), "valor": limpio}
    return r or {"texto": limpio, "valido": False, "valor": ""}


# ---------------------------------------------------------------- mejora: votacion entre motores
PRIORIDAD = ["paddleocr", "rapidocr", "easyocr", "tesseract", "contornos"]


def votar(lecturas):
    """lecturas: {motor: (texto, confianza)}. Gana el texto (normalizado) que mas motores leen;
    empate -> mayor confianza sumada -> motor con mas prioridad."""
    grupos = {}
    for motor, (texto, conf) in lecturas.items():
        k = normalizar(texto)
        if k:
            grupos.setdefault(k, []).append((motor, texto, conf if conf == conf else 0.0))
    if not grupos:
        return "", 0.0, 0
    clave = max(grupos, key=lambda k: (len(grupos[k]), sum(c for _, _, c in grupos[k]),
                                       -min(PRIORIDAD.index(m) for m, _, _ in grupos[k])))
    g = sorted(grupos[clave], key=lambda x: PRIORIDAD.index(x[0]))
    return g[0][1], float(np.mean([c for _, _, c in g])), len(g)
