"""Los 5 motores OCR de la guia con la misma interfaz:
leer(motor, img_bgr, tipo) -> {'leido', 'conf', 'ms', 'error'}.
tipo: 'linea' (un renglon), 'bloque' (varios renglones) o 'pagina' (factura completa)."""
import os
import time

import cv2
import numpy as np

MOTORES = ["tesseract", "contornos", "easyocr", "rapidocr", "paddleocr"]
PSM = {"linea": 7, "bloque": 6, "pagina": 3}
_motores = {}


def _ordenar(items):
    """items: [(caja 4x2, texto, conf)] -> (texto en orden de lectura, confianza media)."""
    filas = []
    for caja, texto, conf in items:
        if not str(texto).strip():
            continue
        p = np.asarray(caja, dtype=float).reshape(-1, 2)
        filas.append(((p[:, 1].min() + p[:, 1].max()) / 2, p[:, 1].max() - p[:, 1].min(), p[:, 0].min(),
                      str(texto).strip(), float(conf)))
    if not filas:
        return "", 0.0
    alto = max(np.median([f[1] for f in filas]), 1.0)
    filas.sort(key=lambda f: f[0])
    lineas, actual = [], [filas[0]]
    for f in filas[1:]:
        if abs(f[0] - np.mean([g[0] for g in actual])) > alto / 2:
            lineas.append(actual)
            actual = []
        actual.append(f)
    lineas.append(actual)
    texto = "\n".join(" ".join(f[3] for f in sorted(l, key=lambda f: f[2])) for l in lineas)
    return texto, float(np.mean([f[4] for f in filas]))


# ---------------------------------------------------------------- creacion (una sola vez por motor)
def _crear(motor):
    if motor in ("tesseract", "contornos"):
        import pytesseract
        pytesseract.get_tesseract_version()          # falla aqui si Tesseract no esta instalado
        return pytesseract
    if motor == "easyocr":
        import easyocr, torch
        return easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
    if motor == "rapidocr":
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            from rapidocr import RapidOCR
        return RapidOCR()
    if motor == "paddleocr":
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")   # no revisar conexion en cada carga
        from paddleocr import PaddleOCR
        try:    # PaddleOCR 3.x; enable_mkldnn=False evita el error de oneDNN del laboratorio
            return ("v3", PaddleOCR(lang="en", use_doc_orientation_classify=False, use_doc_unwarping=False,
                                    use_textline_orientation=False, enable_mkldnn=False))
        except (TypeError, ValueError):   # PaddleOCR 2.x
            return ("v2", PaddleOCR(lang="en", use_angle_cls=False, show_log=False, enable_mkldnn=False))
    raise ValueError(f"motor desconocido: {motor}")


def _motor(nombre):
    if nombre not in _motores:
        try:
            _motores[nombre] = _crear(nombre)
        except Exception as e:      # se recuerda el fallo para no reintentar en cada recorte
            _motores[nombre] = e
    m = _motores[nombre]
    if isinstance(m, Exception):
        raise RuntimeError(f"{nombre} no disponible: {type(m).__name__}: {m}")
    return m


# ---------------------------------------------------------------- lectura de cada motor
def _tesseract(img, tipo):
    pt = _motor("tesseract")
    d = pt.image_to_data(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), config=f"--psm {PSM[tipo]}",
                         output_type=pt.Output.DICT)
    lineas = {}
    for i, t in enumerate(d["text"]):
        if t.strip():
            clave = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            lineas.setdefault(clave, []).append((d["left"][i], t, float(d["conf"][i])))
    texto = "\n".join(" ".join(t for _, t, _ in sorted(v)) for _, v in sorted(lineas.items()))
    confs = [c for v in lineas.values() for _, _, c in v if c >= 0]
    return texto, (float(np.mean(confs)) / 100 if confs else 0.0)


def _contornos(img, tipo):
    """Binariza, separa renglones y caracteres por contorno, y lee cada caracter con --psm 10."""
    if tipo == "pagina":
        raise ValueError("contornos no se usa sobre la pagina completa")
    pt = _motor("contornos")
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    con_tinta = np.r_[False, b.sum(axis=1) > 0, False]
    bordes = np.flatnonzero(np.diff(con_tinta.astype(int)))
    renglones = []
    for ya, yb in zip(bordes[::2], bordes[1::2]):
        if yb - ya < 4:
            continue
        linea = b[ya:yb]
        cnts, _ = cv2.findContours(linea, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cajas = []
        for x, _, w, _ in sorted(cv2.boundingRect(c) for c in cnts):
            if cajas and x < cajas[-1][1] - 1:          # se solapan en x (la i y su punto)
                cajas[-1][1] = max(cajas[-1][1], x + w)
            else:
                cajas.append([x, x + w])
        texto, fin = "", None
        for xa, xb in cajas:
            if fin is not None and xa - fin > 0.4 * (yb - ya):
                texto += " "
            car = 255 - linea[:, xa:xb]
            car = cv2.copyMakeBorder(car, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
            car = cv2.resize(car, None, fx=48 / car.shape[0], fy=48 / car.shape[0], interpolation=cv2.INTER_CUBIC)
            texto += pt.image_to_string(car, config="--psm 10").strip().replace("\n", "")
            fin = xb
        renglones.append(texto)
    return "\n".join(renglones), float("nan")


def _easyocr(img, tipo):
    return _ordenar(_motor("easyocr").readtext(img))


def _rapidocr(img, tipo):
    salida = _motor("rapidocr")(img)
    if isinstance(salida, tuple):          # rapidocr_onnxruntime: (resultado, tiempos)
        items = [(b, t, float(s)) for b, t, s in (salida[0] or [])]
    else:                                  # rapidocr >= 2
        items = list(zip(salida.boxes, salida.txts, salida.scores)) if salida.txts else []
    return _ordenar(items)


def _paddleocr(img, tipo):
    version, ocr = _motor("paddleocr")
    items = []
    if version == "v3":
        for r in ocr.predict(img):
            polys = r["rec_polys"] if "rec_polys" in r else r["dt_polys"]
            items += list(zip(polys, r["rec_texts"], r["rec_scores"]))
    else:
        res = ocr.ocr(img, cls=False)
        items = [(b, t, s) for b, (t, s) in (res[0] or [])] if res else []
    return _ordenar(items)


FUNCIONES = {"tesseract": _tesseract, "contornos": _contornos, "easyocr": _easyocr,
             "rapidocr": _rapidocr, "paddleocr": _paddleocr}


def leer(motor, img, tipo="linea"):
    """Si un motor falla, devuelve texto vacio y el error: los demas siguen."""
    t0 = time.perf_counter()
    try:
        texto, conf = FUNCIONES[motor](img, tipo)
        error = ""
    except Exception as e:
        texto, conf, error = "", 0.0, f"{type(e).__name__}: {e}"[:300]
    return {"leido": texto.strip(), "conf": conf, "ms": 1000 * (time.perf_counter() - t0), "error": error}


def cargar(motores=MOTORES):
    """Crea cada motor y hace una lectura de calentamiento (asi el primer recorte no mide la carga)."""
    prueba = np.full((40, 220, 3), 255, np.uint8)
    cv2.putText(prueba, "TOTAL 123.45", (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    estado = []
    for m in motores:
        r = leer(m, prueba, "linea")
        estado.append({"motor": m, "ok": not r["error"], "lectura_prueba": r["leido"], "error": r["error"]})
    return estado
