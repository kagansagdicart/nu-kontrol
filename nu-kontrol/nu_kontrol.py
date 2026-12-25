#!/usr/bin/env python3
# Nü kontrolü: bir resimde açık çıplaklık var mı? Ayrı, küçük bir programdır; internete çıkmaz, yalnızca "var / yok" der.
# Lisans: AGPL-3.0-or-later. Model: NudeNet v3.4 320n.onnx (https://github.com/notAI-tech/NudeNet, AGPL-3.0), değiştirilmeden kullanılır.
#   nu_kontrol.py MODEL RESIM            → tek resme bakar, JSON yazar
#   nu_kontrol.py MODEL --dinle SOKET KLASOR  → bekler; sokete yazılan dosya adını o klasörde açar, JSON yanıtlar
import ast, json, os, re, socket, sys
import numpy as np, onnxruntime as ort
from PIL import Image, ImageOps
Image.MAX_IMAGE_PIXELS = 40_000_000
NU = {"FEMALE_BREAST_EXPOSED": .40, "FEMALE_GENITALIA_EXPOSED": .35, "MALE_GENITALIA_EXPOSED": .35, "ANUS_EXPOSED": .35, "BUTTOCKS_EXPOSED": .45}

class Model:
    def __init__(self, yol):
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.log_severity_level = 3
        self.s = ort.InferenceSession(yol, o, providers=["CPUExecutionProvider"]); self.g = self.s.get_inputs()[0].name
        self.etiket = list(ast.literal_eval(self.s.get_modelmeta().custom_metadata_map["names"]).values())
    def bak(self, resim):
        im = ImageOps.exif_transpose(Image.open(resim)).convert("RGBA"); z = Image.new("RGBA", im.size, "white"); z.alpha_composite(im)
        k = max(im.size); kare = Image.new("RGB", (k, k)); kare.paste(z.convert("RGB"), (0, 0))
        x = np.asarray(kare.resize((320, 320), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255
        en = self.s.run(None, {self.g: x})[0][0][4:].max(1)
        p = {e: round(float(v), 3) for e, v in zip(self.etiket, en) if e in NU and v >= .1}
        return {"nu": any(v >= NU[e] for e, v in p.items()), "puan": p}
    def dene(self, resim):   # hata olursa "bilmiyorum" (null)
        try: return self.bak(resim)
        except Exception as e: return {"nu": None, "hata": type(e).__name__}

def dinle(m, soket, klasor):
    try: os.unlink(soket)
    except FileNotFoundError: pass
    s = socket.socket(socket.AF_UNIX); s.bind(soket); os.chmod(soket, 0o660); s.listen(16); print("hazır", flush=True)
    while True:
        c, _ = s.accept()
        try:
            c.settimeout(3); ad = c.makefile("r").readline(100).strip()
            r = m.dene(os.path.join(klasor, ad)) if re.fullmatch(r"[0-9a-f-]{36}\.(jpg|png|webp)", ad) else {"nu": None, "hata": "ad"}
            c.sendall((json.dumps(r) + "\n").encode())
        except OSError: pass
        finally: c.close()

if __name__ == "__main__":
    m = Model(sys.argv[1])
    if sys.argv[2] == "--dinle": dinle(m, sys.argv[3], sys.argv[4])
    else: print(json.dumps(m.dene(sys.argv[2])))
