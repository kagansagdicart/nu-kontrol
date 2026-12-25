# Nü kontrolü
Bir resimde açık çıplaklık olup olmadığını söyleyen küçük, ayrı bir program. İnternete çıkmaz, resim saklamaz.

- Lisans: AGPL-3.0-or-later (https://www.gnu.org/licenses/agpl-3.0.html)
- Model: NudeNet v3.4, `320n.onnx`, değiştirilmeden. https://github.com/notAI-tech/NudeNet (AGPL-3.0)
- Gerekenler: Python 3, numpy, onnxruntime, pillow
- Tek resim: `python nu_kontrol.py 320n.onnx resim.jpg`
