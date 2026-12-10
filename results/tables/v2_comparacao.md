**Dice de lote (v1) x Dice por imagem (v2). F1 por tipo no teste misto; FP na foto = fração dos falsos positivos em documentos autênticos (PNG) que cai na região da foto, que ocupa cerca de 12\% da imagem.**

| Entrada | Perda | F1 px misto | F1 px PNG | F1 px JPEG85 | F1 copy-move | F1 splicing | F1 edição | AUC img misto | FP na foto (%) |
|---|---|---|---|---|---|---|---|---|---|
| RGB | v1 (Dice de lote) | 0.106 | 0.090 | 0.110 | 0.013 | 0.272 | 0.038 | 0.554 | 96.8 |
| RGB | v2 (Dice por imagem) | 0.145 | 0.153 | 0.160 | 0.067 | 0.285 | 0.087 | 0.587 | 84.3 |
| ELA | v1 (Dice de lote) | 0.125 | 0.252 | 0.081 | 0.034 | 0.293 | 0.052 | 0.571 | 80.8 |
| ELA | v2 (Dice por imagem) | 0.323 | 0.685 | 0.275 | 0.214 | 0.447 | 0.306 | 0.690 | 74.9 |
| RGB+ELA | v1 (Dice de lote) | 0.123 | 0.148 | 0.116 | 0.004 | 0.345 | 0.028 | 0.539 | 88.5 |
| RGB+ELA | v2 (Dice por imagem) | 0.258 | 0.448 | 0.205 | 0.177 | 0.350 | 0.246 | 0.715 | 77.1 |
