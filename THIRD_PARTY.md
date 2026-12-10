# Créditos: métodos, bibliotecas e recursos de terceiros

Todo o código deste repositório foi escrito para este projeto. Os métodos abaixo foram
**reimplementados** a partir das publicações; nenhum código foi copiado dos repositórios de referência.

## Métodos reimplementados

| Componente | Arquivo | Referência |
|---|---|---|
| Error Level Analysis (ELA) | `src/docforensics/features.py` | N. Krawetz, "A Picture's Worth: Digital Image Analysis and Forensics", Black Hat Briefings, 2007. |
| Filtros SRM (3 kernels) | `src/docforensics/features.py` | J. Fridrich, J. Kodovský, "Rich Models for Steganalysis of Digital Images", IEEE TIFS, 7(3), 2012; seleção dos 3 filtros conforme P. Zhou, X. Han, V. Morariu, L. Davis, "Learning Rich Features for Image Manipulation Detection", CVPR 2018. |
| U-Net | `src/docforensics/model.py` (via `segmentation_models_pytorch`) | O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015. |
| Encoder ResNet-34 (pesos ImageNet) | idem | K. He et al., "Deep Residual Learning for Image Recognition", CVPR 2016. |
| Perda Dice | `src/docforensics/train.py` (via `smp.losses.DiceLoss`) | F. Milletari, N. Navab, S.-A. Ahmadi, "V-Net", 3DV 2016. |
| Inpainting (fraude de texto) | `src/docforensics/synth/tamper.py` (via OpenCV `INPAINT_TELEA`) | A. Telea, "An Image Inpainting Technique Based on the Fast Marching Method", J. Graphics Tools, 2004. |

## Bibliotecas

PyTorch (BSD-3), segmentation-models-pytorch (MIT), OpenCV (Apache-2.0), Pillow (MIT-CMU),
NumPy (BSD-3), pandas (BSD-3), scikit-learn (BSD-3), matplotlib (PSF/BSD), PyYAML (MIT), tqdm (MIT/MPL-2.0).

## Fontes tipográficas

DejaVu Sans/Serif/Mono (licença Bitstream Vera/DejaVu, livre) e STIX General (SIL OFL 1.1),
ambas distribuídas com o matplotlib e usadas apenas para renderizar os documentos sintéticos.

## Repositórios consultados como referência conceitual (sem reuso de código)

- Sushruthashan/Image-Forgery-Detection-using-CNN-and-Semantic-Segmentation (ELA + U-Net/DeepLabV3).
- shivprasad-git/image-forgery-detection (ELA + CNN).
- grip-unina/TruFor — Guillaro et al., CVPR 2023 (discutido na revisão; não utilizado).
- qcf-568/DocTamper — Qu et al., CVPR 2023 (discutido na revisão; dataset não utilizado por exigir autorização).

## Dados

O dataset é 100% sintético e gerado por `src/docforensics/synth/`. Os layouts são genéricos,
levam a marca "MODELO / SEM VALOR LEGAL", e nomes, datas, números e retratos são fictícios
(retratos procedurais, sem fotos de pessoas reais).
