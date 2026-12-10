# Detecção e Segmentação de Adulterações em Documentos de Identidade

Projeto final de Segurança da Informação (Análise Forense Digital). O sistema recebe a imagem de um
documento, **classifica** se ele foi adulterado e gera uma **máscara por pixel** com a região
fraudada (copy-move, splicing e edição de texto, por exemplo, alteração de data de nascimento).

O trabalho compara entradas forenses (RGB, Error Level Analysis e resíduos SRM) alimentando uma
U-Net, mede robustez a pós-processamentos (recompressão, redimensionamento, impressão e digitalização)
e discute como o método pode ser enganado.

> Todos os documentos são **sintéticos e fictícios** (layouts genéricos com marca "MODELO / SEM VALOR
> LEGAL", dados falsos e retratos procedurais). Nenhum dado pessoal real é usado (LGPD).

## Resultados

Ver `results/tables/*.md` e `results/figures/` (gerados por `make_tables`). Resumo no artigo em `paper/`.

## Estrutura

```
configs/                 um YAML por experimento (E1 entradas, E4 atalho de formato)
src/docforensics/
  synth/render.py        layouts fictícios, retratos procedurais, aquisição (JPEG Q1)
  synth/tamper.py        fraudes: copy-move, splicing, edição de texto (com máscara exata)
  synth/generate.py      gera data/synth (imagens PNG + máscaras + meta.csv)
  degrade.py             condições de pós-processamento (treino e robustez)
  features.py            RGB, ELA, SRM
  data.py  model.py      dataset PyTorch e U-Net (ResNet-34)
  train.py               treino retomável com limite de tempo
  evaluate.py            limiares na validação, métricas por condição, exemplos visuais
  make_tables.py         tabelas (md/tex/csv), IC por bootstrap e figuras
  infer.py               análise de uma imagem qualquer
scripts/run_queue.ps1|sh fila de experimentos
notebooks/colab_run.ipynb execução no Google Colab
tests/                   testes rápidos (pytest)
results/                 tabelas e figuras versionadas
paper/                   artigo (IEEE, português)
```

## Instalação

Requer Python 3.10+ e, de preferência, GPU NVIDIA.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"
pytest -q
```

GPUs Pascal (GTX 10xx) precisam de uma build com suporte a `sm_61` (cu126 funciona). O treino usa
FP32 nessas GPUs e precisão mista automática em GPUs com capability >= 7 (por exemplo, a T4 do Colab).

## Reprodução

```bash
# 1. Dataset sintético (3000 documentos, 6 layouts; o layout 5 fica fora do treino)
python -m docforensics.synth.generate --out data/synth --per-layout 500 --seed 42

# 2. Todos os experimentos (treino + avaliação + tabelas)
.\scripts\run_queue.ps1            # Windows
bash scripts/run_queue.sh          # Linux/Colab

# ou individualmente
python -m docforensics.train --config configs/e1_rgb_ela.yaml
python -m docforensics.evaluate --run runs/e1_rgb_ela
python -m docforensics.make_tables --runs runs --out results

# 3. Analisar uma imagem
python -m docforensics.infer --run runs/e1_rgb_ela --image documento.jpg
```

No Colab, abra `notebooks/colab_run.ipynb` (ajuste `REPO_URL`). O treino é retomável a partir de
`runs/<exp>/last.pt` se a sessão cair.

## Dataset

| Split | Conteúdo |
|---|---|
| `train` / `val` / `test` | layouts 0–4, ~70/15/15% por identidade fictícia |
| `test_unseen` | layout 5, nunca visto no treino (generalização) |

Metade dos documentos é autêntica e metade adulterada, com os três tipos de fraude balanceados.
Autênticos e adulterados passam pela mesma cadeia de compressão: aquisição JPEG Q1 ∈ [75, 98],
depois distribuição em PNG (25%) ou JPEG Q2 ∈ [70, 95] (75%). Isso evita que o modelo aprenda o
formato do arquivo em vez da fraude, efeito que o experimento E4 mede de propósito.

**Bases públicas relacionadas** (não usadas; discutidas no artigo):
- DocTamper (Qu et al., CVPR 2023): https://github.com/qcf-568/DocTamper (acesso sob solicitação acadêmica).
- CASIA v2.0 (Dong et al., ChinaSIP 2013): fotografias gerais, sem foco em documentos.
- MIDV-500/MIDV-2020: documentos de identidade fictícios, sem anotação de adulteração.

## Experimentos

| ID | Pergunta | Config |
|---|---|---|
| E1 | Qual entrada localiza melhor: RGB, ELA, SRM ou combinações? | `configs/e1_*.yaml` |
| E2 | Quão robusto é cada modelo a PNG, JPEG 95/85/70/50, dupla compressão, redimensionamento e impressão/digitalização? | avaliação |
| E3 | O modelo generaliza para um layout inédito? | avaliação (`test_unseen`) |
| E4 | Um treino com viés de formato engana a avaliação? | `configs/e4_shortcut_rgb_ela.yaml` |
| E5 | Quais fraudes e tamanhos de região são mais difíceis? | avaliação |

Métricas: F1 (Dice) e IoU por pixel (média nas imagens adulteradas), AUC de pixel, AUC/F1/acurácia e
matriz de confusão por imagem, com IC 95% por bootstrap. Os limiares de pixel e de imagem são
escolhidos na validação e aplicados sem alteração ao teste.

## Créditos

Ver [THIRD_PARTY.md](THIRD_PARTY.md).
