# Roteiro (cerca de 9 minutos)

| Slide | Tempo | O que falar |
|---|---|---|
| 1. Título | 0:10 | Nome e tema. |
| 2. Problema | 0:50 | Edição de data ou número em foto de RG. Três fraudes. O sistema classifica e desenha a máscara. A pergunta é qual entrada forense funciona em documentos. |
| 3. Dados | 1:00 | DocTamper exige autorização e não deu tempo; CASIA é de fotos. Gerei 3000 documentos fictícios com máscara exata. Autêntico e adulterado passam pela mesma compressão, para a rede não aprender o formato do arquivo. Um layout fica fora do treino. |
| 4. Método | 1:00 | U-Net com ResNet-34. Três entradas: RGB, ELA (recompressão) e SRM (ruído). Métricas de pixel e de imagem, com IC. |
| 5. Resultado 1 | 1:00 | Só o SRM funcionou (0,31). RGB e ELA ficaram em torno de 0,11 a 0,13. Minha hipótese inicial não se sustentou. |
| 6. Descoberta | 2:00 | Olhei os mapas: a rede marcava a foto de documentos autênticos. Motivo: a Dice de lote dá peso enorme à foto colada. Troquei só a perda para Dice por imagem. ELA foi de 0,125 para 0,323, e a edição de texto, de 0,05 para 0,31. O atalho diminuiu, mas não sumiu. |
| 7. Robustez | 1:30 | ELA cai com JPEG 85 e vai a zero ao redimensionar. SRM é mais estável e generaliza para o layout inédito. Impressão e digitalização: nenhum modelo passa de 0,14. |
| 8. Vulnerabilidades | 1:00 | Como enganar: recomprimir, reduzir, imprimir. Poucos dígitos são os mais difíceis. Limitações: dados sintéticos, uma semente, e o experimento de viés de formato não deu o efeito esperado. |
| 9. Conclusões | 0:40 | Três pontos e os próximos passos. Mostrar o repositório e o artigo. |

## Perguntas prováveis

- **Por que sintético?** DocTamper exige autorização institucional; CASIA não é de documentos; sintético dá máscara exata e evita dados pessoais.
- **Por que só uma semente?** Prazo e GPU de 6 GB. Os intervalos de confiança cobrem a variação entre imagens, não entre treinos.
- **O SRM piorou com a Dice por imagem?** Sim (0,31 para 0,24), mas esses dois treinos pararam na época 11 e 14 de 20 por limite de tempo. O resultado é inconclusivo.
- **O resultado funciona em RG real?** Não testei. É a principal limitação.
- **Por que o limiar de imagem mudou no meio?** O limiar por F1 degenerava em "tudo adulterado". Troquei por Youden e recalculei os 12 modelos sem retreinar.
- **Demo ao vivo (opcional):** `python -m docforensics.infer --run runs/v2_ela --image data/synth/images/L0_00001.png`
