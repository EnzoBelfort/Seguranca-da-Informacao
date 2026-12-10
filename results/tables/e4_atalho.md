**E4 — Efeito de um treino com viés de formato (autênticos em PNG, adulterados em JPEG). Metade do teste é adulterada.**

| Modelo | Condição de teste | % previstas adulteradas | Acc. imagem | AUC imagem | F1 pixel |
|---|---|---|---|---|---|
| RGB+ELA | PNG | 100.0 | 0.499 | 0.539 | 0.148 |
| RGB+ELA | JPEG85 | 100.0 | 0.499 | 0.543 | 0.116 |
| RGB+ELA | Misto | 100.0 | 0.499 | 0.539 | 0.123 |
| RGB+ELA (treino enviesado) | PNG | 99.5 | 0.493 | 0.651 | 0.116 |
| RGB+ELA (treino enviesado) | JPEG85 | 100.0 | 0.499 | 0.602 | 0.122 |
| RGB+ELA (treino enviesado) | Misto | 100.0 | 0.499 | 0.585 | 0.113 |
