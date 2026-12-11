**E4 — Efeito de um treino com viés de formato (autênticos em PNG, adulterados em JPEG). Metade do teste é adulterada.**

| Modelo | Condição de teste | % previstas adulteradas | Acc. imagem | AUC imagem | F1 pixel |
|---|---|---|---|---|---|
| RGB+ELA | PNG | 14.1 | 0.501 | 0.539 | 0.148 |
| RGB+ELA | JPEG85 | 16.2 | 0.522 | 0.543 | 0.116 |
| RGB+ELA | Misto | 17.2 | 0.496 | 0.539 | 0.123 |
| RGB+ELA (treino enviesado) | PNG | 25.8 | 0.645 | 0.651 | 0.116 |
| RGB+ELA (treino enviesado) | JPEG85 | 15.1 | 0.559 | 0.602 | 0.122 |
| RGB+ELA (treino enviesado) | Misto | 20.9 | 0.574 | 0.585 | 0.113 |
