# Gerador Automático de YouTube Shorts (Google Flow / Veo 3.1 + faster-whisper + FFmpeg)

Pipeline completo em Python para montar vídeos verticais **YouTube Shorts (`1080x1920`, `30 fps`, `<58s`)** em **Inglês (EN-US)** a partir de:
- **Clips locais do Google Flow / Veo 3.1** (`.mp4`, `.mov`, `.mkv`, `.webm`, com suporte híbrido a imagens), colocados em `input_clips/` (**Modo Flow/Vídeo**, automático); ou
- **Imagens geradas via Pollinations.ai (`model=flux`)**, quando `input_clips/` está vazia (**Modo Imagem**, usado por defeito no GitHub Actions).

## Funcionalidades

- **Modo Flow / Veo 3.1 (`--clips-dir`, padrão `input_clips/`):**
  - Deteta automaticamente clips de vídeo em `input_clips/` e ignora a Pollinations.ai.
  - Ordenação natural (`01.mp4`, `1.mp4`, `scene_1.mp4`, …, `10.mp4`) validada logo no início contra o número de cenas do JSON.
  - **Suporte híbrido:** permite misturar imagens (`.png`, `.jpg`, `.jpeg`, `.webp`) entre clips Veo aplicando Ken Burns dinâmico (`zoom 1.0 -> 1.22`).
  - **Sincronização automática de duração:** normaliza para `1080x1920`, `30 fps`, `yuv420p` e ajusta cada clip ao tempo exato da narração — acelera suavemente até `1.25x` se até 25% mais longo (ou corta se muito mais longo), desacelera até `0.78x` se mais curto e aplica `tpad=stop_mode=clone` apenas nos décimos finais se ainda faltar tempo.
  - **Limpeza visual:** partículas artificiais e color grading vêm desligados por defeito no Modo Vídeo para respeitar a iluminação e cores cinematográficas originais do Veo (ativáveis via `--particles`, `ENABLE_PARTICLES=true` ou `ENABLE_COLOR_GRADE=true`).
- **Narração Contínua num Único Pedido (Zero Trocas de Voz):**
  - Faz **apenas 1 pedido** ao **Google Gemini TTS** (`gemini-2.5-flash-preview-tts`, voz `Puck` ou `Aoede`) com direção vocal EN-US.
  - Em `HTTP 429`, aguarda o tempo indicado (ou `25s`) e tenta mais 1 vez; se falhar, gera o **vídeo inteiro** com **Edge-TTS** (`en-US-AndrewMultilingualNeural`, `rate="+5%"`).
- **Alinhamento Acústico (`faster-whisper`) + Karaoke `.ass`:**
  - Corre `faster-whisper` (`base`, `cpu`, `int8`, `word_timestamps=True`, `language="en"`) sobre o áudio limpo (`silenceremove` leve no início/fim) e alinha com cada cena para posicionar os cortes `xfade` (`0.25s`) nas pausas naturais e destacar cada palavra em tempo real a amarelo dourado (`&H0000D7FF`) na zona segura (`MarginV=420`).
- **Mistura de 4 Camadas de Áudio (`normalize=0` + `alimiter`):**
  1. Narração Gemini / Edge-TTS (`volume=1.0`)
  2. Áudio ambiente nativo dos clips Veo (`highpass=f=80`, `volume=0.22` via `CLIP_AUDIO_VOLUME`, `afade` 0.15s anti-clique nas extremidades; gera silêncio automaticamente para clips mudos/imagens)
  3. Música de fundo Mixkit em `assets/music/{mood}/` (`volume=0.12`, fade-out nos últimos `2s`)
  4. SFX *whoosh* nas transições (`volume=0.14`, `assets/sfx/whoosh.mp3` ou gerado via FFmpeg)
- **Proteção `<58s` & GitHub Actions:** acelera proporcionalmente se ultrapassar `56s` (-> `55s`), mantém cache de `~/.cache/huggingface`, publica na Release fixa `latest-short` e notifica `MAKE_WEBHOOK_URL`.

---

## Estrutura do Repositório

```text
.
├── .github/workflows/render_short.yml   # GitHub Actions + cache HuggingFace + Release + Make webhook
├── input_clips/.gitkeep                 # Coloca aqui os clips Veo (.mp4/.mov) numerados por cena
├── assets/
│   ├── music/{alegre,aventura,calmo,misterioso}/  # Músicas Mixkit / YouTube Audio Library (.mp3)
│   ├── overlays/.gitkeep                # Opcional: .mp4 de partículas/poeira
│   └── sfx/.gitkeep                     # Opcional: whoosh.mp3
├── src/render_short.py                  # Script principal
├── .env.example                         # Modelo de chaves locais (copia para .env)
├── requirements.txt
├── sample_payload.json                  # Modelo EN-US de 5 cenas (com ingredientes e video_prompt)
└── README.md
```

---

## 1. Como usar no Modo Google Flow / Veo 3.1

1. Coloca os clips gerados no Google Flow dentro de `input_clips/` com numeração correspondente às cenas do JSON (ex.: `01.mp4`, `02.mp4`, `03.mp4`, `04.mp4`, `05.mp4` — podes misturar `.mov` ou `.png`/`.jpg` se quiseres).
   - Os ficheiros dentro de `input_clips/` são ignorados pelo `.gitignore` para não encher o GitHub.
2. Executa:
   ```powershell
   # Com o sample_payload.json (5 cenas) e pasta padrão input_clips/
   & ".\.venv\Scripts\python.exe" src\render_short.py --test

   # Com JSON e pasta de clips personalizados
   & ".\.venv\Scripts\python.exe" src\render_short.py --input episodio_01.json --clips-dir meus_clips

   # Opcional: ativar partículas douradas por cima dos clips Veo
   & ".\.venv\Scripts\python.exe" src\render_short.py --test --particles
   ```
3. Se `input_clips/` estiver vazia (apenas com `.gitkeep`), o script entra automaticamente em **Modo Imagem (Pollinations.ai)** usando `video_prompt` / `prompt_imagem` com `model=flux`.

---

## 2. Instalação Local e Variáveis de Ambiente

```powershell
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

Pré-requisitos: **Python 3.10+** e **FFmpeg/FFprobe** no `PATH` (`winget install Gyan.FFmpeg` no Windows).

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `PAYLOAD_JSON` | *(vazio)* | Payload JSON quando `--input` e `--test` não são usados |
| `TTS_PROVIDER` | `gemini` se `GEMINI_API_KEY` existir, senão `edge` | Motor TTS (`gemini` ou `edge`) |
| `GEMINI_API_KEY` | *(vazio)* | Chave Google Gemini API (narração única EN-US) |
| `GEMINI_TTS_MODEL` | `gemini-2.5-flash-preview-tts` | Modelo Gemini TTS |
| `GEMINI_TTS_VOICE` | `Puck` | Voz Gemini (`Puck`, `Aoede`, `Kore`, etc.) |
| `TTS_VOICE` | `en-US-AndrewMultilingualNeural` | Voz Edge-TTS (padrão e fallback completo) |
| `TTS_RATE` | `+5%` | Velocidade da voz Edge-TTS |
| `WHISPER_MODEL` | `base` | Modelo `faster-whisper` (`tiny`, `base`, `small`, etc.) |
| `WHISPER_LANGUAGE` | `en` | Idioma do alinhamento `faster-whisper` |
| `CLIP_AUDIO_VOLUME` | `0.22` | Volume do áudio ambiente nativo dos clips Veo 3.1 |
| `ENABLE_PARTICLES` | `false` em Vídeo / `true` em Imagem | Ativa/desativa overlay de partículas (também via `--particles`) |
| `ENABLE_COLOR_GRADE` | `false` em Vídeo / `true` em Imagem | Ativa/desativa ajuste de contraste/saturação e vinheta |
| `POLLINATIONS_API_KEY` | *(vazio)* | Chave opcional (`enter.pollinations.ai`) para Modo Imagem |
| `POLLINATIONS_MODEL` | `flux` | Modelo Pollinations para Modo Imagem |
| `SUBTITLE_FONT` | `DejaVu Sans` | Fonte das legendas karaoke `.ass` |

---

## 3. GitHub Actions + Make.com

- **Secrets:** `MAKE_WEBHOOK_URL`, `GEMINI_API_KEY` *(opcional)*, `POLLINATIONS_API_KEY` *(opcional)*.
- **Variables:** `TTS_PROVIDER`, `GEMINI_TTS_VOICE`, `POLLINATIONS_MODEL` (`flux`), `WHISPER_MODEL` (`base`), `WHISPER_LANGUAGE` (`en`), `TTS_VOICE`, `TTS_RATE`.
- **Disparo via Make.com:** `POST https://api.github.com/repos/<USER>/<REPO>/dispatches` com `event_type: "render_short"` e `client_payload` contendo `titulo`, `descricao`, `musica_mood` e `cenas[]`.
- **Webhook recebido no Make.com:** `video_url`, `titulo`, `descricao`, `musica_mood` e `duracao_segundos`.
