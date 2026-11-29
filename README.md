# Gerador Automático de YouTube Shorts (Python + faster-whisper + FFmpeg + GitHub Actions)

Pipeline completo em Python para gerar vídeos verticais **YouTube Shorts (`1080x1920`, `30 fps`, `<58s`)** em **Inglês (EN-US)** com qualidade cinematográfica a custo 0€ a partir de um JSON estruturado — pronto a correr localmente (`--test`, `.env`) ou em **GitHub Actions** integrado com **Make.com**.

## Funcionalidades

- **Narração Contínua num Único Pedido (Zero Trocas de Voz):**
  - Junta todas as cenas num texto contínuo e faz **apenas 1 pedido** ao **Google Gemini TTS** (`gemini-2.5-flash-preview-tts`, voz `Puck` ou `Aoede`) com direção vocal expressiva em EN-US.
  - Em `HTTP 429`, aguarda o tempo indicado (ou `25s`) e tenta mais 1 vez; se mesmo assim falhar, gera o **vídeo inteiro** com o fallback **Edge-TTS** (`en-US-AndrewMultilingualNeural`, `rate="+5%"`), nunca misturando duas vozes no mesmo vídeo.
  - Aplica `silenceremove` leve apenas no início e fim do áudio único completo.
- **Sincronização Acústica Exata (`faster-whisper`):**
  - Corre `faster-whisper` (`base`, `device="cpu"`, `compute_type="int8"`, `word_timestamps=True`, `language="en"`) sobre o áudio final e alinha com as palavras conhecidas de cada cena via `difflib` (com fallback proporcional seguro).
  - Calcula o corte exato entre cenas (nas pausas naturais entre frases) e os timestamps exatos de cada palavra para as legendas karaoke `.ass`.
- **Consistência Visual 3D (`model=flux`):** gera imagens verticais `1080x1920` via Pollinations.ai com `model=flux` por defeito (avisa no log se `.env`/env estiver a usar outro modelo), `seed` base fixa + índice da cena, cache local indexada com o modelo (`.cache/images/`), retry/Retry-After automático e validação via **Pillow**.
- **Transições Suaves `xfade` + Partículas + Cor Cinematográfica:**
  - Transições `xfade` de `0.25s` (`fade`, `smoothleft`, `smoothright`, `wipeleft`) centradas nos cortes entre frases.
  - Overlay animado de partículas douradas em loop (`blend=screen`): usa qualquer `.mp4` em `assets/overlays/` a 25% ou gera automaticamente 30 partículas mágicas suaves (a 28%, em cache).
  - Correção de cor subtil (`eq=contrast=1.06:saturation=1.12`) e vinheta leve (`vignette=PI/6`).
- **SFX Whoosh + Música de Fundo:**
  - Som *whoosh* suave (`volume=0.16`) em cada transição (`assets/sfx/whoosh.mp3` ou sintetizado automaticamente com FFmpeg `anoisesrc`).
  - Música por mood em `assets/music/{musica_mood}/` (com fallback seguro) a `volume=0.14`, fade-out nos últimos `2s` e `alimiter`.
- **Legendas Karaoke Palavra a Palavra (`.ass`):** blocos de 3–4 palavras na zona segura (`MarginV=420`) com destaque em tempo real da palavra falada a amarelo dourado vivo (`&H0000D7FF`).
- **Proteção `<58s` & GitHub Actions:** acelera proporcionalmente se ultrapassar `56s` (-> `55s`), faz cache de `~/.cache/huggingface` no CI, publica na Release fixa `latest-short` (apagando o asset antigo) e notifica o `MAKE_WEBHOOK_URL`.

---

## Estrutura do Repositório

```text
.
├── .github/workflows/render_short.yml   # GitHub Actions + cache HuggingFace + Release + Make webhook
├── assets/
│   ├── music/{alegre,aventura,calmo,misterioso}/.gitkeep
│   ├── overlays/.gitkeep                # Opcional: coloca .mp4 de partículas/poeira aqui
│   └── sfx/.gitkeep                     # Opcional: coloca whoosh.mp3 aqui
├── src/render_short.py                  # Script principal de renderização
├── .env.example                         # Modelo de chaves locais (copia para .env)
├── requirements.txt
├── sample_payload.json                  # Teste EN-US: Kiko the Fox and the Clever Crow (8 cenas)
└── README.md
```

---

## 1. Configuração Local

### Pré-requisitos

- **Python 3.10+**
- **FFmpeg** e **FFprobe** no `PATH`:
  - **Windows:** `winget install Gyan.FFmpeg`
  - **Ubuntu/Debian:** `sudo apt-get install ffmpeg fonts-dejavu-core`
  - **macOS:** `brew install ffmpeg`

### Instalação

```powershell
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

### Ficheiro `.env` local (ignorado pelo Git)

Copia `.env.example` para `.env` e preenche as tuas chaves:

```env
GEMINI_API_KEY=AIza...
POLLINATIONS_API_KEY=sk_...
```

### Executar Localmente

```powershell
# Teste rápido com sample_payload.json (8 cenas EN-US do Kiko e do corvo)
& ".\.venv\Scripts\python.exe" src\render_short.py --test

# Com ficheiro JSON personalizado
& ".\.venv\Scripts\python.exe" src\render_short.py --input meu_roteiro.json

# Ignorar cache local de imagens/partículas
& ".\.venv\Scripts\python.exe" src\render_short.py --test --no-cache
```

### Variáveis de Ambiente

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
| `WHISPER_LANGUAGE` | `en` | Idioma para transcrição/alinhamento `faster-whisper` |
| `POLLINATIONS_API_KEY` | *(vazio)* | Chave opcional (`enter.pollinations.ai`) sem espera de 45s |
| `POLLINATIONS_MODEL` | `flux` | Modelo de imagem Pollinations (`flux` recomendado para 3D consistente) |
| `SUBTITLE_FONT` | `DejaVu Sans` | Fonte usada nas legendas karaoke `.ass` |

---

## 2. Configuração no GitHub Actions + Make.com

1. **Secrets** (*Settings -> Secrets and variables -> Actions -> Secrets*):
   - `MAKE_WEBHOOK_URL`: URL do *Custom Webhook* no Make.com.
   - `GEMINI_API_KEY` *(opcional)*: ativa narração contínua Gemini TTS (com fallback completo para Edge-TTS).
   - `POLLINATIONS_API_KEY` *(opcional)*: gera imagens rápidas via `gen.pollinations.ai`.
2. **Variables** *(opcionais — Settings -> Secrets and variables -> Actions -> Variables)*:
   - `TTS_PROVIDER`, `GEMINI_TTS_VOICE`, `POLLINATIONS_MODEL` (`flux`), `WHISPER_MODEL` (`base`), `WHISPER_LANGUAGE` (`en`), `TTS_VOICE`, `TTS_RATE`.
3. **Disparo via Make.com:** `POST https://api.github.com/repos/<USER>/<REPO>/dispatches` com `event_type: "render_short"` e `client_payload` (`titulo`, `descricao`, `musica_mood`, `cenas[]`).
4. **Webhook devolvido ao Make.com:** `video_url`, `titulo`, `descricao`, `musica_mood` e `duracao_segundos`.
