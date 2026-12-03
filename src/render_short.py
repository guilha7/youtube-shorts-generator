#!/usr/bin/env python3
"""Gerador automático de vídeos YouTube Shorts (1080x1920, <58s) a partir de JSON.

Suporta dois modos automáticos:
- Modo Flow / Veo 3.1 (--clips-dir com clips .mp4/.mov/.mkv/.webm, com suporte híbrido a imagens):
  normaliza cada clip (1080x1920, 30fps), ajusta a duração à narração com setpts/trim/tpad,
  mistura o áudio ambiente nativo do Veo (highpass + fade anti-clique) e preserva as cores/luz originais.
- Modo Imagem (Pollinations.ai, quando --clips-dir não contém vídeos):
  gera imagens 1080x1920 coerentes (model=flux), aplica Ken Burns 3x, partículas douradas e grading.

Pipeline comum em ambos os modos:
1. Carrega .env (python-dotenv) e valida o payload JSON (--input, --test ou env PAYLOAD_JSON).
2. Gera a narração COMPLETA da história num ÚNICO pedido (Gemini TTS EN-US com direção vocal ou
   fallback integral Edge-TTS en-US-AndrewMultilingualNeural, rate="+5%") — zero trocas de voz a meio.
3. Aplica silenceremove leve no início/fim do áudio único e corre faster-whisper (base, cpu, int8)
   para alinhar os cortes exatos entre cenas e os tempos palavra a palavra das legendas karaoke (.ass).
4. Monta as cenas com transições xfade (0.25s), mistura até 4 camadas de áudio limpas
   (narração 1.0, ambiente Veo 0.22, música Mixkit 0.12 + fade-out 2s, SFX whoosh 0.14) com alimiter,
   queima legendas karaoke (.ass) e garante duração <58s (acelera para 55s se ultrapassar 56s).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import difflib
import hashlib
import io
import json
import logging
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import edge_tts
import requests
from dotenv import dotenv_values, load_dotenv
from PIL import Image, ImageChops, ImageOps

# ---------------------------------------------------------------------------
# Configurações e Constantes
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE_PAYLOAD = PROJECT_ROOT / "sample_payload.json"
DEFAULT_CLIPS_DIR = PROJECT_ROOT / "input_clips"
DEFAULT_MUSIC_DIR = PROJECT_ROOT / "assets" / "music"
DEFAULT_OVERLAYS_DIR = PROJECT_ROOT / "assets" / "overlays"
DEFAULT_SFX_DIR = PROJECT_ROOT / "assets" / "sfx"
DEFAULT_OUTPUT_VIDEO = PROJECT_ROOT / "output" / "final_short.mp4"
DEFAULT_OUTPUT_METADATA = PROJECT_ROOT / "output" / "metadata.json"
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "images"
DEFAULT_OVERLAY_CACHE_DIR = PROJECT_ROOT / ".cache" / "overlays"

KNOWN_MOODS = ("alegre", "misterioso", "calmo", "aventura")
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".webm"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})

# Vídeo / Áudio
VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
UPSCALE_WIDTH = VIDEO_WIDTH * 3    # 3240px (evita tremuras no zoompan)
UPSCALE_HEIGHT = VIDEO_HEIGHT * 3  # 5760px
VIDEO_FPS = 30

# Ajuste de duração para clips Veo 3.1 / Google Flow
VEO_MAX_SPEEDUP = 1.25  # acelera suavemente até 1.25x se clip for até 25% mais longo
VEO_MIN_SPEED = 0.78    # desacelera suavemente até 0.78x (~28% mais longo) antes de tpad

# Ken Burns
DEFAULT_IMAGE_MAX_ZOOM = 1.12
HYBRID_IMAGE_MAX_ZOOM = 1.22  # zoom dinâmico para imagens misturadas no Modo Flow/Vídeo

# Transições xfade entre cenas
XFADE_DURATION = 0.25
XFADE_TRANSITIONS = ("fade", "smoothleft", "smoothright", "wipeleft")
MIN_SCENE_FRAMES = 15  # >= 0.50s (folga segura acima de 0.25s xfade)

# Proteção de duração YouTube Shorts (<58s obrigatório)
MAX_DURATION_TRIGGER_SECONDS = 56.0
TARGET_SPEEDUP_DURATION_SECONDS = 55.0

# Narração contínua (1 pedido único): Gemini TTS + Fallback completo Edge-TTS (EN-US)
DEFAULT_GEMINI_TTS_MODEL = "gemini-2.5-flash-preview-tts"
DEFAULT_GEMINI_TTS_VOICE = "Puck"
GEMINI_TTS_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
GEMINI_TTS_DIRECTION = (
    "Read this story in natural, expressive American English like an engaging, warm, "
    "high-energy YouTube Shorts storyteller. Keep lively intonation, natural pacing, "
    "and brief dramatic pauses between sentences, never sounding robotic."
)
GEMINI_TTS_TIMEOUT_SECONDS = 120
GEMINI_429_DEFAULT_WAIT_SECONDS = 25.0
GEMINI_429_MAX_WAIT_SECONDS = 60.0

DEFAULT_EDGE_TTS_VOICE = "en-US-AndrewMultilingualNeural"
DEFAULT_EDGE_TTS_RATE = "+5%"
TTS_MAX_RETRIES = 3
TTS_MIN_BYTES = 1000

# Alinhamento acústico (faster-whisper)
DEFAULT_WHISPER_MODEL = "base"
DEFAULT_WHISPER_LANGUAGE = "en"

# Silenceremove leve apenas no início e fim do ficheiro completo
SILENCE_THRESHOLD_DB = "-48dB"
SILENCE_LEAD_BREATH_SECONDS = 0.05
SILENCE_TRAIL_BREATH_SECONDS = 0.12

# Pollinations.ai
POLLINATIONS_BASE_URL = "https://image.pollinations.ai/prompt"
POLLINATIONS_AUTH_BASE_URL = "https://gen.pollinations.ai/image"
DEFAULT_POLLINATIONS_MODEL = "flux"
IMAGE_REQUEST_PAUSE_SECONDS = 2.0
IMAGE_REQUEST_TIMEOUT_SECONDS = 60
IMAGE_MAX_RETRIES = 3
IMAGE_SERVER_ERROR_MAX_RETRIES = 6
IMAGE_RATE_LIMIT_MAX_WAITS = 12
IMAGE_MIN_BYTES = 10 * 1024  # > 10KB

# Overlays, SFX, Ambiente Veo e Música de fundo (mistura de 4 camadas)
CUSTOM_OVERLAY_OPACITY = 0.25
GENERATED_PARTICLES_OPACITY = 0.28
PARTICLES_LOOP_SECONDS = 6
PARTICLES_COUNT = 30

DEFAULT_CLIP_AUDIO_VOLUME = 0.22
CLIP_AUDIO_FADE_SECONDS = 0.15
BGM_VOLUME = 0.12
BGM_FADEOUT_SECONDS = 2.0
SFX_WHOOSH_VOLUME = 0.14
SFX_WHOOSH_DURATION = 0.30

# Legendas Karaoke (.ass)
DEFAULT_SUBTITLE_FONT = "DejaVu Sans"
SUBTITLE_FONT_SIZE = 70
SUBTITLE_MARGIN_V = 420
SUBTITLE_MARGIN_LR = 100
ASS_COLOR_WHITE = "&H00FFFFFF"
ASS_COLOR_GOLD_HIGHLIGHT = "&H0000D7FF"  # BGR para amarelo dourado vivo (#FFD700)

KEN_BURNS_CYCLE = (
    "zoom_in",
    "zoom_out",
    "pan_right",
    "zoom_in",
    "zoom_out",
    "pan_left",
)

LOGGER = logging.getLogger("render_short")


# ---------------------------------------------------------------------------
# Modelos de Dados e Exceções
# ---------------------------------------------------------------------------

class PayloadValidationError(ValueError):
    """Erro lançado quando o JSON de entrada ou os clips locais não cumprem o esperado."""


@dataclass(frozen=True)
class SceneInput:
    index: int
    narracao: str
    prompt_imagem: str = ""
    video_prompt: str = ""
    ingredientes_usar: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ShortPayload:
    titulo: str
    descricao: str
    musica_mood: str
    cenas: list[SceneInput]
    base_seed: int
    ingredientes_episodio: list[Any] = field(default_factory=list)


@dataclass(frozen=True)
class WordTiming:
    text: str
    start: float
    end: float


@dataclass
class FullNarrationResult:
    audio_path: Path
    duration: float
    provider_used: str
    fallback_word_events: list[WordTiming] = field(default_factory=list)
    leading_trim_seconds: float = 0.0


@dataclass
class RenderedSceneAssets:
    scene: SceneInput
    word_timings: list[WordTiming]
    frame_count: int
    clip_duration: float
    timeline_offset: float
    source_media_path: Path
    is_video_source: bool = False
    clip_path: Path | None = None
    ambient_audio_path: Path | None = None


# ---------------------------------------------------------------------------
# Logging e Utilitários Gerais
# ---------------------------------------------------------------------------

def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy_logger in ("PIL", "urllib3", "asyncio", "faster_whisper", "httpx", "httpcore"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def ensure_ffmpeg_available() -> None:
    """Garante que ffmpeg e ffprobe estão disponíveis no PATH antes de iniciar."""
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise EnvironmentError(
            f"Ferramentas obrigatórias em falta no PATH: {', '.join(missing)}. "
            "Instala o FFmpeg (ex.: 'winget install Gyan.FFmpeg' no Windows ou "
            "'sudo apt-get install ffmpeg' em Ubuntu/Debian) e tenta novamente."
        )


def run_subprocess(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    description: str = "comando externo",
) -> subprocess.CompletedProcess[str]:
    """Executa um subprocesso com captura de saída e mensagem de erro clara."""
    LOGGER.debug("A executar (%s): %s", description, " ".join(cmd))
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        stderr_tail = "\n".join(result.stderr.strip().splitlines()[-25:])
        raise RuntimeError(
            f"Falha ao executar {description} (código {result.returncode}).\n"
            f"Comando: {' '.join(cmd)}\n"
            f"Detalhes stderr:\n{stderr_tail}"
        )
    return result


def parse_optional_bool_env(var_name: str) -> bool | None:
    """Interpreta variável booleana opcional (true/1/yes vs false/0/no), ou None se vazia."""
    raw = os.environ.get(var_name)
    if raw is None or not raw.strip():
        return None
    cleaned = raw.strip().lower()
    if cleaned in ("1", "true", "yes", "on", "sim"):
        return True
    if cleaned in ("0", "false", "no", "off", "nao", "não"):
        return False
    LOGGER.warning("Valor booleano desconhecido em %s=%r. A usar valor por defeito.", var_name, raw)
    return None


def parse_float_env(var_name: str, default: float, *, min_val: float = 0.0, max_val: float = 2.0) -> float:
    """Lê um float de variável de ambiente com validação segura."""
    raw = os.environ.get(var_name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
        if min_val <= val <= max_val:
            return val
        LOGGER.warning(
            "Valor fora dos limites em %s=%r (esperado [%.2f, %.2f]). A usar %.2f.",
            var_name,
            raw,
            min_val,
            max_val,
            default,
        )
        return default
    except ValueError:
        LOGGER.warning("Valor numérico inválido em %s=%r. A usar %.2f.", var_name, raw, default)
        return default


def resolve_tts_provider(raw_provider: str | None, gemini_api_key: str | None) -> str:
    """Resolve o provedor TTS: default 'gemini' se GEMINI_API_KEY existir, senão 'edge'."""
    cleaned = (raw_provider or "").strip().lower()
    if not cleaned:
        return "gemini" if (gemini_api_key and gemini_api_key.strip()) else "edge"
    if cleaned not in ("gemini", "edge"):
        raise PayloadValidationError(
            f"Valor inválido para TTS_PROVIDER: {raw_provider!r}. Valores suportados: 'gemini' ou 'edge'."
        )
    if cleaned == "gemini" and not (gemini_api_key and gemini_api_key.strip()):
        LOGGER.warning(
            "TTS_PROVIDER='gemini' definido mas GEMINI_API_KEY está vazia. "
            "A usar Edge-TTS (%s) para todo o vídeo.",
            DEFAULT_EDGE_TTS_VOICE,
        )
        return "edge"
    return cleaned


# ---------------------------------------------------------------------------
# Descoberta de Clips Locais (Modo Google Flow / Veo 3.1 + Híbrido)
# ---------------------------------------------------------------------------

def natural_sort_key(path: Path) -> list[tuple[int, int | str]]:
    """Ordenação natural de nomes de ficheiro: 1.mp4, 2.mp4, 10.mp4, scene_01.mp4..."""
    tokens = re.split(r"(\d+)", path.name.lower())
    key: list[tuple[int, int | str]] = []
    for tok in tokens:
        if not tok:
            continue
        if tok.isdigit():
            key.append((0, int(tok)))
        else:
            key.append((1, tok))
    return key


def discover_local_clips(clips_dir: Path | None) -> tuple[bool, list[Path]]:
    """Deteta automaticamente o Modo Flow/Vídeo caso --clips-dir contenha ficheiros de vídeo.

    Devolve (is_video_mode, media_files_sorted_naturally).
    No Modo Flow/Vídeo, aceita mistura híbrida de vídeos (.mp4/.mov/.mkv/.webm) e imagens (.png/.jpg/.jpeg/.webp).
    """
    if clips_dir is None or not clips_dir.is_dir():
        return False, []

    supported = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
    media_files = sorted(
        (
            p
            for p in clips_dir.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in supported
        ),
        key=natural_sort_key,
    )
    has_video = any(p.suffix.lower() in VIDEO_EXTENSIONS for p in media_files)
    if not has_video:
        return False, []
    return True, media_files


# ---------------------------------------------------------------------------
# 1. Carregamento e Validação do Input JSON
# ---------------------------------------------------------------------------

def compute_base_seed(titulo: str, explicit_seed: Any = None) -> int:
    """Retorna uma seed base fixa por vídeo para manter coerência estética."""
    if explicit_seed is not None:
        try:
            seed_val = int(explicit_seed)
            if seed_val < 0:
                raise ValueError("seed negativa")
            return seed_val
        except (TypeError, ValueError) as exc:
            raise PayloadValidationError(
                f"O campo opcional 'seed' deve ser um número inteiro não-negativo (recebido: {explicit_seed!r})."
            ) from exc

    digest = hashlib.sha256(titulo.encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) % 900_000) + 100_000


def validate_payload(raw_data: Any, *, require_image_prompt: bool = True) -> ShortPayload:
    """Valida rigorosamente o JSON de entrada, suportando campos Flow/Veo e Modo Imagem."""
    if not isinstance(raw_data, dict):
        raise PayloadValidationError(
            f"O payload JSON tem de ser um objeto (dict), mas foi recebido: {type(raw_data).__name__}."
        )

    errors: list[str] = []

    required_top_fields = ("titulo", "descricao", "musica_mood", "cenas")
    for field_name in required_top_fields:
        if field_name not in raw_data:
            errors.append(f"Falta o campo obrigatório '{field_name}'.")

    titulo = raw_data.get("titulo")
    if "titulo" in raw_data and (not isinstance(titulo, str) or not titulo.strip()):
        errors.append("O campo 'titulo' tem de ser uma string não vazia.")

    descricao = raw_data.get("descricao")
    if "descricao" in raw_data and (not isinstance(descricao, str) or not descricao.strip()):
        errors.append("O campo 'descricao' tem de ser uma string não vazia.")

    musica_mood_raw = raw_data.get("musica_mood")
    musica_mood = ""
    if "musica_mood" in raw_data:
        if not isinstance(musica_mood_raw, str) or not musica_mood_raw.strip():
            errors.append("O campo 'musica_mood' tem de ser uma string não vazia.")
        else:
            musica_mood = musica_mood_raw.strip().lower()
            if any(sep in musica_mood for sep in ("/", "\\", "..")):
                errors.append(
                    f"O campo 'musica_mood' contém caracteres inválidos para nome de pasta: {musica_mood_raw!r}."
                )

    ingredientes_episodio_raw = raw_data.get("ingredientes_episodio")
    ingredientes_episodio: list[Any] = (
        ingredientes_episodio_raw if isinstance(ingredientes_episodio_raw, list) else []
    )

    cenas_raw = raw_data.get("cenas")
    parsed_cenas: list[SceneInput] = []
    if "cenas" in raw_data:
        if not isinstance(cenas_raw, list) or len(cenas_raw) == 0:
            errors.append("O campo 'cenas' tem de ser uma lista não vazia de cenas.")
        else:
            for idx, item in enumerate(cenas_raw):
                scene_num = idx + 1
                if not isinstance(item, dict):
                    errors.append(f"Cena #{scene_num}: tem de ser um objeto JSON.")
                    continue

                narracao = item.get("narracao")
                if narracao is None:
                    narracao = item.get("texto")
                if not isinstance(narracao, str) or not narracao.strip():
                    errors.append(
                        f"Cena #{scene_num}: falta o campo obrigatório 'narracao' (string não vazia)."
                    )

                raw_video_prompt = item.get("video_prompt")
                video_prompt = (
                    " ".join(raw_video_prompt.split())
                    if isinstance(raw_video_prompt, str) and raw_video_prompt.strip()
                    else ""
                )

                raw_img_prompt = (
                    item.get("prompt_imagem")
                    or item.get("image_prompt")
                    or item.get("prompt")
                    or video_prompt
                )
                prompt_imagem = (
                    " ".join(raw_img_prompt.split())
                    if isinstance(raw_img_prompt, str) and raw_img_prompt.strip()
                    else ""
                )

                if require_image_prompt and not prompt_imagem:
                    errors.append(
                        f"Cena #{scene_num}: falta o campo obrigatório 'prompt_imagem' (ou 'video_prompt') "
                        "para gerar imagem via Pollinations.ai."
                    )

                raw_ing = item.get("ingredientes_usar")
                ingredientes_usar = (
                    [str(x) for x in raw_ing] if isinstance(raw_ing, list) else []
                )

                if isinstance(narracao, str) and narracao.strip() and (
                    not require_image_prompt or bool(prompt_imagem)
                ):
                    parsed_cenas.append(
                        SceneInput(
                            index=idx,
                            narracao=" ".join(narracao.split()),
                            prompt_imagem=prompt_imagem,
                            video_prompt=video_prompt,
                            ingredientes_usar=ingredientes_usar,
                        )
                    )

    if errors:
        formatted = "\n  - ".join(errors)
        raise PayloadValidationError(f"Payload JSON inválido:\n  - {formatted}")

    assert isinstance(titulo, str) and isinstance(descricao, str)
    base_seed = compute_base_seed(titulo.strip(), raw_data.get("seed"))

    if musica_mood not in KNOWN_MOODS:
        LOGGER.warning(
            "Mood '%s' fora dos moods padrão (%s). Será procurada a pasta correspondente ou feito fallback.",
            musica_mood,
            ", ".join(KNOWN_MOODS),
        )

    return ShortPayload(
        titulo=titulo.strip(),
        descricao=descricao.strip(),
        musica_mood=musica_mood,
        cenas=parsed_cenas,
        base_seed=base_seed,
        ingredientes_episodio=ingredientes_episodio,
    )


def load_payload(
    input_path: Path | None,
    test_mode: bool,
    *,
    require_image_prompt: bool = True,
) -> ShortPayload:
    """Lê o JSON a partir de --input, --test (sample_payload.json) ou env PAYLOAD_JSON."""
    raw_text: str
    source_desc: str

    if input_path is not None:
        if not input_path.is_file():
            raise FileNotFoundError(f"Ficheiro JSON de entrada não encontrado: {input_path}")
        raw_text = input_path.read_text(encoding="utf-8")
        source_desc = f"ficheiro '{input_path}'"
    elif test_mode:
        if not DEFAULT_SAMPLE_PAYLOAD.is_file():
            raise FileNotFoundError(
                f"Modo --test ativo, mas '{DEFAULT_SAMPLE_PAYLOAD}' não foi encontrado."
            )
        raw_text = DEFAULT_SAMPLE_PAYLOAD.read_text(encoding="utf-8")
        source_desc = f"ficheiro de teste '{DEFAULT_SAMPLE_PAYLOAD}'"
    else:
        env_payload = os.environ.get("PAYLOAD_JSON", "").strip()
        if not env_payload:
            raise PayloadValidationError(
                "Nenhum payload fornecido. Usa '--input caminho.json', '--test' para correr com "
                "sample_payload.json, ou define a variável de ambiente PAYLOAD_JSON."
            )
        raw_text = env_payload
        source_desc = "variável de ambiente PAYLOAD_JSON"

    try:
        parsed_json = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise PayloadValidationError(
            f"JSON malformado em {source_desc} (linha {exc.lineno}, coluna {exc.colno}): {exc.msg}"
        ) from exc

    LOGGER.info("Payload carregado a partir de %s.", source_desc)
    return validate_payload(parsed_json, require_image_prompt=require_image_prompt)


# ---------------------------------------------------------------------------
# 2. Narração Contínua num Único Pedido (Gemini TTS / Fallback Completo Edge-TTS)
# ---------------------------------------------------------------------------

def measure_media_duration(media_path: Path) -> float:
    """Mede a duração exata de um ficheiro de áudio ou vídeo com ffprobe."""
    result = run_subprocess(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        description=f"ffprobe ({media_path.name})",
    )
    raw_value = result.stdout.strip()
    try:
        duration = float(raw_value)
    except ValueError as exc:
        raise RuntimeError(
            f"ffprobe devolveu uma duração inválida para '{media_path}': {raw_value!r}"
        ) from exc

    if not math.isfinite(duration) or duration <= 0.05:
        raise RuntimeError(
            f"Duração inválida medida para '{media_path}': {duration:.4f}s."
        )
    return duration


def media_has_audio_stream(media_path: Path) -> bool:
    """Verifica com ffprobe se um ficheiro de vídeo contém pelo menos um stream de áudio."""
    result = run_subprocess(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(media_path),
        ],
        description=f"ffprobe áudio ({media_path.name})",
    )
    return bool(result.stdout.strip())


def _parse_pcm_sample_rate(mime_type: str) -> int:
    match = re.search(r"rate=(\d+)", mime_type or "")
    if match:
        rate = int(match.group(1))
        if 8000 <= rate <= 96000:
            return rate
    return 24000


def _extract_gemini_retry_delay(response: requests.Response) -> float:
    """Extrai o tempo sugerido de espera num HTTP 429 do Gemini (Retry-After ou JSON), default 25s."""
    retry_hdr = response.headers.get("Retry-After", "").strip()
    if retry_hdr:
        try:
            val = float(retry_hdr)
            if val > 0:
                return min(val + 1.0, GEMINI_429_MAX_WAIT_SECONDS)
        except ValueError:
            pass

    match = re.search(r"retry(?:Delay| in)\D*(\d+(?:\.\d+)?)\s*s", response.text or "", re.IGNORECASE)
    if match:
        val = float(match.group(1))
        if val > 0:
            return min(val + 1.0, GEMINI_429_MAX_WAIT_SECONDS)

    return GEMINI_429_DEFAULT_WAIT_SECONDS


def synthesize_gemini_tts_full_story(
    full_story_text: str,
    raw_wav_path: Path,
    *,
    api_key: str,
    model: str = DEFAULT_GEMINI_TTS_MODEL,
    voice: str = DEFAULT_GEMINI_TTS_VOICE,
) -> Path:
    """Gera a história inteira num ÚNICO pedido ao Gemini TTS.

    Em HTTP 429, aguarda o tempo indicado (ou 25s) e tenta mais 1 vez antes de falhar para fallback.
    """
    url = GEMINI_TTS_ENDPOINT_TEMPLATE.format(model=urllib.parse.quote(model, safe=""))
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    body = {
        "contents": [
            {
                "parts": [
                    {
                        "text": f"{GEMINI_TTS_DIRECTION}\n\n{full_story_text}",
                    }
                ]
            }
        ],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": voice,
                    }
                }
            },
        },
    }

    last_error: Exception | None = None
    retried_429 = False
    other_attempts = 0

    while True:
        try:
            response = requests.post(
                url,
                headers=headers,
                json=body,
                timeout=GEMINI_TTS_TIMEOUT_SECONDS,
            )

            if response.status_code == 429 or "RESOURCE_EXHAUSTED" in (response.text or ""):
                if not retried_429:
                    retried_429 = True
                    wait_s = _extract_gemini_retry_delay(response)
                    LOGGER.warning(
                        "Gemini TTS devolveu HTTP %d (limite temporário). "
                        "A aguardar %.0fs e a tentar mais 1 vez antes de ativar fallback completo...",
                        response.status_code,
                        wait_s,
                    )
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(
                    f"Gemini TTS manteve limite HTTP {response.status_code} após retry: "
                    f"{response.text[:240]}"
                )

            if response.status_code >= 400:
                raise RuntimeError(f"Gemini TTS HTTP {response.status_code}: {response.text[:300]}")

            data = response.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError(f"Resposta Gemini TTS sem candidatos: {str(data)[:240]}")

            parts = (candidates[0].get("content") or {}).get("parts") or []
            inline_data = None
            for part in parts:
                if isinstance(part, dict) and "inlineData" in part:
                    inline_data = part["inlineData"]
                    break

            if not inline_data or not inline_data.get("data"):
                raise RuntimeError("Resposta Gemini TTS não contém dados de áudio (inlineData).")

            mime_type = str(inline_data.get("mimeType") or "audio/L16;codec=pcm;rate=24000")
            audio_bytes = base64.b64decode(inline_data["data"])
            if len(audio_bytes) < TTS_MIN_BYTES:
                raise RuntimeError(
                    f"Áudio devolvido pelo Gemini TTS demasiado pequeno ({len(audio_bytes)} bytes)."
                )

            pcm_path = raw_wav_path.with_suffix(".pcm")
            try:
                if "pcm" in mime_type.lower() or "l16" in mime_type.lower():
                    sample_rate = _parse_pcm_sample_rate(mime_type)
                    pcm_path.write_bytes(audio_bytes)
                    run_subprocess(
                        [
                            "ffmpeg",
                            "-y",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-f",
                            "s16le",
                            "-ar",
                            str(sample_rate),
                            "-ac",
                            "1",
                            "-i",
                            str(pcm_path),
                            "-ar",
                            "48000",
                            "-ac",
                            "2",
                            "-c:a",
                            "pcm_s16le",
                            str(raw_wav_path),
                        ],
                        description="conversão PCM Gemini TTS -> WAV",
                    )
                else:
                    raw_blob = raw_wav_path.with_suffix(".bin")
                    raw_blob.write_bytes(audio_bytes)
                    try:
                        run_subprocess(
                            [
                                "ffmpeg",
                                "-y",
                                "-hide_banner",
                                "-loglevel",
                                "error",
                                "-i",
                                str(raw_blob),
                                "-ar",
                                "48000",
                                "-ac",
                                "2",
                                "-c:a",
                                "pcm_s16le",
                                str(raw_wav_path),
                            ],
                            description="conversão áudio Gemini TTS -> WAV",
                        )
                    finally:
                        raw_blob.unlink(missing_ok=True)
            finally:
                pcm_path.unlink(missing_ok=True)

            if not raw_wav_path.is_file() or raw_wav_path.stat().st_size < TTS_MIN_BYTES:
                raise RuntimeError("Ficheiro WAV convertido a partir do Gemini TTS está vazio.")
            return raw_wav_path

        except Exception as exc:  # noqa: BLE001
            last_error = exc
            raw_wav_path.unlink(missing_ok=True)
            if retried_429 and ("429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)):
                break

            other_attempts += 1
            if other_attempts < 2:
                backoff = 2 ** other_attempts
                LOGGER.warning(
                    "Gemini TTS falhou (%s). Nova tentativa em %ds...",
                    exc,
                    backoff,
                )
                time.sleep(backoff)
                continue
            break

    raise RuntimeError(f"Pedido único ao Gemini TTS falhou: {last_error}")


async def synthesize_edge_tts_full_story(
    full_story_text: str,
    output_mp3_path: Path,
    voice: str = DEFAULT_EDGE_TTS_VOICE,
    rate: str = DEFAULT_EDGE_TTS_RATE,
    max_retries: int = TTS_MAX_RETRIES,
) -> list[WordTiming]:
    """Gera a história inteira num único pedido Edge-TTS com captura de WordBoundary.

    Se uma voz '*MultilingualNeural' falhar por indisponibilidade do endpoint da Microsoft
    (NoAudioReceived), tenta automaticamente a variante direta '*Neural' (ex.: en-US-AndrewNeural)
    para o vídeo INTEIRO (sem nunca misturar vozes).
    """
    candidate_voices = [voice]
    if "MultilingualNeural" in voice:
        non_multi = voice.replace("MultilingualNeural", "Neural")
        if non_multi not in candidate_voices:
            candidate_voices.append(non_multi)

    last_error: Exception | None = None

    for v_idx, active_voice in enumerate(candidate_voices):
        if v_idx > 0:
            LOGGER.warning(
                "Voz Edge-TTS '%s' indisponível (%s). A tentar o vídeo inteiro com '%s'...",
                candidate_voices[v_idx - 1],
                last_error,
                active_voice,
            )

        for attempt in range(1, max_retries + 1):
            try:
                word_events: list[WordTiming] = []
                communicate = edge_tts.Communicate(
                    text=full_story_text,
                    voice=active_voice,
                    rate=rate,
                    boundary="WordBoundary",
                )
                with output_mp3_path.open("wb") as audio_file:
                    async for chunk in communicate.stream():
                        chunk_type = chunk.get("type")
                        if chunk_type == "audio":
                            audio_file.write(chunk["data"])
                        elif chunk_type == "WordBoundary":
                            word_text = str(chunk.get("text") or "").strip()
                            offset_ticks = float(chunk.get("offset") or 0)
                            dur_ticks = float(chunk.get("duration") or 0)
                            if word_text:
                                start_s = offset_ticks / 10_000_000.0
                                end_s = (offset_ticks + max(dur_ticks, 200_000.0)) / 10_000_000.0
                                word_events.append(WordTiming(text=word_text, start=start_s, end=end_s))

                if not output_mp3_path.is_file() or output_mp3_path.stat().st_size < TTS_MIN_BYTES:
                    size = output_mp3_path.stat().st_size if output_mp3_path.is_file() else 0
                    raise RuntimeError(
                        f"Ficheiro MP3 gerado por Edge-TTS está vazio ou demasiado pequeno ({size} bytes)."
                    )
                return word_events
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                output_mp3_path.unlink(missing_ok=True)
                if attempt < max_retries:
                    backoff = 2 ** attempt
                    LOGGER.warning(
                        "Edge-TTS (%s) falhou (tentativa %d/%d): %s. Nova tentativa em %ds...",
                        active_voice,
                        attempt,
                        max_retries,
                        exc,
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                else:
                    LOGGER.warning(
                        "Edge-TTS (%s) falhou após %d tentativas: %s",
                        active_voice,
                        max_retries,
                        exc,
                    )

    raise RuntimeError(
        f"Não foi possível gerar narração Edge-TTS após tentar {candidate_voices}: {last_error}"
    )


def trim_outer_silence(
    input_audio_path: Path,
    output_wav_path: Path,
) -> tuple[float, bool]:
    """Aplica silenceremove leve APENAS no início e no fim do ficheiro completo."""
    raw_duration = measure_media_duration(input_audio_path)

    silence_filter = (
        "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"silenceremove=start_periods=1:start_duration=0:start_threshold={SILENCE_THRESHOLD_DB}"
        f":start_silence={SILENCE_LEAD_BREATH_SECONDS:.2f},"
        "areverse,"
        f"silenceremove=start_periods=1:start_duration=0:start_threshold={SILENCE_THRESHOLD_DB}"
        f":start_silence={SILENCE_TRAIL_BREATH_SECONDS:.2f},"
        "areverse"
    )
    run_subprocess(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_audio_path),
            "-af",
            silence_filter,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(output_wav_path),
        ],
        description=f"silenceremove ({input_audio_path.name})",
    )

    try:
        trimmed_duration = measure_media_duration(output_wav_path)
    except RuntimeError:
        trimmed_duration = 0.0

    if trimmed_duration < 0.50 or trimmed_duration < (raw_duration * 0.40):
        LOGGER.warning(
            "silenceremove demasiado agressivo em %s (%.2fs -> %.2fs). A preservar áudio sem corte.",
            input_audio_path.name,
            raw_duration,
            trimmed_duration,
        )
        run_subprocess(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(input_audio_path),
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(output_wav_path),
            ],
            description=f"normalização WAV fallback ({input_audio_path.name})",
        )
        return measure_media_duration(output_wav_path), False

    return trimmed_duration, True


def build_full_story_text(cenas: list[SceneInput]) -> str:
    """Junta todas as cenas num texto contínuo natural garantindo pontuação no fim de cada frase."""
    sentences: list[str] = []
    for scene in cenas:
        s = scene.narracao.strip()
        if s and s[-1] not in (".", "!", "?", "…"):
            s += "."
        sentences.append(s)
    return " ".join(sentences)


def generate_full_narration(
    cenas: list[SceneInput],
    audio_dir: Path,
    *,
    tts_provider: str,
    gemini_api_key: str | None,
    gemini_model: str,
    gemini_voice: str,
    edge_voice: str,
    edge_rate: str,
) -> FullNarrationResult:
    """Gera TODO o áudio da história num único provedor (zero trocas de voz a meio)."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    full_story_text = build_full_story_text(cenas)
    clean_wav_path = audio_dir / "full_narration.wav"
    fallback_word_events: list[WordTiming] = []
    provider_used = ""
    raw_audio_path: Path | None = None

    if tts_provider == "gemini" and gemini_api_key:
        LOGGER.info(
            "A gerar narração COMPLETA (%d cenas) num único pedido Gemini TTS (modelo=%s, voz=%s)...",
            len(cenas),
            gemini_model,
            gemini_voice,
        )
        gemini_raw_wav = audio_dir / "full_narration_gemini_raw.wav"
        try:
            synthesize_gemini_tts_full_story(
                full_story_text=full_story_text,
                raw_wav_path=gemini_raw_wav,
                api_key=gemini_api_key,
                model=gemini_model,
                voice=gemini_voice,
            )
            raw_audio_path = gemini_raw_wav
            provider_used = "gemini"
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning(
                "Gemini TTS indisponível (%s). A gerar o vídeo INTEIRO com fallback Edge-TTS "
                "(voz=%s, rate=%s) para manter 100%% consistência vocal.",
                exc,
                edge_voice,
                edge_rate,
            )

    if raw_audio_path is None:
        edge_raw_mp3 = audio_dir / "full_narration_edge_raw.mp3"
        LOGGER.info(
            "A gerar narração COMPLETA (%d cenas) via Edge-TTS (voz=%s, rate=%s)...",
            len(cenas),
            edge_voice,
            edge_rate,
        )
        fallback_word_events = asyncio.run(
            synthesize_edge_tts_full_story(
                full_story_text=full_story_text,
                output_mp3_path=edge_raw_mp3,
                voice=edge_voice,
                rate=edge_rate,
            )
        )
        raw_audio_path = edge_raw_mp3
        provider_used = "edge"

    final_duration, trimmed = trim_outer_silence(raw_audio_path, clean_wav_path)
    leading_trim = 0.0
    if trimmed and fallback_word_events:
        leading_trim = max(0.0, fallback_word_events[0].start - SILENCE_LEAD_BREATH_SECONDS)

    LOGGER.info(
        "Narração única concluída (provedor=%s, duração total=%.3fs, trim=%s).",
        provider_used,
        final_duration,
        "sim" if trimmed else "não",
    )
    return FullNarrationResult(
        audio_path=clean_wav_path,
        duration=final_duration,
        provider_used=provider_used,
        fallback_word_events=fallback_word_events,
        leading_trim_seconds=leading_trim,
    )


# ---------------------------------------------------------------------------
# 3. Transcrição & Alinhamento Acústico com faster-whisper
# ---------------------------------------------------------------------------

def _normalize_word_token(word: str) -> str:
    return "".join(ch.lower() for ch in word if ch.isalnum())


def _word_reading_weight(word: str) -> float:
    alnum_count = sum(1 for ch in word if ch.isalnum())
    pause_bonus = 0.0
    if word.endswith((".", "!", "?", "…")):
        pause_bonus = 3.5
    elif word.endswith((",", ";", ":", "—")):
        pause_bonus = 2.0
    return max(1.0, float(alnum_count) + pause_bonus)


def _distribute_words_in_window(
    words: list[str],
    win_start: float,
    win_end: float,
) -> list[WordTiming]:
    """Distribui palavras proporcionalmente por caracteres + pontuação num intervalo temporal."""
    if not words:
        return []
    safe_end = max(win_start + 0.04 * len(words), win_end)
    total_dur = safe_end - win_start
    weights = [_word_reading_weight(w) for w in words]
    total_weight = sum(weights)

    result: list[WordTiming] = []
    cursor = win_start
    for idx, (word, weight) in enumerate(zip(words, weights)):
        end_t = safe_end if idx == len(words) - 1 else min(safe_end, cursor + total_dur * (weight / total_weight))
        result.append(WordTiming(text=word, start=cursor, end=max(cursor + 0.02, end_t)))
        cursor = end_t
    return result


def _decode_audio_to_whisper_array(audio_path: Path):
    """Descodifica áudio para float32 mono 16kHz via FFmpeg (evita incompatibilidades de PyAV)."""
    import numpy as np

    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout:
        stderr_txt = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg falhou ao descodificar áudio 16kHz para Whisper: {stderr_txt}")
    return np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_words_with_whisper(
    audio_path: Path,
    audio_duration: float,
    *,
    model_size: str = DEFAULT_WHISPER_MODEL,
    language: str = DEFAULT_WHISPER_LANGUAGE,
) -> list[WordTiming]:
    """Corre faster-whisper (base, cpu, int8, word_timestamps=True) para extrair tempos por palavra."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from faster_whisper import WhisperModel  # import tardio para startup rápido em --help

    LOGGER.info(
        "A sincronizar palavras com faster-whisper (modelo=%s, device=cpu, compute_type=int8, lang=%s)...",
        model_size,
        language,
    )
    audio_16k = _decode_audio_to_whisper_array(audio_path)
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _info = model.transcribe(
        audio_16k,
        language=language,
        word_timestamps=True,
        vad_filter=False,
    )

    detected_words: list[WordTiming] = []
    for segment in segments:
        if not segment.words:
            continue
        for w in segment.words:
            token = (w.word or "").strip()
            if not token:
                continue
            st = max(0.0, min(audio_duration, float(w.start)))
            en = max(st + 0.02, min(audio_duration, float(w.end)))
            detected_words.append(WordTiming(text=token, start=st, end=en))

    LOGGER.info("faster-whisper detetou %d palavras com timestamps exatos.", len(detected_words))
    return detected_words


def align_detected_words_to_scenes(
    cenas: list[SceneInput],
    detected_words: list[WordTiming],
    total_duration: float,
) -> tuple[list[list[WordTiming]], list[float]]:
    """Alinha palavras detetadas (Whisper / WordBoundary) às palavras conhecidas de cada cena."""
    scene_word_lists = [scene.narracao.split() for scene in cenas]
    scene_spans: list[tuple[int, int]] = []
    expected_words: list[str] = []

    for words in scene_word_lists:
        start_idx = len(expected_words)
        expected_words.extend(words)
        scene_spans.append((start_idx, len(expected_words)))

    total_expected = len(expected_words)
    if total_expected == 0:
        return [[] for _ in cenas], []

    exp_norm = [_normalize_word_token(w) for w in expected_words]
    det_norm = [_normalize_word_token(w.text) for w in detected_words]

    aligned: list[WordTiming | None] = [None] * total_expected
    anchored_count = 0

    if detected_words:
        matcher = difflib.SequenceMatcher(a=exp_norm, b=det_norm, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for offset in range(i2 - i1):
                    dw = detected_words[j1 + offset]
                    aligned[i1 + offset] = WordTiming(
                        text=expected_words[i1 + offset],
                        start=dw.start,
                        end=max(dw.start + 0.02, dw.end),
                    )
                    anchored_count += 1
            elif tag == "replace" and (j2 > j1) and (i2 > i1):
                if (i2 - i1) == (j2 - j1):
                    for offset in range(i2 - i1):
                        dw = detected_words[j1 + offset]
                        aligned[i1 + offset] = WordTiming(
                            text=expected_words[i1 + offset],
                            start=dw.start,
                            end=max(dw.start + 0.02, dw.end),
                        )
                        anchored_count += 1
                else:
                    win_start = detected_words[j1].start
                    win_end = detected_words[j2 - 1].end
                    sub_timings = _distribute_words_in_window(expected_words[i1:i2], win_start, win_end)
                    for offset, wt in enumerate(sub_timings):
                        aligned[i1 + offset] = wt
                        anchored_count += 1

    if anchored_count < max(1, int(total_expected * 0.35)):
        LOGGER.warning(
            "Alinhamento acústico teve baixa cobertura (%d/%d palavras). "
            "A aplicar distribuição proporcional segura por caracteres e pontuação.",
            anchored_count,
            total_expected,
        )
        lead = min(SILENCE_LEAD_BREATH_SECONDS, total_duration * 0.05)
        trail = min(SILENCE_TRAIL_BREATH_SECONDS, total_duration * 0.08)
        all_timings = _distribute_words_in_window(expected_words, lead, max(lead + 0.5, total_duration - trail))
    else:
        all_timings: list[WordTiming] = []
        idx = 0
        while idx < total_expected:
            if aligned[idx] is not None:
                all_timings.append(aligned[idx])  # type: ignore[arg-type]
                idx += 1
                continue

            gap_start = idx
            while idx < total_expected and aligned[idx] is None:
                idx += 1
            gap_end = idx

            prev_end = all_timings[-1].end if all_timings else min(SILENCE_LEAD_BREATH_SECONDS, total_duration * 0.05)
            next_start = (
                aligned[gap_end].start
                if gap_end < total_expected and aligned[gap_end] is not None
                else max(prev_end + 0.1, total_duration - SILENCE_TRAIL_BREATH_SECONDS)
            )
            all_timings.extend(
                _distribute_words_in_window(expected_words[gap_start:gap_end], prev_end, next_start)
            )

    cleaned_timings: list[WordTiming] = []
    prev_t = 0.0
    for wt in all_timings:
        st = max(prev_t, min(total_duration - 0.02, wt.start))
        en = max(st + 0.02, min(total_duration, wt.end))
        cleaned_timings.append(WordTiming(text=wt.text, start=st, end=en))
        prev_t = st

    scene_word_timings: list[list[WordTiming]] = [
        cleaned_timings[s:e] for s, e in scene_spans
    ]
    scene_cut_points: list[float] = []
    for i in range(len(cenas) - 1):
        curr_words = scene_word_timings[i]
        next_words = scene_word_timings[i + 1]
        prev_end = curr_words[-1].end if curr_words else ((i + 1) * total_duration / len(cenas))
        next_start = next_words[0].start if next_words else prev_end
        cut_t = (prev_end + next_start) / 2.0 if next_start >= prev_end else prev_end
        scene_cut_points.append(cut_t)

    return scene_word_timings, scene_cut_points


def compute_xfade_scene_layout_from_cuts(
    scene_cut_points: list[float],
    total_audio_duration: float,
    num_scenes: int,
    transition_duration: float = XFADE_DURATION,
) -> list[tuple[int, float, float]]:
    """Calcula (frame_count, clip_duration, timeline_offset) por cena a partir dos cortes exatos."""
    if num_scenes <= 0:
        return []
    if num_scenes == 1:
        frames = max(MIN_SCENE_FRAMES, math.ceil(total_audio_duration * VIDEO_FPS))
        return [(frames, frames / VIDEO_FPS, 0.0)]

    min_span = max(0.55, transition_duration + 0.25)

    target_offsets: list[float] = [0.0]
    for idx, cut_t in enumerate(scene_cut_points):
        remaining_after = num_scenes - 1 - idx
        min_allowed = target_offsets[-1] + min_span
        max_allowed = max(min_allowed, total_audio_duration - (remaining_after * min_span))
        desired_start = cut_t - (transition_duration / 2.0)
        clamped = max(min_allowed, min(max_allowed, desired_start))
        target_offsets.append(clamped)

    layout: list[tuple[int, float, float]] = []
    actual_offset = 0.0

    for i in range(num_scenes - 1):
        desired_span = max(min_span, target_offsets[i + 1] - actual_offset)
        frame_count = max(MIN_SCENE_FRAMES, round((desired_span + transition_duration) * VIDEO_FPS))
        clip_duration = frame_count / VIDEO_FPS
        layout.append((frame_count, clip_duration, actual_offset))
        actual_offset += clip_duration - transition_duration

    last_need = max(min_span, total_audio_duration - actual_offset)
    last_frames = max(MIN_SCENE_FRAMES, math.ceil(last_need * VIDEO_FPS))
    last_clip_duration = last_frames / VIDEO_FPS
    layout.append((last_frames, last_clip_duration, actual_offset))

    return layout


# ---------------------------------------------------------------------------
# 4. Geração, Validação e Cache de Imagens (Pollinations.ai + Pillow)
# ---------------------------------------------------------------------------

def build_pollinations_url(
    prompt: str,
    seed: int,
    *,
    authenticated: bool = False,
    model: str = DEFAULT_POLLINATIONS_MODEL,
) -> str:
    """Constrói o URL da API Pollinations.ai (1080x1920) incluindo sempre model=."""
    prompt_encoded = urllib.parse.quote(prompt, safe="")
    base_url = POLLINATIONS_AUTH_BASE_URL if authenticated else POLLINATIONS_BASE_URL
    chosen_model = (model or DEFAULT_POLLINATIONS_MODEL).strip() or DEFAULT_POLLINATIONS_MODEL
    return (
        f"{base_url}/{prompt_encoded}"
        f"?width={VIDEO_WIDTH}&height={VIDEO_HEIGHT}&nologo=true&seed={seed}"
        f"&model={urllib.parse.quote(chosen_model, safe='')}"
    )


def _extract_rate_limit_wait_seconds(response: requests.Response) -> float | None:
    """Deteta rate limit gratuito (HTTP 402 FREE_LIMIT ou 429) e devolve segundos a aguardar."""
    if response.status_code not in (402, 429):
        return None

    retry_after_header = response.headers.get("Retry-After", "").strip()
    if retry_after_header:
        try:
            return max(1.0, float(retry_after_header))
        except ValueError:
            pass

    try:
        body = response.json()
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict) and err.get("code") == "FREE_LIMIT":
            return 45.0
    except ValueError:
        pass

    if response.status_code == 429:
        return 30.0
    return None


def validate_and_save_image(raw_bytes: bytes, output_path: Path) -> None:
    """Valida tamanho (>10KB), integridade via Pillow Image.verify() e guarda em RGB PNG."""
    byte_count = len(raw_bytes)
    if byte_count <= IMAGE_MIN_BYTES:
        raise ValueError(
            f"Imagem demasiado pequena ({byte_count} bytes; mínimo > {IMAGE_MIN_BYTES} bytes)."
        )

    with Image.open(io.BytesIO(raw_bytes)) as img_check:
        img_check.verify()

    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        img.load()
        if img.width < 64 or img.height < 64:
            raise ValueError(f"Dimensões de imagem inválidas: {img.width}x{img.height}.")
        rgb_image = img.convert("RGB")
        rgb_image.save(output_path, format="PNG")


def normalize_local_image(src_image_path: Path, output_png_path: Path) -> Path:
    """Valida e normaliza uma imagem local (PNG/JPG/WEBP) para RGB PNG limpo."""
    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_image_path) as img_check:
        img_check.verify()
    with Image.open(src_image_path) as img:
        img = ImageOps.exif_transpose(img)
        img.load()
        if img.width < 64 or img.height < 64:
            raise ValueError(
                f"Dimensões inválidas na imagem local '{src_image_path.name}': {img.width}x{img.height}."
            )
        img.convert("RGB").save(output_png_path, format="PNG")
    return output_png_path


def _get_cached_image_path(cache_dir: Path, url: str) -> Path:
    """O hash da cache deriva do URL completo (que inclui o parâmetro model=)."""
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    return cache_dir / f"{digest}.png"


def _try_load_cached_image(cache_path: Path, output_path: Path) -> bool:
    """Reutiliza uma imagem já descarregada e validada em cache local, se íntegra."""
    if not cache_path.is_file() or cache_path.stat().st_size <= IMAGE_MIN_BYTES:
        return False
    try:
        with Image.open(cache_path) as img_check:
            img_check.verify()
        shutil.copy2(cache_path, output_path)
        return True
    except Exception:  # noqa: BLE001
        cache_path.unlink(missing_ok=True)
        return False


def download_scene_image(
    prompt: str,
    seed: int,
    output_path: Path,
    max_retries: int = IMAGE_MAX_RETRIES,
    api_key: str | None = None,
    model: str = DEFAULT_POLLINATIONS_MODEL,
    cache_dir: Path | None = None,
) -> bool:
    """Descarrega e valida a imagem de uma cena a partir de Pollinations.ai."""
    use_auth = bool(api_key)
    url = build_pollinations_url(prompt, seed, authenticated=use_auth, model=model)

    cache_path: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = _get_cached_image_path(cache_dir, url)
        if _try_load_cached_image(cache_path, output_path):
            LOGGER.info(
                "Imagem reutilizada da cache local (%s, model=%s) — sem espera de rede.",
                cache_path.name,
                model,
            )
            return False

    headers = {"User-Agent": "YouTubeShortsGenerator/4.0"}
    if use_auth:
        headers["Authorization"] = f"Bearer {api_key}"

    last_error: Exception | None = None
    error_attempts = 0
    server_5xx_attempts = 0
    rate_limit_waits = 0

    while True:
        try:
            response = requests.get(
                url,
                timeout=IMAGE_REQUEST_TIMEOUT_SECONDS,
                headers=headers,
            )

            wait_seconds = _extract_rate_limit_wait_seconds(response)
            if wait_seconds is not None and rate_limit_waits < IMAGE_RATE_LIMIT_MAX_WAITS:
                rate_limit_waits += 1
                sleep_time = min(wait_seconds + 2.0, 90.0)
                LOGGER.warning(
                    "Limite gratuito do Pollinations.ai atingido (HTTP %d, seed=%d). "
                    "A aguardar %.0fs (Retry-After) antes de repetir (%d/%d)... "
                    "[Dica: define POLLINATIONS_API_KEY para gerar sem espera]",
                    response.status_code,
                    seed,
                    sleep_time,
                    rate_limit_waits,
                    IMAGE_RATE_LIMIT_MAX_WAITS,
                )
                time.sleep(sleep_time)
                continue

            if response.status_code in (500, 502, 503, 504):
                server_5xx_attempts += 1
                last_error = requests.HTTPError(
                    f"{response.status_code} Server Error ({response.reason}) para seed={seed}",
                    response=response,
                )
                if server_5xx_attempts < IMAGE_SERVER_ERROR_MAX_RETRIES:
                    backoff = min(30, 3 * (2 ** (server_5xx_attempts - 1)))
                    LOGGER.warning(
                        "Pollinations.ai temporariamente indisponível (HTTP %d, seed=%d, tentativa %d/%d). "
                        "Nova tentativa em %ds...",
                        response.status_code,
                        seed,
                        server_5xx_attempts,
                        IMAGE_SERVER_ERROR_MAX_RETRIES,
                        backoff,
                    )
                    time.sleep(backoff)
                    continue
                LOGGER.error(
                    "Pollinations.ai devolveu HTTP %d após %d tentativas (seed=%d).",
                    response.status_code,
                    IMAGE_SERVER_ERROR_MAX_RETRIES,
                    seed,
                )
                break

            response.raise_for_status()
            validate_and_save_image(response.content, output_path)
            if cache_path is not None:
                shutil.copy2(output_path, cache_path)
            LOGGER.debug(
                "Imagem validada (%d KB, model=%s) e guardada em %s.",
                len(response.content) // 1024,
                model,
                output_path.name,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            error_attempts += 1
            last_error = exc
            if output_path.exists():
                output_path.unlink(missing_ok=True)

            if error_attempts < max_retries:
                backoff = 2 ** error_attempts
                LOGGER.warning(
                    "Falha ao obter imagem (seed=%d, tentativa %d/%d): %s. Nova tentativa em %ds...",
                    seed,
                    error_attempts,
                    max_retries,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
            else:
                LOGGER.error(
                    "Falha definitiva ao obter imagem (seed=%d) após %d tentativas: %s",
                    seed,
                    max_retries,
                    exc,
                )
                break

    raise RuntimeError(
        f"Não foi possível gerar/validar imagem via Pollinations.ai: {last_error}"
    )


def generate_all_images(
    cenas: list[SceneInput],
    images_dir: Path,
    base_seed: int,
    *,
    api_key: str | None = None,
    model: str = DEFAULT_POLLINATIONS_MODEL,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
) -> list[Path]:
    """Descarrega todas as imagens das cenas com seed fixa + índice, model=flux e cache local."""
    images_dir.mkdir(parents=True, exist_ok=True)
    image_paths: list[Path] = []
    total = len(cenas)
    previous_hit_network = False

    if api_key:
        LOGGER.info("Pollinations.ai em modo autenticado (model=%s).", model)
    else:
        LOGGER.info(
            "Pollinations.ai em modo gratuito sem chave API (model=%s; respeitará Retry-After automaticamente).",
            model,
        )

    for idx, scene in enumerate(cenas):
        if idx > 0 and previous_hit_network:
            LOGGER.debug("Pausa de %.1fs entre pedidos ao Pollinations.ai...", IMAGE_REQUEST_PAUSE_SECONDS)
            time.sleep(IMAGE_REQUEST_PAUSE_SECONDS)

        scene_seed = base_seed + idx
        image_path = images_dir / f"scene_{idx:03d}.png"
        LOGGER.info(
            "A gerar imagem cena %d/%d (seed=%d, model=%s)...",
            idx + 1,
            total,
            scene_seed,
            model,
        )
        previous_hit_network = download_scene_image(
            prompt=scene.prompt_imagem,
            seed=scene_seed,
            output_path=image_path,
            api_key=api_key,
            model=model,
            cache_dir=cache_dir,
        )
        image_paths.append(image_path)

    return image_paths


# ---------------------------------------------------------------------------
# 5. Legendas Karaoke Palavra a Palavra (.ass)
# ---------------------------------------------------------------------------

def format_ass_timestamp(seconds: float) -> str:
    """Formata segundos no formato ASS 'H:MM:SS.cc' sem erros de arredondamento."""
    total_cs = max(0, round(seconds * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    sec = total_s % 60
    total_m = total_s // 60
    minute = total_m % 60
    hour = total_m // 60
    return f"{hour}:{minute:02d}:{sec:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    """Escapa caracteres especiais de tags ASS."""
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", r"\N")
    )


def split_word_indices_into_chunks(words: list[str]) -> list[tuple[int, int]]:
    """Divide os índices das palavras em blocos de 3 a 4 palavras, evitando órfãos isolados."""
    total_words = len(words)
    if total_words == 0:
        return []
    if total_words <= 4:
        return [(0, total_words)]

    punctuation_end = (".", ",", "!", "?", ";", ":", "—", "…")
    ranges: list[tuple[int, int]] = []
    i = 0

    while i < total_words:
        remaining = total_words - i
        if remaining <= 4:
            take = remaining
        elif remaining in (5, 6):
            take = 3
        elif remaining == 7:
            take = 3 if words[i + 2].endswith(punctuation_end) else 4
        else:
            if words[i + 2].endswith(punctuation_end):
                take = 3
            elif words[i + 3].endswith(punctuation_end):
                take = 4
            else:
                four_word_len = sum(len(w) for w in words[i : i + 4]) + 3
                take = 3 if four_word_len > 26 else 4

        ranges.append((i, i + take))
        i += take

    return ranges


def split_into_caption_chunks(text: str) -> list[str]:
    """Divide uma frase em blocos curtos de 3 a 4 palavras, evitando órfãos isolados."""
    words = text.strip().split()
    return [" ".join(words[a:b]) for a, b in split_word_indices_into_chunks(words)]


def generate_ass_subtitles(
    rendered_scenes: list[RenderedSceneAssets],
    output_path: Path,
    *,
    total_audio_duration: float,
    speed_factor: float = 1.0,
    font_name: str = DEFAULT_SUBTITLE_FONT,
) -> Path:
    """Gera ficheiro .ass karaoke palavra a palavra usando timestamps absolutos do Whisper."""
    header = "\n".join(
        [
            "[Script Info]",
            "Title: YouTube Short Karaoke Subtitles",
            "ScriptType: v4.00+",
            f"PlayResX: {VIDEO_WIDTH}",
            f"PlayResY: {VIDEO_HEIGHT}",
            "ScaledBorderAndShadow: yes",
            "WrapStyle: 0",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
            (
                f"Style: Default,{font_name},{SUBTITLE_FONT_SIZE},"
                f"{ASS_COLOR_WHITE},{ASS_COLOR_GOLD_HIGHLIGHT},&H00000000,&H80000000,"
                "-1,0,0,0,100,100,0,0,1,5,3,2,"
                f"{SUBTITLE_MARGIN_LR},{SUBTITLE_MARGIN_LR},{SUBTITLE_MARGIN_V},1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    dialogues: list[str] = []
    highlight_open = f"{{\\c{ASS_COLOR_GOLD_HIGHLIGHT}&\\fscx108\\fscy108\\bord6}}"
    highlight_close = "{\\r}"

    for scene_idx, item in enumerate(rendered_scenes):
        timings = item.word_timings
        if not timings:
            continue

        words = [wt.text for wt in timings]
        chunk_ranges = split_word_indices_into_chunks(words)
        next_scene_start = (
            rendered_scenes[scene_idx + 1].word_timings[0].start
            if scene_idx + 1 < len(rendered_scenes) and rendered_scenes[scene_idx + 1].word_timings
            else total_audio_duration
        )

        for chunk_idx, (start_i, end_i) in enumerate(chunk_ranges):
            chunk_words = words[start_i:end_i]
            chunk_timings = timings[start_i:end_i]
            next_chunk_start = (
                timings[chunk_ranges[chunk_idx + 1][0]].start
                if chunk_idx + 1 < len(chunk_ranges)
                else next_scene_start
            )

            for local_idx, wt in enumerate(chunk_timings):
                abs_start = wt.start
                if local_idx + 1 < len(chunk_timings):
                    abs_end = max(wt.end, chunk_timings[local_idx + 1].start)
                else:
                    abs_end = min(next_chunk_start, max(wt.end, wt.start + 0.06))

                abs_start = max(0.0, min(total_audio_duration, abs_start))
                abs_end = max(abs_start + 0.04, min(total_audio_duration, abs_end))

                scaled_start = abs_start / speed_factor
                scaled_end = max(scaled_start + 0.04, abs_end / speed_factor)

                rendered_tokens: list[str] = []
                for pos, raw_word in enumerate(chunk_words):
                    escaped_word = escape_ass_text(raw_word)
                    if pos == local_idx:
                        rendered_tokens.append(f"{highlight_open}{escaped_word}{highlight_close}")
                    else:
                        rendered_tokens.append(escaped_word)

                line_text = " ".join(rendered_tokens)
                start_ts = format_ass_timestamp(scaled_start)
                end_ts = format_ass_timestamp(scaled_end)
                dialogues.append(
                    f"Dialogue: 0,{start_ts},{end_ts},Default,,0,0,0,,{line_text}"
                )

    content = header + "\n" + "\n".join(dialogues) + "\n"
    output_path.write_text(content, encoding="utf-8")
    LOGGER.info(
        "Legendas karaoke .ass geradas em %s (%d eventos palavra-a-palavra, velocidade=%.3fx).",
        output_path.name,
        len(dialogues),
        speed_factor,
    )
    return output_path


# ---------------------------------------------------------------------------
# 6. Overlays de Partículas, Efeitos Sonoros (Whoosh), Ambiente Veo e Música
# ---------------------------------------------------------------------------

def _create_glow_sprite(diameter: int, core_rgb: tuple[int, int, int]) -> Image.Image:
    """Cria uma partícula circular dourada suave com gradiente radial sobre fundo preto."""
    sprite = Image.new("RGB", (diameter, diameter), (0, 0, 0))
    pixels = sprite.load()
    radius = diameter / 2.0
    cx = radius - 0.5
    cy = radius - 0.5
    r0, g0, b0 = core_rgb

    for y in range(diameter):
        dy = y - cy
        for x in range(diameter):
            dx = x - cx
            dist = math.hypot(dx, dy) / radius
            if dist < 1.0:
                falloff = (1.0 - dist) ** 2.4
                core_boost = max(0.0, 1.0 - dist * 2.2) * 0.45
                pr = min(255, int((r0 * (1.0 - core_boost) + 255 * core_boost) * falloff))
                pg = min(255, int((g0 * (1.0 - core_boost) + 250 * core_boost) * falloff))
                pb = min(255, int((b0 * (1.0 - core_boost) + 220 * core_boost) * falloff))
                pixels[x, y] = (pr, pg, pb)
    return sprite


def generate_particles_overlay_video(
    output_path: Path,
    *,
    duration_seconds: int = PARTICLES_LOOP_SECONDS,
    particle_count: int = PARTICLES_COUNT,
) -> Path:
    """Gera automaticamente um vídeo em loop (1080x1920, fundo preto) com partículas douradas suaves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas_w = VIDEO_WIDTH // 2   # 540
    canvas_h = VIDEO_HEIGHT // 2  # 960
    total_frames = duration_seconds * VIDEO_FPS

    LOGGER.info(
        "A gerar overlay de partículas douradas em loop (%ds, %d partículas, 1080x1920)...",
        duration_seconds,
        particle_count,
    )

    palette = (
        (255, 224, 110),
        (255, 200, 75),
        (255, 240, 165),
        (255, 185, 65),
    )
    sizes = (12, 18, 24, 32)
    sprites = [_create_glow_sprite(size, color) for size, color in zip(sizes, palette)]

    rng = random.Random(202611)
    particles = []
    for _ in range(particle_count):
        sprite_idx = rng.randrange(len(sprites))
        particles.append(
            {
                "sprite_idx": sprite_idx,
                "size": sizes[sprite_idx],
                "x0": rng.uniform(25.0, canvas_w - 25.0),
                "y0": rng.uniform(90.0, canvas_h + 40.0),
                "drift_y": rng.uniform(120.0, 250.0),
                "sway_amp": rng.uniform(10.0, 34.0),
                "sway_freq": rng.choice((1.0, 2.0)),
                "sway_phase": rng.uniform(0.0, math.tau),
                "phase": rng.random(),
                "peak": rng.uniform(0.55, 1.0),
                "twinkle_freq": rng.uniform(2.0, 4.0),
            }
        )

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{canvas_w}x{canvas_h}",
        "-r",
        str(VIDEO_FPS),
        "-i",
        "-",
        "-vf",
        f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:flags=bicubic,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    stderr_log = output_path.with_suffix(".ffmpeg.err")
    with stderr_log.open("wb") as err_fp:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=err_fp,
        )
        assert proc.stdin is not None

        try:
            for frame_idx in range(total_frames):
                u = frame_idx / float(total_frames)
                frame = Image.new("RGB", (canvas_w, canvas_h), (0, 0, 0))

                for p in particles:
                    life = (u + p["phase"]) % 1.0
                    envelope = math.sin(math.pi * life) ** 1.5
                    twinkle = 0.78 + 0.22 * math.sin(math.tau * life * p["twinkle_freq"] + p["sway_phase"])
                    brightness = envelope * twinkle * p["peak"]
                    if brightness < 0.04:
                        continue

                    cx = p["x0"] + p["sway_amp"] * math.sin(math.tau * life * p["sway_freq"] + p["sway_phase"])
                    cy = p["y0"] - life * p["drift_y"]
                    size = p["size"]
                    x1 = int(round(cx - size / 2.0))
                    y1 = int(round(cy - size / 2.0))
                    x2 = x1 + size
                    y2 = y1 + size

                    if x2 <= 0 or y2 <= 0 or x1 >= canvas_w or y1 >= canvas_h:
                        continue

                    bx1 = max(0, x1)
                    by1 = max(0, y1)
                    bx2 = min(canvas_w, x2)
                    by2 = min(canvas_h, y2)

                    sx1 = bx1 - x1
                    sy1 = by1 - y1
                    sx2 = sx1 + (bx2 - bx1)
                    sy2 = sy1 + (by2 - by1)

                    sprite_crop = sprites[p["sprite_idx"]].crop((sx1, sy1, sx2, sy2))
                    if brightness < 0.98:
                        sprite_crop = sprite_crop.point(lambda v, b=brightness: int(v * b))

                    region = frame.crop((bx1, by1, bx2, by2))
                    blended_region = ImageChops.add(region, sprite_crop)
                    frame.paste(blended_region, (bx1, by1))

                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()

        returncode = proc.wait()

    err_text = stderr_log.read_text(encoding="utf-8", errors="replace").strip() if stderr_log.exists() else ""
    stderr_log.unlink(missing_ok=True)
    if returncode != 0:
        raise RuntimeError(f"Falha ao gerar vídeo de partículas com FFmpeg (código {returncode}): {err_text}")

    return output_path


def prepare_particles_overlay(
    overlays_dir: Path,
    work_dir: Path,
    *,
    cache_dir: Path | None = DEFAULT_OVERLAY_CACHE_DIR,
) -> tuple[Path, float, str]:
    """Seleciona um overlay .mp4 de assets/overlays/ (25%) ou gera partículas mágicas (28%)."""
    if overlays_dir.is_dir():
        custom_overlays = sorted(
            p for p in overlays_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"
        )
        if custom_overlays:
            chosen = random.choice(custom_overlays)
            LOGGER.info(
                "Overlay personalizado selecionado: %s (screen, opacidade=%.0f%%).",
                chosen,
                CUSTOM_OVERLAY_OPACITY * 100,
            )
            return chosen, CUSTOM_OVERLAY_OPACITY, f"custom:{chosen.name}"

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_particles = cache_dir / f"particles_{VIDEO_WIDTH}x{VIDEO_HEIGHT}_{PARTICLES_COUNT}p_v1.mp4"
        if cached_particles.is_file() and cached_particles.stat().st_size > 20_000:
            LOGGER.info(
                "Overlay de partículas reutilizado da cache local (%s, screen, opacidade=%.0f%%).",
                cached_particles.name,
                GENERATED_PARTICLES_OPACITY * 100,
            )
            return cached_particles, GENERATED_PARTICLES_OPACITY, "auto:particles_cached"
        generate_particles_overlay_video(cached_particles)
        return cached_particles, GENERATED_PARTICLES_OPACITY, "auto:particles"

    temp_particles = work_dir / "particles_overlay.mp4"
    generate_particles_overlay_video(temp_particles)
    return temp_particles, GENERATED_PARTICLES_OPACITY, "auto:particles"


def prepare_whoosh_sfx(sfx_dir: Path, work_dir: Path) -> tuple[Path, str]:
    """Usa assets/sfx/whoosh.mp3 se existir, ou sintetiza um whoosh suave (0.3s) com FFmpeg."""
    custom_whoosh = sfx_dir / "whoosh.mp3"
    if custom_whoosh.is_file() and custom_whoosh.stat().st_size > 500:
        LOGGER.info("SFX de transição carregado de %s (volume=%.2f).", custom_whoosh, SFX_WHOOSH_VOLUME)
        return custom_whoosh, f"custom:{custom_whoosh.name}"

    generated_whoosh = work_dir / "whoosh_auto.wav"
    LOGGER.info(
        "assets/sfx/whoosh.mp3 não encontrado. A gerar whoosh suave automático (%.2fs) via FFmpeg...",
        SFX_WHOOSH_DURATION,
    )
    run_subprocess(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"anoisesrc=color=pink:duration={SFX_WHOOSH_DURATION:.2f}:sample_rate=48000",
            "-af",
            (
                "bandpass=f=900:width_type=h:w=1200,lowpass=f=2400,"
                "afade=t=in:st=0:d=0.12:curve=qsin,"
                "afade=t=out:st=0.14:d=0.16:curve=qsin,"
                "volume=2.2,aformat=sample_fmts=s16:channel_layouts=stereo"
            ),
            str(generated_whoosh),
        ],
        description="síntese SFX whoosh",
    )
    return generated_whoosh, "auto:ffmpeg_whoosh"


def build_whoosh_sfx_track(
    whoosh_path: Path,
    transition_times: list[float],
    total_duration: float,
    output_wav_path: Path,
) -> Path:
    """Gera uma faixa WAV estéreo sincronizada com um whoosh suave em cada transição."""
    cmd: list[str] = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for _ in transition_times:
        cmd.extend(["-i", str(whoosh_path)])

    filter_parts: list[str] = []
    delayed_labels: list[str] = []
    for k, trans_time in enumerate(transition_times):
        delay_ms = max(0, round((trans_time - 0.05) * 1000))
        lbl = f"[d{k}]"
        delayed_labels.append(lbl)
        filter_parts.append(
            f"[{k}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={SFX_WHOOSH_VOLUME},adelay={delay_ms}|{delay_ms}{lbl}"
        )

    if len(delayed_labels) == 1:
        filter_parts.append(
            f"[d0]apad,atrim=0:{total_duration:.6f},asetpts=PTS-STARTPTS[sfx_out]"
        )
    else:
        filter_parts.append(
            f"{''.join(delayed_labels)}amix=inputs={len(delayed_labels)}:duration=longest:"
            f"dropout_transition=0:normalize=0,apad,atrim=0:{total_duration:.6f},"
            "asetpts=PTS-STARTPTS[sfx_out]"
        )

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[sfx_out]",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(output_wav_path),
        ]
    )
    run_subprocess(cmd, description="montagem faixa SFX whoosh")
    return output_wav_path


def generate_silence_wav(duration: float, output_wav_path: Path) -> Path:
    """Gera um ficheiro WAV estéreo silencioso com duração exata para manter o grafo FFmpeg seguro."""
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    run_subprocess(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-t",
            f"{duration:.6f}",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(output_wav_path),
        ],
        description=f"silêncio ambiente ({output_wav_path.name})",
    )
    return output_wav_path


def build_ambient_audio_track(
    rendered_scenes: list[RenderedSceneAssets],
    total_raw_duration: float,
    output_wav_path: Path,
) -> Path | None:
    """Combina as faixas de áudio ambiente nativo dos clips Veo alinhadas a timeline_offset."""
    ambient_entries = [
        (item.ambient_audio_path, item.timeline_offset)
        for item in rendered_scenes
        if item.ambient_audio_path is not None and item.ambient_audio_path.is_file()
    ]
    if not ambient_entries:
        return None

    cmd: list[str] = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for path, _ in ambient_entries:
        cmd.extend(["-i", str(path.resolve())])

    filter_parts: list[str] = []
    delayed_labels: list[str] = []
    for k, (_, offset_s) in enumerate(ambient_entries):
        delay_ms = max(0, round(offset_s * 1000))
        lbl = f"[amb{k}]"
        delayed_labels.append(lbl)
        if delay_ms > 0:
            filter_parts.append(
                f"[{k}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"adelay={delay_ms}|{delay_ms}{lbl}"
            )
        else:
            filter_parts.append(
                f"[{k}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo{lbl}"
            )

    if len(delayed_labels) == 1:
        filter_parts.append(
            f"[amb0]apad,atrim=0:{total_raw_duration:.6f},asetpts=PTS-STARTPTS[amb_out]"
        )
    else:
        filter_parts.append(
            f"{''.join(delayed_labels)}amix=inputs={len(delayed_labels)}:duration=longest:"
            f"dropout_transition=0:normalize=0,apad,atrim=0:{total_raw_duration:.6f},"
            "asetpts=PTS-STARTPTS[amb_out]"
        )

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[amb_out]",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(output_wav_path),
        ]
    )
    run_subprocess(cmd, description="montagem faixa áudio ambiente Veo")
    return output_wav_path


def select_background_music(music_root: Path, mood: str) -> Path | None:
    """Seleciona aleatoriamente um .mp3 em assets/music/{mood}/ com fallback seguro."""
    if not music_root.is_dir():
        LOGGER.warning(
            "Diretório de músicas '%s' não existe. O vídeo será renderizado sem música de fundo.",
            music_root,
        )
        return None

    mood_dir = music_root / mood
    if mood_dir.is_dir():
        mood_tracks = sorted(
            p for p in mood_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp3"
        )
        if mood_tracks:
            chosen = random.choice(mood_tracks)
            LOGGER.info("Música selecionada para mood '%s': %s", mood, chosen)
            return chosen

    all_tracks = sorted(
        p for p in music_root.rglob("*") if p.is_file() and p.suffix.lower() == ".mp3"
    )
    if all_tracks:
        chosen = random.choice(all_tracks)
        LOGGER.warning(
            "Pasta 'assets/music/%s/' está vazia ou não existe. A usar música fallback: %s",
            mood,
            chosen,
        )
        return chosen

    LOGGER.warning(
        "Nenhum ficheiro .mp3 encontrado em '%s'. O vídeo será renderizado sem música de fundo.",
        music_root,
    )
    return None


# ---------------------------------------------------------------------------
# 7. Montagem FFmpeg (Veo 3.1 + Ken Burns Híbrido + xfade + 4 Camadas de Áudio)
# ---------------------------------------------------------------------------

def build_ken_burns_filter(
    effect: str,
    frame_count: int,
    *,
    max_zoom: float = DEFAULT_IMAGE_MAX_ZOOM,
) -> str:
    """Constrói cadeia de filtros FFmpeg com upscaling intermédio e zoompan suave."""
    denom = max(1, frame_count)
    delta = max(0.02, max_zoom - 1.0)

    if effect == "zoom_in":
        z_expr = f"1.0+{delta:.4f}*(on/{denom})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif effect == "zoom_out":
        z_expr = f"{max_zoom:.4f}-{delta:.4f}*(on/{denom})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif effect == "pan_right":
        z_expr = f"{max_zoom:.4f}"
        x_expr = f"(iw-iw/zoom)*(on/{denom})"
        y_expr = "ih/2-(ih/zoom/2)"
    elif effect == "pan_left":
        z_expr = f"{max_zoom:.4f}"
        x_expr = f"(iw-iw/zoom)*(1-on/{denom})"
        y_expr = "ih/2-(ih/zoom/2)"
    else:
        raise ValueError(f"Efeito Ken Burns desconhecido: {effect}")

    return (
        f"scale={UPSCALE_WIDTH}:{UPSCALE_HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={UPSCALE_WIDTH}:{UPSCALE_HEIGHT},setsar=1,"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}'"
        f":d={frame_count}:s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:fps={VIDEO_FPS},"
        f"format=yuv420p,setsar=1"
    )


def build_atempo_filter(speed_factor: float) -> str:
    """Constrói cadeia de filtros atempo suportando qualquer fator > 0 (encadeando se > 2.0)."""
    if speed_factor <= 0:
        raise ValueError(f"speed_factor inválido: {speed_factor}")

    parts: list[str] = []
    remaining = speed_factor
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining /= 0.5
    parts.append(f"atempo={remaining:.6f}")
    return ",".join(parts)


def compute_veo_speed_and_pad(
    raw_duration: float,
    target_duration: float,
) -> tuple[float, float, str]:
    """Calcula fator de velocidade (setpts/atempo) e tpad para ajustar um clip Veo à narração.

    - Se clip for mais longo até 25% (<= 1.25x): acelera suavemente com setpts para preservar o fim da ação.
    - Se clip for > 25% mais longo: mantém 1.0x e corta suavemente em target_duration.
    - Se clip for mais curto: desacelera suavemente até 0.78x (~28% mais longo); se ainda faltar tempo,
      aplica tpad=stop_mode=clone apenas nos décimos de segundo finais em falta.
    """
    if raw_duration <= 0 or target_duration <= 0:
        raise ValueError(f"Durações inválidas: raw={raw_duration}, target={target_duration}")

    if abs(raw_duration - target_duration) < 0.005:
        return 1.0, 0.0, "exato 1.00x"

    ratio = raw_duration / target_duration
    if raw_duration > target_duration:
        if ratio <= VEO_MAX_SPEEDUP:
            return ratio, 0.0, f"aceleração suave {ratio:.2f}x"
        return 1.0, 0.0, f"corte suave ({raw_duration:.2f}s -> {target_duration:.2f}s)"

    # Clip mais curto que target_duration
    if ratio >= VEO_MIN_SPEED:
        return ratio, 0.0, f"desaceleração suave {ratio:.2f}x"

    stretched_duration = raw_duration / VEO_MIN_SPEED
    pad_tail = max(0.0, target_duration - stretched_duration)
    return VEO_MIN_SPEED, pad_tail, f"slowmo {VEO_MIN_SPEED:.2f}x + tpad {pad_tail:.2f}s"


def render_image_scene_clip(
    assets: RenderedSceneAssets,
    clips_dir: Path,
    total_scenes: int,
    *,
    max_zoom: float = DEFAULT_IMAGE_MAX_ZOOM,
    ambient_dir: Path | None = None,
) -> Path:
    """Renderiza um clipe intermédio (.mkv) a partir de imagem com Ken Burns suave."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    effect = KEN_BURNS_CYCLE[assets.scene.index % len(KEN_BURNS_CYCLE)]
    clip_path = clips_dir / f"scene_{assets.scene.index:03d}.mkv"

    LOGGER.info(
        "A renderizar cena %d/%d [IMAGEM] (efeito=%s, zoom_max=%.2f, clipe=%.2fs, offset=%.2fs, %d frames)...",
        assets.scene.index + 1,
        total_scenes,
        effect,
        max_zoom,
        assets.clip_duration,
        assets.timeline_offset,
        assets.frame_count,
    )

    video_filter = build_ken_burns_filter(effect, assets.frame_count, max_zoom=max_zoom)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(assets.source_media_path),
        "-vf",
        video_filter,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(VIDEO_FPS),
        str(clip_path),
    ]
    run_subprocess(cmd, description=f"renderização imagem cena {assets.scene.index + 1}")
    assets.clip_path = clip_path

    # Em Modo Híbrido (quando há clips Veo com áudio ambiente), gera silêncio da mesma duração
    if ambient_dir is not None:
        amb_path = ambient_dir / f"ambient_{assets.scene.index:03d}.wav"
        assets.ambient_audio_path = generate_silence_wav(assets.clip_duration, amb_path)

    return clip_path


def render_veo_scene_clip(
    assets: RenderedSceneAssets,
    clips_dir: Path,
    ambient_dir: Path,
    total_scenes: int,
    *,
    clip_audio_volume: float = DEFAULT_CLIP_AUDIO_VOLUME,
) -> Path:
    """Normaliza clip Veo/Flow para 1080x1920 30fps ajustado à narração e extrai áudio ambiente."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    ambient_dir.mkdir(parents=True, exist_ok=True)

    clip_path = clips_dir / f"scene_{assets.scene.index:03d}.mkv"
    ambient_path = ambient_dir / f"ambient_{assets.scene.index:03d}.wav"

    raw_duration = measure_media_duration(assets.source_media_path)
    video_speed, pad_tail, strategy = compute_veo_speed_and_pad(raw_duration, assets.clip_duration)
    has_audio = media_has_audio_stream(assets.source_media_path)

    LOGGER.info(
        "A preparar cena %d/%d [VÍDEO '%s'] (real=%.2fs -> alvo=%.2fs, %s, áudio nativo=%s)...",
        assets.scene.index + 1,
        total_scenes,
        assets.source_media_path.name,
        raw_duration,
        assets.clip_duration,
        strategy,
        "sim" if has_audio else "não",
    )

    vf_parts = [
        f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos",
        f"crop={VIDEO_WIDTH}:{VIDEO_HEIGHT}",
        "setsar=1",
    ]
    if abs(video_speed - 1.0) > 0.002:
        vf_parts.append(f"setpts=PTS/{video_speed:.6f}")
    vf_parts.append(f"fps={VIDEO_FPS}")
    # tpad com pequena folga de segurança (+0.30s) garante frame_count exato mesmo com VFR
    vf_parts.append(f"tpad=stop_mode=clone:stop_duration={pad_tail + 0.30:.6f}")
    vf_parts.append(f"trim=0:{assets.clip_duration:.6f}")
    vf_parts.append("setpts=PTS-STARTPTS")
    vf_parts.append("format=yuv420p")
    vf_parts.append("setsar=1")

    run_subprocess(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(assets.source_media_path),
            "-vf",
            ",".join(vf_parts),
            "-an",
            "-frames:v",
            str(assets.frame_count),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(VIDEO_FPS),
            str(clip_path),
        ],
        description=f"normalização vídeo Veo cena {assets.scene.index + 1}",
    )
    assets.clip_path = clip_path

    # Extração e ajuste sincronizado do áudio ambiente nativo do Veo 3.1 (ou silêncio se não tiver)
    if has_audio and clip_audio_volume > 0.0:
        af_parts = [
            "aresample=48000",
            "aformat=sample_fmts=fltp:channel_layouts=stereo",
        ]
        if abs(video_speed - 1.0) > 0.002:
            af_parts.append(build_atempo_filter(video_speed))

        fade_d = min(CLIP_AUDIO_FADE_SECONDS, assets.clip_duration / 3.0)
        fade_out_st = max(0.0, assets.clip_duration - fade_d)
        af_parts.extend(
            [
                "apad",
                f"atrim=0:{assets.clip_duration:.6f}",
                "asetpts=PTS-STARTPTS",
                "highpass=f=80",
                f"volume={clip_audio_volume:.4f}",
                f"afade=t=in:st=0:d={fade_d:.3f}",
                f"afade=t=out:st={fade_out_st:.6f}:d={fade_d:.3f}",
            ]
        )
        run_subprocess(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(assets.source_media_path),
                "-vn",
                "-af",
                ",".join(af_parts),
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(ambient_path),
            ],
            description=f"áudio ambiente Veo cena {assets.scene.index + 1}",
        )
        assets.ambient_audio_path = ambient_path
    else:
        assets.ambient_audio_path = generate_silence_wav(assets.clip_duration, ambient_path)

    return clip_path


def assemble_final_short(
    rendered_scenes: list[RenderedSceneAssets],
    full_narration_path: Path,
    subtitles_path: Path,
    overlay_path: Path | None,
    overlay_opacity: float,
    ambient_track_path: Path | None,
    whoosh_path: Path | None,
    music_path: Path | None,
    output_video_path: Path,
    *,
    total_raw_duration: float,
    speed_factor: float,
    expected_final_duration: float,
    enable_color_grade: bool,
    video_mode: bool,
    work_dir: Path,
) -> None:
    """Junta clips com xfade, partículas opcionais, cor opcional, até 4 camadas de áudio e karaoke."""
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    num_scenes = len(rendered_scenes)

    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
    ]

    # Inputs 0..N-1: clips de vídeo das cenas
    for item in rendered_scenes:
        if item.clip_path is None:
            raise RuntimeError(f"Clipe em falta para a cena #{item.scene.index + 1}.")
        cmd.extend(["-i", str(item.clip_path.resolve())])

    # Input N: Áudio único contínuo da narração
    voice_idx = num_scenes
    cmd.extend(["-i", str(full_narration_path.resolve())])
    next_input_idx = voice_idx + 1

    # Limite de duração para inputs com -stream_loop -1 (evita leitura infinita no FFmpeg)
    loop_input_cap = f"{expected_final_duration + 1.0:.3f}"

    # Input opcional: Overlay de partículas em loop
    overlay_idx: int | None = None
    if overlay_path is not None:
        overlay_idx = next_input_idx
        cmd.extend(["-stream_loop", "-1", "-t", loop_input_cap, "-i", str(overlay_path.resolve())])
        next_input_idx += 1

    # Input opcional: Faixa de áudio ambiente nativo dos clips Veo
    ambient_idx: int | None = None
    if ambient_track_path is not None:
        ambient_idx = next_input_idx
        cmd.extend(["-i", str(ambient_track_path.resolve())])
        next_input_idx += 1

    # Input opcional: Faixa SFX whoosh pré-montada nos cortes exatos
    sfx_idx: int | None = None
    if whoosh_path is not None and num_scenes > 1:
        transition_times = [
            rendered_scenes[i].timeline_offset / speed_factor
            for i in range(1, num_scenes)
        ]
        sfx_track_path = build_whoosh_sfx_track(
            whoosh_path=whoosh_path,
            transition_times=transition_times,
            total_duration=expected_final_duration,
            output_wav_path=work_dir / "sfx_track.wav",
        )
        sfx_idx = next_input_idx
        cmd.extend(["-i", str(sfx_track_path.resolve())])
        next_input_idx += 1

    # Input opcional: Música de fundo Mixkit em loop
    bgm_idx: int | None = None
    if music_path is not None:
        bgm_idx = next_input_idx
        cmd.extend(["-stream_loop", "-1", "-t", loop_input_cap, "-i", str(music_path.resolve())])
        next_input_idx += 1

    filter_parts: list[str] = []

    # ------------------------------------------------------------------
    # CADEIA DE VÍDEO: normalização -> xfade -> aceleração -> partículas (opc.) -> cor (opc.) -> legendas
    # ------------------------------------------------------------------
    for i in range(num_scenes):
        filter_parts.append(
            f"[{i}:v]fps={VIDEO_FPS},settb=1/{VIDEO_FPS},format=yuv420p,setsar=1[v{i}]"
        )

    if num_scenes == 1:
        filter_parts.append("[v0]null[v_xfade]")
    else:
        prev_label = "[v0]"
        for i in range(1, num_scenes):
            trans_name = XFADE_TRANSITIONS[(i - 1) % len(XFADE_TRANSITIONS)]
            offset_val = rendered_scenes[i].timeline_offset
            out_label = "[v_xfade]" if i == num_scenes - 1 else f"[vx{i}]"
            filter_parts.append(
                f"{prev_label}[v{i}]xfade=transition={trans_name}"
                f":duration={XFADE_DURATION:.2f}:offset={offset_val:.6f}{out_label}"
            )
            prev_label = out_label

    if overlay_idx is not None:
        if speed_factor > 1.0:
            filter_parts.append(
                f"[v_xfade]setpts=PTS/{speed_factor:.6f},fps={VIDEO_FPS},"
                f"settb=1/{VIDEO_FPS},setpts=PTS-STARTPTS,format=gbrp[v_base_rgb]"
            )
        else:
            filter_parts.append(
                f"[v_xfade]fps={VIDEO_FPS},settb=1/{VIDEO_FPS},setpts=PTS-STARTPTS,format=gbrp[v_base_rgb]"
            )

        overlay_trim_dur = expected_final_duration + 0.5
        filter_parts.append(
            f"[{overlay_idx}:v]scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={VIDEO_WIDTH}:{VIDEO_HEIGHT},fps={VIDEO_FPS},settb=1/{VIDEO_FPS},setsar=1,"
            f"trim=0:{overlay_trim_dur:.6f},setpts=PTS-STARTPTS,format=gbrp[v_ov_rgb]"
        )
        filter_parts.append(
            f"[v_base_rgb][v_ov_rgb]blend=all_mode=screen:all_opacity={overlay_opacity:.2f}:shortest=1,"
            "format=yuv420p[v_part]"
        )
    else:
        if speed_factor > 1.0:
            filter_parts.append(
                f"[v_xfade]setpts=PTS/{speed_factor:.6f},fps={VIDEO_FPS},"
                f"settb=1/{VIDEO_FPS},setpts=PTS-STARTPTS,format=yuv420p[v_part]"
            )
        else:
            filter_parts.append(
                f"[v_xfade]fps={VIDEO_FPS},settb=1/{VIDEO_FPS},setpts=PTS-STARTPTS,format=yuv420p[v_part]"
            )

    sub_filename = subtitles_path.name
    post_filters: list[str] = []
    if enable_color_grade:
        if video_mode:
            post_filters.append("eq=contrast=1.04:saturation=1.06")
            post_filters.append("vignette=PI/7")
        else:
            post_filters.append("eq=contrast=1.06:saturation=1.12")
            post_filters.append("vignette=PI/6")
    post_filters.append(f"ass={sub_filename}")
    post_filters.append("format=yuv420p")
    filter_parts.append(f"[v_part]{','.join(post_filters)}[v_out]")

    # ------------------------------------------------------------------
    # CADEIA DE ÁUDIO (até 4 camadas): Narração 1.0 + Ambiente Veo 0.22 + Música 0.12 + Whoosh 0.14
    # ------------------------------------------------------------------
    voice_prep = (
        f"[{voice_idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"apad,atrim=0:{total_raw_duration:.6f},asetpts=PTS-STARTPTS"
    )
    if speed_factor > 1.0:
        atempo_chain = build_atempo_filter(speed_factor)
        filter_parts.append(
            f"{voice_prep},{atempo_chain},aresample=48000,asetpts=PTS-STARTPTS[a_voice]"
        )
    else:
        filter_parts.append(f"{voice_prep}[a_voice]")

    mix_labels = ["[a_voice]"]

    # Camada 2: Áudio ambiente nativo dos clips Veo (acompanha speed_factor se >56s)
    if ambient_idx is not None:
        amb_prep = (
            f"[{ambient_idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad,atrim=0:{total_raw_duration:.6f},asetpts=PTS-STARTPTS"
        )
        if speed_factor > 1.0:
            atempo_chain = build_atempo_filter(speed_factor)
            filter_parts.append(
                f"{amb_prep},{atempo_chain},aresample=48000,"
                f"atrim=0:{expected_final_duration:.6f},asetpts=PTS-STARTPTS[a_ambient]"
            )
        else:
            filter_parts.append(f"{amb_prep}[a_ambient]")
        mix_labels.append("[a_ambient]")

    # Camada 3: Música de fundo Mixkit (volume=0.12 + fade-out nos últimos 2s)
    if bgm_idx is not None:
        fade_duration = min(BGM_FADEOUT_SECONDS, expected_final_duration)
        fade_start = max(0.0, expected_final_duration - fade_duration)
        filter_parts.append(
            f"[{bgm_idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"atrim=0:{expected_final_duration:.6f},asetpts=PTS-STARTPTS,"
            f"volume={BGM_VOLUME},afade=t=out:st={fade_start:.6f}:d={fade_duration:.6f}[a_bgm]"
        )
        mix_labels.append("[a_bgm]")

    # Camada 4: SFX whoosh nas transições (volume=0.14)
    if sfx_idx is not None:
        filter_parts.append(
            f"[{sfx_idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"atrim=0:{expected_final_duration:.6f},asetpts=PTS-STARTPTS[a_sfx]"
        )
        mix_labels.append("[a_sfx]")

    if len(mix_labels) == 1:
        filter_parts.append("[a_voice]alimiter=limit=0.95:level=disabled[a_out]")
    else:
        filter_parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:"
            "dropout_transition=0:normalize=0,alimiter=limit=0.95:level=disabled[a_out]"
        )

    filter_complex = ";".join(filter_parts)

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[v_out]",
            "-map",
            "[a_out]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(VIDEO_FPS),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(output_video_path.resolve()),
        ]
    )

    LOGGER.info(
        "A montar vídeo final em %s (modo=%s, camadas áudio=%d, partículas=%s, color_grade=%s)...",
        output_video_path,
        "Flow/Veo" if video_mode else "Pollinations",
        len(mix_labels),
        "sim" if overlay_idx is not None else "não",
        "sim" if enable_color_grade else "não",
    )
    run_subprocess(cmd, cwd=work_dir, description="montagem final FFmpeg")


# ---------------------------------------------------------------------------
# Orquestração Principal
# ---------------------------------------------------------------------------

def render_short(
    payload: ShortPayload,
    *,
    output_video: Path,
    output_metadata: Path,
    music_dir: Path,
    clips_dir: Path | None = DEFAULT_CLIPS_DIR,
    local_clips: list[Path] | None = None,
    overlays_dir: Path = DEFAULT_OVERLAYS_DIR,
    sfx_dir: Path = DEFAULT_SFX_DIR,
    tts_provider: str = "edge",
    gemini_api_key: str | None = None,
    gemini_model: str = DEFAULT_GEMINI_TTS_MODEL,
    gemini_voice: str = DEFAULT_GEMINI_TTS_VOICE,
    edge_voice: str = DEFAULT_EDGE_TTS_VOICE,
    edge_rate: str = DEFAULT_EDGE_TTS_RATE,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    whisper_language: str = DEFAULT_WHISPER_LANGUAGE,
    subtitle_font: str = DEFAULT_SUBTITLE_FONT,
    pollinations_api_key: str | None = None,
    pollinations_model: str = DEFAULT_POLLINATIONS_MODEL,
    clip_audio_volume: float = DEFAULT_CLIP_AUDIO_VOLUME,
    enable_particles: bool | None = None,
    enable_color_grade: bool | None = None,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    overlay_cache_dir: Path | None = DEFAULT_OVERLAY_CACHE_DIR,
    keep_temp: bool = False,
) -> dict[str, Any]:
    """Executa o pipeline completo (Modo Flow/Veo ou Modo Pollinations) e devolve metadados."""
    ensure_ffmpeg_available()

    if local_clips is not None:
        video_mode = any(p.suffix.lower() in VIDEO_EXTENSIONS for p in local_clips)
        discovered_clips = list(local_clips)
    else:
        video_mode, discovered_clips = discover_local_clips(clips_dir)

    # Validação imediata do número de clips locais antes de gastar chamadas TTS/Whisper
    if video_mode and len(discovered_clips) != len(payload.cenas):
        found_names = ", ".join(p.name for p in discovered_clips) or "(nenhum)"
        raise PayloadValidationError(
            f"Modo Flow/Vídeo ativo em '{clips_dir}': encontrados {len(discovered_clips)} ficheiros "
            f"({found_names}), mas o JSON define {len(payload.cenas)} cenas "
            f"(esperados {len(payload.cenas)} ficheiros)."
        )

    use_particles = (not video_mode) if enable_particles is None else enable_particles
    use_color_grade = (not video_mode) if enable_color_grade is None else enable_color_grade

    LOGGER.info("=== Início da geração do Short ===")
    LOGGER.info("Modo visual  : %s", "Flow / Veo 3.1 (clips locais)" if video_mode else f"Pollinations.ai (model={pollinations_model})")
    LOGGER.info("Título       : %s", payload.titulo)
    LOGGER.info("Mood música  : %s", payload.musica_mood)
    LOGGER.info("Total cenas  : %d", len(payload.cenas))
    if video_mode:
        LOGGER.info("Clips locais : %s", ", ".join(p.name for p in discovered_clips))
        LOGGER.info(
            "Áudio Veo    : volume=%.2f | Partículas=%s | Color grade=%s",
            clip_audio_volume,
            "ativo" if use_particles else "desativado",
            "ativo" if use_color_grade else "desativado",
        )
    else:
        LOGGER.info("Seed base    : %d", payload.base_seed)

    temp_root = Path(tempfile.mkdtemp(prefix="yt_short_"))
    LOGGER.debug("Diretório temporário: %s", temp_root)

    try:
        # Passo 1: Narração contínua COMPLETA num único pedido (zero trocas de voz)
        narration = generate_full_narration(
            cenas=payload.cenas,
            audio_dir=temp_root / "audio",
            tts_provider=tts_provider,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            gemini_voice=gemini_voice,
            edge_voice=edge_voice,
            edge_rate=edge_rate,
        )

        # Passo 2: Sincronização exata de palavras e limites de cenas com faster-whisper
        detected_words: list[WordTiming] = []
        try:
            detected_words = transcribe_words_with_whisper(
                narration.audio_path,
                narration.duration,
                model_size=whisper_model,
                language=whisper_language,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning(
                "faster-whisper falhou (%s). A usar fallback seguro de timestamps.",
                exc,
            )

        if not detected_words and narration.fallback_word_events:
            detected_words = [
                WordTiming(
                    text=ev.text,
                    start=max(0.0, ev.start - narration.leading_trim_seconds),
                    end=max(0.02, ev.end - narration.leading_trim_seconds),
                )
                for ev in narration.fallback_word_events
            ]

        scene_word_timings, scene_cut_points = align_detected_words_to_scenes(
            cenas=payload.cenas,
            detected_words=detected_words,
            total_duration=narration.duration,
        )

        scene_layout = compute_xfade_scene_layout_from_cuts(
            scene_cut_points=scene_cut_points,
            total_audio_duration=narration.duration,
            num_scenes=len(payload.cenas),
            transition_duration=XFADE_DURATION,
        )

        # Passo 3: Preparar ativos visuais (clips locais Veo/Híbrido OU imagens Pollinations)
        source_entries: list[tuple[Path, bool]] = []
        if video_mode:
            LOGGER.info("Modo Flow/Vídeo ativo — Pollinations.ai ignorada.")
            hybrid_img_dir = temp_root / "images"
            for idx, media_path in enumerate(discovered_clips):
                if media_path.suffix.lower() in VIDEO_EXTENSIONS:
                    source_entries.append((media_path, True))
                else:
                    norm_png = normalize_local_image(media_path, hybrid_img_dir / f"hybrid_{idx:03d}.png")
                    source_entries.append((norm_png, False))
        else:
            image_paths = generate_all_images(
                cenas=payload.cenas,
                images_dir=temp_root / "images",
                base_seed=payload.base_seed,
                api_key=pollinations_api_key,
                model=pollinations_model,
                cache_dir=cache_dir,
            )
            source_entries = [(img_p, False) for img_p in image_paths]

        rendered_scenes: list[RenderedSceneAssets] = []
        for scene, w_timings, (media_path, is_vid), (frames, clip_dur, offset) in zip(
            payload.cenas, scene_word_timings, source_entries, scene_layout
        ):
            rendered_scenes.append(
                RenderedSceneAssets(
                    scene=scene,
                    word_timings=w_timings,
                    frame_count=frames,
                    clip_duration=clip_dur,
                    timeline_offset=offset,
                    source_media_path=media_path,
                    is_video_source=is_vid,
                )
            )
            LOGGER.info(
                "Cena %d/%d -> tipo=%s, início=%.2fs, clipe=%.2fs (%d frames), palavras=%d",
                scene.index + 1,
                len(payload.cenas),
                "vídeo" if is_vid else "imagem",
                offset,
                clip_dur,
                frames,
                len(w_timings),
            )

        # Passo 4: Proteção de duração YouTube Shorts (>56s -> acelera para 55s)
        last_scene = rendered_scenes[-1]
        total_raw_duration = last_scene.timeline_offset + last_scene.clip_duration
        if total_raw_duration > MAX_DURATION_TRIGGER_SECONDS:
            speed_factor = total_raw_duration / TARGET_SPEEDUP_DURATION_SECONDS
            expected_final_duration = TARGET_SPEEDUP_DURATION_SECONDS
            LOGGER.warning(
                "Duração total (%.2fs) ultrapassa %.1fs! A aplicar aceleração proporcional "
                "(%.3fx) para garantir %.1fs.",
                total_raw_duration,
                MAX_DURATION_TRIGGER_SECONDS,
                speed_factor,
                TARGET_SPEEDUP_DURATION_SECONDS,
            )
        else:
            speed_factor = 1.0
            expected_final_duration = total_raw_duration
            LOGGER.info(
                "Duração total prevista (com xfade): %.2fs (dentro do limite de %.1fs).",
                total_raw_duration,
                MAX_DURATION_TRIGGER_SECONDS,
            )

        # Passo 5: Legendas karaoke palavra a palavra (.ass) com timestamps exatos do Whisper
        subtitles_path = generate_ass_subtitles(
            rendered_scenes=rendered_scenes,
            output_path=temp_root / "subtitles.ass",
            total_audio_duration=narration.duration,
            speed_factor=speed_factor,
            font_name=subtitle_font,
        )

        # Passo 6: Preparar overlay de partículas (se ativo), SFX whoosh e música de fundo
        overlay_path: Path | None = None
        overlay_opacity = 0.0
        overlay_desc: str | None = None
        if use_particles:
            overlay_path, overlay_opacity, overlay_desc = prepare_particles_overlay(
                overlays_dir=overlays_dir,
                work_dir=temp_root,
                cache_dir=overlay_cache_dir,
            )
        else:
            LOGGER.info("Overlay de partículas desativado (usa --particles ou ENABLE_PARTICLES=true para ativar).")

        whoosh_path: Path | None = None
        sfx_desc: str | None = None
        if len(rendered_scenes) > 1:
            whoosh_path, sfx_desc = prepare_whoosh_sfx(sfx_dir=sfx_dir, work_dir=temp_root)

        music_path = select_background_music(music_dir, payload.musica_mood)

        # Passo 7: Renderizar/normalizar cada cena (Veo vídeo ou imagem com Ken Burns)
        clips_dir = temp_root / "clips"
        ambient_dir = temp_root / "ambient"
        for item in rendered_scenes:
            if item.is_video_source:
                render_veo_scene_clip(
                    item,
                    clips_dir,
                    ambient_dir,
                    len(rendered_scenes),
                    clip_audio_volume=clip_audio_volume,
                )
            else:
                render_image_scene_clip(
                    item,
                    clips_dir,
                    len(rendered_scenes),
                    max_zoom=HYBRID_IMAGE_MAX_ZOOM if video_mode else DEFAULT_IMAGE_MAX_ZOOM,
                    ambient_dir=ambient_dir if video_mode else None,
                )

        # Montar faixa contínua de áudio ambiente nativo (apenas no Modo Flow/Vídeo)
        ambient_track_path: Path | None = None
        if video_mode:
            ambient_track_path = build_ambient_audio_track(
                rendered_scenes=rendered_scenes,
                total_raw_duration=total_raw_duration,
                output_wav_path=temp_root / "ambient_track.wav",
            )

        # Passo 8: Montagem final cinematográfica
        assemble_final_short(
            rendered_scenes=rendered_scenes,
            full_narration_path=narration.audio_path,
            subtitles_path=subtitles_path,
            overlay_path=overlay_path,
            overlay_opacity=overlay_opacity,
            ambient_track_path=ambient_track_path,
            whoosh_path=whoosh_path,
            music_path=music_path,
            output_video_path=output_video,
            total_raw_duration=total_raw_duration,
            speed_factor=speed_factor,
            expected_final_duration=expected_final_duration,
            enable_color_grade=use_color_grade,
            video_mode=video_mode,
            work_dir=temp_root,
        )

        # Verificação final com ffprobe
        final_duration = round(measure_media_duration(output_video), 2)
        file_size_mb = output_video.stat().st_size / (1024 * 1024)
        LOGGER.info(
            "=== Vídeo finalizado com sucesso! Ficheiro: %s (%.2f MB, %.2fs) ===",
            output_video,
            file_size_mb,
            final_duration,
        )

        metadata = {
            "titulo": payload.titulo,
            "descricao": payload.descricao,
            "musica_mood": payload.musica_mood,
            "duracao_segundos": final_duration,
            "cenas_total": len(payload.cenas),
            "modo_visual": "flow_video" if video_mode else "pollinations_image",
            "acelerado": speed_factor > 1.0,
            "fator_velocidade": round(speed_factor, 4),
            "tts_provider": narration.provider_used,
            "tts_providers": [narration.provider_used],
            "whisper_model": whisper_model,
            "pollinations_model": None if video_mode else pollinations_model,
            "clips_usados": [p.name for p in discovered_clips] if video_mode else None,
            "clip_audio_volume": clip_audio_volume if video_mode else None,
            "color_grade_ativo": use_color_grade,
            "overlay_usado": overlay_desc,
            "sfx_usado": sfx_desc,
            "musica_usada": str(music_path) if music_path else None,
            "video_path": str(output_video),
        }

        output_metadata.parent.mkdir(parents=True, exist_ok=True)
        output_metadata.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        LOGGER.info("Metadados guardados em %s.", output_metadata)

        return metadata
    finally:
        if keep_temp:
            LOGGER.info("Ficheiros temporários preservados em: %s", temp_root)
        else:
            shutil.rmtree(temp_root, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gera automaticamente um vídeo YouTube Short (1080x1920, <58s) a partir de JSON."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Caminho para ficheiro JSON de entrada (se omitido, usa env PAYLOAD_JSON ou --test).",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Modo de teste local: usa sample_payload.json (se --input não for indicado) com logs detalhados.",
    )
    parser.add_argument(
        "--clips-dir",
        type=Path,
        default=DEFAULT_CLIPS_DIR,
        help=(
            f"Pasta com clips de vídeo Google Flow/Veo (.mp4/.mov/.mkv/.webm) para Modo Vídeo "
            f"(padrão: {DEFAULT_CLIPS_DIR}). Se não contiver vídeos, usa Pollinations.ai."
        ),
    )
    parser.add_argument(
        "--particles",
        action="store_true",
        help="Ativa o overlay de partículas animadas mesmo no Modo Flow/Vídeo.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_VIDEO,
        help=f"Caminho de saída do vídeo MP4 (padrão: {DEFAULT_OUTPUT_VIDEO}).",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_OUTPUT_METADATA,
        help=f"Caminho de saída do JSON de metadados (padrão: {DEFAULT_OUTPUT_METADATA}).",
    )
    parser.add_argument(
        "--music-dir",
        type=Path,
        default=DEFAULT_MUSIC_DIR,
        help=f"Diretório raiz da biblioteca de música (padrão: {DEFAULT_MUSIC_DIR}).",
    )
    parser.add_argument(
        "--overlays-dir",
        type=Path,
        default=DEFAULT_OVERLAYS_DIR,
        help=f"Diretório de overlays .mp4 opcionais (padrão: {DEFAULT_OVERLAYS_DIR}).",
    )
    parser.add_argument(
        "--sfx-dir",
        type=Path,
        default=DEFAULT_SFX_DIR,
        help=f"Diretório de efeitos sonoros opcionais (padrão: {DEFAULT_SFX_DIR}).",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Mantém os ficheiros temporários (áudio, imagens, .ass e clipes) após a renderização.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignora a cache local de imagens/overlays e força nova geração.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Ativa logs de depuração detalhados.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    dotenv_path = PROJECT_ROOT / ".env"
    dotenv_map = dotenv_values(dotenv_path) if dotenv_path.is_file() else {}
    load_dotenv(dotenv_path, override=False)

    args = parse_args(argv)
    setup_logging(verbose=args.verbose or args.test)

    gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip() or None
    gemini_model = os.environ.get("GEMINI_TTS_MODEL", DEFAULT_GEMINI_TTS_MODEL).strip() or DEFAULT_GEMINI_TTS_MODEL
    gemini_voice = os.environ.get("GEMINI_TTS_VOICE", DEFAULT_GEMINI_TTS_VOICE).strip() or DEFAULT_GEMINI_TTS_VOICE

    edge_voice = os.environ.get("TTS_VOICE", DEFAULT_EDGE_TTS_VOICE).strip() or DEFAULT_EDGE_TTS_VOICE
    edge_rate = os.environ.get("TTS_RATE", DEFAULT_EDGE_TTS_RATE).strip() or DEFAULT_EDGE_TTS_RATE
    whisper_model = os.environ.get("WHISPER_MODEL", DEFAULT_WHISPER_MODEL).strip() or DEFAULT_WHISPER_MODEL
    whisper_language = os.environ.get("WHISPER_LANGUAGE", DEFAULT_WHISPER_LANGUAGE).strip() or DEFAULT_WHISPER_LANGUAGE
    subtitle_font = os.environ.get("SUBTITLE_FONT", DEFAULT_SUBTITLE_FONT).strip() or DEFAULT_SUBTITLE_FONT

    pollinations_api_key = os.environ.get("POLLINATIONS_API_KEY", "").strip() or None
    pollinations_model = (
        os.environ.get("POLLINATIONS_MODEL", DEFAULT_POLLINATIONS_MODEL).strip()
        or DEFAULT_POLLINATIONS_MODEL
    )

    clip_audio_volume = parse_float_env(
        "CLIP_AUDIO_VOLUME",
        DEFAULT_CLIP_AUDIO_VOLUME,
        min_val=0.0,
        max_val=1.5,
    )
    env_particles = parse_optional_bool_env("ENABLE_PARTICLES")
    enable_particles: bool | None = True if args.particles else env_particles
    enable_color_grade: bool | None = parse_optional_bool_env("ENABLE_COLOR_GRADE")

    try:
        video_mode, discovered_clips = discover_local_clips(args.clips_dir)

        if not video_mode and pollinations_model.lower() != DEFAULT_POLLINATIONS_MODEL:
            env_file_model = (dotenv_map.get("POLLINATIONS_MODEL") or "").strip()
            source_hint = "no ficheiro .env" if env_file_model == pollinations_model else "nas variáveis de ambiente"
            LOGGER.warning(
                "ATENÇÃO: POLLINATIONS_MODEL='%s' (%s) está a sobrepor o modelo padrão '%s'. "
                "Remove ou altera para '%s' se quiseres máxima consistência visual 3D.",
                pollinations_model,
                source_hint,
                DEFAULT_POLLINATIONS_MODEL,
                DEFAULT_POLLINATIONS_MODEL,
            )

        tts_provider = resolve_tts_provider(os.environ.get("TTS_PROVIDER"), gemini_api_key)
        payload = load_payload(
            input_path=args.input,
            test_mode=args.test,
            require_image_prompt=not video_mode,
        )
        render_short(
            payload,
            output_video=args.output,
            output_metadata=args.metadata,
            music_dir=args.music_dir,
            clips_dir=args.clips_dir,
            local_clips=discovered_clips if video_mode else None,
            overlays_dir=args.overlays_dir,
            sfx_dir=args.sfx_dir,
            tts_provider=tts_provider,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            gemini_voice=gemini_voice,
            edge_voice=edge_voice,
            edge_rate=edge_rate,
            whisper_model=whisper_model,
            whisper_language=whisper_language,
            subtitle_font=subtitle_font,
            pollinations_api_key=pollinations_api_key,
            pollinations_model=pollinations_model,
            clip_audio_volume=clip_audio_volume,
            enable_particles=enable_particles,
            enable_color_grade=enable_color_grade,
            cache_dir=None if args.no_cache else DEFAULT_CACHE_DIR,
            overlay_cache_dir=None if args.no_cache else DEFAULT_OVERLAY_CACHE_DIR,
            keep_temp=args.keep_temp,
        )
        return 0
    except (PayloadValidationError, FileNotFoundError, EnvironmentError) as exc:
        LOGGER.error("%s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Erro inesperado durante a geração do Short: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
