#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import re
import json
import glob
import shutil
import threading
import subprocess
import logging
import random
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List

import numpy as np
import torch
import gradio as gr
import pandas as pd
import librosa
import soundfile as sf
from scipy.io import wavfile
from scipy import signal
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger("rvc_train")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def get_writable_storage_root() -> Path:
    for candidate in ("/persistent", "/data", "/mnt/data", "/tmp"):
        try:
            root = Path(candidate)
            root.mkdir(parents=True, exist_ok=True)

            test_file = root / ".rvc_write_test"
            test_file.write_text("ok", encoding="utf-8")
            test_file.unlink(missing_ok=True)
            return root
        except OSError:
            continue

    raise RuntimeError("Nenhum diretório gravável foi encontrado.")


STORAGE_ROOT = get_writable_storage_root()
BASE_DIR = STORAGE_ROOT / "rvc_training"

JOBS_DIR = BASE_DIR / "jobs"
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
PREVIEWS_DIR = BASE_DIR / "previews"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
TEMP_DIR = BASE_DIR / "temp"
DOWNLOADS_DIR = BASE_DIR / "downloads"
ASSETS_DIR = BASE_DIR / "assets"
WEIGHTS_DIR = BASE_DIR / "weights"

for directory in (
    JOBS_DIR,
    DATASETS_DIR,
    MODELS_DIR,
    LOGS_DIR,
    PREVIEWS_DIR,
    CHECKPOINTS_DIR,
    TEMP_DIR,
    DOWNLOADS_DIR,
    ASSETS_DIR,
    WEIGHTS_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)

JOBS_FILE = JOBS_DIR / "jobs.json"

SR_TARGET = 40000
MIN_AUDIO_SECONDS = 180
MAX_AUDIO_SECONDS = 40 * 60
MIN_EPOCHS = 50
MAX_EPOCHS = 1000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE_LABEL = (
    f"GPU ({torch.cuda.get_device_name(0)})"
    if DEVICE == "cuda"
    else "CPU"
)

STATUS_WAITING = "Esperando"
STATUS_PREPROCESSING = "Pre-processando"
STATUS_EXTRACTING_F0 = "Extraindo F0"
STATUS_EXTRACTING_FEATURES = "Extraindo Features"
STATUS_TRAINING_INDEX = "Treinando Indice"
STATUS_TRAINING = "Treinando"
STATUS_DONE = "Concluido"
STATUS_FAILED = "Falha"

JOBS_CACHE: Dict[str, dict] = {}
_JOBS_CACHE_LOCK = threading.RLock()
_CANCELLED_JOBS: set[str] = set()
_CANCELLED_JOBS_LOCK = threading.Lock()

_LOG_BUFFERS: Dict[str, List[str]] = {}
_LOG_BUFFER_LOCK = threading.RLock()

_DISK_WRITER_STOP = threading.Event()


def atomic_json_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )
        file.flush()
        os.fsync(file.fileno())

    os.replace(temporary_path, path)


def load_jobs_from_disk() -> dict:
    if not JOBS_FILE.exists():
        return {}

    try:
        with JOBS_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except Exception:
        logger.exception("Não foi possível carregar jobs.json.")
        return {}


def disk_writer_daemon() -> None:
    while not _DISK_WRITER_STOP.wait(3.0):
        try:
            with _JOBS_CACHE_LOCK:
                snapshot = {
                    job_id: dict(job)
                    for job_id, job in JOBS_CACHE.items()
                }

            atomic_json_write(JOBS_FILE, snapshot)
        except Exception:
            logger.exception("Erro ao persistir jobs em disco.")

            
def get_jobs() -> Dict[str, dict]:
    with _JOBS_CACHE_LOCK:
        return {
            job_id: dict(job)
            for job_id, job in JOBS_CACHE.items()
        }


def get_job(job_id: str) -> Optional[dict]:
    with _JOBS_CACHE_LOCK:
        job = JOBS_CACHE.get(job_id)
        return dict(job) if job else None


def set_job(job_id: str, job_data: dict) -> None:
    with _JOBS_CACHE_LOCK:
        JOBS_CACHE[job_id] = dict(job_data)


def cancel_job(job_id: str) -> None:
    with _CANCELLED_JOBS_LOCK:
        _CANCELLED_JOBS.add(job_id)

    with _JOBS_CACHE_LOCK:
        JOBS_CACHE.pop(job_id, None)

    with _LOG_BUFFER_LOCK:
        _LOG_BUFFERS.pop(job_id, None)


def update_job(job_id: str, **changes) -> dict:
    with _CANCELLED_JOBS_LOCK:
        if job_id in _CANCELLED_JOBS:
            return {}

    with _JOBS_CACHE_LOCK:
        current = dict(JOBS_CACHE.get(job_id, {}))
        current.update(changes)
        current["job_id"] = job_id
        current["updated_at"] = datetime.now().isoformat()
        JOBS_CACHE[job_id] = current
        return dict(current)

    def delete_job(job_id: str) -> None:
        cancel_job(job_id)
        log_path = LOGS_DIR / f"{job_id}.log"
        log_path.unlink(missing_ok=True)

def append_log(job_id: str, message: str) -> None:
    with _CANCELLED_JOBS_LOCK:
        if job_id in _CANCELLED_JOBS:
            return

    timestamp = datetime.now().strftime("%H:%M:%S")
    line = f"[{timestamp}] {message}\n"

    with _LOG_BUFFER_LOCK:
        buffer = _LOG_BUFFERS.setdefault(job_id, [])
        buffer.append(line)

        should_flush = (
            len(buffer) >= 10
            or "ERRO" in message.upper()
            or "FATAL" in message.upper()
        )

        if not should_flush:
            return

        lines = "".join(buffer)
        _LOG_BUFFERS[job_id] = []

    path = LOGS_DIR / f"{job_id}.log"
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as file:
        file.write(lines)


def flush_all_logs() -> None:
    with _LOG_BUFFER_LOCK:
        buffers = dict(_LOG_BUFFERS)
        _LOG_BUFFERS.clear()

    for job_id, lines in buffers.items():
        path = LOGS_DIR / f"{job_id}.log"
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("a", encoding="utf-8") as file:
            file.write("".join(lines))


JOB_ID_PATTERN = re.compile(r"^train_\d{8}_\d{6}_\d{4}$")


def validate_job_id(job_id: str) -> str:
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise ValueError("ID de job inválido.")
    return job_id


def generate_job_id() -> str:
    return (
        f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
        f"{random.randint(1000, 9999)}"
    )


def sanitize_filename(name: str) -> str:
    if not name:
        return "modelo_rvc"

    value = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(name).strip())
    value = re.sub(r"_+", "_", value).strip("_")
    return value[:50] or "modelo_rvc"

    JOBS_CACHE.clear()

loaded_jobs = load_jobs_from_disk()
with _JOBS_CACHE_LOCK:
    for job_id, job in loaded_jobs.items():
        if isinstance(job, dict):
            JOBS_CACHE[str(job_id)] = job

active_statuses = {
    STATUS_WAITING,
    STATUS_PREPROCESSING,
    STATUS_EXTRACTING_F0,
    STATUS_EXTRACTING_FEATURES,
    STATUS_TRAINING_INDEX,
    STATUS_TRAINING,
}

with _JOBS_CACHE_LOCK:
    for job in JOBS_CACHE.values():
        if job.get("status") in active_statuses:
            job["status"] = STATUS_WAITING
            job["message"] = (
                "Space reiniciada. Job aguardando retomada pelo checkpoint."
            )
            job["recovered"] = True
            job["updated_at"] = datetime.now().isoformat()

_disk_writer_thread = threading.Thread(
    target=disk_writer_daemon,
    name="rvc-jobs-disk-writer",
    daemon=True,
)
_disk_writer_thread.start()

import subprocess
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import librosa
import soundfile as sf
from scipy.io import wavfile
from scipy import signal


def check_ffmpeg() -> bool:
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return result.returncode == 0
    except Exception:
        return False


FFMPEG_AVAILABLE = check_ffmpeg()

if not FFMPEG_AVAILABLE:
    logger.warning("ffmpeg não encontrado.")


def get_media_duration(filepath: str) -> Optional[float]:
    """
    Primeiro tenta ler os metadados sem subprocess.
    """
    try:
        info = sf.info(filepath)
        if info.samplerate > 0:
            return float(info.frames / info.samplerate)
    except Exception:
        pass

    try:
        return float(librosa.get_duration(path=filepath))
    except Exception:
        return None
def convert_audio_to_wav(
    input_path: str,
    output_path: str,
    sample_rate: int = SR_TARGET,
) -> str:
    if not FFMPEG_AVAILABLE:
        raise RuntimeError("ffmpeg não está instalado na Space.")

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(input_path),
        "-vn", "-acodec", "pcm_s16le", "-ac", "1",
        "-ar", str(int(sample_rate)),
        "-af", "highpass=f=80,lowpass=f=8000,afftdn=nf=-25",
        str(output_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg falhou: {result.stderr[-1000:]}"
        )

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("ffmpeg produziu um arquivo vazio.")

    return str(output_path)

def extract_audio_from_video(
    video_path: str,
    output_path: str,
    sample_rate: int = SR_TARGET,
) -> str:
    return convert_audio_to_wav(
        video_path,
        output_path,
        sample_rate,
    )


def process_audio_pipeline(
    input_path: str,
    output_dir: str,
    sample_rate: int = SR_TARGET,
) -> dict:
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Arquivo de áudio não encontrado: {input_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    temporary_wav = output_dir / "input_converted.wav"
    processed_wav = output_dir / "processed.wav"

    convert_audio_to_wav(
        str(input_path),
        str(temporary_wav),
        sample_rate,
    )

    filter_chain = (
        "silenceremove=stop_periods=-1:"
        "stop_duration=0.5:"
        "stop_threshold=-50dB,"
        "loudnorm=I=-16:LRA=11:TP=-1.5,"
        "afftdn=nf=-25,"
        "highpass=f=80,"
        "lowpass=f=8000,"
        "alimiter=level_in=1:level_out=1:"
        "attack=5:release=50"
    )

    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(temporary_wav),
        "-af",
        filter_chain,
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(int(sample_rate)),
        str(processed_wav),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )

    if (
        result.returncode != 0
        or not processed_wav.is_file()
        or processed_wav.stat().st_size == 0
    ):
        logger.warning(
            "Filtro avançado falhou; usando áudio convertido."
        )
        shutil.copy2(temporary_wav, processed_wav)

    segments = []
    total_duration = 0.0

    try:
        audio, actual_sr = librosa.load(
            str(processed_wav),
            sr=int(sample_rate),
            mono=True,
        )

        segment_duration = 3.7
        overlap = 0.3
        segment_length = int(segment_duration * actual_sr)
        hop_length = int(
            (segment_duration - overlap) * actual_sr
        )

        if len(audio) < segment_length:
            audio = np.pad(
                audio,
                (0, segment_length - len(audio)),
            )

        for segment_index, start in enumerate(
            range(
                0,
                max(1, len(audio) - segment_length + 1),
                max(1, hop_length),
            )
        ):
            segment = audio[start:start + segment_length]

            if len(segment) < segment_length:
                segment = np.pad(
                    segment,
                    (0, segment_length - len(segment)),
                )

            rms = float(np.sqrt(np.mean(segment ** 2)))
            if not np.isfinite(rms) or rms <= 0.001:
                continue

            segment_path = output_dir / (
                f"segment_{segment_index:04d}.wav"
            )
            pcm16 = (
                np.clip(segment, -1.0, 1.0) * 32767
            ).astype(np.int16)

            wavfile.write(
                str(segment_path),
                int(actual_sr),
                pcm16,
            )

            segments.append(str(segment_path))
            total_duration += len(segment) / actual_sr

        if not segments:
            raise RuntimeError(
                "Nenhum segmento com volume suficiente foi encontrado."
            )

    except Exception as exc:
        logger.warning("Segmentação falhou: %s", exc)
        fallback_path = output_dir / "segment_0000.wav"
        shutil.copy2(processed_wav, fallback_path)
        segments = [str(fallback_path)]
        total_duration = (
            get_media_duration(str(processed_wav)) or 0.0
        )

    temporary_wav.unlink(missing_ok=True)

    return {
        "segments": segments,
        "total_segments": len(segments),
        "total_duration": total_duration,
        "sample_rate": int(sample_rate),
        "processed_file": str(processed_wav),
    }

    def get_rms(
        y: np.ndarray,
        frame_length: int = 2048,
        hop_length: int = 512,
    ) -> np.ndarray:
        y = np.asarray(y, 
    dtype=np.float32)

    if y.ndim != 1:
        y = np.mean(y, axis=0)

    if y.size == 0:
        return np.zeros(1, dtype=np.float32)

    frame_length = max(1, int(frame_length))
    hop_length = max(1, int(hop_length))
    padding = frame_length // 2

    padded = np.pad(
        y,
        (padding, padding),
        mode="constant",
    )

    frames = np.lib.stride_tricks.sliding_window_view(
        padded,
        frame_length,
    )[::hop_length]

    if frames.size == 0:
        return np.zeros(1, dtype=np.float32)

    return np.sqrt(
        np.mean(np.square(frames), axis=-1)
    ).astype(np.float32)

class Slicer:
    def __init__(
        self,
        sr: int,
        threshold: float = -40.0,
        min_length: int = 5000,
        min_interval: int = 300,
        hop_size: int = 20,
        max_sil_kept: int = 5000,
    ):
        self.sr = int(sr)
        self.threshold = 10 ** (threshold / 20.0)

        self.hop_size = max(
            1,
            round(self.sr * hop_size / 1000),
        )

        min_interval_samples = self.sr * min_interval / 1000

        self.win_size = max(
            1,
            min(
                round(min_interval_samples),
                4 * self.hop_size,
            ),
        )

        self.min_length = max(
            1,
            round(
                self.sr
                * min_length
                / 1000
                / self.hop_size
            ),
        )

        self.min_interval = max(
            1,
            round(
                min_interval_samples
                / self.hop_size
            ),
        )

        self.max_sil_kept = max(
            1,
            round(
                self.sr
                * max_sil_kept
                / 1000
                / self.hop_size
            ),
        )

    def _apply_slice(
        self,
        waveform: np.ndarray,
        begin: int,
        end: int,
    ) -> np.ndarray:
        begin_sample = max(
            0,
            int(begin * self.hop_size),
        )
        end_sample = max(
            begin_sample,
            int(end * self.hop_size),
        )

        if waveform.ndim > 1:
            end_sample = min(
                waveform.shape[-1],
                end_sample,
            )
            return waveform[..., begin_sample:end_sample]

        end_sample = min(
            waveform.shape[0],
            end_sample,
        )
        return waveform[begin_sample:end_sample]

    def slice(
        self,
        waveform: np.ndarray,
    ) -> list[np.ndarray]:
        waveform = np.asarray(waveform)

        if waveform.ndim > 1:
            samples = np.mean(waveform, axis=0)
        else:
            samples = waveform

        if samples.size <= self.min_length:
            return [waveform]

        rms_list = get_rms(
            samples,
            frame_length=self.win_size,
            hop_length=self.hop_size,
        )

        silence_tags = []
        silence_start = None
        clip_start = 0
        total_frames = len(rms_list)

        for index, rms in enumerate(rms_list):
            if rms < self.threshold:
                if silence_start is None:
                    silence_start = index
                continue

            if silence_start is None:
                continue

            is_leading_silence = (
                silence_start == 0
                and index > self.max_sil_kept
            )

            need_middle_slice = (
                index - silence_start >= self.min_interval
                and index - clip_start >= self.min_length
            )

            if not is_leading_silence and not need_middle_slice:
                silence_start = None
                continue

            if index - silence_start <= self.max_sil_kept:
                local = rms_list[
                    silence_start:index + 1
                ]
                position = int(
                    np.argmin(local) + silence_start
                )
                silence_tags.append(
                    (0, position)
                    if silence_start == 0
                    else (position, position)
                )
                clip_start = position

            else:
                left_limit = min(
                    total_frames,
                    silence_start + self.max_sil_kept + 1,
                )
                right_limit = min(
                    total_frames,
                    index + 1,
                )

                left_region = rms_list[
                    silence_start:left_limit
                ]
                right_region = rms_list[
                    max(0, index - self.max_sil_kept):
                    right_limit
                ]

                if left_region.size == 0:
                    left = silence_start
                else:
                    left = int(
                        np.argmin(left_region)
                        + silence_start
                    )

                if right_region.size == 0:
                    right = index
                else:
                    right = int(
                        np.argmin(right_region)
                        + max(
                            0,
                            index - self.max_sil_kept,
                        )
                    )

                right = max(left, right)

                if silence_start == 0:
                    silence_tags.append((0, right))
                else:
                    silence_tags.append((left, right))

                clip_start = right

            silence_start = None

        if silence_start is not None:
            remaining = total_frames - silence_start

            if remaining >= self.min_interval:
                silence_end = min(
                    total_frames,
                    silence_start + self.max_sil_kept,
                )

                local = rms_list[
                    silence_start:silence_end
                ]

                if local.size:
                    position = int(
                        np.argmin(local) + silence_start
                    )
                    silence_tags.append(
                        (position, total_frames)
                    )

        if not silence_tags:
            return [waveform]

        chunks = []

        if silence_tags[0][0] > 0:
            chunks.append(
                self._apply_slice(
                    waveform,
                    0,
                    silence_tags[0][0],
                )
            )

        for index in range(len(silence_tags) - 1):
            chunks.append(
                self._apply_slice(
                    waveform,
                    silence_tags[index][1],
                    silence_tags[index + 1][0],
                )
            )

        if silence_tags[-1][1] < total_frames:
            chunks.append(
                self._apply_slice(
                    waveform,
                    silence_tags[-1][1],
                    total_frames,
                )
            )

        return [
            chunk
            for chunk in chunks
            if chunk is not None and chunk.size > 0
        ]

def load_audio(path: str, sr: int) -> np.ndarray:
    audio, _ = librosa.load(
        path,
        sr=int(sr),
        mono=True,
    )

    return np.nan_to_num(
        audio,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(np.float32)
        
class PreProcess:
    def __init__(
        self,
        sr: int,
        exp_dir: str,
        per: float = 3.7,
    ):
        self.sr = int(sr)
        self.exp_dir = Path(exp_dir)
        self.per = float(per)
        self.overlap = 0.3
        self.tail = self.per + self.overlap
        self.max_amplitude = 0.9
        self.alpha = 0.75
        self.n_written = 0
        self.n_discarded = 0

        self.slicer = Slicer(
            sr=self.sr,
            threshold=-42,
            min_length=1500,
            min_interval=400,
            hop_size=15,
            max_sil_kept=500,
        )

        self.bh, self.ah = signal.butter(
            N=5,
            Wn=48,
            btype="high",
            fs=self.sr,
        )

        self.gt_wavs_dir = self.exp_dir / "0_gt_wavs"
        self.wavs16k_dir = self.exp_dir / "1_16k_wavs"

        self.gt_wavs_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        self.wavs16k_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def norm_write(
        self,
        audio: np.ndarray,
        index_0: int,
        index_1: int,
    ) -> bool:
        audio = np.asarray(
            audio,
            dtype=np.float32,
        )

        if audio.size < int(0.5 * self.sr):
            self.n_discarded += 1
            return False

        maximum = float(np.max(np.abs(audio)))

        if (
            not np.isfinite(maximum)
            or maximum <= 0
            or maximum > 2.5
        ):
            self.n_discarded += 1
            return False

        audio = (
            audio / maximum
            * self.max_amplitude
            * self.alpha
            + (1.0 - self.alpha) * audio
        )

        audio = np.nan_to_num(
            audio,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        audio = np.clip(
            audio,
            -1.0,
            1.0,
        )

        name = f"{index_0}_{index_1}.wav"

        gt_path = self.gt_wavs_dir / name
        wav16k_path = self.wavs16k_dir / name

        wavfile.write(
            str(gt_path),
            self.sr,
            (audio * 32767.0).astype(np.int16),
        )

        audio_16k = librosa.resample(
            audio,
            orig_sr=self.sr,
            target_sr=16000,
        ).astype(np.float32)

        wavfile.write(
            str(wav16k_path),
            16000,
            (audio_16k * 32767.0).astype(np.int16),
        )

        self.n_written += 1
        return True

    def pipeline(
        self,
        path: str,
        index_0: int,
        total: int,
    ) -> bool:
        try:
            audio = load_audio(path, self.sr)

            audio = signal.lfilter(
                self.bh,
                self.ah,
                audio,
            )

            for audio_slice in self.slicer.slice(audio):
                segment_index = 0
                start_index = 0

                while True:
                    start = int(
                        self.sr
                        * (self.per - self.overlap)
                        * start_index
                    )
                    start_index += 1

                    remaining = audio_slice[start:]

                    if len(remaining) > self.tail * self.sr:
                        current = audio_slice[
                            start:
                            start + int(self.per * self.sr)
                        ]

                        self.norm_write(
                            current,
                            index_0,
                            segment_index,
                        )
                        segment_index += 1
                    else:
                        self.norm_write(
                            remaining,
                            index_0,
                            segment_index,
                        )
                        break

            return True

        except Exception as exc:
            logger.warning(
                "Erro no pré-processamento de %s: %s",
                path,
                exc,
            )
            return False


def preprocess_trainset(
    input_root: str,
    sr: int,
    exp_dir: str,
    per: float = 3.7,
) -> dict:
    input_root = Path(input_root)

    names = sorted(
        path.name
        for path in input_root.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".wav"
    )

    processor = PreProcess(
        sr=sr,
        exp_dir=exp_dir,
        per=per,
    )

    successful = 0

    for index, name in enumerate(names):
        if processor.pipeline(
            str(input_root / name),
            index,
            len(names),
        ):
            successful += 1

    if processor.n_discarded:
        logger.warning(
            "Pré-processamento: %d segmentos salvos, "
            "%d descartados.",
            processor.n_written,
            processor.n_discarded,
        )

    return {
        "input_files": len(names),
        "successful_files": successful,
        "written_segments": processor.n_written,
        "discarded_segments": processor.n_discarded,
    }

    from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import librosa


class FeatureInput:
    def __init__(
        self,
        samplerate: int = 16000,
        hop_size: int = 160,
    ):
        self.fs = int(samplerate)
        self.hop = int(hop_size)

        self.f0_bin = 256
        self.f0_max = 1100.0
        self.f0_min = 50.0

        self.f0_mel_min = (
            1127
            * np.log1p(self.f0_min / 700)
        )
        self.f0_mel_max = (
            1127
            * np.log1p(self.f0_max / 700)
        )

    def compute_f0(
        self,
        path: str,
        method: str = "yin",
    ) -> np.ndarray:
        audio = load_audio(path, self.fs)

        expected_length = max(
            1,
            audio.shape[0] // self.hop,
        )

        if method not in {"yin", "dio"}:
            method = "yin"

        try:
            if method == "dio":
                try:
                    import pyworld as pw

                    f0, _ = pw.dio(
                        audio.astype(np.float64),
                        self.fs,
                        f0_floor=self.f0_min,
                        f0_ceil=self.f0_max,
                        frame_period=(
                            self.hop
                            * 1000
                            / self.fs
                        ),
                    )
                    f0 = pw.stonemask(
                        audio.astype(np.float64),
                        f0,
                        _,
                        self.fs,
                    )
                except ImportError:
                    logger.warning(
                        "pyworld não instalado; usando YIN."
                    )
                    f0 = librosa.yin(
                        audio,
                        fmin=self.f0_min,
                        fmax=self.f0_max,
                        sr=self.fs,
                        hop_length=self.hop,
                    )
            else:
                f0 = librosa.yin(
                    audio,
                    fmin=self.f0_min,
                    fmax=self.f0_max,
                    sr=self.fs,
                    hop_length=self.hop,
                )

        except Exception as exc:
            logger.warning(
                "Falha ao extrair F0 de %s: %s",
                path,
                exc,
            )
            f0 = np.zeros(
                expected_length,
                dtype=np.float32,
            )

        f0 = np.asarray(
            f0,
            dtype=np.float32,
        )

        f0 = np.nan_to_num(
            f0,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        if len(f0) < expected_length:
            f0 = np.pad(
                f0,
                (0, expected_length - len(f0)),
            )
        else:
            f0 = f0[:expected_length]

        voiced = f0 > 0
        unvoiced = ~voiced

        if np.any(voiced) and np.any(unvoiced):
            voiced_indices = np.where(voiced)[0]
            unvoiced_indices = np.where(unvoiced)[0]

            f0[unvoiced_indices] = np.interp(
                unvoiced_indices,
                voiced_indices,
                f0[voiced_indices],
            )

        return f0.astype(np.float32)

    def coarse_f0(
        self,
        f0: np.ndarray,
    ) -> np.ndarray:
        f0 = np.asarray(
            f0,
            dtype=np.float32,
        )

        f0_mel = (
            1127
            * np.log1p(f0 / 700)
        )

        positive = f0_mel > 0

        f0_mel[positive] = (
            (
                f0_mel[positive]
                - self.f0_mel_min
            )
            * (self.f0_bin - 2)
            / (
                self.f0_mel_max
                - self.f0_mel_min
            )
            + 1
        )

        f0_mel[f0_mel <= 1] = 1
        f0_mel[
            f0_mel > self.f0_bin - 1
        ] = self.f0_bin - 1

        return np.rint(
            f0_mel
        ).astype(np.int64)

def run_f0_extraction(
    exp_dir: str,
    method: str = "yin",
) -> int:
    feature_input = FeatureInput()

    input_root = (
        Path(exp_dir)
        / "1_16k_wavs"
    )
    coarse_root = (
        Path(exp_dir)
        / "2a_f0"
    )
    fine_root = (
        Path(exp_dir)
        / "2b-f0nsf"
    )

    if not input_root.is_dir():
        raise RuntimeError(
            f"Diretório de áudio não encontrado: {input_root}"
        )

    coarse_root.mkdir(
        parents=True,
        exist_ok=True,
    )
    fine_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    names = sorted(
        path.name
        for path in input_root.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".wav"
    )

    for name in names:
        base_name = Path(name).stem
        input_path = input_root / name

        f0 = feature_input.compute_f0(
            str(input_path),
            method=method,
        )
        coarse = feature_input.coarse_f0(f0)

        np.save(
            fine_root / f"{base_name}.npy",
            f0,
            allow_pickle=False,
        )

        np.save(
            coarse_root / f"{base_name}.npy",
            coarse,
            allow_pickle=False,
        )

    return len(names)

    def run_feature_extraction(
    exp_dir: str,
    version: str = "v2",
    job_id: Optional[str] = None,
) -> Tuple[int, bool]:
    input_root = (
        Path(exp_dir)
        / "1_16k_wavs"
    )

    if not input_root.is_dir():
        raise RuntimeError(
            f"Diretório de features não encontrado: {input_root}"
        )

    if version not in {"v1", "v2"}:
        raise ValueError(
            "Versão deve ser 'v1' ou 'v2'."
        )

    output_root = (
        Path(exp_dir)
        / ("3_feature256"
           if version == "v1"
           else "3_feature768")
    )
    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    feat_dim = 256 if version == "v1" else 768
    hubert_model = None
    used_real_hubert = False

    try:
        from transformers import HubertModel
        from huggingface_hub import snapshot_download

        hubert_cache_dir = (
            ASSETS_DIR
            / "hubert_base"
        )

        required_files = {
            "pytorch_model.bin",
            "config.json",
            "preprocessor_config.json",
        }

        cache_valid = (
            hubert_cache_dir.is_dir()
            and all(
                (hubert_cache_dir / filename).is_file()
                for filename in required_files
            )
        )

        if not cache_valid:
            if job_id:
                append_log(
                    job_id,
                    "Baixando HuBERT...",
                )

            hubert_cache_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            snapshot_download(
                repo_id="lj1995/VoiceConversionWebUI",
                allow_patterns=["hubert_base/*"],
                local_dir=str(ASSETS_DIR),
                cache_dir=None,
            )

        missing = [
            filename
            for filename in required_files
            if not (
                hubert_cache_dir
                / filename
            ).is_file()
        ]

        if missing:
            raise RuntimeError(
                f"Download incompleto: {missing}"
            )

        hubert_model = (
            HubertModel.from_pretrained(
                str(hubert_cache_dir),
                torch_dtype=torch.float32,
            )
            .to(DEVICE)
            .eval()
        )

        used_real_hubert = True

        if job_id:
            append_log(
                job_id,
                "Content-vec (HuBERT) carregado.",
            )

    except Exception as exc:
        logger.warning(
            "Falha ao carregar HuBERT: %s",
            exc,
        )

        hubert_model = None
        used_real_hubert = False

        if job_id:
            append_log(
                job_id,
                f"AVISO: usando fallback sem HuBERT: {exc}",
            )

    v1_projection = None

    if version == "v1" and used_real_hubert:
        rng = np.random.RandomState(42)
        v1_projection = (
            rng.randn(768, 256)
            .astype(np.float32)
            * (1.0 / np.sqrt(768))
        )

    names = sorted(
        path.name
        for path in input_root.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".wav"
    )

    for name in names:
        base_name = Path(name).stem
        output_file = (
            output_root
            / f"{base_name}.npy"
        )

        if output_file.is_file():
            continue

        input_path = input_root / name

        try:
            audio, _ = librosa.load(
                str(input_path),
                sr=16000,
                mono=True,
            )

            audio = np.nan_to_num(
                audio,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).astype(np.float32)

            if hubert_model is not None:
                audio_tensor = (
                    torch.from_numpy(audio)
                    .float()
                    .unsqueeze(0)
                    .to(DEVICE)
                )

                with torch.no_grad():
                    output = hubert_model(
                        audio_tensor
                    )

                    features = (
                        output.last_hidden_state
                        .squeeze(0)
                        .float()
                        .cpu()
                        .numpy()
                    )

                if (
                    version == "v1"
                    and v1_projection is not None
                ):
                    features = (
                        features
                        @ v1_projection
                    ).astype(np.float32)

            else:
                n_frames = max(
                    1,
                    len(audio) // 320,
                )

                stft = np.abs(
                    librosa.stft(
                        audio,
                        n_fft=512,
                        hop_length=320,
                    )
                )

                if stft.shape[1] < n_frames:
                    stft = np.pad(
                        stft,
                        (
                            (0, 0),
                            (
                                0,
                                n_frames
                                - stft.shape[1],
                            ),
                        ),
                    )
                else:
                    stft = stft[:, :n_frames]

                rng = np.random.RandomState(42)
                projection = (
                    rng.randn(feat_dim, stft.shape[0])
                    .astype(np.float32)
                    * 0.01
                )

                features = (
                    projection @ stft
                ).T.astype(np.float32)

                features /= (
                    np.linalg.norm(
                        features,
                        axis=1,
                        keepdims=True,
                    )
                    + 1e-8
                )
                features *= 0.5

            if (
                features.ndim != 2
                or features.shape[1] != feat_dim
            ):
                raise RuntimeError(
                    f"Dimensão inválida para {name}: "
                    f"{features.shape}"
                )

            np.save(
                output_file,
                features,
                allow_pickle=False,
            )

        except Exception as exc:
            logger.exception(
                "Erro ao extrair feature de %s",
                name,
            )

            if job_id:
                append_log(
                    job_id,
                    f"ERRO ao extrair feature de "
                    f"{name}: {exc}",
                )

    return len(names), used_real_hubert

    def train_index(
    exp_name: str,
    version: str = "v2",
    exp_dir_base: str = "logs",
) -> Optional[str]:
    try:
        import faiss
    except ImportError:
        logger.warning(
            "faiss não está instalado."
        )
        return None

    exp_dir = (
        Path(exp_dir_base)
        / exp_name
    )

    feature_dir = (
        exp_dir / "3_feature256"
        if version == "v1"
        else exp_dir / "3_feature768"
    )

    if not feature_dir.is_dir():
        return None

    npy_files = sorted(
        feature_dir.glob("*.npy")
    )

    if not npy_files:
        logger.warning(
            "Nenhuma feature encontrada."
        )
        return None

    expected_dim = (
        256
        if version == "v1"
        else 768
    )

    features = []

    for npy_file in npy_files:
        try:
            feat = np.load(
                npy_file,
                allow_pickle=False,
            )

            if feat.size == 0:
                continue

            if feat.ndim == 1:
                feat = feat.reshape(1, -1)

            if (
                feat.ndim != 2
                or feat.shape[1] != expected_dim
            ):
                logger.warning(
                    "Feature inválida %s: %s",
                    npy_file,
                    feat.shape,
                )
                continue

            features.append(
                feat.astype(
                    np.float32,
                    copy=False,
                )
            )

        except Exception as exc:
            logger.warning(
                "Erro ao carregar %s: %s",
                npy_file,
                exc,
            )

    if not features:
        logger.warning(
            "Nenhuma feature válida encontrada."
        )
        return None

    try:
        big_npy = np.concatenate(
            features,
            axis=0,
        )

        permutation = (
            np.random.permutation(
                big_npy.shape[0]
            )
        )
        big_npy = big_npy[permutation]
        n_vectors = big_npy.shape[0]

        min_ivf_points = 39 * 4

        if n_vectors < min_ivf_points:
            index = faiss.IndexFlatL2(
                expected_dim
            )
            index.add(
                big_npy.astype(
                    np.float32,
                    copy=False,
                )
            )

            index_path = (
                exp_dir
                / (
                    f"added_Flat_{exp_name}_"
                    f"{version}.index"
                )
            )

        else:
            n_ivf = max(
                1,
                min(
                    int(
                        16
                        * np.sqrt(n_vectors)
                    ),
                    n_vectors // 39,
                ),
            )

            index = faiss.index_factory(
                expected_dim,
                f"IVF{n_ivf},Flat",
            )

            index.train(
                big_npy.astype(
                    np.float32,
                    copy=False,
                )
            )
            index.add(
                big_npy.astype(
                    np.float32,
                    copy=False,
                )
            )

            index_path = (
                exp_dir
                / (
                    f"added_IVF{n_ivf}_"
                    f"Flat_{exp_name}_"
                    f"{version}.index"
                )
            )

        index_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        faiss.write_index(
            index,
            str(index_path),
        )

        logger.info(
            "Índice FAISS salvo em %s",
            index_path,
        )
        return str(index_path)

    except Exception as exc:
        logger.exception(
            "Falha ao treinar índice FAISS: %s",
            exc,
        )
        return None

        import math
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


def commons_mask(
    lengths: torch.Tensor,
    max_len: Optional[int] = None,
) -> torch.Tensor:
    if max_len is None:
        max_len = int(torch.max(lengths).item())

    x = torch.arange(
        max_len,
        dtype=lengths.dtype,
        device=lengths.device,
    )

    return x.unsqueeze(0) < lengths.unsqueeze(1)


def commons_slice_segments(
    x: torch.Tensor,
    ids_str: torch.Tensor,
    segment_size: int,
) -> torch.Tensor:
    batch_size, channels, length = x.size()

    if length < segment_size:
        x = F.pad(x, (0, segment_size - length))
        length = segment_size

    result = torch.zeros(
        batch_size,
        channels,
        segment_size,
        dtype=x.dtype,
        device=x.device,
    )

    for index in range(batch_size):
        idx = int(ids_str[index].item())
        idx = max(
            0,
            min(idx, length - segment_size),
        )
        result[index] = (
            x[index, :, idx:idx + segment_size]
        )

    return result


def commons_rand_slice(
    x: torch.Tensor,
    x_lengths: Optional[torch.Tensor] = None,
    segment_size: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_size, channels, length = x.size()

    if length < segment_size:
        x = F.pad(
            x,
            (0, segment_size - length),
        )
        length = segment_size

    if x_lengths is None:
        x_lengths = torch.full(
            (batch_size,),
            length,
            dtype=torch.long,
            device=x.device,
        )
    elif not torch.is_tensor(x_lengths):
        x_lengths = torch.full(
            (batch_size,),
            int(x_lengths),
            dtype=torch.long,
            device=x.device,
        )
    else:
        x_lengths = (
            x_lengths
            .to(device=x.device)
        )

    safe_lengths = torch.clamp(
        x_lengths,
        min=segment_size,
        max=length,
    )

    max_starts = torch.clamp(
        safe_lengths - segment_size,
        min=0,
    )

    ids_str = torch.floor(
        torch.rand(
            batch_size,
            device=x.device,
        )
        * (max_starts.float() + 1)
    ).to(torch.long)

    ids_str = torch.clamp(
        ids_str,
        min=0,
        max=length - segment_size,
    )

    return commons_slice_segments(
        x,
        ids_str,
        segment_size,
    ), ids_str

    class LayerNorm(nn.Module):
    def __init__(
        self,
        channels: int,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(
            torch.ones(channels)
        )
        self.beta = nn.Parameter(
            torch.zeros(channels)
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x = x.transpose(1, -1)

        x = F.layer_norm(
            x,
            (self.channels,),
            self.gamma,
            self.beta,
            self.eps,
        )

        return x.transpose(1, -1)

        class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: int,
        n_heads: int,
        p_dropout: float = 0.0,
        window_size: Optional[int] = None,
        heads_share: bool = True,
        proximal_bias: bool = False,
        proximal_init: bool = False,
    ):
        super().__init__()

        if channels % n_heads != 0:
            raise ValueError(
                "channels deve ser divisível por n_heads"
            )

        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.p_dropout = p_dropout
        self.window_size = window_size
        self.heads_share = heads_share
        self.proximal_bias = proximal_bias
        self.proximal_init = proximal_init
        self.k_channels = channels // n_heads

        self.conv_q = nn.Conv1d(
            channels,
            channels,
            1,
        )
        self.conv_k = nn.Conv1d(
            channels,
            channels,
            1,
        )
        self.conv_v = nn.Conv1d(
            channels,
            channels,
            1,
        )
        self.conv_o = nn.Conv1d(
            channels,
            out_channels,
            1,
        )

        self.drop = nn.Dropout(p_dropout)

        if window_size is not None:
            n_heads_rel = (
                1
                if heads_share
                else n_heads
            )
            rel_stddev = (
                self.k_channels ** -0.5
            )

            self.emb_rel_k = nn.Parameter(
                torch.randn(
                    n_heads_rel,
                    window_size * 2 + 1,
                    self.k_channels,
                ) * rel_stddev
            )

            self.emb_rel_v = nn.Parameter(
                torch.randn(
                    n_heads_rel,
                    window_size * 2 + 1,
                    self.k_channels,
                ) * rel_stddev
            )

        nn.init.xavier_uniform_(
            self.conv_q.weight
        )
        nn.init.xavier_uniform_(
            self.conv_k.weight
        )
        nn.init.xavier_uniform_(
            self.conv_v.weight
        )

        if proximal_init:
            with torch.no_grad():
                self.conv_k.weight.copy_(
                    self.conv_q.weight
                )
                if self.conv_k.bias is not None:
                    self.conv_k.bias.copy_(
                        self.conv_q.bias
                    )

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)

        x, _ = self.attention(
            q,
            k,
            v,
            mask=attn_mask,
        )

        return self.conv_o(x)

    def attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, dim, t_s = key.size()
        t_t = query.size(2)

        query = (
            query
            .view(
                batch_size,
                self.n_heads,
                self.k_channels,
                t_t,
            )
            .transpose(2, 3)
        )

        key = (
            key
            .view(
                batch_size,
                self.n_heads,
                self.k_channels,
                t_s,
            )
            .transpose(2, 3)
        )

        value = (
            value
            .view(
                batch_size,
                self.n_heads,
                self.k_channels,
                t_s,
            )
            .transpose(2, 3)
        )

        scale = math.sqrt(
            self.k_channels
        )

        scores = torch.matmul(
            query / scale,
            key.transpose(-2, -1),
        )

        if self.window_size is not None:
            key_relative_embeddings = (
                self._get_relative_embeddings(
                    self.emb_rel_k,
                    t_s,
                )
            )

            rel_logits = (
                self._matmul_with_relative_keys(
                    query / scale,
                    key_relative_embeddings,
                )
            )

            scores_local = (
                self._relative_position_to_absolute_position(
                    rel_logits
                )
            )
            scores = scores + scores_local

        if self.proximal_bias:
            scores = (
                scores
                + self._attention_bias_proximal(
                    t_s
                ).to(
                    device=scores.device,
                    dtype=scores.dtype,
                )
            )

        if mask is not None:
            scores = scores.masked_fill(
                mask == 0,
                -1e4,
            )

        p_attn = F.softmax(
            scores,
            dim=-1,
        )
        p_attn = self.drop(p_attn)

        output = torch.matmul(
            p_attn,
            value,
        )

        if self.window_size is not None:
            relative_weights = (
                self._absolute_position_to_relative_position(
                    p_attn
                )
            )
            value_relative_embeddings = (
                self._get_relative_embeddings(
                    self.emb_rel_v,
                    t_s,
                )
            )

            output = (
                output
                + self._matmul_with_relative_values(
                    relative_weights,
                    value_relative_embeddings,
                )
            )

        output = (
            output
            .transpose(2, 3)
            .contiguous()
            .view(
                batch_size,
                dim,
                t_t,
            )
        )

        return output, p_attn

    def _matmul_with_relative_values(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        return torch.matmul(
            x,
            y.unsqueeze(0),
        )

    def _matmul_with_relative_keys(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        return torch.matmul(
            x,
            y.unsqueeze(0)
            .transpose(-2, -1),
        )

    def _get_relative_embeddings(
        self,
        relative_embeddings: torch.Tensor,
        length: int,
    ) -> torch.Tensor:
        pad_length = max(
            length
            - (self.window_size + 1),
            0,
        )

        slice_start_position = max(
            (self.window_size + 1)
            - length,
            0,
        )

        slice_end_position = (
            slice_start_position
            + 2 * length
            - 1
        )

        if pad_length > 0:
            padded_relative_embeddings = F.pad(
                relative_embeddings,
                [
                    0,
                    0,
                    pad_length,
                    pad_length,
                    0,
                    0,
                ],
            )
        else:
            padded_relative_embeddings = (
                relative_embeddings
            )

        return padded_relative_embeddings[
            :,
            slice_start_position:
            slice_end_position,
        ]

    def _relative_position_to_absolute_position(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        batch, heads, length, _ = x.size()

        x = F.pad(
            x,
            [0, 1, 0, 0, 0, 0, 0, 0],
        )

        x_flat = x.view(
            [
                batch,
                heads,
                length * 2 * length,
            ]
        )

        x_flat = F.pad(
            x_flat,
            [
                0,
                int(length) - 1,
                0,
                0,
                0,
                0,
            ],
        )

        x_final = x_flat.view(
            [
                batch,
                heads,
                length + 1,
                2 * length - 1,
            ]
        )[:, :, :length, length - 1:]

        return x_final

    def _absolute_position_to_relative_position(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        batch, heads, length, _ = x.size()

        x = F.pad(
            x,
            [
                0,
                int(length) - 1,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
        )

        x_flat = x.view(
            [
                batch,
                heads,
                int(length ** 2)
                + int(length * (length - 1)),
            ]
        )

        x_flat = F.pad(
            x_flat,
            [
                length,
                0,
                0,
                0,
                0,
                0,
            ],
        )

        x_final = x_flat.view(
            [
                batch,
                heads,
                length,
                2 * length,
            ]
        )[:, :, :, 1:]

        return x_final

    def _attention_bias_proximal(
        self,
        length: int,
    ) -> torch.Tensor:
        r = torch.arange(
            length,
            dtype=torch.float32,
        )

        diff = (
            torch.unsqueeze(r, 0)
            - torch.unsqueeze(r, 1)
        )

        return torch.unsqueeze(
            torch.unsqueeze(
                -torch.log1p(
                    torch.abs(diff)
                ),
                0,
            ),
            0,
        )

        class FFN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        filter_channels: int,
        kernel_size: int,
        p_dropout: float = 0.0,
        activation: Optional[str] = None,
        causal: bool = False,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.filter_channels = filter_channels
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.causal = causal
        self.is_activation = (
            activation == "gelu"
        )

        self.conv_1 = nn.Conv1d(
            in_channels,
            filter_channels,
            kernel_size,
        )
        self.conv_2 = nn.Conv1d(
            filter_channels,
            out_channels,
            kernel_size,
        )
        self.drop = nn.Dropout(p_dropout)

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.conv_1(
            self._padding(
                x,
                x_mask,
            )
        )

        if self.is_activation:
            x = (
                x
                * torch.sigmoid(1.702 * x)
            )
        else:
            x = torch.relu(x)

        x = self.drop(x)

        x = self.conv_2(
            self._padding(
                x,
                x_mask,
            )
        )

        return x * x_mask

    def _padding(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.kernel_size == 1:
            return x * x_mask

        if self.causal:
            pad_l = self.kernel_size - 1
            return F.pad(
                x * x_mask,
                [
                    pad_l,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            )

        pad_l = (
            self.kernel_size - 1
        ) // 2
        pad_r = self.kernel_size // 2

        return F.pad(
            x * x_mask,
            [
                pad_l,
                pad_r,
                0,
                0,
                0,
                0,
            ],
        )

        class Encoder(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int = 1,
        p_dropout: float = 0.0,
        window_size: int = 10,
        **kwargs,
    ):
        super().__init__()

        self.hidden_channels = hidden_channels
        self.n_layers = int(n_layers)
        self.drop = nn.Dropout(p_dropout)

        self.attn_layers = nn.ModuleList()
        self.norm_layers_1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()

        for _ in range(self.n_layers):
            self.attn_layers.append(
                MultiHeadAttention(
                    hidden_channels,
                    hidden_channels,
                    n_heads,
                    p_dropout=p_dropout,
                    window_size=window_size,
                )
            )

            self.norm_layers_1.append(
                LayerNorm(hidden_channels)
            )

            self.ffn_layers.append(
                FFN(
                    hidden_channels,
                    hidden_channels,
                    filter_channels,
                    kernel_size,
                    p_dropout=p_dropout,
                )
            )

            self.norm_layers_2.append(
                LayerNorm(hidden_channels)
            )

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = (
            x_mask.unsqueeze(2)
            * x_mask.unsqueeze(-1)
        )

        x = x * x_mask

        for attn, norm1, ffn, norm2 in zip(
            self.attn_layers,
            self.norm_layers_1,
            self.ffn_layers,
            self.norm_layers_2,
        ):
            y = attn(
                x,
                x,
                attn_mask,
            )
            y = self.drop(y)
            x = norm1(x + y)

            y = ffn(
                x,
                x_mask,
            )
            y = self.drop(y)
            x = norm2(x + y)

        return x * x_mask

        class TextEncoder768(nn.Module):
    def __init__(
        self,
        out_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        f0: bool = True,
    ):
        super().__init__()

        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.emb_phone = nn.Linear(
            768,
            hidden_channels,
        )
        self.lrelu = nn.LeakyReLU(
            0.1,
            inplace=True,
        )

        if f0:
            self.emb_pitch = nn.Embedding(
                256,
                hidden_channels,
            )

        self.encoder = Encoder(
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            float(p_dropout),
        )

        self.proj = nn.Conv1d(
            hidden_channels,
            out_channels * 2,
            1,
        )

    def forward(
        self,
        phone: torch.Tensor,
        pitch: Optional[torch.Tensor],
        lengths: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if pitch is None:
            x = self.emb_phone(phone)
        else:
            if not hasattr(self, "emb_pitch"):
                raise RuntimeError(
                    "emb_pitch ausente no encoder."
                )
            x = (
                self.emb_phone(phone)
                + self.emb_pitch(pitch)
            )

        x = (
            x
            * math.sqrt(
                self.hidden_channels
            )
        )
        x = self.lrelu(x)
        x = x.transpose(1, -1)

        x_mask = torch.unsqueeze(
            commons_mask(
                lengths,
                x.size(2),
            ),
            1,
        ).to(x.dtype)

        x = self.encoder(
            x * x_mask,
            x_mask,
        )

        stats = (
            self.proj(x)
            * x_mask
        )

        m, logs = torch.split(
            stats,
            self.out_channels,
            dim=1,
        )

        return m, logs, x_mask

        class WN(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        gin_channels: int = 0,
        p_dropout: float = 0,
    ):
        super().__init__()

        if kernel_size % 2 == 0:
            raise ValueError(
                "kernel_size precisa ser ímpar."
            )

        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.n_layers = n_layers
        self.gin_channels = gin_channels
        self.p_dropout = float(p_dropout)

        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.drop = nn.Dropout(
            float(p_dropout)
        )

        if gin_channels != 0:
            cond_layer = nn.Conv1d(
                gin_channels,
                2
                * hidden_channels
                * n_layers,
                1,
            )

            self.cond_layer = (
                nn.utils.weight_norm(
                    cond_layer,
                    name="weight",
                )
            )

        for i in range(n_layers):
            dilation = (
                dilation_rate ** i
            )
            padding = int(
                (
                    kernel_size
                    * dilation
                    - dilation
                ) / 2
            )

            in_layer = nn.Conv1d(
                hidden_channels,
                2 * hidden_channels,
                kernel_size,
                dilation=dilation,
                padding=padding,
            )

            in_layer = (
                nn.utils.weight_norm(
                    in_layer,
                    name="weight",
                )
            )

            self.in_layers.append(
                in_layer
            )

            res_skip_channels = (
                2 * hidden_channels
                if i < n_layers - 1
                else hidden_channels
            )

            res_skip_layer = nn.Conv1d(
                hidden_channels,
                res_skip_channels,
                1,
            )

            res_skip_layer = (
                nn.utils.weight_norm(
                    res_skip_layer,
                    name="weight",
                )
            )

            self.res_skip_layers.append(
                res_skip_layer
            )

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        output = torch.zeros_like(x)

        if g is not None:
            g = self.cond_layer(g)

        for i, (
            in_layer,
            res_skip_layer,
        ) in enumerate(
            zip(
                self.in_layers,
                self.res_skip_layers,
            )
        ):
            x_in = in_layer(x)

            if g is not None:
                cond_offset = (
                    i
                    * 2
                    * self.hidden_channels
                )

                g_l = g[
                    :,
                    cond_offset:
                    cond_offset
                    + 2
                    * self.hidden_channels,
                    :,
                ]
            else:
                g_l = torch.zeros_like(
                    x_in
                )

            acts = (
                torch.tanh(
                    x_in[
                        :,
                        :self.hidden_channels,
                        :
                    ]
                    + g_l[
                        :,
                        :self.hidden_channels,
                        :
                    ]
                )
                * torch.sigmoid(
                    x_in[
                        :,
                        self.hidden_channels:
                        ,
                    ]
                    + g_l[
                        :,
                        self.hidden_channels:
                        ,
                    ]
                )
            )

            acts = self.drop(acts)
            res_skip_acts = (
                res_skip_layer(acts)
            )

            if i < self.n_layers - 1:
                res_acts = res_skip_acts[
                    :,
                    :self.hidden_channels,
                    :,
                ]

                x = (
                    x + res_acts
                ) * x_mask

                output = (
                    output
                    + res_skip_acts[
                        :,
                        self.hidden_channels:
                        ,
                    ]
                )
            else:
                output = (
                    output
                    + res_skip_acts
                )

        return output * x_mask

    def remove_weight_norm(self):
        if self.gin_channels != 0:
            nn.utils.remove_weight_norm(
                self.cond_layer
            )

        for layer in self.in_layers:
            nn.utils.remove_weight_norm(
                layer
            )

        for layer in self.res_skip_layers:
            nn.utils.remove_weight_norm(
                layer
            )

            class ResidualCouplingLayer(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        p_dropout: float = 0,
        gin_channels: int = 0,
        mean_only: bool = False,
    ):
        if channels % 2 != 0:
            raise ValueError(
                "channels precisa ser par."
            )

        super().__init__()

        self.channels = channels
        self.hidden_channels = hidden_channels
        self.half_channels = (
            channels // 2
        )
        self.mean_only = mean_only

        self.pre = nn.Conv1d(
            self.half_channels,
            hidden_channels,
            1,
        )

        self.enc = WN(
            hidden_channels,
            kernel_size,
            dilation_rate,
            n_layers,
            p_dropout=float(p_dropout),
            gin_channels=gin_channels,
        )

        self.post = nn.Conv1d(
            hidden_channels,
            self.half_channels
            * (2 - mean_only),
            1,
        )

        nn.init.zeros_(
            self.post.weight
        )
        nn.init.zeros_(
            self.post.bias
        )

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: Optional[torch.Tensor] = None,
        reverse: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        x0, x1 = torch.split(
            x,
            [
                self.half_channels,
                self.half_channels,
            ],
            dim=1,
        )

        h = (
            self.pre(x0)
            * x_mask
        )
        h = self.enc(
            h,
            x_mask,
            g=g,
        )

        stats = (
            self.post(h)
            * x_mask
        )

        if not self.mean_only:
            m, logs = torch.split(
                stats,
                [
                    self.half_channels,
                    self.half_channels,
                ],
                dim=1,
            )
        else:
            m = stats
            logs = torch.zeros_like(m)

        if not reverse:
            x1 = (
                m
                + x1
                * torch.exp(logs)
                * x_mask
            )

            x = torch.cat(
                [x0, x1],
                dim=1,
            )

            logdet = torch.sum(
                logs,
                dim=[1, 2],
            )

            return x, logdet

        x1 = (
            (x1 - m)
            * torch.exp(-logs)
            * x_mask
        )

        x = torch.cat(
            [x0, x1],
            dim=1,
        )

        logdet = torch.zeros(
            (x.size(0),),
            device=x.device,
            dtype=x.dtype,
        )

        return x, logdet

    def remove_weight_norm(self):
        self.enc.remove_weight_norm()

        class Flip(nn.Module):
    def forward(
        self,
        x: torch.Tensor,
        *args,
        reverse: bool = False,
        **kwargs,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        x = torch.flip(
            x,
            dims=[1],
        )

        logdet = torch.zeros(
            x.size(0),
            device=x.device,
            dtype=x.dtype,
        )

        return x, logdet

        class ResidualCouplingBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        n_flows: int = 4,
        gin_channels: int = 0,
    ):
        super().__init__()

        self.n_flows = n_flows
        self.flows = nn.ModuleList()

        for _ in range(n_flows):
            self.flows.append(
                ResidualCouplingLayer(
                    channels,
                    hidden_channels,
                    kernel_size,
                    dilation_rate,
                    n_layers,
                    gin_channels=gin_channels,
                    mean_only=True,
                )
            )
            self.flows.append(
                Flip()
            )

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: Optional[torch.Tensor] = None,
        reverse: bool = False,
    ) -> torch.Tensor:
        flows = (
            reversed(self.flows)
            if reverse
            else self.flows
        )

        for flow in flows:
            if isinstance(
                flow,
                ResidualCouplingLayer,
            ):
                x, _ = flow(
                    x,
                    x_mask,
                    g=g,
                    reverse=reverse,
                )
            else:
                x, _ = flow(
                    x,
                    reverse=reverse,
                )

        return x

    def remove_weight_norm(self):
        for i in range(
            self.n_flows
        ):
            flow = self.flows[
                i * 2
            ]

            if isinstance(
                flow,
                ResidualCouplingLayer,
            ):
                flow.remove_weight_norm()

                class PosteriorEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        gin_channels: int = 0,
    ):
        super().__init__()

        self.out_channels = out_channels

        self.pre = nn.Conv1d(
            in_channels,
            hidden_channels,
            1,
        )

        self.enc = WN(
            hidden_channels,
            kernel_size,
            dilation_rate,
            n_layers,
            gin_channels=gin_channels,
        )

        self.proj = nn.Conv1d(
            hidden_channels,
            out_channels * 2,
            1,
        )

    def forward(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        g: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        x_mask = torch.unsqueeze(
            commons_mask(
                x_lengths,
                x.size(2),
            ),
            1,
        ).to(x.dtype)

        x = (
            self.pre(x)
            * x_mask
        )
        x = self.enc(
            x,
            x_mask,
            g=g,
        )

        stats = (
            self.proj(x)
            * x_mask
        )

        m, logs = torch.split(
            stats,
            self.out_channels,
            dim=1,
        )

        z = (
            m
            + torch.randn_like(m)
            * torch.exp(logs)
        ) * x_mask

        return z, m, logs, x_mask

    def remove_weight_norm(self):
        self.enc.remove_weight_norm()

        class SourceModuleHnNSF(nn.Module):
    def __init__(
        self,
        sampling_rate: int,
        upsample_scale: int,
        harmonic_num: int = 0,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 0,
    ):
        super().__init__()

        self.sampling_rate = int(
            sampling_rate
        )
        self.upsample_scale = int(
            upsample_scale
        )
        self.harmonic_num = int(
            harmonic_num
        )
        self.sine_amp = float(
            sine_amp
        )
        self.noise_std = float(
            noise_std
        )
        self.voiced_threshold = float(
            voiced_threshold
        )

        self.l_linear = nn.Linear(
            harmonic_num + 1,
            1,
        )
        self.l_tanh = nn.Tanh()

    def _f0_to_uv(
        self,
        f0: torch.Tensor,
    ) -> torch.Tensor:
        return (
            f0
            > self.voiced_threshold
        ).float()

    def forward(
        self,
        f0: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        with torch.no_grad():
            f0_up = F.interpolate(
                f0.unsqueeze(1),
                scale_factor=float(
                    self.upsample_scale
                ),
                mode="nearest",
            ).squeeze(1)

            uv = (
                self._f0_to_uv(
                    f0_up
                ).unsqueeze(-1)
            )

            f0_buf = (
                f0_up
                .unsqueeze(-1)
                .repeat(
                    1,
                    1,
                    self.harmonic_num + 1,
                )
            )

            for idx in range(
                self.harmonic_num + 1
            ):
                f0_buf[
                    :,
                    :,
                    idx
                ] = (
                    f0_up
                    * (idx + 1)
                )

            rad_values = (
                f0_buf
                / float(
                    self.sampling_rate
                )
            ) % 1.0

            rand_ini = torch.rand(
                f0_buf.shape[0],
                f0_buf.shape[2],
                device=f0.device,
            )
            rand_ini[:, 0] = 0

            rad_values[
                :,
                0,
                :
            ] = (
                rad_values[
                    :,
                    0,
                    :
                ]
                + rand_ini
            )

            phase = (
                torch.cumsum(
                    rad_values,
                    dim=1,
                )
                * 2
                * math.pi
            )

            sines = (
                torch.sin(phase)
                * self.sine_amp
            )

            noise_amp = (
                uv
                * self.noise_std
                + (1 - uv)
                * (self.sine_amp / 3)
            )

            noise = (
                noise_amp
                * torch.randn_like(
                    sines
                )
            )

            sine_waves = (
                sines * uv
                + noise
            )

        sine_merge = self.l_tanh(
            self.l_linear(
                sine_waves
            )
        )

        return (
            sine_merge.transpose(
                1,
                2,
            ),
            uv.transpose(
                1,
                2,
            ),
            noise.transpose(
                1,
                2,
            ),
        )

        class ResBlock1(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: Tuple[
            int,
            int,
            int,
        ] = (1, 3, 5),
    ):
        super().__init__()

        self.convs1 = nn.ModuleList([
            nn.utils.weight_norm(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=dilation[0],
                    padding=(
                        kernel_size
                        * dilation[0]
                        - dilation[0]
                    ) // 2,
                )
            ),
            nn.utils.weight_norm(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=dilation[1],
                    padding=(
                        kernel_size
                        * dilation[1]
                        - dilation[1]
                    ) // 2,
                )
            ),
            nn.utils.weight_norm(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=dilation[2],
                    padding=(
                        kernel_size
                        * dilation[2]
                        - dilation[2]
                    ) // 2,
                )
            ),
        ])

        self.convs2 = nn.ModuleList([
            nn.utils.weight_norm(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=1,
                    padding=(
                        kernel_size - 1
                    ) // 2,
                )
            )
            for _ in range(3)
        ])

    def forward(
        self,
        x: torch.Tensor,
        x_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for c1, c2 in zip(
            self.convs1,
            self.convs2,
        ):
            xt = F.leaky_relu(
                x,
                0.1,
            )

            if x_mask is not None:
                xt = xt * x_mask

            xt = c1(xt)
            xt = F.leaky_relu(
                xt,
                0.1,
            )

            if x_mask is not None:
                xt = xt * x_mask

            xt = c2(xt)
            x = xt + x

        if x_mask is not None:
            x = x * x_mask

        return x

    def remove_weight_norm(self):
        for layer in (
            *self.convs1,
            *self.convs2,
        ):
            nn.utils.remove_weight_norm(
                layer
            )

            class GeneratorNSF(nn.Module):
    def __init__(
        self,
        initial_channel: int,
        resblock: str,
        resblock_kernel_sizes: List[int],
        resblock_dilation_sizes: List[List[int]],
        upsample_rates: List[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: List[int],
        gin_channels: int,
        sr: int,
        is_half: bool = False,
    ):
        super().__init__()

        self.num_kernels = len(
            resblock_kernel_sizes
        )
        self.num_upsamples = len(
            upsample_rates
        )

        self.conv_pre = nn.Conv1d(
            initial_channel,
            upsample_initial_channel,
            7,
            1,
            padding=3,
        )

        self.ups = nn.ModuleList()

        for i, (u, k) in enumerate(
            zip(
                upsample_rates,
                upsample_kernel_sizes,
            )
        ):
            in_channels = (
                upsample_initial_channel
                // (2 ** i)
            )
            out_channels = (
                upsample_initial_channel
                // (2 ** (i + 1))
            )

            if in_channels <= 0 or out_channels <= 0:
                raise ValueError(
                    "upsample_channels inválido."
                )

            padding = (
                k - u
            ) // 2
            if padding < 0:
                padding = 0

            self.ups.append(
                nn.utils.weight_norm(
                    nn.ConvTranspose1d(
                        in_channels,
                        out_channels,
                        k,
                        u,
                        padding=padding,
                    )
                )
            )

        self.resblocks = nn.ModuleList()

        for i in range(
            len(self.ups)
        ):
            ch = (
                upsample_initial_channel
                // (2 ** (i + 1))
            )

            for k, d in zip(
                resblock_kernel_sizes,
                resblock_dilation_sizes,
            ):
                self.resblocks.append(
                    ResBlock1(
                        ch,
                        k,
                        tuple(d),
                    )
                )

        self.conv_post = nn.Conv1d(
            ch,
            1,
            7,
            1,
            padding=3,
            bias=False,
        )

        if gin_channels != 0:
            self.cond = nn.Conv1d(
                gin_channels,
                upsample_initial_channel,
                1,
            )

        total_upsample = 1
        for u in upsample_rates:
            total_upsample *= u

        self.m_source = (
            SourceModuleHnNSF(
                sampling_rate=sr,
                upsample_scale=(
                    total_upsample
                ),
            )
        )

        self.noise_convs = (
            nn.ModuleList()
        )

        for i, u in enumerate(
            upsample_rates
        ):
            ch = (
                upsample_initial_channel
                // (2 ** (i + 1))
            )

            remaining = (
                upsample_rates[
                    i + 1:
                ]
            )

            stride = (
                int(np.prod(remaining))
                if remaining
                else 1
            )

            if stride > 1:
                noise_conv = nn.Conv1d(
                    1,
                    ch,
                    kernel_size=stride * 2,
                    stride=stride,
                    padding=stride // 2,
                )
            else:
                noise_conv = nn.Conv1d(
                    1,
                    ch,
                    kernel_size=1,
                )

            self.noise_convs.append(
                noise_conv
            )

    def forward(
        self,
        x: torch.Tensor,
        f0: Optional[torch.Tensor] = None,
        g: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.conv_pre(x)

        if (
            g is not None
            and hasattr(self, "cond")
        ):
            x = (
                x
                + self.cond(g)
            )

        har_source = None

        if f0 is not None:
            f0_in = (
                f0.squeeze(1)
                if f0.dim() == 3
                else f0
            )

            har_source, _, _ = (
                self.m_source(
                    f0_in
                )
            )

        for i in range(
            self.num_upsamples
        ):
            x = F.leaky_relu(
                x,
                0.1,
            )
            x = self.ups[i](x)

            if har_source is not None:
                x_noise = (
                    self.noise_convs[i](
                        har_source
                    )
                )

                if (
                    x_noise.size(-1)
                    != x.size(-1)
                ):
                    min_len = min(
                        x_noise.size(-1),
                        x.size(-1),
                    )

                    x = x[
                        ...,
                        :min_len
                    ]
                    x_noise = x_noise[
                        ...,
                        :min_len
                    ]

                x = x + x_noise

            xs = None

            for j in range(
                self.num_kernels
            ):
                block = self.resblocks[
                    i
                    * self.num_kernels
                    + j
                ]

                y = block(x)

                xs = (
                    y
                    if xs is None
                    else xs + y
                )

            x = (
                xs
                / self.num_kernels
            )

        x = F.leaky_relu(x)
        x = self.conv_post(x)

        return torch.tanh(x)

    def remove_weight_norm(self):
        for layer in self.ups:
            nn.utils.remove_weight_norm(
                layer
            )

        for layer in self.resblocks:
            layer.remove_weight_norm()

            class SynthesizerTrnMs768NSFsid(nn.Module):
    def __init__(
        self,
        spec_channels: int,
        segment_size: int,
        inter_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        resblock: str,
        resblock_kernel_sizes: List[int],
        resblock_dilation_sizes: List[List[int]],
        upsample_rates: List[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: List[int],
        spk_embed_dim: int,
        gin_channels: int,
        sr: int,
        is_half: bool = False,
        phone_channels: int = 768,
        **kwargs,
    ):
        super().__init__()

        self.segment_size = segment_size

        self.emb_g = nn.Embedding(
            spk_embed_dim,
            gin_channels,
        )

        self.enc_p = TextEncoder768(
            inter_channels,
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            float(p_dropout),
        )

        self.enc_q = PosteriorEncoder(
            spec_channels,
            inter_channels,
            hidden_channels,
            5,
            1,
            16,
            gin_channels=gin_channels,
        )

        self.dec = GeneratorNSF(
            inter_channels,
            resblock,
            resblock_kernel_sizes,
            resblock_dilation_sizes,
            upsample_rates,
            upsample_initial_channel,
            upsample_kernel_sizes,
            gin_channels=gin_channels,
            sr=sr,
            is_half=is_half,
        )

        self.flow = ResidualCouplingBlock(
            inter_channels,
            hidden_channels,
            5,
            1,
            3,
            gin_channels=gin_channels,
        )

    def forward(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        spec: torch.Tensor,
        spec_lengths: torch.Tensor,
        sid: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Tuple,
    ]:
        g = (
            self.emb_g(sid)
            .unsqueeze(-1)
        )

        m_p, logs_p, phone_mask = (
            self.enc_p(
                phone,
                pitch,
                phone_lengths,
            )
        )

        z, m_q, logs_q, spec_mask = (
            self.enc_q(
                spec,
                spec_lengths,
                g=g,
            )
        )

        z_p = self.flow(
            z,
            spec_mask,
            g=g,
        )

        z_slice, ids_slice = (
            commons_rand_slice(
                z,
                spec_lengths,
                self.segment_size,
            )
        )

        pitchf_slice = (
            commons_slice_segments(
                pitchf.unsqueeze(1),
                ids_slice,
                self.segment_size,
            )
        )

        o = self.dec(
            z_slice,
            f0=pitchf_slice,
            g=g,
        )

        return (
            o,
            ids_slice,
            phone_mask,
            spec_mask,
            (
                z,
                z_p,
                m_p,
                logs_p,
                m_q,
                logs_q,
            ),
        )

    def remove_weight_norm(self):
        self.enc_p.encoder.remove_weight_norm()
        self.enc_q.remove_weight_norm()
        self.dec.remove_weight_norm()
        self.flow.remove_weight_norm()

        class DiscriminatorS(nn.Module):
    def __init__(
        self,
        use_spectral_norm: bool = False,
    ):
        super().__init__()

        norm = (
            nn.utils.spectral_norm
            if use_spectral_norm
            else nn.utils.weight_norm
        )

        self.convs = nn.ModuleList([
            norm(nn.Conv1d(
                1,
                16,
                15,
                1,
                padding=7,
            )),
            norm(nn.Conv1d(
                16,
                64,
                41,
                4,
                groups=4,
                padding=20,
            )),
            norm(nn.Conv1d(
                64,
                256,
                41,
                4,
                groups=16,
                padding=20,
            )),
            norm(nn.Conv1d(
                256,
                1024,
                41,
                4,
                groups=64,
                padding=20,
            )),
            norm(nn.Conv1d(
                1024,
                1024,
                41,
                4,
                groups=256,
                padding=20,
            )),
            norm(nn.Conv1d(
                1024,
                1024,
                5,
                1,
                padding=2,
            )),
        ])

        self.conv_post = norm(
            nn.Conv1d(
                1024,
                1,
                3,
                1,
                padding=1,
            )
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        List[torch.Tensor],
    ]:
        feature_maps = []

        for layer in self.convs:
            x = layer(x)
            x = F.leaky_relu(
                x,
                0.1,
            )
            feature_maps.append(x)

        x = self.conv_post(x)
        feature_maps.append(x)

        x = torch.flatten(
            x,
            1,
            -1,
        )

        return x, feature_maps

        class DiscriminatorP(nn.Module):
    def __init__(
        self,
        period: int,
        use_spectral_norm: bool = False,
    ):
        super().__init__()

        if period <= 0:
            raise ValueError(
                "period precisa ser positivo."
            )

        self.period = period

        norm = (
            nn.utils.spectral_norm
            if use_spectral_norm
            else nn.utils.weight_norm
        )

        self.convs = nn.ModuleList([
            norm(nn.Conv2d(
                1,
                32,
                (5, 1),
                (3, 1),
                padding=(2, 0),
            )),
            norm(nn.Conv2d(
                32,
                128,
                (5, 1),
                (3, 1),
                padding=(2, 0),
            )),
            norm(nn.Conv2d(
                128,
                512,
                (5, 1),
                (3, 1),
                padding=(2, 0),
            )),
            norm(nn.Conv2d(
                512,
                1024,
                (5, 1),
                (3, 1),
                padding=(2, 0),
            )),
            norm(nn.Conv2d(
                1024,
                1024,
                (5, 1),
                1,
                padding=(2, 0),
            )),
        ])

        self.conv_post = norm(
            nn.Conv2d(
                1024,
                1,
                (3, 1),
                1,
                padding=(1, 0),
            )
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        List[torch.Tensor],
    ]:
        feature_maps = []

        batch_size, channels, time = (
            x.shape
        )

        if time % self.period != 0:
            n_pad = (
                self.period
                - time % self.period
            )
            x = F.pad(
                x,
                (0, n_pad),
                "reflect",
            )
            time += n_pad

        x = x.view(
            batch_size,
            channels,
            time // self.period,
            self.period,
        )

        for layer in self.convs:
            x = layer(x)
            x = F.leaky_relu(
                x,
                0.1,
            )
            feature_maps.append(x)

        x = self.conv_post(x)
        feature_maps.append(x)

        x = torch.flatten(
            x,
            1,
            -1,
        )

        return x, feature_maps

        class MultiPeriodDiscriminator(nn.Module):
    def __init__(
        self,
        use_spectral_norm: bool = False,
    ):
        super().__init__()

        periods = [
            2,
            3,
            5,
            7,
            11,
            17,
            23,
            37,
        ]

        self.discriminators = (
            nn.ModuleList(
                [
                    DiscriminatorS(
                        use_spectral_norm
                    )
                ]
                + [
                    DiscriminatorP(
                        period,
                        use_spectral_norm,
                    )
                    for period in periods
                ]
            )
        )

    def forward(
        self,
        y: torch.Tensor,
        y_hat: torch.Tensor,
    ) -> Tuple[
        List[torch.Tensor],
        List[torch.Tensor],
        List[List[torch.Tensor]],
        List[List[torch.Tensor]],
    ]:
        y_d_rs = []
        y_d_gs = []
        fmap_rs = []
        fmap_gs = []

        for discriminator in (
            self.discriminators
        ):
            y_d_r, fmap_r = (
                discriminator(y)
            )
            y_d_g, fmap_g = (
                discriminator(y_hat)
            )

            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)

        return (
            y_d_rs,
            y_d_gs,
            fmap_rs,
            fmap_gs,
        )

        def feature_loss(
    fmap_r: List[
        List[torch.Tensor]
    ],
    fmap_g: List[
        List[torch.Tensor]
    ],
) -> torch.Tensor:
    if not fmap_r or not fmap_g:
        return torch.tensor(
            0.0,
            device=(
                torch.device(
                    "cuda"
                    if torch.cuda.is_available()
                    else "cpu"
                )
            ),
        )

    loss = torch.tensor(
        0.0,
        device=fmap_r[0][0].device,
    )

    for dr, dg in zip(
        fmap_r,
        fmap_g,
    ):
        for rl, gl in zip(
            dr,
            dg,
        ):
            loss = (
                loss
                + torch.mean(
                    torch.abs(
                        rl.float().detach()
                        - gl.float()
                    )
                )
            )

    return loss * 2


def discriminator_loss(
    disc_real_outputs: List[
        torch.Tensor
    ],
    disc_generated_outputs: List[
        torch.Tensor
    ],
) -> torch.Tensor:
    if not disc_real_outputs:
        return torch.tensor(
            0.0,
        )

    loss = torch.tensor(
        0.0,
        device=(
            disc_real_outputs[0].device
        ),
    )

    for dr, dg in zip(
        disc_real_outputs,
        disc_generated_outputs,
    ):
        dr = dr.float()
        dg = dg.float()

        loss = (
            loss
            + torch.mean(
                (1 - dr) ** 2
            )
            + torch.mean(
                dg ** 2
            )
        )

    return loss


def generator_loss(
    disc_outputs: List[
        torch.Tensor
    ],
) -> torch.Tensor:
    if not disc_outputs:
        return torch.tensor(
            0.0,
        )

    loss = torch.tensor(
        0.0,
        device=disc_outputs[0].device,
    )

    for dg in disc_outputs:
        dg = dg.float()
        loss = (
            loss
            + torch.mean(
                (1 - dg) ** 2
            )
        )

    return loss


def kl_loss(
    z_p: torch.Tensor,
    logs_q: torch.Tensor,
    m_p: torch.Tensor,
    logs_p: torch.Tensor,
    z_mask: torch.Tensor,
) -> torch.Tensor:
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    z_mask = z_mask.float()

    kl = (
        logs_p
        - logs_q
        - 0.5
        + 0.5
        * ((z_p - m_p) ** 2)
        * torch.exp(
            -2.0 * logs_p
        )
    )

    denominator = torch.clamp(
        torch.sum(z_mask),
        min=1e-8,
    )

    return (
        torch.sum(
            kl * z_mask
        )
        / denominator
    )

    import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def spectrogram_torch(
    y: torch.Tensor,
    n_fft: int,
    sampling_rate: int,
    hop_size: int,
    win_size: int,
    center: bool = False,
) -> torch.Tensor:
    if y.dim() == 1:
        y = y.unsqueeze(0)

    y = y.squeeze(0)

    pad = max(
        0,
        (n_fft - hop_size) // 2,
    )

    y = F.pad(
        y.unsqueeze(0),
        (pad, pad),
        mode="reflect",
    ).squeeze(0)

    window = torch.hann_window(
        win_size,
        device=y.device,
        dtype=y.dtype,
    )

    spec = torch.stft(
        y,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=window,
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )

    return torch.sqrt(
        spec.real.square()
        + spec.imag.square()
        + 1e-7
    )


def spec_to_mel_torch(
    spec: torch.Tensor,
    n_fft: int,
    num_mels: int,
    sampling_rate: int,
    fmin: int,
    fmax: int,
) -> torch.Tensor:
    try:
        from librosa.filters import mel

        mel_filter = mel(
            sr=sampling_rate,
            n_fft=n_fft,
            n_mels=num_mels,
            fmin=fmin,
            fmax=fmax,
        )

        mel_basis = torch.from_numpy(
            mel_filter
        ).to(
            dtype=spec.dtype,
            device=spec.device,
        )

    except Exception:
        mel_basis = torch.randn(
            num_mels,
            n_fft // 2 + 1,
            dtype=spec.dtype,
            device=spec.device,
        ) * 0.01

    return torch.matmul(
        mel_basis,
        spec,
    ).clamp_min(1e-5).log()


def mel_spectrogram_torch(
    y: torch.Tensor,
    n_fft: int,
    num_mels: int,
    sampling_rate: int,
    hop_size: int,
    win_size: int,
    fmin: int,
    fmax: int,
    center: bool = False,
) -> torch.Tensor:
    spec = spectrogram_torch(
        y,
        n_fft,
        sampling_rate,
        hop_size,
        win_size,
        center,
    )

    return spec_to_mel_torch(
        spec,
        n_fft,
        num_mels,
        sampling_rate,
        fmin,
        fmax,
    )

    def load_wav_to_torch(
    full_path: str,
) -> Tuple[torch.Tensor, int]:
    sampling_rate, data = wavfile.read(
        full_path
    )

    data = np.asarray(
        data,
        dtype=np.float32,
    )

    if np.abs(data).max(initial=0.0) > 2.5:
        data /= 32768.0

    data = np.nan_to_num(
        data,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return (
        torch.from_numpy(data).float(),
        int(sampling_rate),
    )

    class TextAudioLoaderMultiNSFsid(Dataset):
    def __init__(
        self,
        audiopaths_and_text: str,
        hparams,
    ):
        super().__init__()

        self.audiopaths_and_text = []
        file_list = Path(
            audiopaths_and_text
        )

        if not file_list.is_file():
            raise RuntimeError(
                f"Filelist não encontrado: {file_list}"
            )

        with file_list.open(
            "r",
            encoding="utf-8",
        ) as file:
            for line in file:
                parts = line.strip().split("|")

                if len(parts) >= 5:
                    wav_path = parts[0]
                    phone_path = parts[1]
                    pitch_path = parts[2]
                    pitchf_path = parts[3]

                    if all([
                        Path(wav_path).is_file(),
                        Path(phone_path).is_file(),
                        Path(pitch_path).is_file(),
                        Path(pitchf_path).is_file(),
                    ]):
                        self.audiopaths_and_text.append(
                            parts
                        )

        self.sampling_rate = int(
            hparams.data.sampling_rate
        )
        self.filter_length = int(
            hparams.data.filter_length
        )
        self.hop_length = int(
            hparams.data.hop_length
        )
        self.win_length = int(
            hparams.data.win_length
        )

        self.lengths = [
            max(
                1,
                os.path.getsize(parts[0])
                // (
                    3
                    * self.hop_length
                ),
            )
            for parts in self.audiopaths_and_text
        ]

    def get_audio_text_pair(
        self,
        audiopath_and_text,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        file = audiopath_and_text[0]
        phone_path = audiopath_and_text[1]
        pitch_path = audiopath_and_text[2]
        pitchf_path = audiopath_and_text[3]
        speaker_id = audiopath_and_text[4]

        phone = torch.from_numpy(
            np.load(
                phone_path,
                allow_pickle=False,
            )
        ).float()

        pitch = torch.from_numpy(
            np.load(
                pitch_path,
                allow_pickle=False,
            )
        ).long()

        pitchf = torch.from_numpy(
            np.load(
                pitchf_path,
                allow_pickle=False,
            )
        ).float()

        if phone.ndim != 2:
            raise RuntimeError(
                f"Phone inválido: {phone.shape}"
            )

        spec, wav = self.get_audio(file)

        sid = torch.tensor(
            [int(speaker_id)],
            dtype=torch.long,
        )

        len_phone = phone.size(0)
        len_spec = spec.size(-1)

        if len_phone != len_spec:
            len_min = min(
                len_phone,
                len_spec,
            )

            if len_min <= 0:
                raise RuntimeError(
                    f"Amostra vazia: {file}"
                )

            spec = spec[:, :len_min]
            wav = wav[
                :,
                :len_min * self.hop_length,
            ]
            phone = phone[:len_min, :]
            pitch = pitch[:len_min]
            pitchf = pitchf[:len_min]

        if (
            spec.size(-1)
            != phone.size(0)
            or pitch.size(0)
            != phone.size(0)
            or pitchf.size(0)
            != phone.size(0)
        ):
            raise RuntimeError(
                f"Dimensões inconsistentes: {file}"
            )

        return (
            spec,
            wav,
            phone,
            pitch,
            pitchf,
            sid,
        )

    def get_audio(
        self,
        filename: str,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        audio, sampling_rate = (
            load_wav_to_torch(
                filename
            )
        )

        if sampling_rate != self.sampling_rate:
            raise ValueError(
                f"Sample rate mismatch: "
                f"{sampling_rate} vs "
                f"{self.sampling_rate}"
            )

        audio_norm = audio.unsqueeze(0)

        spec_filename = str(
            filename
        ).replace(
            ".wav",
            ".spec.pt",
        )

        spec_path = Path(
            spec_filename
        )

        if spec_path.is_file():
            try:
                spec = torch.load(
                    spec_path,
                    map_location="cpu",
                    weights_only=True,
                )

                if not torch.is_tensor(spec):
                    raise RuntimeError(
                        "Espectrograma inválido."
                    )

            except Exception:
                spec = spectrogram_torch(
                    audio_norm,
                    self.filter_length,
                    self.sampling_rate,
                    self.hop_length,
                    self.win_length,
                    center=False,
                )
                spec = spec.squeeze(0)
                torch.save(
                    spec,
                    spec_path,
                )

        else:
            spec = spectrogram_torch(
                audio_norm,
                self.filter_length,
                self.sampling_rate,
                self.hop_length,
                self.win_length,
                center=False,
            )
            spec = spec.squeeze(0)
            torch.save(
                spec,
                spec_path,
            )

        return spec, audio_norm

    def __getitem__(
        self,
        index: int,
    ):
        return self.get_audio_text_pair(
            self.audiopaths_and_text[
                index
            ]
        )

    def __len__(self) -> int:
        return len(
            self.audiopaths_and_text
        )

        class TextAudioCollateMultiNSFsid:
    def __call__(
        self,
        batch,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if not batch:
            raise RuntimeError(
                "Batch vazio."
            )

        sorted_indices = sorted(
            range(len(batch)),
            key=lambda index:
                batch[index][0].size(1),
            reverse=True,
        )

        max_spec_len = max(
            item[0].size(1)
            for item in batch
        )
        max_wave_len = max(
            item[1].size(1)
            for item in batch
        )
        max_phone_len = max(
            item[2].size(0)
            for item in batch
        )

        batch_size = len(batch)

        spec_padded = torch.zeros(
            batch_size,
            batch[0][0].size(0),
            max_spec_len,
            dtype=torch.float32,
        )
        wave_padded = torch.zeros(
            batch_size,
            1,
            max_wave_len,
            dtype=torch.float32,
        )
        phone_padded = torch.zeros(
            batch_size,
            max_phone_len,
            batch[0][2].size(1),
            dtype=torch.float32,
        )
        pitch_padded = torch.zeros(
            batch_size,
            max_phone_len,
            dtype=torch.long,
        )
        pitchf_padded = torch.zeros(
            batch_size,
            max_phone_len,
            dtype=torch.float32,
        )

        spec_lengths = torch.zeros(
            batch_size,
            dtype=torch.long,
        )
        wave_lengths = torch.zeros(
            batch_size,
            dtype=torch.long,
        )
        phone_lengths = torch.zeros(
            batch_size,
            dtype=torch.long,
        )
        sid = torch.zeros(
            batch_size,
            dtype=torch.long,
        )

        for output_index, batch_index in enumerate(
            sorted_indices
        ):
            row = batch[
                batch_index
            ]

            spec = row[0]
            wave = row[1]
            phone = row[2]
            pitch = row[3]
            pitchf = row[4]

            spec_padded[
                output_index,
                :,
                :spec.size(1),
            ] = spec
            spec_lengths[
                output_index
            ] = spec.size(1)

            wave_padded[
                output_index,
                :,
                :wave.size(1),
            ] = wave
            wave_lengths[
                output_index
            ] = wave.size(1)

            phone_padded[
                output_index,
                :phone.size(0),
                :,
            ] = phone
            phone_lengths[
                output_index
            ] = phone.size(0)

            pitch_padded[
                output_index,
                :pitch.size(0),
            ] = pitch
            pitchf_padded[
                output_index,
                :pitchf.size(0),
            ] = pitchf

            sid[
                output_index
            ] = row[5].reshape(-1)[0]

        return (
            phone_padded,
            phone_lengths,
            pitch_padded,
            pitchf_padded,
            spec_padded,
            spec_lengths,
            wave_padded,
            wave_lengths,
            sid,
        )

        def save_resume_checkpoint(
    path: Path,
    net_g: nn.Module,
    net_d: nn.Module,
    optim_g: torch.optim.Optimizer,
    optim_d: torch.optim.Optimizer,
    scheduler_g: Optional[
        torch.optim.lr_scheduler.LRScheduler
    ],
    scheduler_d: Optional[
        torch.optim.lr_scheduler.LRScheduler
    ],
    scaler,
    epoch: int,
) -> None:
    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    target_g = (
        net_g.module
        if hasattr(net_g, "module")
        else net_g
    )
    target_d = (
        net_d.module
        if hasattr(net_d, "module")
        else net_d
    )

    state = {
        "epoch": int(epoch),
        "net_g": target_g.state_dict(),
        "net_d": target_d.state_dict(),
        "optim_g": optim_g.state_dict(),
        "optim_d": optim_d.state_dict(),
        "scheduler_g": (
            scheduler_g.state_dict()
            if scheduler_g is not None
            else None
        ),
        "scheduler_d": (
            scheduler_d.state_dict()
            if scheduler_d is not None
            else None
        ),
        "scaler": (
            scaler.state_dict()
            if scaler is not None
            else None
        ),
    }

    temporary = path.with_suffix(
        ".tmp"
    )
    torch.save(
        state,
        temporary,
    )

    os.replace(
        temporary,
        path,
    )

    def load_resume_checkpoint(
    path: Path,
    net_g: nn.Module,
    net_d: nn.Module,
    optim_g: torch.optim.Optimizer,
    optim_d: torch.optim.Optimizer,
    scheduler_g: Optional[
        torch.optim.lr_scheduler.LRScheduler
    ],
    scheduler_d: Optional[
        torch.optim.lr_scheduler.LRScheduler
    ],
    scaler,
) -> int:
    path = Path(path)

    if not path.is_file():
        return 1

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    target_g = (
        net_g.module
        if hasattr(net_g, "module")
        else net_g
    )
    target_d = (
        net_d.module
        if hasattr(net_d, "module")
        else net_d
    )

    target_g.load_state_dict(
        checkpoint["net_g"],
        strict=False,
    )
    target_d.load_state_dict(
        checkpoint["net_d"],
        strict=False,
    )

    optim_g.load_state_dict(
        checkpoint["optim_g"]
    )
    optim_d.load_state_dict(
        checkpoint["optim_d"]
    )

    if (
        scheduler_g is not None
        and checkpoint.get(
            "scheduler_g"
        ) is not None
    ):
        scheduler_g.load_state_dict(
            checkpoint["scheduler_g"]
        )

    if (
        scheduler_d is not None
        and checkpoint.get(
            "scheduler_d"
        ) is not None
    ):
        scheduler_d.load_state_dict(
            checkpoint["scheduler_d"]
        )

    if (
        scaler is not None
        and checkpoint.get("scaler")
    ):
        scaler.load_state_dict(
            checkpoint["scaler"]
        )

    return (
        int(
            checkpoint["epoch"]
        )
        + 1
    )

    class HParams:
    def __init__(
        self,
        **kwargs,
    ):
        for key, value in kwargs.items():
            if isinstance(
                value,
                dict,
            ):
                value = HParams(
                    **value
                )

            setattr(
                self,
                key,
                value,
            )

    def keys(self):
        return vars(self).keys()

    def items(self):
        return vars(self).items()

    def __getitem__(
        self,
        key,
    ):
        return getattr(
            self,
            key,
        )

    def __setitem__(
        self,
        key,
        value,
    ):
        setattr(
            self,
            key,
            value,
        )

    def __contains__(
        self,
        key,
    ):
        return key in vars(self)


def get_hparams_from_dict(
    config_dict: dict,
) -> HParams:
    return HParams(
        **config_dict
    )

    import glob
import tempfile
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

try:
    from torch.amp import GradScaler
except ImportError:
    from torch.cuda.amp import GradScaler

    def savee(
    ckpt: dict,
    sr: str,
    if_f0: int,
    name: str,
    epoch: int,
    version: str,
    hps,
    output_dir: Optional[Path] = None,
) -> str:
    try:
        name = sanitize_filename(name)
        output_dir = Path(
            output_dir or WEIGHTS_DIR
        )
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        opt = {
            "weight": {},
            "config": [
                hps.data.filter_length // 2 + 1,
                32,
                hps.model.inter_channels,
                hps.model.hidden_channels,
                hps.model.filter_channels,
                hps.model.n_heads,
                hps.model.n_layers,
                hps.model.kernel_size,
                hps.model.p_dropout,
                hps.model.resblock,
                hps.model.resblock_kernel_sizes,
                hps.model.resblock_dilation_sizes,
                hps.model.upsample_rates,
                hps.model.upsample_initial_channel,
                hps.model.upsample_kernel_sizes,
                hps.model.spk_embed_dim,
                hps.model.gin_channels,
                hps.data.sampling_rate,
            ],
            "info": f"{epoch}epoch",
            "sr": hps.sr_numeric,
            "f0": if_f0,
            "version": version,
        }

        for key, value in ckpt.items():
            if "enc_q" not in key:
                if not isinstance(
                    value,
                    torch.Tensor,
                ):
                    continue

                opt["weight"][key] = (
                    value.detach()
                    .cpu()
                    .half()
                )

        if not opt["weight"]:
            raise RuntimeError(
                "Checkpoint não contém pesos válidos."
            )

        output_path = (
            output_dir
            / f"{name}.pth"
        )
        temporary = (
            output_path.with_suffix(
                ".tmp"
            )
        )

        torch.save(
            opt,
            temporary,
        )
        os.replace(
            temporary,
            output_path,
        )

        if (
            not output_path.is_file()
            or output_path.stat().st_size == 0
        ):
            raise RuntimeError(
                "Arquivo de saída vazio."
            )

        return str(output_path)

    except Exception as exc:
        logger.exception(
            "Falha ao salvar modelo final"
        )
        return f"ERRO: {exc}"

        def make_zip(
    model_dir: str,
    job_id: str,
    name: str,
    metadata: dict,
) -> tuple[str, bool]:
    validate_job_id(job_id)

    name = sanitize_filename(name)
    DOWNLOADS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    zip_path = (
        DOWNLOADS_DIR
        / f"{job_id}_{name}.zip"
    )
    weights_dir = (
        WEIGHTS_DIR
        / job_id
    )

    pth_files = (
        sorted(
            weights_dir.glob("*.pth"),
            key=lambda path:
                path.stat().st_mtime,
            reverse=True,
        )
        if weights_dir.is_dir()
        else []
    )

    if not pth_files:
        raise RuntimeError(
            "Nenhum modelo .pth foi salvo."
        )

    index_files = sorted(
        Path(model_dir).glob("*.index")
    )

    is_inference_ready = False

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        best_pth = pth_files[0]

        shutil.copy2(
            best_pth,
            temp_path
            / f"{name}.pth",
        )

        if index_files:
            shutil.copy2(
                index_files[-1],
                temp_path
                / f"{name}.index",
            )
            is_inference_ready = True
        else:
            logger.warning(
                "Nenhum índice FAISS encontrado."
            )

        config_file = (
            Path(model_dir)
            / "config.json"
        )

        if config_file.is_file():
            shutil.copy2(
                config_file,
                temp_path
                / "config.json",
            )

        metadata = dict(metadata)
        metadata["job_id"] = job_id
        metadata["inference_ready"] = (
            is_inference_ready
        )

        with (
            temp_path
            / "metadata.json"
        ).open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metadata,
                file,
                ensure_ascii=False,
                indent=2,
            )

        archive_base = str(
            zip_path.with_suffix("")
        )
        shutil.make_archive(
            archive_base,
            "zip",
            temp_dir,
        )

    return str(zip_path), is_inference_ready

    def run_training(
    hps,
    job_id: Optional[str] = None,
) -> None:
    logger_inst = get_logger(
        hps.model_dir
    )
    logger_inst.info(
        f"Device: {DEVICE_LABEL}"
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    training_is_half = (
        hps.train.fp16_run
        and device.type == "cuda"
    )

    dataset = (
        TextAudioLoaderMultiNSFsid(
            hps.data.training_files,
            hps,
        )
    )

    if len(dataset) == 0:
        raise RuntimeError(
            "Dataset vazio."
        )

    if len(dataset) < hps.train.batch_size:
        raise RuntimeError(
            "Dataset insuficiente para "
            "o batch size escolhido."
        )

    train_loader = DataLoader(
        dataset,
        batch_size=hps.train.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
        collate_fn=(
            TextAudioCollateMultiNSFsid()
        ),
        drop_last=True,
    )

    net_g = SynthesizerTrnMs768NSFsid(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size
        // hps.data.hop_length,
        **hps.model,
        is_half=training_is_half,
        sr=hps.sr_numeric,
    ).to(device)

    net_d = (
        MultiPeriodDiscriminator()
        .to(device)
    )

    optim_g = torch.optim.AdamW(
        net_g.parameters(),
        lr=hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps,
    )

    optim_d = torch.optim.AdamW(
        net_d.parameters(),
        lr=hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps,
    )

    scheduler_g = (
        torch.optim.lr_scheduler.ExponentialLR(
            optim_g,
            gamma=hps.train.lr_decay,
        )
    )
    scheduler_d = (
        torch.optim.lr_scheduler.ExponentialLR(
            optim_d,
            gamma=hps.train.lr_decay,
        )
    )

    if device.type == "cuda":
        scaler = GradScaler(
            "cuda",
            enabled=training_is_half,
        )
    else:
        scaler = GradScaler(
            "cpu",
            enabled=False,
        )

    resume_path = (
        CHECKPOINTS_DIR
        / job_id
        / "resume.pt"
        if job_id
        else None
    )

    epoch_start = 1

    if (
        resume_path
        and resume_path.is_file()
    ):
        try:
            epoch_start = (
                load_resume_checkpoint(
                    resume_path,
                    net_g,
                    net_d,
                    optim_g,
                    optim_d,
                    scheduler_g,
                    scheduler_d,
                    scaler,
                )
            )
            logger_inst.info(
                f"Retomando no epoch "
                f"{epoch_start}"
            )

        except Exception as exc:
            logger_inst.warning(
                "Não foi possível retomar: "
                f"{exc}"
            )
            epoch_start = 1

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(
            log_dir=hps.model_dir
        )
    except Exception:
        writer = None

    for epoch in range(
        epoch_start,
        hps.train.epochs + 1,
    ):
        net_g.train()
        net_d.train()

        if job_id:
            update_job(
                job_id,
                status=STATUS_TRAINING,
                progress=min(
                    0.99,
                    epoch
                    / max(
                        1,
                        hps.train.epochs,
                    ),
                ),
                message=(
                    f"Epoch "
                    f"{epoch}/"
                    f"{hps.train.epochs}"
                ),
                current_epoch=epoch,
            )

        for batch_idx, batch in enumerate(
            train_loader
        ):
            (
                phone,
                phone_lengths,
                pitch,
                pitchf,
                spec,
                spec_lengths,
                wave,
                wave_lengths,
                sid,
            ) = batch

            phone = phone.to(device)
            phone_lengths = (
                phone_lengths.to(device)
            )
            pitch = pitch.to(device)
            pitchf = pitchf.to(device)
            spec = spec.to(device)
            spec_lengths = (
                spec_lengths.to(device)
            )
            wave = wave.to(device)
            sid = sid.to(device)

            with torch.autocast(
                device_type=device.type,
                enabled=training_is_half,
            ):
                (
                    y_hat,
                    ids_slice,
                    phone_mask,
                    z_mask,
                    (
                        z,
                        z_p,
                        m_p,
                        logs_p,
                        m_q,
                        logs_q,
                    ),
                ) = net_g(
                    phone,
                    phone_lengths,
                    pitch,
                    pitchf,
                    spec,
                    spec_lengths,
                    sid,
                )

                mel = spec_to_mel_torch(
                    spec,
                    hps.data.filter_length,
                    hps.data.n_mel_channels,
                    hps.data.sampling_rate,
                    hps.data.mel_fmin,
                    hps.data.mel_fmax,
                )

                y_mel = commons_slice_segments(
                    mel,
                    ids_slice,
                    hps.train.segment_size
                    // hps.data.hop_length,
                )

                y_hat_mel = mel_spectrogram_torch(
                    y_hat.float()
                    .squeeze(1),
                    hps.data.filter_length,
                    hps.data.n_mel_channels,
                    hps.data.sampling_rate,
                    hps.data.hop_length,
                    hps.data.win_length,
                    hps.data.mel_fmin,
                    hps.data.mel_fmax,
                )

                wave_slice = commons_slice_segments(
                    wave,
                    ids_slice
                    * hps.data.hop_length,
                    hps.train.segment_size,
                )

                if (
                    y_hat.size(-1)
                    != wave_slice.size(-1)
                ):
                    target_len = min(
                        y_hat.size(-1),
                        wave_slice.size(-1),
                    )

                    y_hat = y_hat[
                        ...,
                        :target_len,
                    ]
                    wave_slice = wave_slice[
                        ...,
                        :target_len,
                    ]

                y_d_hat_r, y_d_hat_g, _, _ = (
                    net_d(
                        wave_slice,
                        y_hat.detach(),
                    )
                )

                loss_disc = (
                    discriminator_loss(
                        y_d_hat_r,
                        y_d_hat_g,
                    )
                )

            optim_d.zero_grad(
                set_to_none=True
            )
            scaler.scale(
                loss_disc
            ).backward()
            scaler.unscale_(
                optim_d
            )

            torch.nn.utils.clip_grad_norm_(
                net_d.parameters(),
                float("inf"),
            )

            scaler.step(
                optim_d
            )

            with torch.autocast(
                device_type=device.type,
                enabled=training_is_half,
            ):
                (
                    y_d_hat_r,
                    y_d_hat_g,
                    fmap_r,
                    fmap_g,
                ) = net_d(
                    wave_slice,
                    y_hat,
                )

                target_len = min(
                    y_mel.size(-1),
                    y_hat_mel.size(-1),
                )

                y_mel = y_mel[
                    ...,
                    :target_len,
                ]
                y_hat_mel = y_hat_mel[
                    ...,
                    :target_len,
                ]

                loss_mel = (
                    F.l1_loss(
                        y_mel,
                        y_hat_mel,
                    )
                    * hps.train.c_mel
                )

                loss_kl = (
                    kl_loss(
                        z_p,
                        logs_q,
                        m_p,
                        logs_p,
                        z_mask,
                    )
                    * hps.train.c_kl
                )

                loss_fm = feature_loss(
                    fmap_r,
                    fmap_g,
                )
                loss_gen = generator_loss(
                    y_d_hat_g,
                )

                loss_gen_all = (
                    loss_gen
                    + loss_fm
                    + loss_mel
                    + loss_kl
                )

            optim_g.zero_grad(
                set_to_none=True
            )
            scaler.scale(
                loss_gen_all
            ).backward()
            scaler.unscale_(
                optim_g
            )

            torch.nn.utils.clip_grad_norm_(
                net_g.parameters(),
                float("inf"),
            )

            scaler.step(
                optim_g
            )
            scaler.update()

            if writer is not None:
                global_step = (
                    epoch
                    * len(train_loader)
                    + batch_idx
                )

                writer.add_scalar(
                    "loss/g/total",
                    loss_gen_all.item(),
                    global_step,
                )
                writer.add_scalar(
                    "loss/d/total",
                    loss_disc.item(),
                    global_step,
                )

            if (
                job_id
                and batch_idx % 10 == 0
            ):
                append_log(
                    job_id,
                    f"Epoch {epoch}/"
                    f"{hps.train.epochs} "
                    f"mel={loss_mel.item():.3f}",
                )

        scheduler_g.step()
        scheduler_d.step()

        if (
            resume_path
            and epoch
            % hps.save_every_epoch
            == 0
        ):
            resume_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            save_resume_checkpoint(
                resume_path,
                net_g,
                net_d,
                optim_g,
                optim_d,
                scheduler_g,
                scheduler_d,
                scaler,
                epoch,
            )

        if epoch >= hps.train.epochs:
            ckpt = (
                net_g.module.state_dict()
                if hasattr(net_g, "module")
                else net_g.state_dict()
            )

            final_weights_dir = (
                WEIGHTS_DIR / job_id
                if job_id
                else WEIGHTS_DIR
            )

            savee_result = savee(
                ckpt,
                hps.sample_rate,
                1,
                hps.name,
                epoch,
                hps.version,
                hps,
                output_dir=(
                    final_weights_dir
                ),
            )

            if (
                isinstance(
                    savee_result,
                    str,
                )
                and savee_result.startswith(
                    "ERRO:"
                )
            ):
                raise RuntimeError(
                    f"Falha ao salvar "
                    f"modelo final: "
                    f"{savee_result}"
                )

            if job_id:
                append_log(
                    job_id,
                    f"Modelo final salvo em "
                    f"{savee_result}",
                )
                update_job(
                    job_id,
                    status=STATUS_DONE,
                    progress=1.0,
                    message=(
                        "Treinamento concluído "
                        "com sucesso!"
                    ),
                    current_epoch=epoch,
                    epochs=(
                        hps.train.epochs
                    ),
                )

            break

    if writer is not None:
        writer.close()

        MAX_UPLOAD_BYTES = (
    2 * 1024 * 1024 * 1024
)

app = FastAPI(
    title="RVC Training"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

@app.post("/api/train")
async def api_train(
    model_name: str = Form("Modelo"),
    author: str = Form(""),
    description: str = Form(""),
    tags: str = Form(""),
    epochs: int = Form(100),
    batch_size: int = Form(16),
    learning_rate: float = Form(2e-4),
    sample_rate: str = Form("40k"),
    f0_method: str = Form("yin"),
    checkpoint_interval: int = Form(10),
    file: UploadFile = File(...),
):
    if not file or not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Selecione um arquivo.",
        )

    epochs = max(
        MIN_EPOCHS,
        min(
            int(epochs),
            MAX_EPOCHS,
        ),
    )

    batch_size = max(
        1,
        min(
            int(batch_size),
            128,
        ),
    )

    learning_rate = max(
        1e-6,
        min(
            float(learning_rate),
            1e-2,
        ),
    )

    checkpoint_interval = max(
        1,
        min(
            int(checkpoint_interval),
            epochs,
        ),
    )

    ext = (
        Path(file.filename)
        .suffix
        .lower()
    )

    allowed_extensions = {
        ".wav",
        ".mp3",
        ".flac",
        ".m4a",
        ".aac",
        ".ogg",
        ".wma",
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".webm",
        ".flv",
        ".wmv",
        ".m4v",
    }

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Formato não suportado: {ext}",
        )

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_file = TEMP_DIR / (
        f"upload_"
        f"{int(time.time())}_"
        f"{random.randint(1000, 9999)}"
        f"{ext}"
    )

    try:
        content = await file.read(
            MAX_UPLOAD_BYTES + 1
        )

        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Arquivo maior que o limite permitido.",
            )

        if not content:
            raise HTTPException(
                status_code=400,
                detail="O arquivo enviado está vazio.",
            )

        temp_file.write_bytes(
            content
        )

    except HTTPException:
        temp_file.unlink(
            missing_ok=True,
        )
        raise

    except Exception as exc:
        temp_file.unlink(
            missing_ok=True,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao salvar arquivo: {exc}",
        ) from exc

    finally:
        await file.close()

    audio_duration = (
        get_media_duration(
            str(temp_file)
        )
    )

    if audio_duration is None:
        temp_file.unlink(
            missing_ok=True,
        )
        raise HTTPException(
            status_code=400,
            detail="Não foi possível ler o áudio ou vídeo.",
        )

    if (
        audio_duration
        < MIN_AUDIO_SECONDS
    ):
        temp_file.unlink(
            missing_ok=True,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                "Áudio muito curto para treino RVC. "
                f"Mínimo recomendado: "
                f"{MIN_AUDIO_SECONDS / 60:.0f} minutos."
            ),
        )

    if (
        audio_duration
        > MAX_AUDIO_SECONDS
    ):
        temp_file.unlink(
            missing_ok=True,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                "Áudio muito longo para treino RVC."
            ),
        )

    job_id = generate_job_id()

    start_training_job(
        job_id=job_id,
        model_name=(
            model_name or "Modelo"
        ),
        author=(
            author or "Desconhecido"
        ),
        description=description or "",
        tags=tags or "",
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        sample_rate=sample_rate,
        f0_method=f0_method,
        checkpoint_interval=(
            checkpoint_interval
        ),
        audio_path=str(temp_file),
        photo_path=None,
    )

    return {
        "status": "ok",
        "job_id": job_id,
        "message": (
            "Treinamento iniciado."
        ),
    }

    @app.get("/api/jobs")
async def api_jobs():
    jobs = get_jobs()
    result = []

    for job_id, job in sorted(
        jobs.items(),
        key=lambda item:
            item[1].get(
                "created_at",
                "",
            ),
        reverse=True,
    ):
        result.append({
            "job_id": job_id,
            "model_name": job.get(
                "model_name",
                "",
            ),
            "status": job.get(
                "status",
                "?",
            ),
            "progress": float(
                job.get(
                    "progress",
                    0.0,
                )
            ),
            "current_epoch": int(
                job.get(
                    "current_epoch",
                    0,
                )
            ),
            "epochs": int(
                job.get(
                    "epochs",
                    0,
                )
            ),
            "message": job.get(
                "message",
                "",
            ),
            "download_path": job.get(
                "download_path"
            ),
        })

    return result

    @app.get("/api/logs/{job_id}")
async def api_logs(job_id: str):
    try:
        validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    log_path = (
        LOGS_DIR
        / f"{job_id}.log"
    )

    if not log_path.is_file():
        return ""

    with log_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        lines = file.read().splitlines()

    return "\n".join(
        lines[-100:]
    )

    @app.get("/api/job/{job_id}")
async def api_get_job(job_id: str):
    try:
        validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    job = get_job(job_id)

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Job não encontrado.",
        )

    return job

    @app.get("/api/download-file/{job_id}")
async def api_download_file(
    job_id: str,
):
    try:
        validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    job = get_job(job_id)

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Job não encontrado.",
        )

    download_path = (
        job.get("download_path")
    )

    if not download_path:
        raise HTTPException(
            status_code=404,
            detail="Download não pronto.",
        )

    allowed_dir = (
        DOWNLOADS_DIR.resolve()
    )
    path = (
        Path(download_path)
        .resolve()
    )

    if (
        allowed_dir
        not in path.parents
    ):
        raise HTTPException(
            status_code=403,
            detail="Download fora do diretório permitido.",
        )

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Arquivo não encontrado.",
        )

    return FileResponse(
        path,
        filename=path.name,
        media_type="application/zip",
    )

    @app.delete("/api/jobs/{job_id}")
async def api_delete_job(job_id: str):
    try:
        validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    if job_id not in get_jobs():
        raise HTTPException(
            status_code=404,
            detail=f"Job {job_id} não encontrado.",
        )

    cancel_job(job_id)

    with _TRAINING_FUTURES_LOCK:
        future = _TRAINING_FUTURES.pop(
            job_id,
            None,
        )

    if (
        future
        and not future.done()
    ):
        future.cancel()

    for pattern in (
        str(MODELS_DIR / f"*_{job_id}"),
        str(CHECKPOINTS_DIR / job_id),
        str(WEIGHTS_DIR / job_id),
    ):
        for path in glob.glob(pattern):
            shutil.rmtree(
                path,
                ignore_errors=True,
            )

    for log_file in (
        LOGS_DIR
        / f"{job_id}.log",
    ):
        log_file.unlink(
            missing_ok=True,
        )

    return {
        "status": "ok",
        "job_id": job_id,
    }

    @app.get("/health")
async def health():
    return {
        "status": "ok",
        "device": DEVICE,
    }

    if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=7860,
        reload=False,
    )
