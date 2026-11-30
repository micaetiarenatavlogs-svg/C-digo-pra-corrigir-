#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""API de jobs para treino RVC.

Configure RVC_TRAIN_COMMAND como um array JSON com o comando do backend
RVC instalado. Placeholders aceitos: {input}, {output_dir}, {name},
{epochs}, {batch_size}, {learning_rate}, {sample_rate}, {f0_method}.
Exemplo: ["python", "train.py", "--audio", "{input}", "--out", "{output_dir}"]
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rvc_train")

ROOT = Path(os.getenv("RVC_STORAGE_DIR", "/tmp/rvc_training")).resolve()
JOBS_DIR = ROOT / "jobs"
UPLOADS_DIR = ROOT / "uploads"
OUTPUTS_DIR = ROOT / "outputs"
for _directory in (JOBS_DIR, UPLOADS_DIR, OUTPUTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)
JOBS_FILE = JOBS_DIR / "jobs.json"
MAX_UPLOAD_BYTES = int(os.getenv("RVC_MAX_UPLOAD_BYTES", str(2 * 1024**3)))
MIN_AUDIO_SECONDS = int(os.getenv("RVC_MIN_AUDIO_SECONDS", "180"))
MAX_AUDIO_SECONDS = int(os.getenv("RVC_MAX_AUDIO_SECONDS", str(40 * 60)))
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wma", ".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}
JOB_ID_RE = re.compile(r"^train_[0-9a-f]{32}$")
LOCK = threading.RLock()
CANCELLED: set[str] = set()
PROCESSES: dict[str, subprocess.Popen] = {}
EXECUTOR = ThreadPoolExecutor(max_workers=max(1, int(os.getenv("RVC_WORKERS", "1"))))


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_jobs() -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(JOBS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for job in data.values():
                if job.get("status") in {"Esperando", "Preparando áudio", "Treinando"}:
                    job.update(status="Falha", message="O servidor reiniciou durante o job; inicie um novo treino.", updated_at=_utcnow())
            return data
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError):
        logger.exception("Não foi possível carregar o arquivo de jobs")
    return {}


JOBS: dict[str, dict[str, Any]] = _load_jobs()


def _persist() -> None:
    with LOCK:
        snapshot = json.dumps(JOBS, ensure_ascii=False, indent=2)
    fd, temp_name = tempfile.mkstemp(prefix="jobs-", suffix=".tmp", dir=JOBS_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(snapshot)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, JOBS_FILE)
    finally:
        Path(temp_name).unlink(missing_ok=True)


def _update(job_id: str, **changes: Any) -> None:
    with LOCK:
        if job_id in CANCELLED or job_id not in JOBS:
            return
        JOBS[job_id].update(changes, updated_at=_utcnow())
    _persist()


def _log(job_id: str, message: str) -> None:
    path = JOBS_DIR / f"{job_id}.log"
    with LOCK:
        if job_id in CANCELLED:
            return
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{datetime.now().astimezone().strftime('%H:%M:%S')}] {message}\n")


def _valid_job_id(job_id: str) -> None:
    if not JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="ID de job inválido.")


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_")
    return (cleaned[:50] or "modelo_rvc")


def _trainer_command() -> list[str]:
    raw = os.getenv("RVC_TRAIN_COMMAND", "").strip()
    if not raw:
        raise RuntimeError("Backend RVC não configurado. Defina RVC_TRAIN_COMMAND com o comando do treinador instalado.")
    try:
        command = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("RVC_TRAIN_COMMAND deve ser um array JSON de argumentos, não uma string shell.") from exc
    if not isinstance(command, list) or not command or not all(isinstance(part, str) for part in command):
        raise RuntimeError("RVC_TRAIN_COMMAND deve ser um array JSON não vazio de strings.")
    return command


def _media_duration(path: Path) -> float:
    result = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)], capture_output=True, text=True, timeout=30, check=False)
    if result.returncode != 0:
        raise RuntimeError("Não foi possível ler a duração do arquivo; verifique ffprobe e o formato enviado.")
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError("Duração de mídia inválida.") from exc
    if duration <= 0:
        raise RuntimeError("O arquivo não contém áudio válido.")
    return duration


def _run_job(job_id: str) -> None:
    with LOCK:
        job = dict(JOBS.get(job_id, {}))
    if not job:
        return
    source = Path(job["upload_path"])
    output_dir = OUTPUTS_DIR / job_id
    output_dir.mkdir(parents=True, exist_ok=True)
    converted = output_dir / "training_input.wav"
    try:
        _update(job_id, status="Preparando áudio", progress=0.05, message="Convertendo áudio para WAV mono.")
        _log(job_id, "Validando e convertendo o áudio.")
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg não está instalado.")
        conversion = subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(source), "-vn", "-ac", "1", "-ar", str(job["sample_rate_hz"]), "-c:a", "pcm_s16le", str(converted)], capture_output=True, text=True, timeout=900, check=False)
        if conversion.returncode != 0 or not converted.is_file() or converted.stat().st_size == 0:
            raise RuntimeError(f"Falha na conversão ffmpeg: {conversion.stderr[-1500:]}")
        command = _trainer_command()
        values = {"input": str(converted), "output_dir": str(output_dir), "name": job["model_name"], "epochs": str(job["epochs"]), "batch_size": str(job["batch_size"]), "learning_rate": str(job["learning_rate"]), "sample_rate": str(job["sample_rate_hz"]), "f0_method": job["f0_method"]}
        command = [part.format_map(values) for part in command]
        if any("{" in part or "}" in part for part in command):
            raise RuntimeError("RVC_TRAIN_COMMAND contém placeholder não reconhecido.")
        _update(job_id, status="Treinando", progress=0.1, message="Treinamento em andamento.")
        _log(job_id, "Iniciando treinador RVC configurado.")
        process = subprocess.Popen(command, cwd=str(output_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=(os.name != "nt"))
        with LOCK:
            PROCESSES[job_id] = process
        assert process.stdout is not None
        for line in process.stdout:
            if job_id in CANCELLED:
                break
            _log(job_id, line.rstrip())
        if job_id in CANCELLED:
            if process.poll() is None:
                process.terminate()
            return
        return_code = process.wait(timeout=3600 * 24)
        if return_code != 0:
            raise RuntimeError(f"O treinador terminou com código {return_code}.")
        zip_path = OUTPUTS_DIR / f"{job_id}_{_safe_name(job['model_name'])}.zip"
        files = [p for p in output_dir.rglob("*") if p.is_file() and p != converted and p.suffix.lower() not in {".log", ".tmp"}]
        if not files:
            raise RuntimeError("O treinador terminou sem produzir arquivos de modelo.")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(output_dir))
        _update(job_id, status="Concluido", progress=1.0, message="Treinamento concluído.", download_path=str(zip_path))
        _log(job_id, f"Treinamento concluído. Arquivo: {zip_path.name}")
    except Exception as exc:
        logger.exception("Falha no job %s", job_id)
        _update(job_id, status="Falha", progress=0.0, message=str(exc))
        _log(job_id, f"ERRO: {exc}")
    finally:
        with LOCK:
            PROCESSES.pop(job_id, None)
        source.unlink(missing_ok=True)


app = FastAPI(title="RVC Training API", version="1.0.0")
# CORS fica fechado por padrão; configure origens explícitas em produção.
_origins = [origin.strip() for origin in os.getenv("RVC_CORS_ORIGINS", "").split(",") if origin.strip()]
if _origins:
    app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_credentials=False, allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])


@app.post("/api/train", status_code=202)
async def api_train(
    file: UploadFile = File(...),
    model_name: str = Form("Modelo"),
    author: str = Form(""),
    description: str = Form(""),
    tags: str = Form(""),
    epochs: int = Form(100),
    batch_size: int = Form(8),
    learning_rate: float = Form(2e-4),
    sample_rate: str = Form("40k"),
    f0_method: str = Form("yin"),
    checkpoint_interval: int = Form(10),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Selecione um arquivo.")
    extension = Path(file.filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Formato não suportado: {extension}")
    try:
        _trainer_command()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not 1 <= epochs <= 1000 or not 1 <= batch_size <= 128:
        raise HTTPException(status_code=422, detail="epochs deve estar entre 1 e 1000; batch_size entre 1 e 128.")
    if not 1e-6 <= learning_rate <= 1e-2:
        raise HTTPException(status_code=422, detail="learning_rate deve estar entre 1e-6 e 1e-2.")
    rate_map = {"32k": 32000, "40k": 40000, "48k": 48000, "32000": 32000, "40000": 40000, "48000": 48000}
    if sample_rate not in rate_map:
        raise HTTPException(status_code=422, detail="sample_rate deve ser 32k, 40k ou 48k.")
    if f0_method not in {"yin", "dio", "harvest", "crepe"}:
        raise HTTPException(status_code=422, detail="Método F0 não suportado.")
    job_id = f"train_{uuid.uuid4().hex}"
    upload_path = UPLOADS_DIR / f"{job_id}{extension}"
    size = 0
    try:
        with upload_path.open("wb") as destination:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Arquivo excede o limite de upload.")
                destination.write(chunk)
    except HTTPException:
        upload_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Falha ao salvar upload: {exc}") from exc
    finally:
        await file.close()
    try:
        duration = await asyncio.to_thread(_media_duration, upload_path)
        if duration < MIN_AUDIO_SECONDS or duration > MAX_AUDIO_SECONDS:
            raise HTTPException(status_code=422, detail=f"Duração precisa estar entre {MIN_AUDIO_SECONDS // 60} e {MAX_AUDIO_SECONDS // 60} minutos.")
    except HTTPException:
        upload_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    job = {"job_id": job_id, "model_name": _safe_name(model_name), "author": author[:200], "description": description[:2000], "tags": tags[:1000], "status": "Esperando", "progress": 0.0, "message": "Job enfileirado.", "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate, "sample_rate": sample_rate, "sample_rate_hz": rate_map[sample_rate], "f0_method": f0_method, "checkpoint_interval": max(1, min(checkpoint_interval, epochs)), "duration_seconds": duration, "upload_path": str(upload_path), "created_at": _utcnow(), "updated_at": _utcnow()}
    with LOCK:
        JOBS[job_id] = job
    _persist()
    EXECUTOR.submit(_run_job, job_id)
    return {"status": "ok", "job_id": job_id, "message": "Treinamento enfileirado."}


@app.get("/api/jobs")
async def api_jobs():
    with LOCK:
        return [{k: v for k, v in job.items() if k != "upload_path"} for job in sorted(JOBS.values(), key=lambda item: item.get("created_at", ""), reverse=True)]


@app.get("/api/job/{job_id}")
async def api_get_job(job_id: str):
    _valid_job_id(job_id)
    with LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job não encontrado.")
        return {k: v for k, v in job.items() if k != "upload_path"}


@app.get("/api/logs/{job_id}")
async def api_logs(job_id: str):
    _valid_job_id(job_id)
    path = JOBS_DIR / f"{job_id}.log"
    if not path.is_file():
        return {"logs": ""}
    return {"logs": "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-200:])}


@app.get("/api/download-file/{job_id}")
async def api_download(job_id: str):
    _valid_job_id(job_id)
    with LOCK:
        job = JOBS.get(job_id)
        download_path = job.get("download_path") if job else None
    if not download_path:
        raise HTTPException(status_code=404, detail="Download não pronto.")
    path = Path(download_path).resolve()
    if OUTPUTS_DIR.resolve() not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Arquivo de download não encontrado.")
    return FileResponse(path, filename=path.name, media_type="application/zip")


@app.delete("/api/jobs/{job_id}")
async def api_delete_job(job_id: str):
    _valid_job_id(job_id)
    with LOCK:
        if job_id not in JOBS:
            raise HTTPException(status_code=404, detail="Job não encontrado.")
        CANCELLED.add(job_id)
        process = PROCESSES.get(job_id)
        JOBS.pop(job_id, None)
    if process and process.poll() is None:
        try:
            if os.name != "nt":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
        except OSError:
            logger.warning("Não foi possível encerrar o processo %s", job_id)
    for directory in (OUTPUTS_DIR / job_id,):
        shutil.rmtree(directory, ignore_errors=True)
    for path in (UPLOADS_DIR / f"{job_id}.wav", JOBS_DIR / f"{job_id}.log"):
        path.unlink(missing_ok=True)
    with LOCK:
        for path in UPLOADS_DIR.glob(f"{job_id}.*"):
            path.unlink(missing_ok=True)
        CANCELLED.discard(job_id)
    _persist()
    return {"status": "ok", "job_id": job_id}


@app.get("/health")
async def health():
    return {"status": "ok", "device": "cuda" if __import__("torch").cuda.is_available() else "cpu", "trainer_configured": bool(os.getenv("RVC_TRAIN_COMMAND"))}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
