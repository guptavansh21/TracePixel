"""
TracePixel — Deepfake & Synthetic Media Detection API (Real AI Version)
=====================================================================
Core backend service. Accepts an uploaded video, extracts evenly spaced
frames, runs face detection on each frame, and feeds the detected faces
into a REAL pre-trained ViT model from Hugging Face.

Run:
    python main.py
"""

from __future__ import annotations

import os
import shutil
import uuid
import random
import logging
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse # <--- NAYI LINE YAHAN ADD KI HAI
from pydantic import BaseModel

# --- Section 1: Real AI Imports Added ---
from PIL import Image
import torch
from transformers import pipeline

# ---------------------------------------------------------------------------
# Configuration & constants
# ---------------------------------------------------------------------------

TEMP_VIDEO_DIR = Path("temp_videos")
NUM_FRAMES_TO_SAMPLE = 10
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_UPLOAD_SIZE_BYTES = 200 * 1024 * 1024  # 200 MB safety cap

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Ensure the temp directory exists at startup.
TEMP_VIDEO_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class AnalysisResponse(BaseModel):
    """Strictly typed shape of the API's JSON response."""
    filename: str
    frames_analyzed: int
    faces_detected: int
    deepfake_confidence_score: float
    verdict: str


# ---------------------------------------------------------------------------
# FastAPI app setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="TracePixel API",
    description="Deepfake & Synthetic Media Detection backend with Real AI.",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Face detector & Asli AI Model Initialization (Section 2)
# ---------------------------------------------------------------------------

def _load_face_cascade() -> cv2.CascadeClassifier:
    cascade_path = os.path.join(
        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
    )
    classifier = cv2.CascadeClassifier(cascade_path)
    if classifier.empty():
        raise RuntimeError(f"Failed to load Haar Cascade from path: {cascade_path}")
    return classifier

FACE_CASCADE = _load_face_cascade()

# --- Asli AI Model Setup (Section 2) ---
_DEVICE: int = 0 if torch.cuda.is_available() else -1  # GPU 0 or CPU

try:
    _deepfake_pipeline = pipeline(
        task="image-classification",
        model="dima806/deepfake_vs_real_image_detection",
        device=_DEVICE,
    )
    logger.info(
        "[TracePixel] Deepfake model loaded on %s.",
        "GPU" if _DEVICE == 0 else "CPU",
    )
except Exception as _model_load_err:
    _deepfake_pipeline = None
    logger.error(
        "[TracePixel] Model failed to load — inference will raise: %s",
        _model_load_err,
    )


# ---------------------------------------------------------------------------
# Helper: safe file persistence
# ---------------------------------------------------------------------------

def save_upload_to_disk(upload: UploadFile, destination: Path) -> None:
    total_bytes = 0
    chunk_size = 1024 * 1024  # 1 MB chunks

    try:
        with destination.open("wb") as buffer:
            while True:
                chunk = upload.file.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="Uploaded video exceeds the 200MB size limit.",
                    )
                buffer.write(chunk)
    finally:
        upload.file.close()


def validate_video_extension(filename: str) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{suffix}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )


# ---------------------------------------------------------------------------
# Helper: frame extraction
# ---------------------------------------------------------------------------

def extract_evenly_spaced_frames(
    video_path: Path, num_frames: int = NUM_FRAMES_TO_SAMPLE
) -> List[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not open video file. It may be corrupted.",
        )

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        capture.release()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Video appears to contain no readable frames.",
        )

    effective_num_frames = min(num_frames, total_frames)
    frame_indices = np.linspace(0, total_frames - 1, num=effective_num_frames, dtype=int)
    frames: List[np.ndarray] = []

    for index in frame_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        success, frame = capture.read()
        if success and frame is not None:
            frames.append(frame)
        else:
            logger.warning("Failed to read frame at index %s", index)

    capture.release()
    return frames


# ---------------------------------------------------------------------------
# Helper: face detection + crop
# ---------------------------------------------------------------------------

def detect_and_crop_largest_face(frame: np.ndarray) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
    )

    if len(faces) == 0:
        return None

    largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
    x, y, w, h = largest_face
    cropped_face = frame[y : y + h, x : x + w]
    return cropped_face


# ---------------------------------------------------------------------------
# Asli AI Inference Function (Section 3)
# ---------------------------------------------------------------------------

def analyze_faces(face_list: list) -> float:
    """Score a list of face crops for deepfake probability."""
    if not face_list:
        return 0.0

    if _deepfake_pipeline is None:
        raise RuntimeError(
            "[TracePixel] Deepfake detection model is unavailable. "
            "Check startup logs for the root cause."
        )

    fake_scores: list[float] = []

    for idx, bgr_face in enumerate(face_list):
        try:
            # OpenCV BGR -> RGB (PIL)
            rgb_array = bgr_face[:, :, ::-1].astype(np.uint8)  # channel swap
            pil_image = Image.fromarray(rgb_array)

            # Inference
            predictions: list[dict] = _deepfake_pipeline(pil_image)

            fake_prob: float = next(
                (p["score"] for p in predictions if p["label"].lower() == "fake"),
                0.0,
            )
            fake_scores.append(fake_prob)

            logger.debug(
                "[TracePixel] Face %d/%d — fake_prob=%.4f",
                idx + 1, len(face_list), fake_prob,
            )

        except Exception as face_err:
            logger.warning(
                "[TracePixel] Skipping face %d/%d due to error: %s",
                idx + 1, len(face_list), face_err,
            )
            continue

    if not fake_scores:
        logger.error("[TracePixel] No faces could be scored; returning 0.0.")
        return 0.0

    final_score = float(np.mean(fake_scores)) * 100.0
    logger.info("[TracePixel] Final deepfake score: %.4f%%", final_score)
    return round(final_score, 4)


def score_to_verdict(score: float) -> str:
    """Strict Binary Decision: No middle ground."""
    # Agar AI ko 50% ya usse zyada doubt hai, toh seedha FAKE
    if score >= 50.0:
        return "FAKE"
    else:
        return "REAL"


# ---------------------------------------------------------------------------
# Core orchestration pipeline
# ---------------------------------------------------------------------------

def run_detection_pipeline(video_path: Path) -> AnalysisResponse:
    frames = extract_evenly_spaced_frames(video_path, NUM_FRAMES_TO_SAMPLE)
    frames_analyzed = len(frames)

    faces: List[np.ndarray] = []
    for frame in frames:
        face = detect_and_crop_largest_face(frame)
        if face is not None and face.size > 0:
            faces.append(face)

    confidence_score = analyze_faces(faces)

    return AnalysisResponse(
        filename=video_path.name,
        frames_analyzed=frames_analyzed,
        faces_detected=len(faces),
        deepfake_confidence_score=confidence_score,
        verdict=score_to_verdict(confidence_score),
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

# <--- NAYA ROUTE YAHAN HAI JO WEBSITE DIKHAYEGA --->
@app.get("/", tags=["UI"])
def serve_ui():
    """Serve the TracePixel Frontend Interface."""
    return FileResponse("frontend/index.html")


@app.post(
    "/analyze-video",
    response_model=AnalysisResponse,
    tags=["Analysis"],
    summary="Analyze an uploaded video for deepfake indicators using Real AI.",
)
async def analyze_video(file: UploadFile = File(...)) -> AnalysisResponse:
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided with upload.",
        )

    validate_video_extension(file.filename)

    unique_suffix = uuid.uuid4().hex
    safe_name = f"{unique_suffix}_{Path(file.filename).name}"
    temp_path = TEMP_VIDEO_DIR / safe_name

    try:
        save_upload_to_disk(file, temp_path)
        logger.info("Saved upload to %s", temp_path)

        result = run_detection_pipeline(temp_path)
        result.filename = file.filename
        return result

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error analyzing video")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error during video analysis: {exc}",
        ) from exc

    finally:
        if temp_path.exists():
            try:
                os.remove(temp_path)
                logger.info("Cleaned up temp file %s", temp_path)
            except OSError as cleanup_error:
                logger.warning("Failed to remove temp file %s: %s", temp_path, cleanup_error)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)