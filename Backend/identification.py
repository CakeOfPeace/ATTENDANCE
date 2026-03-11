import os
import sys
import re
import cv2
import time
import json
import math
import threading
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Tuple, Any, Callable, Optional

import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor
import boto3
from botocore.config import Config as BotoConfig
import base64
import queue
import uuid
import requests

try:
    # Python 3.9+
    from zoneinfo import ZoneInfo  # type: ignore
except Exception:
    ZoneInfo = None  # type: ignore

try:
    from dotenv import load_dotenv  # optional; we just integrate if available
    _env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    load_dotenv(_env_path, override=True)
    load_dotenv()
except Exception:
    pass

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from contextlib import asynccontextmanager


# ------------------------- Configuration (CPU-ONLY, YuNet detection) -------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _parse_int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default


def _parse_float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return default


def _parse_size_env(name: str, default_wh: Tuple[int, int]) -> Tuple[int, int]:
    val = os.getenv(name, "")
    if not val:
        return default_wh
    val = val.lower().replace("x", ",")
    parts = [p.strip() for p in val.split(",") if p.strip()]
    if len(parts) != 2:
        return default_wh
    try:
        w = int(parts[0])
        h = int(parts[1])
        return (w, h)
    except Exception:
        return default_wh


# RTSP configuration
ENTRY_RTSP_URL = os.getenv("ENTRY_RTSP_URL", 'rtsp://100.122.166.77:8554/ai01')
EXIT_RTSP_URL = os.getenv("EXIT_RTSP_URL", 'rtsp://100.122.166.77:8554/ai02')

# Prefer TCP for RTSP by default (more reliable than UDP across networks)
RTSP_TRANSPORT = os.getenv("RTSP_TRANSPORT", "tcp").strip().lower()  # "tcp" or "udp"

# Assemble robust FFmpeg capture options unless already provided by the environment
_user_ffmpeg_opts = os.getenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "").strip()
if not _user_ffmpeg_opts:
    try:
        stimeout_ms = max(1000000, _parse_int_env("RTSP_STIMEOUT_MS", 5000000))  # 5s
        rw_timeout_ms = max(1000000, _parse_int_env("RTSP_RW_TIMEOUT_MS", 5000000))
        max_delay_us = max(0, _parse_int_env("RTSP_MAX_DELAY_US", 500000))
        opts = [
            f"rtsp_transport;{('tcp' if RTSP_TRANSPORT not in ('tcp','udp') else RTSP_TRANSPORT)}",
            f"stimeout;{stimeout_ms}",
            f"rw_timeout;{rw_timeout_ms}",
            f"max_delay;{max_delay_us}",
            "reorder_queue_size;0",
            "flags;low_delay",
        ]
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join(opts)
    except Exception:
        # Fallback to TCP only
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
else:
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = _user_ffmpeg_opts

# Quiet FFmpeg logs (e.g., SEI truncated messages). Allow override via .env
OPENCV_FFMPEG_LOGLEVEL = os.getenv("OPENCV_FFMPEG_LOGLEVEL", "quiet").strip().lower()
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = OPENCV_FFMPEG_LOGLEVEL
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

# Suppress common FFmpeg stderr spam lines (H.264 SEI truncated)
if os.getenv("SUPPRESS_FFMPEG_SEI_LOGS", "1").strip().lower() in ("1", "true", "yes"):
    try:
        _orig_stderr = sys.stderr
        _patterns = [
            re.compile(r"\bh264\b.*\bSEI type\b.*\btruncated at\b", re.IGNORECASE),
            re.compile(r"\bSEI type\b.*\btruncated at\b", re.IGNORECASE),
        ]

        # Python-level stderr filter (covers Python writes)
        class _StderrFilter:
            def __init__(self, wrapped, patterns):
                self._wrapped = wrapped
                self._patterns = patterns
            def write(self, data):
                try:
                    text = str(data)
                except Exception:
                    text = data
                for pat in self._patterns:
                    if pat.search(text):
                        return 0
                return self._wrapped.write(data)
            def flush(self):
                try:
                    return self._wrapped.flush()
                except Exception:
                    return None
            def isatty(self):
                try:
                    return self._wrapped.isatty()
                except Exception:
                    return False

        sys.stderr = _StderrFilter(_orig_stderr, _patterns)

        # OS file-descriptor level stderr filter (covers FFmpeg/OpenCV C-level writes)
        try:
            _orig_fd2 = os.dup(2)
            _r_fd, _w_fd = os.pipe()
            os.dup2(_w_fd, 2)

            def _stderr_reader():
                buf = b""
                while True:
                    try:
                        chunk = os.read(_r_fd, 1024)
                        if not chunk:
                            break
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            try:
                                text = line.decode("utf-8", errors="ignore")
                            except Exception:
                                text = ""
                            drop = False
                            for pat in _patterns:
                                if pat.search(text):
                                    drop = True
                                    break
                            if not drop:
                                try:
                                    os.write(_orig_fd2, line + b"\n")
                                except Exception:
                                    pass
                    except Exception:
                        break

            _t = threading.Thread(target=_stderr_reader, name="ffmpeg-stderr-filter", daemon=True)
            _t.start()
        except Exception:
            # If FD-level interception fails, rely on Python-level filter above
            pass
    except Exception:
        pass

EMPLOYEE_JSON_PATH = os.getenv(
    "EMPLOYEE_JSON_PATH",
    os.path.join(BASE_DIR, "employee_face_data_org1.json"),
)

# Cosine similarity threshold for recognizing a face; increase to be stricter
FACE_SIM_THRESHOLD = _parse_float_env("FACE_SIM_THRESHOLD", 0.45)

# Detection score threshold to accept a detected face (YuNet det score)
DET_SCORE_THRESHOLD = _parse_float_env("DET_SCORE_THRESHOLD", 0.70)

# Optional frame stride (process every Nth frame)
FRAME_STRIDE = _parse_int_env("FRAME_STRIDE", 1)

# Optional cap on faces processed per frame
MAX_FACES = _parse_int_env("MAX_FACES", 5)

# Optional RAM frame buffering (decouple capture from processing)
FRAME_QUEUE_ENABLED = os.getenv("FRAME_QUEUE_ENABLED", "0").strip().lower() in ("1", "true", "yes")
FRAME_QUEUE_MAX = _parse_int_env("FRAME_QUEUE_MAX", 0)  # 0 = unbounded
FRAME_QUEUE_POLICY = os.getenv("FRAME_QUEUE_POLICY", "block").strip().lower()  # block | drop_oldest | drop_newest

# InsightFace providers (FORCE CPU ONLY)
_raw_providers = [
    p.strip() for p in os.getenv(
        "INSIGHTFACE_PROVIDERS",
        "CPUExecutionProvider",
    ).split(",") if p.strip()
]
INSIGHTFACE_PROVIDERS = [p for p in _raw_providers if p.lower() in ("cpuexecutionprovider", "cpu")]
if not INSIGHTFACE_PROVIDERS:
    INSIGHTFACE_PROVIDERS = ["CPUExecutionProvider"]

# InsightFace FaceAnalysis bundle used only as an embedder on aligned crops
INSIGHTFACE_MODEL = os.getenv("INSIGHTFACE_MODEL", "buffalo_l").strip()

# YuNet configuration
YUNET_MODEL_PATH = os.getenv("YUNET_MODEL_PATH", os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx"))
YUNET_INPUT_SIZE = _parse_size_env("YUNET_INPUT_SIZE", (640, 640))
YUNET_SCORE_THRESHOLD = _parse_float_env("YUNET_SCORE_THRESHOLD", 0.7)
YUNET_NMS_THRESHOLD = _parse_float_env("YUNET_NMS_THRESHOLD", 0.3)
YUNET_TOPK = _parse_int_env("YUNET_TOPK", 5000)

# Pipeline logging switch (1=true, 0=false)
LOGGING_ENABLED = os.getenv("LOGGING", "1").strip().lower() in ("1", "true", "yes")
# Embed API specific knobs
EMBED_DET_SCORE_THRESHOLD = _parse_float_env("EMBED_DET_SCORE_THRESHOLD", float(DET_SCORE_THRESHOLD))
EMBED_DEBUG_LOG = os.getenv("EMBED_DEBUG_LOG", "1").strip().lower() in ("1", "true", "yes")

# Unknown faces configuration
UNKNOWN_SAVE_ENABLED = os.getenv("UNKNOWN_SAVE_ENABLED", "1").strip().lower() in ("1", "true", "yes")
UNKNOWN_JSON_ENABLED = os.getenv("UNKNOWN_JSON_ENABLED", "0").strip().lower() in ("1", "true", "yes")  # JSON file storage (legacy)
UNKNOWN_JSON_PATH = os.getenv(
    "UNKNOWN_JSON_PATH",
    os.path.abspath(os.path.join(BASE_DIR, "..", "Frontend", "unknown_faces_org1.json"))
)
UNKNOWN_TOPK = _parse_int_env("UNKNOWN_TOPK", 3)
UNKNOWN_BBOX_IOU_SUPPRESS = _parse_float_env("UNKNOWN_BBOX_IOU_SUPPRESS", 0.90)
UNKNOWN_BBOX_TIME_WINDOW_S = _parse_float_env("UNKNOWN_BBOX_TIME_WINDOW_S", 1.5)
UNKNOWN_EMB_DUP_SIM_THRESHOLD = _parse_float_env("UNKNOWN_EMB_DUP_SIM_THRESHOLD", 0.90)
UNKNOWN_MAX_ITEMS = _parse_int_env("UNKNOWN_MAX_ITEMS", 2000)
UNKNOWN_DEDUP_WINDOW_S = _parse_float_env("UNKNOWN_DEDUP_WINDOW_S", 60.0)  # seconds to keep embeddings in dedup buffer
UNKNOWN_DEDUP_SIM = _parse_float_env("UNKNOWN_DEDUP_SIM", 0.75)  # cosine similarity threshold to treat as same person
UNKNOWN_MIN_DET_SCORE = _parse_float_env("UNKNOWN_MIN_DET_SCORE", 0.80)  # minimum YuNet detection score to save an unknown face

# Minimum interval between saving exit events for the same employee (seconds)
EXIT_MIN_INTERVAL_SECONDS = _parse_float_env("EXIT_MIN_INTERVAL_SECONDS", 300.0)

# Movement log: cooldown to prevent spamming DB with repeated same-direction events
MOVEMENT_LOG_COOLDOWN_S = _parse_float_env("MOVEMENT_LOG_COOLDOWN_S", 60.0)
# Frontend SSE broadcast URL -- backend POSTs here after each movement_log write
MOVEMENT_LOG_BROADCAST_URL = os.getenv("MOVEMENT_LOG_BROADCAST_URL", "https://attendancev2.zainlee.com/api/dashboard/broadcast-refresh")

# Timezone configuration (default: Gulf Standard Time, Asia/Dubai)
TIMEZONE_NAME = os.getenv("TIMEZONE_NAME", "Asia/Dubai").strip()
def _get_tz():
    if ZoneInfo is not None:
        try:
            return ZoneInfo(TIMEZONE_NAME)
        except Exception:
            pass
    # Fallback to fixed +04:00 if tz database unavailable
    return timezone(timedelta(hours=4))

GST_TZ = _get_tz()

# PostgreSQL connection configuration
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "194.233.88.3")
POSTGRES_PORT = _parse_int_env("POSTGRES_PORT", 5432)
POSTGRES_USER = os.getenv("POSTGRES_USER", "attendance_user")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")
POSTGRES_DB = os.getenv("POSTGRES_DB", "attendance_db")
if POSTGRES_PASSWORD == "":
    logging.warning("POSTGRES_PASSWORD is empty; PostgreSQL may reject authentication for user %s@%s", POSTGRES_USER, POSTGRES_HOST)
else:
    logging.info("Using PostgreSQL credentials for user %s on %s:%s (password set)", POSTGRES_USER, POSTGRES_HOST, POSTGRES_PORT)

# S3 storage configuration (iDrive e2)
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "https://s3.ap-southeast-1.idrivee2.com")
S3_REGION = os.getenv("S3_REGION", "ap-southeast-1")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY_ID", "")
S3_SECRET_KEY = os.getenv("S3_SECRET_ACCESS_KEY", "")
S3_BUCKET = os.getenv("S3_BUCKET_NAME", "attendance")

# PostgreSQL connection tuning
DB_CONNECT_TIMEOUT = _parse_int_env("DB_CONNECT_TIMEOUT", 10)
DB_PING_INTERVAL_SECONDS = _parse_float_env("DB_PING_INTERVAL_SECONDS", 60.0)

# DB call retry/backoff tuning
DB_CALL_MAX_RETRIES = _parse_int_env("DB_CALL_MAX_RETRIES", 6)
DB_CALL_BACKOFF_BASE_S = _parse_float_env("DB_CALL_BACKOFF_BASE_S", 0.5)
DB_CALL_BACKOFF_MAX_S = _parse_float_env("DB_CALL_BACKOFF_MAX_S", 8.0)

# Organization and camera metadata
ORGANIZATION_ID = _parse_int_env("ORGANIZATION_ID", 1)
CAMERA_ENTRY_NAME = os.getenv("CAMERA_ENTRY_NAME", "Camera-Entry")
CAMERA_EXIT_NAME = os.getenv("CAMERA_EXIT_NAME", "Camera-Exit")
MOBILE_APP_URL = os.getenv("MOBILE_APP_URL", "")
S3_PHOTO_QUALITY = _parse_int_env("S3_PHOTO_QUALITY", 55)  # JPEG quality for S3 photos (1-100)


# ------------------------- S3 Client -------------------------

_s3_client: Optional[Any] = None
_s3_client_lock = threading.Lock()


def _get_s3_client():
    """Get or create S3 client singleton."""
    global _s3_client
    if _s3_client is not None:
        return _s3_client
    with _s3_client_lock:
        if _s3_client is not None:
            return _s3_client
        try:
            _s3_client = boto3.client(
                's3',
                endpoint_url=S3_ENDPOINT,
                region_name=S3_REGION,
                aws_access_key_id=S3_ACCESS_KEY,
                aws_secret_access_key=S3_SECRET_KEY,
                config=BotoConfig(
                    signature_version='s3v4',
                    retries={
                        'max_attempts': 3,
                        'mode': 'adaptive',
                    },
                    max_pool_connections=10,
                    connect_timeout=5,
                    read_timeout=10,
                )
            )
            logging.info("S3 client initialized: endpoint=%s bucket=%s", S3_ENDPOINT, S3_BUCKET)
            return _s3_client
        except Exception as ex:
            logging.error("Failed to create S3 client: %s", ex)
            return None


def _upload_photo_to_s3(image_bytes: bytes, org_id: int, date_str: str,
                        employee_id: str, photo_type: str, time_str: str) -> Optional[str]:
    """
    Upload a JPEG photo to S3 and return the full URL.
    
    Args:
        image_bytes: Raw JPEG image bytes
        org_id: Organization ID
        date_str: Date string in YYYY-MM-DD format
        employee_id: Employee ID
        photo_type: 'entry' or 'exit'
        time_str: Time string in HHMMSS format
    
    Returns:
        Full S3 URL on success, None on failure
    """
    if not image_bytes:
        return None
    
    s3 = _get_s3_client()
    if s3 is None:
        logging.error("S3 client unavailable, cannot upload photo")
        return None
    
    # Key format: attendance/{org_id}/{date}/{employee_id}/{type}_{time}.jpg
    key = f"attendance/{org_id}/{date_str}/{employee_id}/{photo_type}_{time_str}.jpg"
    
    try:
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=key,
            Body=image_bytes,
            ContentType='image/jpeg'
        )
        # Return the full URL
        url = f"{S3_ENDPOINT}/{S3_BUCKET}/{key}"
        logging.debug("Uploaded photo to S3: %s", url)
        return url
    except Exception as ex:
        logging.error("Failed to upload photo to S3: %s", ex)
        return None


def _upload_unknown_face_to_s3(image_bytes: bytes, org_id: int, date_str: str,
                                face_id: str, image_type: str) -> Optional[str]:
    """
    Upload an unknown face image to S3.
    
    Args:
        image_bytes: Raw JPEG image bytes
        org_id: Organization ID
        date_str: Date string in YYYY-MM-DD format
        face_id: UUID of the unknown face
        image_type: 'crop' or 'bbox'
    
    Returns:
        Full S3 URL on success, None on failure
    """
    if not image_bytes:
        return None
    
    s3 = _get_s3_client()
    if s3 is None:
        logging.error("S3 client unavailable, cannot upload unknown face image")
        return None
    
    # Key format: unknown_faces/{org_id}/{date}/{face_id}_{type}.jpg
    key = f"unknown_faces/{org_id}/{date_str}/{face_id}_{image_type}.jpg"
    
    try:
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=key,
            Body=image_bytes,
            ContentType='image/jpeg'
        )
        url = f"{S3_ENDPOINT}/{S3_BUCKET}/{key}"
        logging.debug("Uploaded unknown face to S3: %s", url)
        return url
    except Exception as ex:
        logging.error("Failed to upload unknown face to S3: %s", ex)
        return None


def _upload_employee_face_to_s3(image_bytes: bytes, org_id: int,
                                 employee_id: str, filename: str) -> Optional[str]:
    """Upload an employee face image to S3.

    Key format: faces/{org_id}/{employee_id}/{filename}
    Returns the full S3 URL on success, None on failure.
    """
    if not image_bytes:
        return None
    s3 = _get_s3_client()
    if s3 is None:
        logging.error("S3 client unavailable, cannot upload employee face")
        return None
    key = f"faces/{org_id}/{employee_id}/{filename}"
    try:
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=key,
            Body=image_bytes,
            ContentType='image/jpeg',
        )
        url = f"{S3_ENDPOINT}/{S3_BUCKET}/{key}"
        logging.debug("Uploaded employee face to S3: %s", url)
        return url
    except Exception as ex:
        logging.error("Failed to upload employee face to S3: %s", ex)
        return None


def _delete_s3_prefix(org_id: int, employee_id: str) -> int:
    """Delete all S3 objects under faces/{org_id}/{employee_id}/. Returns count deleted."""
    s3 = _get_s3_client()
    if s3 is None:
        return 0
    prefix = f"faces/{org_id}/{employee_id}/"
    deleted = 0
    try:
        resp = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=prefix)
        contents = resp.get("Contents", [])
        for obj in contents:
            try:
                s3.delete_object(Bucket=S3_BUCKET, Key=obj["Key"])
                deleted += 1
            except Exception as ex:
                logging.warning("Failed to delete S3 key %s: %s", obj["Key"], ex)
        logging.info("Deleted %d S3 objects under %s", deleted, prefix)
    except Exception as ex:
        logging.warning("Failed to list/delete S3 prefix %s: %s", prefix, ex)
    return deleted


# ---------- Employee face JSON rebuild ----------

def _rebuild_employee_json(organization_id: int = 1) -> Dict[str, Any]:
    """Rebuild employee_face_data JSON from PostgreSQL and return summary.

    This is the logic previously in employee_face_query.py, merged here so
    everything runs inside a single process.
    """
    import ast as _ast

    conn = None
    try:
        conn = psycopg2.connect(
            host=POSTGRES_HOST,
            port=int(POSTGRES_PORT),
            user=POSTGRES_USER,
            password=POSTGRES_PASSWORD,
            database=POSTGRES_DB,
            connect_timeout=int(DB_CONNECT_TIMEOUT),
            cursor_factory=RealDictCursor,
        )
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    e.employee_id,
                    e.employee_name,
                    ef.face_data_id::text AS face_data_id,
                    ef.face_descriptor,
                    (SELECT COUNT(*) FROM employee_faces ef2
                     WHERE ef2.employee_id = e.employee_id) AS total_embeddings
                FROM employees e
                JOIN employee_faces ef ON e.employee_id = ef.employee_id
                WHERE e.organization_id = %s
                  AND e.is_active = true
                ORDER BY e.employee_id, ef.face_data_id
            """, (organization_id,))
            rows = [dict(r) for r in cur.fetchall()]
    except Exception as ex:
        logging.error("rebuild_employee_json: DB query failed: %s", ex)
        return {"ok": False, "error": str(ex)}
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass

    # Keep only the columns we need
    filtered = []
    for r in rows:
        filtered.append({
            "employee_name": r.get("employee_name"),
            "employee_id": r.get("employee_id"),
            "face_data_id": r.get("face_data_id"),
            "total_embeddings": r.get("total_embeddings"),
            "face_descriptor": r.get("face_descriptor"),
        })

    # Normalize face_descriptor: parse stringified arrays, collapse nested lists
    def _parse_array(val):
        if isinstance(val, str):
            s = val.strip()
            if s.startswith("[") and s.endswith("]"):
                try:
                    return json.loads(s)
                except Exception:
                    try:
                        return _ast.literal_eval(s)
                    except Exception:
                        return val
        return val

    def _collapse(val):
        while isinstance(val, list) and len(val) > 0 and isinstance(val[0], list):
            val = val[0]
        return val

    for item in filtered:
        fd = item.get("face_descriptor")
        if fd is not None:
            fd = _parse_array(fd)
            if isinstance(fd, list):
                fd = _collapse(fd)
            item["face_descriptor"] = fd

    # Write JSON
    tmp_path = EMPLOYEE_JSON_PATH + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(filtered, f, ensure_ascii=False, default=str)
        os.replace(tmp_path, EMPLOYEE_JSON_PATH)
        logging.info("rebuild_employee_json: wrote %d rows to %s", len(filtered), EMPLOYEE_JSON_PATH)
    except Exception as ex:
        logging.error("rebuild_employee_json: write failed: %s", ex)
        return {"ok": False, "error": f"write_failed: {ex}"}

    return {"ok": True, "count": len(filtered), "path": EMPLOYEE_JSON_PATH}


def _rebuild_and_reload(organization_id: int = 1) -> Dict[str, Any]:
    """Rebuild employee JSON then immediately reload both recognizers' matrices."""
    result = _rebuild_employee_json(organization_id)
    if result.get("ok"):
        try:
            s1 = recognizer_entry.reload_known()
            s2 = recognizer_exit.reload_known()
            result["reloaded"] = {"entry": s1, "exit": s2}
            logging.info("rebuild_and_reload: matrix reloaded entry=%s exit=%s", s1, s2)
        except Exception as ex:
            logging.error("rebuild_and_reload: reload failed: %s", ex)
            result["reload_error"] = str(ex)
    return result


# ---------- Data augmentation (OpenCV-based, no albumentations dependency) ----------

class DataAugmentor:
    """Apply data augmentation to face images using OpenCV."""

    def __init__(self, num_variations: int = 5) -> None:
        self.num_variations = num_variations

    def augment(self, image: np.ndarray) -> List[Tuple[int, np.ndarray]]:
        """Return list of (variation_index, augmented_image) tuples."""
        results: List[Tuple[int, np.ndarray]] = []
        ops = [
            self._brightness, self._contrast, self._rotation,
            self._color, self._blur,
        ]
        for i, op in enumerate(ops[: self.num_variations]):
            try:
                results.append((i + 1, op(image)))
            except Exception as ex:
                logging.warning("Augmentation %d failed: %s", i + 1, ex)
        return results

    @staticmethod
    def _brightness(img: np.ndarray) -> np.ndarray:
        factor = np.random.uniform(0.8, 1.2)
        return cv2.convertScaleAbs(img, alpha=factor, beta=0)

    @staticmethod
    def _contrast(img: np.ndarray) -> np.ndarray:
        factor = np.random.uniform(0.8, 1.2)
        mean = float(np.mean(img))
        return cv2.convertScaleAbs(img, alpha=factor, beta=(1 - factor) * mean)

    @staticmethod
    def _rotation(img: np.ndarray) -> np.ndarray:
        angle = np.random.uniform(-12, 12)
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _color(img: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + np.random.uniform(-10, 10)) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * np.random.uniform(0.85, 1.15), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    @staticmethod
    def _blur(img: np.ndarray) -> np.ndarray:
        ksize = int(np.random.choice([3, 5]))
        return cv2.GaussianBlur(img, (ksize, ksize), 0)


# ---------- Employee face DB helpers ----------

def _insert_employee_face(employee_id: str, organization_id: int, embedding: list,
                          image_url: str, is_primary: bool, quality_score: float) -> Optional[str]:
    """INSERT a single row into employee_faces. Returns the new face_data_id UUID string or None."""
    face_id = str(uuid.uuid4())
    conn = None
    try:
        conn = psycopg2.connect(
            host=POSTGRES_HOST, port=int(POSTGRES_PORT),
            user=POSTGRES_USER, password=POSTGRES_PASSWORD,
            database=POSTGRES_DB,
            connect_timeout=int(DB_CONNECT_TIMEOUT),
        )
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO employee_faces
                    (face_data_id, employee_id, organization_id, face_descriptor,
                     face_image_url, is_primary, face_quality_score)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (
                face_id, employee_id, organization_id,
                json.dumps(embedding), image_url,
                is_primary, quality_score,
            ))
        return face_id
    except Exception as ex:
        logging.error("_insert_employee_face failed for %s: %s", employee_id, ex)
        return None
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def _delete_employee_faces(employee_id: str, organization_id: int) -> int:
    """DELETE all employee_faces rows for an employee. Returns count deleted."""
    conn = None
    try:
        conn = psycopg2.connect(
            host=POSTGRES_HOST, port=int(POSTGRES_PORT),
            user=POSTGRES_USER, password=POSTGRES_PASSWORD,
            database=POSTGRES_DB,
            connect_timeout=int(DB_CONNECT_TIMEOUT),
        )
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM employee_faces WHERE employee_id = %s AND organization_id = %s",
                (employee_id, organization_id),
            )
            return cur.rowcount
    except Exception as ex:
        logging.error("_delete_employee_faces failed for %s: %s", employee_id, ex)
        return 0
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def _fetch_unknown_face(unknown_face_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a single unknown face record by ID. Returns dict or None."""
    conn = None
    try:
        conn = psycopg2.connect(
            host=POSTGRES_HOST, port=int(POSTGRES_PORT),
            user=POSTGRES_USER, password=POSTGRES_PASSWORD,
            database=POSTGRES_DB,
            connect_timeout=int(DB_CONNECT_TIMEOUT),
            cursor_factory=RealDictCursor,
        )
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, organization_id, embedding, bbox_image_url, det_score FROM unknown_faces WHERE id = %s",
                (unknown_face_id,),
            )
            row = cur.fetchone()
            return dict(row) if row else None
    except Exception as ex:
        logging.error("_fetch_unknown_face failed for %s: %s", unknown_face_id, ex)
        return None
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def _delete_unknown_face_row(unknown_face_id: str) -> bool:
    """DELETE a single unknown_faces row by ID."""
    conn = None
    try:
        conn = psycopg2.connect(
            host=POSTGRES_HOST, port=int(POSTGRES_PORT),
            user=POSTGRES_USER, password=POSTGRES_PASSWORD,
            database=POSTGRES_DB,
            connect_timeout=int(DB_CONNECT_TIMEOUT),
        )
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("DELETE FROM unknown_faces WHERE id = %s", (unknown_face_id,))
            return cur.rowcount > 0
    except Exception as ex:
        logging.error("_delete_unknown_face_row failed for %s: %s", unknown_face_id, ex)
        return False
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


# ---------- Core registration pipeline ----------

_augmentor = DataAugmentor(num_variations=5)


def _process_face_registration(image_data: str, employee_id: str,
                                organization_id: int) -> Dict[str, Any]:
    """Full face registration pipeline: detect, align, embed, augment, upload, insert.

    Returns a result dict with ok, image URLs, embedding count, etc.
    """
    # 1. Decode image
    img = _decode_image_from_data_url(image_data)
    if img is None:
        return {"ok": False, "error": "invalid_image_data"}

    # 2. Detect face
    det = _get_yunet()
    if det is None:
        return {"ok": False, "error": "detector_unavailable"}

    resized, scale, pad_x, pad_y = _letterbox_resize(img, YUNET_INPUT_SIZE)
    _, faces = det.detect(resized)
    if faces is None or len(faces) == 0:
        return {"ok": False, "error": "no_face_detected"}

    faces = sorted(list(faces), key=lambda f: float(f[14]), reverse=True)
    f = faces[0]
    det_score = float(f[14])
    if det_score < float(EMBED_DET_SCORE_THRESHOLD):
        return {"ok": False, "error": "low_detection_score", "det_score": det_score}

    # 3. Parse landmarks and align
    r_eye = (float(f[4]), float(f[5]))
    l_eye = (float(f[6]), float(f[7]))
    nose = (float(f[8]), float(f[9]))
    r_m = (float(f[10]), float(f[11]))
    l_m = (float(f[12]), float(f[13]))
    landmarks5 = np.array([
        _map_point_to_original(r_eye[0], r_eye[1], scale, pad_x, pad_y),
        _map_point_to_original(l_eye[0], l_eye[1], scale, pad_x, pad_y),
        _map_point_to_original(nose[0], nose[1], scale, pad_x, pad_y),
        _map_point_to_original(r_m[0], r_m[1], scale, pad_x, pad_y),
        _map_point_to_original(l_m[0], l_m[1], scale, pad_x, pad_y),
    ], dtype=np.float32)

    try:
        from insightface.utils import face_align
        aligned = face_align.norm_crop(img, landmarks5, image_size=112)
    except Exception as ex:
        return {"ok": False, "error": f"alignment_failed: {ex}"}

    # 4. Get embedder
    embedder = _get_embedder()
    if embedder is None:
        return {"ok": False, "error": "embedder_unavailable"}

    # 5. Generate primary embedding (from aligned 112x112 crop -- same as camera pipeline)
    primary_emb = _get_embedding_direct_api(aligned)
    if primary_emb is None:
        return {"ok": False, "error": "embedding_failed"}
    primary_emb_list = [float(x) for x in primary_emb.tolist()]

    # 6. Encode the FULL original image for S3 storage (not the tiny 112x112 crop)
    ok_enc, primary_jpg = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok_enc:
        return {"ok": False, "error": "encode_failed"}
    primary_bytes = primary_jpg.tobytes()

    # 7. Upload primary full image to S3
    primary_url = _upload_employee_face_to_s3(primary_bytes, organization_id, employee_id, "FACE-0.jpg")
    if not primary_url:
        return {"ok": False, "error": "s3_upload_failed"}

    # 8. Insert primary into DB
    p_id = _insert_employee_face(employee_id, organization_id, primary_emb_list,
                                  primary_url, True, det_score)
    if not p_id:
        return {"ok": False, "error": "db_insert_failed"}

    augmented_urls = []
    inserted_count = 1  # primary already inserted

    # 9. Augment the FULL image, extract embeddings from aligned augmented crops, upload full augmented images
    aug_results = _augmentor.augment(img)
    for var_idx, aug_full_img in aug_results:
        # Detect face in the augmented full image to get new landmarks
        aug_resized, aug_scale, aug_pad_x, aug_pad_y = _letterbox_resize(aug_full_img, YUNET_INPUT_SIZE)
        _, aug_faces = det.detect(aug_resized)
        if aug_faces is None or len(aug_faces) == 0:
            logging.warning("register: no face detected in augmentation %d for %s, skipping", var_idx, employee_id)
            continue
        aug_faces = sorted(list(aug_faces), key=lambda af: float(af[14]), reverse=True)
        af = aug_faces[0]
        if float(af[14]) < float(EMBED_DET_SCORE_THRESHOLD):
            logging.warning("register: augmentation %d low score %.3f for %s, skipping", var_idx, float(af[14]), employee_id)
            continue

        # Parse landmarks for augmented image
        aug_lm5 = np.array([
            _map_point_to_original(float(af[4]), float(af[5]), aug_scale, aug_pad_x, aug_pad_y),
            _map_point_to_original(float(af[6]), float(af[7]), aug_scale, aug_pad_x, aug_pad_y),
            _map_point_to_original(float(af[8]), float(af[9]), aug_scale, aug_pad_x, aug_pad_y),
            _map_point_to_original(float(af[10]), float(af[11]), aug_scale, aug_pad_x, aug_pad_y),
            _map_point_to_original(float(af[12]), float(af[13]), aug_scale, aug_pad_x, aug_pad_y),
        ], dtype=np.float32)

        # Align augmented face for embedding extraction
        try:
            aug_aligned = face_align.norm_crop(aug_full_img, aug_lm5, image_size=112)
        except Exception:
            logging.warning("register: augmentation %d alignment failed for %s, skipping", var_idx, employee_id)
            continue

        aug_emb = _get_embedding_direct_api(aug_aligned)
        if aug_emb is None:
            logging.warning("register: augmentation %d embedding failed for %s", var_idx, employee_id)
            continue
        aug_emb_list = [float(x) for x in aug_emb.tolist()]

        # Encode the FULL augmented image for S3
        ok_ae, aug_jpg = cv2.imencode('.jpg', aug_full_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok_ae:
            continue
        aug_bytes = aug_jpg.tobytes()

        aug_filename = f"aug_{var_idx}.jpg"
        aug_url = _upload_employee_face_to_s3(aug_bytes, organization_id, employee_id, aug_filename)
        if not aug_url:
            continue

        a_id = _insert_employee_face(employee_id, organization_id, aug_emb_list,
                                      aug_url, False, det_score)
        if a_id:
            augmented_urls.append(aug_url)
            inserted_count += 1

    # 10. Rebuild JSON + reload matrix
    rebuild_result = _rebuild_and_reload(organization_id)

    return {
        "ok": True,
        "employee_id": employee_id,
        "embeddings_count": inserted_count,
        "primary_image_url": primary_url,
        "augmented_image_urls": augmented_urls,
        "rebuild": rebuild_result,
    }


# ------------------------- Helpers -------------------------

def _get_pipeline_logger() -> logging.Logger:
    """Return a logger for pipeline timing/debug (controlled by LOGGING_ENABLED)."""
    lg = logging.getLogger("face_pipeline")
    if not lg.handlers:
        try:
            h = logging.StreamHandler(stream=sys.stdout)
            fmt = logging.Formatter("%(asctime)s [%(name)s] %(message)s")
            h.setFormatter(fmt)
            lg.addHandler(h)
        except Exception:
            pass
    try:
        lg.setLevel(logging.INFO if LOGGING_ENABLED else logging.WARNING)
        lg.propagate = False
    except Exception:
        pass
    return lg


class PipelineTimer:
    """
    Lightweight timing tracker for face recognition pipeline.
    Tracks timing of each stage and produces a summary log.
    
    Usage:
        timer = PipelineTimer("entry", frame_num=123)
        timer.mark("capture")
        # ... do detection ...
        timer.mark("detection")
        # ... do embedding ...
        timer.mark("embedding")
        timer.log_summary()  # outputs single line with all timings
    """
    __slots__ = ('role', 'frame_num', '_start', '_marks', '_logger', '_enabled')
    
    def __init__(self, role: str, frame_num: int = 0):
        self.role = role
        self.frame_num = frame_num
        self._start = time.perf_counter()
        self._marks: List[Tuple[str, float]] = []
        self._logger = _get_pipeline_logger()
        self._enabled = LOGGING_ENABLED
    
    def mark(self, stage: str) -> float:
        """Mark completion of a stage. Returns elapsed ms since last mark (or start)."""
        now = time.perf_counter()
        last = self._marks[-1][1] if self._marks else self._start
        elapsed_ms = (now - last) * 1000.0
        self._marks.append((stage, now))
        return elapsed_ms
    
    def get_stage_ms(self, stage: str) -> float:
        """Get duration of a specific stage in ms."""
        prev_time = self._start
        for name, ts in self._marks:
            if name == stage:
                return (ts - prev_time) * 1000.0
            prev_time = ts
        return 0.0
    
    def total_ms(self) -> float:
        """Get total elapsed time in ms."""
        if not self._marks:
            return (time.perf_counter() - self._start) * 1000.0
        return (self._marks[-1][1] - self._start) * 1000.0
    
    def log(self, msg: str, *args) -> None:
        """Log a message if logging is enabled."""
        if self._enabled:
            try:
                self._logger.info(f"[{self.role}] {msg}", *args)
            except Exception:
                pass
    
    def log_summary(self, faces_detected: int = 0, faces_recognized: int = 0, 
                    faces_unknown: int = 0, extra: str = "") -> None:
        """Log a single-line summary of pipeline timing."""
        if not self._enabled:
            return
        try:
            parts = []
            prev_time = self._start
            for name, ts in self._marks:
                ms = (ts - prev_time) * 1000.0
                parts.append(f"{name}={ms:.1f}ms")
                prev_time = ts
            
            total = self.total_ms()
            timing_str = " ".join(parts)
            
            summary = (
                f"[{self.role}] frame={self.frame_num} | "
                f"det={faces_detected} rec={faces_recognized} unk={faces_unknown} | "
                f"{timing_str} | total={total:.1f}ms"
            )
            if extra:
                summary += f" | {extra}"
            
            # Only log when faces are detected to reduce log volume
            if faces_detected > 0:
                self._logger.info(summary)
        except Exception:
            pass
    
    def log_face(self, face_idx: int, stage: str, detail: str) -> None:
        """Log per-face detail (only when verbose logging needed)."""
        if self._enabled:
            try:
                self._logger.info(f"[{self.role}][face{face_idx}] {stage}: {detail}")
            except Exception:
                pass

def _letterbox_resize(img: Any, target_wh: Tuple[int, int]) -> Tuple[Any, float, int, int]:
    try:
        h, w = img.shape[:2]
        tw = int(target_wh[0])
        th = int(target_wh[1])
        if w == tw and h == th:
            return img, 1.0, 0, 0
        scale = min(tw / float(w), th / float(h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(
            img,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
        canvas = np.zeros((th, tw, 3), dtype=resized.dtype)
        pad_x = (tw - new_w) // 2
        pad_y = (th - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        return canvas, float(scale), int(pad_x), int(pad_y)
    except Exception:
        fallback = cv2.resize(img, (int(target_wh[0]), int(target_wh[1])), interpolation=cv2.INTER_AREA)
        return fallback, 0.0, 0, 0


def _map_point_to_original(px: float, py: float, scale: float, pad_x: int, pad_y: int) -> Tuple[int, int]:
    x = (float(px) - float(pad_x)) / float(scale) if scale > 0 else float(px)
    y = (float(py) - float(pad_y)) / float(scale) if scale > 0 else float(py)
    return int(round(x)), int(round(y))


def _map_bbox_to_original(x: float, y: float, w: float, h: float, scale: float, pad_x: int, pad_y: int) -> Tuple[int, int, int, int]:
    x1 = (float(x) - float(pad_x)) / float(scale) if scale > 0 else float(x)
    y1 = (float(y) - float(pad_y)) / float(scale) if scale > 0 else float(y)
    x2 = (float(x + w) - float(pad_x)) / float(scale) if scale > 0 else float(x + w)
    y2 = (float(y + h) - float(pad_y)) / float(scale) if scale > 0 else float(y + h)
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


# ---------- Unknown faces helpers ----------
def _bbox_iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    try:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        iw = max(0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0, min(ay2, by2) - max(ay1, by1))
        inter = iw * ih
        if inter <= 0:
            return 0.0
        aa = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        ba = max(0, bx2 - bx1) * max(0, by2 - by1)
        denom = float(aa + ba - inter)
        return float(inter) / denom if denom > 0 else 0.0
    except Exception:
        return 0.0


def _encode_jpeg_data_url(img: np.ndarray, quality: int = 80) -> Optional[str]:
    try:
        ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return None
        b64 = base64.b64encode(enc.tobytes()).decode('ascii')
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    try:
        a = np.asarray(a, dtype=np.float32).reshape(-1)
        b = np.asarray(b, dtype=np.float32).reshape(-1)
        if a.shape[0] != b.shape[0]:
            return 0.0
        return float(np.dot(a, b))
    except Exception:
        return 0.0


# ---------- Unknown face deduplication buffer ----------
class UnknownFaceDeduplicator:
    """In-memory ring buffer of recent unknown-face embeddings.

    Before saving a new unknown face, call ``check(emb, det_score, ts)``
    which returns ``(is_new, replaced_id)``.

    * *is_new=True*  -- this face is new; save it normally.
    * *is_new=False, replaced_id=None* -- duplicate with a lower quality
      detection than what we already have; skip saving entirely.
    * *is_new=False, replaced_id=<uuid>* -- duplicate but this detection is
      higher quality; the caller should save it and delete the old record
      with ``replaced_id`` from the DB / S3.
    """

    def __init__(self, sim_threshold: float, window_s: float) -> None:
        self._sim_thr = float(sim_threshold)
        self._window_s = float(window_s)
        self._lock = threading.Lock()
        # list of (embedding_np, det_score, timestamp, face_id)
        self._buf: list = []

    def _prune(self, now: float) -> None:
        """Remove entries older than the time window."""
        cutoff = now - self._window_s
        self._buf = [e for e in self._buf if e[2] >= cutoff]

    def check(self, emb: np.ndarray, det_score: float, ts: float, face_id: str):
        """Check if this unknown face is a duplicate of a recent one.

        Returns (is_new: bool, replaced_id: str | None)
        """
        vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(vec)
        if norm < 1e-9:
            return (True, None)
        vec = vec / norm

        with self._lock:
            self._prune(ts)

            best_idx = -1
            best_sim = -1.0
            for i, (buf_emb, buf_score, buf_ts, buf_id) in enumerate(self._buf):
                sim = float(np.dot(vec, buf_emb))
                if sim > best_sim:
                    best_sim = sim
                    best_idx = i

            if best_sim >= self._sim_thr and best_idx >= 0:
                # Duplicate detected
                buf_emb, buf_score, buf_ts, buf_id = self._buf[best_idx]
                if det_score > buf_score:
                    # New detection is better quality -- replace in buffer
                    self._buf[best_idx] = (vec, det_score, ts, face_id)
                    return (False, buf_id)  # caller should save new, delete old
                else:
                    # Existing detection is better or equal -- skip
                    return (False, None)

            # Genuinely new unknown face -- add to buffer
            self._buf.append((vec, det_score, ts, face_id))
            return (True, None)


# ---------- Unknown faces JSON store ----------
class UnknownFaceStore:
    def __init__(self, path: str, sim_threshold: float, max_items: int) -> None:
        self.path = path
        self.sim_threshold = float(sim_threshold)
        self.max_items = int(max_items)
        self._lock = threading.RLock()
        try:
            d = os.path.dirname(self.path)
            if d and not os.path.exists(d):
                os.makedirs(d, exist_ok=True)
            if not os.path.exists(self.path):
                with open(self.path, "w", encoding="utf-8") as f:
                    json.dump([], f)
        except Exception:
            pass

    def _load(self) -> List[Dict[str, Any]]:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save(self, items: List[Dict[str, Any]]) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    def add(self, item: Dict[str, Any]) -> Tuple[bool, str]:
        # Append-only: no dedup here; frontend handles duplicate processing
        emb = np.asarray(item.get("embedding", []), dtype=np.float32).reshape(-1)
        if emb.size == 0:
            return (False, "no_embedding")
        with self._lock:
            items = self._load()
            items.append(item)
            if len(items) > self.max_items:
                items = items[-self.max_items:]
            self._save(items)
            return (True, "saved")


# ---------- Unknown faces PostgreSQL/S3 store ----------
class UnknownFaceDBClient:
    """PostgreSQL client for unknown faces with S3 image storage."""
    
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._conn: Optional[Any] = None
        self._last_ping_ts: float = 0.0
        # Background job processing
        self._job_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=_parse_int_env("UNKNOWN_JOB_QUEUE_MAX", 1000))
        self._worker_stop = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._connect()
    
    def _connect(self) -> None:
        """Establish connection to PostgreSQL database."""
        with self._lock:
            try:
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                self._conn = psycopg2.connect(
                    host=POSTGRES_HOST,
                    port=int(POSTGRES_PORT),
                    user=POSTGRES_USER,
                    password=POSTGRES_PASSWORD,
                    database=POSTGRES_DB,
                    connect_timeout=int(DB_CONNECT_TIMEOUT),
                    cursor_factory=RealDictCursor,
                )
                self._conn.autocommit = True
                logging.info("UnknownFaceDBClient connected to PostgreSQL")
            except Exception as ex:
                logging.error("UnknownFaceDBClient PostgreSQL connection failed: %s", ex)
                self._conn = None
    
    def _ensure(self) -> bool:
        """Ensure database connection is available."""
        if self._conn is None:
            self._connect()
        else:
            self._ping_if_needed()
        return self._conn is not None
    
    def _ping_if_needed(self) -> None:
        """Ping database to keep connection alive."""
        try:
            now = time.time()
            if (now - float(self._last_ping_ts or 0.0)) < float(DB_PING_INTERVAL_SECONDS):
                return
            with self._lock:
                if self._conn is not None:
                    try:
                        with self._conn.cursor() as cur:
                            cur.execute("SELECT 1")
                        self._last_ping_ts = now
                    except Exception as ex:
                        logging.warning("UnknownFaceDBClient ping failed, reconnecting: %s", ex)
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
            if self._conn is None:
                self._connect()
        except Exception:
            pass
    
    def _should_reconnect(self, ex: Exception) -> bool:
        """Check if we should reconnect based on the exception."""
        msg = str(ex).lower()
        if isinstance(ex, (psycopg2.OperationalError, psycopg2.InterfaceError)):
            return True
        if "connection" in msg or "closed" in msg or "timeout" in msg:
            return True
        return False
    
    def _safe_execute(self, sql: str, params: Tuple[Any, ...] = ()) -> bool:
        """Execute a SQL query with retry logic."""
        if not self._ensure():
            return False
        attempts = int(DB_CALL_MAX_RETRIES) + 1
        for attempt in range(attempts):
            try:
                with self._lock:
                    with self._conn.cursor() as cur:
                        cur.execute(sql, params)
                        return True
            except Exception as ex:
                will_reconnect = self._should_reconnect(ex)
                if will_reconnect:
                    logging.warning("UnknownFaceDBClient SQL error (attempt %d/%d), reconnecting: %s", 
                                    attempt + 1, attempts, ex)
                    self._connect()
                else:
                    logging.error("UnknownFaceDBClient SQL failed (attempt %d/%d): %s", 
                                  attempt + 1, attempts, ex)
                if attempt >= attempts - 1:
                    return False
                delay = float(DB_CALL_BACKOFF_BASE_S) * (2.0 ** float(attempt))
                if delay > float(DB_CALL_BACKOFF_MAX_S):
                    delay = float(DB_CALL_BACKOFF_MAX_S)
                try:
                    time.sleep(delay)
                except Exception:
                    pass
                self._ensure()
        return False
    
    def start(self) -> None:
        """Start background worker thread."""
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_stop.clear()
            self._worker_thread = threading.Thread(target=self._worker_loop, name="unknown-face-db-writer", daemon=True)
            self._worker_thread.start()
    
    def stop(self) -> None:
        """Stop background worker thread."""
        try:
            self._worker_stop.set()
            if self._worker_thread is not None:
                self._worker_thread.join(timeout=2.0)
        except Exception:
            pass
    
    def _worker_loop(self) -> None:
        """Background loop to process unknown face jobs."""
        while not self._worker_stop.is_set():
            try:
                job = self._job_queue.get(timeout=0.5)
            except Exception:
                continue
            try:
                if "_delete_id" in job:
                    self.delete_by_id(job["_delete_id"])
                else:
                    self._save_unknown_impl(job)
                    # Pace S3 uploads to avoid overwhelming iDrive e2
                    time.sleep(0.15)
            except Exception as ex:
                logging.exception("UnknownFaceDBClient worker error: %s", ex)
            finally:
                try:
                    self._job_queue.task_done()
                except Exception:
                    pass
    
    def add(self, item: Dict[str, Any], crop_bytes: Optional[bytes] = None, 
            bbox_bytes: Optional[bytes] = None) -> Tuple[bool, str]:
        """
        Enqueue unknown face save to background worker.
        
        Args:
            item: Dictionary with face data (id, ts, role, etc.)
            crop_bytes: JPEG bytes of aligned/cropped face
            bbox_bytes: JPEG bytes of bounding box crop
        
        Returns:
            Tuple of (success, reason)
        """
        emb = np.asarray(item.get("embedding", []), dtype=np.float32).reshape(-1)
        if emb.size == 0:
            return (False, "no_embedding")
        
        job = {
            "item": item,
            "crop_bytes": crop_bytes,
            "bbox_bytes": bbox_bytes,
        }
        
        try:
            self._job_queue.put_nowait(job)
            logging.debug("enqueue:unknown_face %s", item.get("id", "?"))
            return (True, "queued")
        except queue.Full:
            logging.warning("Unknown face job queue full, dropping face %s", item.get("id", "?"))
            return (False, "queue_full")
    
    def _save_unknown_impl(self, job: Dict[str, Any]) -> bool:
        """Save unknown face to PostgreSQL with images to S3."""
        item = job.get("item", {})
        crop_bytes = job.get("crop_bytes")
        bbox_bytes = job.get("bbox_bytes")
        
        face_id = item.get("id")
        if not face_id:
            face_id = str(uuid.uuid4())
        
        ts = item.get("ts", time.time())
        detected_at = datetime.fromtimestamp(ts, tz=GST_TZ)
        date_str = detected_at.strftime('%Y-%m-%d')
        org_id = int(item.get("organization_id", ORGANIZATION_ID))
        
        # Upload images to S3
        crop_url: Optional[str] = None
        bbox_url: Optional[str] = None
        
        if crop_bytes:
            crop_url = _upload_unknown_face_to_s3(crop_bytes, org_id, date_str, face_id, 'crop')
        if bbox_bytes:
            bbox_url = _upload_unknown_face_to_s3(bbox_bytes, org_id, date_str, face_id, 'bbox')
        
        # Prepare data for insertion
        role = str(item.get("role", "entry"))
        camera_name = str(item.get("camera_name", ""))
        bbox_xyxy = item.get("bbox_xyxy", [0, 0, 0, 0])
        det_score = float(item.get("det_score", 0.0))
        best_sim = float(item.get("best_sim", 0.0))
        known_topk = item.get("known_topk", [])
        embedding = item.get("embedding", [])
        source = str(item.get("source", "cpu_yunet"))
        
        sql = """
            INSERT INTO unknown_faces (
                id, organization_id, detected_at, role, camera_name,
                bbox_xyxy, det_score, best_sim, known_topk, embedding,
                crop_image_url, bbox_image_url, source
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        
        ok = self._safe_execute(sql, (
            face_id, org_id, detected_at, role, camera_name,
            bbox_xyxy, det_score, best_sim,
            json.dumps(known_topk), json.dumps(embedding),
            crop_url, bbox_url, source
        ))
        
        if ok:
            logging.info("save_unknown_face: saved %s to DB", face_id)
            return True
        logging.error("save_unknown_face: failed to save %s", face_id)
        return False

    def delete_by_id(self, face_id: str) -> bool:
        """Delete an unknown face record by ID (and its S3 images)."""
        if not face_id:
            return False
        # First fetch the image URLs so we can clean up S3
        try:
            if self._ensure():
                with self._lock:
                    with self._conn.cursor() as cur:
                        cur.execute(
                            "SELECT crop_image_url, bbox_image_url FROM unknown_faces WHERE id = %s",
                            (face_id,),
                        )
                        row = cur.fetchone()
        except Exception:
            row = None

        # Delete S3 objects
        if row:
            for url in (row.get("crop_image_url"), row.get("bbox_image_url")):
                if url:
                    try:
                        # URL format: {endpoint}/{bucket}/{key}
                        # Extract key after bucket name
                        idx = url.find(S3_BUCKET + "/")
                        if idx >= 0:
                            key = url[idx + len(S3_BUCKET) + 1:]
                            s3 = _get_s3_client()
                            if s3:
                                s3.delete_object(Bucket=S3_BUCKET, Key=key)
                                logging.debug("Deleted S3 object: %s", key)
                    except Exception as ex:
                        logging.warning("Failed to delete S3 object for %s: %s", face_id, ex)

        # Delete DB row
        ok = self._safe_execute("DELETE FROM unknown_faces WHERE id = %s", (face_id,))
        if ok:
            logging.info("Deleted replaced unknown face %s from DB", face_id)
        return ok

    def enqueue_delete(self, face_id: str) -> None:
        """Enqueue a delete job for background processing."""
        try:
            self._job_queue.put_nowait({"_delete_id": face_id})
        except queue.Full:
            logging.warning("Unknown face job queue full, cannot enqueue delete for %s", face_id)


# ------------------------- Face Recognizer (YuNet + InsightFace embed) -------------------------


class FaceRecognizerYuNet:
    def __init__(self, rtsp_url: str, role: str, on_recognized: Callable[[str, float, float, str, bytes | None], None] | None = None) -> None:
        self.rtsp_url = rtsp_url
        self.role = role  # "entry" or "exit"
        self._on_recognized = on_recognized
        self.sim_threshold = float(FACE_SIM_THRESHOLD)
        self.frame_stride = max(1, int(FRAME_STRIDE))
        self.max_faces = max(1, int(MAX_FACES))

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._ema_fps: float = 0.0
        self._ema_alpha: float = 0.1

        self._known_names: List[str] = []
        self._known_matrix: np.ndarray | None = None  # shape (N, D), L2-normalized
        self._embed_dim: int | None = None
        
        # Recognition model for direct embedding (set by _get_embedder)
        self._rec_model: Any = None

        self._lock = threading.RLock()

        # Stream health
        self._stream_up: bool = False
        self._last_frame_ts: float = 0.0
        self._last_error: Optional[str] = None

        # YuNet detector
        self._yunet = self._create_yunet_detector()

        self._reload_known_embeddings()

        # Unknown suppression state
        self._last_unknown_bbox: Optional[Tuple[int, int, int, int]] = None
        self._last_unknown_ts: float = 0.0

        # Frame queue and capture thread (optional)
        self._use_frame_queue: bool = bool(FRAME_QUEUE_ENABLED)
        if self._use_frame_queue:
            try:
                maxsize = int(FRAME_QUEUE_MAX)
            except Exception:
                maxsize = 0
            self._frame_queue: queue.Queue | None = queue.Queue(maxsize=max(0, maxsize)) if maxsize > 0 else queue.Queue()
        else:
            self._frame_queue = None
        self._cap_thread: threading.Thread | None = None
        self._cap_stop = threading.Event()


    def _open_capture(self, url: Optional[str] = None) -> Optional[cv2.VideoCapture]:
        """Open RTSP capture preferring FFmpeg backend with low-latency options.
        Returns an opened VideoCapture or None.
        """
        url = url or self.rtsp_url
        apis: List[int] = []
        try:
            apis.append(int(getattr(cv2, 'CAP_FFMPEG', 1900)))
        except Exception:
            pass
        apis.append(0)  # default backend fallback
        for api in apis:
            cap = None
            try:
                cap = cv2.VideoCapture(url, api)
            except Exception:
                try:
                    cap = cv2.VideoCapture(url)
                except Exception:
                    cap = None
            if cap is None:
                continue
            try:
                # Smaller internal buffer to avoid stale frames
                cap.set(getattr(cv2, 'CAP_PROP_BUFFERSIZE', 38), 1)
                # Try to reduce latency further
                cap.set(getattr(cv2, 'CAP_PROP_FRAME_WIDTH', 3), 0)
                cap.set(getattr(cv2, 'CAP_PROP_FRAME_HEIGHT', 4), 0)
            except Exception:
                pass
            if cap.isOpened():
                return cap
            try:
                cap.release()
            except Exception:
                pass
        return None

    # ---------- public API ----------
    def start(self) -> None:
        # Start capture thread first if using frame queueing
        if self._use_frame_queue and (self._cap_thread is None or not self._cap_thread.is_alive()):
            self._cap_stop.clear()
            self._cap_thread = threading.Thread(target=self._capture_loop, name=f"cap-reader-{self.role}", daemon=True)
            self._cap_thread.start()
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="face-recognizer-yunet-loop-cpu", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        if self._use_frame_queue and self._cap_thread:
            self._cap_stop.set()
            self._cap_thread.join(timeout=3)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            now_ts = time.time()
            age = (now_ts - float(self._last_frame_ts)) if self._last_frame_ts > 0 else None
            return {
                "rtsp_url": self.rtsp_url,
                "role": self.role,
                "threshold": self.sim_threshold,
                "detector": f"YuNet {int(YUNET_INPUT_SIZE[0])}x{int(YUNET_INPUT_SIZE[1])}",
                "det_score_threshold": float(DET_SCORE_THRESHOLD),
                "frame_stride": self.frame_stride,
                "max_faces": self.max_faces,
                "fps": self._ema_fps,
                "known_count": int(self._known_matrix.shape[0]) if isinstance(self._known_matrix, np.ndarray) else 0,
                "embed_dim": int(self._embed_dim or 0),
                "stream_up": bool(self._stream_up),
                "last_frame_ts": float(self._last_frame_ts or 0.0),
                "last_frame_age_s": (float(age) if age is not None else None),
                "last_error": self._last_error,
                "frame_queue_enabled": bool(self._use_frame_queue),
                "frame_queue_size": (int(self._frame_queue.qsize()) if self._frame_queue is not None else 0),
                "frame_queue_max": int(FRAME_QUEUE_MAX),
            }

    def reload_known(self) -> Dict[str, Any]:
        self._reload_known_embeddings()
        return {"ok": True, "known_count": len(self._known_names)}

    def list_known(self) -> List[Dict[str, Any]]:
        with self._lock:
            counts: Dict[str, int] = {}
            for n in self._known_names:
                counts[n] = counts.get(n, 0) + 1
            return [{"name": k, "count": v} for k, v in sorted(counts.items())]

    # ---------- internal helpers ----------
    def _create_yunet_detector(self):
        try:
            # See OpenCV YuNet API: FaceDetectorYN.create(...)
            backend_id = int(getattr(cv2.dnn, "DNN_BACKEND_DEFAULT", 0))
            target_id = int(getattr(cv2.dnn, "DNN_TARGET_CPU", 0))
            det = cv2.FaceDetectorYN.create(
                YUNET_MODEL_PATH,
                "",
                (int(YUNET_INPUT_SIZE[0]), int(YUNET_INPUT_SIZE[1])),
                float(YUNET_SCORE_THRESHOLD),
                float(YUNET_NMS_THRESHOLD),
                int(YUNET_TOPK),
                backend_id,
                target_id,
            )
            det.setInputSize((int(YUNET_INPUT_SIZE[0]), int(YUNET_INPUT_SIZE[1])))
            logging.info("YuNet loaded: %s @ %dx%d", YUNET_MODEL_PATH, int(YUNET_INPUT_SIZE[0]), int(YUNET_INPUT_SIZE[1]))
            return det
        except Exception as ex:
            logging.error("Failed to create YuNet detector: %s", ex)
            return None

    def _capture_loop(self) -> None:
        """Continuously read frames and enqueue to RAM queue.
        Honors FRAME_QUEUE_POLICY: block | drop_oldest | drop_newest.
        """
        if not self._use_frame_queue or self._frame_queue is None:
            return
        plog = _get_pipeline_logger()
        cap: cv2.VideoCapture | None = None
        backoff_s = 2.0
        last_reconnect = 0.0
        consecutive_read_failures = 0
        last_down_log = 0.0
        while not self._cap_stop.is_set():
            try:
                if cap is None or not cap.isOpened():
                    now = time.time()
                    if now - last_reconnect < backoff_s:
                        time.sleep(0.05)
                        continue
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                    try:
                        plog.info("capture[%s]: opening %s", self.role, self.rtsp_url)
                    except Exception:
                        pass
                    cap = self._open_capture(self.rtsp_url)
                    last_reconnect = now
                    time.sleep(0.2)
                    if cap is None or not cap.isOpened():
                        with self._lock:
                            self._stream_up = False
                            self._last_error = "capture not opened"
                        continue

                ok, frame = cap.read()
                if not ok or frame is None:
                    consecutive_read_failures += 1
                    if consecutive_read_failures >= 30:
                        with self._lock:
                            self._stream_up = False
                            if self._last_error is None:
                                self._last_error = "no frames from source"
                        now_log = time.time()
                        if (now_log - last_down_log) >= 5.0:
                            try:
                                plog.info("capture[%s]: no frames (failures=%d) -> stream DOWN", self.role, int(consecutive_read_failures))
                            except Exception:
                                pass
                            last_down_log = now_log
                    if consecutive_read_failures in (60, 150, 300) or (consecutive_read_failures > 0 and (consecutive_read_failures % 500 == 0)):
                        try:
                            if cap is not None:
                                cap.release()
                        except Exception:
                            pass
                        cap = None
                        last_reconnect = 0.0
                        time.sleep(0.2)
                        continue
                    time.sleep(0.01)
                    continue

                consecutive_read_failures = 0
                with self._lock:
                    self._stream_up = True
                    self._last_error = None

                try:
                    if FRAME_QUEUE_POLICY == "drop_oldest" and self._frame_queue.full():
                        try:
                            _ = self._frame_queue.get_nowait()
                        except Exception:
                            pass
                        self._frame_queue.put_nowait(frame)
                    elif FRAME_QUEUE_POLICY == "drop_newest" and self._frame_queue.full():
                        # drop incoming frame
                        pass
                    else:
                        # block until space (for unbounded, this never blocks)
                        self._frame_queue.put(frame, timeout=0.5)
                except Exception:
                    # On any queue error, small backoff
                    time.sleep(0.005)
                    continue
            except Exception:
                time.sleep(0.02)
                continue

        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass

    def _reload_known_embeddings(self) -> None:
        path = EMPLOYEE_JSON_PATH
        if not os.path.exists(path):
            logging.warning("Employee JSON not found: %s", path)
            with self._lock:
                self._known_names = []
                self._known_matrix = None
                self._embed_dim = None
            return

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as ex:
            logging.exception("Failed to read employee JSON: %s", ex)
            with self._lock:
                self._known_names = []
                self._known_matrix = None
                self._embed_dim = None
            return

        pairs: List[Tuple[str, np.ndarray]] = self._extract_name_embedding_pairs(data)
        if len(pairs) == 0:
            logging.warning("No embeddings parsed from %s", path)
            with self._lock:
                self._known_names = []
                self._known_matrix = None
                self._embed_dim = None
            return

        names: List[str] = []
        vecs: List[np.ndarray] = []
        for name, vec in pairs:
            v = np.asarray(vec, dtype=np.float32).reshape(-1)
            nrm = np.linalg.norm(v)
            if not np.isfinite(nrm) or nrm <= 1e-12:
                continue
            v = v / nrm
            names.append(str(name))
            vecs.append(v)

        if len(vecs) == 0:
            with self._lock:
                self._known_names = []
                self._known_matrix = None
                self._embed_dim = None
            return

        mat = np.stack(vecs, axis=0)  # (N, D)
        with self._lock:
            self._known_names = names
            self._known_matrix = mat
            self._embed_dim = int(mat.shape[1])
        logging.info("Loaded %d known embeddings (dim=%d)", mat.shape[0], mat.shape[1])

    def _extract_name_embedding_pairs(self, data: Any) -> List[Tuple[str, np.ndarray]]:
        pairs: List[Tuple[str, np.ndarray]] = []

        def maybe_add(name: Any, emb: Any) -> None:
            try:
                if name is None or emb is None:
                    return
                arr = np.asarray(emb, dtype=np.float32)
                if arr.ndim == 1:
                    pairs.append((str(name), arr))
                elif arr.ndim == 2:
                    for i in range(arr.shape[0]):
                        pairs.append((str(name), arr[i]))
            except Exception:
                pass

        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                name = item.get("employee_id") or item.get("name") or item.get("employee") or item.get("employee_name") or item.get("id")
                emb = (
                    item.get("embedding")
                    or item.get("embeddings")
                    or item.get("vector")
                    or item.get("features")
                    or item.get("face_embedding")
                    or item.get("face_descriptor")
                )
                if emb is None and isinstance(item.get("data"), dict):
                    d = item["data"]
                    emb = (
                        d.get("embedding")
                        or d.get("vector")
                        or d.get("features")
                        or d.get("face_embedding")
                        or d.get("face_descriptor")
                    )
                maybe_add(name, emb)
            return pairs

        if isinstance(data, dict):
            if isinstance(data.get("employees"), list):
                for item in data["employees"]:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("employee_id") or item.get("name") or item.get("employee") or item.get("employee_name") or item.get("id")
                    emb = (
                        item.get("embedding")
                        or item.get("embeddings")
                        or item.get("vector")
                        or item.get("features")
                        or item.get("face_embedding")
                        or item.get("face_descriptor")
                    )
                    if emb is None and isinstance(item.get("data"), dict):
                        d = item["data"]
                        emb = (
                            d.get("embedding")
                            or d.get("vector")
                            or d.get("features")
                            or d.get("face_embedding")
                            or d.get("face_descriptor")
                        )
                    maybe_add(name, emb)
                return pairs

            complex_map = False
            for key, val in list(data.items()):
                if isinstance(val, (list, tuple, np.ndarray)):
                    maybe_add(key, val)
                    complex_map = True
                elif isinstance(val, dict):
                    emb = (
                        val.get("embedding")
                        or val.get("embeddings")
                        or val.get("vector")
                        or val.get("features")
                        or val.get("face_embedding")
                        or val.get("face_descriptor")
                    )
                    maybe_add(key, emb)
                    complex_map = True
            if complex_map:
                return pairs

            for key, val in data.items():
                if isinstance(val, (list, dict)):
                    pairs.extend(self._extract_name_embedding_pairs(val))
            return pairs

        return pairs

    def _get_embedder(self):
        try:
            import insightface
            from insightface.app import FaceAnalysis
            app = None
            try:
                app = FaceAnalysis(name=INSIGHTFACE_MODEL, providers=INSIGHTFACE_PROVIDERS)
            except TypeError:
                app = FaceAnalysis(name=INSIGHTFACE_MODEL)
            try:
                app.prepare(ctx_id=-1, det_size=(640, 640))
            except TypeError:
                try:
                    app.prepare(ctx_id=-1)
                except Exception:
                    try:
                        app.prepare(det_size=(640, 640))
                    except Exception:
                        app.prepare(ctx_id=-1)
            # Extract the recognition model for direct embedding (bypasses double detection)
            self._rec_model = None
            if hasattr(app, 'models') and isinstance(app.models, dict):
                rec = app.models.get('recognition')
                if rec is not None and hasattr(rec, 'get_feat'):
                    self._rec_model = rec
                    logging.info("Extracted recognition model for direct embedding: input_size=%s", getattr(rec, 'input_size', 'unknown'))
            return app
        except Exception as ex:
            logging.exception("insightface (embedder) not available: %s", ex)
            return None

    def _get_embedding_direct(self, aligned_face: np.ndarray) -> Optional[np.ndarray]:
        """
        Get face embedding directly from the recognition model without re-detection.
        This bypasses the double-detection issue where FaceAnalysis.get() would run
        detection again on an already-aligned 112x112 face crop.
        
        Args:
            aligned_face: A 112x112 BGR aligned face image from face_align.norm_crop()
        
        Returns:
            L2-normalized embedding vector, or None if extraction fails
        """
        if self._rec_model is None:
            return None
        try:
            # get_feat expects a list of images or a single image
            # It handles preprocessing internally using cv2.dnn.blobFromImages
            embedding = self._rec_model.get_feat(aligned_face)
            emb = np.asarray(embedding, dtype=np.float32).flatten()
            # L2 normalize
            nrm = np.linalg.norm(emb)
            if nrm > 1e-12:
                emb = emb / nrm
            return emb
        except Exception as ex:
            logging.debug("Direct embedding extraction failed: %s", ex)
            return None

    def _align_crop_112(self, img: np.ndarray, landmarks5: np.ndarray) -> Optional[np.ndarray]:
        try:
            from insightface.utils import face_align
        except Exception as ex:
            logging.error("insightface.utils.face_align unavailable: %s", ex)
            return None
        try:
            # face_align.norm_crop expects 5-point landmarks in order: left_eye, right_eye, nose, left_mouth, right_mouth
            crop = face_align.norm_crop(img, landmarks5, image_size=112)
            return crop
        except Exception as ex:
            logging.debug("norm_crop failed: %s", ex)
            return None

    # ---------- runtime loop ----------
    def _run_loop(self) -> None:
        try:
            embedder = self._get_embedder()
        except Exception:
            embedder = None
        plog = _get_pipeline_logger()
        try:
            plog.info(
                "recognizer[%s]: init detector=YuNet %dx%d score=%.2f nms=%.2f topk=%d stride=%d sim_thr=%.2f max_faces=%d url=%s",
                self.role,
                int(YUNET_INPUT_SIZE[0]),
                int(YUNET_INPUT_SIZE[1]),
                float(YUNET_SCORE_THRESHOLD),
                float(YUNET_NMS_THRESHOLD),
                int(YUNET_TOPK),
                int(self.frame_stride),
                float(self.sim_threshold),
                int(self.max_faces),
                self.rtsp_url,
            )
        except Exception:
            pass

        cap: cv2.VideoCapture | None = None
        last_t = time.perf_counter()
        ema_fps = 0.0
        backoff_s = 2.0
        last_reconnect = 0.0
        frame_idx = 0
        consecutive_read_failures = 0
        last_down_log = 0.0

        while not self._stop.is_set():
            try:
                # Acquire a frame either from RAM queue (if enabled) or directly from capture
                if self._use_frame_queue and self._frame_queue is not None:
                    try:
                        frame = self._frame_queue.get(timeout=0.5)
                    except queue.Empty:
                        time.sleep(0.01)
                        continue
                else:
                    if cap is None or not cap.isOpened():
                        now = time.time()
                        if now - last_reconnect < backoff_s:
                            time.sleep(0.05)
                            continue
                        if cap is not None:
                            try:
                                cap.release()
                            except Exception:
                                pass
                        try:
                            plog.info("capture[%s]: opening %s", self.role, self.rtsp_url)
                        except Exception:
                            pass
                        cap = self._open_capture(self.rtsp_url)
                        last_reconnect = now
                        time.sleep(0.2)
                        if cap is None or not cap.isOpened():
                            try:
                                plog.info("capture[%s]: failed to open %s; retrying", self.role, self.rtsp_url)
                            except Exception:
                                pass
                        with self._lock:
                            self._stream_up = False
                            self._last_error = "capture not opened"

                    ok, frame = cap.read()
                    if not ok or frame is None:
                        consecutive_read_failures += 1
                        if consecutive_read_failures >= 30:
                            with self._lock:
                                self._stream_up = False
                                if self._last_error is None:
                                    self._last_error = "no frames from source"
                            now_log = time.time()
                            if (now_log - last_down_log) >= 5.0:
                                try:
                                    plog.info("capture[%s]: no frames (failures=%d) -> stream DOWN", self.role, int(consecutive_read_failures))
                                except Exception:
                                    pass
                                last_down_log = now_log
                        # Force reopen periodically when reads keep failing
                        if consecutive_read_failures in (60, 150, 300) or (consecutive_read_failures > 0 and (consecutive_read_failures % 500 == 0)):
                            try:
                                plog.info("capture[%s]: releasing and reopening after %d failed reads", self.role, int(consecutive_read_failures))
                            except Exception:
                                pass
                            try:
                                if cap is not None:
                                    cap.release()
                            except Exception:
                                pass
                            cap = None
                            last_reconnect = 0.0
                            time.sleep(0.2)
                            continue
                        time.sleep(0.01)
                        continue
                    else:
                        consecutive_read_failures = 0
                        with self._lock:
                            self._stream_up = True
                            self._last_error = None

                frame_idx += 1
                if (frame_idx % self.frame_stride) != 0:
                    continue

                # Initialize pipeline timer for this frame
                timer = PipelineTimer(self.role, frame_idx)
                
                # Letterbox to YuNet input size and detect
                resized, scale, pad_x, pad_y = _letterbox_resize(frame, YUNET_INPUT_SIZE)
                timer.mark("preprocess")

                faces_out: List[Dict[str, Any]] = []
                inf_ms = 0.0
                raw_face_count = 0
                
                if self._yunet is not None:
                    try:
                        retval, faces = self._yunet.detect(resized)
                        inf_ms = timer.mark("detection")
                    except Exception as det_ex:
                        logging.error("YuNet detect failed: %s", det_ex)
                        retval, faces = 0, None
                        timer.mark("detection")
                    
                    if faces is not None and len(faces) > 0:
                        raw_face_count = len(faces)
                        # faces: Nx15 [x, y, w, h, r_eye_x, r_eye_y, l_eye_x, l_eye_y, nose_x, nose_y, r_m_x, r_m_y, l_m_x, l_m_y, score]
                        for i in range(min(len(faces), self.max_faces)):
                            f = faces[i]
                            x, y, w, h = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                            # YuNet output is r_eye, l_eye, nose, r_m, l_m
                            r_eye = (float(f[4]), float(f[5]))
                            l_eye = (float(f[6]), float(f[7]))
                            nose = (float(f[8]), float(f[9]))
                            r_m = (float(f[10]), float(f[11]))
                            l_m = (float(f[12]), float(f[13]))
                            score = float(f[14])
                            if score < float(DET_SCORE_THRESHOLD):
                                continue
                            x1, y1, x2, y2 = _map_bbox_to_original(x, y, w, h, scale, pad_x, pad_y)
                            # IMPORTANT: YuNet uses person's perspective (l_eye = person's left = image right)
                            # but norm_crop expects image perspective (left = image left)
                            # So we swap: r_eye -> position 0 (image left), l_eye -> position 1 (image right)
                            img_left_eye = _map_point_to_original(r_eye[0], r_eye[1], scale, pad_x, pad_y)
                            img_right_eye = _map_point_to_original(l_eye[0], l_eye[1], scale, pad_x, pad_y)
                            nose_o = _map_point_to_original(nose[0], nose[1], scale, pad_x, pad_y)
                            img_left_mouth = _map_point_to_original(r_m[0], r_m[1], scale, pad_x, pad_y)
                            img_right_mouth = _map_point_to_original(l_m[0], l_m[1], scale, pad_x, pad_y)
                            landmarks5 = np.array([img_left_eye, img_right_eye, nose_o, img_left_mouth, img_right_mouth], dtype=np.float32)
                            faces_out.append({
                                "bbox_xyxy": (x1, y1, x2, y2),
                                "landmarks5": landmarks5,
                                "score": score,
                            })
                else:
                    faces = None
                    timer.mark("detection")

                

                # Build known matrix snapshot for thread-safety
                with self._lock:
                    known_mat = None if self._known_matrix is None else self._known_matrix.copy()
                    known_names = list(self._known_names)
                    embed_dim = self._embed_dim

                recognized: List[Tuple[str, float]] = []
                unknown_count = 0
                align_fail_count = 0
                embed_fail_count = 0
                
                if isinstance(known_mat, np.ndarray) and known_mat.size > 0 and len(faces_out) > 0:
                    for idx, det in enumerate(faces_out[: self.max_faces]):
                        x1, y1, x2, y2 = det["bbox_xyxy"]
                        landmarks5 = det["landmarks5"]
                        det_score = float(det.get("score", 0.0))
                        
                        # Align face
                        t_align = time.perf_counter()
                        aligned = self._align_crop_112(frame, landmarks5)
                        align_ms = (time.perf_counter() - t_align) * 1000.0
                        
                        if aligned is None:
                            align_fail_count += 1
                            continue

                        # Extract embedding
                        emb = None
                        t_embed = time.perf_counter()
                        try:
                            if self._rec_model is not None:
                                emb = self._get_embedding_direct(aligned)
                            elif embedder is not None:
                                faces_emb = embedder.get(aligned)
                                if faces_emb and len(faces_emb) > 0:
                                    fe = faces_emb[0]
                                    emb = getattr(fe, "normed_embedding", None)
                                    if emb is None:
                                        emb = getattr(fe, "embedding", None)
                                    if emb is not None:
                                        emb = np.asarray(emb, dtype=np.float32)
                                        nrm = np.linalg.norm(emb)
                                        if nrm > 1e-12:
                                            emb = emb / nrm
                        except Exception as ex:
                            logging.debug("embed failed: %s", ex)
                        embed_ms = (time.perf_counter() - t_embed) * 1000.0

                        if emb is None:
                            embed_fail_count += 1
                            continue

                        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
                        if embed_dim is not None and emb.shape[0] != embed_dim:
                            embed_fail_count += 1
                            continue

                        # Cosine similarity matching
                        t_cosine = time.perf_counter()
                        sims = known_mat @ emb  # (N,)
                        best_idx = int(np.argmax(sims))
                        best_sim = float(sims[best_idx])
                        name = known_names[best_idx]
                        cosine_ms = (time.perf_counter() - t_cosine) * 1000.0
                        
                        # Log per-face timing only when there's a match/decision
                        if best_sim >= self.sim_threshold:
                            recognized.append((name, best_sim))
                            timer.log_face(idx, "RECOGNIZED", 
                                f"{name} sim={best_sim:.3f} align={align_ms:.1f}ms embed={embed_ms:.1f}ms")
                        else:
                            unknown_count += 1
                            timer.log_face(idx, "UNKNOWN", 
                                f"best={name} sim={best_sim:.3f} thr={self.sim_threshold:.2f}")
                            # Save unknown: embedding + aligned 112x112 crop + top-3 sims
                            # Only save if detection score meets the unknown quality threshold
                            cur_det_score_check = float(det.get("score", 0.0))
                            if UNKNOWN_SAVE_ENABLED and emb is not None and cur_det_score_check >= float(UNKNOWN_MIN_DET_SCORE):
                                now_ts = time.time()
                                uid = str(uuid.uuid4())
                                cur_det_score = float(det.get("score", 0.0))

                                # --- Deduplication check (cheap: single dot product vs buffer) ---
                                dedup = unknown_dedup_entry if self.role == "entry" else unknown_dedup_exit
                                is_new, replaced_id = dedup.check(emb, cur_det_score, now_ts, uid)

                                if not is_new and replaced_id is None:
                                    # Duplicate with lower quality than existing -- skip entirely
                                    logging.debug("Unknown face dedup: skip (dup of recent, lower quality)")
                                elif not is_new and replaced_id is not None:
                                    # Duplicate but better quality -- delete old, fall through to save new
                                    logging.info("Unknown face dedup: replacing %s with better detection %s", replaced_id, uid)
                                    unknown_face_db.enqueue_delete(replaced_id)

                                if is_new or replaced_id is not None:
                                    # Either genuinely new OR a higher-quality replacement -- proceed to save
                                    try:
                                        k = int(min(int(UNKNOWN_TOPK), known_mat.shape[0]))
                                        order = np.argsort(-sims)  # all indices sorted by sim desc
                                        top_list = []
                                        seen_emp = set()
                                        for i in order:
                                            emp = str(known_names[i])
                                            if emp in seen_emp:
                                                continue
                                            top_list.append({"name": emp, "sim": float(sims[i])})
                                            seen_emp.add(emp)
                                            if len(top_list) >= k:
                                                break
                                    except Exception:
                                        top_list = []
                                    # Skip aligned crop encoding -- only save bbox to reduce S3 storage
                                    crop_bytes: Optional[bytes] = None
                                    crop_url: Optional[str] = None
                                    
                                    # Encode bbox crop (not aligned) for S3 and data URL
                                    bbox_bytes: Optional[bytes] = None
                                    crop_bbox_url: Optional[str] = None
                                    try:
                                        h0, w0 = frame.shape[:2]
                                        bx1 = max(0, int(x1)); by1 = max(0, int(y1)); bx2 = min(w0, int(x2)); by2 = min(h0, int(y2))
                                        bbox_img = frame[by1:by2, bx1:bx2].copy() if (by2 > by1 and bx2 > bx1) else None
                                        if bbox_img is not None:
                                            ok_bbox, enc_bbox = cv2.imencode('.jpg', bbox_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                                            if ok_bbox:
                                                bbox_bytes = enc_bbox.tobytes()
                                                crop_bbox_url = _encode_jpeg_data_url(bbox_img, quality=85)
                                    except Exception:
                                        pass
                                    
                                    entry = {
                                        "id": uid,
                                        "ts": float(now_ts),
                                        "ts_iso": datetime.fromtimestamp(now_ts, tz=GST_TZ).strftime('%Y-%m-%d %H:%M:%S'),
                                        "role": str(self.role),
                                        "organization_id": int(ORGANIZATION_ID),
                                        "camera_name": CAMERA_ENTRY_NAME if self.role == "entry" else CAMERA_EXIT_NAME,
                                        "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                                        "det_score": cur_det_score,
                                        "best_sim": float(best_sim),
                                        "known_topk": top_list,
                                        "embedding": [float(x) for x in np.asarray(emb, dtype=np.float32).reshape(-1).tolist()],
                                        "embed_dim": int(embed_dim or len(np.asarray(emb, dtype=np.float32).reshape(-1))),
                                        "crop_data_url": crop_url,
                                        "crop_bbox_url": crop_bbox_url,
                                        "source": "cpu_yunet",
                                    }
                                    
                                    # Save to JSON file (backwards compatibility) - disabled by default
                                    if UNKNOWN_JSON_ENABLED:
                                        added, reason = unknown_store.add(entry)
                                    
                                    # Save to PostgreSQL/S3
                                    db_added, db_reason = unknown_face_db.add(entry, crop_bytes=crop_bytes, bbox_bytes=bbox_bytes)
                
                # Mark recognition phase complete
                timer.mark("recognition")

                # FPS calculation
                now_t = time.perf_counter()
                dt = max(1e-6, now_t - last_t)
                last_t = now_t
                inst = 1.0 / dt
                ema_fps = inst if ema_fps == 0.0 else (1.0 - self._ema_alpha) * ema_fps + self._ema_alpha * inst
                self._ema_fps = ema_fps

                ok2, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), S3_PHOTO_QUALITY])
                buf_bytes: bytes | None = None
                if ok2:
                    buf_bytes = buf.tobytes()
                    with self._lock:
                        self._last_frame_ts = time.time()

                # Emit recognition events
                if self._on_recognized and len(recognized) > 0:
                    wall_ts = time.time()
                    for nm, sim in recognized:
                        try:
                            self._on_recognized(nm, sim, wall_ts, self.role, buf_bytes)
                        except Exception as cb_ex:
                            logging.exception("on_recognized callback error: %s", cb_ex)
                
                timer.mark("callback")
                
                # Log pipeline summary for this frame
                extra_info = f"fps={ema_fps:.1f}"
                if len(recognized) > 0:
                    names = [f"{n}({s:.2f})" for n, s in recognized]
                    extra_info += f" matched=[{','.join(names)}]"
                timer.log_summary(
                    faces_detected=raw_face_count,
                    faces_recognized=len(recognized),
                    faces_unknown=unknown_count,
                    extra=extra_info
                )
            except Exception as ex:
                logging.exception("Face loop error: %s", ex)
                time.sleep(0.5)
                continue

        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass


# ------------------------- Attendance Integration -------------------------


def _to_date_str(ts: float) -> str:
    """Convert timestamp to date string YYYY-MM-DD."""
    dt = datetime.fromtimestamp(ts, tz=GST_TZ)
    return dt.strftime('%Y-%m-%d')


def _to_time_str(ts: float) -> str:
    """Convert timestamp to time string HHMMSS (for S3 keys)."""
    dt = datetime.fromtimestamp(ts, tz=GST_TZ)
    return dt.strftime('%H%M%S')


def _to_datetime(ts: float) -> datetime:
    """Convert timestamp to datetime object with timezone."""
    return datetime.fromtimestamp(ts, tz=GST_TZ)


def _to_unix_ms(ts: float) -> int:
    """Convert timestamp (seconds) to Unix timestamp in milliseconds."""
    return int(ts * 1000)


def _small_photo_data_url(jpeg_bytes: bytes | None, max_side_px: int = 480, min_quality: int = 30, max_quality: int = 70, max_len: int = 120_000) -> Optional[str]:
    if not jpeg_bytes:
        return None
    try:
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        scale = 1.0
        if max(w, h) > max_side_px:
            scale = max_side_px / float(max(w, h))
        if scale < 1.0:
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        q = max_quality
        while q >= min_quality:
            ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
            if not ok:
                break
            b = enc.tobytes()
            if len(b) <= max_len:
                b64 = base64.b64encode(b).decode('ascii')
                return f"data:image/jpeg;base64,{b64}"
            q -= 10
        ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), int(min_quality)])
        if not ok:
            return None
        b64 = base64.b64encode(enc.tobytes()).decode('ascii')
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


class AttendanceDBClient:
    """PostgreSQL client for attendance records with S3 photo storage."""
    
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._conn: Optional[Any] = None
        self._last_ping_ts: float = 0.0
        # Background DB job processing
        self._job_queue: "queue.Queue[tuple[str, tuple[Any, ...]]]" = queue.Queue(maxsize=_parse_int_env("DB_JOB_QUEUE_MAX", 2000))
        self._worker_stop = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        # Keepalive ping
        self._keepalive_stop = threading.Event()
        self._keepalive_thread: Optional[threading.Thread] = None
        self._connect()

    def _connect(self) -> None:
        """Establish connection to PostgreSQL database."""
        with self._lock:
            try:
                # Close previous connection if any
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                self._conn = psycopg2.connect(
                    host=POSTGRES_HOST,
                    port=int(POSTGRES_PORT),
                    user=POSTGRES_USER,
                    password=POSTGRES_PASSWORD,
                    database=POSTGRES_DB,
                    connect_timeout=int(DB_CONNECT_TIMEOUT),
                    cursor_factory=RealDictCursor,
                )
                self._conn.autocommit = True
                logging.info("Connected to PostgreSQL at %s:%s/%s", POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB)
            except Exception as ex:
                logging.error("PostgreSQL connection failed: %s", ex)
                self._conn = None

    def _ensure(self) -> bool:
        """Ensure database connection is available."""
        if self._conn is None:
            self._connect()
        else:
            self._ping_if_needed()
        return self._conn is not None

    def _ping_if_needed(self) -> None:
        """Ping database to keep connection alive."""
        try:
            now = time.time()
            if (now - float(self._last_ping_ts or 0.0)) < float(DB_PING_INTERVAL_SECONDS):
                return
            with self._lock:
                if self._conn is not None:
                    try:
                        # PostgreSQL ping using a simple query
                        with self._conn.cursor() as cur:
                            cur.execute("SELECT 1")
                        self._last_ping_ts = now
                    except Exception as ex:
                        logging.warning("PostgreSQL ping failed, reconnecting: %s: %s", ex.__class__.__name__, ex)
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
            if self._conn is None:
                self._connect()
        except Exception:
            pass

    def _should_reconnect(self, ex: Exception) -> bool:
        """Check if we should reconnect based on the exception."""
        msg = str(ex).lower()
        if isinstance(ex, (psycopg2.OperationalError, psycopg2.InterfaceError)):
            return True
        if "connection" in msg or "closed" in msg or "timeout" in msg:
            return True
        return False

    def _safe_execute(self, sql: str, params: Tuple[Any, ...] = ()) -> Optional[List[Dict[str, Any]]]:
        """Execute a SQL query with retry logic."""
        if not self._ensure():
            return None
        attempts = int(DB_CALL_MAX_RETRIES) + 1
        for attempt in range(attempts):
            try:
                with self._lock:
                    with self._conn.cursor() as cur:
                        cur.execute(sql, params)
                        try:
                            rows = cur.fetchall() or []
                            return [dict(row) for row in rows]
                        except psycopg2.ProgrammingError:
                            # No results to fetch (INSERT/UPDATE)
                            return []
            except Exception as ex:
                will_reconnect = self._should_reconnect(ex)
                if will_reconnect:
                    logging.warning("SQL execute error (attempt %d/%d), reconnecting: %s: %s", attempt + 1, attempts, ex.__class__.__name__, ex)
                    self._connect()
                else:
                    logging.error("SQL execute failed (attempt %d/%d): %s: %s", attempt + 1, attempts, ex.__class__.__name__, ex)
                if attempt >= attempts - 1:
                    return None
                delay = float(DB_CALL_BACKOFF_BASE_S) * (2.0 ** float(attempt))
                if delay > float(DB_CALL_BACKOFF_MAX_S):
                    delay = float(DB_CALL_BACKOFF_MAX_S)
                try:
                    time.sleep(delay)
                except Exception:
                    pass
                self._ensure()
        return None

    # ---------- background workers ----------
    def start(self) -> None:
        """Start background worker threads."""
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_stop.clear()
            self._worker_thread = threading.Thread(target=self._worker_loop, name="attendance-db-writer", daemon=True)
            self._worker_thread.start()
        if self._keepalive_thread is None or not self._keepalive_thread.is_alive():
            self._keepalive_stop.clear()
            self._keepalive_thread = threading.Thread(target=self._keepalive_loop, name="attendance-db-keepalive", daemon=True)
            self._keepalive_thread.start()

    def stop(self) -> None:
        """Stop background worker threads."""
        try:
            self._worker_stop.set()
            if self._worker_thread is not None:
                self._worker_thread.join(timeout=2.0)
        except Exception:
            pass
        try:
            self._keepalive_stop.set()
            if self._keepalive_thread is not None:
                self._keepalive_thread.join(timeout=2.0)
        except Exception:
            pass

    def _keepalive_loop(self) -> None:
        """Background loop to keep database connection alive."""
        while not self._keepalive_stop.is_set():
            try:
                self._ping_if_needed()
            except Exception:
                pass
            self._keepalive_stop.wait(max(1.0, float(DB_PING_INTERVAL_SECONDS) * 0.5))

    def _worker_loop(self) -> None:
        """Background loop to process database jobs."""
        while not self._worker_stop.is_set():
            try:
                job = self._job_queue.get(timeout=0.5)
            except Exception:
                continue
            try:
                kind, args = job
                if kind == 'first_entry':
                    self._save_first_entry_impl(*args)
                elif kind == 'last_exit':
                    self._save_last_exit_impl(*args)
            except Exception as ex:
                logging.exception("DB worker error processing %s: %s", kind, ex)
            finally:
                try:
                    self._job_queue.task_done()
                except Exception:
                    pass

    def _get_today_record(self, employee_id: str, date_str: str) -> Optional[Dict[str, Any]]:
        """Get today's attendance record for an employee."""
        safe_date = str(date_str).strip()[:10]
        sql = """
            SELECT first_entry_time, last_exit_time 
            FROM attendance_records 
            WHERE organization_id = %s AND employee_id = %s AND date = %s
        """
        rows = self._safe_execute(sql, (int(ORGANIZATION_ID), employee_id, safe_date))
        if not rows:
            return None
        row = rows[0] or {}
        return {'first_entry_time': row.get('first_entry_time'), 'last_exit_time': row.get('last_exit_time')}

    def save_first_entry(self, employee_id: str, ts: float, camera_name: str, confidence_0_1: float, frame_jpeg: bytes | None) -> bool:
        """Enqueue first entry save to background worker."""
        try:
            self._job_queue.put_nowait(('first_entry', (employee_id, ts, camera_name, confidence_0_1, frame_jpeg)))
            logging.info("enqueue:first_entry %s %.2f", employee_id, confidence_0_1)
            return True
        except queue.Full:
            logging.warning("DB job queue full, drop first_entry for %s", employee_id)
            return False

    def _save_first_entry_impl(self, employee_id: str, ts: float, camera_name: str, confidence_0_1: float, frame_jpeg: bytes | None) -> bool:
        """Save first entry attendance record with photo to S3."""
        if not self._ensure():
            return False
        
        date_str = _to_date_str(ts)
        time_str = _to_time_str(ts)
        entry_time = _to_unix_ms(ts)  # Store as Unix timestamp in milliseconds
        entry_conf = round(float(confidence_0_1), 4)  # Store as 0-1 value
        
        # Upload photo to S3
        entry_photo_url: Optional[str] = None
        if isinstance(frame_jpeg, (bytes, bytearray)) and len(frame_jpeg) > 0:
            entry_photo_url = _upload_photo_to_s3(
                frame_jpeg, int(ORGANIZATION_ID), date_str, employee_id, 'entry', time_str
            )
        
        now_local = datetime.fromtimestamp(ts, tz=GST_TZ)
        is_post_6am = now_local.hour >= 6
        
        try:
            row = self._get_today_record(employee_id, date_str)
        except Exception:
            row = None
        
        existing_first_entry_hour: Optional[int] = None
        if isinstance(row, dict) and row.get('first_entry_time'):
            first_val = row['first_entry_time']
            # first_entry_time is now Unix timestamp in milliseconds
            if isinstance(first_val, (int, float)):
                existing_dt = datetime.fromtimestamp(first_val / 1000, tz=GST_TZ)
                existing_first_entry_hour = existing_dt.hour
            elif isinstance(first_val, datetime):
                # Fallback for legacy datetime values during transition
                existing_dt = first_val.astimezone(GST_TZ) if first_val.tzinfo else first_val.replace(tzinfo=GST_TZ)
                existing_first_entry_hour = existing_dt.hour
        
        # Logic: Only record first entry after 6am, or update if existing was before 6am
        should_insert = row is None
        should_update_entry = False
        
        if not is_post_6am:
            # Before 6am: always record/update
            should_update_entry = (row is not None)
        else:
            # After 6am
            if row is None:
                should_insert = True
            elif existing_first_entry_hour is None:
                should_update_entry = True
            elif existing_first_entry_hour < 6:
                # Existing entry was before 6am, update it
                should_update_entry = True
            # else: already have a post-6am entry, don't update
        
        if should_insert:
            sql = """
                INSERT INTO attendance_records 
                    (organization_id, employee_id, date, first_entry_time, entry_photo_url, 
                     entry_confidence, entry_camera, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'present')
                ON CONFLICT (organization_id, employee_id, date) 
                DO UPDATE SET
                    first_entry_time = COALESCE(attendance_records.first_entry_time, EXCLUDED.first_entry_time),
                    entry_photo_url = COALESCE(attendance_records.entry_photo_url, EXCLUDED.entry_photo_url),
                    entry_confidence = COALESCE(attendance_records.entry_confidence, EXCLUDED.entry_confidence),
                    entry_camera = COALESCE(attendance_records.entry_camera, EXCLUDED.entry_camera),
                    status = 'present'
            """
            result = self._safe_execute(sql, (
                int(ORGANIZATION_ID), employee_id, date_str, entry_time,
                entry_photo_url, entry_conf, camera_name
            ))
            if result is not None:
                logging.info("save_first_entry: inserted/upserted for %s", employee_id)
                return True
            logging.error("save_first_entry failed for %s", employee_id)
            return False
        
        if should_update_entry:
            sql = """
                UPDATE attendance_records SET
                    first_entry_time = %s,
                    entry_photo_url = %s,
                    entry_confidence = %s,
                    entry_camera = %s
                WHERE organization_id = %s AND employee_id = %s AND date = %s
            """
            result = self._safe_execute(sql, (
                entry_time, entry_photo_url, entry_conf, camera_name,
                int(ORGANIZATION_ID), employee_id, date_str
            ))
            if result is not None:
                logging.info("save_first_entry: updated for %s", employee_id)
                return True
            logging.error("update_first_entry failed for %s", employee_id)
            return False
        
        # No action needed (already have valid entry)
        return True

    def save_last_exit(self, employee_id: str, ts: float, camera_name: str, confidence_0_1: float, frame_jpeg: bytes | None) -> bool:
        """Enqueue last exit save to background worker."""
        try:
            self._job_queue.put_nowait(('last_exit', (employee_id, ts, camera_name, confidence_0_1, frame_jpeg)))
            logging.info("enqueue:last_exit %s %.2f", employee_id, confidence_0_1)
            return True
        except queue.Full:
            logging.warning("DB job queue full, drop last_exit for %s", employee_id)
            return False

    def _save_last_exit_impl(self, employee_id: str, ts: float, camera_name: str, confidence_0_1: float, frame_jpeg: bytes | None) -> bool:
        """Save last exit attendance record with photo to S3."""
        if not self._ensure():
            return False
        
        date_str = _to_date_str(ts)
        time_str = _to_time_str(ts)
        exit_time = _to_unix_ms(ts)  # Store as Unix timestamp in milliseconds
        exit_conf = round(float(confidence_0_1), 4)
        
        # Upload photo to S3
        exit_photo_url: Optional[str] = None
        if isinstance(frame_jpeg, (bytes, bytearray)) and len(frame_jpeg) > 0:
            exit_photo_url = _upload_photo_to_s3(
                frame_jpeg, int(ORGANIZATION_ID), date_str, employee_id, 'exit', time_str
            )
        
        # Check if record exists for today
        row = self._get_today_record(employee_id, date_str)
        
        if row is None:
            # No entry for today, create record with just exit
            sql = """
                INSERT INTO attendance_records 
                    (organization_id, employee_id, date, last_exit_time, exit_photo_url, 
                     exit_confidence, exit_camera, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'present')
                ON CONFLICT (organization_id, employee_id, date) 
                DO UPDATE SET
                    last_exit_time = EXCLUDED.last_exit_time,
                    exit_photo_url = EXCLUDED.exit_photo_url,
                    exit_confidence = EXCLUDED.exit_confidence,
                    exit_camera = EXCLUDED.exit_camera
            """
            result = self._safe_execute(sql, (
                int(ORGANIZATION_ID), employee_id, date_str, exit_time,
                exit_photo_url, exit_conf, camera_name
            ))
            if result is not None:
                logging.info("save_last_exit: inserted for %s", employee_id)
                return True
            logging.error("save_last_exit (create) failed for %s", employee_id)
            return False
        
        # Update existing record with exit data and calculate duration
        # Both exit_time and first_entry_time are Unix timestamps in milliseconds
        sql = """
            UPDATE attendance_records SET
                last_exit_time = %s,
                exit_photo_url = %s,
                exit_confidence = %s,
                exit_camera = %s,
                total_work_duration = CASE 
                    WHEN first_entry_time IS NOT NULL 
                    THEN %s - first_entry_time
                    ELSE NULL 
                END
            WHERE organization_id = %s AND employee_id = %s AND date = %s
        """
        result = self._safe_execute(sql, (
            exit_time, exit_photo_url, exit_conf, camera_name, exit_time,
            int(ORGANIZATION_ID), employee_id, date_str
        ))
        if result is not None:
            logging.info("save_last_exit: updated for %s", employee_id)
            return True
        logging.error("update_last_exit failed for %s", employee_id)
        return False


# --------- Movement Log (entry/exit event log with photo) ----------


class MovementLogClient:
    """Writes every entry/exit event to movement_log (PostgreSQL) + S3 photo,
    then pings the frontend SSE broadcast endpoint.

    Uses an in-memory cooldown per employee per direction so lingering at
    a door doesn't flood the table.  All I/O runs on a single background
    worker thread so the recognition pipeline is never blocked.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conn: Optional[Any] = None
        self._last_ping_ts: float = 0.0
        # Cooldown state: {employee_id: {"entry": last_ts, "exit": last_ts}}
        self._cooldown: Dict[str, Dict[str, float]] = {}
        # Background job queue
        self._job_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=500)
        self._worker_stop = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._connect()

    # ---------- DB connection management ----------

    def _connect(self) -> None:
        with self._lock:
            try:
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                self._conn = psycopg2.connect(
                    host=POSTGRES_HOST,
                    port=int(POSTGRES_PORT),
                    user=POSTGRES_USER,
                    password=POSTGRES_PASSWORD,
                    database=POSTGRES_DB,
                    connect_timeout=int(DB_CONNECT_TIMEOUT),
                    cursor_factory=RealDictCursor,
                )
                self._conn.autocommit = True
                logging.info("MovementLogClient connected to PostgreSQL")
            except Exception as ex:
                logging.error("MovementLogClient PostgreSQL connection failed: %s", ex)
                self._conn = None

    def _ensure(self) -> bool:
        if self._conn is None:
            self._connect()
        else:
            self._ping_if_needed()
        return self._conn is not None

    def _ping_if_needed(self) -> None:
        try:
            now = time.time()
            if (now - self._last_ping_ts) < float(DB_PING_INTERVAL_SECONDS):
                return
            with self._lock:
                if self._conn is not None:
                    try:
                        with self._conn.cursor() as cur:
                            cur.execute("SELECT 1")
                        self._last_ping_ts = now
                    except Exception:
                        logging.warning("MovementLogClient ping failed, reconnecting")
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
            if self._conn is None:
                self._connect()
        except Exception:
            pass

    def _safe_execute(self, sql: str, params: tuple = ()) -> bool:
        """Execute a write query with retry. Returns True on success."""
        if not self._ensure():
            return False
        attempts = int(DB_CALL_MAX_RETRIES) + 1
        for attempt in range(attempts):
            try:
                with self._lock:
                    if self._conn is None:
                        self._connect()
                    if self._conn is None:
                        return False
                    with self._conn.cursor() as cur:
                        cur.execute(sql, params)
                    return True
            except Exception as ex:
                msg = str(ex).lower()
                recoverable = isinstance(ex, (psycopg2.OperationalError, psycopg2.InterfaceError)) or "connection" in msg or "closed" in msg
                if recoverable and attempt < attempts - 1:
                    logging.warning("MovementLogClient query failed (attempt %d/%d): %s", attempt + 1, attempts, ex)
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                    self._conn = None
                    time.sleep(min(1.0 * (attempt + 1), float(DB_CALL_BACKOFF_MAX_S)))
                    self._connect()
                else:
                    logging.error("MovementLogClient query failed permanently: %s", ex)
                    return False
        return False

    def _safe_query(self, sql: str, params: tuple = ()) -> Optional[list]:
        """Execute a read query with retry. Returns rows or None."""
        if not self._ensure():
            return None
        attempts = int(DB_CALL_MAX_RETRIES) + 1
        for attempt in range(attempts):
            try:
                with self._lock:
                    if self._conn is None:
                        self._connect()
                    if self._conn is None:
                        return None
                    with self._conn.cursor() as cur:
                        cur.execute(sql, params)
                        return cur.fetchall()
            except Exception as ex:
                msg = str(ex).lower()
                recoverable = isinstance(ex, (psycopg2.OperationalError, psycopg2.InterfaceError)) or "connection" in msg or "closed" in msg
                if recoverable and attempt < attempts - 1:
                    logging.warning("MovementLogClient read failed (attempt %d/%d): %s", attempt + 1, attempts, ex)
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                    self._conn = None
                    time.sleep(min(1.0 * (attempt + 1), float(DB_CALL_BACKOFF_MAX_S)))
                    self._connect()
                else:
                    logging.error("MovementLogClient read failed permanently: %s", ex)
                    return None
        return None

    # ---------- cooldown ----------

    def _passes_cooldown(self, employee_id: str, direction: str, ts: float) -> bool:
        """Return True if this event should be logged (outside cooldown window)."""
        emp_cd = self._cooldown.get(employee_id)
        if emp_cd is None:
            self._cooldown[employee_id] = {direction: ts}
            return True
        last_ts = emp_cd.get(direction, 0.0)
        if (ts - last_ts) >= MOVEMENT_LOG_COOLDOWN_S:
            emp_cd[direction] = ts
            return True
        return False

    # ---------- public API ----------

    def log(self, employee_id: str, direction: str, ts: float,
            camera_name: str, confidence: float,
            frame_jpeg: Optional[bytes] = None) -> None:
        """Enqueue a movement event if it passes the cooldown check.

        Called from _on_recognized on every recognition; the cooldown
        filter and all I/O happen here so the caller is never blocked.
        """
        if not self._passes_cooldown(employee_id, direction, ts):
            logging.debug("movement_log: cooldown skip %s %s", employee_id, direction)
            return

        job = {
            "employee_id": str(employee_id),
            "direction": str(direction),
            "ts": float(ts),
            "camera_name": str(camera_name),
            "confidence": float(confidence),
            "frame_jpeg": frame_jpeg,
        }
        try:
            self._job_queue.put_nowait(job)
        except queue.Full:
            logging.warning("movement_log: queue full, dropping event %s %s", employee_id, direction)

    # ---------- background worker ----------

    def start(self) -> None:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_stop.clear()
            self._worker_thread = threading.Thread(target=self._worker_loop, name="movement-log-writer", daemon=True)
            self._worker_thread.start()

    def stop(self) -> None:
        try:
            self._worker_stop.set()
            if self._worker_thread is not None:
                self._worker_thread.join(timeout=3.0)
        except Exception:
            pass

    def _worker_loop(self) -> None:
        while not self._worker_stop.is_set():
            try:
                job = self._job_queue.get(timeout=0.5)
            except Exception:
                continue
            try:
                self._process_job(job)
            except Exception as ex:
                logging.exception("MovementLogClient worker error: %s", ex)
            finally:
                try:
                    self._job_queue.task_done()
                except Exception:
                    pass

    def _process_job(self, job: Dict[str, Any]) -> None:
        employee_id = job["employee_id"]
        direction = job["direction"]
        ts = job["ts"]
        camera_name = job["camera_name"]
        confidence = job["confidence"]
        frame_jpeg = job.get("frame_jpeg")

        timestamp_ms = int(ts * 1000)
        date_str = _to_date_str(ts)
        org_id = int(ORGANIZATION_ID)

        # Step 1: Upload photo to S3
        photo_url: Optional[str] = None
        if frame_jpeg and len(frame_jpeg) > 0:
            s3 = _get_s3_client()
            if s3 is not None:
                s3_key = f"movement/{org_id}/{date_str}/{employee_id}/{direction}_{timestamp_ms}.jpg"
                try:
                    s3.put_object(
                        Bucket=S3_BUCKET,
                        Key=s3_key,
                        Body=frame_jpeg,
                        ContentType="image/jpeg",
                    )
                    photo_url = f"{S3_ENDPOINT}/{S3_BUCKET}/{s3_key}"
                    logging.debug("movement_log: uploaded photo %s", s3_key)
                except Exception as ex:
                    logging.warning("movement_log: S3 upload failed for %s: %s", s3_key, ex)

        # Step 2: INSERT into movement_log
        sql = """
            INSERT INTO movement_log
                (organization_id, employee_id, direction, timestamp_ms, camera_name, confidence, photo_url)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        ok = self._safe_execute(sql, (
            org_id, employee_id, direction, timestamp_ms, camera_name,
            round(confidence, 4), photo_url,
        ))
        if ok:
            logging.info("movement_log: %s %s ts=%d photo=%s", employee_id, direction, timestamp_ms, "yes" if photo_url else "no")
        else:
            logging.error("movement_log: DB insert failed for %s %s", employee_id, direction)
            return  # don't broadcast if DB write failed

        # Step 3: Notify frontend via SSE broadcast
        self._broadcast_refresh()

    def _broadcast_refresh(self) -> None:
        """POST to the frontend SSE broadcast endpoint to trigger dashboard refresh."""
        if not MOVEMENT_LOG_BROADCAST_URL:
            return
        try:
            resp = requests.post(
                MOVEMENT_LOG_BROADCAST_URL,
                json={"source": "movement_log"},
                timeout=5,
            )
            logging.debug("movement_log: broadcast refresh -> %d", resp.status_code)
        except Exception as ex:
            logging.warning("movement_log: broadcast refresh failed: %s", ex)

    # ---------- startup recovery ----------

    def recover_presence(self, presence_tracker: "PresenceTracker") -> None:
        """On startup, query today's movement_log to reconstruct who is in the office.

        For each employee, look at their most recent direction today.
        If it was 'entry', mark them as inside.
        """
        try:
            now = datetime.now(tz=GST_TZ)
            midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
            midnight_ms = int(midnight.timestamp() * 1000)

            sql = """
                SELECT DISTINCT ON (employee_id) employee_id, direction, timestamp_ms
                FROM movement_log
                WHERE organization_id = %s
                  AND timestamp_ms >= %s
                ORDER BY employee_id, timestamp_ms DESC
            """
            rows = self._safe_query(sql, (int(ORGANIZATION_ID), midnight_ms))
            if not rows:
                logging.info("movement_log: startup recovery found 0 records for today")
                return

            entry_count = 0
            for row in rows:
                emp_id = str(row["employee_id"])
                direction = str(row["direction"])
                ts_ms = int(row["timestamp_ms"])
                ts_sec = ts_ms / 1000.0
                if direction == "entry":
                    presence_tracker.mark_entry(emp_id, ts_sec)
                    entry_count += 1
                else:
                    presence_tracker.mark_exit(emp_id, ts_sec)

            logging.info("movement_log: startup recovery loaded %d employees (%d currently inside)", len(rows), entry_count)
        except Exception as ex:
            logging.error("movement_log: startup recovery failed: %s", ex)


class PresenceTracker:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: Dict[str, Dict[str, Any]] = {}
        self._today_date_str: Optional[str] = None

    def _rollover_if_needed(self, date_str: str) -> None:
        if self._today_date_str is None:
            self._today_date_str = date_str
            return
        if self._today_date_str != date_str:
            for emp_id, s in self._state.items():
                s["inside"] = False
                s["last_exit_saved_ts"] = 0.0
                s["post6_recorded"] = False
            self._today_date_str = date_str

    def mark_entry(self, employee_id: str, ts: float) -> Tuple[bool, str]:
        date_str = _to_date_str(ts)
        with self._lock:
            self._rollover_if_needed(date_str)
            s = self._state.get(employee_id, {"inside": False, "last_entry_date": None, "last_exit_date": None, "last_exit_saved_ts": 0.0, "post6_recorded": False})
            now_local = datetime.fromtimestamp(ts, tz=GST_TZ)
            if now_local.hour < 6:
                s["inside"] = True
                s["last_entry_date"] = date_str
                self._state[employee_id] = s
                return (True, date_str)
            else:
                if bool(s.get("post6_recorded", False)):
                    s["inside"] = True
                    self._state[employee_id] = s
                    return (False, date_str)
                s["inside"] = True
                s["last_entry_date"] = date_str
                s["post6_recorded"] = True
                self._state[employee_id] = s
                return (True, date_str)

    def mark_exit(self, employee_id: str, ts: float) -> Tuple[bool, str]:
        date_str = _to_date_str(ts)
        with self._lock:
            self._rollover_if_needed(date_str)
            s = self._state.get(employee_id, {"inside": False, "last_entry_date": None, "last_exit_date": None, "last_exit_saved_ts": 0.0})
            last_saved_ts = float(s.get("last_exit_saved_ts", 0.0) or 0.0)
            allow_by_interval = (ts - last_saved_ts) >= float(EXIT_MIN_INTERVAL_SECONDS)
            should_record = allow_by_interval
            s["inside"] = False
            s["last_exit_date"] = date_str
            if should_record:
                s["last_exit_saved_ts"] = ts
            self._state[employee_id] = s
            return (should_record, date_str)

    def list_present(self) -> List[str]:
        with self._lock:
            return sorted([emp for emp, s in self._state.items() if bool(s.get("inside", False))])


# ------------------------- API -------------------------


presence_tracker = PresenceTracker()
attendance_db = AttendanceDBClient()
movement_log_db = MovementLogClient()


def _notify_mobile_app(employee_id: str, event_type: str, ts: float) -> None:
    """Send instant push notification to Mobile App."""
    if not MOBILE_APP_URL:
        return
    try:
        dt = datetime.fromtimestamp(ts, tz=GST_TZ)
        time_str = dt.strftime('%H:%M:%S')
        
        url = f"{MOBILE_APP_URL.rstrip('/')}/api/mobile/push/send"
        payload = {
            "organization_id": ORGANIZATION_ID,
            "employee_id": str(employee_id),
            "title": f"{event_type.capitalize()} recorded",
            "message": f"{event_type.capitalize()} at {time_str}"
        }
        requests.post(url, json=payload, timeout=5)
        logging.info("Notified mobile app: %s for %s", event_type, employee_id)
    except Exception as e:
        logging.warning("Failed to notify mobile app: %s", e)


def _on_recognized(employee_id: str, sim: float, ts: float, role: str, frame_jpeg: bytes | None) -> None:
    camera_name = CAMERA_ENTRY_NAME if role == "entry" else CAMERA_EXIT_NAME

    if role == "entry":
        should_record, _ = presence_tracker.mark_entry(employee_id, ts)
        if should_record:
            ok = attendance_db.save_first_entry(employee_id, ts, CAMERA_ENTRY_NAME, sim, frame_jpeg)
            if ok:
                logging.info("Saved first entry for %s", employee_id)
                _notify_mobile_app(employee_id, "entry", ts)
    elif role == "exit":
        should_record, _ = presence_tracker.mark_exit(employee_id, ts)
        if should_record:
            ok = attendance_db.save_last_exit(employee_id, ts, CAMERA_EXIT_NAME, sim, frame_jpeg)
            if ok:
                logging.info("Saved last exit for %s", employee_id)
                _notify_mobile_app(employee_id, "exit", ts)

    # Movement log: always called (cooldown is handled inside MovementLogClient)
    movement_log_db.log(employee_id, role, ts, camera_name, sim, frame_jpeg)


# Two recognizers: entry and exit cameras
recognizer_entry = FaceRecognizerYuNet(rtsp_url=ENTRY_RTSP_URL, role="entry", on_recognized=_on_recognized)
recognizer_exit = FaceRecognizerYuNet(rtsp_url=EXIT_RTSP_URL, role="exit", on_recognized=_on_recognized)

# Unknown faces store instance (JSON under Frontend - kept for backwards compatibility)
unknown_store = UnknownFaceStore(
    path=UNKNOWN_JSON_PATH,
    sim_threshold=UNKNOWN_EMB_DUP_SIM_THRESHOLD,
    max_items=UNKNOWN_MAX_ITEMS,
)

# Unknown faces database client (PostgreSQL + S3)
unknown_face_db = UnknownFaceDBClient()

# Unknown face deduplication (per-camera buffers)
unknown_dedup_entry = UnknownFaceDeduplicator(sim_threshold=UNKNOWN_DEDUP_SIM, window_s=UNKNOWN_DEDUP_WINDOW_S)
unknown_dedup_exit = UnknownFaceDeduplicator(sim_threshold=UNKNOWN_DEDUP_SIM, window_s=UNKNOWN_DEDUP_WINDOW_S)


@asynccontextmanager
async def lifespan(app):
    # Recover presence state from today's movement_log before starting cameras
    movement_log_db.recover_presence(presence_tracker)
    movement_log_db.start()
    recognizer_entry.start()
    recognizer_exit.start()
    attendance_db.start()
    unknown_face_db.start()
    # Start embeddings watchdog
    global _emb_watch_thread
    _emb_watch_stop.clear()
    _emb_watch_thread = threading.Thread(target=_embedding_watchdog, args=(EMPLOYEE_JSON_PATH, 2.0), daemon=True)
    _emb_watch_thread.start()
    try:
        yield
    finally:
        recognizer_entry.stop()
        recognizer_exit.stop()
        try:
            attendance_db.stop()
        except Exception:
            pass
        try:
            unknown_face_db.stop()
        except Exception:
            pass
        try:
            movement_log_db.stop()
        except Exception:
            pass
        try:
            _emb_watch_stop.set()
            if _emb_watch_thread is not None:
                _emb_watch_thread.join(timeout=2.0)
        except Exception:
            pass


app = FastAPI(title="Face Identification Service (CPU, YuNet+InsightFace)", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/status")
def get_status():
    return {
        "entry": recognizer_entry.get_status(),
        "exit": recognizer_exit.get_status(),
    }


@app.post("/api/reload")
def reload_embeddings():
    s1 = recognizer_entry.reload_known()
    s2 = recognizer_exit.reload_known()
    return {"entry": s1, "exit": s2}


@app.get("/api/known")
def list_known():
    return recognizer_entry.list_known()


@app.get("/api/presence")
def api_presence():
    return {"present": presence_tracker.list_present()}


# ---------- Embeddings Watchdog (auto-reload on JSON change) ----------

_emb_watch_stop = threading.Event()
_emb_watch_thread: threading.Thread | None = None


def _embedding_watchdog(path: str, interval_s: float = 2.0) -> None:
    last_mtime = None
    while not _emb_watch_stop.is_set():
        try:
            if os.path.exists(path):
                mtime = os.path.getmtime(path)
                if last_mtime is None:
                    last_mtime = mtime
                elif mtime != last_mtime:
                    last_mtime = mtime
                    try:
                        s1 = recognizer_entry.reload_known()
                        s2 = recognizer_exit.reload_known()
                        logging.info("Embeddings JSON changed. Reloaded: entry=%s exit=%s", s1, s2)
                    except Exception as ex:
                        logging.exception("Failed to auto-reload embeddings: %s", ex)
            else:
                last_mtime = None
        except Exception:
            pass
        _emb_watch_stop.wait(interval_s)


# ---------- Embedding API (YuNet detection + 5-point align + InsightFace embed) ----------

_embed_lock = threading.RLock()
_embed_app: Any = None
_embed_rec_model: Any = None
_embed_yunet: Any = None


def _get_embedder():
    global _embed_app, _embed_rec_model
    with _embed_lock:
        if _embed_app is not None:
            return _embed_app
        try:
            import insightface
            from insightface.app import FaceAnalysis
        except Exception as ex:
            logging.exception("insightface not available for embed: %s", ex)
            return None
        try:
            app_local = FaceAnalysis(name=INSIGHTFACE_MODEL, providers=INSIGHTFACE_PROVIDERS)
        except TypeError:
            app_local = FaceAnalysis(name=INSIGHTFACE_MODEL)
        try:
            app_local.prepare(ctx_id=-1, det_size=(640, 640))
        except TypeError:
            try:
                app_local.prepare(ctx_id=-1)
            except Exception:
                try:
                    app_local.prepare(det_size=(640, 640))
                except Exception:
                    app_local.prepare(ctx_id=-1)
        # Extract recognition model for direct embedding (bypasses double detection)
        if hasattr(app_local, 'models') and isinstance(app_local.models, dict):
            rec = app_local.models.get('recognition')
            if rec is not None and hasattr(rec, 'get_feat'):
                _embed_rec_model = rec
                logging.info("API embed: extracted recognition model for direct embedding")
        _embed_app = app_local
        return _embed_app


def _get_embedding_direct_api(aligned_face: np.ndarray) -> Optional[np.ndarray]:
    """
    Get face embedding directly from the recognition model without re-detection.
    For use in the /api/embed endpoint.
    
    Args:
        aligned_face: A 112x112 BGR aligned face image
    
    Returns:
        L2-normalized embedding vector, or None if extraction fails
    """
    global _embed_rec_model
    if _embed_rec_model is None:
        return None
    try:
        embedding = _embed_rec_model.get_feat(aligned_face)
        emb = np.asarray(embedding, dtype=np.float32).flatten()
        # L2 normalize
        nrm = np.linalg.norm(emb)
        if nrm > 1e-12:
            emb = emb / nrm
        return emb
    except Exception as ex:
        logging.debug("API direct embedding extraction failed: %s", ex)
        return None


def _get_yunet():
    global _embed_yunet
    with _embed_lock:
        if _embed_yunet is not None:
            return _embed_yunet
        try:
            backend_id = int(getattr(cv2.dnn, "DNN_BACKEND_DEFAULT", 0))
            target_id = int(getattr(cv2.dnn, "DNN_TARGET_CPU", 0))
            det = cv2.FaceDetectorYN.create(
                YUNET_MODEL_PATH,
                "",
                (int(YUNET_INPUT_SIZE[0]), int(YUNET_INPUT_SIZE[1])),
                float(YUNET_SCORE_THRESHOLD),
                float(YUNET_NMS_THRESHOLD),
                int(YUNET_TOPK),
                backend_id,
                target_id,
            )
            det.setInputSize((int(YUNET_INPUT_SIZE[0]), int(YUNET_INPUT_SIZE[1])))
            _embed_yunet = det
            return _embed_yunet
        except Exception as ex:
            logging.error("Failed to create YuNet detector for embed: %s", ex)
            return None


def _decode_image_from_data_url(data_url: str) -> Optional[Any]:
    try:
        s = data_url.strip()
        if s.startswith("data:image"):
            idx = s.find(",")
            if idx != -1:
                s = s[idx + 1:]
        buf = base64.b64decode(s)
        arr = np.frombuffer(buf, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


@app.post("/api/embed")
def api_embed(payload: Dict[str, Any]):
    """
    Request JSON: {"image_data": "data:image/jpeg;base64,..."}
    Response JSON: {"embedding": [...], "dim": D, "det_score": float}
    """
    img_data = payload.get("image_data")
    if not img_data:
        raise HTTPException(status_code=400, detail="image_data required")

    raw_len = len(str(img_data)) if img_data is not None else 0
    if EMBED_DEBUG_LOG:
        logging.info("embed_api: request received (image_data_len=%d)", raw_len)

    img = _decode_image_from_data_url(str(img_data))
    if img is None:
        if EMBED_DEBUG_LOG:
            logging.warning("embed_api: invalid image data (decode failed)")
        raise HTTPException(status_code=400, detail="invalid image data")

    det = _get_yunet()
    if det is None:
        raise HTTPException(status_code=500, detail="YuNet detector unavailable")
    resized, scale, pad_x, pad_y = _letterbox_resize(img, YUNET_INPUT_SIZE)
    t0 = time.perf_counter()
    retval, faces = det.detect(resized)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if EMBED_DEBUG_LOG:
        try:
            n = 0 if faces is None else len(faces)
            scores = []
            if faces is not None and n > 0:
                scores = [float(faces[i][14]) for i in range(min(5, n))]
            logging.info("embed_api: detect faces=%d det_ms=%.1f scores(top)=%s", n, dt_ms, scores)
        except Exception:
            pass
    if faces is None or len(faces) == 0:
        return {"embedding": None, "dim": 0, "det_score": 0.0}
    faces = sorted(list(faces), key=lambda f: float(f[14]), reverse=True)
    f = faces[0]
    if float(f[14]) < float(EMBED_DET_SCORE_THRESHOLD):
        if EMBED_DEBUG_LOG:
            logging.info(
                "embed_api: best face below threshold score=%.3f thr=%.3f",
                float(f[14]), float(EMBED_DET_SCORE_THRESHOLD),
            )
        return {"embedding": None, "dim": 0, "det_score": float(f[14])}

    # Parse landmarks and map to original
    # YuNet output order is: right_eye, left_eye, nose, right_mouth, left_mouth
    r_eye = (float(f[4]), float(f[5]))
    l_eye = (float(f[6]), float(f[7]))
    nose = (float(f[8]), float(f[9]))
    r_m = (float(f[10]), float(f[11]))
    l_m = (float(f[12]), float(f[13]))
    # IMPORTANT: YuNet uses person's perspective (l_eye = person's left = image right)
    # but norm_crop expects image perspective (left = image left)
    # So we swap: r_eye -> position 0 (image left), l_eye -> position 1 (image right)
    landmarks5 = np.array([
        _map_point_to_original(r_eye[0], r_eye[1], scale, pad_x, pad_y),  # image-left eye
        _map_point_to_original(l_eye[0], l_eye[1], scale, pad_x, pad_y),  # image-right eye
        _map_point_to_original(nose[0], nose[1], scale, pad_x, pad_y),
        _map_point_to_original(r_m[0], r_m[1], scale, pad_x, pad_y),      # image-left mouth
        _map_point_to_original(l_m[0], l_m[1], scale, pad_x, pad_y),      # image-right mouth
    ], dtype=np.float32)

    try:
        from insightface.utils import face_align
        aligned = face_align.norm_crop(img, landmarks5, image_size=112)
    except Exception as ex:
        logging.error("alignment failed: %s", ex)
        raise HTTPException(status_code=500, detail="alignment failed")
    if EMBED_DEBUG_LOG:
        try:
            ah, aw = aligned.shape[:2]
            logging.info("embed_api: aligned crop created %dx%d", aw, ah)
        except Exception:
            pass

    app_local = _get_embedder()
    if app_local is None:
        raise HTTPException(status_code=500, detail="embedder unavailable")

    # Use direct embedding extraction (bypasses double detection issue)
    emb = _get_embedding_direct_api(aligned)
    
    if emb is not None:
        if EMBED_DEBUG_LOG:
            try:
                logging.info("embed_api: direct embedding extracted dim=%d l2=%.3f", int(emb.shape[0]), float(np.linalg.norm(emb)))
            except Exception:
                pass
    else:
        # Fallback to old method if direct extraction unavailable
        if EMBED_DEBUG_LOG:
            logging.info("embed_api: using fallback method (FaceAnalysis.get)")
        faces2 = app_local.get(aligned)
        if EMBED_DEBUG_LOG:
            try:
                logging.info("embed_api: embedder faces_out=%d", 0 if not faces2 else len(faces2))
            except Exception:
                pass
        if not faces2:
            return {"embedding": None, "dim": 0, "det_score": float(f[14])}
        face2 = faces2[0]
        emb = getattr(face2, "normed_embedding", None)
        if emb is None:
            emb = getattr(face2, "embedding", None)
            if emb is not None:
                emb = np.asarray(emb, dtype=np.float32)
                nrm = np.linalg.norm(emb)
                if nrm > 1e-12:
                    emb = emb / nrm
    
    if emb is None:
        if EMBED_DEBUG_LOG:
            logging.info("embed_api: embedding extraction failed")
        return {"embedding": None, "dim": 0, "det_score": float(f[14])}
    emb = np.asarray(emb, dtype=np.float32).reshape(-1)
    if EMBED_DEBUG_LOG:
        try:
            logging.info("embed_api: embedding dim=%d l2=%.3f", int(emb.shape[0]), float(np.linalg.norm(emb)))
        except Exception:
            pass
    return {
        "embedding": [float(x) for x in emb.tolist()],
        "dim": int(emb.shape[0]),
        "det_score": float(f[14]),
        "detect_ms": float(dt_ms),
    }


# ---------- Employee Management API Endpoints ----------


@app.post("/api/register")
def api_register(payload: Dict[str, Any]):
    """Register a new employee: detect, align, embed, augment, upload S3, insert DB, rebuild JSON.

    Request: {"employee_id": "EMP050", "organization_id": 1, "image_data": "data:image/jpeg;base64,..."}
    """
    employee_id = payload.get("employee_id")
    if not employee_id:
        raise HTTPException(status_code=400, detail="employee_id required")
    organization_id = int(payload.get("organization_id", ORGANIZATION_ID))
    image_data = payload.get("image_data")
    if not image_data:
        raise HTTPException(status_code=400, detail="image_data required")

    logging.info("api_register: starting for employee_id=%s org=%d", employee_id, organization_id)
    result = _process_face_registration(str(image_data), str(employee_id), organization_id)
    logging.info("api_register: result ok=%s employee_id=%s embeddings=%s",
                 result.get("ok"), employee_id, result.get("embeddings_count"))
    return result


@app.post("/api/replace-face")
def api_replace_face(payload: Dict[str, Any]):
    """Replace all face data for an employee with a new image.

    Deletes old employee_faces rows + S3 images, then runs full registration pipeline.
    Attendance records are NOT touched.

    Request: {"employee_id": "EMP050", "organization_id": 1, "image_data": "data:image/jpeg;base64,..."}
    """
    employee_id = payload.get("employee_id")
    if not employee_id:
        raise HTTPException(status_code=400, detail="employee_id required")
    organization_id = int(payload.get("organization_id", ORGANIZATION_ID))
    image_data = payload.get("image_data")
    if not image_data:
        raise HTTPException(status_code=400, detail="image_data required")

    logging.info("api_replace_face: starting for employee_id=%s org=%d", employee_id, organization_id)

    # 1. Delete old DB rows
    deleted_rows = _delete_employee_faces(str(employee_id), organization_id)
    logging.info("api_replace_face: deleted %d old face rows for %s", deleted_rows, employee_id)

    # 2. Delete old S3 images
    deleted_s3 = _delete_s3_prefix(organization_id, str(employee_id))
    logging.info("api_replace_face: deleted %d old S3 objects for %s", deleted_s3, employee_id)

    # 3. Run registration pipeline with new image
    result = _process_face_registration(str(image_data), str(employee_id), organization_id)
    result["deleted_old"] = deleted_rows
    logging.info("api_replace_face: result ok=%s employee_id=%s embeddings=%s deleted_old=%d",
                 result.get("ok"), employee_id, result.get("embeddings_count"), deleted_rows)
    return result


@app.post("/api/assign-unknown")
def api_assign_unknown(payload: Dict[str, Any]):
    """Assign an unknown face embedding to an existing employee.

    Copies embedding from unknown_faces to employee_faces (is_primary=false),
    then deletes the unknown face record.

    Request: {"unknown_face_id": "uuid-...", "employee_id": "EMP050", "organization_id": 1}
    """
    unknown_face_id = payload.get("unknown_face_id")
    if not unknown_face_id:
        raise HTTPException(status_code=400, detail="unknown_face_id required")
    employee_id = payload.get("employee_id")
    if not employee_id:
        raise HTTPException(status_code=400, detail="employee_id required")
    organization_id = int(payload.get("organization_id", ORGANIZATION_ID))

    logging.info("api_assign_unknown: unknown_id=%s -> employee_id=%s org=%d",
                 unknown_face_id, employee_id, organization_id)

    # 1. Fetch the unknown face record
    unknown = _fetch_unknown_face(str(unknown_face_id))
    if unknown is None:
        raise HTTPException(status_code=404, detail="unknown face not found")

    # 2. Parse embedding
    raw_emb = unknown.get("embedding")
    if raw_emb is None:
        raise HTTPException(status_code=400, detail="unknown face has no embedding")
    if isinstance(raw_emb, str):
        try:
            emb_list = json.loads(raw_emb)
        except Exception:
            raise HTTPException(status_code=400, detail="cannot parse embedding")
    elif isinstance(raw_emb, list):
        emb_list = raw_emb
    else:
        raise HTTPException(status_code=400, detail="unexpected embedding format")

    det_score = float(unknown.get("det_score", 0.0))
    old_bbox_url = unknown.get("bbox_image_url") or ""

    # 3. Copy the bbox image from unknown_faces/ to faces/{org}/{employee_id}/ in S3
    new_image_url = ""
    if old_bbox_url:
        try:
            s3 = _get_s3_client()
            if s3 is not None:
                # Extract old key from the full URL
                idx = old_bbox_url.find(S3_BUCKET + "/")
                if idx >= 0:
                    old_key = old_bbox_url[idx + len(S3_BUCKET) + 1:]
                    new_filename = f"assigned_{unknown_face_id}.jpg"
                    new_key = f"faces/{organization_id}/{employee_id}/{new_filename}"
                    # Copy object within the same bucket
                    s3.copy_object(
                        Bucket=S3_BUCKET,
                        CopySource={"Bucket": S3_BUCKET, "Key": old_key},
                        Key=new_key,
                        ContentType="image/jpeg",
                    )
                    new_image_url = f"{S3_ENDPOINT}/{S3_BUCKET}/{new_key}"
                    # Delete the old object from unknown_faces/
                    try:
                        s3.delete_object(Bucket=S3_BUCKET, Key=old_key)
                        logging.info("assign_unknown: moved S3 image %s -> %s", old_key, new_key)
                    except Exception as del_ex:
                        logging.warning("assign_unknown: copied but failed to delete old S3 key %s: %s", old_key, del_ex)
                else:
                    logging.warning("assign_unknown: could not parse S3 key from URL %s", old_bbox_url)
        except Exception as ex:
            logging.warning("assign_unknown: S3 copy failed, using original URL: %s", ex)
    # Fall back to original URL if copy failed
    if not new_image_url:
        new_image_url = old_bbox_url

    # 4. Insert into employee_faces as non-primary
    new_face_id = _insert_employee_face(
        str(employee_id), organization_id, emb_list,
        new_image_url, False, det_score,
    )
    if not new_face_id:
        raise HTTPException(status_code=500, detail="failed to insert employee face")

    # 5. Delete the unknown face DB record
    deleted = _delete_unknown_face_row(str(unknown_face_id))
    if not deleted:
        logging.warning("api_assign_unknown: failed to delete unknown face %s (may already be gone)", unknown_face_id)

    # 6. Rebuild JSON + reload matrix
    rebuild_result = _rebuild_and_reload(organization_id)

    logging.info("api_assign_unknown: done. new_face_id=%s rebuild_ok=%s", new_face_id, rebuild_result.get("ok"))
    return {
        "ok": True,
        "employee_id": str(employee_id),
        "source_unknown_id": str(unknown_face_id),
        "new_face_data_id": new_face_id,
        "rebuild": rebuild_result,
    }


@app.post("/api/rebuild")
def api_rebuild(payload: Optional[Dict[str, Any]] = None):
    """Manually trigger employee JSON rebuild + matrix reload.

    Normally not needed since register/replace/assign do this automatically.
    """
    org_id = ORGANIZATION_ID
    if isinstance(payload, dict):
        try:
            org_id = int(payload.get("organization_id", ORGANIZATION_ID))
        except Exception:
            pass
    result = _rebuild_and_reload(org_id)
    return result


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    port = int(os.getenv("IDENTIFICATION_CPU_YUNET_PORT", os.getenv("PORT", "8010")))
    uvicorn.run(app, host="0.0.0.0", port=port)


