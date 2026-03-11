"""
Face Embeddings Regeneration with Data Augmentation

This script:
1. Downloads primary face images from S3
2. Applies 5 augmentation variations per image
3. Generates InsightFace embeddings for all images
4. Updates the database with new embeddings
5. Uploads augmented images to S3
6. Rebuilds the JSON file for runtime face recognition
"""

import os
import sys
import json
import shutil
import logging
import uuid
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
import time
from io import BytesIO

import numpy as np
import cv2
import psycopg2
from psycopg2.extras import RealDictCursor
import boto3
from botocore.config import Config as BotoConfig

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    _env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    load_dotenv(_env_path, override=True)
    load_dotenv()
except Exception:
    pass

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# ===================== Configuration =====================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# PostgreSQL configuration
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "194.233.88.3")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_USER = os.getenv("POSTGRES_USER", "attendance_user")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")
POSTGRES_DB = os.getenv("POSTGRES_DB", "attendance_db")

# S3 configuration
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "https://s3.ap-southeast-1.idrivee2.com")
S3_REGION = os.getenv("S3_REGION", "ap-southeast-1")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY_ID", "")
S3_SECRET_KEY = os.getenv("S3_SECRET_ACCESS_KEY", "")
S3_BUCKET = os.getenv("S3_BUCKET_NAME", "attendance")

# InsightFace configuration
INSIGHTFACE_MODEL = os.getenv("INSIGHTFACE_MODEL", "buffalo_l")
INSIGHTFACE_PROVIDERS = ["CPUExecutionProvider"]

# YuNet configuration (MUST match runtime in identification.py)
YUNET_MODEL_PATH = os.getenv("YUNET_MODEL_PATH", os.path.join(BASE_DIR, "yunet", "face_detection_yunet_2023mar.onnx"))
# Parse YUNET_INPUT_SIZE from env (format: WxH or W,H)
def _parse_yunet_size():
    raw = os.getenv("YUNET_INPUT_SIZE", "960x960")
    try:
        if "x" in raw:
            w, h = raw.split("x")
        elif "," in raw:
            w, h = raw.split(",")
        else:
            return (960, 960)
        return (int(w.strip()), int(h.strip()))
    except Exception:
        return (960, 960)
YUNET_INPUT_SIZE = _parse_yunet_size()
YUNET_SCORE_THRESHOLD = 0.7
YUNET_NMS_THRESHOLD = 0.3
YUNET_TOPK = 5000

# Paths
TEMP_FACES_DIR = os.path.join(BASE_DIR, "temp_faces")
EMPLOYEE_JSON_PATH = os.getenv("EMPLOYEE_JSON_PATH", os.path.join(BASE_DIR, "employee_face_data_org1.json"))

# Organization
ORGANIZATION_ID = int(os.getenv("ORGANIZATION_ID", "1"))

# Number of augmentation variations per image
NUM_AUGMENTATIONS = 5


# ===================== S3 Client =====================

_s3_client = None

def get_s3_client():
    """Get or create S3 client singleton."""
    global _s3_client
    if _s3_client is not None:
        return _s3_client
    try:
        _s3_client = boto3.client(
            's3',
            endpoint_url=S3_ENDPOINT,
            region_name=S3_REGION,
            aws_access_key_id=S3_ACCESS_KEY,
            aws_secret_access_key=S3_SECRET_KEY,
            config=BotoConfig(signature_version='s3v4')
        )
        logger.info("S3 client initialized: endpoint=%s bucket=%s", S3_ENDPOINT, S3_BUCKET)
        return _s3_client
    except Exception as ex:
        logger.error("Failed to create S3 client: %s", ex)
        return None


def download_from_s3(s3_url: str, local_path: str) -> bool:
    """Download a file from S3 to local path."""
    s3 = get_s3_client()
    if s3 is None:
        return False
    
    try:
        # Parse S3 URL to get the key
        # URL format: https://s3.ap-southeast-1.idrivee2.com/attendance/path/to/file.jpg
        # or s3://bucket/path/to/file.jpg
        if s3_url.startswith('s3://'):
            # s3://bucket/key format
            parts = s3_url[5:].split('/', 1)
            bucket = parts[0]
            key = parts[1] if len(parts) > 1 else ''
        elif S3_ENDPOINT in s3_url:
            # Full URL format
            url_without_endpoint = s3_url.replace(S3_ENDPOINT + '/', '')
            parts = url_without_endpoint.split('/', 1)
            bucket = parts[0]
            key = parts[1] if len(parts) > 1 else ''
        else:
            # Assume it's just the key
            bucket = S3_BUCKET
            key = s3_url
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        
        logger.debug("Downloading s3://%s/%s to %s", bucket, key, local_path)
        s3.download_file(bucket, key, local_path)
        return True
    except Exception as ex:
        logger.error("Failed to download from S3 (%s): %s", s3_url, ex)
        return False


def download_from_s3_key(s3_key: str, local_path: str) -> bool:
    """Download a file from S3 using just the key."""
    s3 = get_s3_client()
    if s3 is None:
        return False
    
    try:
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        s3.download_file(S3_BUCKET, s3_key, local_path)
        return True
    except Exception as ex:
        logger.error("Failed to download from S3 (key=%s): %s", s3_key, ex)
        return False


def list_employee_face_images(employee_id: str, organization_id: int) -> List[str]:
    """List all face images for an employee in S3."""
    s3 = get_s3_client()
    if s3 is None:
        return []
    
    try:
        prefix = f"faces/{organization_id}/{employee_id}/"
        response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=prefix)
        
        if 'Contents' not in response:
            return []
        
        # Filter for FACE- images only (primary uploads, not unknown face matches)
        face_keys = []
        for obj in response['Contents']:
            key = obj['Key']
            filename = key.split('/')[-1]
            if filename.startswith('FACE-'):
                face_keys.append(key)
        
        # Sort by filename to get consistent ordering
        face_keys.sort()
        return face_keys
    except Exception as ex:
        logger.error("Failed to list S3 objects for %s: %s", employee_id, ex)
        return []


def upload_to_s3(local_path: str, s3_key: str) -> Optional[str]:
    """Upload a file to S3 and return the full URL."""
    s3 = get_s3_client()
    if s3 is None:
        return None
    
    try:
        s3.upload_file(
            local_path,
            S3_BUCKET,
            s3_key,
            ExtraArgs={'ContentType': 'image/jpeg'}
        )
        full_url = f"{S3_ENDPOINT}/{S3_BUCKET}/{s3_key}"
        logger.debug("Uploaded to %s", full_url)
        return full_url
    except Exception as ex:
        logger.error("Failed to upload to S3 (%s): %s", s3_key, ex)
        return None


# ===================== Database =====================

class DatabaseManager:
    """Manage PostgreSQL database connections and queries."""
    
    def __init__(self):
        self.connection = None
        self.cursor = None
    
    def connect(self) -> bool:
        """Establish database connection."""
        try:
            self.connection = psycopg2.connect(
                host=POSTGRES_HOST,
                port=POSTGRES_PORT,
                user=POSTGRES_USER,
                password=POSTGRES_PASSWORD,
                database=POSTGRES_DB,
                cursor_factory=RealDictCursor
            )
            self.cursor = self.connection.cursor()
            logger.info("Connected to PostgreSQL at %s:%s/%s", POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB)
            return True
        except Exception as e:
            logger.error("Database connection failed: %s", e)
            return False
    
    def close(self):
        """Close database connection."""
        try:
            if self.cursor:
                self.cursor.close()
            if self.connection:
                self.connection.close()
            logger.info("Database connection closed")
        except Exception as e:
            logger.error("Error closing database connection: %s", e)
    
    def get_primary_face_images(self, organization_id: int) -> List[Dict[str, Any]]:
        """Get all primary face images for active employees."""
        if not self.cursor:
            return []
        
        try:
            sql = """
                SELECT 
                    ef.face_data_id::text as face_data_id,
                    ef.employee_id,
                    ef.face_image_url,
                    ef.face_descriptor,
                    e.employee_name
                FROM employee_faces ef
                JOIN employees e ON ef.employee_id = e.employee_id
                WHERE ef.organization_id = %s 
                  AND ef.is_primary = true
                  AND e.is_active = true
                ORDER BY ef.employee_id
            """
            self.cursor.execute(sql, [organization_id])
            results = self.cursor.fetchall()
            logger.info("Found %d primary face images for organization %d", len(results), organization_id)
            return [dict(row) for row in results]
        except Exception as e:
            logger.error("Failed to get primary face images: %s", e)
            return []
    
    def get_active_employees(self, organization_id: int) -> List[Dict[str, Any]]:
        """Get all active employees for the organization."""
        if not self.cursor:
            return []
        
        try:
            sql = """
                SELECT employee_id, employee_name
                FROM employees
                WHERE organization_id = %s AND is_active = true
                ORDER BY employee_id
            """
            self.cursor.execute(sql, [organization_id])
            results = self.cursor.fetchall()
            logger.info("Found %d active employees for organization %d", len(results), organization_id)
            return [dict(row) for row in results]
        except Exception as e:
            logger.error("Failed to get active employees: %s", e)
            return []
    
    def delete_non_primary_faces(self, organization_id: int) -> int:
        """Delete all non-primary face records for the organization."""
        if not self.cursor:
            return 0
        
        try:
            sql = """
                DELETE FROM employee_faces 
                WHERE organization_id = %s
                  AND is_primary = false
                  AND employee_id IN (
                      SELECT employee_id FROM employees 
                      WHERE organization_id = %s AND is_active = true
                  )
            """
            self.cursor.execute(sql, [organization_id, organization_id])
            deleted_count = self.cursor.rowcount
            self.connection.commit()
            logger.info("Deleted %d non-primary face records", deleted_count)
            return deleted_count
        except Exception as e:
            logger.error("Failed to delete non-primary faces: %s", e)
            self.connection.rollback()
            return 0
    
    def insert_face_embedding(self, employee_id: str, organization_id: int,
                              face_descriptor: List[float], face_image_url: str,
                              is_primary: bool = False, face_quality_score: float = 0.9) -> bool:
        """Insert a new face embedding record."""
        if not self.cursor:
            return False
        
        try:
            # Use proper UUID format for face_data_id
            face_data_id = str(uuid.uuid4())
            sql = """
                INSERT INTO employee_faces 
                (face_data_id, employee_id, organization_id, face_descriptor, face_image_url, is_primary, face_quality_score)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """
            descriptor_json = json.dumps(face_descriptor)
            self.cursor.execute(sql, [
                face_data_id, employee_id, organization_id,
                descriptor_json, face_image_url, is_primary, face_quality_score
            ])
            return True
        except Exception as e:
            logger.error("Failed to insert face embedding for %s: %s", employee_id, e)
            # Rollback the failed transaction so we can continue
            try:
                self.connection.rollback()
            except Exception:
                pass
            return False
    
    def commit(self):
        """Commit the current transaction."""
        if self.connection:
            self.connection.commit()
    
    def rollback(self):
        """Rollback the current transaction."""
        if self.connection:
            self.connection.rollback()


# ===================== Face Embedding Generation =====================

def _letterbox_resize(img: np.ndarray, target_size: Tuple[int, int]) -> Tuple[np.ndarray, float, int, int]:
    """
    Resize image with letterboxing to target size.
    MUST be identical to identification.py _letterbox_resize for consistent embeddings.
    Returns: (resized_image, scale, pad_x, pad_y)
    """
    try:
        h, w = img.shape[:2]
        tw = int(target_size[0])
        th = int(target_size[1])
        # Early return if already correct size
        if w == tw and h == th:
            return img, 1.0, 0, 0
        scale = min(tw / float(w), th / float(h))
        # Use rounding (not truncation) to match runtime
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        # Use INTER_AREA for downscaling, INTER_LINEAR for upscaling (matches runtime)
        resized = cv2.resize(
            img,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
        # Use BLACK background (zeros) to match runtime - NOT gray!
        canvas = np.zeros((th, tw, 3), dtype=resized.dtype)
        pad_x = (tw - new_w) // 2
        pad_y = (th - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        return canvas, float(scale), int(pad_x), int(pad_y)
    except Exception:
        fallback = cv2.resize(img, (int(target_size[0]), int(target_size[1])), interpolation=cv2.INTER_AREA)
        return fallback, 0.0, 0, 0


def _map_point_to_original(px: float, py: float, scale: float, pad_x: int, pad_y: int) -> Tuple[int, int]:
    """
    Map a point from letterboxed coordinates back to original image coordinates.
    MUST be identical to identification.py for consistent embeddings.
    """
    x = (float(px) - float(pad_x)) / float(scale) if scale > 0 else float(px)
    y = (float(py) - float(pad_y)) / float(scale) if scale > 0 else float(py)
    return int(round(x)), int(round(y))


class FaceEmbeddingGenerator:
    """
    Generate face embeddings using YuNet + norm_crop + InsightFace recognition.
    
    CRITICAL: This must match the runtime flow in identification.py exactly:
    1. YuNet for face detection (to get 5-point landmarks)
    2. face_align.norm_crop() for alignment to 112x112
    3. rec_model.get_feat() for embedding extraction
    """
    
    def __init__(self):
        self._yunet = None
        self._rec_model = None
        self._initialized = False
    
    def initialize(self) -> bool:
        """Initialize YuNet detector and InsightFace recognition model."""
        try:
            # Step 1: Initialize YuNet detector (SAME as runtime)
            logger.info("Initializing YuNet detector: %s", YUNET_MODEL_PATH)
            if not os.path.exists(YUNET_MODEL_PATH):
                logger.error("YuNet model not found: %s", YUNET_MODEL_PATH)
                return False
            
            backend_id = int(getattr(cv2.dnn, "DNN_BACKEND_DEFAULT", 0))
            target_id = int(getattr(cv2.dnn, "DNN_TARGET_CPU", 0))
            self._yunet = cv2.FaceDetectorYN.create(
                YUNET_MODEL_PATH,
                "",
                (int(YUNET_INPUT_SIZE[0]), int(YUNET_INPUT_SIZE[1])),
                float(YUNET_SCORE_THRESHOLD),
                float(YUNET_NMS_THRESHOLD),
                int(YUNET_TOPK),
                backend_id,
                target_id,
            )
            self._yunet.setInputSize((int(YUNET_INPUT_SIZE[0]), int(YUNET_INPUT_SIZE[1])))
            logger.info("YuNet detector initialized: %dx%d", YUNET_INPUT_SIZE[0], YUNET_INPUT_SIZE[1])
            
            # Step 2: Initialize InsightFace and extract recognition model only
            import insightface
            from insightface.app import FaceAnalysis
            
            logger.info("Initializing InsightFace recognition model: %s", INSIGHTFACE_MODEL)
            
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
                    app.prepare(det_size=(640, 640))
            
            # Extract ONLY the recognition model (we use YuNet for detection)
            self._rec_model = None
            if hasattr(app, 'models') and isinstance(app.models, dict):
                rec = app.models.get('recognition')
                if rec is not None and hasattr(rec, 'get_feat'):
                    self._rec_model = rec
                    logger.info("Recognition model extracted: buffalo_l/w600k_r50")
            
            if self._rec_model is None:
                logger.error("Failed to extract recognition model from InsightFace")
                return False
            
            self._initialized = True
            logger.info("Face embedding generator initialized (YuNet + norm_crop + InsightFace)")
            return True
        except Exception as ex:
            logger.error("Failed to initialize face embedding generator: %s", ex)
            return False
    
    def get_embedding_from_image(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Get face embedding from an image using YuNet + norm_crop + InsightFace.
        
        This MUST match the runtime flow in identification.py exactly:
        1. Letterbox resize to 640x640
        2. YuNet detection to get 5-point landmarks
        3. Map landmarks back to original coordinates
        4. face_align.norm_crop() to align face to 112x112
        5. rec_model.get_feat() to extract embedding
        6. L2 normalize
        
        Args:
            image: BGR image as numpy array
        
        Returns:
            L2-normalized 512-dim embedding vector, or None if extraction fails
        """
        if not self._initialized:
            return None
        
        try:
            # Step 1: Letterbox resize (SAME as runtime)
            resized, scale, pad_x, pad_y = _letterbox_resize(image, YUNET_INPUT_SIZE)
            
            # Step 2: YuNet detection (SAME as runtime)
            retval, faces = self._yunet.detect(resized)
            
            if faces is None or len(faces) == 0:
                logger.warning("No face detected by YuNet")
                return None
            
            # Get best face (highest score)
            faces = sorted(list(faces), key=lambda f: float(f[14]), reverse=True)
            f = faces[0]
            det_score = float(f[14])
            
            if det_score < YUNET_SCORE_THRESHOLD:
                logger.warning("Face detection score too low: %.3f < %.3f", det_score, YUNET_SCORE_THRESHOLD)
                return None
            
            # Step 3: Parse YuNet landmarks and map to original coordinates
            # YuNet output order: right_eye, left_eye, nose, right_mouth, left_mouth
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
            
            # Step 4: Align face using norm_crop (SAME as runtime)
            from insightface.utils import face_align
            aligned = face_align.norm_crop(image, landmarks5, image_size=112)
            
            if aligned is None:
                logger.warning("Face alignment failed")
                return None
            
            # Step 5: Extract embedding using recognition model (SAME as runtime)
            embedding = self._rec_model.get_feat(aligned)
            emb = np.asarray(embedding, dtype=np.float32).flatten()
            
            # Step 6: L2 normalize (SAME as runtime)
            nrm = np.linalg.norm(emb)
            if nrm > 1e-12:
                emb = emb / nrm
            
            return emb
        except Exception as ex:
            logger.error("Failed to extract embedding: %s", ex)
            return None
    
    def get_embedding_direct(self, aligned_face: np.ndarray) -> Optional[np.ndarray]:
        """
        Get face embedding directly from aligned face image (112x112).
        
        Args:
            aligned_face: A 112x112 BGR aligned face image
        
        Returns:
            L2-normalized embedding vector, or None if extraction fails
        """
        if self._rec_model is None:
            return None
        
        try:
            embedding = self._rec_model.get_feat(aligned_face)
            emb = np.asarray(embedding, dtype=np.float32).flatten()
            # L2 normalize
            nrm = np.linalg.norm(emb)
            if nrm > 1e-12:
                emb = emb / nrm
            return emb
        except Exception as ex:
            logger.error("Direct embedding extraction failed: %s", ex)
            return None


# ===================== Data Augmentation =====================

class DataAugmentor:
    """Apply data augmentation to face images."""
    
    def __init__(self, num_variations: int = 5):
        self.num_variations = num_variations
        self._augmentations = self._create_augmentations()
    
    def _create_augmentations(self) -> List[Any]:
        """Create augmentation pipelines for each variation."""
        try:
            import albumentations as A
            
            augmentations = [
                # Variation 1: Brightness adjustment
                A.Compose([
                    A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.1, p=1.0),
                ]),
                # Variation 2: Contrast adjustment  
                A.Compose([
                    A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.25, p=1.0),
                ]),
                # Variation 3: Slight rotation
                A.Compose([
                    A.Rotate(limit=12, border_mode=cv2.BORDER_REPLICATE, p=1.0),
                ]),
                # Variation 4: Color jitter (hue, saturation)
                A.Compose([
                    A.HueSaturationValue(hue_shift_limit=12, sat_shift_limit=25, val_shift_limit=15, p=1.0),
                ]),
                # Variation 5: Gaussian blur + slight brightness
                A.Compose([
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.1, p=0.7),
                ]),
            ]
            
            logger.info("Created %d augmentation pipelines using albumentations", len(augmentations))
            return augmentations
        except ImportError:
            logger.warning("albumentations not installed, using OpenCV-based augmentations")
            return self._create_opencv_augmentations()
    
    def _create_opencv_augmentations(self) -> List[Any]:
        """Fallback to OpenCV-based augmentations if albumentations not available."""
        return ['brightness', 'contrast', 'rotation', 'color', 'blur']
    
    def _apply_opencv_augmentation(self, image: np.ndarray, aug_type: str) -> np.ndarray:
        """Apply OpenCV-based augmentation."""
        result = image.copy()
        
        if aug_type == 'brightness':
            # Random brightness adjustment
            factor = np.random.uniform(0.8, 1.2)
            result = cv2.convertScaleAbs(result, alpha=factor, beta=0)
        
        elif aug_type == 'contrast':
            # Random contrast adjustment
            factor = np.random.uniform(0.8, 1.2)
            mean = np.mean(result)
            result = cv2.convertScaleAbs(result, alpha=factor, beta=(1 - factor) * mean)
        
        elif aug_type == 'rotation':
            # Slight rotation (±12 degrees)
            angle = np.random.uniform(-12, 12)
            h, w = result.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            result = cv2.warpAffine(result, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        
        elif aug_type == 'color':
            # Hue/saturation shift
            hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + np.random.uniform(-10, 10)) % 180
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * np.random.uniform(0.85, 1.15), 0, 255)
            result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        
        elif aug_type == 'blur':
            # Gaussian blur
            ksize = np.random.choice([3, 5])
            result = cv2.GaussianBlur(result, (ksize, ksize), 0)
        
        return result
    
    def augment(self, image: np.ndarray) -> List[Tuple[int, np.ndarray]]:
        """
        Apply all augmentations to an image.
        
        Args:
            image: BGR image as numpy array
        
        Returns:
            List of (variation_index, augmented_image) tuples
        """
        results = []
        
        for i, aug in enumerate(self._augmentations[:self.num_variations]):
            try:
                if isinstance(aug, str):
                    # OpenCV-based fallback
                    augmented = self._apply_opencv_augmentation(image, aug)
                else:
                    # Albumentations
                    augmented = aug(image=image)['image']
                results.append((i + 1, augmented))
            except Exception as ex:
                logger.error("Augmentation %d failed: %s", i + 1, ex)
        
        return results


# ===================== Main Pipeline =====================

def create_temp_directory():
    """Create temporary directory for face images."""
    if os.path.exists(TEMP_FACES_DIR):
        shutil.rmtree(TEMP_FACES_DIR)
    os.makedirs(TEMP_FACES_DIR, exist_ok=True)
    logger.info("Created temp directory: %s", TEMP_FACES_DIR)


def cleanup_temp_directory():
    """Clean up temporary directory."""
    if os.path.exists(TEMP_FACES_DIR):
        shutil.rmtree(TEMP_FACES_DIR)
        logger.info("Cleaned up temp directory")


def rebuild_json_file(db: DatabaseManager) -> bool:
    """Rebuild the employee face data JSON file."""
    try:
        sql = """
            SELECT 
                e.employee_name,
                e.employee_id,
                ef.face_data_id::text as face_data_id,
                ef.face_descriptor,
                (SELECT COUNT(*) FROM employee_faces ef2 
                 WHERE ef2.employee_id = e.employee_id) as total_embeddings
            FROM employees e
            JOIN employee_faces ef ON e.employee_id = ef.employee_id
            WHERE e.organization_id = %s
              AND e.is_active = true
            ORDER BY e.employee_id, ef.face_data_id
        """
        db.cursor.execute(sql, [ORGANIZATION_ID])
        results = db.cursor.fetchall()
        
        # Convert to list of dicts with normalized face descriptors
        rows = []
        for row in results:
            record = dict(row)
            # Parse face_descriptor if it's a string
            fd = record.get('face_descriptor')
            if isinstance(fd, str):
                try:
                    fd = json.loads(fd)
                except Exception:
                    pass
            # Ensure it's a flat list
            if isinstance(fd, list) and len(fd) > 0:
                while isinstance(fd[0], list):
                    fd = fd[0]
            record['face_descriptor'] = fd
            rows.append(record)
        
        # Write to JSON file
        with open(EMPLOYEE_JSON_PATH, 'w', encoding='utf-8') as f:
            json.dump(rows, f, ensure_ascii=False)
        
        logger.info("Rebuilt JSON file with %d records: %s", len(rows), EMPLOYEE_JSON_PATH)
        return True
    except Exception as e:
        logger.error("Failed to rebuild JSON file: %s", e)
        return False


def main():
    """Main pipeline execution."""
    logger.info("=" * 60)
    logger.info("Face Embeddings Regeneration Pipeline")
    logger.info("=" * 60)
    
    # Verify password is set
    if not POSTGRES_PASSWORD:
        logger.error("POSTGRES_PASSWORD not set in environment. Check .env file.")
        sys.exit(1)
    
    # Create temp directory
    create_temp_directory()
    
    # Initialize components
    db = DatabaseManager()
    embedding_gen = FaceEmbeddingGenerator()
    augmentor = DataAugmentor(num_variations=NUM_AUGMENTATIONS)
    
    try:
        # Connect to database
        if not db.connect():
            logger.error("Failed to connect to database")
            sys.exit(1)
        
        # Initialize face embedding generator
        if not embedding_gen.initialize():
            logger.error("Failed to initialize face embedding generator")
            sys.exit(1)
        
        # Get active employees from database
        employees = db.get_active_employees(ORGANIZATION_ID)
        if not employees:
            logger.error("No active employees found")
            sys.exit(1)
        
        logger.info("Processing %d active employees", len(employees))
        
        # Process each employee
        successful_employees = 0
        total_new_embeddings = 0
        
        for idx, emp in enumerate(employees):
            employee_id = emp['employee_id']
            employee_name = emp['employee_name']
            
            logger.info("[%d/%d] Processing: %s (%s)", idx + 1, len(employees), employee_name, employee_id)
            
            # List face images from S3 for this employee
            s3_face_keys = list_employee_face_images(employee_id, ORGANIZATION_ID)
            if not s3_face_keys:
                logger.warning("  No face images found in S3 for %s, skipping", employee_id)
                continue
            
            # Use only the FIRST image (ending in -0.jpg) as the primary
            # Sort ensures we get the one with -0 suffix first
            primary_s3_key = None
            for key in s3_face_keys:
                if '-0.jpg' in key:
                    primary_s3_key = key
                    break
            
            if not primary_s3_key:
                # Fallback to first image if no -0.jpg found
                primary_s3_key = s3_face_keys[0]
            
            logger.info("  Using primary image: %s", primary_s3_key.split('/')[-1])
            
            # Create employee temp directory
            emp_temp_dir = os.path.join(TEMP_FACES_DIR, employee_id)
            os.makedirs(emp_temp_dir, exist_ok=True)
            
            # Download primary image from S3
            primary_local_path = os.path.join(emp_temp_dir, "primary.jpg")
            if not download_from_s3_key(primary_s3_key, primary_local_path):
                logger.warning("  Failed to download primary image for %s", employee_id)
                continue
            
            # Read the primary image
            primary_image = cv2.imread(primary_local_path)
            if primary_image is None:
                logger.warning("  Failed to read primary image for %s", employee_id)
                continue
            
            logger.info("  Downloaded primary image: %dx%d", primary_image.shape[1], primary_image.shape[0])
            
            # Generate embedding for primary image
            primary_embedding = embedding_gen.get_embedding_from_image(primary_image)
            if primary_embedding is None:
                logger.warning("  Failed to generate embedding for primary image of %s", employee_id)
                continue
            
            # Track embeddings for this employee
            employee_embeddings = 0
            
            # Insert PRIMARY embedding into database
            primary_s3_url = f"{S3_ENDPOINT}/{S3_BUCKET}/{primary_s3_key}"
            primary_embedding_list = [float(x) for x in primary_embedding.tolist()]
            if db.insert_face_embedding(
                employee_id=employee_id,
                organization_id=ORGANIZATION_ID,
                face_descriptor=primary_embedding_list,
                face_image_url=primary_s3_url,
                is_primary=True,  # This is the PRIMARY image
                face_quality_score=0.95
            ):
                employee_embeddings += 1
                total_new_embeddings += 1
                logger.info("  Inserted PRIMARY embedding")
            else:
                logger.warning("  Failed to insert PRIMARY embedding, skipping employee")
                continue
            
            # Apply augmentations to primary image
            augmented_images = augmentor.augment(primary_image)
            logger.info("  Generated %d augmented variations", len(augmented_images))
            
            # Process each augmented image
            for aug_idx, aug_image in augmented_images:
                # Save augmented image locally
                aug_local_path = os.path.join(emp_temp_dir, f"aug_{aug_idx}.jpg")
                cv2.imwrite(aug_local_path, aug_image)
                
                # Generate embedding for augmented image
                aug_embedding = embedding_gen.get_embedding_from_image(aug_image)
                if aug_embedding is None:
                    logger.warning("    Augmentation %d: Failed to generate embedding", aug_idx)
                    continue
                
                # Upload augmented image to S3
                s3_key = f"faces/{ORGANIZATION_ID}/{employee_id}/aug_{aug_idx}.jpg"
                aug_s3_url = upload_to_s3(aug_local_path, s3_key)
                if not aug_s3_url:
                    logger.warning("    Augmentation %d: Failed to upload to S3", aug_idx)
                    aug_s3_url = ""  # Still insert embedding with empty URL
                
                # Insert NON-PRIMARY embedding into database
                embedding_list = [float(x) for x in aug_embedding.tolist()]
                if db.insert_face_embedding(
                    employee_id=employee_id,
                    organization_id=ORGANIZATION_ID,
                    face_descriptor=embedding_list,
                    face_image_url=aug_s3_url,
                    is_primary=False,  # Augmented images are NOT primary
                    face_quality_score=0.85
                ):
                    employee_embeddings += 1
                    total_new_embeddings += 1
            
            # Commit after each employee to avoid transaction issues
            db.commit()
            successful_employees += 1
            logger.info("  Committed %d embeddings for %s (1 primary + %d augmented)", 
                       employee_embeddings, employee_id, employee_embeddings - 1)
        
        logger.info("Processed %d total embeddings", total_new_embeddings)
        
        # Rebuild JSON file
        logger.info("Rebuilding JSON file...")
        if rebuild_json_file(db):
            logger.info("JSON file rebuilt successfully")
        else:
            logger.warning("Failed to rebuild JSON file")
        
        # Summary
        logger.info("=" * 60)
        logger.info("Pipeline completed successfully!")
        logger.info("  Employees processed: %d/%d", successful_employees, len(employees))
        logger.info("  Total embeddings added: %d", total_new_embeddings)
        logger.info("  Per employee: 1 primary + %d augmented = %d total", NUM_AUGMENTATIONS, NUM_AUGMENTATIONS + 1)
        logger.info("  JSON file: %s", EMPLOYEE_JSON_PATH)
        logger.info("=" * 60)
        
    except Exception as e:
        logger.exception("Pipeline failed: %s", e)
        db.rollback()
        sys.exit(1)
    finally:
        db.close()
        # Optional: cleanup temp directory
        # cleanup_temp_directory()
        logger.info("Temp files preserved at: %s", TEMP_FACES_DIR)


def delete_old_and_regenerate():
    """
    Alternative entry point: Delete ALL existing embeddings first, then regenerate fresh.
    Each employee will have 1 primary + 5 augmented = 6 embeddings.
    """
    logger.info("=" * 60)
    logger.info("Face Embeddings Regeneration (Delete ALL & Rebuild Mode)")
    logger.info("=" * 60)
    
    if not POSTGRES_PASSWORD:
        logger.error("POSTGRES_PASSWORD not set in environment. Check .env file.")
        sys.exit(1)
    
    db = DatabaseManager()
    
    try:
        if not db.connect():
            logger.error("Failed to connect to database")
            sys.exit(1)
        
        # Delete ALL face records for this organization (start fresh)
        try:
            sql = """
                DELETE FROM employee_faces 
                WHERE organization_id = %s
                  AND employee_id IN (
                      SELECT employee_id FROM employees 
                      WHERE organization_id = %s AND is_active = true
                  )
            """
            db.cursor.execute(sql, [ORGANIZATION_ID, ORGANIZATION_ID])
            deleted = db.cursor.rowcount
            db.connection.commit()
            logger.info("Deleted ALL %d existing face records for organization %d", deleted, ORGANIZATION_ID)
        except Exception as e:
            logger.error("Failed to delete face records: %s", e)
            db.connection.rollback()
        
    finally:
        db.close()
    
    # Now run the main pipeline
    main()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--delete-first":
        delete_old_and_regenerate()
    else:
        main()
