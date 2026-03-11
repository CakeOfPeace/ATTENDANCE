# Attendance System - Backend API Architecture

## Network

| Machine | Tailscale IP | Role |
|---------|-------------|------|
| Backend PC (Windows) | `100.73.243.43` | Runs face recognition service |
| Frontend Server | `194.233.88.3` | Runs Next.js app + PostgreSQL + Mobile API |
| Camera Server | `100.107.130.98` | RTSP streams (Entry + Exit) |

## Backend Service

**Single service: `identification.py`**

| Port | URL | Purpose |
|------|-----|---------|
| 8010 | `http://100.73.243.43:8010` | Face recognition pipeline + ML endpoints + DB sync |

Everything runs in one process. All ML work, DB writes, S3 uploads, JSON rebuilds, and matrix reloads happen here. No second service needed.

---

## Endpoints

### Existing

#### `GET /api/status`
Returns camera and pipeline status.

#### `GET /api/presence`
Returns list of employee IDs currently detected as "inside" the office.

#### `POST /api/reload`
Force-reload known embeddings from JSON file.

#### `POST /api/embed`
Generate a face embedding from a single image.

**Request:**
```json
{
  "image_data": "data:image/jpeg;base64,..."
}
```

**Response:**
```json
{
  "embedding": [0.0123, -0.0456, ...],
  "dim": 512,
  "det_score": 0.95
}
```

---

### New Endpoints

#### `POST /api/register`
Register a new employee. Send the image, backend does everything else.

**Request:**
```json
{
  "employee_id": "EMP050",
  "organization_id": 1,
  "image_data": "data:image/jpeg;base64,..."
}
```

**Response (success):**
```json
{
  "ok": true,
  "employee_id": "EMP050",
  "embeddings_count": 6,
  "primary_image_url": "https://s3.../faces/1/EMP050/FACE-0.jpg",
  "augmented_image_urls": [
    "https://s3.../faces/1/EMP050/aug_1.jpg",
    "https://s3.../faces/1/EMP050/aug_2.jpg",
    "https://s3.../faces/1/EMP050/aug_3.jpg",
    "https://s3.../faces/1/EMP050/aug_4.jpg",
    "https://s3.../faces/1/EMP050/aug_5.jpg"
  ]
}
```

**Response (no face detected):**
```json
{
  "ok": false,
  "error": "no_face_detected"
}
```

**What the backend does automatically:**
1. Detect face (YuNet)
2. Align face (norm_crop 112x112)
3. Generate embedding for original
4. Augment x5 (brightness, contrast, blur, flip, rotation)
5. Generate embedding for each augmentation
6. Upload 6 images to S3
7. INSERT 6 rows into `employee_faces`
8. **Auto-rebuild JSON + reload recognition matrix** (immediate, no external call needed)

---

#### `POST /api/replace-face`
Replace an employee's face images and embeddings with a new photo.
Does NOT delete the employee record or attendance history.

**Request:**
```json
{
  "employee_id": "EMP050",
  "organization_id": 1,
  "image_data": "data:image/jpeg;base64,..."
}
```

**Response:**
```json
{
  "ok": true,
  "employee_id": "EMP050",
  "deleted_old": 6,
  "embeddings_count": 6,
  "primary_image_url": "https://s3.../faces/1/EMP050/FACE-0.jpg"
}
```

**What the backend does automatically:**
1. DELETE old rows from `employee_faces` for this employee
2. Delete old images from S3
3. Process new image (same as register steps 1-7)
4. **Auto-rebuild JSON + reload recognition matrix**

---

#### `POST /api/assign-unknown`
Assign an unknown face embedding to an existing employee. The embedding is added as a non-primary face.

**Request:**
```json
{
  "unknown_face_id": "a1b2c3d4-...",
  "employee_id": "EMP050",
  "organization_id": 1
}
```

**Response:**
```json
{
  "ok": true,
  "employee_id": "EMP050",
  "source_unknown_id": "a1b2c3d4-...",
  "new_face_data_id": "e5f6g7h8-..."
}
```

**What the backend does automatically:**
1. Fetch embedding + image URL from `unknown_faces` table
2. INSERT into `employee_faces` (is_primary = false)
3. DELETE from `unknown_faces`
4. **Auto-rebuild JSON + reload recognition matrix**

---

#### `POST /api/rebuild`
Manually trigger a JSON rebuild + matrix reload. Normally not needed since register/replace/assign do this automatically. Available as a fallback.

**Response:**
```json
{
  "ok": true,
  "count": 276,
  "path": "employee_face_data_org1.json"
}
```

---

## Auto-Reload Behavior

After any operation that changes embeddings (register, replace-face, assign-unknown), the backend automatically:

1. Rebuilds `employee_face_data_org1.json` from the database
2. Reloads the in-memory known face matrix (`_known_names` + `_known_matrix`)
3. Recognition starts using the updated data immediately

**The frontend does NOT need to call `/api/rebuild` or `/api/reload` after these operations.** The response already confirms the reload is done.

---

## Database Tables (PostgreSQL)

### `employees`
| Column | Type | Description |
|--------|------|-------------|
| employee_id | VARCHAR PK | e.g. "EMP050" |
| organization_id | INTEGER | |
| employee_name | VARCHAR | |
| is_active | BOOLEAN | |

### `employee_faces`
| Column | Type | Description |
|--------|------|-------------|
| face_data_id | UUID PK | Auto-generated |
| employee_id | VARCHAR FK | References employees |
| organization_id | INTEGER | |
| face_descriptor | TEXT (JSON) | 512-dim embedding as JSON array |
| face_image_url | TEXT | S3 URL of the face image |
| is_primary | BOOLEAN | true = original upload, false = augmented or assigned unknown |
| face_quality_score | REAL | 0.0-1.0 |

### `attendance_records`
| Column | Type | Description |
|--------|------|-------------|
| organization_id | INTEGER | |
| employee_id | VARCHAR | |
| date | DATE | |
| first_entry_time | BIGINT | Unix timestamp (ms) |
| last_exit_time | BIGINT | Unix timestamp (ms) |
| total_work_duration | BIGINT | Milliseconds |
| entry_photo_url | TEXT | S3 URL |
| exit_photo_url | TEXT | S3 URL |
| entry_confidence | REAL | |
| exit_confidence | REAL | |
| entry_camera | VARCHAR | |
| exit_camera | VARCHAR | |
| status | VARCHAR | 'present' |

### `unknown_faces`
| Column | Type | Description |
|--------|------|-------------|
| id | UUID PK | |
| organization_id | INTEGER | |
| detected_at | TIMESTAMPTZ | |
| role | VARCHAR | 'entry' or 'exit' |
| camera_name | VARCHAR | |
| bbox_xyxy | TEXT | Bounding box coordinates |
| det_score | REAL | Detection confidence |
| best_sim | REAL | Best similarity to known faces |
| known_topk | TEXT (JSON) | Top 3 closest known employees |
| embedding | TEXT (JSON) | 512-dim embedding |
| crop_image_url | TEXT | NULL (deprecated) |
| bbox_image_url | TEXT | S3 URL of bounding box crop |
| source | VARCHAR | 'cpu_yunet' |

---

## Flow Diagrams

### Flow 1: New Employee Registration

```
Frontend                              identification.py (8010)
   |                                          |
   |  POST /api/register                      |
   |  { employee_id, org_id, image_data }     |
   | ---------------------------------------->|
   |                                          | 1. Detect face (YuNet)
   |                                          | 2. Align (norm_crop 112x112)
   |                                          | 3. Generate embedding (InsightFace)
   |                                          | 4. Augment image x5
   |                                          | 5. Generate 5 augmented embeddings
   |                                          | 6. Upload 6 images to S3
   |                                          | 7. INSERT 6 rows into employee_faces
   |                                          | 8. Rebuild JSON from DB
   |                                          | 9. Reload known face matrix in memory
   |                                          |
   |  { ok, embeddings_count, image_urls }    |
   | <----------------------------------------|
   |                                          |
   |  Recognition now includes new employee   |
```

### Flow 2: Replace Primary Image

```
Frontend                              identification.py (8010)
   |                                          |
   |  POST /api/replace-face                  |
   |  { employee_id, org_id, image_data }     |
   | ---------------------------------------->|
   |                                          | 1. DELETE old employee_faces rows
   |                                          | 2. Delete old S3 images
   |                                          | 3. Process new image (detect+align+embed+augment)
   |                                          | 4. Upload 6 new images to S3
   |                                          | 5. INSERT 6 new rows into employee_faces
   |                                          | 6. Rebuild JSON + reload matrix
   |                                          |
   |  { ok, deleted_old, embeddings_count }   |
   | <----------------------------------------|
```

### Flow 3: Assign Unknown Face to Employee

```
Frontend                              identification.py (8010)
   |                                          |
   |  POST /api/assign-unknown                |
   |  { unknown_face_id, employee_id, org }   |
   | ---------------------------------------->|
   |                                          | 1. SELECT embedding from unknown_faces
   |                                          | 2. INSERT into employee_faces (is_primary=false)
   |                                          | 3. DELETE from unknown_faces
   |                                          | 4. Rebuild JSON + reload matrix
   |                                          |
   |  { ok, new_face_data_id }               |
   | <----------------------------------------|
```

### Flow 4: Live Face Recognition (always running)

```
RTSP Camera ------> identification.py (8010)
                         |
                         | Continuously processes frames
                         | Detects faces -> extracts embeddings
                         | Compares against known_matrix
                         |
                    +----+----+
                    |         |
               RECOGNIZED   UNKNOWN
                    |         |
            Save attendance   Save to unknown_faces
            (first entry /    (deduplicated: 1 per person
             last exit)        per 5-min window)
                    |
            Send push notification
            to mobile app
```

---

## S3 Bucket Structure

```
attendance/
+-- faces/{org_id}/{employee_id}/
|   +-- FACE-0.jpg          (primary image)
|   +-- aug_1.jpg            (augmentation 1)
|   +-- aug_2.jpg            (augmentation 2)
|   +-- aug_3.jpg            (augmentation 3)
|   +-- aug_4.jpg            (augmentation 4)
|   +-- aug_5.jpg            (augmentation 5)
+-- attendance/{org_id}/{date}/{employee_id}/
|   +-- entry_{timestamp}.jpg
|   +-- exit_{timestamp}.jpg
+-- unknown_faces/{org_id}/{date}/
    +-- {uuid}_bbox.jpg
```

---

## Notes

- **Single service architecture.** Everything runs in `identification.py` on port 8010.
- **All ML work** (detection, alignment, embedding, augmentation) uses singleton model instances -- no re-initialization on API calls.
- **Auto-reload** after any embedding change. Frontend never needs to manually trigger reload.
- **Attendance records are never deleted** when replacing face data.
- **Unknown face dedup**: Same person produces max 1 record per 5-minute window.
- **All communication via Tailscale**: Frontend calls `http://100.73.243.43:8010/api/...`
