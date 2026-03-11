import os
import json
import base64
import sys
import ast
from typing import List, Dict, Any, Optional
from time import perf_counter
from datetime import date, datetime, time as dtime

import psycopg2
from psycopg2.extras import RealDictCursor

try:
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
except Exception:
    FastAPI = None  # type: ignore


class EmployeeFaceDataDB:
    """Fetch employee face data from PostgreSQL database."""

    def __init__(self) -> None:
        self.config = {
            'host': os.environ.get('POSTGRES_HOST', '194.233.88.3'),
            'port': int(os.environ.get('POSTGRES_PORT', '5432')),
            'user': os.environ.get('POSTGRES_USER', 'attendance_user'),
            'password': os.environ.get('POSTGRES_PASSWORD', ''),
            'database': os.environ.get('POSTGRES_DB', 'attendance_db')
        }
        self.connection: Optional[Any] = None
        self.cursor: Optional[Any] = None

    def connect(self) -> bool:
        try:
            self.connection = psycopg2.connect(
                host=self.config['host'],
                port=self.config['port'],
                user=self.config['user'],
                password=self.config['password'],
                database=self.config['database'],
                cursor_factory=RealDictCursor
            )
            self.cursor = self.connection.cursor()
            print(f"Connected to PostgreSQL at {self.config['host']}:{self.config['port']}/{self.config['database']}")
            return True
        except Exception as e:
            print(f"Connection failed: {e}")
            return False

    def get_employee_face_data(self, organization_id: int = 1,
                               is_primary_only: bool = False,
                               active_employees_only: bool = True) -> Optional[List[Dict[str, Any]]]:
        """
        Fetch employee face data from PostgreSQL using direct SQL query.
        
        Returns employee face embeddings for face recognition.
        """
        if not self.cursor:
            print("No DB cursor available")
            return None

        try:
            # Build the SQL query
            sql = """
                SELECT 
                    e.employee_id,
                    e.employee_name,
                    ef.face_data_id::text as face_data_id,
                    ef.face_descriptor,
                    (SELECT COUNT(*) FROM employee_faces ef2 
                     WHERE ef2.employee_id = e.employee_id) as total_embeddings
                FROM employees e
                JOIN employee_faces ef ON e.employee_id = ef.employee_id
                WHERE e.organization_id = %s
            """
            params = [organization_id]
            
            if active_employees_only:
                sql += " AND e.is_active = true"
            
            if is_primary_only:
                sql += " AND ef.is_primary = true"
            
            sql += " ORDER BY e.employee_id, ef.face_data_id"
            
            print(f"Executing query for org_id={organization_id}, active_only={active_employees_only}, primary_only={is_primary_only}")
            t0 = perf_counter()
            self.cursor.execute(sql, params)
            t1 = perf_counter()
            results = self.cursor.fetchall()
            t2 = perf_counter()

            query_s = (t1 - t0)
            fetch_s = (t2 - t1)
            total_s = (t2 - t0)
            print(f"DB time: query={query_s:.3f} s, fetch={fetch_s:.3f} s, total={total_s:.3f} s")
            print(f"Retrieved {len(results)} rows")
            
            # Convert RealDictRow to regular dict
            return [dict(row) for row in results]
        except Exception as e:
            print(f"Query execution failed: {e}")
            return None

    def close(self) -> None:
        try:
            if self.cursor:
                self.cursor.close()
            if self.connection:
                self.connection.close()
            print("Connection closed")
        except Exception as e:
            print(f"Close failed: {e}")


def _encode_for_json(record: Dict[str, Any]) -> Dict[str, Any]:
    """Convert bytes to base64 strings to make JSON serializable."""
    encoded: Dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, (bytes, bytearray)):
            encoded[key] = 'base64:' + base64.b64encode(value).decode('utf-8')
        else:
            encoded[key] = value
    return encoded


def save_json(path: str, rows: List[Dict[str, Any]]) -> None:
    try:
        safe_rows = [_encode_for_json(r) for r in rows]
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(safe_rows, f, ensure_ascii=False, default=_json_default)
        print(f"Saved full results to {path}")
    except Exception as e:
        print(f"Failed to save JSON: {e}")


def display_summary(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        print("No rows returned")
        return

    print(f"\nRows: {len(rows)}")
    sample = rows[0]
    print(f"Columns: {list(sample.keys())}")

    # Show first 10 rows in a compact form, skipping large binary/text fields
    print("\nPreview (first 10 rows, truncated):")
    shown = 0
    for row in rows[:10]:
        clean: Dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, (bytes, bytearray)):
                continue
            s = str(v) if v is not None else 'NULL'
            if len(s) > 120:
                s = s[:117] + '...'
            clean[k] = s
        print(clean)
        shown += 1
    if shown < len(rows):
        print(f"... and {len(rows) - shown} more rows")


def filter_columns(rows: List[Dict[str, Any]], exclude: Optional[List[str]] = None,
                   include: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    if not rows:
        return rows
    if include:
        include_set = set(include)
        return [{k: v for k, v in r.items() if k in include_set} for r in rows]
    if exclude:
        exclude_set = set(exclude)
        return [{k: v for k, v in r.items() if k not in exclude_set} for r in rows]
    return rows


def _has_nested_lists(value: Any) -> bool:
    return isinstance(value, list) and len(value) > 0 and isinstance(value[0], list)


def _parse_array_like(value: Any) -> Any:
    """If value is a string that looks like a JSON/py list, parse it; else return as-is."""
    if isinstance(value, str):
        s = value.strip()
        if s.startswith('[') and s.endswith(']'):
            try:
                return json.loads(s)
            except Exception:
                try:
                    return ast.literal_eval(s)
                except Exception:
                    return value
    return value


def _collapse_to_1d(value: Any) -> Any:
    """Collapse nested lists by repeatedly taking the first sub-list until 1D."""
    v = value
    while _has_nested_lists(v):
        v = v[0]
    return v


def normalize_face_descriptors(rows: List[Dict[str, Any]], key: str = 'face_descriptor') -> List[Dict[str, Any]]:
    """Ensure each row[key] is a 1D list, parsing stringified arrays if needed.
    Uses first-row selection when nested to preserve exact numeric values.
    """
    out: List[Dict[str, Any]] = []
    for r in rows:
        v = r.get(key)
        if v is None:
            out.append(r)
            continue
        vv = _parse_array_like(v)
        if _has_nested_lists(vv):
            vv = _collapse_to_1d(vv)
        # Make sure lists are JSON-serializable and not numpy
        if isinstance(vv, list):
            rr = dict(r)
            rr[key] = vv
            out.append(rr)
        else:
            out.append(r)
    return out


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (datetime, date, dtime)):
        return obj.isoformat()
    return str(obj)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMPLOYEE_JSON_PATH = os.environ.get('EMPLOYEE_JSON_PATH', os.path.join(BASE_DIR, 'employee_face_data_org1.json'))


def rebuild_employee_json(organization_id: int = 1,
                          is_primary_only: bool = False,
                          active_employees_only: bool = True) -> Dict[str, Any]:
    """Rebuild employee embeddings JSON by calling get_employee_data and writing to EMPLOYEE_JSON_PATH."""
    db = EmployeeFaceDataDB()
    try:
        if not db.connect():
            return {"ok": False, "error": "db_connect_failed"}
        rows = db.get_employee_face_data(
            organization_id=organization_id,
            is_primary_only=is_primary_only,
            active_employees_only=active_employees_only,
        )
        if rows is None:
            return {"ok": False, "error": "proc_failed"}

        rows_filtered = filter_columns(
            rows,
            include=['employee_name', 'employee_id', 'face_data_id', 'total_embeddings', 'face_descriptor']
        )
        rows_filtered = normalize_face_descriptors(rows_filtered, key='face_descriptor')
        try:
            save_json(EMPLOYEE_JSON_PATH, rows_filtered)
        except Exception as e:
            return {"ok": False, "error": f"save_failed: {e}"}
        return {"ok": True, "count": len(rows_filtered), "path": EMPLOYEE_JSON_PATH}
    finally:
        db.close()


def main() -> None:
    print("Employee Face Data (Org 1)")
    db = EmployeeFaceDataDB()
    try:
        if not db.connect():
            sys.exit(1)

        rows = db.get_employee_face_data(
            organization_id=1,
            is_primary_only=False,      # FALSE = all faces
            active_employees_only=True  # TRUE = only active employees
        )

        if rows is None:
            sys.exit(2)

        # Keep only requested columns
        rows_filtered = filter_columns(
            rows,
            include=['employee_name', 'employee_id', 'face_data_id', 'total_embeddings', 'face_descriptor']
        )

        # Normalize face_descriptor to be 1D lists (parse stringified arrays and collapse nested)
        rows_filtered = normalize_face_descriptors(rows_filtered, key='face_descriptor')

        display_summary(rows_filtered)
        save_json(EMPLOYEE_JSON_PATH, rows_filtered)

    except KeyboardInterrupt:
        print("\nInterrupted")
    except Exception as e:
        print(f"Unexpected error: {e}")
    finally:
        db.close()


app: Optional[FastAPI] = None
if FastAPI is not None:
    app = FastAPI(title="Employee Face Query Service")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get('/health')
    def health() -> Dict[str, Any]:
        return {"status": "ok"}

    @app.post('/rebuild')
    def rebuild(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        org_id = 1
        is_primary_only = False
        active_only = True
        if isinstance(payload, dict):
            try:
                if 'organization_id' in payload and payload['organization_id'] is not None:
                    org_id = int(payload['organization_id'])
            except Exception:
                org_id = 1
        result = rebuild_employee_json(organization_id=org_id,
                                       is_primary_only=is_primary_only,
                                       active_employees_only=active_only)
        return result


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'serve':
        try:
            import uvicorn  # type: ignore
        except Exception:
            print("uvicorn not available. Install uvicorn to use server mode.")
            sys.exit(3)
        port = int(os.environ.get('FACE_QUERY_PORT', '8120'))
        host = os.environ.get('FACE_QUERY_HOST', '0.0.0.0')
        print(f"Serving Employee Face Query Service on http://{host}:{port}")
        uvicorn.run(app, host=host, port=port)  # type: ignore
    else:
        main()


