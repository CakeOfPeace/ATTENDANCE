1.1 

delete_attendance_record

This procedure deletes an employee’s attendance record for a specific date and organization.
If no record exists, it raises an error: "Attendance record not found for deletion".

Parameters
-> p_employee_id — VARCHAR(36) (Required, not nullable in practice)
-> p_organization_id — INT (Required, not nullable in practice)
-> p_date — DATE (Required, not nullable in practice)


Usage
CALL delete_attendance_record(p_employee_id, p_organization_id, p_date);

Example with nullable parameters (all can technically be NULL, but will cause “not found” error):
CALL delete_attendance_record(?, ?, ?);


1.2

delete_employee_data

This procedure permanently deletes an employee and all related records from the system.
It removes the employee’s attendance records, face data, and finally the employee record itself. If the employee does not exist, it raises an error: "Employee not found for deletion".


Parameters
-> p_employee_id — VARCHAR(36) (Required, not nullable in practice)
-> p_organization_id — INT (Required, not nullable in practice)


Usage
CALL delete_employee_data(p_employee_id, p_organization_id);

Example with nullable parameters (technically can be NULL, but will always trigger “not found” error):
CALL delete_employee_data(?, ?);

2.1

get_attendance_records

This procedure retrieves attendance records for a given organization.
It can return all employees for a date, a specific employee’s records, or the entire history depending on which parameters are passed. It validates that the organization exists and, if specified, that the employee is active in that organization.

Usage
CALL get_attendance_records(p_organization_id, p_employee_id, p_attendance_date);

Example with specific employee on a date:
CALL get_attendance_records(
  101,                                      -- Organization ID
  '3f3f3c3a-1b2c-4d5e-8f90-1a2b3c4d5e6f',   -- Employee ID
  '2025-09-15'                              -- Date
);

Example for all employees on a given date:
CALL get_attendance_records(101, NULL, '2025-09-15');

Example for all records (no filters except org):
CALL get_attendance_records(101, NULL, NULL);

Example with placeholders (all parameters can be null except org):
CALL get_attendance_records(?, ?, ?);

-> p_organization_id — INT (Required, not nullable)
	->Must reference an existing organization ID.
	->If missing or invalid, raises an error.
-> p_employee_id — VARCHAR(36) (Optional, Nullable)
	-> If provided, must belong to the organization and be active.
	-> If NULL or empty string, all employees are included.
-> p_attendance_date — DATE (Optional, Nullable)
	-> If provided, returns records for that day.
	-> If NULL, returns records across all dates.

Result Set
The procedure returns a list of attendance records with the following fields:
-> employee_name
-> entry_photo
-> exit_photo
-> attendance_status
-> first_entry_time
-> last_exit_time
-> attendance_date
-> employee_id
-> department
-> position


2.2

get_employee_data

This procedure retrieves detailed employee information for a given organization, including basic employee data and their associated face data records.
It supports filters for a specific employee, active employees only, and primary face data only.


Usage
CALL get_employee_data(p_organization_id, p_employee_id, p_is_primary_only, p_active_employees_only);


Example for a specific employee with all face data:
CALL get_employee_data(
  101,                                      -- Organization ID
  '3f3f3c3a-1b2c-4d5e-8f90-1a2b3c4d5e6f',   -- Employee ID
  FALSE,                                    -- Include all face data
  TRUE                                      -- Only active employees
);

Example for all employees (only primary face data, active employees only):
CALL get_employee_data(101, NULL, TRUE, TRUE);

Example with placeholders (all parameters except organization ID can be NULL):
CALL get_employee_data(?, ?, ?, ?);

-> p_organization_id — INT (Required, not nullable)
	Must reference an existing organization.
	If missing or invalid, raises error.
-> p_employee_id — VARCHAR(36) (Optional, Nullable)
	If provided, must belong to the specified organization.
	If NULL or empty string, retrieves all employees.
-> p_is_primary_only — BOOLEAN (Optional, Nullable)
	If TRUE, returns only primary face data per employee.
	If FALSE, returns all active face data.
-> p_active_employees_only — BOOLEAN (Optional, Nullable)
	If TRUE, returns only employees with active status.
	If FALSE, returns both active and inactive employees.

The procedure returns one row per employee face data record, with these fields:
-> Employee Info
-> employee_name
-> employee_id
-> department
-> email
-> hire_date
-> total_embeddings
-> position
-> employee_active_status
-> Face Data Info
-> face_data_id
-> face_descriptor
-> face_image_data
-> is_primary_face
-> face_quality_score
-> face_data_active
-> face_data_updated

3.1

save_attendance_record

This procedure saves or updates an attendance record for an employee.
If a record already exists for the same (employee_id, organization_id, date), it updates the record with the provided values. If not, it inserts a new record.

Usage
CALL save_attendance_record(
    p_employee_id, p_organization_id, p_date,
    p_first_entry_time, p_last_exit_time,
    p_total_work_duration, p_status,
    p_entry_camera, p_exit_camera,
    p_total_sightings, p_entry_photo, p_exit_photo,
    p_entry_confidence, p_exit_confidence
);


Example with real values:
CALL save_attendance_record(
  '3f3f3c3a-1b2c-4d5e-8f90-1a2b3c4d5e6f',  -- Employee ID
  101,                                    -- Organization ID
  '2025-09-15',                           -- Date
  '2025-09-15 09:00:00',                  -- First entry time
  '2025-09-15 18:00:00',                  -- Last exit time
  480,                                    -- Total work duration (minutes)
  'present',                              -- Status
  'EntryCam1',                            -- Entry camera name
  'ExitCam1',                             -- Exit camera name
  12,                                     -- Total sightings
  '<base64_entry_photo>',                 -- Entry photo (base64/longtext)
  '<base64_exit_photo>',                  -- Exit photo (base64/longtext)
  98.75,                                  -- Entry confidence
  97.20                                   -- Exit confidence
);


Example with placeholders (some values can be NULL):
CALL save_attendance_record(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);

Parameters

-> p_employee_id — VARCHAR(36) (Required)
Employee identifier (e.g., UUID).
-> p_organization_id — INT (Required)
Organization identifier.
-> p_date — DATE (Required)
Date of attendance (YYYY-MM-DD).
-> p_first_entry_time — TIMESTAMP (Optional, Nullable)
Time of first entry.
-> p_last_exit_time — TIMESTAMP (Optional, Nullable)
Time of last exit.
-> p_total_work_duration — INT (Optional, Nullable)
Total duration of work in minutes.
-> p_status — ENUM('present', 'absent', 'late', 'half_day') (Optional, Nullable)
Attendance status.
-> p_entry_camera — VARCHAR(100) (Optional, Nullable)
Identifier/name of entry camera.
-> p_exit_camera — VARCHAR(100) (Optional, Nullable)
Identifier/name of exit camera.
-> p_total_sightings — INT (Optional, Nullable)
Number of times employee was sighted.
-> p_entry_photo — LONGTEXT (Optional, Nullable)
Entry photo (e.g., base64 encoded).
-> p_exit_photo — LONGTEXT (Optional, Nullable)
Exit photo (e.g., base64 encoded).
-> p_entry_confidence — DECIMAL(5,2) (Optional, Nullable)
Confidence score for entry photo match.
-> p_exit_confidence — DECIMAL(5,2) (Optional, Nullable)
Confidence score for exit photo match.

NOTE: 
If no record exists → a new record is inserted.
If a record exists → only the provided non-NULL values overwrite existing data (thanks to COALESCE), and updated_at is refreshed automatically.



3.2 

save_employee_data


This procedure inserts or updates an employee’s core information and adds a new face data record.
If the employee already exists, their details are updated and total_embeddings is incremented.
Each call also inserts a new face record linked to the employee.


Usage

CALL save_employee_data(
    p_employee_id, p_organization_id, p_name, p_department, p_email, p_phone,
    p_position, p_hire_date, p_photo_data, p_embedding_data, p_quality_score,
    p_face_data_id, p_face_descriptor, p_face_image_data, p_is_primary, p_face_quality_score
);

Example with real values
CALL save_employee_data(
  '3f3f3c3a-1b2c-4d5e-8f90-1a2b3c4d5e6f',  -- Employee ID
  101,                                    -- Organization ID
  'John Doe',                             -- Name
  'IT',                                   -- Department
  'john.doe@example.com',                 -- Email
  '+971500000000',                        -- Phone
  'Software Engineer',                    -- Position
  '2023-06-01',                           -- Hire date
  '<base64_photo>',                       -- Photo data
  '{"embedding": [0.12, 0.98, ...]}',     -- Embedding data (JSON)
  95.50,                                  -- Employee quality score
  'face-uuid-1234',                       -- Face Data ID
  '{"descriptor": [0.33, 0.44, ...]}',    -- Face descriptor (JSON)
  '<base64_face_image>',                  -- Face image data
  TRUE,                                   -- Is primary face?
  98.20                                   -- Face quality score
);

Example with placeholders (parameters can be NULL where optional):
CALL save_employee_data(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);

Parameters

-> p_employee_id — VARCHAR(36) (Required)
Unique employee identifier (UUID).
-> p_organization_id — INT (Required)
Organization identifier.
-> p_name — VARCHAR(100) (Required)
Full name of employee.
-> p_department — VARCHAR(50) (Optional, Nullable)
Department name.
-> p_email — VARCHAR(100) (Optional, Nullable)
Employee email.
-> p_phone — VARCHAR(20) (Optional, Nullable)
Employee phone number.
-> p_position — VARCHAR(50) (Optional, Nullable)
Job position/title.
-> p_hire_date — DATE (Optional, Nullable)
Hire date.
-> p_photo_data — LONGTEXT (Optional, Nullable)
Base64 or binary representation of employee photo.
-> p_embedding_data — JSON (Optional, Nullable)
Face embedding vector data.
-> p_quality_score — DECIMAL(5,2) (Optional, Nullable)
Quality score for the main employee photo/embedding.
-> p_face_data_id — VARCHAR(36) (Required)
Unique ID for the face record (UUID).
-> p_face_descriptor — JSON (Optional, Nullable)
Face descriptor vector data.
-> p_face_image_data — LONGTEXT (Optional, Nullable)
Base64 or binary representation of the face image.
-> p_is_primary — BOOLEAN (Optional, Nullable)
Indicates if this is the primary face record.
-> p_face_quality_score — DECIMAL(5,2) (Optional, Nullable)
Quality score of the face record.

Behavior

Insert/Update Employee:

If new → inserts employee.
If exists → updates details, increments total_embeddings, refreshes last_seen.

Insert Face Data:

Always inserts a new record into employee_face_data.
Multiple face data records can exist per employee.

Transaction Safety:

All operations run inside a transaction.
Any SQL exception triggers rollback.





4.1

sp_cameras_create

This procedure creates a new camera record for an organization.
It stores configuration details such as connection settings, streaming URLs, features (AI, motion detection, recording), and returns the newly created camera_id.

Usage
CALL sp_cameras_create(
    p_organization_id, p_name, p_description, p_location, p_ip_address, p_stream_url,
    p_port, p_username, p_password_hash, p_primary_stream_url, p_secondary_stream_url,
    p_snapshot_url, p_resolution, p_fps, p_recording_enabled, p_motion_detection_enabled,
    p_night_vision_enabled, p_ai_enabled, p_ai_service_camera_id, p_is_online, p_is_active,
    p_last_seen, p_camera_group_id
);

Example with real values:
CALL sp_cameras_create(
  101,                                 -- Organization ID
  'Entrance Camera',                   -- Name
  'Covers main entrance area',         -- Description
  'Main Entrance - Ground Floor',      -- Location
  '192.168.1.25',                      -- IP address
  'rtsp://192.168.1.25/stream',        -- Stream URL
  554,                                 -- Port
  'admin',                             -- Username
  'hashed_password_value',             -- Password hash
  'rtsp://192.168.1.25/primary',       -- Primary stream
  'rtsp://192.168.1.25/secondary',     -- Secondary stream
  'http://192.168.1.25/snapshot.jpg',  -- Snapshot URL
  '1920x1080',                         -- Resolution
  30,                                  -- FPS
  1,                                   -- Recording enabled
  1,                                   -- Motion detection enabled
  1,                                   -- Night vision enabled
  1,                                   -- AI enabled
  2001,                                -- AI service camera ID
  1,                                   -- Is online
  1,                                   -- Is active
  CURRENT_TIMESTAMP,                   -- Last seen
  5                                    -- Camera group ID
);

Example with placeholders:
CALL sp_cameras_create(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);


Parameters

p_organization_id — INT (Required)
p_name — VARCHAR(100) (Required)
p_description — VARCHAR(255) (Optional)
p_location — VARCHAR(200) (Optional)
p_ip_address — VARCHAR(45) (Optional)
p_stream_url — VARCHAR(500) (Optional)
p_port — INT (Optional)
p_username — VARCHAR(100) (Optional)
p_password_hash — VARCHAR(128) (Optional, should be stored hashed)
p_primary_stream_url — VARCHAR(500) (Optional)
p_secondary_stream_url — VARCHAR(500) (Optional)
p_snapshot_url — VARCHAR(500) (Optional)
p_resolution — VARCHAR(20) (Optional, e.g., "1920x1080")
p_fps — INT (Optional)
p_recording_enabled — TINYINT(1) (Optional, default 0/1)
p_motion_detection_enabled — TINYINT(1) (Optional)
p_night_vision_enabled — TINYINT(1) (Optional)
p_ai_enabled — TINYINT(1) (Optional)
p_ai_service_camera_id — INT (Optional)
p_is_online — TINYINT(1) (Optional)
p_is_active — TINYINT(1) (Optional)
p_last_seen — TIMESTAMP (Optional)
p_camera_group_id — INT (Optional)

Result:
On success, the procedure returns: camera_id


4.2

sp_cameras_delete

This procedure deletes a camera record by its ID.
It returns the number of rows affected (deleted) as affected_rows. If 0, no camera with that ID was found.

Usage
CALL sp_cameras_delete(p_id);

Example with real values:
CALL sp_cameras_delete(123);  -- Deletes camera with ID = 123

Example with placeholder:
CALL sp_cameras_delete(?);

Parameters
p_id — INT (Required)
The unique identifier of the camera to delete.



4.3

sp_cameras_read

This procedure retrieves camera records from the system.
It supports filtering by camera ID, organization, group, active status, and online status. If parameters are NULL, they are ignored, allowing flexible queries.


Usage

CALL sp_cameras_read(p_id, p_organization_id, p_camera_group_id, p_is_active, p_is_online);

CALL sp_cameras_read(123, NULL, NULL, NULL, NULL);

CALL sp_cameras_read(NULL, 101, NULL, 1, NULL);

CALL sp_cameras_read(NULL, NULL, 5, NULL, 1);

CALL sp_cameras_read(?, ?, ?, ?, ?);

Parameters
-> p_id — INT (Optional, Nullable)
Camera ID. If NULL, all cameras are included.
-> p_organization_id — INT (Optional, Nullable)
Filters by organization.
-> p_camera_group_id — INT (Optional, Nullable)
Filters by camera group.
-> p_is_active — TINYINT(1) (Optional, Nullable)
Filters active/inactive cameras.
-> p_is_online — TINYINT(1) (Optional, Nullable)
Filters online/offline cameras.


The procedure returns all camera columns (SELECT * FROM cameras) matching the filters, ordered by id.

Example result (simplified):
id	name	organization_id	ip_address	is_active	is_online	last_seen
123	Entrance Camera	101	192.168.1.25	1	1	2025-09-15 10:00:00
124	Parking Camera	101	192.168.1.26	1	0	2025-09-14 22:15:00


4.4

sp_cameras_read_all

This procedure retrieves all camera records from the system, without applying any filters.
The results are ordered by id.

Usage
CALL sp_cameras_read_all();
CALL sp_cameras_read_all();


Parameters
This procedure does not accept any parameters. ✅

Result
The procedure returns all columns from the cameras table.

Example result (simplified):
id	name	organization_id	ip_address	is_active	is_online	last_seen
123	Entrance Camera	101	192.168.1.25	1	1	2025-09-15 10:00:00
124	Parking Camera	101	192.168.1.26	1	0	2025-09-14 22:15:00


4.5

sp_cameras_read_by_id

Short Description
This procedure retrieves a single camera record by its unique ID.
If no camera exists with the provided ID, the result will be empty.

Usage
CALL sp_cameras_read_by_id(p_id);
Example with real value:
CALL sp_cameras_read_by_id(123);  -- Fetch camera with ID = 123
Example with placeholder:
CALL sp_cameras_read_by_id(?);

Parameters
p_id — INT (Required)
The unique identifier of the camera to retrieve.

Result
The procedure returns all columns from the cameras table for the given id.

Example result (simplified):
id	name	organization_id	ip_address	is_active	is_online	last_seen
123	Entrance Camera	101	192.168.1.25	1	1	2025-09-15 10:00:00


4.6

sp_cameras_read_by_organization

Short Description

This procedure retrieves all camera records for a given organization.
Results are ordered by id.

Usage
CALL sp_cameras_read_by_organization(p_organization_id);
Example with real value:
CALL sp_cameras_read_by_organization(101);  -- Fetch all cameras for organization 101
Example with placeholder:
CALL sp_cameras_read_by_organization(?);

Parameters
p_organization_id — INT (Required)
The organization ID used to filter cameras.

Result
The procedure returns all columns from the cameras table where organization_id matches the input.

Example result (simplified):
id	name	organization_id	ip_address	is_active	is_online	last_seen
201	Entrance Camera	101	192.168.1.25	1	1	2025-09-15 10:00:00
202	Parking Camera	101	192.168.1.26	1	0	2025-09-14 22:15:00



4.7

sp_cameras_update

Short Description

This procedure updates an existing camera’s details.
Only the provided parameters are updated; if a parameter is NULL, the existing value is retained.
Returns the number of affected rows as affected_rows.

Usage
CALL sp_cameras_update(
    p_id, p_organization_id, p_name, p_description, p_location, p_ip_address, p_stream_url,
    p_port, p_username, p_password_hash, p_primary_stream_url, p_secondary_stream_url,
    p_snapshot_url, p_resolution, p_fps, p_recording_enabled, p_motion_detection_enabled,
    p_night_vision_enabled, p_ai_enabled, p_ai_service_camera_id, p_is_online, p_is_active,
    p_last_seen, p_camera_group_id
);


Example: update a camera’s name and status
CALL sp_cameras_update(
  123,             -- Camera ID
  NULL,            -- Organization (unchanged)
  'Main Entrance', -- New name
  NULL,            -- Description unchanged
  NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
  NULL, NULL, NULL, NULL, NULL,
  1,               -- Set is_online = 1
  1,               -- Set is_active = 1
  CURRENT_TIMESTAMP, -- Last seen update
  NULL             -- Camera group unchanged
);


Example with placeholders (any parameter can be NULL except p_id):
CALL sp_cameras_update(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);

Parameters

p_id — INT (Required)
Unique identifier of the camera to update.
p_organization_id — INT (Optional, Nullable)
p_name — VARCHAR(100) (Optional, Nullable)
p_description — VARCHAR(255) (Optional, Nullable)
p_location — VARCHAR(200) (Optional, Nullable)
p_ip_address — VARCHAR(45) (Optional, Nullable)
p_stream_url — VARCHAR(500) (Optional, Nullable)
p_port — INT (Optional, Nullable)
p_username — VARCHAR(100) (Optional, Nullable)
p_password_hash — VARCHAR(128) (Optional, Nullable)
p_primary_stream_url — VARCHAR(500) (Optional, Nullable)
p_secondary_stream_url — VARCHAR(500) (Optional, Nullable)
p_snapshot_url — VARCHAR(500) (Optional, Nullable)
p_resolution — VARCHAR(20) (Optional, Nullable)
p_fps — INT (Optional, Nullable)
p_recording_enabled — TINYINT(1) (Optional, Nullable)
p_motion_detection_enabled — TINYINT(1) (Optional, Nullable)
p_night_vision_enabled — TINYINT(1) (Optional, Nullable)
p_ai_enabled — TINYINT(1) (Optional, Nullable)
p_ai_service_camera_id — INT (Optional, Nullable)
p_is_online — TINYINT(1) (Optional, Nullable)
p_is_active — TINYINT(1) (Optional, Nullable)
p_last_seen — TIMESTAMP (Optional, Nullable)
p_camera_group_id — INT (Optional, Nullable)

Result

On success, the procedure returns:

affected_rows
1

1 → one camera updated

0 → no camera with the given ID, or no changes applied



4.8

sp_organizations_bulk_update_status

Short Description

This procedure bulk updates the status of multiple organizations in one call.
It allows toggling is_active, is_approved, and also sets approved_at / approved_by when approving. Returns the number of affected rows.

Usage
CALL sp_organizations_bulk_update_status(p_ids, p_is_active, p_is_approved, p_approved_by);

Example: deactivate multiple organizations
CALL sp_organizations_bulk_update_status('101,102,103', 0, NULL, NULL);

Example: approve multiple organizations with approver ID
CALL sp_organizations_bulk_update_status('201,202', NULL, 1, 55);

Example with placeholders:
CALL sp_organizations_bulk_update_status(?, ?, ?, ?);

Parameters

p_ids — TEXT (Required)
Comma-separated list of organization IDs to update (e.g., '1,2,3').
p_is_active — TINYINT(1) (Optional, Nullable)
Set 1 to activate, 0 to deactivate. If NULL, no change.
p_is_approved — TINYINT(1) (Optional, Nullable)
Set 1 to approve, 0 to unapprove. If NULL, no change.
p_approved_by — INT (Optional, Nullable)
Approver’s user ID. Used only if p_is_approved = 1.

Result

On success, the procedure returns:

affected_rows
2
n = number of organizations updated.
0 = no matching records or no updates applied.


4.9

sp_organizations_create

Short Description

This procedure creates a new organization record with its plan details, limits, and contact information.
It returns the newly created organization’s id.

Usage
CALL sp_organizations_create(
    p_name, p_slug, p_description, p_max_cameras, p_max_users, p_plan_type,
    p_plan_expires_at, p_is_active, p_is_approved, p_contact_email, p_contact_phone,
    p_address, p_approved_at, p_approved_by
);


Example: create an active, approved organization

CALL sp_organizations_create(
  'Tech Solutions LLC',              -- Name
  'tech-solutions',                  -- Slug
  'Managed IT services provider',    -- Description
  50,                                -- Max cameras
  100,                               -- Max users
  'enterprise',                      -- Plan type
  '2026-01-01 00:00:00',             -- Plan expires at
  1,                                 -- Is active
  1,                                 -- Is approved
  'info@techsolutions.com',          -- Contact email
  '+971500000000',                   -- Contact phone
  'Dubai Internet City, UAE',        -- Address
  CURRENT_TIMESTAMP,                 -- Approved at
  10                                 -- Approved by (admin user ID)
);


Example with placeholders:

CALL sp_organizations_create(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);

Parameters

p_name — VARCHAR(200) (Required)
Organization name.
p_slug — VARCHAR(100) (Required)
URL-friendly identifier for the organization.
p_description — TEXT (Optional)
Organization description.
p_max_cameras — INT (Optional)
Maximum number of cameras allowed.
p_max_users — INT (Optional)
Maximum number of users allowed.
p_plan_type — VARCHAR(50) (Optional)
Subscription plan type (e.g., basic, pro, enterprise).
p_plan_expires_at — TIMESTAMP (Optional, Nullable)
Plan expiration date.
p_is_active — TINYINT(1) (Required)
1 = active, 0 = inactive.
p_is_approved — TINYINT(1) (Required)
1 = approved, 0 = not approved.
p_contact_email — VARCHAR(120) (Optional, Nullable)
Contact email address.
p_contact_phone — VARCHAR(20) (Optional, Nullable)
Contact phone number.
p_address — TEXT (Optional, Nullable)
Physical address.
p_approved_at — TIMESTAMP (Optional, Nullable)
Approval timestamp (set if approved).
p_approved_by — INT (Optional, Nullable)
ID of the admin who approved the organization.

Result
On success, the procedure returns:

id
501
The id is the auto-incremented primary key of the new organization.



4.10
sp_organizations_delete

Short Description

This procedure deletes a single organization record by its ID.
It returns the number of rows affected as affected_rows. If 0, no matching organization was found.

Usage
CALL sp_organizations_delete(p_id);

Example with real value:
CALL sp_organizations_delete(501);  -- Deletes organization with ID = 501

Example with placeholder:
CALL sp_organizations_delete(?);

Parameters

p_id — INT (Required)
The unique identifier of the organization to delete.

Result
On success, the procedure returns:

affected_rows
1
1 → one organization deleted successfully
0 → no organization with the given ID was found


4.11

sp_organizations_read

Short Description

This procedure retrieves organization records from the system.
It supports filtering by ID, slug, active status, and approval status. If parameters are NULL, they are ignored. Results are ordered by created_at (newest first).

Usage
CALL sp_organizations_read(p_id, p_slug, p_is_active, p_is_approved);

Example: get a specific organization by ID
CALL sp_organizations_read(501, NULL, NULL, NULL);

Example: get by slug
CALL sp_organizations_read(NULL, 'tech-solutions', NULL, NULL);

Example: get all active and approved organizations
CALL sp_organizations_read(NULL, NULL, 1, 1);

Example with placeholders (all parameters optional):
CALL sp_organizations_read(?, ?, ?, ?);

Parameters
p_id — INT (Optional, Nullable)
Organization ID.
p_slug — VARCHAR(100) (Optional, Nullable)
Slug (URL-friendly unique identifier).
p_is_active — TINYINT(1) (Optional, Nullable)
1 = active, 0 = inactive.
p_is_approved — TINYINT(1) (Optional, Nullable)
1 = approved, 0 = not approved.

Result

The procedure returns the following columns:

id
name
slug
description
max_cameras
max_users
plan_type
plan_expires_at
is_active
is_approved
contact_email
contact_phone
address
created_at
updated_at
approved_at
approved_by

Example result (simplified):

id	name	slug	is_active	is_approved	created_at
501	Tech Solutions LLC	tech-solutions	1	1	2025-09-01 12:00:00
502	Secure Vision FZCO	secure-vision	1	0	2025-08-20 10:15:00


4.12
sp_organizations_read_all

Short Description
This procedure retrieves all organizations in the system without applying any filters.
The results are ordered by created_at (newest first).

Usage
CALL sp_organizations_read_all();

Example:
CALL sp_organizations_read_all();

This procedure takes no parameters. ✅

Parameters
This procedure does not accept any input parameters.

Result
The procedure returns the following columns for every organization:

id
name
slug
description
max_cameras
max_users
plan_type
plan_expires_at
is_active
is_approved
contact_email
contact_phone
address
created_at
updated_at
approved_at
approved_by

Example result (simplified):

id	name	slug	is_active	is_approved	created_at
501	Tech Solutions LLC	tech-solutions	1	1	2025-09-01 12:00:00
502	Secure Vision FZCO	secure-vision	1	0	2025-08-20 10:15:00



4.13

sp_organizations_search

Short Description

This procedure searches organizations by keyword across multiple fields (name, slug, description, contact_email).
It supports pagination via LIMIT and OFFSET, and also returns the total number of matching records for client-side paging.

Usage
CALL sp_organizations_search(p_search_term, p_limit, p_offset);

Example: search for organizations with “tech” in their name/slug/description/email
CALL sp_organizations_search('tech', 10, 0);

Example with placeholders:
CALL sp_organizations_search(?, ?, ?);

Parameters
p_search_term — VARCHAR(255) (Required)
The search keyword. Matches against name, slug, description, and contact_email.
p_limit — INT (Required)
Maximum number of rows to return (page size).
p_offset — INT (Required)
Number of rows to skip (for pagination).

Result

The procedure returns the following columns:

id
name
slug
description
max_cameras
max_users
plan_type
plan_expires_at
is_active
is_approved
contact_email
contact_phone
address
created_at
updated_at
approved_at
approved_by

total_count (total number of matching records, useful for pagination UI)

Example result (simplified):

id	name	slug	is_active	is_approved	total_count
501	Tech Solutions LLC	tech-solutions	1	1	15
507	Tech Vision FZCO	tech-vision	1	0	15

4.14

sp_organizations_update

Short Description

This procedure updates an existing organization’s details.
Only provided (non-NULL) parameters overwrite existing values; if a parameter is NULL, the current value is retained.
Returns the number of affected rows as affected_rows.

Usage
CALL sp_organizations_update(
    p_id, p_name, p_slug, p_description, p_max_cameras, p_max_users,
    p_plan_type, p_plan_expires_at, p_is_active, p_is_approved,
    p_contact_email, p_contact_phone, p_address, p_approved_at, p_approved_by
);


Example: update name, contact email, and approval status

CALL sp_organizations_update(
  501,                          -- Organization ID
  'Tech Solutions Global',      -- New name
  NULL,                         -- Slug unchanged
  NULL,                         -- Description unchanged
  NULL, NULL,                   -- Max cameras/users unchanged
  NULL, NULL,                   -- Plan unchanged
  1,                            -- Active
  1,                            -- Approved
  'contact@techglobal.com',     -- New contact email
  NULL,                         -- Contact phone unchanged
  NULL,                         -- Address unchanged
  CURRENT_TIMESTAMP,            -- Approved at
  10                            -- Approved by admin ID
);


Example with placeholders (all params optional except p_id):

CALL sp_organizations_update(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);

Parameters

p_id — INT (Required)
The unique ID of the organization to update.
p_name — VARCHAR(200) (Optional, Nullable)
p_slug — VARCHAR(100) (Optional, Nullable)
p_description — TEXT (Optional, Nullable)
p_max_cameras — INT (Optional, Nullable)
p_max_users — INT (Optional, Nullable)
p_plan_type — VARCHAR(50) (Optional, Nullable)
p_plan_expires_at — TIMESTAMP (Optional, Nullable)
p_is_active — TINYINT(1) (Optional, Nullable)
p_is_approved — TINYINT(1) (Optional, Nullable)
p_contact_email — VARCHAR(120) (Optional, Nullable)
p_contact_phone — VARCHAR(20) (Optional, Nullable)
p_address — TEXT (Optional, Nullable)
p_approved_at — TIMESTAMP (Optional, Nullable)
p_approved_by — INT (Optional, Nullable)

Result

On success, the procedure returns:

affected_rows
1

1 → one organization updated

0 → no matching organization found or no changes applied


5.1

Procedure Name

update_attendance_record

Short Description

Upserts an attendance record identified by (employee_id, organization_id, date).
Only non-NULL inputs are updated; passing NULL leaves that column unchanged (but updated_at is always refreshed). For string fields entry_camera, exit_camera, entry_photo, exit_photo, passing the literal 'CLEAR' sets the column to NULL.

Usage
CALL update_attendance_record(
  p_employee_id,
  p_organization_id,
  p_date,
  p_first_entry_time,
  p_last_exit_time,
  p_total_work_duration,
  p_status,
  p_entry_camera,
  p_exit_camera,
  p_total_sightings,
  p_entry_photo,
  p_exit_photo,
  p_entry_confidence,
  p_exit_confidence
);

-- Placeholders (any parameter can be NULL; NULL means "do not update that field")
CALL update_attendance_record(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);


5.2
update_employee_data22

Short Description

Updates an existing employee’s profile with only the fields you provide (non-NULL values). Always refreshes last_seen and updated_at. If p_face_data_id is provided, it inserts a new face record and increments total_embeddings. If the (employee_id, organization_id) pair does not exist, it raises SQLSTATE '45000' with message "Employee not found for update".

Usage
CALL update_employee_data22(
  p_employee_id,
  p_organization_id,
  p_name,
  p_department,
  p_email,
  p_phone,
  p_position,
  p_hire_date,
  p_photo_data,
  p_embedding_data,
  p_quality_score,
  p_face_data_id,
  p_face_descriptor,
  p_face_image_data,
  p_is_primary,
  p_face_quality_score
);

-- Placeholders (any parameter can be NULL; NULL means "do not update that field")
CALL update_employee_data22(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);


6.1

Procedure Name

usp_GetAttendance

Short Description

Retrieves attendance records for a given organization within a date range.
If no dates are provided, it defaults to the last 1 month (from today back). You can optionally filter by a specific employee. If p_StartDate > p_EndDate, the procedure raises an error.

Usage
CALL usp_GetAttendance(p_OrganizationId, p_EmployeeId, p_StartDate, p_EndDate);

Example: get attendance for all employees in org 101 for a specific date range
CALL usp_GetAttendance(101, NULL, '2025-08-01', '2025-08-31');

Example: get attendance for a single employee in org 101 over the default last month
CALL usp_GetAttendance(101, 'emp-12345', NULL, NULL);

Example with placeholders (dates and employee ID may be NULL):
CALL usp_GetAttendance(?, ?, ?, ?);

Parameters

p_OrganizationId — INT (Required)
The organization ID.
p_EmployeeId — VARCHAR(50) (Optional, Nullable)
If provided, filters by employee. If NULL, includes all employees.
p_StartDate — DATE (Optional, Nullable)
Start date for filtering. Defaults to one month before today if NULL.
p_EndDate — DATE (Optional, Nullable)
End date for filtering. Defaults to today if NULL.

Result

The procedure returns attendance records with the following columns:

id

employee_id
organization_id
date
first_entry_time
last_exit_time
total_work_duration
status
entry_camera
exit_camera
total_sightings
entry_photo
exit_photo
entry_confidence
exit_confidence
is_manually_edited
last_edited_at
approved_by
approved_at
created_at
updated_at

Ordered by date (DESC), then employee_id (ASC).




7.1

SyncCameraConfiguration

Short Description

Synchronizes a camera streaming server configuration for an organization.
If a config already exists, it updates it; otherwise, it creates a new one. Also logs the action in organization_activities. Returns a success message.

Usage
CALL SyncCameraConfiguration(p_organization_id, p_user_id, p_stream_server_ip, p_hls_port, p_webrtc_port);

Example: sync camera config for organization 101

CALL SyncCameraConfiguration(
  101,                   -- Organization ID
  55,                    -- User ID performing sync
  '192.168.10.25',       -- Stream server IP
  8080,                  -- HLS port
  9090                   -- WebRTC port
);


Example with placeholders:
CALL SyncCameraConfiguration(?, ?, ?, ?, ?);

Parameters
p_organization_id — INT (Required)
Organization ID.
p_user_id — INT (Required)
User performing the sync (for audit logging).
p_stream_server_ip — VARCHAR(45) (Required)
Primary IP of the stream server.
p_hls_port — INT (Required)
Port for HLS streaming.
p_webrtc_port — INT (Required)
Port for WebRTC streaming.

Result
On success, the procedure returns:

message
Camera configuration synchronized successfully



7.2

UpdateCameraExtended

Short Description

Updates or inserts extended camera properties (analysis and configuration) for a specific camera within an organization.
If the camera does not exist or doesn’t belong to the given organization, the procedure raises an error.
On success, the extended properties are stored/updated in camera_analysis_extensions, an activity log entry is recorded in organization_activities, and a success message is returned.

Usage
CALL UpdateCameraExtended(
  p_camera_id,
  p_organization_id,
  p_user_id,
  p_area,
  p_area_type,
  p_webrtc_url,
  p_status,
  p_network_config
);


Example: update extended properties for camera 123

CALL UpdateCameraExtended(
  123,                         -- Camera ID
  101,                         -- Organization ID
  55,                          -- User ID performing update
  'Main Entrance Zone',        -- Area
  'restricted',                -- Area type
  'webrtc://192.168.1.25/live',-- WebRTC URL
  'active',                    -- Status
  '{"ip":"192.168.1.25","mask":"255.255.255.0"}' -- Network config JSON
);


Example with placeholders (any field except p_camera_id / p_organization_id can be NULL to keep unchanged):
CALL UpdateCameraExtended(?, ?, ?, ?, ?, ?, ?, ?);

Parameters

p_camera_id — INT (Required)
Unique identifier of the camera. Must exist in the cameras table under the specified organization.
p_organization_id — INT (Required)
Organization ID that owns the camera.
p_user_id — INT (Required)
ID of the user performing the update (used for auditing).
p_area — VARCHAR(255) (Optional, Nullable)
Area/zone description linked to the camera.
p_area_type — VARCHAR(50) (Optional, Nullable)
Type of area (e.g., restricted, public, private).
p_webrtc_url — VARCHAR(500) (Optional, Nullable)
WebRTC streaming URL.
p_status — VARCHAR(20) (Optional, Nullable)
Extended camera status (e.g., active, inactive, faulty).
p_network_config — JSON (Optional, Nullable)
Network configuration details in JSON format.

Result

On success, the procedure returns:

message
Camera extended properties updated successfully

If the camera does not exist for the organization, it raises:

SQLSTATE '45000'

MESSAGE_TEXT = 'Camera not found or access denied'


7.4

AddAnalysisResult

Short Description

Adds a new real-time analysis result for a specific camera in an organization.
It inserts into realtime_descriptions, updates camera_analysis_extensions, and optionally generates a critical hazard notification. The action is logged in organization_activities. Returns the generated description_id and organization_id.

Usage
CALL AddAnalysisResult(
  p_camera_id,
  p_organization_id,
  p_user_id,
  p_session_id,
  p_description,
  p_people_count,
  p_hazard_detected,
  p_critical_hazard,
  p_hygiene_level,
  p_safety_level,
  p_productivity_score,
  p_confidence_score,
  p_analysis_type,
  p_ip_address,
  p_user_agent
);


Example: insert an analysis result with hazard detection

CALL AddAnalysisResult(
  123,                       -- Camera ID
  101,                       -- Organization ID
  55,                        -- User ID
  789,                       -- Session ID
  'Worker without helmet',   -- Description
  5,                         -- People count
  TRUE,                      -- Hazard detected
  TRUE,                      -- Critical hazard
  'low',                     -- Hygiene level
  'unsafe',                  -- Safety level
  0.45,                      -- Productivity score
  0.95,                      -- Confidence score
  'safety',                  -- Analysis type
  '192.168.1.55',            -- IP address
  'Mozilla/5.0 Chrome/120'   -- User agent
);


Example with placeholders (any nullable values can be NULL):

CALL AddAnalysisResult(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);

Parameters

p_camera_id — INT (Required)
Target camera ID. Must exist under the specified organization.
p_organization_id — INT (Required)
Organization ID.
p_user_id — INT (Required)
User performing the analysis entry (for logging).
p_session_id — INT (Optional, Nullable)
Session identifier linking multiple analysis results.
p_description — TEXT (Optional, Nullable)
Textual description of the analysis.
p_people_count — INT (Optional, Nullable)
Number of people detected.
p_hazard_detected — BOOLEAN (Optional, Nullable)
TRUE if any hazard is detected.
p_critical_hazard — BOOLEAN (Optional, Nullable)
If TRUE, a critical hazard notification is created.
p_hygiene_level — VARCHAR(20) (Optional, Nullable)
Hygiene level classification (e.g., low, medium, high).
p_safety_level — VARCHAR(20) (Optional, Nullable)
Safety level classification (e.g., safe, unsafe).
p_productivity_score — DECIMAL(3,2) (Optional, Nullable)
Productivity score (0–1 scale or percentage).
p_confidence_score — DECIMAL(3,2) (Optional, Nullable)
Confidence score of analysis.
p_analysis_type — VARCHAR(20) (Optional, Nullable)
Type/category of analysis (e.g., safety, hygiene).
p_ip_address — VARCHAR(45) (Optional, Nullable)
IP address of client making the request.
p_user_agent — VARCHAR(500) (Optional, Nullable)
User agent string of client.

Result

On success, returns:

description_id	organization_id
20250915-12345	101

description_id is auto-generated (YYYYMMDD-random5digits).

organization_id confirms the org context.

If the camera does not exist for the organization, raises:

SQLSTATE '45000'

MESSAGE_TEXT = 'Camera not found or access denied'



7.5

DailyBackup

Short Description

Performs a daily backup and cleanup of real-time descriptions.

Backs up records older than 1 day into a backup table (realtime_descriptions_backup).

Deletes records older than 90 days from realtime_descriptions.

Logs the operation in migration_log.

Optionally records the backup event in organization_activities if an organization is specified.

Usage
CALL DailyBackup(p_organization_id, p_user_id);


Example: run daily backup for all organizations

CALL DailyBackup(NULL, 55);  -- NULL org = all orgs, run by user 55


Example: run daily backup for organization 101 only

CALL DailyBackup(101, 55);

Parameters

p_organization_id — INT (Optional, Nullable)

If NULL, applies to all organizations.

If provided, applies only to that organization’s data.

p_user_id — INT (Required)

The user running the backup (logged in migration_log and organization_activities).

Behavior

Backup Step

Creates the table realtime_descriptions_backup (if it doesn’t exist).

Copies all realtime_descriptions older than 1 day.

Cleanup Step

Deletes all realtime_descriptions older than 90 days.

Logging Step

Inserts a record into migration_log with type daily_backup and status completed.

If p_organization_id is provided, logs the event in organization_activities.

Result

This procedure does not return a dataset. Instead, success is confirmed by entries in:

migration_log

organization_activities (if org provided)