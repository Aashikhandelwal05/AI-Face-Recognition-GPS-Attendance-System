# Development Log — AI Face Recognition + GPS Attendance System

---

## Task 2 — Face Recognition AI

**29 Sep** — Set up the face recognition engine using InsightFace (`app/ai/face_model.py`).

- Added function that reads a photo and turns it into a unique number pattern (embedding) that represents that person's face.
- The system only accepts photos with exactly one face — it rejects photos with no face or multiple faces.
- Added a matching function that compares two face embeddings and decides if they belong to the same person.
- The AI model loads once when the app starts and stays in memory — no repeated loading.
- Created a database table (`app/models/face_embedding.py`) to save each employee's face data so it can be used later for recognition.
- Built the `POST /api/v1/face/recognize` endpoint, connecting the matching logic to a FastAPI route that accepts an image and returns whether it matches a registered employee.

---

## Task 3 — Dependency Fix

**30 Sep** — Fixed the InsightFace installation issue by updating the required package versions.

- The project was failing to install because `insightface` needed a C++ compiler to build itself, which most machines don't have set up. Switched to a newer version that comes pre-built, so it installs without any extra tools.
- Updated the numpy and opencv version pins in `requirements.txt` to match what's actually installed and working — the old pinned versions conflicted with the newer insightface.
- Verified imports for InsightFace, ONNX Runtime, NumPy, and OpenCV all succeed.

---

## Task 3 — Backend Integration

**30 Sep** — Integrated the face recognition module with the FastAPI backend and validated the related APIs.

- Connected the existing face recognition module (from Task 2) with the FastAPI backend.

---

## Task 3 — Face Recognition API

**30 Sep** — Validated the face registration and face recognition API flow and fixed integration issues.

- Tested face registration and recognition API integration end-to-end.
- During live testing, discovered a security issue: the system was accepting photos of two completely different people as a match. The similarity threshold was set too low at `0.4`. A wrong person scored `0.4117` and was incorrectly let through.
- Raised the threshold to `0.55` in the `.env` file. At this level, different people are correctly rejected and the right person still gets matched.
- Ran all 158 automated tests — everything passed.
- Started the live server and tested registering an employee and marking attendance through the browser interface at `/docs`.

---

## Task 3 — API Validation

**30 Sep** — Tested API inputs, responses and basic error handling for the face-recognition endpoints.

- Tested registration with multiple images of different identities. Correctly rejected mixed identities with HTTP 409; no invalid registration created.
- Tested registration with an image containing no face. Correctly rejected request with HTTP 422 and returned "No face detected".
- Tested registration with an image containing multiple faces. Correctly rejected request with HTTP 422 because exactly one face is required.
- Tested face recognition with an unregistered person. Correctly returned `recognized=false`, `employee_id=null`, similarity 0.1227 below threshold 0.55.
- Tested registration with multiple valid images of the same person. Registration succeeded and embeddings were stored successfully.
- Tested registering the same employee ID a second time. Correctly rejected with HTTP 409, confirming the employee is already registered.
- Tested uploading a non-image file (PDF) as a face photo. Correctly rejected with HTTP 415, with a clear list of allowed file types returned in the response.
- Tested a request with no API key included. Correctly rejected with HTTP 401 and a "Missing API key" message.

---

## Task 3 — Employees Management APIs

**30 Sep** — Completed the remaining Task 3 endpoints and confirmed the system updates live.

- Built `GET /api/v1/face/{employee_id}` to fetch a registered employee's details.
- Built `DELETE /api/v1/face/{employee_id}` to remove an employee and all of their stored face embeddings.
- Verified dynamic loading: registered a new employee while the server was already running, and confirmed they were recognized immediately, with no restart needed.