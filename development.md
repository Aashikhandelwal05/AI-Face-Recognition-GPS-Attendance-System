# Development Log — AI Face Recognition + GPS Attendance System

---

## Task 2 — Face Recognition AI

**29 Sep** — Set up the face recognition engine using InsightFace (`app/ai/face_model.py`).

- Added a function that reads a photo and turns it into a unique number pattern (embedding) that represents that person's face.
- The system only accepts photos with exactly one face — it rejects photos with no face or multiple faces.
- Added a matching function that compares two face embeddings and decides if they belong to the same person.
- The AI model loads once when the app starts and stays in memory — no repeated loading.
- Created a database table (`app/models/face_embedding.py`) to save each employee's face data so it can be used later for recognition.

---

## Task 3 — Fixing Dependencies, Security Issue & Testing

**30 Sep** — Got the project running, fixed a security problem in face matching, and confirmed all tests pass.

- The project was failing to install because one of its packages (`insightface`) needed a C++ compiler to build itself, which most machines don't have set up. Switched to a newer version that comes pre-built, so it installs without any extra tools.
- Along with that, updated the numpy and opencv version pins in `requirements.txt` to match what's actually installed and working — the old pinned versions conflicted with the newer insightface.
- During live testing, discovered a security issue: the system was accepting photos of two completely different people as a match. This happened because the similarity threshold (the minimum score required to count as a match) was set too low at `0.4`. A wrong person scored `0.4117` and was incorrectly let through.
- Raised the threshold to `0.55` in the `.env` file. At this level, different people are correctly rejected and the right person still gets matched.
- Ran all 158 automated tests — everything passed.
- Started the live server and tested registering an employee and marking attendance through the browser interface at `/docs`.
