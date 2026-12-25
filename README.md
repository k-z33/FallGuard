<div align="center">

# 🛡️ FallGuard
### AI Patient Monitoring & Fall Detection, privacy first

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-dashboard-009688?logo=fastapi&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-pose%20%26%20face-FF6F00)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![CI](https://github.com/k-z33/FallGuard/actions/workflows/ci.yml/badge.svg)
![Status](https://img.shields.io/badge/status-research%20prototype-blueviolet)

![FallGuard demo](docs/demo.gif)

*Demo uses simulated (scripted) pose data and the rule-based detector. No real patient appears.*

[▶ Full demo video](docs/demo.mp4)

</div>

> ⚠️ **Not a medical device.** FallGuard is a safety-support prototype. It can miss falls and raise
> false alarms, has not been clinically validated, and does not replace nursing supervision.

## The problem
A patient who falls when nobody is watching may wait a long time for help. FallGuard watches an
ordinary camera feed and alerts staff, without storing video.

## Features
| | Feature |
|---|---|
| 🚨 | Fall detection with siren, dashboard alert, notification and webhook |
| 🧍 | Posture: standing (orange), sitting (blue), lying (green), fall (red), walking |
| ✋ | Raised hand calls for help |
| 👁️ | Eyes open / closed, with a spoken response check when a patient is still and silent |
| 👥 | Counts people and keeps following one patient |
| 🔒 | Privacy mode: only a skeleton is shown |
| 📊 | Live activity, posture time, 7-day fall chart, CSV report with response times |

## Architecture
```mermaid
flowchart LR
    A[Camera / RTSP / video] --> B[OpenCV<br/>latest frame]
    B --> C[MediaPipe Pose]
    B --> D[MediaPipe Face<br/>eyes]
    C --> E[Fall detector<br/>rules + Random Forest]
    C --> F[Posture & gesture]
    D --> G[Response check]
    E --> H[(SQLite events<br/>+ audit log)]
    F --> H
    G --> H
    H --> I[FastAPI dashboard]
    H --> J[Siren / webhook / JSON logs]
```

## Results
**Fall detection** on the UR Fall dataset (30 fall and 40 daily-activity sequences, 5-fold,
scored only on sequences the model did not see):

| Mode | Falls caught | False alarms |
|---|---|---|
| Rules only | 26/30 (87%) | 14/40 (35%) |
| **Machine learning** | **26/30 (87%)** | **5/40 (12%)** |

**Posture model:** 83% accuracy (lying 86%, standing 89%, sitting 65% recall).

These datasets are small and from limited settings. Real-world accuracy will differ and has not been measured.

## Quick start (macOS)
```bash
git clone https://github.com/k-z33/FallGuard.git
cd FallGuard
bash setup.sh                                   # environment, models, dashboard password
source .venv/bin/activate
python -m scripts.check_camera                  # allow camera access
bash train_all.sh                               # downloads public data and trains (large download)
bash run.sh                                     # http://127.0.0.1:8000
```
Set `DECIDER=ml` in `.env`. Intel and Apple Silicon Macs are handled by `requirements.txt`.

## Security and privacy
| Control | Implementation |
|---|---|
| Data minimisation | Video is processed in memory and never saved |
| Authentication | Basic auth, 12+ character password, lockout after repeated failures |
| CSRF | Custom header required on state-changing requests |
| Audit trail | Acknowledgements, privacy switches and report exports are recorded |
| SIEM ready | Alerts and failed logins logged as JSON (for example for Wazuh) |
| Exposure | Binds to localhost by default |
| Container | Non-root, read-only filesystem, dropped capabilities |
| Secrets | `.env`, data and trained models are git-ignored |

**Known gaps before any hospital use:** no HTTPS, single shared account, no role-based access,
no encryption at rest, no formal threat model or compliance assessment.

## Project structure
```
app/        detection, camera, dashboard, alerts, storage
scripts/    data download, training, recording, evaluation
tests/      unit and API tests
docs/       demo video and GIF
```
Run tests: `python -m pytest -q`

## Limitations
- One camera and one followed patient. A side view with the whole body visible works best.
- Poor light, blankets and occlusion reduce detection.
- Eyes are only readable when the face is large enough.
- It **cannot tell sleep from unconsciousness**. It asks the patient to respond and alerts a human.

## Roadmap
- [ ] HTTPS, per-user accounts and roles
- [ ] Multiple cameras and PostgreSQL
- [ ] Alert escalation (SMS / pager)
- [ ] Larger, consented and diverse dataset
- [ ] Ethics approval and clinical validation

## Data and licences
- [UR Fall Detection Dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html), Kwolek & Kępski (2014), CC BY-NC-SA 4.0, **non-commercial only**
- [Posture photos](https://huggingface.co/datasets/pat2echo/fall-detection-posture-classification) by pat2echo, CC BY 4.0
- MediaPipe, Apache-2.0

## Author
**Kainat Zahra** · BDS (dentistry) → AI Operations and healthcare cybersecurity · [@k-z33](https://github.com/k-z33)
