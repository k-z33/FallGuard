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

## What this project is
An end-to-end patient safety monitor: camera input, pose and face analysis, a trained fall model,
alerting, an audited dashboard and security controls, running on a single Mac.

One question guides the design: **what happens to the patient if this system is wrong?** That is why
alarms need a human acknowledgement, the system never claims a patient is unconscious, and the
limits are written down.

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

## Skills demonstrated
| Domain | What was built |
|---|---|
| Computer vision | MediaPipe pose and face pipelines, sideways retry for lying people, patient tracking |
| Machine learning | Random Forest fall and posture models, grouped cross-validation, error analysis |
| Backend | FastAPI service, live MJPEG stream, SQLite event store, background workers |
| Frontend | Live dashboard with charts, alerts and report export |
| Application security | Authentication, CSRF protection, rate limiting, audit log, container hardening |
| Security testing | Bandit static analysis and pip-audit dependency audit in CI |
| Clinical domain | Safety-first alert logic: response check, help gesture, bed zone, acknowledgement |

## Healthcare focus
| Concern | How FallGuard handles it |
|---|---|
| Missed fall | Rules and model combined options, person-lost-after-fall handling, limits documented |
| Alarm fatigue | Confirmation delay, recovery cancels suspicion, model mode cut false alarms from 35% to 12% |
| Dignity and modesty | Skeleton-only privacy mode, no video recording |
| Sleeping vs. unresponsive | No diagnosis; inside the bed zone staff are asked to check, elsewhere the patient is asked first |
| Staff accountability | Who acknowledged each alert, and how fast, is recorded |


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

## Compliance mapping (self-assessment, not certification)
| HIPAA Security Rule safeguard | Status | Evidence or gap |
|---|---|---|
| §164.312(a)(1) Access control | Partial | Password protected; one shared account, no roles |
| §164.312(a)(2)(i) Unique user identification | Not met | Shared account |
| §164.312(a)(2)(iv) Encryption at rest | Not met | SQLite database is not encrypted |
| §164.312(b) Audit controls | Partial | Audit table and JSON logs; not tamper-proof |
| §164.312(c)(1) Integrity | Not met | No integrity verification of records |
| §164.312(d) Authentication | Partial | Basic auth, no MFA |
| §164.312(e)(1) Transmission security | Not met | No TLS; localhost only |
| §164.308(a)(1) Risk analysis | Not done | Only the short threat table below |

## Threats considered
| Threat | Mitigation | Residual risk |
|---|---|---|
| Password guessing | Rate limit, long password | Lockout can be abused to block staff |
| Eavesdropping | Localhost binding | Unsafe if exposed without HTTPS |
| Cross-site requests | Required custom header | Low |
| Malicious model file | Models are built locally, git-ignored | `joblib` files can run code; never load untrusted ones |
| Secret leakage | `.env` git-ignored | Depends on operator care |
| Camera or network loss | Offline event, banner, webhook | Falls are missed while offline |

## Security scan
Run on 25 December 2026 against this code.

| Tool | Result |
|---|---|
| Bandit (static analysis) | 0 high, 1 medium, 12 low. The medium one (webhook URL scheme) is **fixed** |
| Low findings | Reviewed: fixed-argument `subprocess` calls to `curl`, `say` and `afplay` without a shell |
| pip-audit (dependencies) | 1 open: CVE-2026-137940 in `pillow` 13.0.0 (indirect dependency), no fixed version listed |

This is a self-performed automated scan, not a penetration test.## Quick start (macOS)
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


## Demo sequence
1. `bash run.sh`, then open the dashboard
2. Stand, walk, sit and lie down; watch the colour and label change
3. Raise a hand and acknowledge the HELP alert
4. Simulate a fall **on a mattress with a helper**, then stop the alarm
5. Switch privacy mode on and download the report

## Repository layout
```
FallGuard/
├── app/
│   ├── main.py          API, login, dashboard routes
│   ├── camera.py        monitoring loop
│   ├── pose.py face.py  MediaPipe wrappers
│   ├── detector.py      fall rules
│   ├── features.py      fall model features
│   ├── gestures.py      posture model
│   ├── condition.py     help gesture, response check, walking
│   ├── store.py         events and audit log
│   └── static/          dashboard
├── scripts/             data download, training, evaluation
├── tests/               unit and API tests
├── docs/                demo video and GIF
├── setup.sh  run.sh  train_all.sh
└── Dockerfile  docker-compose.yml
```
**Not in the repository by design:** `.env`, datasets, the event database, recordings and trained models.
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

## Licence and use
Educational and portfolio project. Not a certified medical device. Do not deploy with real patients
without consent, ethics approval, clinical validation and a proper security review.

## Author
**Dr. Kainat Zahra Khalil**, BDS · PMDC-registered Dental Surgeon · EduQual Level 6 Diploma in AI Operations<br>
Moving from clinical practice into healthcare security: SOC Analyst, EDR Analyst and Healthcare Security Analyst roles.

GitHub: [@k-z33](https://github.com/k-z33) · Related project: [Healthcare IoMT EDR](https://github.com/k-z33/Healthcare_IOMT-EDR)
