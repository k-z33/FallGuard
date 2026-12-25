# FallGuard: AI Patient Monitoring & Fall Detection

Camera se girne ka pata lagane wala **safety-support alert system**. Yeh medical device nahi hai
aur nurse ya attendant ki nigrani ki jagah nahi le sakta.

## Architecture
Camera -> OpenCV -> MediaPipe Pose -> Rules + trained Random Forest -> Alert (sound, dashboard,
SQLite, JSON log, webhook)

## Mac par chalana (har command `fallguard` folder mein)

### 1. Setup (ek dafa)
Python 3.12 install karein, phir:
```
bash setup.sh
```
Aakhir mein jo username aur password print ho, note kar lein (`.env` mein bhi hai).

### 2. Camera permission
```
source .venv/bin/activate
python -m scripts.check_camera
```
macOS camera ki ijazat maange to **Allow** karein. `q` se band karein.

### 3. Pehla live test (bina training, sirf rules)
```
bash run.sh
```
http://127.0.0.1:8000 kholein.

### 4. Training data
```
source .venv/bin/activate
python -m scripts.download_data          # UR Fall: 30 fall + 40 normal
python -m scripts.record normal --count 20
python -m scripts.record fall --count 15
```
Normal clips: baithna, jhukna, namaz, bed par letna, cheez uthana, tez baithna.
Fall clips: mukhtalif simt se, sirf mattress par, koi saath ho. Clip khatam hone tak letay rahein.
Recording mein person shuru se frame mein khara ho.

### 5. Train
```
python -m scripts.train
```
Teen modes ka score print hota hai (`models/fall_model.report.txt` mein bhi). Jo mode zyada falls pakde
aur kam false alarm de, `.env` mein `DECIDER=rules`, `ml` ya `either` likhein. Phir `bash run.sh`.

### 6. Final test
Naye clips `eval/fall` aur `eval/normal` mein rakh kar `set -a; source .env; set +a; python -m scripts.evaluate eval` chalayein.

| Test | Expected |
|---|---|
| 1 minute chalna, baithna, jhukna | Koi alert nahi |
| Aaram se mattress par letna | Aam tor par alert nahi |
| Mattress par simulated fall, 5 sec letay rehna | Sound + red banner |
| Acknowledge dabana | Sound band |
| Girke foran uth jana | Alert nahi |
| Camera cover karna | Screen par NO_PERSON (alert nahi, yeh limitation hai) |

Har test 10 dafa karke result likhein.

## Settings (`.env`)
| Setting | Matlab |
|---|---|
| CAMERA_SOURCE | `0` Mac camera, `1` doosra camera, ya `rtsp://...` |
| CONFIRM_SECONDS | Itni der letay rahe to alert |
| BED_ZONE | Bed ka area (x1,y1,x2,y2, 0 se 1); is mein alert nahi. Dhyan: bed ke area mein girna bhi ignore hoga |
| SOUND_ALARM | Mac par siren |
| ALERT_WEBHOOK_URL | n8n / Slack jaisi service ko alert |

## Safe vs Risky
| Safe | Risky |
|---|---|
| Apni ya consent wali videos | Bina consent patient ki recording |
| 127.0.0.1 par chalana | Port 8000 network ya internet par kholna (HTTPS nahi hai) |
| `.env`, `mydata/`, model local rakhna | Inhein GitHub par daalna |
| Apni banayi `.joblib` file load karna | Kisi aur ki `.joblib` file (code chala sakti hai) |
| Mattress par simulated fall | Sakht farsh par girna |

## Data license
UR Fall Detection dataset CC BY-NC-SA 4.0 hai: sirf non-commercial academic use. Us par trained model
ko commercial product mein na lagayein; author se ijazat lein ya apna consented data use karein.
Citation: Kwolek & Kepski, Computer Methods and Programs in Biomedicine 117(3), 2014.

## Limitations
- Ek person, ek camera. Side view behtar; poora jism dikhna chahiye. Andhera aur occlusion miss karwate hain.
- Dataset chhota hai aur ek jaisay office environment ka hai; apne kamre ke clips zaroor add karein.
- Ek shared login; roles/SSO nahi. 10 ghalat passwords par login 1 minute sab ke liye band.
- Mac lid band ho to monitoring ruk sakti hai. Charger lagayein aur lid khuli rakhein.
- Docker Mac ka webcam nahi dekhta; Mac par `run.sh` use karein. Docker sirf IP camera ke liye.

## Hospital se pehle zaroori
HTTPS, per-user accounts, multi-camera, alert escalation, ethics approval, patient consent,
asli environment mein clinical validation.

## Posture, rang aur aankhen
Lying = green, Sitting = blue, Standing = orange, Fall = red, Checking = yellow.
Eyes open/closed MediaPipe Face Landmarker se aata hai (pehle se trained). Chehra chhota, dhaka ya
andhere mein ho to "Not visible". **CHECK_PATIENT** ka matlab: aankhen band aur `CHECK_SECONDS` tak koi
harkat nahi. Yeh behoshi ka test nahi; soya hua insaan bhi aisa hi lagta hai. BED_ZONE ke andar yeh
warning nahi aati. Camera ki taraf paon karke letna ghalat (SITTING) pehchana ja sakta hai.

## Live activity, help aur response check
- Haath kandhon se upar taqreeban 1 second rakhein: **HELP** alert aur siren.
- Aankhen band aur koi harkat nahi (30 sec): Mac poochta hai "Are you okay?". 15 sec mein haath, aankhen
  kholna ya hilna na ho to **NO_RESPONSE** alert. BED_ZONE ke andar sawal nahi, sirf **CHECK_PATIENT**.
- Gir kar 30 sec bilkul na hilne par bhi yahi sawal poocha jata hai.
- 4 tak log gine jate hain; ek "patient" follow hota hai, baqi "Person 2, 3".
- Yeh rules hain, medical diagnosis nahi. System "unconscious" confirm nahi kar sakta.

## Apne postures aur gestures par training
Server band karein (`Ctrl+C`), phir:
```
source .venv/bin/activate
python -m scripts.collect          # 3 rounds: standing, sitting, lying, hand_raised
python -m scripts.train_posture    # accuracy report + models/posture_model.joblib
bash run.sh
```
Sirf body points save hote hain, video nahi. Alag kapron, roshni, jagah aur logon ke saath record karne se
accuracy behtar hoti hai. Speed ke liye `lite` pose model default hai; zyada accuracy ke liye `.env` mein
`MODEL_PATH=models/pose_landmarker_full.task`.

## Public data se training (khud record kiye baghair)
```
bash train_all.sh
```
UR Fall (fall model) aur Hugging Face ke stand/sit/lie photos (posture model) khud download hote hain.
Posture photos sirf 1 shakhs ki hain aur data chhota hai, is liye dikhaya gaya accuracy naye patient par
kam ho sakta hai. 80% se kam ho to model use nahi hota aur rules chalte rehte hain. Haath uthana rules se
pehchana jata hai. Attribution: pat2echo (CC BY 4.0); Kwolek & Kepski (CC BY-NC-SA 4.0, non-commercial).
