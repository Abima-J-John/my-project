import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import pickle
import pandas as pd
from datetime import datetime
from openpyxl import load_workbook, Workbook
from openpyxl.styles import Font, PatternFill, Alignment

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXCEL_PATH           = "attendance.xlsx"
CLASSIFIER_PATH      = "classifier.pkl"
CONFIDENCE_THRESHOLD = 0.55   # tuned for best recognition across both videos
MARGIN_REQUIRED      = 0.20   # top-2 gap must be large enough to be sure
UNKNOWN_MERGE_DIST   = 1.40   # very generous: same person any angle = 1 entry
KNOWN_CLEANUP_DIST   = 0.70   # tight: only remove unknown if nearly identical to known
UNKNOWN_PER_PERSON_COOLDOWN = 15   # seconds between updates for same unknown
UNKNOWN_NEW_ENTRY_COOLDOWN  = 25   # seconds before ANY new unknown entry is allowed

st.set_page_config(page_title="Smart Attendance", page_icon="📸", layout="wide")
st.title("📸 Smart Attendance System")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LOAD MODELS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@st.cache_resource
def load_models():
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(
        name='buffalo_sc',
        root=r'C:\Users\DELL\.insightface\models'
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app

@st.cache_resource
def load_classifier():
    if not os.path.exists(CLASSIFIER_PATH):
        st.error("❌ classifier.pkl not found.")
        st.stop()
    with open(CLASSIFIER_PATH, "rb") as f:
        data = pickle.load(f)
    return data["model"], data["encoder"], data["normalizer"], data["people"]

face_app                                 = load_models()
model, encoder, normalizer, known_people = load_classifier()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FACE QUALITY CHECK
#
# Problem: In video 2 (720x1280 portrait), the person sometimes tilts the
# phone so only chin/neck fills the top of the frame. InsightFace detects
# this chin region and HALLUCINATES all 5 landmarks inside it.
#
# Solution: Use landmark GEOMETRY as the only reliable check.
# InsightFace kps = [left_eye, right_eye, nose, left_mouth, right_mouth]
#
# On a real face:  eye_y < nose_y < mouth_y  AND  mouth_y - eye_y >= 28% of h
# On a chin crop:  all 5 landmarks are crammed into the chin → span is tiny
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def is_valid_face(face, frame_h, frame_w):

    # ── 1. InsightFace detection score ───────────────────────────────────────
    if getattr(face, 'det_score', 1.0) < 0.75:
        return False

    x1 = float(face.bbox[0])
    y1 = float(face.bbox[1])
    x2 = float(face.bbox[2])
    y2 = float(face.bbox[3])
    w  = x2 - x1
    h  = y2 - y1

    # ── 2. Minimum face size ─────────────────────────────────────────────────
    # Relaxed: was 10% of min dimension, now 5% so distant/small faces pass
    min_size = max(25, int(min(frame_w, frame_h) * 0.05))
    if w < min_size or h < min_size:
        return False

    # ── 3. Aspect ratio ──────────────────────────────────────────────────────
    ratio = w / max(h, 1)
    if ratio < 0.30 or ratio > 2.8:
        return False

    # ── 4. Landmark geometry — THE definitive chin-crop filter ───────────────
    kps = getattr(face, 'kps', None)

    if kps is None or len(kps) < 5:
        # No landmarks: only reject if box starts in very top 8% of frame
        if y1 < frame_h * 0.08:
            return False
        return True

    eye_l_y  = float(kps[0][1])
    eye_r_y  = float(kps[1][1])
    nose_y   = float(kps[2][1])
    mth_l_y  = float(kps[3][1])
    mth_r_y  = float(kps[4][1])
    eye_l_x  = float(kps[0][0])
    eye_r_x  = float(kps[1][0])

    eye_y   = (eye_l_y + eye_r_y) / 2.0
    mouth_y = (mth_l_y + mth_r_y) / 2.0

    # 4a. Natural vertical order: eyes → nose → mouth
    if not (eye_y < nose_y < mouth_y):
        return False

    # 4b. Eyes must be in the upper 65% of the bounding box (relaxed from 55%)
    if (eye_y - y1) / max(h, 1) > 0.65:
        return False

    # 4c. Mouth must be below the midpoint of the bounding box
    if (mouth_y - y1) / max(h, 1) < 0.35:
        return False

    # 4d. Eye-to-mouth span >= 18% of box height (relaxed from 28%)
    # Chin crops still fail this; distant real faces now pass
    if (mouth_y - eye_y) < h * 0.18:
        return False

    # 4e. Eyes must be horizontally separated
    if abs(eye_r_x - eye_l_x) < w * 0.06:
        return False

    return True


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FACE RECOGNITION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def recognize_faces(frame_bgr, threshold):
    results          = []
    frame_h, frame_w = frame_bgr.shape[:2]

    try:
        faces = face_app.get(frame_bgr)
    except Exception:
        return frame_bgr, results

    for face in faces:
        if not is_valid_face(face, frame_h, frame_w):
            # Grey box = rejected (chin crop / too small / bad geometry)
            bx1, by1, bx2, by2 = [int(v) for v in face.bbox]
            cv2.rectangle(frame_bgr, (bx1, by1), (bx2, by2), (110, 110, 110), 1)
            cv2.putText(frame_bgr, "skip", (bx1, max(by1 - 4, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 110, 110), 1)
            continue

        x1 = max(0, int(face.bbox[0]))
        y1 = max(0, int(face.bbox[1]))
        x2 = min(frame_w, int(face.bbox[2]))
        y2 = min(frame_h, int(face.bbox[3]))

        emb_2d     = normalizer.transform(face.embedding.reshape(1, -1))
        emb_flat   = emb_2d.flatten()
        proba      = model.predict_proba(emb_2d)[0]
        best_idx   = int(np.argmax(proba))
        confidence = proba[best_idx]
        second     = sorted(proba, reverse=True)[1] if len(proba) > 1 else 0.0
        margin     = confidence - second

        if (confidence >= threshold) and (margin >= MARGIN_REQUIRED):
            name  = encoder.inverse_transform([best_idx])[0]
            label = f"{name} ({confidence:.0%})"
            color = (0, 200, 0)
        else:
            name  = "Unknown"
            label = f"Unknown ({confidence:.0%})"
            color = (0, 0, 220)

        results.append((name, emb_flat))
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame_bgr, label, (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return frame_bgr, results


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# UNKNOWN VISITOR TRACKING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def match_unknown(emb, visitors):
    best_i, best_d = -1, UNKNOWN_MERGE_DIST
    for i, v in enumerate(visitors):
        d = float(np.linalg.norm(emb - v["avg_emb"]))
        if d < best_d:
            best_d, best_i = d, i
    return best_i

def update_avg(entry, emb):
    n = entry["n"]
    entry["avg_emb"] = (entry["avg_emb"] * n + emb) / (n + 1)
    entry["n"] = n + 1

def remove_false_unknowns(visitors, known_embs, confirmed_names):
    """
    Remove an unknown ONLY if we are confident it is a known person at bad angle.
    (a) Distance < 0.70 to a confirmed-present person's embedding (very tight)
    (b) SVM says it's a confirmed-present person with confidence >= 0.55
        — WITHOUT this threshold, strangers (scoring ~0.15) get wrongly deleted
    """
    kept = []
    for v in visitors:
        # (a) very tight distance check
        close_to_known = any(
            float(np.linalg.norm(v["avg_emb"] - ke)) < KNOWN_CLEANUP_DIST
            for ke in known_embs.values()
        )
        # (b) classifier check WITH minimum confidence
        classifier_says_known = False
        try:
            proba    = model.predict_proba(v["avg_emb"].reshape(1, -1))[0]
            best_idx = int(np.argmax(proba))
            top_conf = float(proba[best_idx])
            top_name = encoder.inverse_transform([best_idx])[0]
            if top_name in confirmed_names and top_conf >= 0.55:
                classifier_says_known = True
        except Exception:
            pass

        if not (close_to_known or classifier_says_known):
            kept.append(v)
    return kept


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EXCEL — new date column each session, never overwrites past data
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def save_attendance_excel(present_dict, absent_list, unknown_visitors, session_date):
    date_only = session_date.split(" ")[0]

    if os.path.exists(EXCEL_PATH):
        wb = load_workbook(EXCEL_PATH)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "Attendance"
        for col, hdr in enumerate(["S.No", "Name"], 1):
            c = ws.cell(row=1, column=col, value=hdr)
            c.font = Font(bold=True)
            c.alignment = Alignment(horizontal='center')

    # Find or create today's date column.
    # Search row 1 from column 3 onwards for today's date or first empty slot.
    date_col = None
    col = 3
    while True:
        cell_val = ws.cell(row=1, column=col).value
        if cell_val == date_only:
            date_col = col   # today's column already exists — reuse it
            break
        if cell_val is None:
            # First empty column — this is where today's date goes
            date_col = col
            hc = ws.cell(row=1, column=col, value=date_only)
            hc.font = Font(bold=True)
            hc.alignment = Alignment(horizontal='center')
            break
        col += 1

    # Build name → row map
    name_to_row = {}
    for r in range(2, ws.max_row + 1):
        v = ws.cell(row=r, column=2).value
        if v:
            name_to_row[str(v)] = r

    # Build status dict
    today_status = {}
    for name, ts in present_dict.items():
        t = ts.split(" ")[1][:5] if " " in ts else ""
        today_status[name] = ("Present", t)
    for name in absent_list:
        today_status[name] = ("Absent", "")
    for i, uv in enumerate(unknown_visitors, 1):
        t = uv["time"].split(" ")[1][:5] if " " in uv["time"] else ""
        today_status[f"Unknown Person {i}"] = ("Visitor", t)

    max_sno = max(
        (ws.cell(row=r, column=1).value for r in range(2, ws.max_row + 1)
         if isinstance(ws.cell(row=r, column=1).value, int)),
        default=0
    )

    colors = {"Present": "90EE90", "Absent": "FFB6C1", "Visitor": "FFFFE0"}

    for name in sorted(today_status.keys()):
        status_type, time_part = today_status[name]

        if name in name_to_row:
            row = name_to_row[name]
        else:
            row     = ws.max_row + 1
            max_sno += 1
            sc = ws.cell(row=row, column=1, value=max_sno)
            sc.font = Font(bold=True)
            sc.alignment = Alignment(horizontal='center')
            nc = ws.cell(row=row, column=2, value=name)
            nc.font = Font(bold=True)
            name_to_row[name] = row

        # Never overwrite a Present entry with Absent
        existing = str(ws.cell(row=row, column=date_col).value or "")
        if "Present" in existing and status_type == "Absent":
            continue

        cell = ws.cell(row=row, column=date_col,
                       value=f"{status_type} {time_part}".strip())
        cell.font      = Font(bold=True)
        cell.alignment = Alignment(horizontal='center')
        cell.fill      = PatternFill(start_color=colors[status_type],
                                     end_color=colors[status_type],
                                     fill_type="solid")
    wb.save(EXCEL_PATH)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SIDEBAR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.sidebar.header("📊 Attendance Register")
st.sidebar.markdown("**Known People:**")
st.sidebar.write(", ".join(known_people))
st.sidebar.markdown("---")

threshold = CONFIDENCE_THRESHOLD
st.sidebar.caption(f"Threshold: {threshold:.2f}  |  Margin: {MARGIN_REQUIRED}")

if os.path.exists(EXCEL_PATH):
    st.sidebar.markdown("---")
    st.sidebar.subheader("📋 All Records")
    try:
        df = pd.read_excel(EXCEL_PATH, sheet_name=0)
        st.sidebar.dataframe(df, use_container_width=True)
    except Exception:
        pass


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SESSION STATE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if "attendance" not in st.session_state:
    st.session_state.attendance = {}
if "unknown_visitors" not in st.session_state:
    st.session_state.unknown_visitors = []


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# VIDEO UPLOAD & PROCESSING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
uploaded_video = st.file_uploader("🎬 Upload Video", type=["mp4", "avi", "mov"])

if uploaded_video is not None:
    st.video(uploaded_video)

    if st.button("▶️ Take Attendance"):
        st.session_state.attendance          = {}
        st.session_state.unknown_visitors    = []
        st.session_state.last_new_unknown_dt = None

        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())
        tfile.flush()

        cap          = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

        frame_placeholder = st.empty()
        progress_bar      = st.progress(0)
        status_text       = st.empty()

        # Adaptive processing: check every N frames for face recognition
        # For short videos (like this 788-frame one), process every 5th frame
        # to catch fast-moving people like Gowri who appear briefly
        if total_frames < 500:
            PROCESS_EVERY = 5
        elif total_frames < 2000:
            PROCESS_EVERY = 8
        else:
            PROCESS_EVERY = 12

        DISPLAY_EVERY = 3   # show preview every 3rd frame — smooth but not flashy

        frame_num      = 0
        last_annotated = None

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_num += 1

            # ── Face recognition on every PROCESS_EVERY-th frame ──────────
            if frame_num % PROCESS_EVERY == 0:
                annotated, face_results = recognize_faces(frame, threshold)
                last_annotated = annotated
                now    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                now_dt = datetime.now()

                for name, emb_flat in face_results:
                    if name != "Unknown":
                        if name not in st.session_state.attendance:
                            st.session_state.attendance[name] = {
                                "time": now, "avg_emb": emb_flat.copy(), "n": 1
                            }
                        else:
                            update_avg(st.session_state.attendance[name], emb_flat)
                    else:
                        idx = match_unknown(emb_flat, st.session_state.unknown_visitors)
                        if idx == -1:
                            # Doesn't match any existing unknown by distance.
                            # Check global new-entry cooldown before creating new entry:
                            # if a new unknown was just created within UNKNOWN_NEW_ENTRY_COOLDOWN
                            # seconds, this is the SAME person at a worse angle — merge instead.
                            last_new = st.session_state.get("last_new_unknown_dt")
                            secs_since = (
                                (now_dt - last_new).total_seconds()
                                if last_new else UNKNOWN_NEW_ENTRY_COOLDOWN + 1
                            )
                            if secs_since < UNKNOWN_NEW_ENTRY_COOLDOWN and st.session_state.unknown_visitors:
                                # Within cooldown — merge into most recent unknown
                                update_avg(st.session_state.unknown_visitors[-1], emb_flat)
                            else:
                                # Genuinely new person — create fresh entry
                                st.session_state.unknown_visitors.append({
                                    "time":      now,
                                    "avg_emb":   emb_flat.copy(),
                                    "n":         1,
                                    "last_seen": now_dt,
                                })
                                st.session_state.last_new_unknown_dt = now_dt
                        else:
                            # Matched existing unknown — per-person cooldown update
                            uv  = st.session_state.unknown_visitors[idx]
                            age = (now_dt - uv["last_seen"]).total_seconds()
                            if age >= UNKNOWN_PER_PERSON_COOLDOWN:
                                update_avg(uv, emb_flat)
                                uv["last_seen"] = now_dt

                status_text.text(
                    f"Frame {frame_num}/{total_frames}  |  "
                    f"Present: {', '.join(st.session_state.attendance.keys()) or 'None'}  |  "
                    f"Unknown visitors: {len(st.session_state.unknown_visitors)}"
                )

            # ── Show preview every DISPLAY_EVERY-th frame ─────────────────
            if frame_num % DISPLAY_EVERY == 0:
                disp = last_annotated if last_annotated is not None else frame
                display = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
                dh, dw  = display.shape[:2]
                target_w = 480
                if dw != target_w:
                    display = cv2.resize(display, (target_w, int(dh * target_w / dw)))
                frame_placeholder.image(display)

            if total_frames > 0:
                progress_bar.progress(min(frame_num / total_frames, 1.0))

        cap.release()
        tfile.close()
        try:
            os.unlink(tfile.name)
        except PermissionError:
            pass

        progress_bar.empty()
        status_text.empty()

        # ── Post-processing ───────────────────────────────────────────────────
        known_embs        = {n: e["avg_emb"] for n, e in st.session_state.attendance.items()}
        confirmed_present = set(st.session_state.attendance.keys())
        st.session_state.unknown_visitors = remove_false_unknowns(
            st.session_state.unknown_visitors, known_embs, confirmed_present
        )

        present_dict = {n: e["time"] for n, e in st.session_state.attendance.items()}
        absent_list  = [p for p in known_people if p not in present_dict]
        session_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        save_attendance_excel(present_dict, absent_list,
                              st.session_state.unknown_visitors, session_date)
        st.success("💾 Attendance saved to attendance.xlsx!")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# RESULTS PANEL
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("✅ Present")
    if st.session_state.attendance:
        for name, entry in sorted(st.session_state.attendance.items()):
            ts = entry["time"] if isinstance(entry, dict) else entry
            st.success(f"✅ **{name}**\n\n🕐 {ts}")
    else:
        st.info("Run the video to detect")

with col2:
    st.subheader("❌ Absent")
    absent_list = [p for p in known_people if p not in st.session_state.attendance]
    if st.session_state.attendance:
        if absent_list:
            session_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for name in sorted(absent_list):
                st.error(f"❌ **{name}**\n\n🕐 {session_time}")
        else:
            st.info("🎉 Everyone is present!")
    else:
        st.info("Run the video to detect")

with col3:
    st.subheader("⚠️ Unknown Visitors")
    if st.session_state.unknown_visitors:
        for i, uv in enumerate(st.session_state.unknown_visitors, 1):
            st.warning(f"⚠️ **Unknown Person {i}**\n\n🕐 {uv['time']}")
    else:
        st.info("No unknown faces detected")
