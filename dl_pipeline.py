import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import tensorflow as _tf
import json, shutil, zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

BASE=Path(__file__).resolve().parent
MODEL_DIR=BASE/"models"; RESULT_DIR=BASE/"static"/"results"; STATE=BASE/"instance"/"state.json"
IMAGE_EXT={".jpg",".jpeg",".png",".bmp",".webp"}; IMG_SIZE=96
VIDEO_EXT={".mp4",".avi",".mov",".mkv",".webm",".wmv",".m4v"}
FEATURES=["RGB Channels","Grayscale","Contrast Enhancement","Edge Enhancement","Sharpening","Horizontal Flip","Rotation","Zoom","Brightness Shift","Normalization"]

def tf():
    return _tf

def clean_results():
    for folder in [MODEL_DIR,RESULT_DIR]:
        folder.mkdir(parents=True,exist_ok=True)
        for p in folder.iterdir():
            if p.name != ".gitkeep":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    if STATE.exists():
        try: STATE.unlink()
        except Exception: pass

def extract_dataset(zip_path):
    out=BASE/"uploads"/"active_dataset"
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        for member in z.infolist():
            resolved=(out/member.filename).resolve()
            if out.resolve() not in resolved.parents and resolved != out.resolve(): raise ValueError("Unsafe ZIP path")
            z.extract(member,out)
    dirs=[p for p in out.rglob("*") if p.is_dir() and any(f.suffix.lower() in IMAGE_EXT for f in p.iterdir() if f.is_file())]
    if len(dirs)<2: raise ValueError("ZIP needs at least two class folders containing images.")
    return out

def scan(root):
    pairs=[]
    for folder in sorted(Path(root).rglob("*")):
        if folder.is_dir():
            for p in folder.iterdir():
                if p.is_file() and p.suffix.lower() in IMAGE_EXT: pairs.append((str(p),folder.name))
    classes=sorted({y for _,y in pairs})
    if len(classes)<2: raise ValueError("Dataset must contain at least two class folders.")
    return pairs,classes

def process_image(path_or_array, selected):
    if isinstance(path_or_array, (str, Path)):
        im = Image.open(path_or_array).convert("RGB")
    elif isinstance(path_or_array, np.ndarray):
        im = Image.fromarray(path_or_array).convert("RGB")
    elif isinstance(path_or_array, Image.Image):
        im = path_or_array.convert("RGB")
    else:
        im = Image.fromarray(np.asarray(path_or_array)).convert("RGB")
    im = im.resize((IMG_SIZE, IMG_SIZE))
    if "Grayscale" in selected: im=ImageOps.grayscale(im).convert("RGB")
    if "Contrast Enhancement" in selected: im=ImageEnhance.Contrast(im).enhance(1.25)
    if "Edge Enhancement" in selected: im=im.filter(ImageFilter.EDGE_ENHANCE)
    if "Sharpening" in selected: im=im.filter(ImageFilter.SHARPEN)
    arr=np.asarray(im,dtype="float32")
    if "Normalization" in selected: arr/=255.0
    return arr

def build_models(n_classes,selected):
    T=tf(); L=T.keras.layers
    aug=[]
    if "Horizontal Flip" in selected: aug.append(L.RandomFlip("horizontal"))
    if "Rotation" in selected: aug.append(L.RandomRotation(.08))
    if "Zoom" in selected: aug.append(L.RandomZoom(.12))
    if "Brightness Shift" in selected: aug.append(L.RandomBrightness(.12,value_range=(0,1)))
    def base(): return T.keras.Sequential(aug,name="augmentation") if aug else L.Identity()
    def compile_model(m):
        m.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"]); return m
    simple=T.keras.Sequential([L.Input((IMG_SIZE,IMG_SIZE,3)),base(),L.Conv2D(16,3,activation="relu"),L.MaxPool2D(),L.Conv2D(32,3,activation="relu"),L.MaxPool2D(),L.GlobalAveragePooling2D(),L.Dense(48,activation="relu"),L.Dense(n_classes,activation="softmax")])
    deep=T.keras.Sequential([L.Input((IMG_SIZE,IMG_SIZE,3)),base(),L.Conv2D(16,3,padding="same",activation="relu"),L.BatchNormalization(),L.MaxPool2D(),L.Conv2D(32,3,padding="same",activation="relu"),L.BatchNormalization(),L.MaxPool2D(),L.Conv2D(64,3,padding="same",activation="relu"),L.GlobalAveragePooling2D(),L.Dropout(.25),L.Dense(n_classes,activation="softmax")])
    sep=T.keras.Sequential([L.Input((IMG_SIZE,IMG_SIZE,3)),base(),L.SeparableConv2D(24,3,activation="relu"),L.MaxPool2D(),L.SeparableConv2D(48,3,activation="relu"),L.MaxPool2D(),L.SeparableConv2D(72,3,activation="relu"),L.GlobalAveragePooling2D(),L.Dense(n_classes,activation="softmax")])
    inp=L.Input((IMG_SIZE,IMG_SIZE,3)); x=base()(inp); x=L.Conv2D(24,3,padding="same",activation="relu")(x); skip=x; x=L.Conv2D(24,3,padding="same",activation="relu")(x); x=L.Conv2D(24,3,padding="same")(x); x=L.Add()([x,skip]); x=L.Activation("relu")(x); x=L.MaxPool2D()(x); x=L.Conv2D(48,3,activation="relu")(x); x=L.GlobalAveragePooling2D()(x); out=L.Dense(n_classes,activation="softmax")(x); residual=T.keras.Model(inp,out)
    return {"Simple CNN":compile_model(simple),"Deep CNN":compile_model(deep),"Separable CNN":compile_model(sep),"Residual CNN":compile_model(residual)}

def train_all(root,selected,epochs=6):
    clean_results(); pairs,classes=scan(root); selected=selected or FEATURES
    paths=np.array([p for p,_ in pairs]); labels=np.array([classes.index(y) for _,y in pairs])
    train_p,test_p,train_y,test_y=train_test_split(paths,labels,test_size=.2,random_state=42,stratify=labels)
    Xtr=np.stack([process_image(p,selected) for p in train_p]); Xte=np.stack([process_image(p,selected) for p in test_p])
    models=build_models(len(classes),selected); metrics=[]
    T=tf(); callbacks=[T.keras.callbacks.EarlyStopping(patience=2,restore_best_weights=True)]
    for name,model in models.items():
        hist=model.fit(Xtr,train_y,validation_split=.15,epochs=epochs,batch_size=32,callbacks=callbacks,verbose=0)
        prob=model.predict(Xte,verbose=0); pred=np.argmax(prob,axis=1)
        row={"model":name,"accuracy":accuracy_score(test_y,pred),"precision":precision_score(test_y,pred,average="weighted",zero_division=0),"recall":recall_score(test_y,pred,average="weighted",zero_division=0),"f1":f1_score(test_y,pred,average="weighted",zero_division=0)}; metrics.append(row)
        safe=name.lower().replace(" ","_"); model.save(MODEL_DIR/f"{safe}.keras")
        cm=confusion_matrix(test_y,pred); plt.figure(figsize=(7,6)); sns.heatmap(cm,annot=True,fmt="d",cmap="Reds",xticklabels=classes,yticklabels=classes); plt.title(f"{name} - Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout(); plt.savefig(RESULT_DIR/f"cm_{safe}.png",dpi=150); plt.close()
        plt.figure(figsize=(8,4)); plt.plot(hist.history["accuracy"],label="Training"); plt.plot(hist.history["val_accuracy"],label="Validation"); plt.title(f"{name} Accuracy"); plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.tight_layout(); plt.savefig(RESULT_DIR/f"history_{safe}.png",dpi=150); plt.close()
    metrics.sort(key=lambda x:x["accuracy"],reverse=True)
    x=np.arange(4); width=.2; plt.figure(figsize=(10,5))
    for i,k in enumerate(["accuracy","precision","recall","f1"]): plt.bar(x+i*width,[m[k] for m in metrics],width,label=k.title())
    plt.xticks(x+1.5*width,[m["model"] for m in metrics]); plt.ylim(0,1.05); plt.legend(); plt.title("CNN Algorithm Comparison"); plt.tight_layout(); plt.savefig(RESULT_DIR/"comparison.png",dpi=160); plt.close()
    state={"dataset_root":str(root),"original_images":len(pairs),"processed_images":len(Xtr)+len(Xte),"train_images":len(Xtr),"test_images":len(Xte),"total_features":len(FEATURES),"selected_features":selected,"classes":classes,"metrics":metrics,"best_model":metrics[0]["model"],"best_accuracy":metrics[0]["accuracy"]}
    STATE.parent.mkdir(exist_ok=True); STATE.write_text(json.dumps(state,indent=2)); return state

def load_state():
    if not STATE.exists(): return None
    try:
        s = json.loads(STATE.read_text())
        if s and s.get("best_model"):
            safe = s["best_model"].lower().replace(" ", "_")
            if not (MODEL_DIR / f"{safe}.keras").exists():
                return None
        return s
    except Exception:
        return None

def predict(path):
    s=load_state()
    if not s or not s.get("best_model"): raise ValueError("Admin must train models first.")
    safe=s["best_model"].lower().replace(" ","_"); model_path=MODEL_DIR/f"{safe}.keras"
    if not model_path.exists():
        raise ValueError(f"Model file '{model_path.name}' not found. Please train models from Admin -> Dataset & Training first.")
    T=tf(); model=T.keras.models.load_model(model_path)
    arr=process_image(path,s["selected_features"]); prob=model.predict(arr[None,...],verbose=0)[0]; idx=int(np.argmax(prob))
    label=s["classes"][idx]; confidence=float(prob[idx]*100)
    message="No weapon detected. Continue normal monitoring." if label=="No_Weapon" else f"WARNING: Possible {label} detected. Notify authorized security personnel."
    return label,confidence,s["best_model"],message

def draw_hud_overlay(frame_bgr, label, conf, is_weapon, current_sec, frame_idx, total_frames, model_name):
    import cv2
    h, w = frame_bgr.shape[:2]
    border_color = (0, 0, 230) if is_weapon else (0, 180, 0)
    cv2.rectangle(frame_bgr, (0, 0), (w - 1, h - 1), border_color, 4)

    banner_h = max(38, int(h * 0.12))
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (10, 14, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame_bgr, 0.25, 0, frame_bgr)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.38, min(0.75, w / 600.0))
    thick = 1 if scale < 0.6 else 2

    if is_weapon:
        status_text = f"ALERT: {label.upper()} DETECTED ({conf:.1f}%)"
        text_color = (0, 50, 255)
    else:
        status_text = f"SECURE: NO WEAPON ({conf:.1f}%)"
        text_color = (80, 240, 80)

    cv2.putText(frame_bgr, status_text, (10, int(banner_h * 0.65)), font, scale, text_color, thick, cv2.LINE_AA)

    bottom_h = max(24, int(h * 0.08))
    overlay_bot = frame_bgr.copy()
    cv2.rectangle(overlay_bot, (0, h - bottom_h), (w, h), (10, 14, 20), -1)
    cv2.addWeighted(overlay_bot, 0.75, frame_bgr, 0.25, 0, frame_bgr)

    bot_scale = max(0.32, scale * 0.75)
    time_text = f"{current_sec:04.1f}s | Frame {frame_idx}/{total_frames}"
    cv2.putText(frame_bgr, time_text, (10, h - 7), font, bot_scale, (200, 200, 200), 1, cv2.LINE_AA)

    wm_text = f"AI: {model_name}"
    wm_size = cv2.getTextSize(wm_text, font, bot_scale, 1)[0]
    cv2.putText(frame_bgr, wm_text, (w - wm_size[0] - 10, h - 7), font, bot_scale, (160, 160, 255), 1, cv2.LINE_AA)
    return frame_bgr

def predict_video(video_path, output_video_path, thumbnail_path, max_frames=300):
    s = load_state()
    if not s or not s.get("best_model"):
        raise ValueError("Admin must train models first.")
    safe = s["best_model"].lower().replace(" ", "_")
    model_path = MODEL_DIR / f"{safe}.keras"
    if not model_path.exists():
        raise ValueError(f"Model file '{model_path.name}' not found. Please train models from Admin -> Dataset & Training first.")

    import cv2
    try:
        import imageio
    except ImportError:
        imageio = None

    T = tf()
    model = T.keras.models.load_model(model_path)
    classes = s["classes"]
    selected = s.get("selected_features", FEATURES)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open uploaded video file.")

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        width, height = 640, 480

    out_w = width if width % 2 == 0 else width - 1
    out_h = height if height % 2 == 0 else height - 1

    step = 1
    if total_video_frames > max_frames:
        step = max(1, total_video_frames // max_frames)

    frames_bgr = []
    sampled_indices = []
    current_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if current_idx % step == 0:
            if out_w != frame.shape[1] or out_h != frame.shape[0]:
                frame = cv2.resize(frame, (out_w, out_h))
            frames_bgr.append(frame)
            sampled_indices.append(current_idx)
            if len(frames_bgr) >= max_frames:
                break
        current_idx += 1
    cap.release()

    if not frames_bgr:
        raise ValueError("The video contains no readable frames.")

    batch_arr = np.stack([
        process_image(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), selected)
        for f in frames_bgr
    ])
    probabilities = model.predict(batch_arr, batch_size=32, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    frame_results = []
    weapon_count = 0
    peak_weapon_conf = 0.0
    peak_weapon_label = None
    peak_weapon_frame_bgr = None
    peak_weapon_time = 0.0

    timeline = []
    weapon_freq = {}

    for i, (pred_idx, prob_row) in enumerate(zip(predictions, probabilities)):
        label = classes[pred_idx]
        conf = float(prob_row[pred_idx] * 100)
        orig_frame_no = sampled_indices[i]
        time_sec = orig_frame_no / fps
        is_weapon = (label != "No_Weapon")

        if is_weapon:
            weapon_count += 1
            weapon_freq[label] = weapon_freq.get(label, 0) + 1
            if conf > peak_weapon_conf:
                peak_weapon_conf = conf
                peak_weapon_label = label
                peak_weapon_frame_bgr = frames_bgr[i].copy()
                peak_weapon_time = time_sec

            timeline.append({
                "time": f"{int(time_sec // 60):02d}:{time_sec % 60:04.1f}",
                "seconds": round(time_sec, 1),
                "frame": orig_frame_no,
                "label": label,
                "confidence": round(conf, 1)
            })

        frame_results.append({
            "label": label,
            "confidence": conf,
            "is_weapon": is_weapon,
            "time_sec": time_sec,
            "frame_idx": i + 1
        })

    out_fps = max(1.0, min(60.0, fps / step))

    annotated_rgb_list = []
    for i, f_bgr in enumerate(frames_bgr):
        res = frame_results[i]
        annotated_bgr = draw_hud_overlay(
            f_bgr.copy(),
            label=res["label"],
            conf=res["confidence"],
            is_weapon=res["is_weapon"],
            current_sec=res["time_sec"],
            frame_idx=i + 1,
            total_frames=len(frames_bgr),
            model_name=s["best_model"]
        )
        annotated_rgb_list.append(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB))

    wrote_video = False
    if imageio is not None:
        try:
            writer = imageio.get_writer(
                str(output_video_path),
                fps=out_fps,
                codec="libx264",
                macro_block_size=1
            )
            for f_rgb in annotated_rgb_list:
                writer.append_data(f_rgb)
            writer.close()
            wrote_video = True
        except Exception:
            wrote_video = False

    if not wrote_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_video_path), fourcc, out_fps, (out_w, out_h))
        for f_rgb in annotated_rgb_list:
            out.write(cv2.cvtColor(f_rgb, cv2.COLOR_RGB2BGR))
        out.release()

    thumb_bgr = peak_weapon_frame_bgr if peak_weapon_frame_bgr is not None else frames_bgr[0]
    thumb_ann = draw_hud_overlay(
        thumb_bgr.copy(),
        label=peak_weapon_label if peak_weapon_label else frame_results[0]["label"],
        conf=peak_weapon_conf if peak_weapon_label else frame_results[0]["confidence"],
        is_weapon=bool(peak_weapon_label),
        current_sec=peak_weapon_time if peak_weapon_label else 0.0,
        frame_idx=1,
        total_frames=len(frames_bgr),
        model_name=s["best_model"]
    )
    cv2.imwrite(str(thumbnail_path), thumb_ann)

    total_analyzed = len(frames_bgr)
    weapon_percentage = (weapon_count / total_analyzed) * 100 if total_analyzed > 0 else 0.0

    if weapon_count > 0:
        primary_class = max(weapon_freq, key=weapon_freq.get) if weapon_freq else peak_weapon_label
        confidence = peak_weapon_conf
        message = (
            f"CRITICAL ALERT: Possible {primary_class} detected in {weapon_count} of {total_analyzed} "
            f"frames ({weapon_percentage:.1f}%). Peak confidence: {peak_weapon_conf:.1f}% at {peak_weapon_time:.1f}s. "
            f"Notify authorized security personnel immediately."
        )
        is_danger = True
    else:
        primary_class = "No_Weapon"
        confidence = float(np.mean([r["confidence"] for r in frame_results]))
        message = (
            f"Video scan complete: No weapon detected across all {total_analyzed} analyzed frames "
            f"(Avg confidence: {confidence:.1f}%). Security status normal."
        )
        is_danger = False

    return {
        "label": primary_class,
        "confidence": confidence,
        "model": s["best_model"],
        "message": message,
        "is_danger": is_danger,
        "total_frames": total_analyzed,
        "duration_sec": round(total_video_frames / fps, 1),
        "weapon_frames": weapon_count,
        "safe_frames": total_analyzed - weapon_count,
        "weapon_percentage": round(weapon_percentage, 1),
        "peak_time": round(peak_weapon_time, 1),
        "timeline": timeline[:25]
    }


