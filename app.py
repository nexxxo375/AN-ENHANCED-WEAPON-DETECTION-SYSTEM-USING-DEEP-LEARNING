import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import tensorflow as tf
import json, shutil
from functools import wraps
from pathlib import Path
import pymysql
from flask import Flask, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename
from config import Config
from dl_pipeline import FEATURES, VIDEO_EXT, extract_dataset, load_state, predict, predict_video, scan, train_all

app=Flask(__name__); app.config.from_object(Config)
BASE=Path(__file__).resolve().parent; UPLOADS=BASE/"uploads"; PREDICTIONS=BASE/"static"/"predictions"
UPLOADS.mkdir(exist_ok=True); PREDICTIONS.mkdir(parents=True,exist_ok=True)

def db():
    try:
        return pymysql.connect(host=app.config["MYSQL_HOST"],port=app.config["MYSQL_PORT"],user=app.config["MYSQL_USER"],password=app.config["MYSQL_PASSWORD"],database=app.config["MYSQL_DB"],cursorclass=pymysql.cursors.DictCursor,autocommit=True)
    except pymysql.err.OperationalError as e:
        if len(e.args) > 0 and e.args[0] == 1045:
            alt_pw = "root" if app.config["MYSQL_PASSWORD"] == "" else ""
            try:
                conn = pymysql.connect(host=app.config["MYSQL_HOST"],port=app.config["MYSQL_PORT"],user=app.config["MYSQL_USER"],password=alt_pw,database=app.config["MYSQL_DB"],cursorclass=pymysql.cursors.DictCursor,autocommit=True)
                app.config["MYSQL_PASSWORD"] = alt_pw
                return conn
            except Exception:
                raise e
        raise e
def query(sql,args=(),one=False):
    conn=db()
    try:
        with conn.cursor() as cur:
            cur.execute(sql,args); data=cur.fetchall() if cur.description else None
            return (data[0] if data else None) if one else data
    finally: conn.close()
def ensure_db_schema():
    try:
        cols = [c["Field"] for c in (query("SHOW COLUMNS FROM predictions") or [])]
        if "media_type" not in cols:
            query("ALTER TABLE predictions ADD COLUMN media_type VARCHAR(20) DEFAULT 'image'")
        if "video_path" not in cols:
            query("ALTER TABLE predictions ADD COLUMN video_path VARCHAR(255) NULL")
    except Exception:
        pass
def user_required(fn):
    @wraps(fn)
    def inside(*a,**k): return fn(*a,**k) if session.get("user_id") else redirect(url_for("login"))
    return inside
def admin_required(fn):
    @wraps(fn)
    def inside(*a,**k): return fn(*a,**k) if session.get("admin") else redirect(url_for("admin_login"))
    return inside

@app.route("/")
def home(): return render_template("home.html")
@app.route("/register",methods=["GET","POST"])
def register():
    if request.method=="POST":
        f=request.form
        try:
            query("INSERT INTO users(full_name,username,email,password_hash,mobile,gender,date_of_birth,address,city,state,pincode) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",(f["full_name"],f["username"],f["email"],generate_password_hash(f["password"]),f["mobile"],f["gender"],f["date_of_birth"],f["address"],f["city"],f["state"],f["pincode"])); flash("Registration completed. Please login.","success"); return redirect(url_for("login"))
        except pymysql.err.IntegrityError: flash("Username or email already exists.","danger")
    return render_template("register.html")
@app.route("/login",methods=["GET","POST"])
def login():
    if request.method=="POST":
        u=query("SELECT * FROM users WHERE username=%s",(request.form["username"],),one=True)
        if u and check_password_hash(u["password_hash"],request.form["password"]): session.clear(); session.update(user_id=u["id"],username=u["username"]); return redirect(url_for("user_dashboard"))
        flash("Invalid login details.","danger")
    return render_template("login.html",admin=False)
@app.route("/admin/login",methods=["GET","POST"])
def admin_login():
    if request.method=="POST":
        if request.form["username"].lower()=="admin" and request.form["password"]=="admin": session.clear(); session["admin"]=True; return redirect(url_for("admin_dashboard"))
        flash("Invalid admin login.","danger")
    return render_template("login.html",admin=True)
@app.route("/logout")
def logout(): session.clear(); return redirect(url_for("home"))
@app.route("/user")
@user_required
def user_dashboard(): return render_template("user_dashboard.html",state=load_state())
@app.route("/predict",methods=["GET","POST"])
@user_required
def prediction():
    result=None; image_url=None
    if request.method=="POST":
        f=request.files.get("image")
        if not f or Path(f.filename).suffix.lower() not in {".jpg",".jpeg",".png",".webp",".bmp"}: flash("Upload a valid image.","danger")
        else:
            name=f"u{session['user_id']}_{secure_filename(f.filename)}"; path=PREDICTIONS/name; f.save(path)
            try:
                label,confidence,model,message=predict(path)
                ensure_db_schema()
                try:
                    query("INSERT INTO predictions(user_id,image_path,model_name,predicted_class,confidence,safety_message,media_type) VALUES(%s,%s,%s,%s,%s,%s,%s)",(session["user_id"],name,model,label,confidence,message,"image"))
                except Exception:
                    query("INSERT INTO predictions(user_id,image_path,model_name,predicted_class,confidence,safety_message) VALUES(%s,%s,%s,%s,%s,%s)",(session["user_id"],name,model,label,confidence,message))
                result={"label":label,"confidence":confidence,"model":model,"message":message}; image_url=url_for("static",filename=f"predictions/{name}")
            except Exception as e: flash(str(e),"danger")
    return render_template("predict.html",state=load_state(),result=result,image_url=image_url)

@app.route("/predict-video",methods=["GET","POST"])
@user_required
def predict_video_route():
    result=None; video_url=None; thumbnail_url=None
    if request.method=="POST":
        f=request.files.get("video")
        ext=Path(f.filename).suffix.lower() if f and f.filename else ""
        if not f or ext not in VIDEO_EXT:
            flash(f"Upload a valid video clip ({', '.join(sorted(VIDEO_EXT))}).","danger")
        else:
            sec_name=secure_filename(f.filename); stem=Path(sec_name).stem
            in_name=f"u{session['user_id']}_raw_{sec_name}"; in_path=UPLOADS/in_name; f.save(in_path)
            out_video_name=f"u{session['user_id']}_annotated_{stem}.mp4"; out_video_path=PREDICTIONS/out_video_name
            out_thumb_name=f"u{session['user_id']}_thumb_{stem}.jpg"; out_thumb_path=PREDICTIONS/out_thumb_name
            try:
                res=predict_video(in_path,out_video_path,out_thumb_path)
                result=res
                video_url=url_for("static",filename=f"predictions/{out_video_name}")
                thumbnail_url=url_for("static",filename=f"predictions/{out_thumb_name}")
                ensure_db_schema()
                try:
                    query("INSERT INTO predictions(user_id,image_path,model_name,predicted_class,confidence,safety_message,media_type,video_path) VALUES(%s,%s,%s,%s,%s,%s,%s,%s)",(session["user_id"],out_thumb_name,res["model"],res["label"],res["confidence"],res["message"],"video",out_video_name))
                except Exception:
                    query("INSERT INTO predictions(user_id,image_path,model_name,predicted_class,confidence,safety_message) VALUES(%s,%s,%s,%s,%s,%s)",(session["user_id"],out_thumb_name,res["model"],res["label"],res["confidence"],res["message"]))
                if res["is_danger"]:
                    flash(f"WARNING: Threat detected in video clip! Identified {res['label']} with {res['confidence']:.1f}% peak confidence.","danger")
                else:
                    flash("Video scan completed: No weapon detected across the clip.","success")
            except Exception as e: flash(str(e),"danger")
    return render_template("predict_video.html",state=load_state(),result=result,video_url=video_url,thumbnail_url=thumbnail_url)
@app.route("/my-predictions")
@user_required
def my_predictions(): return render_template("history.html",title="My Predictions",rows=query("SELECT * FROM predictions WHERE user_id=%s ORDER BY id DESC",(session["user_id"],)))
@app.route("/admin")
@admin_required
def admin_dashboard(): return render_template("admin_dashboard.html",state=load_state(),users=query("SELECT COUNT(*) n FROM users",one=True)["n"],preds=query("SELECT COUNT(*) n FROM predictions",one=True)["n"])
@app.route("/admin/dataset",methods=["GET","POST"])
@admin_required
def dataset():
    info=None
    if request.method=="POST":
        f=request.files.get("dataset_zip")
        try:
            if f and f.filename.lower().endswith(".zip"):
                z=UPLOADS/secure_filename(f.filename); f.save(z); root=extract_dataset(z); session["dataset_name"]=f.filename
            elif request.form.get("sample"):
                root=BASE/"dataset"/"weapon_sample"; session["dataset_name"]="Built-in weapon sample"
            else: raise ValueError("Upload a ZIP or choose the sample dataset.")
            pairs,classes=scan(root); session["dataset_root"]=str(root); info={"count":len(pairs),"classes":classes,"class_counts":{c:sum(y==c for _,y in pairs) for c in classes}}
            flash(f"Dataset loaded successfully: {len(pairs)} images in {len(classes)} classes.","success")
        except Exception as e: flash(str(e),"danger")
    return render_template("dataset.html",info=info,features=FEATURES)
@app.route("/admin/train",methods=["POST"])
@admin_required
def train():
    root=session.get("dataset_root")
    if not root: flash("Load the dataset first.","warning"); return redirect(url_for("dataset"))
    selected=request.form.getlist("features")
    try:
        s=train_all(root,selected,int(request.form.get("epochs",6))); query("INSERT INTO training_runs(dataset_name,original_images,processed_images,train_images,test_images,total_features,selected_features,class_names,best_model,best_accuracy) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",(session.get("dataset_name","Dataset"),s["original_images"],s["processed_images"],s["train_images"],s["test_images"],s["total_features"],len(s["selected_features"]),json.dumps(s["classes"]),s["best_model"],s["best_accuracy"])); flash("Four CNN models trained. Previous result images were deleted first.","success"); return redirect(url_for("results"))
    except Exception as e: flash(str(e),"danger"); return redirect(url_for("dataset"))
@app.route("/admin/results")
@admin_required
def results(): return render_template("results.html",state=load_state())
@app.route("/admin/users")
@admin_required
def users(): return render_template("users.html",users=query("SELECT * FROM users ORDER BY id DESC"))
@app.route("/admin/predictions")
@admin_required
def all_predictions(): return render_template("history.html",title="All User Predictions",show_user=True,rows=query("SELECT p.*,u.username FROM predictions p JOIN users u ON u.id=p.user_id ORDER BY p.id DESC"))
if __name__=="__main__": app.run(debug=True,use_reloader=False)

