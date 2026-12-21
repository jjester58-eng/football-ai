"""Local-only Football Vision Lab API. Bind to 127.0.0.1; keep footage and training on this PC."""
from __future__ import annotations
import asyncio, logging, os, shutil, subprocess, sys, uuid, zipfile
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from io import BytesIO
from typing import Any
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT=Path(__file__).resolve().parents[1]
VISION=ROOT/"football_vision"
WORKSPACE=VISION/"workspace"
VIDEOS=WORKSPACE/"videos"
REVIEW=WORKSPACE/"review_frames"
LOGS=WORKSPACE/"logs"
DATASET=VISION/"datasets"/"football_v1"
for folder in (VIDEOS,REVIEW,LOGS,DATASET/"images"/"train",DATASET/"images"/"val",DATASET/"labels"/"train",DATASET/"labels"/"val"):
    folder.mkdir(parents=True,exist_ok=True)
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
log=logging.getLogger("football-vision-lab")
jobs:dict[str,dict[str,Any]]={}
training_lock=Lock()
training_process:subprocess.Popen|None=None
training_job:dict[str,Any]|None=None
app=FastAPI(title="Football Vision Lab",version="0.1.0")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["GET","POST","OPTIONS"],allow_headers=["*"])
ALLOWED_VIDEO={".mp4",".mov",".avi",".mkv"}
IMAGE_SUFFIXES={".jpg",".jpeg",".png",".bmp",".webp"}

def safe_video(video_id:str)->Path:
    record=jobs.get(video_id)
    if not record:
        # Recover a local session after the companion is restarted.
        matches=list(VIDEOS.glob(video_id+".*"))
        if matches and matches[0].suffix.lower() in ALLOWED_VIDEO:
            recovered=matches[0].resolve()
            jobs[video_id]={"path":str(recovered),"filename":recovered.name,"size_bytes":recovered.stat().st_size,"camera_view":"unknown","uploaded_at":""}
            record=jobs[video_id]
    if not record: raise HTTPException(404,"Video session not found. Upload the clip again.")
    path=Path(record["path"]).resolve()
    if path.parent!=VIDEOS.resolve() or not path.is_file(): raise HTTPException(404,"Video file is no longer available.")
    return path

class BoxAnnotation(BaseModel):
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

class AnnotationPayload(BaseModel):
    boxes: list[BoxAnnotation]

def dataset_counts()->dict[str,Any]:
    counts={}
    for split in ("train","val"):
        images_dir=DATASET/"images"/split
        labels_dir=DATASET/"labels"/split
        images=[p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        labels=[p for p in labels_dir.glob("*.txt") if p.is_file()]
        image_stems={p.stem for p in images}; label_stems={p.stem for p in labels}
        counts[split]={"images":len(images),"labels":len(labels),"missing_labels":len(image_stems-label_stems),"orphan_labels":len(label_stems-image_stems)}
    counts["ready"]=counts["train"]["images"]>0 and counts["val"]["images"]>0 and counts["train"]["missing_labels"]==0 and counts["val"]["missing_labels"]==0 and counts["train"]["orphan_labels"]==0 and counts["val"]["orphan_labels"]==0
    return counts

@app.get("/api/health")
async def health():
    return {"status":"online","service":"Football Vision Lab","workspace":str(WORKSPACE),"dataset":str(DATASET),"python":sys.version.split()[0]}

@app.post("/api/videos")
async def upload_video(file:UploadFile=File(...),camera_view:str=Form("overhead_drone")):
    ext=Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO: raise HTTPException(400,"Use an MP4, MOV, AVI, or MKV video.")
    video_id=uuid.uuid4().hex; target=VIDEOS/f"{video_id}{ext}"; size=0
    try:
        with target.open("wb") as out:
            while chunk:=await file.read(1024*1024):
                size+=len(chunk); out.write(chunk)
    except Exception:
        target.unlink(missing_ok=True); raise
    finally: await file.close()
    if size==0:
        target.unlink(missing_ok=True); raise HTTPException(400,"The uploaded video was empty.")
    jobs[video_id]={"path":str(target),"filename":Path(file.filename or target.name).name,"size_bytes":size,"camera_view":camera_view,"uploaded_at":datetime.now(timezone.utc).isoformat()}
    return {"video_id":video_id,"filename":jobs[video_id]["filename"],"size_bytes":size,"camera_view":camera_view,"message":"Video saved on this PC. It has not been analyzed or uploaded to a cloud server."}

@app.post("/api/extract/{video_id}")
async def extract(video_id:str,every_seconds:float=Form(1.0),max_frames:int=Form(300)):
    from football_vision.scripts.extract_frames import extract_frames
    video=safe_video(video_id)
    if every_seconds<0.1 or every_seconds>30: raise HTTPException(400,"Frame interval must be between 0.1 and 30 seconds.")
    if max_frames<1 or max_frames>5000: raise HTTPException(400,"Maximum frames must be between 1 and 5,000.")
    output=REVIEW/video_id
    try: count=await asyncio.to_thread(extract_frames,video,output,every_seconds,max_frames)
    except Exception as exc:
        log.exception("Frame extraction failed"); raise HTTPException(500,str(exc)) from exc
    frames=sorted(p.name for p in output.glob("*.jpg"))
    return {"video_id":video_id,"frame_count":count,"frames":frames[:60],"has_more":len(frames)>60,"message":"Review these frames before annotation."}

@app.get("/api/frames/{video_id}")
async def list_frames(video_id:str):
    safe_video(video_id); folder=REVIEW/video_id
    frames=sorted(p.name for p in folder.glob("*.jpg")) if folder.exists() else []
    return {"video_id":video_id,"count":len(frames),"frames":[{"name":n,"url":f"/api/frame/{video_id}/{n}"} for n in frames]}

@app.get("/api/frame/{video_id}/{filename}")
async def get_frame(video_id:str,filename:str):
    safe_video(video_id); folder=(REVIEW/video_id).resolve(); path=(folder/filename).resolve()
    if path.parent!=folder or path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file(): raise HTTPException(404,"Frame not found.")
    return FileResponse(path,media_type="image/jpeg")


@app.get("/api/annotations/{video_id}/{filename}")
async def get_annotations(video_id:str,filename:str):
    safe_video(video_id)
    folder=(REVIEW/video_id/"labels").resolve()
    path=(folder/(Path(filename).stem+".txt")).resolve()
    if path.parent!=folder:
        raise HTTPException(400,"Invalid frame name.")
    if not path.is_file():
        return {"boxes":[]}
    boxes=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        parts=line.split()
        if len(parts)==5:
            boxes.append({"class_id":int(parts[0]),"x_center":float(parts[1]),"y_center":float(parts[2]),"width":float(parts[3]),"height":float(parts[4])})
    return {"boxes":boxes}

@app.post("/api/annotations/{video_id}/{filename}")
async def save_annotations(video_id:str,filename:str,payload:AnnotationPayload):
    safe_video(video_id)
    frame_folder=(REVIEW/video_id).resolve()
    frame=(frame_folder/filename).resolve()
    if frame.parent!=frame_folder or frame.suffix.lower() not in IMAGE_SUFFIXES or not frame.is_file():
        raise HTTPException(404,"Review frame not found.")
    for box in payload.boxes:
        if box.class_id not in (0,1,2):
            raise HTTPException(400,"Class must be 0 (player), 1 (official), or 2 (football).")
        values=(box.x_center,box.y_center,box.width,box.height)
        if not all(0<=v<=1 for v in values) or box.width<=0 or box.height<=0 or box.x_center-box.width/2<0 or box.x_center+box.width/2>1 or box.y_center-box.height/2<0 or box.y_center+box.height/2>1:
            raise HTTPException(400,"Bounding boxes must be normalized to the image and stay within its edges.")
    label_folder=frame_folder/"labels"
    label_folder.mkdir(exist_ok=True)
    target=label_folder/(frame.stem+".txt")
    lines=[f"{b.class_id} {b.x_center:.6f} {b.y_center:.6f} {b.width:.6f} {b.height:.6f}" for b in payload.boxes]
    target.write_text("\n".join(lines)+("\n" if lines else ""),encoding="utf-8")
    return {"saved":True,"boxes":len(payload.boxes),"filename":target.name}

@app.get("/api/export-frames/{video_id}")
async def export_frames(video_id:str):
    safe_video(video_id); folder=REVIEW/video_id
    frames=sorted(folder.glob("*.jpg")) if folder.exists() else []
    if not frames: raise HTTPException(404,"Extract frames first.")
    buffer=BytesIO()
    with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as archive:
        for frame in frames:
            archive.write(frame,arcname=f"images/{frame.name}")
            label=folder/"labels"/(frame.stem+".txt")
            if label.is_file(): archive.write(label,arcname=f"labels/{label.name}")
        archive.writestr("classes.txt","0 player\n1 official\n2 football\n")
        archive.writestr("ANNOTATION_README.txt","This ZIP contains images and YOLO-format labels for frames annotated in the Lab. Frames without a saved label file are not yet annotated. Review every frame, then split by complete practice/game session into train and val; do not mix adjacent frames from one clip across both splits.\n")
    buffer.seek(0)
    return StreamingResponse(buffer,media_type="application/zip",headers={"Content-Disposition":f'attachment; filename="football-review-{video_id[:8]}.zip"'})

@app.post("/api/dataset/add/{video_id}")
async def add_video_to_dataset(video_id:str,split:str=Form(...)):
    """Copy only frames with saved annotations from one complete video session into one split."""
    safe_video(video_id)
    if split not in ("train","val"):
        raise HTTPException(400,"Split must be train or val.")
    source=REVIEW/video_id
    label_dir=source/"labels"
    if not label_dir.is_dir():
        raise HTTPException(400,"No saved annotations found. Label and save frames first.")
    labels=sorted(label_dir.glob("*.txt"))
    if not labels:
        raise HTTPException(400,"No saved annotations found. Label and save frames first.")
    # A video session must never be divided across train and validation.
    prefix=video_id+"_"
    other="val" if split=="train" else "train"
    for existing in (DATASET/"images"/other).glob(prefix+"*"):
        if existing.is_file():
            raise HTTPException(409,f"This video session is already assigned to {other}. Keep every frame from a session in one split.")
    image_dir=DATASET/"images"/split
    target_labels=DATASET/"labels"/split
    image_dir.mkdir(parents=True,exist_ok=True); target_labels.mkdir(parents=True,exist_ok=True)
    copied=0
    for label in labels:
        image=next((source/(label.stem+ext) for ext in IMAGE_SUFFIXES if (source/(label.stem+ext)).is_file()),None)
        if image is None:
            continue
        target_image=image_dir/(prefix+image.name)
        target_label=target_labels/(prefix+label.name)
        if target_image.exists() or target_label.exists():
            continue
        shutil.copy2(image,target_image)
        shutil.copy2(label,target_label)
        copied+=1
    if copied==0:
        raise HTTPException(400,"No new annotated frames were found to add.")
    return {"added":copied,"split":split,"counts":dataset_counts(),"message":f"Added {copied} annotated frames from this complete session to {split}."}

@app.get("/api/dataset")
async def dataset_status():
    return {"dataset_path":str(DATASET),"counts":dataset_counts(),"classes":["player","official","football"]}

@app.post("/api/train")
async def start_training(model:str=Form("yolov8s.pt"),epochs:int=Form(50),imgsz:int=Form(800),batch:int=Form(-1),device:str=Form("cpu")):
    global training_process,training_job
    if not 1<=epochs<=500 or imgsz not in (640,800,960,1024,1280,1536): raise HTTPException(400,"Use 1–500 epochs and a supported image size.")
    if batch not in (-1,1,2,4,8,16): raise HTTPException(400,"Batch must be -1, 1, 2, 4, 8, or 16.")
    if not model.strip() or len(model)>180: raise HTTPException(400,"Enter a valid model checkpoint name or local path.")
    counts=dataset_counts()
    if not counts["ready"]: raise HTTPException(400,{"message":"Both train and validation images need matching YOLO label files.","counts":counts})
    with training_lock:
        if training_process is not None and training_process.poll() is None: raise HTTPException(409,"Training is already running.")
        job_id=uuid.uuid4().hex; log_path=LOGS/f"training-{job_id}.log"
        command=[sys.executable,str(VISION/"scripts"/"train.py"),"--data",str(VISION/"dataset.yaml"),"--model",model.strip(),"--epochs",str(epochs),"--imgsz",str(imgsz),"--batch",str(batch),"--device",device.strip(),"--project",str(WORKSPACE/"runs"),"--name","football_v1"]
        log_file=log_path.open("w",encoding="utf-8")
        try:
            training_process=subprocess.Popen(command,cwd=str(ROOT),stdout=log_file,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=="nt" else 0)
        finally: log_file.close()
        training_job={"job_id":job_id,"log_path":str(log_path),"started_at":datetime.now(timezone.utc).isoformat()}
    return {"job_id":job_id,"status":"running","message":"Training started on this PC."}

@app.get("/api/train/status")
async def training_status():
    if not training_job or not training_process: return {"status":"idle","log":""}
    code=training_process.poll(); status="running" if code is None else ("complete" if code==0 else "error")
    path=Path(training_job["log_path"]); content=path.read_text(encoding="utf-8",errors="replace") if path.exists() else ""
    return {"job_id":training_job["job_id"],"status":status,"return_code":code,"log":content[-14000:],"started_at":training_job["started_at"]}

app.mount("/",StaticFiles(directory=ROOT/"frontend",html=True),name="frontend")
