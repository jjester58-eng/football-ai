"""Local-only Football Vision Lab API. Bind to 127.0.0.1; keep footage and training on this PC."""
from __future__ import annotations
import asyncio, logging, os, subprocess, sys, uuid, zipfile
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from io import BytesIO
from typing import Any
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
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
    if not record: raise HTTPException(404,"Video session not found. Upload the clip again.")
    path=Path(record["path"]).resolve()
    if path.parent!=VIDEOS.resolve() or not path.is_file(): raise HTTPException(404,"Video file is no longer available.")
    return path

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

@app.get("/api/export-frames/{video_id}")
async def export_frames(video_id:str):
    safe_video(video_id); folder=REVIEW/video_id
    frames=sorted(folder.glob("*.jpg")) if folder.exists() else []
    if not frames: raise HTTPException(404,"Extract frames first.")
    buffer=BytesIO()
    with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as archive:
        for frame in frames: archive.write(frame,arcname=frame.name)
        archive.writestr("ANNOTATION_README.txt","Review frames only; NOT labeled training data. Annotate players as class 0, officials as class 1, and clearly visible footballs as class 2. Export YOLO labels and split by complete session into train and val.\n")
    buffer.seek(0)
    return StreamingResponse(buffer,media_type="application/zip",headers={"Content-Disposition":f'attachment; filename="football-review-{video_id[:8]}.zip"'})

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
