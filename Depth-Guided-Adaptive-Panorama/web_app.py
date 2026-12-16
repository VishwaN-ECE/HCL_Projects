from flask import Flask, request, render_template_string, send_from_directory, redirect, url_for, flash
from pathlib import Path
from PIL import Image
import numpy as np, cv2, subprocess, sys, uuid, traceback, os

BASE = Path(__file__).resolve().parent
ALGO = BASE / 'depth_guided_adaptive_panorama.py'
RUNS = BASE / 'runs'
RUNS.mkdir(exist_ok=True)
app = Flask(__name__)
app.secret_key = 'panorama-local-demo-key'
MODEL = None

PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Depth AI Panorama Studio</title>
<style>
:root{--bg:#0b1020;--panel:#121a2d;--panel2:#18233a;--line:#293653;--text:#eef3ff;--muted:#9eacc8;--accent:#8b7cff;--cyan:#4de0d2}*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at top right,#1d2850 0,transparent 38%),var(--bg);color:var(--text);font:15px/1.5 Segoe UI,Arial,sans-serif}.wrap{max-width:1240px;margin:auto;padding:28px 22px 60px}.top{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:28px}.brand{display:flex;gap:12px;align-items:center}.logo{width:44px;height:44px;border-radius:14px;background:linear-gradient(135deg,var(--accent),var(--cyan));display:grid;place-items:center;color:#0b1020;font-weight:900;font-size:20px}.eyebrow{color:var(--cyan);font-size:11px;letter-spacing:2px;text-transform:uppercase;font-weight:700}.title{font-size:clamp(26px,4vw,42px);letter-spacing:-1.4px;line-height:1.12;margin:8px 0}.sub{color:var(--muted);max-width:740px}.pill{border:1px solid #344461;color:#c5d0e8;border-radius:99px;padding:7px 12px;font-size:12px;white-space:nowrap}.panel{background:linear-gradient(160deg,rgba(24,35,58,.96),rgba(16,24,42,.96));border:1px solid var(--line);border-radius:20px;padding:22px;margin:18px 0;box-shadow:0 14px 40px #0002}.panel h2{margin:0 0 5px;font-size:20px}.muted{color:var(--muted)}.uploads{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:18px}.drop{border:1px dashed #526486;background:#0d1527;border-radius:16px;padding:18px;min-height:150px}.drop label{display:block;font-weight:700;margin-bottom:10px}.drop input{width:100%;color:var(--muted)}.hint{font-size:12px;color:var(--muted);margin-top:9px}.btn{background:linear-gradient(100deg,var(--accent),#6d9bff);color:white;border:0;border-radius:12px;padding:13px 20px;font-weight:750;font-size:14px;cursor:pointer;margin-top:18px}.btn:hover{filter:brightness(1.08)}.alert{padding:13px 16px;border-radius:12px;background:#40202a;border:1px solid #743747;color:#ffdbe2;margin:14px 0}.status{display:flex;gap:10px;align-items:center;color:var(--cyan);font-weight:650}.stages{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:16px}.stage{border:1px solid var(--line);border-radius:16px;overflow:hidden;background:#0d1527;min-width:0}.stage img{display:block;width:100%;height:290px;object-fit:contain;background:#080d18}.stagebody{padding:14px 16px}.stage h3{font-size:15px;margin:0 0 4px}.stage p{font-size:12px;color:var(--muted);margin:0}.tag{font-size:10px;letter-spacing:1px;text-transform:uppercase;color:var(--cyan);font-weight:800;margin-bottom:6px}.heroresult img{height:auto;max-height:650px}.download{display:inline-block;color:white;text-decoration:none;background:#1e3a50;border:1px solid #2c6b7c;padding:9px 13px;border-radius:10px;margin:12px 8px 0 0;font-weight:650}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:14px}.stat{padding:13px;border:1px solid var(--line);border-radius:12px;background:#0d1527}.stat strong{display:block;font-size:19px}.stat span{color:var(--muted);font-size:11px}.foot{color:#7888a8;font-size:12px;margin-top:26px}@media(max-width:720px){.uploads,.stages{grid-template-columns:1fr}.stats{grid-template-columns:1fr 1fr}.top{align-items:flex-start;flex-direction:column}.stage img{height:230px}}
</style></head><body><div class="wrap"><header class="top"><div class="brand"><div class="logo">P</div><div><div class="eyebrow">Computer vision · AI-assisted</div><div style="font-weight:800">Panorama Studio</div></div></div><div class="pill">LOCAL DEMO · DEPTH-AWARE STITCHING</div></header>
<div class="eyebrow">From two views to one scene</div><h1 class="title">Depth AI <span style="color:var(--accent)">Panorama Studio</span></h1><p class="sub">Upload two overlapping images. The AI estimates a relative depth map for each view, then your depth-guided adaptive stitching pipeline aligns features, estimates depth risk, and blends a panorama. Explore the intermediate outputs below.</p>
{% with messages = get_flashed_messages() %}{% if messages %}{% for m in messages %}<div class="alert">{{m}}</div>{% endfor %}{% endif %}{% endwith %}
<section class="panel"><h2>01 / Input images</h2><p class="muted">Choose two images of the same scene with roughly 30–40% overlap. JPG and PNG are supported.</p><form method="post" enctype="multipart/form-data"><div class="uploads"><div class="drop"><label for="image1">Image 1 · Reference view</label><input id="image1" name="image1" type="file" accept="image/png,image/jpeg,.jpg,.jpeg,.png" required><div class="hint">This view is used as the alignment reference.</div></div><div class="drop"><label for="image2">Image 2 · Overlapping view</label><input id="image2" name="image2" type="file" accept="image/png,image/jpeg,.jpg,.jpeg,.png" required><div class="hint">Keep focus and exposure consistent where possible.</div></div></div><button class="btn" type="submit">✦ Generate AI Panorama</button><p class="hint">First run downloads the pretrained Depth Anything V2 Small model. An internet connection is required for the initial download.</p></form></section>
{% if result %}<section class="panel"><div class="status">✦ Processing complete</div><h2 style="margin-top:8px">02 / Pipeline results</h2><p class="muted">Depth maps are relative-depth estimates, not calibrated measurements in metres. Risk maps are derived from depth variation and edges for adaptive stitching.</p>
{% if stats %}<div class="stats">{% for s in stats %}<div class="stat"><strong>{{s[1]}}</strong><span>{{s[0]}}</span></div>{% endfor %}</div>{% endif %}
<div class="stages">
{% for item in stages %}<article class="stage {% if item.hero %}heroresult{% endif %}"><img src="{{url_for('asset', run_id=run_id, filename=item.file)}}" alt="{{item.title}}"><div class="stagebody"><div class="tag">{{item.tag}}</div><h3>{{item.title}}</h3><p>{{item.desc}}</p>{% if item.download %}<a class="download" href="{{url_for('asset',run_id=run_id,filename=item.file)}}" download>Download image</a>{% endif %}</div></article>{% endfor %}
</div><div style="margin-top:18px"><a class="download" href="{{url_for('asset',run_id=run_id,filename='depth_guided_adaptive_panorama.png')}}" download>Download final PNG</a><a class="download" href="{{url_for('asset',run_id=run_id,filename='depth_guided_adaptive_panorama.jpg')}}" download>Download final JPG</a><a class="download" href="{{url_for('asset',run_id=run_id,filename='depth_adaptive_summary.txt')}}" download>Download pipeline summary</a></div></section>{% endif %}
<div class="foot">Depth AI Panorama Studio · Local-first demonstration interface. The AI depth model and OpenCV stitching algorithm run on this computer; the browser displays their outputs.</div></div></body></html>'''


def get_model():
    global MODEL
    if MODEL is None:
        from transformers import pipeline
        MODEL = pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Small-hf', device=-1)
    return MODEL

def safe_image(file_storage, path):
    im = Image.open(file_storage.stream).convert('RGB')
    im.thumbnail((1600, 1200))
    im.save(path, quality=95)

def depth_map(image_path, output_path):
    model = get_model()
    im = Image.open(image_path).convert('RGB')
    pred = model(im)['depth'].convert('L')
    pred.save(output_path)

def stage(file, tag, title, desc, hero=False, download=False):
    return {'file':file,'tag':tag,'title':title,'desc':desc,'hero':hero,'download':download}

@app.route('/', methods=['GET','POST'])
def index():
    result=False; stages=[]; stats=[]; run_id=None
    if request.method == 'POST':
        f1=request.files.get('image1'); f2=request.files.get('image2')
        if not f1 or not f1.filename or not f2 or not f2.filename:
            flash('Please choose both input images.'); return redirect(url_for('index'))
        run_id=uuid.uuid4().hex[:10]; outdir=RUNS/run_id; outdir.mkdir(parents=True)
        try:
            p1=outdir/'input_image1.jpg'; p2=outdir/'input_image2.jpg'
            safe_image(f1,p1); safe_image(f2,p2)
            d1=outdir/'depth_map_image1.png'; d2=outdir/'depth_map_image2.png'
            depth_map(p1,d1); depth_map(p2,d2)
            output=outdir/'depth_guided_adaptive_panorama.png'
            proc=subprocess.run([sys.executable,str(ALGO),str(p1),str(p2),str(d1),str(d2),'--output',str(output),'--no-display'],cwd=str(outdir),capture_output=True,text=True,timeout=300)
            (outdir/'processing_log.txt').write_text((proc.stdout or '')+'\n'+(proc.stderr or ''),encoding='utf-8')
            if proc.returncode != 0 or not output.exists():
                tail='\n'.join(((proc.stderr or proc.stdout or 'No error details returned').splitlines())[-12:])
                raise RuntimeError('Stitching failed. Details: '+tail)
            result=True
            stages=[
                stage('input_image1.jpg','INPUT 01','Image 1 · Reference','Uploaded image resized for processing.',download=True),
                stage('input_image2.jpg','INPUT 02','Image 2 · Overlap','Second view to be aligned with the reference.',download=True),
                stage('depth_map_image1.png','AI DEPTH 01','Estimated depth map · Image 1','Depth Anything V2 predicts relative scene depth from image appearance.',download=True),
                stage('depth_map_image2.png','AI DEPTH 02','Estimated depth map · Image 2','The same pretrained model estimates relative depth for the second view.',download=True),
            ]
            if (outdir/'depth_risk_image1.jpg').exists(): stages.append(stage('depth_risk_image1.jpg','DEPTH RISK 01','Depth-risk map · Image 1','Highlights depth variation used to guide adaptive warping.',download=True))
            if (outdir/'depth_risk_image2.jpg').exists(): stages.append(stage('depth_risk_image2.jpg','DEPTH RISK 02','Depth-risk map · Image 2','Risk values are derived from the supplied depth estimate.',download=True))
            if (outdir/'depth_adaptive_inlier_matches.jpg').exists(): stages.append(stage('depth_adaptive_inlier_matches.jpg','FEATURE MATCHING','SIFT / geometric inlier matches','Feature correspondences retained by the stitching pipeline.',download=True))
            stages.append(stage('depth_guided_adaptive_panorama.png','FINAL OUTPUT','Depth-guided adaptive panorama','Final stitched result produced by the original Python pipeline.',hero=True,download=True))
            if (outdir/'depth_guided_adaptive_panorama_alpha.png').exists(): stages.append(stage('depth_guided_adaptive_panorama_alpha.png','ALPHA OUTPUT','Panorama with transparency mask','Transparent output separates valid stitched content from empty canvas.',download=True))
            summary=(outdir/'depth_adaptive_summary.txt').read_text(encoding='utf-8') if (outdir/'depth_adaptive_summary.txt').exists() else ''
            for line in summary.splitlines():
                if ':' in line and any(k in line for k in ['Mutual matches','Spatial matches','Global affine inliers','Local models','Final panorama','Overlap pixels']):
                    k,v=line.split(':',1); stats.append((k.strip(),v.strip()))
            return render_template_string(PAGE,result=result,stages=stages,stats=stats,run_id=run_id)
        except Exception as e:
            (outdir/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            flash(str(e)[:1400]+' — Check that the model download completed and the input images overlap sufficiently.')
            return redirect(url_for('index'))
    return render_template_string(PAGE,result=result,stages=stages,stats=stats,run_id=run_id)

@app.route('/runs/<run_id>/<path:filename>')
def asset(run_id,filename):
    directory=(RUNS/run_id).resolve()
    if RUNS.resolve() not in directory.parents: return 'Not found',404
    return send_from_directory(directory,filename,as_attachment=False)

if __name__ == '__main__':
    print('\nPanorama Studio will open at http://127.0.0.1:5000')
    app.run(host='127.0.0.1',port=5000,debug=False)
