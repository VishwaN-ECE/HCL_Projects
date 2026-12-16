DEPTH AI PANORAMA STUDIO — WINDOWS QUICK START

1. Extract the whole ZIP to a normal folder, for example Desktop\PanoramaStudio.
2. Install Python 3.10 or newer if it is not installed. During install, enable Python launcher / PATH options.
3. Double-click START_PANORAMA.bat. Do not run it from a different folder.
4. The first launch installs packages and downloads the pretrained depth model; this needs internet and can take several minutes.
5. The browser opens at http://127.0.0.1:5000. Upload two overlapping images and click Generate AI Panorama.
6. The browser page shows both input images, AI relative-depth maps, depth-risk maps, feature-match diagnostics, final panorama, alpha output, and downloads.

IMPORTANT
- This is a local web application, not a single self-contained HTML file: Python/OpenCV and the AI depth model do the computation. The browser interface is easy to demonstrate, but START_PANORAMA.bat must remain open while using it.
- Depth maps are relative estimates, not metric distances.
- The algorithm file depth_guided_adaptive_panorama.py is preserved from the supplied project.
- First-time installation requires internet. Model weights are cached for subsequent runs.
