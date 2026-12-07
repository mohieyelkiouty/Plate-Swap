<p align="center">
  <img src="docs/banner.svg" alt="Plate Swap: a license plate is detected, blurred, then replaced with a logo plate" width="100%">
</p>

<p align="center">
  <b>Blur or brand license plates in a car photo. It all runs in your browser, and your photos never leave your device.</b>
</p>

<p align="center">
  <a href="https://plate-swap.mohiey-vision.workers.dev">
    <img src="https://img.shields.io/badge/Live%20demo-Open%20the%20app-1456c9?style=for-the-badge" alt="Open the live demo">
  </a>
</p>

<p align="center">
  <a href="https://plate-swap.mohiey-vision.workers.dev">Try the live demo</a> ·
  <a href="https://huggingface.co/MohieyElkiouty/plate-detector">Model on Hugging Face</a> ·
  <a href="#what-i-built">What I built</a> ·
  <a href="#results">Results</a> ·
  <a href="#contact">Contact</a>
</p>

<p align="center">
  <img src="docs/demo.png" alt="Plate Swap in the browser, with the plate blurred" width="720">
</p>

## What it does

Car photos for listings, ads and social posts often show a license plate. Plate Swap finds it and either hides it or puts a clean branded plate in its place, in a few seconds, without installing anything or uploading the photo anywhere.

- **Blur it.** Only the pixels inside the plate are softened, the edge fades into the photo, and a little grain matches the picture.
- **Put your logo on it.** A clean plate card with your logo goes over the real plate, matched to the light on the original.
- **Download the result** as a JPG.

## Skills and tools

<p>
  <img src="https://img.shields.io/badge/YOLO11-Ultralytics-111f68?style=flat-square" alt="YOLO11">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/ONNX-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX">
  <img src="https://img.shields.io/badge/ONNX%20Runtime%20Web-WebGPU%20%2F%20WASM-444444?style=flat-square" alt="ONNX Runtime Web">
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black" alt="JavaScript">
  <img src="https://img.shields.io/badge/HTML5%20Canvas-E34F26?style=flat-square&logo=html5&logoColor=white" alt="HTML5 Canvas">
  <img src="https://img.shields.io/badge/Cloudflare%20Workers-F38020?style=flat-square&logo=cloudflare&logoColor=white" alt="Cloudflare Workers">
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face">
  <img src="https://img.shields.io/badge/Git-F05032?style=flat-square&logo=git&logoColor=white" alt="Git">
</p>

| Skill | Where it shows up in this project |
|---|---|
| Object detection | YOLO11-Large fine-tuned to find Egyptian license plates |
| Honest evaluation | Found and removed duplicate images that had inflated my own scores, then re-measured |
| Model deployment | PyTorch to ONNX, running on-device with WebGPU and a WebAssembly fallback |
| Image processing | Masked blur, feathered edges, grain, light matching, all in plain canvas code |
| Web engineering | Single-file app, progressive model download, browser caching, error handling |
| Shipping | Static site on Cloudflare, working around a 25 MiB file limit |

## What I built

**1. A plate detector I could trust.** I fine-tuned YOLO11-Large on Egyptian plates and first got 99.5% mAP@50. That felt too good for a clean, single-class task, so I checked the split with perceptual hashing. About 70% of the validation and test images had a near-copy in the training set. I had merged several datasets, and the same photos appeared in more than one. About half of the 4,064 images were duplicates, which left around 1,974 unique ones. I built a clean held-out set of 225 images and measured the same model again, without retraining ([numbers below](#results)).

**2. A model that runs in the page.** I exported the detector to ONNX (about 100 MB) and run it with ONNX Runtime Web: WebGPU when the browser has it, WebAssembly otherwise. The page resizes the photo to 640×640, runs the model, and does the box filtering (NMS) in JavaScript.

```mermaid
flowchart LR
    A[Photo on your device] --> B[Resize to 640x640]
    B --> C[YOLO11 detector<br/>ONNX, WebGPU or WASM]
    C --> D[Plate boxes and NMS]
    D --> E{Mode}
    E -->|Blur| F[Masked blur and grain]
    E -->|Logo| G[Plate card and light match]
    F --> H[Download JPG]
    G --> H
```

**3. A blur that does not look pasted on.** A normal blur over a box mixes the bumper's colors into the plate and leaves a grey rectangle. Mine blurs only the pixels inside the plate, normalizes by how many plate pixels contributed, fades the edge, and adds a little grain so the area matches the rest of the photo.

**4. A logo plate that sits in the scene.** The logo is trimmed, centered on a plate-shaped card, and the card's brightness is matched to the bright pixels of the real plate, so it does not glow in a dark photo.

**5. Shipping a 100 MB model on a free static host.** The browser blocked loading the model from another site (CORS), and Cloudflare caps each asset at 25 MiB. So the model is split into 4 MB parts that are served from the same site, joined in the page, checked against a manifest, and cached in the browser. The first visit downloads it once, and later visits open from the cache.

## Results

Measured on 225 images that were checked to be far from anything in the training set:

| Metric | Value |
|---|---|
| mAP@50 | 99.5% |
| mAP@50-95 | 87.3% |
| Precision | 99.1% |
| Recall | 99.1% |

For comparison, the first scores (before removing duplicates) were 99.5% mAP@50 and 91.0% mAP@50-95. The box-tight score fell by about four points once the test was honest.

In a separate end-to-end check on 57 full-size held-out photos, the model found a plate in every one.

**Caveats.** The held-out set is small, the validation split was used to choose the best epoch, and the mAP numbers were measured at the training size (256×256), while the app runs on the full photo resized to 640×640.

On my laptop a photo takes about 0.9 s with WebGPU after a short warm-up. Tested in desktop Chrome.

## Run it locally

```bash
# 1. get best.onnx from the Hugging Face repo above and put it next to split_model.py
python split_model.py          # writes site/model/ (the 4 MB parts and a manifest)

# 2. serve the site
cd site
python -m http.server 8000     # open http://localhost:8000
```

Deploy to Cloudflare with `npx wrangler deploy` (`wrangler.jsonc` points at `site/`).

**Python version.** `swap.py` is the reference implementation (Ultralytics and OpenCV). It also finds the plate's corners and warps the logo plate to its perspective, which the browser version does not do yet.

## Limitations and next steps

- The browser version uses the detector's rectangle, not the plate's exact corners, so on plates seen from a steep angle the cover can look larger than the plate. Next: port the corner finding and perspective warp.
- Trained on Egyptian plates only. Other formats may not be found, and very small plates are skipped.
- The first visit downloads about 100 MB. Next: quantize the model to cut it down, and re-check accuracy on the held-out set.
- Tested on desktop Chrome so far. Phones and other browsers are next.

## License

[AGPL-3.0](LICENSE), because the detector was trained with Ultralytics YOLO.

## Contact

Built by **Mohiey Elkiouty**, Computer Vision and AI Engineer. If you want something like this for your site or your cars, get in touch.

<p>
  <a href="https://www.linkedin.com/in/mohiey-elkiouty/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"></a>
  <a href="https://www.freelancer.com/u/YOUR_FREELANCER_USERNAME"><img src="https://img.shields.io/badge/Freelancer-29B2FE?style=for-the-badge&logo=freelancer&logoColor=white" alt="Freelancer"></a>
  <a href="mailto:mohymohamed004@gmail.com"><img src="https://img.shields.io/badge/Email-mohymohamed004%40gmail.com-D14836?style=for-the-badge&logo=gmail&logoColor=white" alt="Email"></a>
</p>
