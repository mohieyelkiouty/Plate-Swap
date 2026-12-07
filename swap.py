import os
import cv2, numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

BASE  = r"D:\Projects\plate-swap"
MODEL = os.path.join(BASE, "best.pt")
LOGO  = os.path.join(BASE, "assets", "logo.png")
TEST  = os.path.join(BASE, "3.jpg")

model = YOLO(MODEL)

def detect(img, conf=0.25):
    r = model.predict(img, conf=conf, verbose=False)[0]
    return [tuple(map(int, b)) for b in r.boxes.xyxy.cpu().numpy()]

def disk_kernel(r):
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    cv2.circle(k, (r, r), r, 1, -1)
    return k / k.sum()

def blur_plate(img, box, strength=0.05, grow=0.98):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    bw = x2 - x1
    quad, _ = find_quad(img, box)
    c = quad.mean(axis=0)
    quad = c + (quad - c) * grow

    m_ = int(bw * 0.15)
    X1, Y1, X2, Y2 = max(0, x1 - m_), max(0, y1 - m_), min(W, x2 + m_), min(H, y2 + m_)
    roi = img[Y1:Y2, X1:X2].copy()

    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, (quad - [X1, Y1]).astype(np.int32), 255)
    m = (mask > 0).astype(np.float32)

    
    kern = disk_kernel(max(4, int(bw * strength)))
    num = cv2.filter2D(roi.astype(np.float32) * m[..., None], -1, kern, borderType=cv2.BORDER_REFLECT)
    den = cv2.filter2D(m, -1, kern, borderType=cv2.BORDER_REFLECT)[..., None]
    effect = num / np.maximum(den, 1e-3)

    
    effect = np.clip(effect + np.random.normal(0, 2.5, effect.shape), 0, 255)

    f = (max(3, int(bw * 0.012)) // 2) * 2 + 1
    a = cv2.GaussianBlur(mask, (f, f), 0).astype(np.float32)[..., None] / 255.0
    img[Y1:Y2, X1:X2] = (roi * (1 - a) + effect * a).astype(np.uint8)
    return img


def trim_logo(logo):
    a = np.array(logo)
    alpha, rgb = a[..., 3], a[..., :3]
    m = alpha > 10 if alpha.min() < 250 else rgb.min(axis=2) < 235 
    ys, xs = np.where(m)
    if len(xs) == 0:
        return logo
    return logo.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

def make_card(logo_path, ratio, w):
    h = max(2, int(w / ratio))
    card = Image.new("RGB", (w, h), (245, 245, 240))
    d = ImageDraw.Draw(card)
    b = max(4, int(h * 0.025))
    d.rounded_rectangle([b, b, w - b - 1, h - b - 1], radius=int(h * 0.06), outline=(35, 35, 35), width=b)
    if os.path.exists(logo_path):
        logo = trim_logo(Image.open(logo_path).convert("RGBA"))
        s = min(w * 0.82 / logo.width, h * 0.76 / logo.height)
        logo = logo.resize((max(1, int(logo.width * s)), max(1, int(logo.height * s))), Image.LANCZOS)
        card.paste(logo, ((w - logo.width) // 2, (h - logo.height) // 2), logo)
    else:
        d.text((w // 2 - 20, h // 2 - 5), "LOGO", fill=(30, 30, 30))
        print("WARNING: logo.png not found at", LOGO)
    return cv2.cvtColor(np.array(card), cv2.COLOR_RGB2BGR)

def order(pts):
    pts = np.array(pts, dtype=np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype=np.float32)

def find_quad(img, box):
    x1, y1, x2, y2 = box
    fallback = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return fallback, "box"
    g = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    e = cv2.dilate(cv2.Canny(g, 50, 150), np.ones((3, 3), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        rect = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
        area, full = rect[1][0] * rect[1][1], roi.shape[0] * roi.shape[1]
        if 0.6 * full <= area <= 1.1 * full:
            return order(cv2.boxPoints(rect)) + np.array([x1, y1], dtype=np.float32), "contour"
    return fallback, "box"

def brand_plate(img, box):
    H, W = img.shape[:2]
    quad, used = find_quad(img, box)
    wq = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    hq = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    card = make_card(LOGO, wq / max(hq, 1), max(300, int(wq * 2)))

    qm = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(qm, quad.astype(np.int32), 255)
    px = img[qm > 0]
    ref = np.percentile(px, 80, axis=0) if len(px) else np.array([245.0, 245.0, 240.0])
    gain = np.clip(ref / 245.0, 0.35, 1.05)
    card = np.clip(card.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    ch, cw = card.shape[:2]
    src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(card, M, (W, H))
    warped = cv2.GaussianBlur(warped, (0, 0), max(0.6, wq / 400))         
    warped = np.clip(warped.astype(np.float32) + np.random.normal(0, 2.5, warped.shape), 0, 255)

    mask = cv2.warpPerspective(np.full((ch, cw), 255, np.uint8), M, (W, H))
    mask = cv2.GaussianBlur(cv2.erode(mask, np.ones((3, 3), np.uint8)), (5, 5), 0)
    m = (mask.astype(np.float32) / 255.0)[..., None]
    return (img * (1 - m) + warped * m).astype(np.uint8), used

def debug_crop(img, box):
    quad, used = find_quad(img, box)
    x1, y1, x2, y2 = box
    out = img.copy()
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 3)               
    cv2.polylines(out, [quad.astype(np.int32)], True, (0, 0, 255), 3) 
    m = int((x2 - x1) * 0.3)
    return out[max(0, y1 - m):y2 + m, max(0, x1 - m):x2 + m], used

if __name__ == "__main__":
    img = cv2.imread(TEST)
    boxes = detect(img)
    print("plates found:", len(boxes))
    a, b, branded = img.copy(), img.copy(), img.copy()
    for box in boxes:
        a = blur_plate(a, box, strength=0.05)
        b = blur_plate(b, box, strength=0.06)
        branded, used = brand_plate(branded, box)
        dbg, used = debug_crop(img, box)
        cv2.imwrite(os.path.join(BASE, "debug.jpg"), dbg)
        print("box:", box, "| corners from:", used)
    cv2.imwrite(os.path.join(BASE, "blur_a.jpg"), a)
    cv2.imwrite(os.path.join(BASE, "blur_b.jpg"), b)
    cv2.imwrite(os.path.join(BASE, "brand.jpg"), branded)
    print("saved blur_a.jpg, blur_b.jpg, brand.jpg, debug.jpg")