import os, json, hashlib

SRC   = r"D:\Projects\plate-swap\best.onnx"
OUT   = r"D:\Projects\plate-swap\site\model"
CHUNK = 4_000_000             # small parts upload reliably on a slow connection

os.makedirs(OUT, exist_ok=True)
for f in os.listdir(OUT):     # clear old parts if you run this again
    os.remove(os.path.join(OUT, f))

data = open(SRC, "rb").read()
parts = []
for i in range(0, len(data), CHUNK):
    chunk = data[i:i + CHUNK]
    name = f"part{i // CHUNK}.bin"
    open(os.path.join(OUT, name), "wb").write(chunk)
    parts.append({"name": name, "size": len(chunk)})

manifest = {"version": hashlib.sha1(data).hexdigest()[:10], "size": len(data), "parts": parts}
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"))
print("parts:", len(parts), "| biggest MB:", round(max(p["size"] for p in parts) / 1e6, 1),
      "| total MB:", round(len(data) / 1e6, 1))
