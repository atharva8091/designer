import cv2
import numpy as np

img = cv2.imread('/root/.claude/uploads/3540cb85-3038-5913-b3df-c42b8fe836af/b73a501d-1000240789.jpg')
h, w = img.shape[:2]
print(f"Image size: {w}x{h}")

# ── Sondesh SV07 — SHVET Heritage of Indian Whites & Ivories ─────────────────
# Physical swatch: warm cream/ivory with a clear golden undertone.
# LAB(OpenCV): L=214, A=128, B=145 → +17 B-shift from the neutral wall.
# This matches the visible warmth of the swatch chip.
sondesh_rgb = np.array([222, 208, 178], dtype=np.float32)
sondesh_bgr = sondesh_rgb[::-1]

# ── Hard spatial boundary for the TV wall ────────────────────────────────────
x_left   = int(0.06 * w)    #  240 px — past the adjacent-room edge
x_right  = int(0.71 * w)    # 2840 px — balcony door frame
y_bottom = int(0.675 * h)   # 1520 px — just above the TV unit marble top

# ── Step 1: coarse colour mask inside the spatial box ───────────────────────
img_lab32 = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
L  = img_lab32[:, :, 0]
Ab = img_lab32[:, :, 1]
Bb = img_lab32[:, :, 2]
chroma = np.sqrt((Ab - 128.0)**2 + (Bb - 128.0)**2)

# Generous thresholds: the wall surface includes shadowed zones near the
# adjacent-room opening which raise chroma slightly.
colour_px = ((L > 120) & (chroma < 32)).astype(np.uint8) * 255

spatial = np.zeros((h, w), dtype=np.uint8)
spatial[0:y_bottom, x_left:x_right] = 255
raw_mask = cv2.bitwise_and(colour_px, spatial)

# ── Step 2: close ALL interior gaps with a huge kernel, then re-clip ─────────
# A 200x200 close bridges the paint-drip marks, wire hole, and shadow patches.
k_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (200, 200))
closed = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, k_big)

# Also fill any remaining holes by inverting, flood-filling from corner, re-inverting
flood = closed.copy()
flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
cv2.floodFill(flood, flood_mask, (0, 0), 255)
holes = cv2.bitwise_not(flood)
wall_mask = cv2.bitwise_or(closed, holes)

# Re-apply hard spatial boundary (closing / flood may have crept outside)
wall_mask[y_bottom:, :]   = 0
wall_mask[:, x_right:]    = 0
wall_mask[:, :x_left]     = 0

# Light open to remove any tiny stray blobs outside the main surface
k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
wall_mask = cv2.morphologyEx(wall_mask, cv2.MORPH_OPEN, k_open)

# Re-apply boundary one final time
wall_mask[y_bottom:, :]   = 0
wall_mask[:, x_right:]    = 0
wall_mask[:, :x_left]     = 0

# ── Step 3: feather edges for a painted look ─────────────────────────────────
wall_mask_f = cv2.GaussianBlur(wall_mask.astype(np.float32), (121, 121), 0) / 255.0

# ── Step 4: apply Sondesh SV07 in LAB — preserve luminance ───────────────────
target_px  = np.uint8([[sondesh_bgr.astype(np.uint8)]])
target_lab = cv2.cvtColor(target_px, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)

img_out = img_lab32.copy()
a = wall_mask_f
img_out[:, :, 1] = img_lab32[:, :, 1] * (1 - a) + target_lab[1] * a
img_out[:, :, 2] = img_lab32[:, :, 2] * (1 - a) + target_lab[2] * a

# ── Save ──────────────────────────────────────────────────────────────────────
img_out = np.clip(img_out, 0, 255).astype(np.uint8)
result  = cv2.cvtColor(img_out, cv2.COLOR_LAB2BGR)

out_path = '/home/user/designer/tv_wall_sondesh_sv07.jpg'
cv2.imwrite(out_path, result, [cv2.IMWRITE_JPEG_QUALITY, 97])
print(f"Saved → {out_path}")

debug = cv2.applyColorMap((wall_mask_f * 255).astype(np.uint8), cv2.COLORMAP_JET)
cv2.imwrite('/home/user/designer/debug_wall_mask.jpg', debug)
print("Debug mask saved")
