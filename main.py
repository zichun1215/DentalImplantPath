import os
import cv2
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm
import argparse

# ======================
# 參數設定
# ======================
def parse_args():
    parser = argparse.ArgumentParser(description="Dental Implant Path Planning")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to YOLOv8 segmentation model (e.g., weights/last.pt)")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to test image folder")
    parser.add_argument("--output", type=str, default="results",
                        help="Path to save output results")
    return parser.parse_args()


# ======================
# 幾何函式
# ======================
def fit_axes_info(bin_mask):
    """從 mask 擬合橢圓，回傳長/短軸長度、方向（弧度）與中心。"""
    if bin_mask is None:
        return None
    cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if len(cnt) < 5:
        return None
    (xc, yc), (ax_w, ax_h), ang_deg = cv2.fitEllipse(cnt)

    if ax_w >= ax_h:
        major_len, minor_len = ax_w, ax_h
        major_theta = np.deg2rad(ang_deg)
        minor_theta = np.deg2rad(ang_deg + 90.0)
    else:
        major_len, minor_len = ax_h, ax_w
        major_theta = np.deg2rad(ang_deg + 90.0)
        minor_theta = np.deg2rad(ang_deg)

    return {
        "center": (float(xc), float(yc)),
        "major_len": float(major_len),
        "minor_len": float(minor_len),
        "major_theta": float(major_theta),
        "minor_theta": float(minor_theta),
    }


def minor_endpoints(info):
    """回傳短軸兩端點與方向向量。"""
    xc, yc = info["center"]
    half = info["minor_len"] / 2.0
    theta = info["minor_theta"]
    u = np.array([np.cos(theta), np.sin(theta)], dtype=float)
    c = np.array([xc, yc], dtype=float)
    q1 = c - half * u
    q2 = c + half * u
    return q1, q2, u


def draw_path_line(vis, mid_point, direction, color, thickness=4, length=500):
    """在 mid_point 畫角平分線直線。"""
    vx, vy = float(direction[0]), float(direction[1])
    n = np.hypot(vx, vy)
    if n < 1e-6:
        return
    vx, vy = vx / n, vy / n
    p1 = (int(round(mid_point[0] - vx * length)), int(round(mid_point[1] - vy * length)))
    p2 = (int(round(mid_point[0] + vx * length)), int(round(mid_point[1] + vy * length)))
    cv2.line(vis, p1, p2, color, thickness, lineType=cv2.LINE_AA)


# ======================
# 主流程
# ======================
def main():
    args = parse_args()

    MODEL_PATH = args.model
    TEST_IMAGE_DIR = args.input
    SAVE_DIR = args.output
    VERIFY_DIR = os.path.join(SAVE_DIR, "verify_bestpath")
    os.makedirs(VERIFY_DIR, exist_ok=True)

    # 參數設定
    WIDTH_MULT = 1.5
    HEIGHT_FRAC = 2.0 / 3.0
    AREA_FRAC = 0.5
    TARGET_CLASS_FOR_GAP = 0
    GAP_THRESH = 30

    # 顏色 (OpenCV BGR)
    COLOR_PATH = (255, 0, 0)  # 藍色
    PATH_THICK = 4

    # 載入 YOLOv8 模型
    model = YOLO(MODEL_PATH)

    # 收集影像
    image_files = [f for f in os.listdir(TEST_IMAGE_DIR)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'))]
    image_files.sort()

    for fname in tqdm(image_files, desc="產生植牙路徑中"):
        path = os.path.join(TEST_IMAGE_DIR, fname)
        results = model(path, iou=0.4)

        for res in results:
            H, W = res.orig_img.shape[:2]
            vis = res.orig_img.copy()

            boxes_obj = res.boxes
            masks_obj = getattr(res, "masks", None)
            if (boxes_obj is None) or (len(boxes_obj) == 0):
                continue

            boxes = boxes_obj.xyxy.cpu().numpy().astype(int)
            clses = boxes_obj.cls.cpu().numpy().astype(int)
            masks_tensor = masks_obj.data.cpu().numpy() if (masks_obj is not None and masks_obj.data is not None) else None

            widths0 = [(x2 - x1) for (x1, y1, x2, y2), c in zip(boxes, clses) if c == TARGET_CLASS_FOR_GAP]
            heights0 = [(y2 - y1) for (x1, y1, x2, y2), c in zip(boxes, clses) if c == TARGET_CLASS_FOR_GAP]
            avg_w = float(np.mean(widths0)) if len(widths0) > 0 else 0.0
            avg_h = float(np.mean(heights0)) if len(heights0) > 0 else 0.0
            max_allowed_w = avg_w * WIDTH_MULT if avg_w > 0 else None

            avg_area_native = 0.0
            if masks_tensor is not None and masks_tensor.shape[0] > 0:
                areas = [float(np.sum(m)) for m in masks_tensor]
                avg_area_native = float(np.mean(areas)) if len(areas) > 0 else 0.0
            min_area_native = avg_area_native * AREA_FRAC if avg_area_native > 0 else None

            kept = []
            for idx, (b, cid) in enumerate(zip(boxes, clses)):
                x1, y1, x2, y2 = b
                w = x2 - x1
                h = y2 - y1
                drop = False

                if cid == TARGET_CLASS_FOR_GAP:
                    if (max_allowed_w is not None) and (w > max_allowed_w):
                        drop = True
                    if (avg_h > 0) and (h < avg_h * HEIGHT_FRAC):
                        drop = True

                bin_mask = None
                if masks_tensor is not None and idx < masks_tensor.shape[0]:
                    native_area = float(np.sum(masks_tensor[idx]))
                    if (min_area_native is not None) and (native_area < min_area_native):
                        drop = True

                    m255 = (masks_tensor[idx].astype(np.uint8) * 255)
                    m_resz = cv2.resize(m255, (W, H), interpolation=cv2.INTER_NEAREST)
                    mask_box = np.zeros_like(m_resz)
                    mask_box[y1:y2, x1:x2] = m_resz[y1:y2, x1:x2]
                    _, bin_mask = cv2.threshold(mask_box, 127, 255, cv2.THRESH_BINARY)

                if drop:
                    continue

                info = fit_axes_info(bin_mask) if bin_mask is not None else None
                if info:
                    kept.append({'bbox': (x1, y1, x2, y2), 'xc': (x1 + x2) / 2.0, 'ellipse': info})

            kept.sort(key=lambda it: it['xc'])

            for i in range(len(kept) - 1):
                L, R = kept[i], kept[i + 1]
                gap = R['bbox'][0] - L['bbox'][2]
                if gap <= GAP_THRESH or (L['ellipse'] is None) or (R['ellipse'] is None):
                    continue

                eL, eR = L['ellipse'], R['ellipse']

                # 左右 anchor = 靠缺牙的短軸端點
                qL1, qL2, uL = minor_endpoints(eL)
                anchor_L = qL2 if qL2[0] >= qL1[0] else qL1
                qR1, qR2, uR = minor_endpoints(eR)
                anchor_R = qR1 if qR1[0] <= qR2[0] else qR2

                # 調整方向：左牙指向右，右牙指向左
                if uL[0] < 0:
                    uL = -uL
                if uR[0] > 0:
                    uR = -uR

                # 角平分線方向
                s = uL + uR
                s_norm = np.linalg.norm(s)
                if s_norm < 1e-6:
                    v = np.array([anchor_R[0] - anchor_L[0], anchor_R[1] - anchor_L[1]], dtype=float)
                    vn = np.linalg.norm(v)
                    s = v / vn if vn > 1e-6 else np.array([1.0, 0.0])
                else:
                    s = s / s_norm

                # 角平分線通過兩 anchor 中點
                mid = ((anchor_L[0] + anchor_R[0]) / 2.0,
                       (anchor_L[1] + anchor_R[1]) / 2.0)

                draw_path_line(vis, mid, s, COLOR_PATH, thickness=PATH_THICK)

            out_path = os.path.join(VERIFY_DIR, f"{os.path.splitext(fname)[0]}_bestpath_minor.jpg")
            cv2.imwrite(out_path, vis)

    print("✅ 完成！植牙路徑已產生（藍色路徑）")
    print(f"結果圖存放於：{VERIFY_DIR}")


if __name__ == "__main__":
    main()
