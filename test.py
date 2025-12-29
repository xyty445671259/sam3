import os
import sys
from pathlib import Path

# ensure local src/ is importable when running as a script
ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if SRC_DIR.exists():
    sys.path.insert(0, str(SRC_DIR))

from mpAI.common import *
from wrap import *
from mpAI.forward.base.interface import ModelBase
from sam3.visualization_utils import draw_box_on_image, normalize_bbox, plot_results
import matplotlib.pyplot as plt
import numpy as np 
import cv2
import random
import time

def show_mask(mask, ax, random_color=False, borders = True):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask = mask.astype(np.uint8)
    mask_image =  mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    if borders:
        import cv2
        contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE) 
        # Try to smooth contours
        contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
        mask_image = cv2.drawContours(mask_image, contours, -1, (1, 1, 1, 0.5), thickness=2) 
    ax.imshow(mask_image)
    

def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)   

def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0, 0, 0, 0), lw=2))  
     
def show_masks(image, masks, scores, point_coords=None, box_coords=None, borders=True):
    for i, (mask, score) in enumerate(zip(masks, scores)):
        plt.figure(figsize=(10, 10))
        plt.imshow(image)
        show_mask(mask, plt.gca(), borders=borders)
        if point_coords is not None:
            input_labels = np.array([1] * len(point_coords))
            show_points(point_coords, input_labels, plt.gca())
        if box_coords is not None:
            # boxes
            show_box(box_coords, plt.gca())
        if len(scores) > 1:
            plt.title(f"Mask {i+1}, Score: {score:.3f}", fontsize=18)
        plt.axis('off')
        plt.show()

def draw_contours(img, res, thickness=2):
    """
    img: numpy array, BGR image
    res: list of dicts, each dict has:
         - 'points': list of [x,y]
         - 'label': str
    """

    out = img.copy()

    # 定义 label 对应的颜色（BGR）
    color_map = {
        "kg1": (0, 255, 0),      # 绿色
        "kt1": (0, 0, 255),      # 红色
        "kv1": (255, 0, 0),      # 蓝色
        "kt2": (0, 255, 255),    # 黄色
    }

    # fallback：如果 label 不在 color_map 里，自动生成颜色
    def random_color(label):
        np.random.seed(abs(hash(label)) % (2**32))
        return tuple(int(x) for x in np.random.randint(0, 255, size=3))

    for inst in res:
        pts = inst["points"]
        lb = inst.get("label", "default")

        if len(pts) == 0:
            continue

        cnt = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)

        color = color_map.get(lb, random_color(lb))

        cv2.polylines(out, [cnt], isClosed=True, color=color, thickness=thickness)

    return out

def draw_polygons_on_image(img, J, color=(0, 255, 0), thickness=4):
    """
    在原图上绘制 J 中所有 polygon 的 points。
    img: numpy ndarray (H, W, 3)
    J: list of dict, each dict must contain "points": [[x,y], ...]
    color: BGR 颜色
    thickness: 线宽
    返回: 画好轮廓的图片副本
    """
    # 复制避免修改原图
    out = img.copy()

    for item in J:
        pts = np.array(item["points"], dtype=np.int32)
        pts = pts.reshape((-1, 1, 2))   # findContours 和 polylines 都需要这种格式
        cv2.polylines(out, [pts], isClosed=True, color=color, thickness=thickness)

    return out

def global_to_crop_coords(J, xywh, scale):
    """
    将 J 中的 polygon 从全局坐标转换到裁剪图坐标
    xywh: [x, y, w, h] 裁剪区域在原图的起点和大小
    scale: 裁剪图是否缩放
    """
    x0, y0, _, _ = xywh
    J_crop = []

    for item in J:
        new_pts = []
        for x, y in item["points"]:
            nx = (x - x0) * scale
            ny = (y - y0) * scale
            new_pts.append([nx, ny])
        J_crop.append({
            "label": item.get("label", ""),
            "points": new_pts
        })
    return J_crop

def move_shapes(shapes, xywh):
    out = []
    shape = deepcopy(shapes)
    x,y,w,h =xywh
    scale = 1024/max(w,h)
    for sp in shape:
        # 先 shift，再 scale
        new_sp = sp.shift_xy(-x, -y).scale(scale)
        out.append(new_sp.to_dict())
    return out

def labelme_to_internal(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    J = []
    for sh in data['shapes']:
        if sh['shape_type'] != 'polygon':
            continue
        J.append({
            "shapeType": "polygon",
            "label": sh["label"],
            "points": sh["points"]
        })
    return J

def global_shapes_to_cropped(shapes, xywh):
    out = []
    x,y,w,h = xywh
    sx = x
    sy = y
    scale = 1024/max(w,h)

    for sp in shapes:
        pts = sp['points']
        new_pts = []

        for (x, y) in pts:
            # 从全图坐标系 → 裁剪后坐标系
            nx = (x - sx) * scale
            ny = (y - sy) * scale
            new_pts.append([nx, ny])

        new_sp = {
            "label": sp["label"],
            "points": new_pts
        }

        out.append(new_sp)

    return out
def random_color():
    """生成随机颜色，亮一点"""
    return (random.randint(80,255), random.randint(80,255), random.randint(80,255))

def draw_gt_and_pred_on_image(img, gt_shapes, pred_shapes,
                              gt_color=(0,255,0), pred_color=(0,0,255),
                              gt_thickness=2, pred_thickness=3):

    out = img.copy()

    # -------- 画 GT（人工标注） --------
    for item in gt_shapes:
        if isinstance(item, dict):
            pts = np.array(item["points"], dtype=np.int32)
        else:
            pts = np.array(item.points, dtype=np.int32)

        pts = pts.reshape((-1, 1, 2))
        cv2.polylines(out, [pts], isClosed=True, color=gt_color, thickness=gt_thickness)

    # -------- 画 Pred（模型标注） --------
    for item in pred_shapes:
        if isinstance(item, dict):
            pts = np.array(item["points"], dtype=np.int32)
        else:
            pts = np.array(item.points, dtype=np.int32)

        pts = pts.reshape((-1, 1, 2))
        cv2.polylines(out, [pts], isClosed=True, color=pred_color, thickness=pred_thickness)

    return out

def calc_xywh(points):
    if points is None or len(points) == 0:
        return None
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    
    min_x = min(x_coords)
    max_x = max(x_coords)
    min_y = min(y_coords)
    max_y = max(y_coords)
    
    width = max_x - min_x
    height = max_y - min_y
    
    return [min_x, min_y, width, height]


def test_model(
    img_src,
    json_src,
    model_path,
    crop_height=512,
    random_seed=42,
):
    crop_width = crop_height * 2

    if random_seed is not None:
        random.seed(random_seed)
    
    shapes = []
    for ann in AnnBase.from_json(json_src):
        shapes.extend(ann.shapes)
    shapes_bbx = np.array([sp.bbx for sp in shapes])

    if not shapes:
        print('no shapes')
        return

    cc = ColorBGR()
    while True:
        sp_idx = np.random.randint(len(shapes))
        l, t, r, b = shapes_bbx[sp_idx]
        x, y = l - crop_width//2, t - crop_height//2
        bbx_iou = bbx_list_iou_sparse(
            [[x,y,x+crop_width,y+crop_height]], shapes_bbx, 'min')
        within_idx = [r[1] for r in bbx_iou if r[2] == 1]
        if len(within_idx) == 0:
            print('no valid shapes')
            return

        idx_choose = np.random.choice(
            within_idx, np.random.randint(1, min(10,len(within_idx))))
        shapes_manul = [shapes[i].to_dict() for i in idx_choose]
        xywh = [x, y, crop_width, crop_height]
        with ModelLoaderKept.load(model_path) as model:
            print('start')
            start = time.perf_counter()
            shapes_alg = model.get_sim_shapes(img_src,xywh,shapes_manul)
            end = time.perf_counter()
            print('用时： %s' %(end-start))

            show_scale = get_reasonable_scale(M_rectangle('', xywh), 1000)
            with MpImage(img_src) as mpimg:
                bgr = mpimg.read_rect(xywh2ltrb(*xywh), show_scale)

            bgr_manul = bgr.copy()
            for sp in shapes_manul:
                parse_shape(sp).shift_xy(-x, -y).scale(show_scale).draw_on(
                    bgr_manul, cc.get(sp['label'])[0], 4
                )

            bgr_alg = bgr.copy()
            for sp in shapes_alg:
                sp = parse_shape(sp).shift_xy(-x, -y).scale(show_scale)
                sp.draw_on(bgr_alg, cc.get(sp.label)[0], 4)
                l, t, r, b = sp.bbx
                cv2.putText(bgr_alg, str(round(sp.confidence, 2)), ((l+r)//2,(t+b)//2),
                            cv2.FONT_HERSHEY_PLAIN, 1.0, cc.get(sp.label)[0])

            cvshow('manul', bgr_manul, 1)
            cvshow('alg', bgr_alg)

def test_text(img_src, json_src, model_path, promt, label, crop_height=512):
        shapes = []
        for ann in AnnBase.from_json(json_src):
            shapes.extend(ann.shapes)
        shapes_bbx = np.array([sp.bbx for sp in shapes])
        crop_width = crop_height * 2
        cc = ColorBGR()
        while True:
            sp_idx = np.random.randint(len(shapes))
            l, t, r, b = shapes_bbx[sp_idx]
            x, y = l - crop_width//2, t - crop_height//2

            xywh = [x, y, crop_width, crop_height]
            
            with ModelLoaderKept.load(model_path) as model:
                print('start')
                start = time.perf_counter()
                shapes_alg = model.get_shapes_with_text(img_src,xywh, promt, label)
                end = time.perf_counter()
                print('用时： %s' %(end-start))

                show_scale = get_reasonable_scale(M_rectangle('', xywh), 1000)
                with MpImage(img_src) as mpimg:
                    bgr = mpimg.read_rect(xywh2ltrb(*xywh), show_scale)

                bgr_alg = bgr.copy()
                for sp in shapes_alg:
                    parse_shape(sp).shift_xy(-x, -y).scale(show_scale).draw_on(
                                        bgr_alg, cc.get(sp['label'])[0], 4
                                    )

                cvshow('alg', bgr_alg, 1)

if __name__ == '__main__':
    model_src = os.path.dirname(os.path.abspath(__file__))
    json_src = "/tmp/local/ai/2025-12-22/6948d89be4b0454db67cc896/66f079433f12e58f5806684e.json"
    J = json_load(json_src)
    img_src = J.get('imagePath') 
    promt = 'cells'
    label = 'cell'
    #test_model(img_src, json_src, model_path=model_src, crop_height=1024)
    test_text(img_src, json_src,model_path=model_src,promt=promt,label=label)