import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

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
    thresh_hold=0.5,
    score=0.5,
    model_path="/home/xuanyu/palgo/SAM3",
    ann_idx=None,
    sample_n=None,
    random_seed=42,
):

    # 设置随机种子，确保 ann_idx 和 sample_n 的随机选择可复现
    if random_seed is not None:
        random.seed(random_seed)
    
    J=json_load(json_src)

    ann = AnnBase.from_json(J)
    xywh=[]
    if ann_idx is None:
        ann_length = len(ann)
        if ann_length == 0:
            print(f"警告: JSON 中没有存储 shapes (ann_length={ann_length})")
            return
        elif ann_length == 1:
            # 长度为1时，直接取第一个
            ann_idx = 0
            shapes = ann[ann_idx].shapes
        else:
            # 长度大于1时，随机选择直到找到非空的 shapes
            tried_indices = set()
            while len(tried_indices) < ann_length:
                ann_idx = random.randint(0, ann_length - 1)
                if ann_idx in tried_indices:
                    continue
                tried_indices.add(ann_idx)
                shapes = ann[ann_idx].shapes
                if len(shapes) > 0:
                    break
            else:
                ann_idx = 0
                shapes = ann[ann_idx].shapes
    else:
        # 使用传入的 ann_idx
        shapes = ann[ann_idx].shapes
    

    parents = next(iter(ann[ann_idx].parents.values()))[0]
    if parents.shapeType == 'polygon':
        xywh = calc_xywh(parents.points)
    elif parents.shapeType == 'rectangle':
        xywh = parents.xywh
        
    if sample_n is not None and len(shapes) > 0:
        sample_n = min(sample_n, len(shapes))  # 确保不超过 shapes 数量
        shapes = random.sample(shapes, sample_n)
    with ModelLoaderKept.load(model_path) as model:
        rect_img = model.get_inp_img(img_src,xywh) #这个只是为了可视化，没用
        
        model.set_confidence_threshold(thresh_hold) #这个默认是0.5, 这个0.5跟下面那个0.5不一样。  一个是推理之前筛选，一个是推理之后再筛选
        
        J_crop = move_shapes(shapes, xywh) #没用，只是为了可视化

        start = time.perf_counter()
        res = model.get_sim_shapes(img_src,xywh,shapes,score)
        end = time.perf_counter()
        print('用时： %s' %(end-start))
        check = global_shapes_to_cropped(res, xywh) #这一步不需要,只是为了可视化
        combined = draw_gt_and_pred_on_image(rect_img, 
                                        gt_shapes=J_crop, 
                                        pred_shapes=check)

        plt.imshow(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.show()


if __name__ == '__main__':
    json_src = "/tmp/local/ai/2025-12-15/693faf77e4b0454d285eb1d9/66f079433f12e58f58066ba5.json"
    J = json_load(json_src)
    img_src = J.get('imagePath') 
    # xywh = next(iter(J["data"][0]["parents"].values()))[0]["bbx"] #这里的第一个0跟ann_idx应该一致
    # xywh=[100,100,1024,1024]
    # 如果需要指定 ann 索引或采样数量，传 ann_idx / sample_n；未指定则默认 ann[0]、全部 shape
    res = test_model(img_src, json_src, 0.5, 0.5, sample_n=6)

