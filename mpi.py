import os
import sys
from pathlib import Path

import time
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
from PIL import Image
from src.forward import point2mask

img_src = "/home/xuanyu/图片/wechat_2025-12-09_100403_696.png"
img_cv = cv2.imread(img_src)
image0 = Image.open(img_src)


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

def draw_polygons_on_image(img, J, color=(255, 0, 0), thickness=2):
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
def shift_points(J, dx=12, dy=30):
    """
    对 J 中所有 shape 的 points 做平移
    dx: x方向偏移
    dy: y方向偏移
    """
    for shape in J:
        shape["points"] = [[x + dx, y + dy] for x, y in shape["points"]]
    return J

xywh = [0,0,1207,790]
J=[
    {
      "shapeType" : "polygon",
      "label": "kg1",
      "points": [
        [
          49.0,
          264.5
        ],
        [
          77.0,
          238.5
        ],
        [
          124.0,
          209.5
        ],
        [
          185.0,
          217.5
        ],
        [
          226.0,
          253.5
        ],
        [
          226.0,
          290.5
        ],
        [
          227.0,
          336.5
        ],
        [
          207.0,
          375.5
        ],
        [
          161.0,
          387.5
        ],
        [
          103.0,
          382.5
        ],
        [
          73.0,
          377.5
        ],
        [
          44.0,
          361.5
        ],
        [
          46.0,
          331.5
        ],
        [
          44.0,
          290.5
        ]
      ],
    }       
]
# J=[
#     {
#       "id" : "65423674961b07495c628a09",
#       "algId" : "643969c97be3c409452c4c6e",
#       "shapeType" : "polygon",
#       "label": "kg1",
#       "points": [
#         [
#           49.0,
#           264.5
#         ],
#         [
#           77.0,
#           238.5
#         ],
#         [
#           124.0,
#           209.5
#         ],
#         [
#           185.0,
#           217.5
#         ],
#         [
#           226.0,
#           253.5
#         ],
#         [
#           226.0,
#           290.5
#         ],
#         [
#           227.0,
#           336.5
#         ],
#         [
#           207.0,
#           375.5
#         ],
#         [
#           161.0,
#           387.5
#         ],
#         [
#           103.0,
#           382.5
#         ],
#         [
#           73.0,
#           377.5
#         ],
#         [
#           44.0,
#           361.5
#         ],
#         [
#           46.0,
#           331.5
#         ],
#         [
#           44.0,
#           290.5
#         ]
#       ],
#       "confidence" : 0.0,
#       "consistency" : 0.0,
#       "area" : 340949.0
#     },
#     {
#       "id" : "65423674961b07495c628a09",
#       "algId" : "643969c97be3c409452c4c6e",
#       "shapeType" : "polygon",
#       "label": "kg1",
#       "points": [
#         [
#           36.0,
#           421.5
#         ],
#         [
#           58.0,
#           392.5
#         ],
#         [
#           93.0,
#           387.5
#         ],
#         [
#           160.0,
#           401.5
#         ],
#         [
#           192.0,
#           421.5
#         ],
#         [
#           202.0,
#           462.5
#         ],
#         [
#           192.0,
#           507.5
#         ],
#         [
#           171.0,
#           553.5
#         ],
#         [
#           145.0,
#           577.5
#         ],
#         [
#           105.0,
#           586.5
#         ],
#         [
#           55.0,
#           575.5
#         ],
#         [
#           26.0,
#           554.5
#         ],
#         [
#           10.0,
#           524.5
#         ],
#         [
#           7.0,
#           480.5
#         ],
#         [
#           18.0,
#           435.5
#         ]
#       ],
#       "confidence" : 0.0,
#       "consistency" : 0.0,
#       "area" : 340949.0
#     },
#     {
#       "id" : "65423674961b07495c628a09",
#       "algId" : "643969c97be3c409452c4c6e",
#       "shapeType" : "polygon",
#       "label": "kt1",
#       "points": [
#         [
#           758.0,
#           684.5
#         ],
#         [
#           767.0,
#           665.5
#         ],
#         [
#           784.0,
#           651.5
#         ],
#         [
#           803.0,
#           657.5
#         ],
#         [
#           798.0,
#           677.5
#         ],
#         [
#           799.0,
#           711.5
#         ],
#         [
#           794.0,
#           730.5
#         ],
#         [
#           780.0,
#           737.5
#         ],
#         [
#           750.0,
#           723.5
#         ],
#         [
#           751.0,
#           699.5
#         ]
#       ],
#       "confidence" : 0.0,
#       "consistency" : 0.0,
#       "area" : 340949.0
#     },
#     {
#       "id" : "65423674961b07495c628a09",
#       "algId" : "643969c97be3c409452c4c6e",
#       "shapeType" : "polygon",
#       "label": "kt1",
#       "points": [
#         [
#           851.0,
#           569.5
#         ],
#         [
#           849.0,
#           549.5
#         ],
#         [
#           834.0,
#           531.5
#         ],
#         [
#           812.0,
#           538.5
#         ],
#         [
#           800.0,
#           565.5
#         ],
#         [
#           795.0,
#           587.5
#         ],
#         [
#           811.0,
#           600.5
#         ],
#         [
#           829.0,
#           604.5
#         ],
#         [
#           844.0,
#           590.5
#         ]
#       ],
#       "confidence" : 0.0,
#       "consistency" : 0.0,
#       "area" : 340949.0
#     }           
# ]

import cv2      
with ModelLoaderKept.load('/home/xuanyu/palgo/SAM3') as model:
        state = model.get_feature(img_src,xywh)
        result = draw_polygons_on_image(img_cv, J)
        plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.show()
        input_point = np.array([[120, 215], [120,415]])
        input_bbx = [[45,100,100,50]] #用于1
        ann = AnnBase(J)
        shapes = ann.shapes
        label = ['kg1']
        res = model.from_shape_get_all_shape(shapes, state,label, 0.5)
        img_with_contours = draw_contours(img_cv, res)
        plt.imshow(img_with_contours[..., ::-1])  # 如果是BGR，需要变RGB
        plt.show()
        #1. bbx推理
        # inference_res = model.predict_bbx(state,input_bbx)
        # plot_results(state['img'], res)
        # plt.show()
        
        #2.points推理
        # start = time.perf_counter()
        # masks,scores,logits = model.point2mask(state, input_point)
        # end = time.perf_counter()
        # print('程序运行时间为: %s Seconds'%(end-start))
        # show_masks(state['img'], masks, scores, point_coords=input_point, borders=True)
        #3.bbx转mask
        # bbx = np.array([55,95,135,225]) #x1y1x2y2
        # masks, scores = model.bbox2mask(state, bbx)
        # show_masks(state['img'], masks, scores, box_coords=bbx)
        # points = model.mask2point(masks)
        
        #4.点框混合提示
        # masks, scores = model.mix_pred(state,bbx,input_point)
        # show_masks(state['img'], masks, scores, box_coords=bbx, point_coords=input_point, borders=True)
        
        