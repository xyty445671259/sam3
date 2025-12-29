from mpAI.common.utils.image_opt import MpImage
from mpAI.forward.base.interface import ModelBase
import torch
from mpAI.common import *

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model.box_ops import box_xywh_to_cxcywh
from sam3.visualization_utils import draw_box_on_image, normalize_bbox, plot_results
from typing import List, Optional, Tuple, Union
from PIL import Image


def _prepare_backbone_features(backbone_out):
    """Prepare and flatten visual features (same as in MDETR_API model)."""
    backbone_out = backbone_out.copy()
    assert len(backbone_out["backbone_fpn"]) == len(backbone_out["vision_pos_enc"])
    assert len(backbone_out["backbone_fpn"]) >= 3

    feature_maps = backbone_out["backbone_fpn"][-3 :]
    vision_pos_embeds = backbone_out["vision_pos_enc"][-3 :]

    feat_sizes = [(x.shape[-2], x.shape[-1]) for x in vision_pos_embeds]
    # flatten NxCxHxW to HWxNxC
    vision_feats = [x.flatten(2).permute(2, 0, 1) for x in feature_maps]
    vision_pos_embeds = [x.flatten(2).permute(2, 0, 1) for x in vision_pos_embeds]

    return backbone_out, vision_feats, vision_pos_embeds, feat_sizes

def _prep_prompts(point_coords, point_labels, box, mask_logits, normalize_coords, _orig_hw, img_idx=-1):
    unnorm_coords, labels, unnorm_box, mask_input = None, None, None, None
    if point_coords is not None:
        assert (
            point_labels is not None
        ), "point_labels must be supplied if point_coords is supplied."
        unnorm_coords = transform_coords(
            point_coords, normalize=normalize_coords, orig_hw=_orig_hw[img_idx]
        )
        if len(unnorm_coords.shape) == 2:
            unnorm_coords, labels = unnorm_coords[None, ...], labels[None, ...]
    if box is not None:
        unnorm_box = transform_boxes(
            box, normalize=normalize_coords, orig_hw=_orig_hw[img_idx]
        )  # Bx2x2
    if mask_logits is not None:
        if len(mask_logits.shape) == 3:
            mask_input = mask_logits[None, :, :, :]
    return mask_input, unnorm_coords, labels, unnorm_box


def transform_boxes(boxes, normalize=False, orig_hw=None):
    # ---- reshape to (B,2,2) ----
    if boxes.ndim == 1:
        # (4,) → (1,4)
        boxes = boxes[None, :]

    B = boxes.shape[0]
    boxes_reshaped = boxes.reshape(B, 2, 2)  # (B,2,2)

    # ---- use our numpy transform_coords ----
    boxes_transformed = transform_coords(
        boxes_reshaped,
        normalize=normalize,
        orig_hw=orig_hw
    )  # still (B,2,2)

    return boxes_transformed


class Forward_SAM3(ModelBase):
    def init(self):
        self.device = 'cpu'
        prop = torch.cuda.get_device_properties(0)
        if prop.total_memory > 7*(1024**3):
            self.device = 'cuda'
        self.inpsz = 1008
        self.sam3 = build_sam3_image_model(
            device=self.device,
            checkpoint_path=self.path_dict['sam3.pt'],
            load_from_HF=False,
            enable_inst_interactivity=False)
        self.processor = Sam3Processor(
            self.sam3, device=self.device, resolution=self.inpsz, confidence_threshold=0.3)
        self.iou_threshold = 0.5

    def get_inp_img(self, image, xywh):
        '''
            可视化用, 懒得把图扔回qupath
        '''
        x, y, w, h = xywh
        scale = self.inpsz / max(w, h)
        with MpImage(image) as mpimg:
            img = mpimg.read_rect((x, y, x + w, y + h), scale=scale)
        return img       
    
    def get_feature(self, image, xywh):
        '''
        返回图像的特征
        Args:
            image: str, imgpath
            xywh: tuple, roi
        Returns:
            state: dict
            {
                'backbone_out':  {
                    vision_features: tensor
                    vision_pos_enc: tensor
                    backbone_fpn: tensor
                }
                'sam2_backbone_out': None
            }
        '''
        x, y, w, h = xywh
        scale = self.inpsz / max(w, h)
        with MpImage(image) as mpimg:
            img = mpimg.read_rect((x, y, x + w, y + h), scale=scale)   
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        state = self.processor.set_image(gray)
        return state
    
    def predict_bbx(self, state, box_input_xywh):
        '''
            这里的bbx是输入的提示框。最终输出是所有相似的框内物
        '''
        width = state['original_width']
        height = state['original_height']
        box_input_cxcywh = box_xywh_to_cxcywh(torch.tensor(box_input_xywh).view(-1,4))
        norm_boxes_cxcywh = normalize_bbox(box_input_cxcywh, width, height).tolist()
        box_labels = [True] * len(box_input_xywh) #每个bbx都应该是正类，不能是背景类
        for box, label in zip(norm_boxes_cxcywh, box_labels):
                inference_state = self.processor.add_geometric_prompt(
                    state=state, box=box, label=label)
        return  inference_state
    
    def reset_prompts(self, inference_state):
        '''
            重置prompts
        '''
        self.processor.reset_all_prompts(inference_state)
    
    def set_confidence_threshold(self, threshold, state=None):
        '''
            重设置信度,默认0.5
        '''
        return self.processor.set_confidence_threshold(threshold, state)
    
    def from_shape_get_all_shape(self, inp_shapes, state, label, score_threshold=None):
        '''
            根据已有的shape推出所有shape
        '''
        if len(inp_shapes) == 0:
            return []
        inp_shapes = [sp.shift_xy(-state['x'], -state['y']).scale(state['scale'])  for sp in inp_shapes]
        polygon = []
        for lb in label:
            self.reset_prompts(state)
            xywh = []
            for sp in inp_shapes:
                if sp.label == lb:
                    xywh.append(ltrb2xywh(*sp.bbx))
            res = self.predict_bbx(state, xywh)
            for i, mask in enumerate(res['masks']):
                if score_threshold is not None:
                    if res['scores'][i] < score_threshold:
                        continue
                mask = mask.squeeze(0).cpu().numpy()
                binary = (mask.astype(np.uint8)) * 255
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if len(contours) != 0:
                    for cn in contours:
                        polygon.append(M_polygon(lb, cn.reshape(-1, 2), res['scores'][i]))
        if len(label)>1:
            unique_idx = []
            used = set()
            ioumat_poly = ShapeAnalysis.calc_iou_mat(polygon, polygon)
            for i in range(len(polygon)):
                if i in used:
                    continue
                dup = np.where(ioumat_poly[i] > self.iou_threshold)[0]
                if len(dup) == 0:
                    dup = np.array([i])
                else:
                    if i not in dup:
                        dup = np.append(dup, i)
                best = max(dup, key=lambda k: polygon[k].confidence)
                unique_idx.append(best)
                for d in dup:
                    used.add(d)

            filtered_polygons = [polygon[i] for i in unique_idx]
        else:
            filtered_polygons = polygon
        oup = []

        ioumat = ShapeAnalysis.calc_iou_mat(filtered_polygons, inp_shapes)
        for i in range(len(filtered_polygons)):
            if np.max(ioumat[i]) < self.iou_threshold:  # 默认 0.5
                oup.append(
                    filtered_polygons[i]
                    .scale(1/state['scale'])
                    .shift_xy(state['x'], state['y'])
                    .to_dict()
                )
        return oup
        
        
    
    def bbox2mask(self, state, input_bbx):
        '''
            一个框生成一个mask,此处的bbx为xyxy左上右下点。
        '''
        masks, scores, _ = self.sam3.predict_inst(state, point_coords=None, point_labels=None, box=input_bbx[None,:], multimask_output=False)
        return masks, scores
    
    def mix_pred(self, state, input_box, input_point):
        '''
            点框混合
        '''
        input_label = np.array([1]) * len(input_point)
        masks, scores, logits = self.sam3.predict_inst(state,point_coords=input_point,point_labels=input_label,box=input_box, multimask_output=False)
        return masks, scores      
    
    def mask2point(self, masks):
        points = []
        for mask in masks:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            points.append(contours.reshape(-1, 2))
        return points
    
    def point2mask(self, state, input_points):
        '''
            使用 point 生成 mask(每个 point 生成一个 mask)
        '''
        inputs_label = [1] * len(input_points)
        masks, scores, logits = self.sam3.predict_inst(state, point_coords=input_points, point_labels=inputs_label,multimask_output=False)
        sorted_ind = np.argsort(scores)[::-1]
        masks = masks[sorted_ind]
        scores = scores[sorted_ind]
        logits = logits[sorted_ind]
        return masks, scores, logits

    def get_sim_shapes(self, imgpath, xywh, inp_shapes):
        '''
        Args:
            imgpath: 
            xywh: 
            inp_shapes: List[Dict] 

        Returns:
            sim_shapes: List[Dict]
        '''
        if len(inp_shapes) == 0:
            return []
        
        x, y, w, h = xywh
        scale = self.inpsz/max(w,h)
        with MpImage(imgpath) as mpimg:
            img = mpimg.read_rect((x, y, x + w, y + h), scale=scale)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] != gray.shape[1]:
            sz = max(gray.shape[:2])
            tmp = np.zeros((sz, sz), 'u1')
            tmp[:gray.shape[0], :gray.shape[1]] = gray
            gray = tmp

        state = self.processor.set_image(gray)
        inp_shapes = [parse_shape(sp).shift_xy(-x, -y).scale(scale)  for sp in inp_shapes]
        
        # 从 inp_shapes 中提取唯一的 label 列表
        label = list(set([sp.label for sp in inp_shapes]))
        polygon = []
        for lb in label:
            area_list = [sp.area for sp in inp_shapes if sp.label == lb]
            area_thresh = np.min(area_list) * 0.3
            self.reset_prompts(state)
            prmt_xywh = []
            for sp in inp_shapes:
                if sp.label == lb:
                    prmt_xywh.append(ltrb2xywh(*sp.bbx))
            res = self.predict_bbx(state, prmt_xywh)
            for i, mask in enumerate(res['masks']):
                mask = np.uint8(mask.cpu().numpy()[0])
                contours, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cn in contours:
                    sp = M_polygon(lb, cn, res['scores'][i].item())
                    if sp.area > area_thresh:
                        polygon.append(sp)

        if len(label)>1:
            unique_idx = []
            used = set()
            ioumat_poly = ShapeAnalysis.calc_iou_mat(polygon, polygon, 'min')
            for i in range(len(polygon)):
                if i in used:
                    continue
                dup = np.where(ioumat_poly[i] > self.iou_threshold)[0]
                if len(dup) == 0:
                    dup = np.array([i])
                else:
                    if i not in dup:
                        dup = np.append(dup, i)
                best = max(dup, key=lambda k: polygon[k].confidence)
                unique_idx.append(best)
                for d in dup:
                    used.add(d)

            filtered_polygons = [polygon[i] for i in unique_idx]
        else:
            filtered_polygons = polygon
        oup = []

        ioumat = ShapeAnalysis.calc_iou_mat(filtered_polygons, inp_shapes, 'min')
        for i in range(len(filtered_polygons)):
            if np.max(ioumat[i]) < self.iou_threshold:  # 默认 0.5
                oup.append(
                    filtered_polygons[i]
                    .scale(1/scale)
                    .shift_xy(x, y)
                    .to_dict()
                )

        count = {}
        for sp in oup:
            count.setdefault(sp['label'], 0)
            count[sp['label']] += 1
        print(count, flush=True)
        return oup
    
    
    def get_shapes_with_text(self, imgpath, xywh, text_prompt, label):
        '''
        Args:
            imgpath: 
            xywh
            prompt
        Returns:
            shapes: List[Dict]
        '''
        x, y, w, h = xywh
        scale = self.inpsz/max(w,h)
        with MpImage(imgpath) as mpimg:
            img = mpimg.read_rect((x, y, x + w, y + h), scale=scale)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != rgb.shape[1]:
            sz = max(rgb.shape[:2])
            tmp = np.zeros((sz, sz, 3), dtype='u1')  
            tmp[:rgb.shape[0], :rgb.shape[1], :] = rgb
            rgb = tmp
        pil_image = Image.fromarray(rgb)
        state = self.processor.set_image(pil_image)
        res = self.processor.set_text_prompt(state=state, prompt=text_prompt)
        polygon = []
        for i, mask in enumerate(res['masks']):
            mask_np = mask.cpu().numpy()[0] # 浮点数
            binary_mask = ((mask_np > 0.5) * 255).astype(np.uint8)
            contours, _ = cv2.findContours(
                binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cn in contours:
                sp = M_polygon(label, cn, res['scores'][i].item())
                polygon.append(sp)
                
        oup = []
        for i in range(len(polygon)):
                oup.append(
                    polygon[i]
                    .scale(1/scale)
                    .shift_xy(x, y)
                    .to_dict()
                )

        count = {}
        for sp in oup:
            count.setdefault(sp['label'], 0)
            count[sp['label']] += 1
        print(count, flush=True)
        return oup