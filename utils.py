import cv2
import numpy as np
import os

def compute_iou(box1, box2):
    x1, y1, x2, y2 = box1
    x1b, y1b, x2b, y2b = box2
    inter_x1 = max(x1, x1b)
    inter_y1 = max(y1, y1b)
    inter_x2 = min(x2, x2b)
    inter_y2 = min(y2, y2b)
    inter_area = max(0, inter_x2 - inter_x1 + 1) * max(0, inter_y2 - inter_y1 + 1)
    area1 = (x2 - x1 + 1) * (y2 - y1 + 1)
    area2 = (x2b - x1b + 1) * (y2b - y1b + 1)
    union = area1 + area2 - inter_area
    return inter_area / union if union > 0 else 0

def non_max_suppression(detections, iou_threshold=0.4, label_priority=None):
    dets = sorted(detections, key=lambda x: x[5], reverse=True)
    final = []
    while dets:
        best = dets.pop(0)
        overlaps = [d for d in dets if compute_iou(best[:4], d[:4]) >= iou_threshold]
        group = [best] + overlaps
        if label_priority:
            group.sort(key=lambda d: (
                label_priority.index(d[4]) if d[4] in label_priority else float('inf'),
                -d[5]
            ))
        chosen = group[0]
        final.append(chosen)
        dets = [d for d in dets if compute_iou(d[:4], chosen[:4]) < iou_threshold]
    return final

def classify_edge_position(xc, yc, W, H, margin_ratio=0.2):
    mx, my = W * margin_ratio, H * margin_ratio
    if yc < my:
        return 'top'
    if yc > H - my:
        return 'bottom'
    if xc < mx:
        return 'left'
    if xc > W - mx:
        return 'right'
    return 'center'

def select_relevant_line(position, lines_with_orientation):
    if position in ('top', 'bottom', 'center'):
        horiz = [(idx, box) for idx, box, ori, hp, vp in lines_with_orientation if ori == 'horizontal']
        if not horiz:
            return None, None
        stats = []
        for idx, box in horiz:
            x1, y1, x2, y2 = box
            yc = (y1 + y2) // 2
            stats.append((yc, idx, box))
        stats.sort(key=lambda x: x[0], reverse=True)
        return stats[0][2], stats[0][1]
    if position in ('left', 'right'):
        vert = [(idx, box) for idx, box, ori, hp, vp in lines_with_orientation if ori == 'vertical']
        if not vert:
            return None, None
        stats = []
        for idx, box in vert:
            x1, y1, x2, y2 = box
            xc = (x1 + x2) // 2
            stats.append((xc, idx, box))
        stats.sort(key=lambda x: x[0], reverse=(position == 'left'))
        return stats[0][2], stats[0][1]
    return None, None

def point_side(line, pt):
    x1, y1, x2, y2 = line
    px, py = pt
    if abs(y2 - y1) > abs(x2 - x1):
        return 'bottom' if py > (y1 + y2) / 2 else 'top'
    else:
        return 'right' if px > (x1 + x2) / 2 else 'left'