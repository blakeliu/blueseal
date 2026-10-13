import argparse
import json
import os
import os.path as osp
import random
import typing as T
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm
from ultralytics.data.utils import polygons2masks
from ultralytics.utils import ops


def seed_everything(seed=1234):
    random.seed(seed)
    np.random.seed(seed)


seed_everything(1234)


def train_test_split(files, test_size=0.2, random_state=1234):
    rng = random.Random(random_state)
    shuffled = list(files)
    rng.shuffle(shuffled)
    split_idx = int(len(shuffled) * (1.0 - test_size))
    return shuffled[:split_idx], shuffled[split_idx:]


def get_img_files(img_dir: Path) -> list[str]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    return sorted([str(p) for p in Path(img_dir).rglob("*") if p.suffix.lower() in exts])


def check_convex_hull(ps: np.ndarray, min_area: float = 7.0) -> bool:
    if len(ps) < 2:
        return False
    if ps.shape == (2, 2):
        w = abs(ps[1][0] - ps[0][0])
        h = abs(ps[1][1] - ps[0][1])
        return (w * h) >= min_area and w >= 2 and h >= 2
    if len(ps) < 3:
        return False
    try:
        area = cv2.contourArea(ps.astype(np.float32))
        return area >= min_area
    except Exception:
        return False


def color_to_image(masks, img):
    return img


def draw_lableme_shapes(img, shapes, label_name_to_value):
    return img


def draw_lds(image: np.ndarray, lds: np.ndarray):
    for i, (x, y) in enumerate(lds):
        cv2.circle(image, (x, y), radius=2, color=(0, 255, 0), thickness=-1)

        cv2.putText(image, str(i), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return image


def get_mask_with_lds(shape: list[int], points: np.ndarray):
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [points], (255, 255, 255))
    return mask


class Masker:
    @staticmethod
    def _gen_mask_from_lds(lds_list: np.ndarray, shape: list[int]):
        final = np.zeros(shape, dtype=np.uint8)
        for lds in lds_list:
            m = get_mask_with_lds(shape, lds)
            final = cv2.bitwise_or(final, m)
        final = final.astype(np.bool_).astype(np.uint8)
        return final * 255

    @staticmethod
    def mask_face_eye_mouth_front(img: np.ndarray, lds: np.ndarray):
        shape = img.shape

        # mouth
        offset = abs((lds[87][1] - lds[60][1]) // 2)
        mouth_down_lds = lds[59:62]
        mouth_down_lds[:, 1] += offset
        mouth_lds = (
            np.array([lds[56][0] - offset, lds[56][1]]),
            np.array([lds[57][0] - offset, lds[57][1]]),
            np.array([lds[58][0] - offset, lds[58][1] + offset]),
            mouth_down_lds,
            np.array([lds[62][0] + offset, lds[62][1] + offset]),
            np.array([lds[63][0] + offset, lds[63][1]]),
            np.array([lds[64][0] + offset, lds[64][1]]),
            lds[53],
        )
        mouth_lds = np.vstack(mouth_lds)

        # left_lds
        offset = abs((lds[68][1] - lds[40][1]) // 2)
        eye_up_lds = lds[[66, 67, 68, 69, 70]]
        eye_up_lds[:, 1] -= offset
        eye_down_lds = lds[[66, 73, 72, 71, 70]]
        left_lds = np.vstack((eye_up_lds, eye_down_lds[::-1]))

        # right_lds
        offset = abs((lds[77][1] - lds[48][1]) // 2)
        eye_up_lds = lds[[75, 76, 77, 78, 79]]
        eye_up_lds[:, 1] -= offset
        eye_down_lds = lds[[75, 82, 81, 80, 79]]
        right_lds = np.vstack((eye_up_lds, eye_down_lds[::-1]))

        mask = Masker._gen_mask_from_lds((mouth_lds, left_lds, right_lds), img.shape)
        mask = ~mask
        mask_img = cv2.add(
            img,
            np.zeros(shape, dtype=np.uint8),
            mask=mask[:, :, 0],
        )
        return mask_img

    @staticmethod
    def mask_face_eye_front(img: np.ndarray, lds: np.ndarray):
        shape = img.shape

        # left_lds
        eye_up_lds = lds[[33, 41, 40, 39, 38]]
        eye_down_lds = lds[[66, 73, 72, 71, 70]]
        left_lds = np.vstack((eye_up_lds, eye_down_lds[::-1]))

        # right_lds
        eye_up_lds = lds[[50, 49, 48, 47, 46]]
        eye_down_lds = lds[[75, 82, 81, 80, 79]]
        right_lds = np.vstack((eye_up_lds, eye_down_lds[::-1]))

        mask = Masker._gen_mask_from_lds((left_lds, right_lds), img.shape)
        mask = ~mask
        mask_img = cv2.add(
            img,
            np.zeros(shape, dtype=np.uint8),
            mask=mask[:, :, 0],
        )
        return mask_img


colors_list = [
    [0, 0, 0],
    [0, 255, 0],
    [81, 243, 218],
    [252, 119, 61],
    [192, 237, 215],
    [83, 201, 95],
    [96, 126, 4],
    [144, 3, 190],
    [104, 111, 5],
    [156, 226, 149],
    [247, 232, 203],
    [218, 159, 173],
    [98, 119, 254],
    [69, 210, 136],
    [212, 92, 44],
    [125, 170, 135],
    [120, 88, 54],
    [37, 31, 174],
    [25, 118, 98],
    [77, 10, 58],
    [250, 139, 146],
    [19, 245, 33],
    [66, 47, 72],
    [169, 240, 248],
    [164, 113, 99],
    [24, 100, 221],
    [6, 247, 155],
    [79, 170, 93],
    [243, 186, 164],
    [230, 27, 157],
    [185, 126, 86],
    [167, 235, 42],
    [66, 245, 72],
]


def load_json(load_path: str, encoding: str = "utf-8"):
    """
    Loads json formatted data (given as "data") from load_path
    Encoding type can be specified with 'encoding' argument

    Example inputs:
        load_path: "dirname/coco.json"
    """
    # read from path
    try:
        with open(load_path, encoding=encoding) as json_file:
            data = json.load(json_file)
        return data
    except FileExistsError:
        print(f"{load_path} not existed!")
        return None
    except json.JSONDecodeError:
        print(f"{load_path} content is empty!")
        return None


def detect_face_box(img: np.ndarray):
    return None, None


def crop_shapes_by_face_box(shapes: list[dict], face_box):
    return shapes


def predict_img_face_box(
    img: np.ndarray,
    score_threshold: float = 0.5,
    nms_threshold: float = 0.4,
):
    return None


def get_face_box(landmarks: np.ndarray):
    min_x = landmarks[:, 0].min()
    min_y = landmarks[:, 1].min()
    max_x = landmarks[:, 0].max()
    max_y = landmarks[:, 1].max()
    return (min_x, min_y, max_x, max_y)


def draw_vis_seg(mask: np.ndarray, label_map: dict):
    h, w = mask.shape[0:2]
    color_seg = np.zeros((h, w, 3), dtype=np.uint8)
    for label, name in label_map.items():
        select_idxs: np.ndarray = mask == label
        if select_idxs.astype(np.int32).sum() > 0:
            color_seg[select_idxs, :] = colors_list[label]
    color_seg = color_seg[..., ::-1]  # rgb to bgr
    return color_seg


def draw_vis_box(img: np.ndarray, ploygons: np.ndarray, norm: bool = True):
    h, w = img.shape[0:2]
    for box in ploygons:
        if norm:
            box[0::2] *= w
            box[1::2] *= h
        box = ops.xywh2xyxy(box)
        img = cv2.rectangle(
            img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 2
        )
    return img


shows_map = {
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    7: 7,
}


def check_mask_pixels_nums(mask: np.ndarray, threhold: int = 7):
    num = mask.astype(np.bool_).astype(np.uint8).sum()
    if num > threhold:
        return True
    return False


def resize_img_keep_ratio(img, target_size, value: int | list[int], interpolation=cv2.INTER_AREA):
    old_size = img.shape[:2]
    ratio = min(target_size[0] / old_size[0], target_size[1] / old_size[1])
    new_size = tuple(int(dim * ratio) for dim in old_size)
    resized_img = cv2.resize(img, (new_size[1], new_size[0]), interpolation=interpolation)
    pad_w = target_size[1] - new_size[1]
    pad_h = target_size[0] - new_size[0]
    top = bottom = pad_h // 2
    left = right = pad_w // 2
    if pad_h > 0:
        bottom += pad_h % 2
    if pad_w > 0:
        right += pad_w % 2
    img_new = cv2.copyMakeBorder(
        resized_img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=value
    )
    return img_new


def get_crops_xy(
    image_shape: list[int],
    crop_x: int,
    crop_y: int,
    overlap_x: int = 5,
    overlap_y: int = 5,
):
    h_img, w_img = image_shape
    y_stride, x_stride = crop_y - overlap_y, crop_x - overlap_x

    y_steps = max(h_img - crop_y + y_stride - 1, 0) // y_stride + 1
    x_steps = max(w_img - crop_x + x_stride - 1, 0) // x_stride + 1

    data_all_crops = []
    for y_idx in range(y_steps):
        for x_idx in range(x_steps):
            y1 = y_idx * y_stride
            x1 = x_idx * x_stride
            y2 = min(y1 + crop_y - 1, h_img - 1)
            x2 = min(x1 + crop_x - 1, w_img - 1)
            y1 = max(y2 - crop_y + 1, 0)
            x1 = max(x2 - crop_x + 1, 0)
            data_all_crops.append((x1, y1, x2, y2))
    return data_all_crops


def normalize_crop_size(crop_size: list[int]) -> list[int]:
    if crop_size:
        if len(crop_size) == 1:
            return [crop_size[0], crop_size[0]]
        return crop_size[0:2]
    return []


def normalize_overlap_size(crop_size: list[int], overlap_size: list[int]) -> list[int]:
    if not crop_size:
        return []
    if overlap_size:
        if len(overlap_size) == 1:
            overlap_size = [overlap_size[0], overlap_size[0]]
        else:
            overlap_size = overlap_size[0:2]
    else:
        overlap_size = [5, 5]

    overlap_h = min(max(int(overlap_size[0]), 0), max(crop_size[0] - 1, 0))
    overlap_w = min(max(int(overlap_size[1]), 0), max(crop_size[1] - 1, 0))
    return [overlap_h, overlap_w]


def normalize_resize_size(resize: list[int]) -> list[int]:
    if resize:
        if len(resize) == 1:
            return [resize[0], resize[0]]
        return resize[0:2]
    return []


def get_resize_transform(image_shape: tuple[int, int], target_size: list[int]):
    old_h, old_w = image_shape
    ratio = min(target_size[0] / old_h, target_size[1] / old_w)
    new_h = int(old_h * ratio)
    new_w = int(old_w * ratio)
    pad_w = target_size[1] - new_w
    pad_h = target_size[0] - new_h
    top = pad_h // 2
    left = pad_w // 2
    return ratio, left, top


def masks_from_norm_polygons(ploygons: list[np.ndarray], h: int, w: int, norm: bool = True):
    segments = []
    if norm:
        for pg in ploygons:
            pg[:, 0] *= w
            pg[:, 1] *= h
            segments.append(pg)
    else:
        segments = ploygons
    segments = np.stack(ops.resample_segments(segments, n=1000), axis=0)
    approx_masks = polygons2masks((h, w), segments, color=1)
    last = np.zeros((h, w), dtype=np.uint8)
    for m in approx_masks:
        last = cv2.bitwise_or(last, m)
    return last.astype(np.uint8)


def find_mask_polygons(mask: np.ndarray, type: str = "rectangle"):
    h, w = mask.shape[0:2]
    mask[mask > 0.0] = 255
    mask[mask <= 0.0] = 0
    mask = mask.astype(np.uint8)
    _contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = []
    for c in _contours:
        try:
            area = cv2.contourArea(c)
        except Exception:
            continue
        if c.shape[0] < 4 and area < 4:
            continue
        contours.append(c)
    contours = [np.squeeze(c).astype(np.float32) for c in contours]

    def norm_seg_coord(c):
        c[:, 0] /= w
        c[:, 1] /= h
        return c

    def norm_box_coord(c: np.ndarray):
        box = ops.xyxy2xywh(np.array([c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()]))
        if box[2] <= 4:
            box[2] = 4
        if box[3] <= 4:
            box[3] = 4
        # box[0::2] /= w
        # box[1::2] /= h
        # return box
        return ops.xywh2xyxy(box)

    if type == "polygon":
        # contours = list(map(norm_seg_coord, contours))
        pass
    elif type == "rectangle":
        contours = list(map(norm_box_coord, contours))

    return contours


def clip_points(points: np.ndarray, box: list):
    x1, y1, x2, y2 = box
    # 截断点的坐标
    clipped_points = np.clip(points, [x1, y1], [x2, y2])
    # 去重
    clipped_points = np.unique(clipped_points, axis=0)
    return clipped_points


def darw_norm_polygons(ploygons: list[np.ndarray], img: np.ndarray):
    h, w = img.shape[0:2]
    for pg in ploygons:
        pg[:, 0] *= w
        pg[:, 1] *= h
        for p in pg:
            cv2.circle(img, (int(p[0]), int(p[1])), 1, (0, 0, 255), -1)


def find_shapes_ploygons(shapes: list[dict], roi_w: int, roi_h: int, roi_corrd: np.ndarray):
    """_summary_

    Args:
        shapes (T.List[T.Dict]): _description_
        roi_w (int): _description_
        roi_h (int): _description_
        roi_corrd (np.ndarray): x1y1x2y2
    """
    norm_coord_list = []

    for s in shapes:
        shape_type = s["shape_type"]
        if shape_type == "rectangle":
            ps = np.asarray(s["points"]).astype(np.float32)
            assert ps.shape == (2, 2)
            # x0 y0
            # x1 y1
            ps = ps[np.argsort(ps[:, 0])]
            ps = clip_points(ps, roi_corrd)
            if not check_convex_hull(ps, 7):
                continue
            ps[:, 0] -= roi_corrd[0]
            ps[:, 1] -= roi_corrd[1]
            ps[:, 0] = np.clip(ps[:, 0], 0, roi_w - 1)
            ps[:, 1] = np.clip(ps[:, 1], 0, roi_h - 1)

            pw = ps[1][0] - ps[0][0] + 1
            ph = ps[1][1] - ps[0][1] + 1
            x_center = ps[0][0] + pw / 2
            y_center = ps[0][1] + ph / 2
            norm_xywh = [x_center / roi_w, y_center / roi_h, pw / roi_w, ph / roi_h]
            norm_coord_list.append(norm_xywh)
        elif shape_type == "polygon":
            ps = np.asarray(s["points"]).astype(np.float32)
            # x0 y0
            # x1 y1
            # .....
            ps = clip_points(ps, roi_corrd)
            if not check_convex_hull(ps, 5):
                continue
            ps[:, 0] -= roi_corrd[0]
            ps[:, 1] -= roi_corrd[1]
            ps[:, 0] = np.clip(ps[:, 0], 0, roi_w - 1)
            ps[:, 1] = np.clip(ps[:, 1], 0, roi_h - 1)
            ps[:, 0] /= roi_w
            ps[:, 1] /= roi_h
            norm_coord_list.append(ps)
    return norm_coord_list


def normalize_shape_type(shape: dict) -> dict | None:
    shape = {
        "label": shape["label"],
        "group_id": shape.get("group_id"),
        "shape_type": shape["shape_type"],
        "points": np.asarray(shape["points"], dtype=np.float32).tolist(),
    }
    if shape["shape_type"] == "circle":
        (cx, cy), (x1, y1) = shape["points"]
        r = np.linalg.norm(np.array([x1 - cx, y1 - cy]))
        angles = np.linspace(0, 2 * np.pi, 50 * (int(r) + 1))
        x = cx + r * np.cos(angles)
        y = cy + r * np.sin(angles)
        points = np.rint(np.append(x, y).reshape(-1, 2, order="F"))
        _, index = np.unique(points, return_index=True, axis=0)
        shape["points"] = points[np.sort(index)].tolist()
        shape["shape_type"] = "polygon"
    elif shape["shape_type"] == "line":
        (x1, y1), (x2, y2) = shape["points"]
        shape["points"] = [
            [x1, y1],
            [x2, y2],
            [x2 + 1e-3, y2 + 1e-3],
            [x1 + 1e-3, y1 + 1e-3],
        ]
        shape["shape_type"] = "polygon"
    elif shape["shape_type"] == "point":
        (x1, y1) = shape["points"][0]
        shape["points"] = [[x1, y1], [x1 + 1, y1 + 1]]
        shape["shape_type"] = "rectangle"
    if shape["shape_type"] not in {"rectangle", "polygon"}:
        return None
    return shape


def filter_shapes_by_task(
    shapes: list[dict],
    category_labels: list[str],
    task_type: str,
) -> list[dict]:
    filtered_shapes = []
    for shape in shapes:
        if shape["label"] not in category_labels:
            continue
        normalized_shape = normalize_shape_type(shape)
        if normalized_shape is None:
            continue
        if normalized_shape["shape_type"] != task_type:
            continue
        filtered_shapes.append(normalized_shape)
    return filtered_shapes


def resize_shapes(shapes: list[dict], ratio: float, pad_left: int, pad_top: int) -> list[dict]:
    resized_shapes = []
    for shape in shapes:
        points = np.asarray(shape["points"], dtype=np.float32).copy()
        points[:, 0] = points[:, 0] * ratio + pad_left
        points[:, 1] = points[:, 1] * ratio + pad_top
        resized_shapes.append(
            {
                "label": shape["label"],
                "group_id": shape.get("group_id"),
                "shape_type": shape["shape_type"],
                "points": points.tolist(),
            }
        )
    return resized_shapes


def crop_image_by_face_box(
    img: np.ndarray, face_box: tuple[int, int, int, int] | None
) -> np.ndarray:
    if face_box is None:
        return img
    x1, y1, x2, y2 = face_box
    return img[y1 : y2 + 1, x1 : x2 + 1]


def crop_mask_by_face_box(
    mask: np.ndarray | None, face_box: tuple[int, int, int, int] | None
) -> np.ndarray | None:
    if mask is None or face_box is None:
        return mask
    x1, y1, x2, y2 = face_box
    return mask[y1 : y2 + 1, x1 : x2 + 1]


def get_output_crops(
    image_shape: tuple[int, int], crop_size: list[int], overlap_size: list[int]
) -> list[tuple[int, int, int, int]]:
    if crop_size:
        return get_crops_xy(
            image_shape,
            crop_size[0],
            crop_size[1],
            overlap_size[0],
            overlap_size[1],
        )
    h_img, w_img = image_shape
    return [(0, 0, w_img - 1, h_img - 1)]


def get_slice_name(img_stem: str, roi: tuple[int, int, int, int], use_crop: bool) -> str:
    x1, y1, x2, y2 = roi
    if not use_crop:
        return img_stem
    return f"{img_stem}_{x1}_{y1}_{x2}_{y2}"


def build_pair_shapes(mask: np.ndarray, category_label: str, task_type: str) -> list[dict]:
    polygons = find_mask_polygons(mask.astype(np.bool_).astype(np.uint8), task_type)
    shapes = []
    for polygon in polygons:
        if task_type == "rectangle":
            points = polygon.reshape((2, 2)).tolist()
        else:
            points = polygon.tolist()
        shapes.append(
            {
                "label": category_label,
                "group_id": None,
                "shape_type": task_type,
                "points": points,
            }
        )
    return shapes


def write_yolo_annotations(
    annotation_path: str,
    task_type: str,
    category_labels: list[str],
    shapes: list[dict],
    roi: tuple[int, int, int, int],
):
    x1, y1, x2, y2 = roi
    roi_w = x2 - x1 + 1
    roi_h = y2 - y1 + 1
    roi_coord = np.array([x1, y1, x2, y2])
    serialized_annotations = []
    lines = []
    for shape in shapes:
        norm_annotations = find_shapes_ploygons([shape], roi_w, roi_h, roi_coord)
        if len(norm_annotations) == 0:
            continue
        norm_ann = norm_annotations[0]
        category_id = category_labels.index(shape["label"])
        if task_type == "rectangle":
            line = str(category_id) + " " + " ".join([str(value) for value in norm_ann])
        else:
            flat_points = np.asarray(norm_ann, dtype=np.float32).reshape(-1).tolist()
            line = str(category_id) + " " + " ".join([f"{value:.5f}" for value in flat_points])
        lines.append(line)
        serialized_annotations.append(norm_ann)
    if len(serialized_annotations) == 0:
        return [], False
    with open(annotation_path, "w") as outfile:
        outfile.write("\n".join(lines) + "\n")
    return serialized_annotations, True


def export_sample(
    img: np.ndarray,
    shapes: list[dict],
    img_name: str,
    img_suffix: str,
    save_img_dir: str,
    save_seg_dir: str,
    seg_vis_dir: str,
    category_labels: list[str],
    task_type: str,
    crop_size: list[int],
    overlap_size: list[int],
):
    use_crop = len(crop_size) > 0
    crops = get_output_crops(img.shape[0:2], crop_size, overlap_size)

    for roi in crops:
        x1, y1, x2, y2 = roi
        crop_img = img[y1 : y2 + 1, x1 : x2 + 1]
        if crop_img.size == 0:
            continue
        img_stem = get_slice_name(img_name, roi, use_crop)
        yolo_annotation_path = osp.join(save_seg_dir, img_stem + ".txt")
        norm_annotations, has_annotations = write_yolo_annotations(
            yolo_annotation_path,
            task_type,
            category_labels,
            shapes,
            roi,
        )
        if not has_annotations:
            continue

        new_img_file = Path(save_img_dir) / f"{img_stem}{img_suffix}"
        cv2.imwrite(str(new_img_file), crop_img)

        if osp.exists(seg_vis_dir):
            if task_type == "rectangle":
                vis_img = draw_vis_box(np.copy(crop_img), np.array(norm_annotations), norm=True)
            else:
                vis_mask = masks_from_norm_polygons(
                    norm_annotations, crop_img.shape[0], crop_img.shape[1]
                )
                vis_img = color_to_image([draw_vis_seg(vis_mask, shows_map)], crop_img)
            cv2.imwrite(osp.join(seg_vis_dir, img_stem + ".jpg"), vis_img)


def prepare_labelme_image_and_shapes(
    img_file: str,
    shapes: list[dict],
    resize: list[int],
    mask_face_fn: T.Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
):
    img = cv2.imread(img_file, cv2.IMREAD_COLOR)
    if img is None:
        return None, None

    face_box, face_kps = detect_face_box(img)
    if mask_face_fn is not None and face_kps is not None:
        img = mask_face_fn(img, face_kps)

    img = crop_image_by_face_box(img, face_box)
    shapes = crop_shapes_by_face_box(shapes, face_box)
    if len(shapes) == 0:
        return None, None

    if resize:
        ratio, pad_left, pad_top = get_resize_transform(img.shape[0:2], resize)
        img = resize_img_keep_ratio(img, resize, value=[0, 0, 0], interpolation=cv2.INTER_AREA)
        shapes = resize_shapes(shapes, ratio, pad_left, pad_top)

    return img, shapes


def prepare_pair_image_and_shapes(
    img_file: str,
    mask: np.ndarray,
    resize: list[int],
    category_label: str,
    task_type: str,
    mask_face_fn: T.Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
):
    img = cv2.imread(img_file, cv2.IMREAD_COLOR)
    if img is None:
        return None, None

    face_box, face_kps = detect_face_box(img)
    if mask_face_fn is not None and face_kps is not None:
        img = mask_face_fn(img, face_kps)

    input_img = crop_image_by_face_box(img, face_box)
    input_mask = crop_mask_by_face_box(mask, face_box)
    if input_mask is None or not check_mask_pixels_nums(input_mask, 1):
        return None, None

    if resize:
        input_img = resize_img_keep_ratio(
            input_img, resize, value=[0, 0, 0], interpolation=cv2.INTER_AREA
        )
        input_mask = resize_img_keep_ratio(
            input_mask, resize, value=0, interpolation=cv2.INTER_NEAREST
        )

    shapes = build_pair_shapes(input_mask, category_label, task_type)
    if len(shapes) == 0:
        return None, None
    return input_img, shapes


def process_pair_files(
    img_files,
    mask_dir,
    resize,
    crop_size,
    overlap_size,
    save_img_dir,
    save_seg_dir,
    seg_vis_dir,
    coco_category_list: list = None,
    category_labels: list[str] = [],
    task_type: str = "rectangle",
    prefix: str = "",
    mask: bool = False,
):
    os.makedirs(save_img_dir, exist_ok=True)
    os.makedirs(save_seg_dir, exist_ok=True)
    os.makedirs(seg_vis_dir, exist_ok=True)
    resize = normalize_resize_size(resize)
    crop_size = normalize_crop_size(crop_size)
    overlap_size = normalize_overlap_size(crop_size, overlap_size)
    face_mask_fn = Masker.mask_face_eye_front if mask else None

    for img_file in tqdm(img_files):
        img_name = osp.basename(img_file)
        img_stem = prefix + osp.splitext(img_name)[0]
        mask_file = osp.join(mask_dir, osp.splitext(img_name)[0] + ".png")
        if not osp.exists(mask_file):
            continue
        gt_mask = cv2.imread(mask_file, cv2.IMREAD_GRAYSCALE)
        if gt_mask is None or not check_mask_pixels_nums(gt_mask, 1):
            continue
        img, shapes = prepare_pair_image_and_shapes(
            img_file,
            gt_mask,
            resize,
            category_labels[0],
            task_type,
            face_mask_fn,
        )
        if img is None:
            continue
        export_sample(
            img,
            shapes,
            img_stem,
            Path(img_file).suffix,
            save_img_dir,
            save_seg_dir,
            seg_vis_dir,
            category_labels,
            task_type,
            crop_size,
            overlap_size,
        )


def process_pair_dirs(
    root_dir,
    save_dir,
    test_size: float = 0.2,
    resize: list[int] = [],
    crop_size: int = [],
    overlap_size: list[int] = [],
    coco_category_list: list = None,
    category_labels: list[str] = [],
    task_type: str = "rectangle",
    merge: bool = False,
    mask: bool = False,
):
    img_dir = osp.join(root_dir, "imgs")
    mask_dir = osp.join(root_dir, "masks")

    img_files = get_img_files(Path(img_dir))

    train_files, val_files = train_test_split(img_files, test_size=test_size, random_state=1234)

    if merge:
        prefix = osp.basename(root_dir) + "_"
    else:
        prefix = ""

    process_pair_files(
        train_files,
        mask_dir,
        resize,
        crop_size,
        overlap_size,
        osp.join(save_dir, "train", "images"),
        osp.join(save_dir, "train", "labels"),
        osp.join(save_dir, "train", "shows"),
        coco_category_list,
        category_labels,
        task_type,
        prefix,
        mask,
    )
    process_pair_files(
        val_files,
        mask_dir,
        resize,
        crop_size,
        overlap_size,
        osp.join(save_dir, "val", "images"),
        osp.join(save_dir, "val", "labels"),
        osp.join(save_dir, "val", "shows"),
        coco_category_list,
        category_labels,
        task_type,
        prefix,
        mask,
    )

    d = {
        "path": f"{save_dir}",
        "train": "../train/images",
        "val": "../val/images",
        "test": "../val/images",
        "names": {i: lable for i, lable in enumerate(category_labels)},
    }  # dictionary

    with open(osp.join(save_dir, "data.yaml"), "w") as f:
        yaml.dump(d, f, sort_keys=False)


def process_labelme_files(
    img_files,
    resize,
    crop_size,
    overlap_size,
    save_img_dir: str,
    save_seg_dir: str,
    seg_vis_dir: str,
    lablme_vis_dir: str,
    coco_category_list: list = None,
    category_labels: list[str] = [],
    task_type: str = "rectangle",
    prefix: str = "",
    mask: bool = False,
):
    os.makedirs(save_img_dir, exist_ok=True)
    os.makedirs(save_seg_dir, exist_ok=True)
    os.makedirs(seg_vis_dir, exist_ok=True)
    os.makedirs(lablme_vis_dir, exist_ok=True)
    resize = normalize_resize_size(resize)
    crop_size = normalize_crop_size(crop_size)
    overlap_size = normalize_overlap_size(crop_size, overlap_size)
    face_mask_fn = Masker.mask_face_eye_mouth_front if mask else None

    for img_file in tqdm(img_files):
        img_name = Path(img_file).stem
        sample_name = Path(img_file).parent.stem
        img_stem = prefix + sample_name + "_" + img_name
        label_file = osp.join(osp.dirname(img_file), Path(img_file).stem + ".json")
        if not osp.exists(label_file):
            continue
        data = load_json(label_file)
        if data is None:
            continue

        raw_img = cv2.imread(img_file, cv2.IMREAD_COLOR)
        if raw_img is None:
            continue

        label_name_to_value = {"_background_": 0}
        for shape in sorted(data["shapes"], key=lambda x: x["label"]):
            label_name = shape["label"]
            if label_name not in label_name_to_value:
                label_name_to_value[label_name] = len(label_name_to_value)
        try:
            shapes_img = draw_lableme_shapes(raw_img, data["shapes"], label_name_to_value)
        except Exception:
            print(f"{img_file} label json err.")
            continue
        img_dir = osp.basename(osp.dirname(img_file))
        cv2.imwrite(osp.join(lablme_vis_dir, img_dir + "_" + img_name + ".jpg"), shapes_img)

        shapes = filter_shapes_by_task(data["shapes"], category_labels, task_type)
        if len(shapes) == 0:
            continue
        img, shapes = prepare_labelme_image_and_shapes(img_file, shapes, resize, face_mask_fn)
        if img is None:
            continue
        export_sample(
            img,
            shapes,
            img_stem,
            Path(img_file).suffix,
            save_img_dir,
            save_seg_dir,
            seg_vis_dir,
            category_labels,
            task_type,
            crop_size,
            overlap_size,
        )


def process_labelme_dirs(
    root_dir,
    save_dir,
    test_size: float = 0.2,
    resize: list[int] = [],
    crop_size: list[int] = [],
    overlap_size: list[int] = [],
    coco_category_list: list = None,
    category_labels: list[str] = [],
    task_type: str = "rectangle",
    merge: bool = False,
    mask: bool = False,
):
    """_summary_

    Args:
        root_dir (_type_): _description_
        save_dir (_type_): _description_
        test_size (float, optional): _description_. Defaults to 0.2.
        crop_size (int, optional): _description_. Defaults to [].
        coco_category_list (T.List, optional): Defaults to None.
                [
                    {"supercategory": "person", "id": 1, "name": "person"},
                    {"supercategory": "vehicle", "id": 2, "name": "bicycle"}
                ]
        category_labels (T.List[str], optional): Defaults to [].
            ["person", "bicycle"]
        task_type (str, optional): _description_. Defaults to "rectangle".
    """
    img_dir = root_dir

    img_files = get_img_files(Path(img_dir))

    txt_dir = osp.join(root_dir, "ImageSets")
    refer_train_txt = osp.join(txt_dir, "train.txt")
    refer_valid_txt = osp.join(txt_dir, "valid.txt")
    refer_train_files, refer_valid_files = [], []
    if osp.exists(refer_train_txt) and osp.exists(refer_valid_txt):
        with open(refer_train_txt) as f:
            refer_train_files = f.readlines()
            refer_train_files = [x.strip() for x in refer_train_files]
        with open(refer_valid_txt) as f:
            refer_valid_files = f.readlines()
            refer_valid_files = [x.strip() for x in refer_valid_files]
        suffix = Path(img_files[0]).suffix
        train_files, val_files = [], []
        for stem in refer_train_files:
            train_files.append(osp.join(img_dir, stem + suffix))
        for stem in refer_valid_files:
            val_files.append(osp.join(img_dir, stem + suffix))

    else:
        img_files = list(
            filter(lambda f: Path(f).with_name(Path(f).stem + ".json").exists(), img_files)
        )

        train_files, val_files = train_test_split(img_files, test_size=test_size, random_state=1234)

    if merge:
        prefix = osp.basename(root_dir) + "_"
    else:
        prefix = ""

    process_labelme_files(
        train_files,
        resize,
        crop_size,
        overlap_size,
        osp.join(save_dir, "train", "images"),
        osp.join(save_dir, "train", "labels"),
        osp.join(save_dir, "train", "shows"),
        osp.join(save_dir, "train", "lablme"),
        coco_category_list,
        category_labels,
        task_type,
        prefix,
        mask,
    )
    process_labelme_files(
        val_files,
        resize,
        crop_size,
        overlap_size,
        osp.join(save_dir, "val", "images"),
        osp.join(save_dir, "val", "labels"),
        osp.join(save_dir, "val", "shows"),
        osp.join(save_dir, "train", "lablme"),
        coco_category_list,
        category_labels,
        task_type,
        prefix,
        mask,
    )

    d = {
        "path": f"{save_dir}",
        "train": "../train/images",
        "val": "../val/images",
        "test": "../val/images",
        "names": {i: lable for i, lable in enumerate(category_labels)},
    }  # dictionary

    if merge:
        if osp.exists(osp.join(save_dir, "data.yaml")):
            return
    with open(osp.join(save_dir, "data.yaml"), "w") as f:
        yaml.dump(d, f, sort_keys=False)


def _process_single_yolo_sample(args_tuple):
    (
        img_file,
        label_file,
        resize,
        crop_size,
        overlap_size,
        save_img_dir,
        save_seg_dir,
        seg_vis_dir,
        category_labels,
        task_type,
        prefix,
    ) = args_tuple

    raw_img = cv2.imread(img_file, cv2.IMREAD_COLOR)
    if raw_img is None:
        return 0

    img_h, img_w = raw_img.shape[:2]
    img_name = Path(img_file).stem
    img_stem = prefix + img_name

    shapes = []
    if osp.exists(label_file):
        with open(label_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                xc, yc, w, h = map(float, parts[1:5])
                bx1 = (xc - w / 2.0) * img_w
                by1 = (yc - h / 2.0) * img_h
                bx2 = (xc + w / 2.0) * img_w
                by2 = (yc + h / 2.0) * img_h
                cname = (
                    category_labels[cls_id] if cls_id < len(category_labels) else category_labels[0]
                )
                shapes.append(
                    {
                        "label": cname,
                        "group_id": None,
                        "shape_type": task_type,
                        "points": [[bx1, by1], [bx2, by2]],
                    }
                )

    if len(shapes) == 0:
        return 0

    if resize:
        ratio, pad_left, pad_top = get_resize_transform(raw_img.shape[0:2], resize)
        raw_img = resize_img_keep_ratio(
            raw_img, resize, value=[0, 0, 0], interpolation=cv2.INTER_AREA
        )
        shapes = resize_shapes(shapes, ratio, pad_left, pad_top)

    export_sample(
        raw_img,
        shapes,
        img_stem,
        Path(img_file).suffix,
        save_img_dir,
        save_seg_dir,
        seg_vis_dir,
        category_labels,
        task_type,
        crop_size,
        overlap_size,
    )
    return 1


def process_yolo_files(
    img_files: list[str],
    labels_dir: str,
    resize: list[int],
    crop_size: list[int],
    overlap_size: list[int],
    save_img_dir: str,
    save_seg_dir: str,
    seg_vis_dir: str = "",
    category_labels: list[str] = ["person"],
    task_type: str = "rectangle",
    prefix: str = "",
    num_workers: int = 8,
):
    os.makedirs(save_img_dir, exist_ok=True)
    os.makedirs(save_seg_dir, exist_ok=True)
    if seg_vis_dir:
        os.makedirs(seg_vis_dir, exist_ok=True)
    resize = normalize_resize_size(resize)
    crop_size = normalize_crop_size(crop_size)
    overlap_size = normalize_overlap_size(crop_size, overlap_size)

    task_args = []
    for img_file in img_files:
        stem = Path(img_file).stem
        label_file = osp.join(labels_dir, stem + ".txt")
        task_args.append(
            (
                img_file,
                label_file,
                resize,
                crop_size,
                overlap_size,
                save_img_dir,
                save_seg_dir,
                seg_vis_dir,
                category_labels,
                task_type,
                prefix,
            )
        )

    if num_workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            list(
                tqdm(
                    executor.map(_process_single_yolo_sample, task_args),
                    total=len(task_args),
                )
            )
    else:
        for arg in tqdm(task_args):
            _process_single_yolo_sample(arg)


def process_yolo_dirs(
    root_dir: str,
    save_dir: str,
    test_size: float = 0.2,
    resize: list[int] = [],
    crop_size: list[int] = [],
    overlap_size: list[int] = [],
    category_labels: list[str] = ["person"],
    task_type: str = "rectangle",
    merge: bool = False,
    num_workers: int = 8,
):
    if osp.isdir(osp.join(root_dir, "images")):
        img_dir = osp.join(root_dir, "images")
    else:
        img_dir = root_dir

    if osp.isdir(osp.join(root_dir, "labels")):
        lbl_dir = osp.join(root_dir, "labels")
    else:
        lbl_dir = root_dir

    img_files = get_img_files(Path(img_dir))
    if not category_labels:
        category_labels = ["person"]

    txt_dir = osp.join(root_dir, "ImageSets")
    refer_train_txt = osp.join(txt_dir, "train.txt")
    refer_valid_txt = osp.join(txt_dir, "valid.txt")
    if osp.exists(refer_train_txt) and osp.exists(refer_valid_txt):
        with open(refer_train_txt) as f:
            refer_train = [x.strip() for x in f if x.strip()]
        with open(refer_valid_txt) as f:
            refer_valid = [x.strip() for x in f if x.strip()]
        suffix = Path(img_files[0]).suffix
        train_files = [osp.join(img_dir, s + suffix) for s in refer_train]
        val_files = [osp.join(img_dir, s + suffix) for s in refer_valid]
    else:
        train_files, val_files = train_test_split(img_files, test_size=test_size, random_state=1234)

    prefix = (osp.basename(root_dir) + "_") if merge else ""

    print(f"Processing train images ({len(train_files)})...")
    process_yolo_files(
        train_files,
        lbl_dir,
        resize,
        crop_size,
        overlap_size,
        osp.join(save_dir, "train", "images"),
        osp.join(save_dir, "train", "labels"),
        "",
        category_labels,
        task_type,
        prefix,
        num_workers=num_workers,
    )

    print(f"Processing val images ({len(val_files)})...")
    process_yolo_files(
        val_files,
        lbl_dir,
        resize,
        crop_size,
        overlap_size,
        osp.join(save_dir, "val", "images"),
        osp.join(save_dir, "val", "labels"),
        "",
        category_labels,
        task_type,
        prefix,
        num_workers=num_workers,
    )

    d = {
        "path": f"{osp.abspath(save_dir)}",
        "train": "train/images",
        "val": "val/images",
        "test": "val/images",
        "names": {i: label for i, label in enumerate(category_labels)},
    }
    with open(osp.join(save_dir, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(d, f, sort_keys=False)
    print(f"Generated YAML at: {osp.join(save_dir, 'data.yaml')}")


def parse_ids(arg):
    if not arg.strip():
        return []
    try:
        groups = arg.split(",")
        parsed_groups = [list(map(int, group.split())) for group in groups]
        parsed_groups = [group for group in parsed_groups if len(group) > 2]
        return parsed_groups
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid input: {e}")


def parse_args():
    parser = argparse.ArgumentParser(description="gen datasets from yolo format dirs")
    parser.add_argument("-i", "--input_dirs", nargs="+", type=str, help="List of input dir")
    parser.add_argument("-o", "--output_dir", type=str, help="save dir")
    parser.add_argument("--resize", nargs="+", type=int, default=[], help="resize")
    parser.add_argument(
        "-c",
        "--crop_size",
        nargs="+",
        type=int,
        default=[],
        help="crop size: heigh, width",
    )
    parser.add_argument(
        "-os",
        "--overlap_size",
        nargs="+",
        type=int,
        default=[],
        help="overlap size: heigh, width",
    )
    parser.add_argument(
        "-t",
        "--type",
        type=str,
        default="rectangle",
        choices=["rectangle", "polygon"],
        help="box or polygon",
    )
    parser.add_argument(
        "-s",
        "--source",
        type=str,
        default="yolo",
        choices=["yolo", "pair", "labelme"],
        help="yolo, pair or labelme",
    )
    parser.add_argument(
        "-labels",
        "--category_labels",
        nargs="+",
        type=str,
        default=["person"],
        help="List of category labels",
    )
    parser.add_argument(
        "-mask",
        "--mask",
        action="store_true",
        default=False,
        help="mask eyes and mouth",
    )
    parser.add_argument("-m", "--merge", action="store_true")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="Number of parallel worker processes",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    for input_dir in args.input_dirs:
        input_name = osp.basename(input_dir)
        save_target = (
            args.output_dir
            if args.merge
            else (
                args.output_dir
                if len(args.input_dirs) == 1
                else osp.join(args.output_dir, input_name)
            )
        )
        if args.source == "yolo":
            process_yolo_dirs(
                input_dir,
                save_dir=save_target,
                test_size=0.2,
                resize=args.resize,
                crop_size=args.crop_size,
                overlap_size=args.overlap_size,
                task_type=args.type,
                category_labels=args.category_labels,
                merge=args.merge,
                num_workers=args.num_workers,
            )
        elif args.source == "pair":
            process_pair_dirs(
                input_dir,
                save_dir=save_target,
                test_size=0.2,
                resize=args.resize,
                crop_size=args.crop_size,
                overlap_size=args.overlap_size,
                task_type=args.type,
                category_labels=args.category_labels,
                merge=args.merge,
                mask=args.mask,
            )
        elif args.source == "labelme":
            process_labelme_dirs(
                input_dir,
                save_dir=save_target,
                test_size=0.2,
                resize=args.resize,
                crop_size=args.crop_size,
                overlap_size=args.overlap_size,
                task_type=args.type,
                category_labels=args.category_labels,
                merge=args.merge,
                mask=args.mask,
            )


if __name__ == "__main__":
    main()
