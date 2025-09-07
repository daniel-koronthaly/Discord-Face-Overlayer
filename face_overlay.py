import numpy as np
import cv2

class FaceOverlay:
    def __init__(self, face_cascade_path="haarcascade_frontalface_default.xml"):
        self.cascade = cv2.CascadeClassifier(face_cascade_path)

    def non_max_suppression(self, boxes, overlapThresh=0.3):
        if len(boxes) == 0:
            return []

        boxes = np.array(boxes)
        x1 = boxes[:,0]
        y1 = boxes[:,1]
        x2 = boxes[:,0] + boxes[:,2]
        y2 = boxes[:,1] + boxes[:,3]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        idxs = np.argsort(y2)

        pick = []
        while len(idxs) > 0:
            last = idxs[-1]
            pick.append(last)
            idxs = idxs[:-1]

            xx1 = np.maximum(x1[last], x1[idxs])
            yy1 = np.maximum(y1[last], y1[idxs])
            xx2 = np.minimum(x2[last], x2[idxs])
            yy2 = np.minimum(y2[last], y2[idxs])

            w = np.maximum(0, xx2 - xx1 + 1)
            h = np.maximum(0, yy2 - yy1 + 1)

            overlap = (w * h) / areas[idxs]
            idxs = idxs[overlap <= overlapThresh]

        return boxes[pick].astype(int)

    def apply_overlay(
        self,
        base_image_path,
        overlay_image_path,
        scaleFactor=1.4,
        minNeighbors=2,
        min_face_ratio=0.1,
        blur_faces=False
    ):
        # Load base image
        image = cv2.cvtColor(cv2.imread(base_image_path), cv2.COLOR_BGR2RGB)
        h_img, w_img = image.shape[:2]
        minSize = (int(h_img * min_face_ratio), int(h_img * min_face_ratio))

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=scaleFactor,
            minNeighbors=minNeighbors,
            minSize=minSize
        )

        faces = self.non_max_suppression(faces)

        # Load overlay
        overlay = cv2.imread(overlay_image_path, cv2.IMREAD_UNCHANGED)
        if overlay.shape[2] == 4:
            overlay_rgb_orig = overlay[:, :, :3][:, :, ::-1]
            overlay_alpha_orig = overlay[:, :, 3]
        else:
            overlay_rgb_orig = overlay[:, :, ::-1]
            overlay_alpha_orig = None

        # Apply overlay
        for x, y, w, h in faces:
            if blur_faces:
                image[y:y+h, x:x+w] = cv2.medianBlur(image[y:y+h, x:x+w], 35)

            if overlay_alpha_orig is not None:
                overlay_rgb = cv2.resize(overlay_rgb_orig, (w, h))
                overlay_alpha = cv2.resize(overlay_alpha_orig, (w, h))
                mask = cv2.merge([overlay_alpha / 255.0]*3)
            else:
                overlay_rgb = cv2.resize(overlay_rgb_orig, (w, h))
                mask = np.ones_like(overlay_rgb, dtype=float)

            roi = image[y:y+h, x:x+w]
            image[y:y+h, x:x+w] = (overlay_rgb * mask + roi * (1 - mask)).astype(np.uint8)

        # Return both the processed image and the detected faces
        return image, faces
