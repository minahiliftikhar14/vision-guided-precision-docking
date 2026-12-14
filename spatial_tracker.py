import cv2
import numpy as np

def _looks_like_h(contour):
    """Flatten the shape's four outer corners to a square, then check the H layout."""
    hull = cv2.convexHull(contour)
    for eps in (0.02, 0.03, 0.05, 0.07):
        quad = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(quad) <= 4:
            break
    if len(quad) != 4:
        return False
    x, y, w, h = cv2.boundingRect(contour)
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1, offset=(-x, -y))
    src = (quad.reshape(4, 2) - (x, y)).astype(np.float32)
    dst = np.float32([[0, 0], [89, 0], [89, 89], [0, 89]])
    flat = cv2.warpPerspective(mask, cv2.getPerspectiveTransform(src, dst), (90, 90)) / 255.0
    for img in (flat, flat.T):          # upright or lying on its side
        sides = min(img[:, :9].mean(), img[:, -9:].mean())
        gaps = max(img[:25, 35:55].mean(), img[-25:, 35:55].mean())
        bar = img[25:65, 25:65].mean(axis=1).max()
        if sides > 0.7 and gaps < 0.15 and bar > 0.9:
            return True
    return False

class SpatialTracker:
    """Finds the 'H' of a landing pad and returns S_t = [ex, ey, ex_dot, ey_dot]."""
    def __init__(self, frame_width=640, frame_height=360):
        self.width, self.height = frame_width, frame_height
        self.prev = None
        self.detected = False

    def find_h(self, gray):
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        local = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 101, -20)
        local = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 101, -20)
        best, best_area = None, 400
        for mask in (binary, cv2.bitwise_not(binary), local):   # light or dark H
            for c in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
                area = cv2.contourArea(c)
                if area <= best_area:
                    continue
                solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1)
                corners = len(cv2.approxPolyDP(c, 0.015 * cv2.arcLength(c, True), True))
                if 0.25 < solidity < 0.85 and 9 <= corners <= 16 and _looks_like_h(c):
                    best, best_area = c, area
        return best

    def extract_spatial_telemetry(self, raw_frame):
        frame = cv2.resize(raw_frame, (self.width, self.height))
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        center = (self.width // 2, self.height // 2)
        cv2.circle(frame, center, 6, (0, 0, 255), -1)

        h = self.find_h(gray)
        self.detected = h is not None
        if not self.detected:
            self.prev = None
            return frame, np.zeros(4, dtype=np.float32)

        M = cv2.moments(h)
        cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        ex, ey = cx - center[0], cy - center[1]
        px, py = self.prev or (ex, ey)
        self.prev = (ex, ey)
        cv2.drawContours(frame, [h], -1, (0, 255, 0), 2)
        cv2.line(frame, center, (cx, cy), (255, 255, 0), 2)
        return frame, np.array([ex, ey, ex - px, ey - py], dtype=np.float32)