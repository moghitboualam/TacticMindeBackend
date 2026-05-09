
import cv2
import re
from collections import defaultdict
from config import OCR_EVERY_N_FRAMES
try:
    import easyocr
    OCR_AVAILABLE = True
except:
    OCR_AVAILABLE = False
class JerseyOCR:
    def __init__(self, enabled=True):
        self.enabled = enabled and OCR_AVAILABLE
        self._reader = None
        if self.enabled:
            self._reader = easyocr.Reader(["en"], gpu=True, verbose=False)
            print("[OCR] EasyOCR initialisé.")
        self._votes     = defaultdict(list)
        self._confirmed = {}
        self._last      = {}

    def update(self, frame, tid, x1, y1, x2, y2, fidx):
        if not self.enabled:
            return self._confirmed.get(tid)
        last = self._last.get(tid, -OCR_EVERY_N_FRAMES)
        if fidx - last < OCR_EVERY_N_FRAMES:
            return self._confirmed.get(tid)
        self._last[tid] = fidx
        if tid in self._confirmed and \
                self._votes[tid].count(self._confirmed[tid]) >= 5:
            return self._confirmed[tid]
        h, w = y2-y1, x2-x1
        if h < 30 or w < 15:
            return self._confirmed.get(tid)
        cy1 = max(0, y1+int(h*.20)); cy2 = min(frame.shape[0], y1+int(h*.65))
        cx1 = max(0, x1+int(w*.10)); cx2 = min(frame.shape[1], x2-int(w*.10))
        patch = frame[cy1:cy2, cx1:cx2]
        if patch.size == 0:
            return self._confirmed.get(tid)
        up = cv2.resize(patch, None, fx=3, fy=3,
                        interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        try:
            res = self._reader.readtext(th, allowlist="0123456789", detail=0)
        except Exception:
            return self._confirmed.get(tid)
        from collections import Counter as C
        for txt in res:
            txt = re.sub(r"\D", "", txt.strip())
            if txt and 1 <= int(txt) <= 99:
                j = int(txt)
                self._votes[tid].append(j)
                if len(self._votes[tid]) > 15:
                    self._votes[tid].pop(0)
                best, cnt = C(self._votes[tid]).most_common(1)[0]
                if cnt >= 3:
                    self._confirmed[tid] = best
                return self._confirmed.get(tid)
        return self._confirmed.get(tid)

    def get_jersey(self, tid):
        return self._confirmed.get(tid)