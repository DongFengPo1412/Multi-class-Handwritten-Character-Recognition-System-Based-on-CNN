import os
import re
import base64
import requests
import cv2
from pathlib import Path

class BaiduOCRUnavailable(Exception):
    pass

def _request_error(operation, exc):
    # HTTP exceptions and service messages can include credentials in the URL.
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int) and 100 <= status <= 599:
        return BaiduOCRUnavailable(f"{operation}失败 (HTTP {status})")
    if isinstance(exc, requests.Timeout):
        return BaiduOCRUnavailable(f"{operation}超时")
    return BaiduOCRUnavailable(f"{operation}失败")


class BaiduOCRLine:
    def __init__(self, text: str, confidence: float | None):
        self.text = text
        self.confidence = confidence

class BaiduOCRResponse:
    def __init__(self, text: str, average_confidence: float | None, lines: list[BaiduOCRLine]):
        self.text = text
        self.average_confidence = average_confidence
        self.lines = lines

class BaiduOCRClient:
    def __init__(self, key_file=None):
        self.api_key = os.getenv("BAIDU_OCR_API_KEY")
        self.secret_key = os.getenv("BAIDU_OCR_SECRET_KEY")
        self.access_token = None
        
        if not (self.api_key and self.secret_key):
            if key_file is None:
                project_root = Path(__file__).resolve().parent.parent
                key_file = project_root / "baiduocr" / "key.txt"
            else:
                key_file = Path(key_file)
                
            if key_file.is_file():
                try:
                    content = key_file.read_text(encoding="utf-8")
                    api_match = re.search(r"API\s*Key\s+(\S+)", content, re.IGNORECASE)
                    secret_match = re.search(r"Secret\s*Key\s+(\S+)", content, re.IGNORECASE)
                    if api_match and secret_match:
                        self.api_key = api_match.group(1)
                        self.secret_key = secret_match.group(1)
                except Exception:
                    raise BaiduOCRUnavailable("读取 key.txt 失败") from None
                    
        if not (self.api_key and self.secret_key):
            raise BaiduOCRUnavailable(
                "未找到百度 OCR 凭证。请设置 BAIDU_OCR_API_KEY 和 "
                "BAIDU_OCR_SECRET_KEY，或提供 baiduocr/key.txt。"
            )

    def ensure_ready(self):
        if self.access_token:
            return
        
        url = "https://aip.baidubce.com/oauth/2.0/token"
        params = {
            "grant_type": "client_credentials",
            "client_id": self.api_key,
            "client_secret": self.secret_key,
        }
        try:
            response = requests.post(url, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
            token = data.get("access_token")
        except Exception as exc:
            raise _request_error("获取 Access Token", exc) from None
        if not isinstance(token, str) or not token:
            raise BaiduOCRUnavailable("未获取到有效的 Access Token")
        self.access_token = token

    def recognize_ndarray(self, roi_image, *, cancel=None):
        if cancel is not None and cancel.is_set():
            return None
        if not self.access_token:
            self.ensure_ready()
            
        ret, encoded_img = cv2.imencode('.jpg', roi_image)
        if not ret:
            raise RuntimeError("图像编码失败")
            
        image_base64 = base64.b64encode(encoded_img.tobytes()).decode("ascii")
        
        url = "https://aip.baidubce.com/rest/2.0/ocr/v1/handwriting"
        params = {"access_token": self.access_token}
        data = {
            "image": image_base64,
            "language_type": "CHN_ENG",
            "detect_direction": "true",
            "probability": "true",
        }
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        
        # Cancellation may arrive while authenticating or encoding the image.
        if cancel is not None and cancel.is_set():
            return None
        try:
            response = requests.post(url, params=params, data=data, headers=headers, timeout=30)
            response.raise_for_status()
            res_data = response.json()
        except Exception as exc:
            raise _request_error("OCR 请求", exc) from None

        if not isinstance(res_data, dict) or "error_code" in res_data:
            raise BaiduOCRUnavailable("OCR 服务未返回有效结果")
            
        words_result = res_data.get("words_result", [])
        lines = []
        text_parts = []
        for item in words_result:
            words = item.get("words", "")
            text_parts.append(words)
            prob_dict = item.get("probability", {})
            avg_prob = prob_dict.get("average", None)
            lines.append(BaiduOCRLine(words, avg_prob))
            
        combined_text = " ".join(text_parts)
        valid_probs = [line.confidence for line in lines if line.confidence is not None]
        avg_confidence = sum(valid_probs) / len(valid_probs) if valid_probs else None
        
        return BaiduOCRResponse(combined_text, avg_confidence, lines)
