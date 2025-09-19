# calorie.py
from __future__ import annotations

import io, os, json, uuid, logging, math
from typing import Optional, Dict, Tuple, List, Any
from datetime import datetime

import numpy as np
import requests
import torch
import uvicorn
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Body, Path, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict
from typing_extensions import Literal
from dotenv import load_dotenv

# ─────────────────────────────────────────────────────────────
# Load .env
# ─────────────────────────────────────────────────────────────
load_dotenv(override=True)

# ─────────────────────────────────────────────────────────────
# Optional libs (LLM, YOLO, CLIP)
# ─────────────────────────────────────────────────────────────
try:
    from openai import OpenAI
    _OPENAI_IMPORT_OK = True
except Exception:
    _OPENAI_IMPORT_OK = False

try:
    from ultralytics import YOLO
    _HAS_YOLO = True
except Exception:
    YOLO = None
    _HAS_YOLO = False

# CLIP: 두 구현 중 하나라도 되면 사용
_CLIP_OK = False
_CLIP_VISION = None
_CLIP_TOKENIZER = None
_CLIP_MODEL = None
_CLIP_PREPROC = None
try:
    import clip  # openai/CLIP (pip install git+https://github.com/openai/CLIP.git)
    _CLIP_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    _CLIP_MODEL, _CLIP_PREPROC = clip.load("ViT-B/32", device=_CLIP_DEVICE, jit=False)
    _CLIP_OK = True
except Exception:
    pass

from transformers import AutoImageProcessor, AutoModelForImageClassification

# ─────────────────────────────────────────────────────────────
# Logger
# ─────────────────────────────────────────────────────────────
logger = logging.getLogger("calorie")
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

# ─────────────────────────────────────────────────────────────
# FastAPI & CORS
# ─────────────────────────────────────────────────────────────
app = FastAPI(title="CalorieCam API", version="2.6.0")

ALLOWED_ORIGINS = [
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:5174", "http://127.0.0.1:5174",
    "http://localhost:5175", "http://127.0.0.1:5175",
    "http://localhost:5176", "http://127.0.0.1:5176",
    "http://localhost:3000", "http://127.0.0.1:3000",
    "http://localhost:8000", "http://127.0.0.1:8000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-store"
    return resp

# ─────────────────────────────────────────────────────────────
# Dadum-Back (auth 불필요 GET/DELETE) helpers
# ─────────────────────────────────────────────────────────────
_DADUM_BASE_URL = os.getenv("DADUM_BASE_URL", "http://localhost:8080").rstrip("/")

def dadum_get_health_all(users_id: str) -> dict:
    """GET /api/v1/health/{usersId} — 인증 불필요"""
    url = f"{_DADUM_BASE_URL}/api/v1/health/{users_id}"
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        return r.json() if r.content else {"items": []}
    except requests.HTTPError as e:
        text = e.response.text if e.response is not None else str(e)
        raise HTTPException(e.response.status_code if e.response else 502, f"Dadum 조회 실패: {text}")
    except Exception as e:
        raise HTTPException(502, f"Dadum 조회 실패: {e}")

def dadum_delete_health_all(users_id: str) -> dict:
    """DELETE /api/v1/health/{usersId} — 인증 불필요"""
    url = f"{_DADUM_BASE_URL}/api/v1/health/{users_id}"
    try:
        r = requests.delete(url, timeout=10)
        r.raise_for_status()
        return r.json() if r.content else {"ok": True}
    except requests.HTTPError as e:
        text = e.response.text if e.response is not None else str(e)
        raise HTTPException(e.response.status_code if e.response else 502, f"Dadum 삭제 실패: {text}")
    except Exception as e:
        raise HTTPException(502, f"Dadum 삭제 실패: {e}")

# ─────────────────────────────────────────────────────────────
# Nutrition DB (per 100g) - 폴백 값
# ─────────────────────────────────────────────────────────────
NUTRITION_DB: Dict[str, Dict[str, float]] = {
    # 기본
    "salad":     {"calories": 35,  "protein_g": 2,   "fat_g": 1,   "carbs_g": 6,  "fiber_g": 3},
    "rice":      {"calories": 130, "protein_g": 2.4, "fat_g": 0.3, "carbs_g": 28, "fiber_g": 0.4},
    "pasta":     {"calories": 157, "protein_g": 5.8, "fat_g": 0.9, "carbs_g": 30, "fiber_g": 1.8},
    "steak":     {"calories": 250, "protein_g": 26,  "fat_g": 17,  "carbs_g": 0,  "fiber_g": 0},
    "pizza":     {"calories": 266, "protein_g": 11,  "fat_g": 10,  "carbs_g": 33, "fiber_g": 2.3},
    "bread":     {"calories": 265, "protein_g": 9,   "fat_g": 3.2, "carbs_g": 49, "fiber_g": 2.7},
    "soup":      {"calories": 60,  "protein_g": 3,   "fat_g": 2,   "carbs_g": 8,  "fiber_g": 1},
    "fries":     {"calories": 312, "protein_g": 3.4, "fat_g": 15,  "carbs_g": 41, "fiber_g": 3.8},
    # 확장
    "burger":    {"calories": 295, "protein_g": 17,  "fat_g": 14,  "carbs_g": 26, "fiber_g": 1.5},
    "bulgogi":   {"calories": 180, "protein_g": 18,  "fat_g": 9,   "carbs_g": 7,  "fiber_g": 0.5},
    "bibimbap":  {"calories": 160, "protein_g": 6,   "fat_g": 4,   "carbs_g": 26, "fiber_g": 2.5},
    "kimchi_jjigae": {"calories": 55, "protein_g": 4, "fat_g": 2, "carbs_g": 5, "fiber_g": 1.5},
    "fried_chicken": {"calories": 246, "protein_g": 23, "fat_g": 14, "carbs_g": 8, "fiber_g": 0},
    "sandwich":      {"calories": 230, "protein_g": 10, "fat_g": 8,  "carbs_g": 29, "fiber_g": 2},
    "unknown":   {"calories": 0,   "protein_g": 0,   "fat_g": 0,   "carbs_g": 0,  "fiber_g": 0},
}
CANDIDATES = [k for k in NUTRITION_DB.keys() if k != "unknown"]

# Food-101 → simple 매핑(일부 + 보강)
FOOD101_TO_SIMPLE = {
    "french_fries": "fries",
    "steak": "steak", "prime_rib": "steak", "filet_mignon": "steak",
    "pizza": "pizza", "margherita_pizza": "pizza",
    "bread_pudding": "bread", "donuts": "bread", "apple_pie": "bread",
    "bagel": "bread", "bread": "bread",
    "risotto": "rice", "fried_rice": "rice", "paella": "rice",
    "spaghetti_bolognese": "pasta", "spaghetti_carbonara": "pasta", "ravioli": "pasta", "pad_thai": "pasta",
    "greek_salad": "salad", "caesar_salad": "salad", "caprese_salad": "salad",
    "miso_soup": "soup", "clam_chowder": "soup", "ramen": "soup",

    # 보강(햄버거/샌드/핫도그/치킨윙 등)
    "hamburger": "burger", "cheeseburger": "burger",
    "club_sandwich": "sandwich", "blt_sandwich": "sandwich",
    "grilled_cheese_sandwich": "sandwich",
    "hot_dog": "burger",              # 근사
    "chicken_wings": "fried_chicken",

    # 한식
    "bibimbap": "bibimbap", "bulgogi": "bulgogi",
    "kimchi_stew": "kimchi_jjigae",
}

# ─────────────────────────────────────────────────────────────
# USDA FDC (있으면 사용)
# ─────────────────────────────────────────────────────────────
FDC_API_KEY = os.getenv("FDC_API_KEY")
FDC_SEARCH = "https://api.nal.usda.gov/fdc/v1/foods/search"
FDC_FOOD   = "https://api.nal.usda.gov/fdc/v1/food/{fdcId}"
FOOD_TO_FDC_QUERY = {
    "fries": "french fries", "steak": "beef steak", "pizza": "pizza",
    "rice": "cooked white rice", "pasta": "cooked pasta", "salad": "green salad",
    "bread": "white bread", "soup": "soup", "burger": "hamburger",
    "bulgogi": "bulgogi", "bibimbap": "bibimbap", "kimchi_jjigae": "kimchi stew",
}

def fdc_find_per100g(simple_label: str) -> Optional[dict]:
    if not FDC_API_KEY:
        return None
    q = FOOD_TO_FDC_QUERY.get(simple_label, simple_label)
    try:
        r = requests.get(FDC_SEARCH, params={"api_key": FDC_API_KEY, "query": q, "pageSize": 1}, timeout=8)
        r.raise_for_status()
        foods = r.json().get("foods", [])
        if not foods: return None
        fdcId = foods[0]["fdcId"]
        r2 = requests.get(FDC_FOOD.format(fdcId=fdcId), params={"api_key": FDC_API_KEY}, timeout=8)
        r2.raise_for_status()
        data = r2.json()
        def pick(nid):
            for n in data.get("foodNutrients", []):
                nutrient = n.get("nutrient") or {}
                if str(nutrient.get("id")) == str(nid):
                    try: return float(n.get("amount") or 0.0)
                    except: return 0.0
            return 0.0
        return {
            "calories": pick(1008),
            "protein_g": pick(1003),
            "fat_g":     pick(1004),
            "carbs_g":   pick(1005),
            "fiber_g":   pick(1079),
        }
    except Exception:
        return None

# ─────────────────────────────────────────────────────────────
# Models (lazy load)
# ─────────────────────────────────────────────────────────────
_CLASSIFIER = None
_PROCESSOR = None
_MODEL_NAME = "nateraw/food"  # Food-101 ResNet50

def get_classifier():
    global _CLASSIFIER, _PROCESSOR
    if _CLASSIFIER is None or _PROCESSOR is None:
        _PROCESSOR = AutoImageProcessor.from_pretrained(_MODEL_NAME)
        _CLASSIFIER = AutoModelForImageClassification.from_pretrained(_MODEL_NAME)
        _CLASSIFIER.eval()
    return _CLASSIFIER, _PROCESSOR

_YOLO_SEG = None
_YOLO_WEIGHTS = os.getenv("YOLO_SEG_WEIGHTS", "yolov8n-seg.pt")
def get_yolo():
    global _YOLO_SEG
    if not _HAS_YOLO: return None
    if _YOLO_SEG is None:
        _YOLO_SEG = YOLO(_YOLO_WEIGHTS)
    return _YOLO_SEG

# ─────────────────────────────────────────────────────────────
# Grams estimation heuristics  (❗기존 과소추정 보정 그대로 유지)
# ─────────────────────────────────────────────────────────────
DENSITY_FACTOR = {
    "fries": 1200, "steak": 1400, "pizza": 1300, "rice": 1600,
    "pasta": 1400, "salad": 900, "bread": 1000, "soup": 1100,
    "burger": 1300, "bibimbap": 1500, "bulgogi": 1300, "kimchi_jjigae": 1000,
}
CLASS_MIN_G = {
    "fries": 120, "steak": 150, "pizza": 180, "rice": 180,
    "pasta": 180, "salad": 120, "bread": 80,  "soup": 180,
    "burger": 180, "bibimbap": 250, "bulgogi": 150, "kimchi_jjigae": 200,
    "unknown": 150,
}
CLASS_MAX_G = {
    "fries": 450, "steak": 450, "pizza": 600, "rice": 500,
    "pasta": 550, "salad": 400, "bread": 400, "soup": 600,
    "burger": 600, "bibimbap": 700, "bulgogi": 600, "kimchi_jjigae": 700,
    "unknown": 600,
}
CLASS_BIAS_G = {
    "fries": 40, "steak": 30, "pizza": 60, "rice": 40,
    "pasta": 40, "salad": 20, "bread": 20, "soup": 30,
    "burger": 60, "bibimbap": 50, "bulgogi": 40, "kimchi_jjigae": 30,
    "unknown": 40,
}
DEFAULT_ASSUME_GRAMS = 320

def _effective_area_ratio(area: int, image_wh: Tuple[int, int]) -> float:
    W, H = image_wh
    denom = max(1, W * min(W, H))
    return max(1e-6, area / denom)

def _postprocess_grams(simple_label: str, grams: int) -> int:
    gmin = CLASS_MIN_G.get(simple_label, 120)
    gmax = CLASS_MAX_G.get(simple_label, 600)
    grams = int(round(grams / 10.0) * 10)
    return max(gmin, min(gmax, grams))

def estimate_grams_from_mask(simple_label: str, mask: np.ndarray, image_wh: Tuple[int, int],
                             alpha: float = 0.80, boost: float = 1.0) -> int:
    if mask is None:
        return _postprocess_grams(simple_label, int(DEFAULT_ASSUME_GRAMS * boost))
    area = int(mask.sum())
    area_ratio = _effective_area_ratio(area, image_wh)
    base = DENSITY_FACTOR.get(simple_label, 1200)
    bias = CLASS_BIAS_G.get(simple_label, 40)
    grams = int(base * (area_ratio ** alpha) * boost + bias)
    return _postprocess_grams(simple_label, grams)

def estimate_grams_from_bbox(simple_label: str, bbox_xywh: Tuple[int, int, int, int], image_wh: Tuple[int, int],
                             alpha: float = 0.85, boost: float = 1.0) -> int:
    x, y, w, h = bbox_xywh
    area = max(0, w * h)
    area_ratio = _effective_area_ratio(area, image_wh)
    base = DENSITY_FACTOR.get(simple_label, 1200)
    bias = CLASS_BIAS_G.get(simple_label, 40)
    grams = int(base * (area_ratio ** alpha) * boost + bias)
    return _postprocess_grams(simple_label, grams)

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def _load_image_bytes(file_bytes: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="이미지 파일을 열 수 없습니다.")

def _scale_nutrition(n100: Dict[str, float], g: int) -> Dict[str, int]:
    s = g / 100.0
    return {
        "calories": int(round(n100.get("calories", 0) * s)),
        "protein_g": int(round(n100.get("protein_g", 0) * s)),
        "fat_g":     int(round(n100.get("fat_g", 0) * s)),
        "carbs_g":   int(round(n100.get("carbs_g", 0) * s)),
        "fiber_g":   int(round(n100.get("fiber_g", 0) * s)),
    }

def _map_food101_to_simple(label_food101: str) -> str:
    return FOOD101_TO_SIMPLE.get(label_food101, "unknown")

def _classify_pil(img: Image.Image, topk: int = 5) -> List[Tuple[str, float]]:
    model, processor = get_classifier()
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0]
        probs = torch.softmax(logits, dim=-1)
        values, indices = probs.topk(topk)
    id2label = model.config.id2label
    return [(id2label[i.item()], values[j].item()) for j, i in enumerate(indices)]

def _bbox_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0.5)
    if ys.size == 0:
        return (0, 0, 0, 0)
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    return (x1, y1, x2 - x1 + 1, y2 - y1 + 1)

def _safe_crop_by_mask(img: Image.Image, mask: np.ndarray, expand: float = 0.03) -> Image.Image:
    W, H = img.size
    x, y, w, h = _bbox_from_mask(mask)
    if w <= 0 or h <= 0:
        return img
    padw = int(w * expand)
    padh = int(h * expand)
    x0 = max(0, x - padw); y0 = max(0, y - padh)
    x1 = min(W, x + w + padw); y1 = min(H, y + h + padh)
    return img.crop((x0, y0, x1, y1))

# ─────────────────────────────────────────────────────────────
# Ontology / CLIP candidate pool
# ─────────────────────────────────────────────────────────────
# 표준 라벨(=NUTRITION_DB 키)로만 구성
ONTOLOGY_LABELS = [
    "burger","pizza","rice","pasta","salad","soup","bread","fries",
    "fried_chicken","bibimbap","bulgogi","kimchi_jjigae","steak","sandwich",
]
# 동의어/하위종 → 표준 라벨 매핑
ALIASES = {
    "cheeseburger":"burger", "hamburger":"burger", "hot_dog":"burger",
    "chicken_wings":"fried_chicken", "club_sandwich":"sandwich",
    "blt_sandwich":"sandwich", "grilled_cheese_sandwich":"sandwich",
}

# CLIP 텍스트 임베딩 캐시
_CLIP_TEXT_EMB = None
def _clip_text_embed(labels: List[str]):
    assert _CLIP_OK
    with torch.no_grad():
        prompts = [f"a photo of {lbl}" for lbl in labels]  # 간단 프롬프트
        txt = clip.tokenize(prompts).to(_CLIP_DEVICE)
        txt_features = _CLIP_MODEL.encode_text(txt)
        txt_features = txt_features / txt_features.norm(dim=-1, keepdim=True)
        return txt_features

def _ensure_clip_text_emb():
    global _CLIP_TEXT_EMB
    if not _CLIP_OK:
        return
    if _CLIP_TEXT_EMB is None:
        _CLIP_TEXT_EMB = _clip_text_embed(ONTOLOGY_LABELS)

def _clip_image_embed(img: Image.Image):
    assert _CLIP_OK
    with torch.no_grad():
        im = _CLIP_PREPROC(img).unsqueeze(0).to(_CLIP_DEVICE)
        feats = _CLIP_MODEL.encode_image(im)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

def _clip_topk(img: Image.Image, k: int = 5):
    """이미지×텍스트 임베딩 코사인 유사도 topk"""
    if not _CLIP_OK:
        return []
    _ensure_clip_text_emb()
    image_feat = _clip_image_embed(img)            # [1,512]
    sims = (image_feat @ _CLIP_TEXT_EMB.T).squeeze(0)  # [N]
    vals, idx = torch.topk(sims, k=min(k, sims.shape[0]))
    out = []
    for v, i in zip(vals.tolist(), idx.tolist()):
        out.append({"label": ONTOLOGY_LABELS[i], "cos": float(v)})
    return out

# ─────────────────────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────────────────────
class AnalyzeResponse(BaseModel):
    label: str
    confidence: float
    grams: int
    calories: int
    protein_g: int
    fat_g: int
    carbs_g: int
    fiber_g: int
    meta: Optional[Dict] = None   # ← 후보/디버그 정보

class UserProfile(BaseModel):
    sex: Optional[Literal["male", "female"]] = None
    weightKg: Optional[float] = None
    mealsPerDay: Optional[int] = Field(default=3, ge=1, le=10)

class Judgement(BaseModel):
    protein_pct: float
    carb_pct: float
    fat_pct: float
    protein_status: Literal["low","ok","high"]
    carb_status: Literal["low","ok","high"]
    fat_status: Literal["low","ok","high"]
    protein_g_status: Literal["low","ok","high"]
    fiber_g_status: Literal["low","ok","high"]
    notes: List[str] = []

class CoachRequest(BaseModel):
    food: str
    calories: int
    grams: int
    protein_g: int
    carbs_g: int
    fat_g: int
    fiber_g: int
    user: Optional[UserProfile] = None
    judgement: Optional[Judgement] = None

class CoachResponse(BaseModel):
    message: str
    used_llm: bool
    error: Optional[str] = None

class AnalyzeCoachResponse(BaseModel):
    label: str
    confidence: float
    grams: int
    calories: int
    protein_g: int
    fat_g: int
    carbs_g: int
    fiber_g: int
    judgement: Judgement
    coaching: str
    used_llm: bool
    llm_error: Optional[str] = None

class MealLogItem(BaseModel):
    id: str
    user_id: str
    timestamp: datetime
    label: str
    grams: int
    calories: int
    protein_g: int
    carbs_g: int
    fat_g: int
    fiber_g: int
    meta: Optional[Dict] = None

class MealLogCreate(BaseModel):
    user_id: str
    timestamp: datetime
    label: str
    grams: int
    calories: int
    protein_g: int
    carbs_g: int
    fat_g: int
    fiber_g: int
    meta: Optional[Dict] = None

class MealLogUpdate(BaseModel):  # 부분 업데이트 허용(이름/중량)
    grams: Optional[int] = None
    label: Optional[str] = None

class DailyTotals(BaseModel):
    calories: int
    protein_g: int
    carbs_g: int
    fat_g: int
    fiber_g: int

class DailySummaryResponse(BaseModel):
    user_id: str
    date: str
    totals: DailyTotals
    meals: List[MealLogItem]
    advice: Optional[str] = None

# ─────────────────────────────────────────────────────────────
# Simple in-memory store
# ─────────────────────────────────────────────────────────────
_MEAL_LOGS: Dict[str, Dict[str, List[MealLogItem]]] = {}

def _yyyy_mm_dd(dt: datetime) -> str: return dt.strftime("%Y-%m-%d")

def _append_meal(m: MealLogItem):
    d = _yyyy_mm_dd(m.timestamp)
    _MEAL_LOGS.setdefault(m.user_id, {}).setdefault(d, []).append(m)

def _sum_daily(lst: List[MealLogItem]) -> DailyTotals:
    return DailyTotals(
        calories = sum(x.calories for x in lst),
        protein_g = sum(x.protein_g for x in lst),
        carbs_g   = sum(x.carbs_g for x in lst),
        fat_g     = sum(x.fat_g for x in lst),
        fiber_g   = sum(x.fiber_g for x in lst),
    )

def _find_meal_ref(meal_id: str) -> Optional[Tuple[MealLogItem, List[MealLogItem], int]]:
    for user_map in _MEAL_LOGS.values():
        for lst in user_map.values():
            for i, m in enumerate(lst):
                if m.id == meal_id:
                    return m, lst, i
    return None

# ─────────────────────────────────────────────────────────────
# Health / misc
# ─────────────────────────────────────────────────────────────
@app.get("/health")
def health(): return {"status": "ok", "clip": _CLIP_OK}

@app.get("/labels")
def labels(): return {"labels": CANDIDATES}

@app.get("/cors-debug")
def cors_debug(req: Request):
    return {"origin_header": req.headers.get("origin"), "allowed": ALLOWED_ORIGINS}

@app.get("/llm-debug")
def llm_debug():
    key = os.getenv("OPENAI_API_KEY") or ""
    return {"env_seen": bool(key), "key_prefix": key[:7], "openai_import_ok": _OPENAI_IMPORT_OK}

# ─────────────────────────────────────────────────────────────
# KDRI/AMDR judgement (동일)
# ─────────────────────────────────────────────────────────────
KDRI_PROTEIN_RNI_G_PER_KG_PER_DAY = 0.91
KDRI_FIBER_AI_DAY = {"male": 25.0, "female": 20.0}
AMDR = {"carb": {"min":55.0,"max":65.0}, "fat":{"min":15.0,"max":30.0}, "protein":{"min":7.0,"max":20.0}}

def _derive_amdr_percentages(P:int,C:int,F:int)->Tuple[float,float,float]:
    Pk, Ck, Fk = max(0,P)*4, max(0,C)*4, max(0,F)*9
    tot = max(1, Pk+Ck+Fk)
    return round(Pk/tot*100,1), round(Ck/tot*100,1), round(Fk/tot*100,1)

def _status(x,lo,hi):
    if x < lo: return "low"
    if x > hi: return "high"
    return "ok"

def _per_meal_targets(user: Optional[UserProfile])->Tuple[Optional[float], float]:
    meals = (user.mealsPerDay if (user and user.mealsPerDay) else 3) or 3
    fiber_day = KDRI_FIBER_AI_DAY.get(user.sex, 22.5) if user else 22.5
    fpm = fiber_day / meals
    ppm = None
    if user and user.weightKg:
        ppm = KDRI_PROTEIN_RNI_G_PER_KG_PER_DAY * user.weightKg / meals
    return ppm, fpm

def compute_judgement(cal:int, P:int, C:int, F:int, Fi:int, user: Optional[UserProfile]) -> Judgement:
    pP, pC, pF = _derive_amdr_percentages(P,C,F)
    protein_status = _status(pP, AMDR["protein"]["min"], AMDR["protein"]["max"])
    carb_status    = _status(pC, AMDR["carb"]["min"], AMDR["carb"]["max"])
    fat_status     = _status(pF, AMDR["fat"]["min"], AMDR["fat"]["max"])
    ppm, fpm = _per_meal_targets(user)
    notes = []
    if ppm is not None:
        if P + 0.5 < ppm:   ps="low"; notes.append(f"단백질 목표≈{int(round(ppm))}g/끼 미달")
        elif P > ppm*1.5:   ps="high"; notes.append("단백질 절대량이 다소 높음")
        else:               ps="ok"
    else:
        ps = protein_status
    if Fi + 0.5 < fpm:      fis="low"; notes.append(f"식이섬유 목표≈{int(round(fpm))}g/끼 미달")
    elif Fi > fpm*1.8:      fis="high"; notes.append("식이섬유 절대량이 다소 높음")
    else:                   fis="ok"
    return Judgement(
        protein_pct=pP, carb_pct=pC, fat_pct=pF,
        protein_status=protein_status, carb_status=carb_status, fat_status=fat_status,
        protein_g_status=ps, fiber_g_status=fis, notes=notes
    )

# ─────────────────────────────────────────────────────────────
# Core: analyze & coach
# ─────────────────────────────────────────────────────────────
def _pick_mask(img: Image.Image):
    crop = img; chosen = None; bbox=None
    try:
        yolo = get_yolo()
        if yolo is not None:
            results = yolo.predict(source=np.array(img), conf=0.2, iou=0.45, imgsz=640, max_det=15, verbose=False)
            if results and len(results)>0:
                r = results[0]
                if hasattr(r, "masks") and r.masks is not None and hasattr(r.masks,"data"):
                    masks = r.masks.data
                    areas=[(m.float().sum().item(),i) for i,m in enumerate(masks)]
                    if areas:
                        areas.sort(reverse=True)
                        _, idx = areas[0]
                        m = masks[idx].cpu().numpy() > 0.5
                        chosen = m; crop = _safe_crop_by_mask(img, m)
                        bbox = _bbox_from_mask(m)
    except Exception as e:
        logger.warning("YOLO failed: %s", e)
    return crop, chosen, bbox

def _apply_alias_or_self(lbl: str) -> str:
    lbl = lbl.strip().lower()
    return ALIASES.get(lbl, lbl)

@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...),
                  assume_grams: Optional[int] = DEFAULT_ASSUME_GRAMS,
                  gramsBoost: float = 1.0):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "이미지 파일을 업로드하세요.")
    content = await file.read()
    if not content: raise HTTPException(400, "비어있는 파일입니다.")
    logger.info("Received file: %s, %d bytes", file.filename, len(content))

    img = _load_image_bytes(content); W,H = img.size
    crop, mask, bbox = _pick_mask(img)

    # 1) CNN 분류
    topk = _classify_pil(crop, topk=5)
    label_food101, prob = topk[0]
    simple = _map_food101_to_simple(label_food101)
    if simple not in NUTRITION_DB:
        simple = "unknown"

    cnn_candidates = []
    for lbl, p in topk:
        mapped = _map_food101_to_simple(lbl)
        cnn_candidates.append({"food101": lbl, "mapped": mapped, "prob": round(float(p), 4)})

    # 2) CLIP fallback (조건부)
    # - top1 신뢰도 낮거나(simple==unknown)일 때
    fallback_used = False
    clip_candidates = []
    CHOOSE_CLIP = (float(prob) < 0.60) or (simple == "unknown")
    if _CLIP_OK and CHOOSE_CLIP:
        try:
            clip_candidates = _clip_topk(crop, k=5)  # [{'label': 'burger', 'cos': 0.31}, ...]
            # 임계치
            tau_clip = float(os.getenv("CLIP_THRESHOLD", "0.30"))
            if clip_candidates and clip_candidates[0]["cos"] >= tau_clip:
                clip_pick = _apply_alias_or_self(clip_candidates[0]["label"])
                if clip_pick in NUTRITION_DB:
                    simple = clip_pick
                    fallback_used = True
        except Exception as e:
            logger.warning("CLIP fallback failed: %s", e)

    # 3) 온톨로지 폴백(여전히 unknown일 때)
    if simple == "unknown":
        # CNN/CLIP 후보중 표준 라벨이 있으면 우선순위대로 매핑
        PREFERRED = ["burger","pizza","rice","pasta","salad","soup","bread","fries",
                     "fried_chicken","bibimbap","bulgogi","kimchi_jjigae","steak","sandwich"]
        mapped_list = [c["mapped"] for c in cnn_candidates if c["mapped"] in NUTRITION_DB]
        mapped_list += [ _apply_alias_or_self(c["label"]) for c in clip_candidates ]
        for pref in PREFERRED:
            if pref in mapped_list:
                simple = pref
                fallback_used = True
                break

    # 4) grams 추정 (기존 로직 유지)
    if mask is not None:
        gm = estimate_grams_from_mask(simple, mask, (W, H), boost=gramsBoost)
        gb = estimate_grams_from_bbox(simple, bbox, (W, H), boost=gramsBoost) if bbox else 0
        grams = max(gm, gb)
    else:
        grams = _postprocess_grams(simple, int((assume_grams or DEFAULT_ASSUME_GRAMS) * gramsBoost))

    # 5) per-100g → 스케일 (FDC 실패 시 로컬 폴백)
    per100 = fdc_find_per100g(simple) or NUTRITION_DB.get(simple, NUTRITION_DB["unknown"])
    scaled = _scale_nutrition(per100, grams)

    # meta: 프론트 디버그/교정용 후보 전달
    meta = {
        "cnn_top5": cnn_candidates,
        "clip_top5": clip_candidates,
        "fallback_used": fallback_used,
        "has_clip": _CLIP_OK,
        "has_yolo": _HAS_YOLO,
    }

    return AnalyzeResponse(
        label=simple,
        confidence=float(round(prob, 3)),
        grams=grams,
        calories=scaled["calories"],
        protein_g=scaled["protein_g"],
        fat_g=scaled["fat_g"],
        carbs_g=scaled["carbs_g"],
        fiber_g=scaled["fiber_g"],
        meta=meta,
    )

@app.post("/coach", response_model=CoachResponse)
def coach(payload: CoachRequest = Body(...)):
    user = payload.user or UserProfile()
    j = payload.judgement or compute_judgement(payload.calories, payload.protein_g, payload.carbs_g, payload.fat_g, payload.fiber_g, user)

    def rule():
        tips=[]
        if j.fiber_g_status=="low": tips.append("식이섬유 보강을 권장합니다. 샐러드·통곡물·과일을 곁들이세요.")
        if j.protein_g_status=="low": tips.append("단백질 보강을 권장합니다. 달걀·두부·살코기를 추가하세요.")
        if j.carb_status=="high": tips.append("탄수화물 비중이 높습니다. 단백질·채소 비중을 늘려 균형을 맞추세요.")
        if j.fat_status=="high": tips.append("지방 비중이 높습니다. 튀김/기름진 조리를 줄여보세요.")
        if not tips: tips.append("권장 범위에 가깝습니다. 다음 끼니에서도 균형을 유지하세요.")
        return " ".join(tips[:2])

    if _OPENAI_IMPORT_OK:
        try:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key: raise RuntimeError("OPENAI_API_KEY not set")
            client = OpenAI(api_key=api_key)
            system = "역할: 영양 코치. 수치/판정은 이미 확정. 한국어 2문장 이내 권고. 과한 의료 주장 금지."
            msg = {
                "food": payload.food, "calories": payload.calories, "grams": payload.grams,
                "protein_g": payload.protein_g, "carbs_g": payload.carbs_g,
                "fat_g": payload.fat_g, "fiber_g": payload.fiber_g,
                "judgement": j.dict(), "user": (payload.user.dict() if payload.user else {})
            }
            rsp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role":"system","content":system},
                          {"role":"user","content":f"데이터:\n{json.dumps(msg, ensure_ascii=False)}"}],
                temperature=0.3,
            )
            content = (rsp.choices[0].message.content or "").strip()
            if not content: content = rule()
            return CoachResponse(message=content, used_llm=True, error=None)
        except Exception as e:
            logger.error("LLM failed: %s", e, exc_info=False)
            return CoachResponse(message=rule(), used_llm=False, error=str(e))
    return CoachResponse(message=rule(), used_llm=False, error="openai sdk import failed")

@app.post("/analyze-coach", response_model=AnalyzeCoachResponse)
async def analyze_coach(request: Request,
                        file: UploadFile = File(...),
                        assume_grams: Optional[int] = DEFAULT_ASSUME_GRAMS,
                        gramsBoost: float = 1.0,
                        sex: Optional[Literal["male","female"]] = None,
                        weightKg: Optional[float] = None,
                        mealsPerDay: Optional[int] = 3):
    res = await analyze(file=file, assume_grams=assume_grams, gramsBoost=gramsBoost)
    prof = UserProfile(sex=sex, weightKg=weightKg, mealsPerDay=mealsPerDay)
    j = compute_judgement(res.calories, res.protein_g, res.carbs_g, res.fat_g, res.fiber_g, prof)
    c = coach(CoachRequest(
        food=res.label, calories=res.calories, grams=res.grams,
        protein_g=res.protein_g, carbs_g=res.carbs_g, fat_g=res.fat_g, fiber_g=res.fiber_g,
        user=prof, judgement=j
    ))
    return AnalyzeCoachResponse(
        label=res.label, confidence=res.confidence, grams=res.grams,
        calories=res.calories, protein_g=res.protein_g, fat_g=res.fat_g, carbs_g=res.carbs_g, fiber_g=res.fiber_g,
        judgement=j, coaching=c.message, used_llm=c.used_llm, llm_error=c.error
    )

# ─────────────────────────────────────────────────────────────
# Meal log APIs (이름/중량 편집, 삭제 포함)
# ─────────────────────────────────────────────────────────────
@app.post("/meal-log", response_model=MealLogItem)
def post_meal_log(payload: MealLogCreate):
    per100 = None
    if payload.meta and isinstance(payload.meta, dict):
        per100 = payload.meta.get("per100")
    if not per100:
        per100 = fdc_find_per100g(payload.label) or NUTRITION_DB.get(payload.label, NUTRITION_DB["unknown"])

    mid = uuid.uuid4().hex
    scaled = _scale_nutrition(per100, payload.grams)
    m = MealLogItem(
        id=mid,
        user_id=payload.user_id,
        timestamp=payload.timestamp,
        label=payload.label,
        grams=payload.grams,
        calories=scaled["calories"],
        protein_g=scaled["protein_g"],
        carbs_g=scaled["carbs_g"],
        fat_g=scaled["fat_g"],
        fiber_g=scaled["fiber_g"],
        meta={**(payload.meta or {}), "per100": per100},
    )
    _append_meal(m)
    return m

@app.put("/meal-log/{meal_id}", response_model=MealLogItem)
def update_meal_log(meal_id: str = Path(...), payload: MealLogUpdate = Body(...)):
    found = _find_meal_ref(meal_id)
    if not found: raise HTTPException(404, "meal not found")
    m, _, _ = found

    # label 변경
    label_changed = False
    if payload.label is not None and payload.label.strip():
        new_label = _apply_alias_or_self(payload.label)
        if new_label != m.label:
            m.label = new_label
            label_changed = True

    # grams 변경
    if payload.grams is not None:
        if payload.grams <= 0:
            raise HTTPException(422, "grams must be > 0")
        m.grams = payload.grams

    # per100 선택: 라벨 변경 시 재조회
    if label_changed:
        per100 = fdc_find_per100g(m.label) or NUTRITION_DB.get(m.label, NUTRITION_DB["unknown"])
    else:
        per100 = (m.meta or {}).get("per100") or fdc_find_per100g(m.label) or NUTRITION_DB.get(m.label, NUTRITION_DB["unknown"])

    # 재계산
    scaled = _scale_nutrition(per100, m.grams)
    m.calories  = scaled["calories"]
    m.protein_g = scaled["protein_g"]
    m.carbs_g   = scaled["carbs_g"]
    m.fat_g     = scaled["fat_g"]
    m.fiber_g   = scaled["fiber_g"]
    m.meta = {**(m.meta or {}), "per100": per100}
    return m

@app.delete("/meal-log/{meal_id}", status_code=status.HTTP_200_OK)
def delete_meal_log(meal_id: str = Path(...)):
    found = _find_meal_ref(meal_id)
    if not found:
        raise HTTPException(404, "meal not found")
    m, lst, idx = found
    deleted = lst.pop(idx)
    return deleted

@app.get("/summary/daily", response_model=DailySummaryResponse)
def get_summary_daily(user_id: str, date: str):
    day_map = _MEAL_LOGS.get(user_id, {})
    meals = day_map.get(date, [])
    totals = _sum_daily(meals) if meals else DailyTotals(calories=0,protein_g=0,carbs_g=0,fat_g=0,fiber_g=0)
    advice = None
    if totals.calories > 2400: advice = "오늘 총 섭취 칼로리가 높은 편이에요. 채소·단백질 비중을 늘려 보세요."
    elif totals.fiber_g < 15: advice = "식이섬유가 부족해요. 샐러드·과일·통곡물을 곁들여 보세요."
    return DailySummaryResponse(user_id=user_id, date=date, totals=totals, meals=meals, advice=advice)

# ─────────────────────────────────────────────────────────────
# Daily summary analyze (LLM or rule) — 문장만(날짜/수치 제거)
# ─────────────────────────────────────────────────────────────
class DayAnalyzeReq(BaseModel):
    user_id: str
    date: str  # YYYY-MM-DD
    # 모델 선택 힌트 (프론트에서 내려줌)
    model: Optional[str] = None   # "llm" | "rule"
    use_llm: Optional[bool] = None
    watch_data: Optional[Dict[str, Any]] = None  # 워치 데이터 추가
    include_exercise_recommendation: Optional[bool] = False  # 운동 추천 포함 여부

class DayAnalyzeRes(BaseModel):
    # pydantic v2: 'model_used'가 protected 네임스페이스와 충돌 경고 → 해제
    model_config = ConfigDict(protected_namespaces=())
    user_id: str
    date: str
    model_used: str  # LLM or rule
    summary: str

@app.post("/summary/analyze", response_model=DayAnalyzeRes)
def analyze_day_summary(payload: DayAnalyzeReq):
    uid, day = payload.user_id, payload.date
    day_map = _MEAL_LOGS.get(uid, {})
    meals = day_map.get(day, [])
    totals = _sum_daily(meals) if meals else DailyTotals(calories=0,protein_g=0,carbs_g=0,fat_g=0,fiber_g=0)

    def rule_summary():
        tips = []
        if totals.fiber_g < 18: tips.append("식이섬유가 부족해요. 샐러드·과일·통곡물을 늘려보세요.")
        if totals.fat_g > (totals.protein_g + totals.fiber_g): tips.append("지방 비중이 높은 편입니다. 튀김/기름진 조리를 줄여보세요.")
        if totals.calories > 2400: tips.append("총 섭취 칼로리가 높아요. 채소·단백질 비중을 늘려 균형을 맞춰보세요.")
        if not meals: tips.append("등록된 식사가 없습니다. 사진으로 식사를 기록해보세요.")
        if not tips: tips.append("오늘 영양 균형이 비교적 안정적이에요. 같은 패턴을 유지해 보세요.")
        return " ".join(tips)

    # 프론트 힌트 기반으로 LLM 여부 결정
    want_llm = False
    if payload.model and isinstance(payload.model, str):
        want_llm = (payload.model.lower() == "llm")
    if payload.use_llm is True:
        want_llm = True

    if want_llm and _OPENAI_IMPORT_OK and os.getenv("OPENAI_API_KEY"):
        try:
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            
            # 워치 데이터와 식단 데이터를 종합한 프롬프트 구성
            system_prompt = """당신은 전문 영양 코치이자 운동 전문가입니다. 
사용자의 식단과 워치 데이터를 종합 분석하여 건강한 조언과 운동 추천을 제공해주세요.
- 한국어로 자연스럽게 작성
- 날짜나 정확한 수치는 언급하지 마세요
- 의학적 진단보다는 일반적인 건강 조언에 집중
- 구체적이고 실천 가능한 조언 제공"""
            
            # 식단 정보 구성
            meal_info = {
                "hasMeals": bool(meals),
                "totalCalories": totals.calories,
                "totalProtein": totals.protein_g,
                "totalCarbs": totals.carbs_g,
                "totalFat": totals.fat_g,
                "totalFiber": totals.fiber_g,
                "mealCount": len(meals)
            }
            
            # 워치 데이터가 있으면 포함
            watch_data = payload.watch_data
            if watch_data:
                meal_info["watchData"] = {
                    "totalSteps": watch_data.get("totalSteps", 0),
                    "burnedCalories": watch_data.get("totalCalories", 0),
                    "distanceKm": watch_data.get("totalDistance", 0),
                    "avgHeartRate": watch_data.get("avgHeartRate", 0),
                    "dataCount": watch_data.get("dataCount", 0)
                }
            
            # 운동 추천 포함 여부에 따른 프롬프트 조정
            include_exercise = payload.include_exercise_recommendation or False
            user_prompt = f"""다음은 오늘의 식단과 워치 데이터입니다:
{json.dumps(meal_info, ensure_ascii=False, indent=2)}

"""
            
            if include_exercise and watch_data:
                user_prompt += """위 데이터를 바탕으로 다음을 포함한 종합적인 건강 조언을 제공해주세요:
1. 식단 분석 및 영양 균형 평가
2. 활동량 분석 (걸음수, 소모 칼로리, 심박수 기반)
3. 개선 방안 및 건강한 식단 조언
4. 활동량에 맞는 운동 추천 (구체적인 운동 종류와 강도)
5. 전반적인 건강 상태 평가 및 주의사항

2-3문장으로 간결하게 작성해주세요."""
            else:
                user_prompt += """위 데이터를 바탕으로 식단 분석과 건강 조언을 2-3문장으로 간결하게 제공해주세요."""
            
            rsp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
            )
            text = (rsp.choices[0].message.content or "").strip()
            if text:
                return DayAnalyzeRes(user_id=uid, date=day, model_used="llm", summary=text)
        except Exception as e:
            logger.warning("daily analyze LLM failed: %s", e)

    return DayAnalyzeRes(user_id=uid, date=day, model_used="rule", summary=rule_summary())

# ─────────────────────────────────────────────────────────────
# External (Dadum-Back) proxy APIs: 조회/삭제 & 건강지표 참고 코칭
# ─────────────────────────────────────────────────────────────
class HealthListResponse(BaseModel):
    items: List[Dict] = []

@app.get("/external/health/{usersId}", response_model=HealthListResponse)
def external_health_list(usersId: str):
    """
    프론트가 이 엔드포인트만 치면 Dadum-Back에서 데이터 가져와 그대로 반환
    GET http://localhost:8080/api/v1/health/{usersId} 프록시
    """
    data = dadum_get_health_all(usersId)
    items = data.get("items", data) if isinstance(data, dict) else []
    return HealthListResponse(items=items)

class DeleteResponse(BaseModel):
    ok: bool = True

@app.delete("/external/health/{usersId}", response_model=DeleteResponse)
def external_health_delete_all(usersId: str):
    """
    Dadum-Back의 전체 삭제를 프록시
    DELETE http://localhost:8080/api/v1/health/{usersId}
    """
    dadum_delete_health_all(usersId)
    return DeleteResponse(ok=True)

class CoachWithHealthReq(BaseModel):
    food: str
    calories: int
    grams: int
    protein_g: int
    carbs_g: int
    fat_g: int
    fiber_g: int
    usersId: Optional[str] = None  # Dadum 사용자 ID

class CoachWithHealthRes(BaseModel):
    coaching: str
    used_llm: bool
    health_hint: Optional[str] = None

@app.post("/coach/with-health", response_model=CoachWithHealthRes)
def coach_with_health(req: CoachWithHealthReq):
    """
    Dadum-Back에서 불러온 건강지표(예: steps/sleep)를 요약해 코칭 문구에 덧붙임 (옵션)
    """
    health_hint = None
    if req.usersId:
        try:
            data = dadum_get_health_all(req.usersId)
            items = data.get("items", data) if isinstance(data, dict) else []
            steps_vals = [x.get("value", 0) for x in items if x.get("type") == "steps"]
            sleep_vals = [x.get("value", 0) for x in items if x.get("type") == "sleep"]
            avg_steps = int(sum(steps_vals) / max(1, len(steps_vals))) if steps_vals else 0
            avg_sleep = round(sum(sleep_vals) / max(1, len(sleep_vals)), 1) if sleep_vals else 0.0
            parts = []
            if avg_steps: parts.append(f"최근 평균 걸음수 {avg_steps}보")
            if avg_sleep: parts.append(f"최근 평균 수면 {avg_sleep}시간")
            if parts: health_hint = " / ".join(parts)
        except Exception as e:
            logger.warning("health hint build failed: %s", e)

    j = compute_judgement(req.calories, req.protein_g, req.carbs_g, req.fat_g, req.fiber_g, None)
    c = coach(CoachRequest(
        food=req.food, calories=req.calories, grams=req.grams,
        protein_g=req.protein_g, carbs_g=req.carbs_g, fat_g=req.fat_g, fiber_g=req.fiber_g,
        user=None, judgement=j
    ))
    coaching = f"[건강지표] {health_hint}. " + c.message if health_hint else c.message
    return CoachWithHealthRes(coaching=coaching, used_llm=c.used_llm, health_hint=health_hint)

# ─────────────────────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("calorie:app", host="0.0.0.0", port=8000, reload=True)