[app.py](https://github.com/user-attachments/files/36559947/app.py)
"""
AI Router & Feedback Loop - Backend Mimarisi
==============================================
Bu servis:
  1. Gelen prompt'u analiz ederek en uygun modeli seçer (Router).
  2. Model başarısız olursa canlı olarak alternatif modele geçiş yapar (Failover).
  3. Kullanıcı geri bildirimi ile modellerin başarı oranını günceller (Feedback Loop),
     düşük güvenilirlikli kullanıcıların feedback'lerini filtreler (Anti-Gaming).

Çalıştırmak için:
    pip install fastapi uvicorn
    uvicorn app:app --reload --port 8000

Test için (Swagger UI):
    http://127.0.0.1:8000/docs
"""

import logging
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 1. LOGLAMA YAPILANDIRMASI
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ai_router")

app = FastAPI(
    title="AI Router & Feedback Loop",
    description="Prompt'a göre model seçen, failover yapan ve feedback ile öğrenen yönlendirici servis.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# 2. MODEL METRİKLERİ VE MOCK VERİ TABANI
# ---------------------------------------------------------------------------

class ModelCategory(str, Enum):
    CODING = "coding"
    CREATIVE = "creative"
    GENERAL = "general"


class ModelInfo(BaseModel):
    name: str
    description: str
    success_rate: float  # 0.0 - 1.0 arası
    cost_tier: str        # "low" | "medium" | "high"


# Modeller: in-memory "veritabanı" (gerçek projede Redis/Postgres olurdu)
MODEL_DB: Dict[str, ModelInfo] = {
    "Model_Alpha": ModelInfo(
        name="Model_Alpha",
        description="Hızlı ve ucuz, genel amaçlı sorular için ideal.",
        success_rate=0.80,
        cost_tier="low",
    ),
    "Model_Beta": ModelInfo(
        name="Model_Beta",
        description="Kodlama görevlerinde en iyisi, pahalı.",
        success_rate=0.80,
        cost_tier="high",
    ),
    "Model_Gamma": ModelInfo(
        name="Model_Gamma",
        description="Yaratıcı yazarlıkta en iyisi, orta maliyetli.",
        success_rate=0.80,
        cost_tier="medium",
    ),
}

# Her kategori için tercih sırası (en uygun -> en az uygun).
# Router bu listenin başını seçer; failover bu listede sıradaki en iyi
# (başarı oranına göre) modeli seçer.
CATEGORY_PREFERENCE: Dict[ModelCategory, List[str]] = {
    ModelCategory.CODING: ["Model_Beta", "Model_Gamma", "Model_Alpha"],
    ModelCategory.CREATIVE: ["Model_Gamma", "Model_Beta", "Model_Alpha"],
    ModelCategory.GENERAL: ["Model_Alpha", "Model_Gamma", "Model_Beta"],
}

# ---------------------------------------------------------------------------
# 3. KULLANICI GÜVEN SKORU (MOCK)
# ---------------------------------------------------------------------------
# Gerçek sistemde bu, kullanıcının geçmiş feedback tutarlılığına göre
# ayrı bir modülle hesaplanır. Burada mock/varsayılan değerler kullanıyoruz.
USER_TRUST_DB: Dict[str, float] = {
    "user_reliable": 0.90,
    "user_average": 0.60,
    "user_suspicious": 0.20,
}
DEFAULT_TRUST_SCORE = 0.50  # Sistemde kaydı olmayan kullanıcılar için varsayılan

TRUST_THRESHOLD = 0.5   # Bu eşiğin altındaki kullanıcıların feedback'i ağırlığa katılmaz
LEARNING_RATE = 0.30    # Feedback'in success_rate üzerindeki maksimum etkisi (alpha katsayısı)


def get_trust_score(user_id: str) -> float:
    return USER_TRUST_DB.get(user_id, DEFAULT_TRUST_SCORE)


# ---------------------------------------------------------------------------
# 4. NİYET ANALİZİ (INTENT ANALYSIS) - basit anahtar kelime tabanlı
# ---------------------------------------------------------------------------
CODING_KEYWORDS = ["kod", "code", "function", "bug", "fonksiyon", "hata", "script", "api", "class"]
CREATIVE_KEYWORDS = ["hikaye", "yaz", "şiir", "story", "poem", "senaryo", "roman", "masal"]


def analyze_intent(prompt: str) -> ModelCategory:
    """
    Basit kelime analizi ile prompt'un kategorisini belirler.
    Not: Gerçek üretimde burası küçük bir LLM sınıflandırıcı (intent classifier)
    ile değiştirilebilir; fonksiyon imzası ve dönüş tipi aynı kalacağı için
    router mantığı etkilenmez.
    """
    lowered = prompt.lower()

    if any(keyword in lowered for keyword in CODING_KEYWORDS):
        return ModelCategory.CODING
    if any(keyword in lowered for keyword in CREATIVE_KEYWORDS):
        return ModelCategory.CREATIVE
    return ModelCategory.GENERAL


def select_best_model(category: ModelCategory, exclude: Optional[List[str]] = None) -> str:
    """
    Verilen kategori için, 'exclude' listesindeki modeller hariç,
    tercih sırasına göre en uygun modeli seçer. Eş öncelikli durumlarda
    (failover senaryosunda) kalan adaylar arasından success_rate'i en
    yüksek olan tercih edilir.
    """
    exclude = exclude or []
    preference_list = CATEGORY_PREFERENCE[category]
    candidates = [m for m in preference_list if m not in exclude]

    if not candidates:
        raise HTTPException(status_code=503, detail="Uygun alternatif model bulunamadı.")

    # Kategori sırasını temel al, ama success_rate'e göre yeniden sırala
    # (en güncel performansı yansıtması için).
    candidates.sort(key=lambda m: MODEL_DB[m].success_rate, reverse=True)
    return candidates[0]


# ---------------------------------------------------------------------------
# 5. PYDANTIC ŞEMALARI (REQUEST / RESPONSE)
# ---------------------------------------------------------------------------

class RouteRequest(BaseModel):
    prompt: str = Field(..., min_length=1, example="Bu fonksiyondaki bug'ı bulur musun?")
    user_id: Optional[str] = Field(default=None, example="user_average")


class RouteResponse(BaseModel):
    prompt: str
    detected_category: ModelCategory
    selected_model: str
    model_info: ModelInfo
    reasoning: str


class SwitchRequest(BaseModel):
    prompt: str
    failed_model: str = Field(..., example="Model_Beta")
    user_id: Optional[str] = None


class SwitchResponse(BaseModel):
    prompt: str
    failed_model: str
    new_model: str
    model_info: ModelInfo
    reasoning: str


class FeedbackRequest(BaseModel):
    user_id: str = Field(..., example="user_reliable")
    model_name: str = Field(..., example="Model_Beta")
    prompt: str
    success: bool = Field(..., description="True: model başarılı oldu, False: başarısız oldu")
    preferred_alternative: Optional[str] = Field(
        default=None, description="success=False ise, kullanıcının önerdiği daha iyi model (opsiyonel)"
    )


class FeedbackResponse(BaseModel):
    accepted_for_scoring: bool
    user_trust_score: float
    model_name: str
    old_success_rate: float
    new_success_rate: Optional[float]
    message: str


# ---------------------------------------------------------------------------
# 6. ENDPOINT: /api/route
# ---------------------------------------------------------------------------

@app.post("/api/route", response_model=RouteResponse, tags=["Router"])
def route_prompt(request: RouteRequest):
    category = analyze_intent(request.prompt)
    selected_model = select_best_model(category)
    info = MODEL_DB[selected_model]

    reasoning = (
        f"Prompt '{category.value}' kategorisine ait anahtar kelimeler içeriyor. "
        f"Bu kategori için tercih sırası: {CATEGORY_PREFERENCE[category]}. "
        f"Güncel success_rate'lere göre en iyi seçim: {selected_model} "
        f"({info.success_rate:.2f})."
    )

    logger.info(
        "ROUTE | user=%s | category=%s | selected=%s | success_rate=%.2f",
        request.user_id or "anonymous",
        category.value,
        selected_model,
        info.success_rate,
    )

    return RouteResponse(
        prompt=request.prompt,
        detected_category=category,
        selected_model=selected_model,
        model_info=info,
        reasoning=reasoning,
    )


# ---------------------------------------------------------------------------
# 7. ENDPOINT: /api/switch  (Canlı Failover)
# ---------------------------------------------------------------------------

@app.post("/api/switch", response_model=SwitchResponse, tags=["Failover"])
def switch_model(request: SwitchRequest):
    if request.failed_model not in MODEL_DB:
        raise HTTPException(status_code=404, detail=f"'{request.failed_model}' tanımlı bir model değil.")

    category = analyze_intent(request.prompt)
    new_model = select_best_model(category, exclude=[request.failed_model])
    info = MODEL_DB[new_model]

    reasoning = (
        f"'{request.failed_model}' başarısız oldu. Kategori: '{category.value}'. "
        f"'{request.failed_model}' hariç tutulduğunda, en yüksek success_rate'e sahip "
        f"alternatif: {new_model} ({info.success_rate:.2f})."
    )

    logger.warning(
        "FAILOVER | user=%s | failed=%s | new=%s | category=%s",
        request.user_id or "anonymous",
        request.failed_model,
        new_model,
        category.value,
    )

    return SwitchResponse(
        prompt=request.prompt,
        failed_model=request.failed_model,
        new_model=new_model,
        model_info=info,
        reasoning=reasoning,
    )


# ---------------------------------------------------------------------------
# 8. ENDPOINT: /api/feedback  (Feedback Loop + Anti-Gaming Filtresi)
# ---------------------------------------------------------------------------
#
# GÜNCELLEME FORMÜLÜ (ağırlıklı ortalama / exponential moving average):
#
#   alpha = LEARNING_RATE * trust_score
#   new_success_rate = old_success_rate * (1 - alpha) + feedback_value * alpha
#
#   feedback_value = 1.0  -> "başardı"
#   feedback_value = 0.0  -> "başaramadı"
#
# Mantık: Kullanıcının trust_score'u ne kadar yüksekse, feedback'i success_rate
# üzerinde o kadar büyük ağırlığa (alpha) sahip olur. trust_score <= 0.5 olan
# kullanıcıların feedback'i loglanır ama alpha=0 kabul edilerek skor değişmez.
# ---------------------------------------------------------------------------

@app.post("/api/feedback", response_model=FeedbackResponse, tags=["Feedback"])
def submit_feedback(request: FeedbackRequest):
    if request.model_name not in MODEL_DB:
        raise HTTPException(status_code=404, detail=f"'{request.model_name}' tanımlı bir model değil.")

    trust_score = get_trust_score(request.user_id)
    model = MODEL_DB[request.model_name]
    old_rate = model.success_rate

    logger.info(
        "FEEDBACK RECEIVED | user=%s (trust=%.2f) | model=%s | success=%s | preferred_alt=%s",
        request.user_id,
        trust_score,
        request.model_name,
        request.success,
        request.preferred_alternative,
    )

    if trust_score <= TRUST_THRESHOLD:
        # Anti-gaming: düşük güvenilirlikli kullanıcının feedback'i skorlamaya katılmaz.
        logger.warning(
            "FEEDBACK IGNORED (low trust) | user=%s | trust=%.2f <= threshold=%.2f",
            request.user_id, trust_score, TRUST_THRESHOLD,
        )
        return FeedbackResponse(
            accepted_for_scoring=False,
            user_trust_score=trust_score,
            model_name=request.model_name,
            old_success_rate=old_rate,
            new_success_rate=None,
            message=(
                f"Feedback loglandı fakat kullanıcının trust_score'u ({trust_score:.2f}) "
                f"eşik değerinin ({TRUST_THRESHOLD}) altında/eşit olduğu için "
                f"model başarı oranını etkilemedi."
            ),
        )

    # Trust_score yeterli -> ağırlıklı güncelleme uygula
    alpha = LEARNING_RATE * trust_score
    feedback_value = 1.0 if request.success else 0.0
    new_rate = old_rate * (1 - alpha) + feedback_value * alpha
    new_rate = max(0.0, min(1.0, new_rate))  # 0-1 aralığında sınırla

    model.success_rate = new_rate

    logger.info(
        "SUCCESS_RATE UPDATED | model=%s | alpha=%.3f | %.3f -> %.3f",
        request.model_name, alpha, old_rate, new_rate,
    )

    # Eğer kullanıcı başarısız dedi ve alternatif önerdiyse, bunu da logla
    # (ileride bu veriyle CATEGORY_PREFERENCE dinamik olarak da güncellenebilir).
    if not request.success and request.preferred_alternative:
        logger.info(
            "USER SUGGESTION | '%s' yerine '%s' önerildi (prompt kategorisi: %s)",
            request.model_name,
            request.preferred_alternative,
            analyze_intent(request.prompt).value,
        )

    return FeedbackResponse(
        accepted_for_scoring=True,
        user_trust_score=trust_score,
        model_name=request.model_name,
        old_success_rate=old_rate,
        new_success_rate=new_rate,
        message=(
            f"Feedback kabul edildi. alpha={alpha:.3f} ile success_rate "
            f"{old_rate:.3f} -> {new_rate:.3f} olarak güncellendi."
        ),
    )


# ---------------------------------------------------------------------------
# 9. YARDIMCI ENDPOINT'LER (İzleme / Test amaçlı)
# ---------------------------------------------------------------------------

@app.get("/api/models", response_model=Dict[str, ModelInfo], tags=["Monitoring"])
def list_models():
    """Güncel model durumlarını (success_rate dahil) görüntüler."""
    return MODEL_DB


@app.get("/api/users/{user_id}/trust", tags=["Monitoring"])
def get_user_trust(user_id: str):
    return {"user_id": user_id, "trust_score": get_trust_score(user_id)}


@app.get("/", tags=["Monitoring"])
def root():
    return {
        "service": "AI Router & Feedback Loop",
        "time": datetime.utcnow().isoformat(),
        "endpoints": ["/api/route", "/api/switch", "/api/feedback", "/api/models", "/docs"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
