from pydantic import BaseModel


class Prediction(BaseModel):
    label: int
    class_name: str
    confidence: float


class PredictionResponse(BaseModel):
    predictions: list[Prediction]
    top_prediction: Prediction | None
    num_frames: int
    image_size: int
    device: str
    is_confident: bool = True
    motion_score: float = 0.0
    detail: str | None = None


class TextLookupRequest(BaseModel):
    text: str


class SignVideo(BaseModel):
    word: str
    video_url: str
    filename: str


class TextLookupResponse(BaseModel):
    query: str
    found: bool
    match: SignVideo | None
    suggestions: list[SignVideo] = []
