import gradio as gr
from transformers import pipeline

MODEL_ID = "username/turkish-news-classifier"

# Loaded once from the Hub at startup. top_k=None -> scores for all classes.
pipe = pipeline("text-classification", model=MODEL_ID, top_k=None)

# NOTE: keys must match the exact label strings produced by your LabelEncoder
# (i.e. your 13 folder/category names). Update this once the real category
# list is known; missing keys simply render with no emoji (see .get below).
EMOJI = {
    "spor": "⚽",
    "ekonomi": "💰",
    "siyaset": "🏛️",
    "saglik": "🏥",
    "teknoloji": "💻",
    "kultur": "🎭",
    "kultursanat": "🎭",
    "magazin": "🎬",
    "dunya": "🌍",
    "turkiye": "🇹🇷",
    "genel": "📰",
    "guncel": "📌",
    "planet": "🪐",
}


def classify(text: str) -> dict:
    """Take raw text and return a probability for each news category (for gr.Label)."""
    if not text or not text.strip():
        return {}
    scores = pipe(text)[0]  # [{'label': 'spor', 'score': 0.98}, ...]
    return {f'{EMOJI.get(d["label"], "")} {d["label"]}': d["score"] for d in scores}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=5, label="Text", placeholder="Bir Türkçe haber metni yapıştırın..."),
    outputs=gr.Label(num_top_classes=13, label="News Category"),
    title="Turkish News Category Classifier",
    description=("Based on dbmdz/bert-base-turkish-cased. 13 news category classes. Pass raw text — no preprocessing needed."),
    examples=[
        ["Rize'de cinayet: 1 ölü Rize'nin Ardeşen ilçesinde, tartışma üzerine bir kişi tabanca ile vurarak öldürdü."],
        ["Eyüp'te uyuşturucu operasyonu Eyüp'te düzenlenen operasyonda, 4 kilo 250 gram eroin ele geçirildi."],
        ["Çadır kentte yangın İslahiye ilçesinde, Suriyeli sığınmacıların kaldığı çadır kentte çıkan yangında, bir çocuk ağır yaralandı."],
        ["Korkutan kaza: 28 yaralı Adana'da tarım işçilerini taşıyan midibüs ile belediye otobüsünün çarpışması sonucu meydana gelen kazada 28 kişi yaralandı."],
    ],
)

if __name__ == "__main__":
    demo.launch()
