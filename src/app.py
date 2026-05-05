import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "outputs/turkish_model/checkpoint-4353"
BASE_MODEL = "dbmdz/bert-base-turkish-cased"
THRESHOLD = 0.15

st.set_page_config(page_title="İntihar Eğilimi", page_icon="🧠")

st.title("🧠 İntihar Eğilimi Tespiti")
st.write("Girilen metin analiz edilir ve risk durumu tahmin edilir.")

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

text = st.text_area("Metin gir:")

if st.button("Tahmin Et"):
    if not text.strip():
        st.warning("Metin gir")
    else:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)[0]

        risk_yok = probs[0].item()
        risk_var = probs[1].item()

        pred = 1 if (risk_var > risk_yok and risk_var > 0.5) else 0

        if pred == 1:
            st.error(f"⚠️ Risk VAR (%{risk_var*100:.2f})")
        else:
            st.success(f"✅ Risk YOK (%{risk_yok*100:.2f})")

        st.write("Risk Yok:", f"%{risk_yok*100:.2f}")
        st.write("Risk Var:", f"%{risk_var*100:.2f}")
st.markdown("""
<div style="margin-top:30px; font-size:13px; color:red; text-align:center;">
⚠️ Bu sistem klinik teşhis aracı değildir. Akademik proje kapsamında geliştirilmiştir.
</div>
""", unsafe_allow_html=True)
