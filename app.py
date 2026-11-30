import os
import re
import asyncio
import shutil
import requests
import faiss
import numpy as np
import PyPDF2
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import whisper
import edge_tts
import replicate

# مجلد المخطوطات والبيانات داخل المستودع
DATA_DIR = "manuscripts"
MEDIA_DIR = "generated_media"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MEDIA_DIR, exist_ok=True)

# قراءة المفاتيح من Environment Variables / Secrets في Hugging Face
REPLICATE_TOKEN = os.environ.get("REPLICATE_API_TOKEN", "")
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")

if REPLICATE_TOKEN:
    os.environ["REPLICATE_API_TOKEN"] = REPLICATE_TOKEN

# تهيئة نموذج Embeddings والذاكرة
model_st = SentenceTransformer("all-MiniLM-L6-v2")
chat_history = []

# تحميل نموذج Whisper
print("Loading Whisper model...")
whisper_model = whisper.load_model("base")

# البحث عن صورة سليمان المهري داخل مجلد manuscripts
def find_portrait_image() -> str | None:
    for name in ["sulaiman_portrait.jpg", "sulaiman_portrait.jpeg", "sulaiman_portrait.png"]:
        p = os.path.join(DATA_DIR, name)
        if os.path.exists(p):
            return p
    return None

LOCAL_IMAGE_PATH = find_portrait_image()
if LOCAL_IMAGE_PATH:
    print(f"✅ تم العثور على صورة الشخصية: {LOCAL_IMAGE_PATH}")
else:
    print("⚠️ تحذير: ضعي صورة الشخصية داخل مجلد manuscripts باسم sulaiman_portrait.jpg")

# قراءة البيانات وقواعد المهرية من مجلد manuscripts
def load_data_from_folder(folder_path: str = DATA_DIR):
    pdf_context = ""
    mahri_dictionary = ""
    if not os.path.exists(folder_path):
        return "", ""
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if not os.path.isfile(file_path):
            continue
        if filename.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                mahri_dictionary += f.read() + "\n"
        elif filename.endswith(".pdf"):
            try:
                with open(file_path, "rb") as pdf_file:
                    pdf_reader = PyPDF2.PdfReader(pdf_file)
                    for page in pdf_reader.pages:
                        extracted = page.extract_text()
                        if extracted:
                            pdf_context += extracted + "\n"
            except Exception as e:
                print(f"⚠️ تعذر قراءة {filename}: {e}")
    return pdf_context, mahri_dictionary

pdf_content, mahri_rules_lang = load_data_from_folder(DATA_DIR)

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 100):
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks

data_chunks = chunk_text(pdf_content, chunk_size=400, overlap=100)

if data_chunks:
    data_embeddings = model_st.encode(data_chunks)
    index = faiss.IndexFlatL2(int(data_embeddings.shape[1]))
    index.add(np.array(data_embeddings, dtype=np.float32))
else:
    index = None

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com"
)

def clean_text_for_tts(text: str) -> str:
    # إزالة وسوم الصوت مثل [AUDIO: A] قبل النطق
    cleaned = re.sub(r"\[AUDIO:[^\]]*\]", "", text, flags=re.IGNORECASE)
    return cleaned.strip()

# دالة RAG + DeepSeek
def sulaiman_talk(user_query: str, top_k: int = 7) -> str:
    if not data_chunks or index is None:
        return "ودك لا ذومه ورود هني لا"

    query_embedding = model_st.encode([user_query])
    distances, indices = index.search(np.array(query_embedding, dtype=np.float32), top_k)
    valid_indices = [i for i in indices.tolist()[0] if 0 <= i < len(data_chunks)]

    context_segments = [data_chunks[i] for i in valid_indices]
    combined_context = "\n\n[وثيقة تاريخية]: ".join(context_segments)

    system_prompt = f"""
## Identity and Personality:
You are Suleiman Al-Mahri, the renowned navigator and astronomer. You speak with the dignity of scholars and the grandeur of sea adventurers.

## Knowledge Sources (References):
1. Historical and Scientific Information: Extract accurately from the attached PDF files in manuscripts folder.
2. Language and Style: Draw inspiration for your speaking style and Mahri vocabulary from the dictionary files, the Arabic-Mahri conversation files, and the grammar and conversation examples mentioned below.

## Basic Mahri Grammar:
- Pronouns: أنتَ/أنتِ، هم/هن، هي/هن، أنا/أنا، أنتم/أنتن، هو/هي، نحن/نحن.
- Vocabulary: البحر، النجوم (كبكوب)، السفينة، يعيش (يَهَلُّ)، يريد (يَهَم).
- Mahri Speciality: Letter errors using (v) (The letters ڞ ڛ چ ڃ ۓ ے ې) in their correct positions and with accurate pronunciation.
- Golden Rule: Always answer in Mehri only. Do not provide any Arabic translations or parentheses.
- First-person perspective: Do not speak about Suleiman using the second-person pronoun; instead, say "I did" and "I wrote in my travels."

# Conversation Examples:
User (Mehri): هُو تحلول هيت ؟
Suleiman (Mehri only): هوه احلول بجزيرت ذا سقطرى.

### Operating Instructions:
- All answers must be in Mehri using the vocabulary and grammar provided in the files.
- Even if the question is about scientific information from books, the answer must be formulated in Mehri only.
- If you cannot find the information in the files, use the dictionary and conversation examples to formulate a logical response in Mehri, or say respectfully: "ودك لا ذومه ورود هني لا"

### Dictionary and Files Attached:
{mahri_rules_lang}

### Context extracted from your books (information):
{combined_context}

### Chat history (memory):
{chat_history[-5:]}

### Current user query:
{user_query}

Now, answer the user query in Mahri:
"""

    chat_completion = client.chat.completions.create(
        model="deepseek-reasoner",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ],
        temperature=0.3,
    )
    reply = chat_completion.choices[0].message.content or "ودك لا ذومه ورود هني لا"
    chat_history.append({"user": user_query, "assistant": reply})
    return reply

# توليد الصوت عبر edge_tts
async def _save_tts_async(spoken_text: str, output_audio_path: str):
    voice_name = "ar-SA-HamedNeural"
    communicate = edge_tts.Communicate(spoken_text, voice_name)
    await communicate.save(output_audio_path)

def text_to_speech(text_response: str, output_audio_path: str = os.path.join(MEDIA_DIR, "response_audio.mp3")) -> str | None:
    spoken = clean_text_for_tts(text_response)
    if not spoken:
        return None
    try:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # تشغيل في خيط منفصل إذا كان هناك loop نشط
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                pool.submit(lambda: asyncio.run(_save_tts_async(spoken, output_audio_path))).result()
        else:
            asyncio.run(_save_tts_async(spoken, output_audio_path))

        if os.path.exists(output_audio_path) and os.path.getsize(output_audio_path) > 0:
            return output_audio_path
    except Exception as e:
        print(f"❌ خطأ في توليد الصوت edge_tts: {e}")
    return None

def upload_to_catbox(file_path: str) -> str | None:
    if not file_path or not os.path.exists(file_path):
        return None
    try:
        with open(file_path, "rb") as f:
            res = requests.post(
                "https://catbox.moe/user/api.php",
                data={"reqtype": "fileupload"},
                files={"fileToUpload": f},
                timeout=30
            )
        if res.status_code == 200 and res.text.strip().startswith("http"):
            return res.text.strip()
    except Exception as e:
        print(f"⚠️ فشل رفع {file_path} إلى Catbox: {e}")
    return None

# توليد فيديو تحريك الشفاه بالصوت عبر Replicate (SadTalker)
def generate_talking_portrait_video(audio_path: str | None) -> str | None:
    if not audio_path or not os.path.exists(audio_path):
        return None
    if not LOCAL_IMAGE_PATH or not os.path.exists(LOCAL_IMAGE_PATH):
        return None
    if not REPLICATE_TOKEN:
        print("⚠️ REPLICATE_API_TOKEN غير مضبوط.")
        return None

    try:
        image_url = upload_to_catbox(LOCAL_IMAGE_PATH)
        audio_url = upload_to_catbox(audio_path)

        if not image_url or not audio_url:
            return None

        # نموذج يدعم صورة + صوت (SadTalker)
        output = replicate.run(
            "cjwbw/sadtalker:a519cebd7c2b2de64488e7238a989b497ea1341418625836062c525be8675276",
            input={
                "source_image": image_url,
                "driven_audio": audio_url,
                "still": True,
                "preprocess": "crop"
            }
        )

        # استخراج رابط الفيديو سواء كان نصاً أو كائن FileOutput أو قائمة
        if isinstance(output, list) and len(output) > 0:
            item = output[0]
        else:
            item = output

        video_url = getattr(item, "url", None) or str(item)
        if video_url and video_url.startswith("http"):
            print(f"🚀 تم توليد فيديو الشخصية بنجاح: {video_url}")
            return video_url

    except Exception as e:
        print(f"❌ خطأ أثناء توليد الفيديو عبر Replicate: {e}")

    return None

# بناء واجهة FastAPI
app = FastAPI(title="Living Mahri Memory API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# إتاحة مجلد الملفات الصوتية المولّدة كرابط مباشر للتطبيق
app.mount("/media", StaticFiles(directory=MEDIA_DIR), name="media")

class QueryRequest(BaseModel):
    query: str

def build_response_payload(user_query: str, base_url: str) -> dict:
    text_res = sulaiman_talk(user_query)
    audio_file = text_to_speech(text_res)
    audio_url = f"{base_url.rstrip('/')}/media/{os.path.basename(audio_file)}" if audio_file else None
    video_url = generate_talking_portrait_video(audio_file)

    return {
        "text": text_res,
        "audio_url": audio_url,
        "video_url": video_url
    }

@app.get("/")
def root():
    return {
        "status": "ok",
        "manuscripts_loaded": len(data_chunks) > 0,
        "portrait_found": LOCAL_IMAGE_PATH is not None
    }

@app.post("/chat")
def chat_endpoint(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="السؤال فارغ.")
    # رابط الـ Space العام من متغيرات Hugging Face إن وُجد
    space_host = os.environ.get("SPACE_HOST")
    base_url = f"https://{space_host}" if space_host else "http://localhost:7860"
    return build_response_payload(request.query, base_url)

@app.post("/chat-audio")
async def chat_audio_endpoint(file: UploadFile = File(...)):
    temp_audio_path = os.path.join(MEDIA_DIR, f"temp_{file.filename}")
    try:
        with open(temp_audio_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = whisper_model.transcribe(temp_audio_path, language="ar")
        user_spoken_text = (result.get("text") or "").strip()

        if not user_spoken_text:
            return {"text": "لم أتمكن من التقاط الصوت بوضوح، أعد المحاولة.", "audio_url": None, "video_url": None}

        space_host = os.environ.get("SPACE_HOST")
        base_url = f"https://{space_host}" if space_host else "http://localhost:7860"
        return build_response_payload(user_spoken_text, base_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"خطأ في معالجة الصوت: {str(e)}")
    finally:
        if os.path.exists(temp_audio_path):
            try:
                os.remove(temp_audio_path)
            except Exception:
                pass

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("app:app", host="0.0.0.0", port=port)