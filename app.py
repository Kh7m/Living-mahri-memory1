import os
import re
import asyncio
import shutil
import concurrent.futures
import requests
import PyPDF2
from openai import OpenAI
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import edge_tts
import replicate

DATA_DIR = "manuscripts"
MEDIA_DIR = "generated_media"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MEDIA_DIR, exist_ok=True)

REPLICATE_TOKEN = os.environ.get("REPLICATE_API_TOKEN", "")
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")

if REPLICATE_TOKEN:
    os.environ["REPLICATE_API_TOKEN"] = REPLICATE_TOKEN

chat_history = []


def find_portrait_image() -> str | None:
    for name in ["sulaiman_portrait.jpg", "sulaiman_portrait.jpeg", "sulaiman_portrait.png"]:
        p = os.path.join(DATA_DIR, name)
        if os.path.exists(p):
            return p
    return None


LOCAL_IMAGE_PATH = find_portrait_image()


def load_data_from_folder(folder_path: str = DATA_DIR):
    pdf_context = ""
    mahri_dictionary = ""
    if not os.path.exists(folder_path):
        return "", ""

    for filename in sorted(os.listdir(folder_path)):
        file_path = os.path.join(folder_path, filename)
        if not os.path.isfile(file_path):
            continue
        if filename.endswith(".txt"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    mahri_dictionary += f.read() + "\n"
            except Exception as e:
                print(f"⚠️ تعذر قراءة {filename}: {e}")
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

    # تقليل حجم النصوص في الذاكرة لتجنب تجاوز 512MB في الخطة المجانية
    pdf_context = pdf_context[:30000]
    mahri_dictionary = mahri_dictionary[:15000]
    return pdf_context, mahri_dictionary


pdf_content, mahri_rules_lang = load_data_from_folder(DATA_DIR)


def chunk_text(text: str, chunk_size: int = 350, overlap: int = 70):
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks


data_chunks = chunk_text(pdf_content, chunk_size=350, overlap=70)

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com"
)


def clean_text_for_tts(text: str) -> str:
    cleaned = re.sub(r"\[AUDIO:[^\]]*\]", "", text, flags=re.IGNORECASE)
    return cleaned.strip()


def sulaiman_talk(user_query: str, top_k: int = 5) -> str:
    if not data_chunks:
        return "ودك لا ذومه ورود هني لا"

    query_words = [w.strip() for w in user_query.split() if len(w.strip()) > 1]
    scored_chunks = []
    for chunk in data_chunks:
        score = sum(chunk.count(w) for w in query_words)
        scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    top_chunks = [c for s, c in scored_chunks[:top_k] if s > 0] or data_chunks[:top_k]
    combined_context = "\n\n[وثيقة تاريخية]: ".join(top_chunks)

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
{mahri_rules_lang[:4000]}

### Context extracted from your books (information):
{combined_context[:6000]}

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
    if len(chat_history) > 10:
        del chat_history[:-10]
    return reply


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
        print(f"⚠️ رد غير متوقع من Catbox ({res.status_code}): {res.text[:150]}")
    except Exception as e:
        print(f"⚠️ فشل رفع {file_path} إلى Catbox: {e}")
    return None


def transcribe_with_replicate(audio_file_path: str) -> str:
    if not REPLICATE_TOKEN:
        print("❌ REPLICATE_API_TOKEN غير مضبوط على Render")
        return ""
    audio_url = upload_to_catbox(audio_file_path)
    if not audio_url:
        print("❌ فشل رفع الملف الصوتي إلى Catbox")
        return ""
    try:
        output = replicate.run(
            "vaibhavs10/incredibly-fast-whisper:3ab86df6c8f54c11309d4d1f930ac292bad43ace52d10c80d87eb258b3c9f79c",
            input={
                "audio": audio_url,
                "task": "transcribe"
            }
        )
        if isinstance(output, dict):
            text = (output.get("text") or "").strip()
        else:
            text = str(output or "").strip()
        print(f"🎤 نص التفريغ الصوتي: {text}")
        return text
    except Exception as e:
        print(f"❌ خطأ في تفريغ الصوت عبر Replicate: {e}")
        return ""


def generate_talking_portrait_video(audio_path: str | None) -> str | None:
    if not audio_path or not os.path.exists(audio_path):
        return None
    if not LOCAL_IMAGE_PATH or not os.path.exists(LOCAL_IMAGE_PATH):
        return None
    if not REPLICATE_TOKEN:
        return None

    try:
        image_url = upload_to_catbox(LOCAL_IMAGE_PATH)
        audio_url = upload_to_catbox(audio_path)
        if not image_url or not audio_url:
            return None

        output = replicate.run(
            "cjwbw/sadtalker:a519cebd7c2b2de64488e7238a989b497ea1341418625836062c525be8675276",
            input={
                "source_image": image_url,
                "driven_audio": audio_url,
                "still": True,
                "preprocess": "crop"
            }
        )

        item = output[0] if isinstance(output, list) and len(output) > 0 else output
        video_url = getattr(item, "url", None) or str(item)
        if video_url and video_url.startswith("http"):
            return video_url
    except Exception as e:
        print(f"❌ خطأ أثناء توليد الفيديو عبر Replicate: {e}")

    return None


app = FastAPI(title="Living Mahri Memory API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/media", StaticFiles(directory=MEDIA_DIR), name="media")


class QueryRequest(BaseModel):
    query: str


def get_public_base_url() -> str:
    render_url = os.environ.get("RENDER_EXTERNAL_URL")
    if render_url:
        return render_url.rstrip("/")
    return "http://localhost:8000"


def build_response_payload(user_query: str) -> dict:
    text_res = sulaiman_talk(user_query)
    audio_file = text_to_speech(text_res)
    base_url = get_public_base_url()
    audio_url = f"{base_url}/media/{os.path.basename(audio_file)}" if audio_file else None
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
    return build_response_payload(request.query)


@app.post("/chat-audio")
async def chat_audio_endpoint(file: UploadFile = File(...)):
    safe_name = os.path.basename(file.filename or "audio.m4a")
    temp_audio_path = os.path.join(MEDIA_DIR, f"temp_{safe_name}")
    try:
        with open(temp_audio_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        file_size = os.path.getsize(temp_audio_path) if os.path.exists(temp_audio_path) else 0
        print(f"📥 استلام ملف صوتي: {safe_name} | الحجم: {file_size} بايت")
        if file_size == 0:
            return {"text": "لم أتمكن من التقاط الصوت بوضوح، أعد المحاولة.", "audio_url": None, "video_url": None}

        user_spoken_text = transcribe_with_replicate(temp_audio_path)
        if not user_spoken_text:
            return {"text": "لم أتمكن من التقاط الصوت بوضوح، أعد المحاولة.", "audio_url": None, "video_url": None}

        return build_response_payload(user_spoken_text)
    except Exception as e:
        print(f"❌ خطأ في chat-audio: {e}")
        raise HTTPException(status_code=500, detail=f"خطأ في معالجة الصوت: {str(e)}")
    finally:
        if os.path.exists(temp_audio_path):
            try:
                os.remove(temp_audio_path)
            except Exception:
                pass
