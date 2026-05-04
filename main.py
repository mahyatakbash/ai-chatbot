from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from io import BytesIO
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq
import os
import logging
import time

# ================== CONFIG ==================
MAX_HISTORY = 12
RATE_LIMIT_REQUESTS = 5
RATE_LIMIT_WINDOW = 60
MAX_IMAGE_SIZE_MB = 5
MODEL_NAME = "llama-3.1-8b-instant"
TEMPERATURE = 0.5
MAX_TOKENS = 800

# ================== ENV ==================
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise RuntimeError("GROQ_API_KEY missing in .env file")

# ================== LOGGING ==================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("app.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ================== FASTAPI ==================
app = FastAPI(title="Professional AI Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================== DEVICE ==================
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {device}")

# ================== LOAD BLIP ==================
try:
    logger.info("Loading BLIP model...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    ).to(device)
except Exception as e:
    logger.critical(f"BLIP load failed: {e}")
    raise RuntimeError("BLIP model failed to load. Check connection or cache.")

# ================== GROQ CLIENT ==================
try:
    client = Groq(api_key=groq_api_key)
    logger.info("Groq API client initialized successfully.")
except Exception as e:
    logger.error(f"Groq client initialization failed: {e}")
    raise RuntimeError("Groq client failed — Check API key or network.")

# ================== MEMORY ==================
conversations = {}
user_last_requests = {}

# ================== SYSTEM PROMPT ==================
SYSTEM_PROMPT = """
You are a professional multilingual AI assistant.
Respond in the user's language (Persian or English).
Be clear, structured, helpful, and polite.
"""

# ================== RATE LIMIT ==================
def check_rate_limit(user_id: str):
    now = time.time()

    if user_id not in user_last_requests:
        user_last_requests[user_id] = []

    user_last_requests[user_id] = [
        t for t in user_last_requests[user_id] if now - t < RATE_LIMIT_WINDOW
    ]

    if len(user_last_requests[user_id]) >= RATE_LIMIT_REQUESTS:
        return False

    user_last_requests[user_id].append(now)
    return True

# ================== MODELS ==================
class ChatRequest(BaseModel):
    user_id: str = "default_user"
    message: str


# ================== HOME ==================
@app.get("/")
def home():
    return {"message": "AI Chatbot Service is running 🚀"}


# ================== CHAT ==================
@app.post("/chat")
async def chat_endpoint(chat_data: ChatRequest):
    user_id = chat_data.user_id
    msg = chat_data.message

    logger.info(f"CHAT | user={user_id} | message={msg}")

    # Rate limit
    if not check_rate_limit(user_id):
        raise HTTPException(429, "Too many requests. Please wait a moment.")

    # Initialize memory if new user
    if user_id not in conversations:
        conversations[user_id] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Add user message
    conversations[user_id].append({"role": "user", "content": msg})

    # Trim history to prevent token overflow
    if len(conversations[user_id]) > MAX_HISTORY:
        conversations[user_id] = (
            [conversations[user_id][0]] + conversations[user_id][-MAX_HISTORY:]
        )

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            messages=conversations[user_id],
        )

        response = completion.choices[0].message.content
        conversations[user_id].append(
            {"role": "assistant", "content": response}
        )

        return {"response": response}

    except Exception as e:
        msg = str(e)
        logger.error(f"CHAT ERROR: {msg}")

        if "403" in msg:
            raise HTTPException(403, "Groq API access denied (403). Check key.")

        raise HTTPException(500, msg)


# ================== IMAGE CAPTION ==================
@app.post("/image-caption")
async def image_caption(file: UploadFile = File(...)):
    try:
        # Read Bytes
        img_bytes = await file.read()

        # Validate size
        if len(img_bytes) > MAX_IMAGE_SIZE_MB * 1024 * 1024:
            raise HTTPException(413, "Image is too large.")

        image = Image.open(BytesIO(img_bytes)).convert("RGB")

        inputs = processor(image, return_tensors="pt").to(device)
        output = model.generate(**inputs, max_new_tokens=50)
        caption = processor.decode(output[0], skip_special_tokens=True)

        return {"caption": caption}

    except Exception as e:
        logger.error(f"CAPTION ERROR: {e}")
        raise HTTPException(500, str(e))


# ================== IMAGE QA ==================
@app.post("/image-qa")
async def image_qa(file: UploadFile = File(...), question: str = Form(...)):
    try:
        img_bytes = await file.read()
        image = Image.open(BytesIO(img_bytes)).convert("RGB")

        inputs = processor(image, return_tensors="pt").to(device)
        output = model.generate(**inputs, max_new_tokens=50)
        caption = processor.decode(output[0], skip_special_tokens=True)

        prompt = f"""
Image description:
{caption}

User question:
{question}

Answer ONLY based on the image description. Avoid guessing.
"""

        completion = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0.4,
            max_tokens=400,
            messages=[
                {"role": "system", "content": "You answer based strictly on the image description."},
                {"role": "user", "content": prompt},
            ],
        )

        answer = completion.choices[0].message.content

        return {
            "caption": caption,
            "question": question,
            "answer": answer,
        }

    except Exception as e:
        msg = str(e)
        logger.error(f"IMAGE QA ERROR: {msg}")

        if "403" in msg:
            raise HTTPException(403, "Groq API access denied (403).")

        raise HTTPException(500, msg)
