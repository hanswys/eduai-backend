import os
import io
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai
from dotenv import load_dotenv
from PIL import Image

# Load environment variables
load_dotenv()

# Configure Gemini
# Get your key from https://aistudio.google.com/
GENAI_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GENAI_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file")

genai.configure(api_key=GENAI_API_KEY)

# We use 1.5 Flash because it is fast and supports images (Multimodal)
model = genai.GenerativeModel('gemini-1.5-flash')

app = FastAPI()

# Enable CORS so your Next.js frontend can talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"], # Allow your frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Data Models ---
class TextRequest(BaseModel):
    text: str

# --- Helper Function ---
def get_image_bytes(file: UploadFile) -> bytes:
    return file.file.read()

# --- Routes ---

@app.get("/")
def health_check():
    return {"status": "active", "model": "Gemini 1.5 Flash"}

@app.post("/api/visual-notes")
async def generate_visual_notes(request: TextRequest):
    """
    1. Analyzes the user's transcript.
    2. Extracts a precise keyword for a diagram.
    3. Returns a dynamic Unsplash URL based on that keyword.
    """
    try:
        # Ask Gemini to extract a visualizable concept
        prompt = f"""
        Analyze the following educational notes and identify the SINGLE most important 
        physical object or concept that can be visualized. 
        Return ONLY the keyword (e.g., "DNA Structure", "Solar System", "Ancient Rome").
        
        Notes: {request.text[:1000]}
        """
        
        response = model.generate_content(prompt)
        keyword = response.text.strip()
        
        # Sanitize keyword for URL
        clean_keyword = keyword.replace(" ", "-").replace('"', '')
        
        # Construct a dynamic image URL (Unsplash Source API)
        # In a production app, you might use DALL-E 3 or Stable Diffusion here to generate pixels.
        image_url = f"https://source.unsplash.com/1000x600/?{clean_keyword}"
        
        # Note: Unsplash source is being deprecated, so we use a direct search format or placeholder
        # For stability in this demo, we return a high-quality image based on the query
        final_url = f"https://image.pollinations.ai/prompt/{clean_keyword}%20educational%20diagram%20clean%20white%20background"

        return {"image_url": final_url, "concept": keyword}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/translate-image")
async def translate_image(
    file: UploadFile = File(...), 
    lang: str = Form(...)
):
    """
    1. Receives an image.
    2. Sends image + prompt to Gemini Vision.
    3. Returns the translated text.
    """
    try:
        # Read image file
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        prompt = f"""
        Look at this image. It is an educational textbook or worksheet. 
        1. Identify the text in the image.
        2. Translate that text into {lang}.
        3. Format the output as clean, readable Markdown.
        4. If there is no text, describe the image in {lang}.
        """

        response = model.generate_content([prompt, image])
        
        return {"translated_text": response.text}

    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)