# app/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import spacy
import os, json, re, requests

# optional OpenAI import
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False

# --- Load spaCy model ---
nlp = spacy.load("en_core_web_sm")

app = FastAPI(title="Entity Extractor Microservice")

# --- Request/Response Models ---
class ExtractRequest(BaseModel):
    text: str

class ExtractResponse(BaseModel):
    entities: List[str]
    tags: List[str]


# --- Entity Extraction ---
def extract_entities(text: str) -> List[str]:
    doc = nlp(text)
    ents, seen = [], set()
    for ent in doc.ents:
        e = ent.text.strip()
        if e and e.lower() not in seen:
            ents.append(e)
            seen.add(e.lower())
    return ents


def generate_tags_with_llm(text: str, max_tags: int = 5) -> List[str]:
    """Prefer Hugging Face; fall back to OpenAI."""
    hf_token = os.getenv("HUGGINGFACE_API_TOKEN")

    # Try Hugging Face first
    if hf_token:
        try:
            # A better model for keyphrase extraction
            model = "ml6team/keyphrase-extraction-distilbert-inspec"
            url = f"https://api-inference.huggingface.co/models/{model}"
            headers = {"Authorization": f"Bearer {hf_token}"}
            payload = {"inputs": text}

            response = requests.post(url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            data = response.json()

            print("--- RAW HF RESPONSE ---")
            print(data)
            print("-----------------------")

            # The model returns list of keyphrases
            if isinstance(data, list):
                tags = [item.get("word", "").strip() for item in data if isinstance(item, dict)]
                tags = [t for t in tags if t]
                tags = list(dict.fromkeys(tags))  # remove duplicates
                return tags[:max_tags]

        except Exception as e:
            print("❌ Hugging Face API error:", e)

    # Fallback to OpenAI
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key and OPENAI_AVAILABLE:
        try:
            client = OpenAI(api_key=api_key)
            prompt = (
                f"Generate {max_tags} short, meaningful tags (1–3 words each) "
                f"for the following text. Return ONLY a JSON array of strings:\n\n{text}"
            )
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that generates concise, meaningful tags."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
                max_tokens=100,
            )
            content = response.choices[0].message.content.strip()
            print("--- RAW OPENAI RESPONSE ---")
            print(content)
            print("---------------------------")

            match = re.search(r"(\[.*\])", content, re.DOTALL)
            if match:
                arr = json.loads(match.group(1))
                if isinstance(arr, list):
                    return [str(x).strip() for x in arr][:max_tags]
        except Exception as e:
            print("❌ OpenAI API error:", e)

    # Local backup if all fail
    return generate_tags_local(text, max_tags=max_tags)


def generate_tags_huggingface(text: str, max_tags: int = 5) -> List[str]:
    """
    Use Hugging Face FLAN-T5 model to generate concise tags.
    """
    hf_token = os.getenv("HUGGINGFACE_API_TOKEN")
    if not hf_token:
        return []

    model = "google/flan-t5-base"  # better at generating short phrases
    url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {hf_token}"}

    prompt = (
        f"Generate {max_tags} short, meaningful tags (1–3 words each) "
        f"that describe this text:\n\n{text}\n\n"
        "Return tags separated by commas."
    )

    try:
        payload = {"inputs": prompt}
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()

        # Extract generated text
        if isinstance(data, list) and "generated_text" in data[0]:
            raw = data[0]["generated_text"]
        elif isinstance(data, dict) and "generated_text" in data:
            raw = data["generated_text"]
        else:
            raw = str(data)

        print("--- RAW HF RESPONSE ---")
        print(raw)
        print("-----------------------")

        # Split by comma/newline → clean up
        tags = [t.strip().lower() for t in re.split(r'[,\n]', raw) if t.strip()]
        tags = list(dict.fromkeys(tags))  # deduplicate
        return tags[:max_tags]
    except Exception as e:
        print("❌ Hugging Face API error:", e)
        return []





# --- Local Tag Backup ---
def generate_tags_local(text: str, max_tags: int = 5) -> List[str]:
    """Simple local tag generator using noun chunks."""
    doc = nlp(text.lower())
    candidates = []
    for chunk in doc.noun_chunks:
        txt = chunk.text.strip()
        if len(txt) > 1:
            candidates.append(txt)
    for token in doc:
        if token.pos_ in ("NOUN", "PROPN") and len(token.text) > 2:
            candidates.append(token.text.strip())

    seen, out = set(), []
    for c in candidates:
        c_clean = re.sub(r'\s+', ' ', c).strip()
        if c_clean and c_clean not in seen:
            out.append(c_clean)
            seen.add(c_clean)
        if len(out) >= max_tags:
            break
    return out[:max_tags]


# --- API Endpoint ---
@app.post("/extract", response_model=ExtractResponse)
async def extract(req: ExtractRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    entities = extract_entities(text)
    tags = generate_tags_with_llm(text, max_tags=5)
    return {"entities": entities, "tags": tags}
