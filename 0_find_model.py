"""
Run this FIRST to find which Gemini model works with your API key.
python 0_find_model.py
"""
import os
import time
from google import genai
from google.genai import types

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    print("ERROR: Set $env:GEMINI_API_KEY first")
    exit(1)

client = genai.Client(api_key=GEMINI_API_KEY)

# All known free-tier model names to try
CANDIDATES = [
    "gemini-1.5-flash",
    "gemini-1.5-flash-latest",
    "gemini-1.5-flash-001",
    "gemini-1.5-flash-002",
    "gemini-1.5-flash-8b",
    "gemini-1.5-pro",
    "gemini-1.0-pro",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
]

print("Testing models with your API key...\n")
working = None

for model in CANDIDATES:
    try:
        print(f"  Trying: {model} ... ", end="", flush=True)
        response = client.models.generate_content(
            model=model,
            contents="Say only: OK",
            config=types.GenerateContentConfig(max_output_tokens=5),
        )
        print(f"✅ WORKS! Response: {response.text.strip()}")
        working = model
        break
    except Exception as e:
        err = str(e)
        if "429" in err:
            print(f"⚠️  Rate limited — waiting 30s...")
            time.sleep(30)
            # retry same model once
            try:
                response = client.models.generate_content(
                    model=model,
                    contents="Say only: OK",
                    config=types.GenerateContentConfig(max_output_tokens=5),
                )
                print(f"✅ WORKS after wait! Response: {response.text.strip()}")
                working = model
                break
            except Exception as e2:
                print(f"❌ Still failing: {str(e2)[:60]}")
        elif "404" in err:
            print(f"❌ Not found")
        elif "403" in err:
            print(f"❌ Forbidden (IP restricted)")
        else:
            print(f"❌ {err[:80]}")
    time.sleep(1)

print()
if working:
    print(f"{'='*50}")
    print(f"✅ USE THIS MODEL: {working}")
    print(f"{'='*50}")
    print(f"\nNow edit 7_rag_pipeline.py line 17:")
    print(f'  GEMINI_MODEL = "{working}"')
    print(f"\nAnd edit 10_self_reflection.py line 13:")
    print(f'  GEMINI_MODEL = "{working}"')
else:
    print("❌ No working model found.")
    print("\nTry creating a NEW API key at: https://aistudio.google.com/app/apikey")
    print("Your current key may have restrictions or exhausted its quota.")
