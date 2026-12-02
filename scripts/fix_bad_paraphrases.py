import pandas as pd
import google.generativeai as genai
import time

# ===== MULTI-API CONFIGURATION =====
api_keys = [
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY", 
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_GEMINI_API_KEY"
]

current_key_index = 0
genai.configure(api_key=api_keys[current_key_index])
model = genai.GenerativeModel("gemini-1.5-pro")

# ===== LOAD EXISTING PARAPHRASED FILE =====
df = pd.read_csv("combined_ordered_output.csv")

# ===== DETECTION FUNCTION =====
def is_bad_paraphrase(paraphrased, original):
    bad_starts = [
        "إليك بعض الطرق", "هناك عدة طرق", "مع الحفاظ على نفس المعنى",
        "ما يلي", "أمثلة", "مثال على ذلك", "فيما يلي"
    ]
    paraphrased = str(paraphrased).strip()
    original = str(original).strip()

    for phrase in bad_starts:
        if paraphrased.startswith(phrase):
            return True
    if original in paraphrased:
        return True
    return False

# ===== CLEANING & STRONG REPHRASE PROMPT =====
def clean_response(text):
    separators = ["أو", "\n", "\r\n"]
    for sep in separators:
        if sep in text:
            text = text.split(sep)[0]
    return text.strip()

def regenerate_paraphrase(original_question, retries=3, wait_time=60):
    global current_key_index, model

    prompt = (
        f"أعد صياغة السؤال التالي بنفس المعنى ولكن كلمات أخرى، "
        f"بدون إعادة ذكر السؤال الأصلي أو تقديم توضيحات. "
        f"فقط السؤال الجديد بصياغة مختلفة:\n{original_question}"
    )


    for attempt in range(retries):
        try:
            response = model.generate_content(prompt)
            if response.text and response.text.strip():
                return clean_response(response.text)
        except Exception as e:
            print(f"⚠️ Retry {attempt + 1} failed on key {current_key_index + 1}: {e}")
        time.sleep(wait_time)

    # Try next API key if current one is exhausted
    current_key_index += 1
    if current_key_index < len(api_keys):
        print(f"\n🔁 Switching to API key {current_key_index + 1}")
        genai.configure(api_key=api_keys[current_key_index])
        model = genai.GenerativeModel("gemini-1.5-pro")
        return regenerate_paraphrase(original_question, retries, wait_time)
    else:
        print("❌ All API keys exhausted.")
        return "❌ لم يتم توليد صياغة جديدة"

# ===== APPLY FIX TO BAD PARAPHRASES ONLY =====
bad_indices = []
for i, row in df.iterrows():
    paraphrased = str(row["Paraphrased_Question"])
    original = str(row["الأسئلة"])

    if is_bad_paraphrase(paraphrased, original):
        print(f"\n🔍 Found bad paraphrase at row {i}:\n🔸 Original: {original}\n🔸 Paraphrased: {paraphrased}")
        new_paraphrase = regenerate_paraphrase(original)
        df.at[i, "Paraphrased_Question"] = new_paraphrase
        df.at[i, "Paraphrase_Status"] = "✅ Good" if not new_paraphrase.startswith("❌") else "❌ Bad"
        print(f"✅ Done fixing row {i}: {new_paraphrase}")  # 👈 Progress message here
        bad_indices.append(i)


# ===== SAVE CLEANED FILE =====
df.to_csv("paraphrased_output_fixed.csv", index=False, encoding='utf-8-sig')
print(f"\n✅ Done! Fixed {len(bad_indices)} bad paraphrases and saved to 'paraphrased_output_fixed.csv'")
