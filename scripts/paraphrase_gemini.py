import pandas as pd
import time
import google.generativeai as genai

# Step 1: Configure Gemini API
API_KEY = "YOUR_GEMINI_API_KEY"
genai.configure(api_key=API_KEY)
model = genai.GenerativeModel("gemini-1.5-pro")

# Step 2: Load your dataset
df = pd.read_csv("UPM Chatbot database.csv")  # Change to your actual path
paraphrased_questions = []
paraphrased_answers = []

# Step 3: Define paraphrasing function
def paraphrase_text(prompt_text, retries=3):
    for attempt in range(retries):
        try:
            response = model.generate_content(prompt_text)
            print("Response:", response.text)  # Debug print
            if response.text:
                return response.text.strip()
        except Exception as e:
            print(f"Error: {e}. Retrying...")
            time.sleep(5)
    return ""

# Step 4: Iterate over the first 10 rows and paraphrase
for idx, row in df.head(10).iterrows():
    original_q = row["الأسئلة"]
    original_a = row["الاجابات"]

    q_prompt = f"أعد صياغة هذا السؤال بلغة عربية فصحى واضحة وبنفس المعنى: {original_q}"
    a_prompt = f"أعد صياغة هذه الإجابة بلغة عربية فصحى واضحة وبنفس المعنى: {original_a}"

    print(f"\n[{idx+1}] Q Prompt:", q_prompt)
    print(f"[{idx+1}] A Prompt:", a_prompt)

    para_q = paraphrase_text(q_prompt)
    para_a = paraphrase_text(a_prompt)

    paraphrased_questions.append(para_q)
    paraphrased_answers.append(para_a)

    print(f"[{idx+1}] Done")

# Step 5: Save to new CSV
df_output = df.head(10).copy()
df_output["paraphrased_question"] = paraphrased_questions
df_output["paraphrased_answer"] = paraphrased_answers
df_output.to_csv("paraphrased_output_sample.csv", index=False, encoding="utf-8-sig")

print("\n✅ Paraphrasing complete for 10 examples. Results saved to 'paraphrased_output_sample.csv'")
