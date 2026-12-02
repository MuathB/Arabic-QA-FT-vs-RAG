# Fine-Tuning vs. Retrieval-Augmented Generation for Arabic QA

Comparison of three ways to adapt an Arabic LLM to a domain-specific question-answering task: **Fine-Tuning (FT)**, **Retrieval-Augmented Generation (RAG)**, and a **hybrid FT + RAG** setup. It was built as a university chatbot for **University of Prince Muqrin (UPM)**.

📄 **Paper:** [`paper/FT_vs_RAG_Arabic_QA.pdf`](paper/FT_vs_RAG_Arabic_QA.pdf)

**Authors:** Muath Bamuqabil, Jawad Alrimi, Yasser Hireche, Soumaya Chaffar (Department of Artificial Intelligence, University of Prince Muqrin)

---

## Overview

| | |
|---|---|
| **Task** | Arabic question answering about university information (contacts, departments, faculty, policies) |
| **Dataset** | 796 Arabic Q&A pairs, augmented with paraphrased variations |
| **Base LLM** | [`CohereLabs/c4ai-command-r7b-arabic-02-2025`](https://huggingface.co/CohereLabs/c4ai-command-r7b-arabic-02-2025) (7B) |
| **Fine-tuning** | QLoRA (4-bit NF4), LoRA r=8, α=32, dropout=0.05, targets `q_proj`, `v_proj` |
| **Retriever** | `paraphrase-multilingual-MiniLM-L12-v2` + cosine similarity, top-k = 2 |
| **Metrics** | BLEU and cosine similarity (semantic) |

## Pipeline

1. **Data augmentation:** Each question was paraphrased with an LLM to add linguistic variety, and boilerplate or failed paraphrases were then filtered out and regenerated.
2. **Fine-tuning:** The base model was trained with QLoRA on the augmented data, using an 80/20 train/validation split, 8 epochs, learning rate 2e-4, and an effective batch size of 16.
3. **RAG:** Question embeddings are precomputed and stored in a `.npy` file. At inference time, the top-2 most similar Q&A pairs are inserted into the prompt, with no vector database.
4. **Hybrid:** The fine-tuned model combined with the same retrieval step.
5. **Evaluation:** Predictions are compared with reference answers using BLEU and cosine similarity.

## Results

| Approach | BLEU | Cosine Similarity |
|---|---|---|
| Fine-Tuning (FT) | 0.028 | 0.51 |
| RAG | 0.15 | 0.72 |
| **Hybrid FT + RAG** | **0.18** | **0.74** |

The hybrid setup scored highest on both metrics. See the paper for the full discussion and limitations.

## Example Outputs (Hybrid FT + RAG)

Model answers are shortened to their first sentence.

| Question | Reference Answer | Model Answer |
|---|---|---|
| ما هي العواقب إذا انسحب الطالب انسحاباً كلياً من الفصل الدراسي؟ | إذا كان انسحاب الطالب كلياً من الفصل الدراسي، تطبق عليه سياسة استرداد الرسوم الدراسية. | إذا انسحب الطالب انسحاباً كلياً من الفصل الدراسي، تطبق عليه سياسة استرداد الرسوم الدراسية. |
| ما هي طبيعة المساعدة التي توفرها المنح الدراسية الجزئية في الجامعة؟ | تختلف المنح الدراسية الجزئية في تغطيتها للرسوم الدراسية، حيث تصل إلى 80% أو 60%، وذلك بناءً على الفئة المستحقة. | المنح الدراسية الجزئية توفر إعانة مالية للطلاب المستحقين، حيث تصل إلى 80% أو 60% من الرسوم الدراسية. |
| كيف يمكن الوصول إلى خدمات MS 365؟ | يمكن الوصول عبر الرابط التالي: https://outlook.office.com/ | يمكن الوصول إلى خدمات مايكروسوفت 365 (MS 365) من خلال الرابط التالي: https://outlook.office.com/ |

## Repository Structure

```
├── paper/          Research paper (PDF)
├── notebooks/
│   ├── 00_data_augmentation.ipynb     Paraphrasing and cleaning the dataset
│   ├── 01_finetune_rag_hybrid.ipynb   QLoRA training, RAG and hybrid evaluation
│   └── 02_evaluation_metrics.ipynb    BLEU and cosine similarity scoring
├── scripts/
│   ├── train_qlora.py                 Standalone QLoRA training script
│   ├── paraphrase_gemini.py           Initial paraphrasing script
│   └── fix_bad_paraphrases.py         Detects and regenerates bad paraphrases
```

## Setup

```bash
pip install -r requirements.txt
```

- The paraphrasing scripts need a Gemini API key. Replace `YOUR_GEMINI_API_KEY`, or better, read it from an environment variable.
- Downloading the base model needs a Hugging Face token. Replace `YOUR_HF_TOKEN`.
- Fine-tuning needs a CUDA GPU.

## Acknowledgements

The original Q&A dataset was collected by another student group at UPM and is not included in this repository.
