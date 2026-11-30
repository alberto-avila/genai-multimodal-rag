# Multimodal Conversational AI for E-commerce

A chatbot that answers product questions from **text or images**. It uses Retrieval-Augmented Generation (RAG): CLIP finds the matching products, and Mistral Small writes the answer from their descriptions.

Final project for *Generative AI Principles* (University of Chicago), Course Project II.

## How it works

```
                    ┌──────────────────────────┐
 Text question ───► │  CLIP text encoder       │──┐
                    └──────────────────────────┘  │   ┌──────────────┐   top-k products   ┌───────────────────┐
                                                  ├──►│  Qdrant      │──────────────────► │ Mistral Small 3   │──► Answer
                    ┌──────────────────────────┐  │   │  text+image  │  (description,     │ via LangChain     │    + product images
 Uploaded image ──► │  CLIP image encoder      │──┘   │  vectors     │   price, image)    └───────────────────┘
                    └──────────────────────────┘      └──────────────┘
```

- **CLIP** (`openai/clip-vit-base-patch32`) turns product text and images into vectors in a shared space, so a text query can find images and the other way around.
- **Qdrant** (local mode, no Docker needed) stores one record per product with two vectors, `text` and `image`, plus its metadata.
- **Mistral Small 3** (`mistral-small-latest`, open weights under Apache 2.0) reads only text. For image questions, CLIP identifies the product, and the LLM answers from the description of the retrieved product. The brief suggests Mixtral, but Mistral no longer serves Mixtral through its API, so Mistral Small 3 replaces it.
- **LangChain + LangSmith** run the pipeline and record every step (the search, the prompt, the model output) so each run can be inspected.

## Dataset

[Amazon Product Dataset 2020](https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020) from Kaggle. The notebook downloads it automatically on the first run. By default it uses a sample of 5,000 products to keep image downloads manageable.

## Setup

```bash
git clone https://github.com/alberto-avila/genai-multimodal-rag.git
cd genai-multimodal-rag
pip install -r requirements.txt
cp .env.example .env      # then fill in your keys
```

| Key | Where to get it |
|---|---|
| `MISTRAL_API_KEY` | [console.mistral.ai](https://console.mistral.ai) → API Keys |
| `LANGCHAIN_API_KEY` | [smith.langchain.com](https://smith.langchain.com) → Settings → API Keys |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | kaggle.com → Settings → API → Create New Token (or place `kaggle.json` in `~/.kaggle/`) |

## Usage

Open `multimodal_rag.ipynb` and run all cells.

The pipeline caches its work. On later runs it skips any step whose output already exists: the dataset download, data cleaning, image downloads, CLIP embeddings and loading Qdrant. To redo everything, set `force_rebuild = True` in `Config`.

All settings (sample size, models, `top_k`, file paths) are in the `Config` class in Section 0.

## Notebook structure

| Section | Contents |
|---|---|
| 0. Setup | Config, environment variables, seeds |
| 1. Data | Kaggle download, cleaning, product-text design, image download and validation, EDA |
| 2. Embeddings | CLIP text and image embeddings |
| 3. Vector DB | Qdrant collection, search by text and by image |
| 4. Retrieval evaluation | Recall@1, @5 and @10 for text→text, text→image, image→image and image→text |
| 5. RAG chain | LangChain + Mistral Small, text and image queries |
| 6. Prompt experiments | Zero-shot vs. few-shot comparison |
| 7. Response evaluation | LLM-as-judge scores for relevance and faithfulness |

## Evaluation

- **Retrieval:** Recall@K. Each product's own title or image is the query, and its own ID is the correct answer.
- **Responses:** an LLM-as-judge scores answers from 1 to 5 on relevance and faithfulness to the retrieved context, alongside a manual review.

## Roadmap

- [ ] Run the full pipeline and record the evaluation results
- [ ] Split the notebook sections into `src/` modules
- [ ] Build the Streamlit interface (text input and image upload)
- [ ] Optional: add a vision model (e.g. Pixtral or LLaVA) to caption uploaded images
- [ ] Write the research report

## Tech stack

Python · PyTorch · Hugging Face Transformers (CLIP) · Qdrant · LangChain · LangSmith · Mistral API (Mistral Small 3) · Streamlit · kagglehub
