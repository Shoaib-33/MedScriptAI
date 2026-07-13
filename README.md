# MedScriptAI App

FastAPI backend with a static HTML/CSS/JS frontend.

## Optional Langfuse Tracing

This app can send each `/chat` request to Langfuse as a generation trace. Add these variables to `backend/.env`:

```env
LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key
LANGFUSE_SECRET_KEY=sk-lf-your-secret-key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Use `https://us.cloud.langfuse.com`, `https://jp.cloud.langfuse.com`, or your self-hosted URL if your Langfuse project is not in the default EU cloud.

Install the updated backend dependencies:

```powershell
.\backend\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

Check whether tracing is enabled:

```text
http://localhost:8080/health
```

The response includes `langfuse_enabled: true` when both Langfuse keys are present.

## Run With Docker

1. Update `backend/.env` with your real vLLM or RunPod endpoint:

```env
VLLM_URL=https://YOUR-RUNPOD-URL/v1/chat/completions
VLLM_API_KEY=your-api-key
MODEL_NAME=medscriptai
```

2. Build and start both services:

```powershell
docker compose up --build
```

3. Open the frontend:

```text
http://localhost:5500
```

Backend health check:

```text
http://localhost:8080/health
```

## Run Without Docker

Backend:

```powershell
.\backend\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
cd backend
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8080
```

Frontend:

```powershell
cd frontend
python -m http.server 5500
```

## Evaluation

Create an evaluation file as JSONL. Each line needs a `question` and the expected `reference` answer:

```jsonl
{"question":"Who is at risk for glaucoma?","reference":"Anyone can develop glaucoma. Some people are at higher risk than others. They include African-Americans over age 40, everyone over age 60, especially Hispanics/Latinos, and people with a family history of glaucoma."}
```

A starter file is included at `eval_data/sample_eval.jsonl`.

Install evaluation dependencies:

```powershell
.\backend\.venv\Scripts\Activate.ps1
pip install -r backend\requirements-eval.txt
```

Start the backend in another terminal, then run:

```powershell
python backend\evaluate.py --data eval_data\sample_eval.jsonl
```

The evaluator computes:

- ROUGE-L: lexical overlap with the reference answer
- BERTScore: semantic similarity with the reference answer
- LLM-as-a-Judge: a 1-5 faithfulness score from an OpenAI-compatible judge model

By default, the judge uses `VLLM_URL`, `VLLM_API_KEY`, and `MODEL_NAME` from your environment. To use a separate judge model, set:

```env
JUDGE_URL=https://your-judge-endpoint/v1/chat/completions
JUDGE_API_KEY=your-judge-key
JUDGE_MODEL=your-judge-model
```

Useful options:

```powershell
python backend\evaluate.py --skip-judge
python backend\evaluate.py --skip-bertscore
python backend\evaluate.py --bertscore-model distilbert-base-uncased
```

Outputs:

```text
eval_results.jsonl
eval_results.csv
```

### Current Evaluation Note

The current `eval_data/sample_eval.jsonl` contains 30 varied MedQuAD-style examples across topics such as asthma, diabetes, high blood pressure, glaucoma, cataracts, migraine, pneumonia, urinary tract infection, anemia, hypothyroidism, GERD, osteoporosis, stroke, sickle cell disease, and celiac disease.

Latest run:

```json
{
  "num_examples": 30,
  "avg_rouge_l_f1": 0.23547831932108212,
  "avg_bertscore_f1": 0.8202552855014801,
  "avg_judge_score": 4.043478260869565
}
```

Interpretation:

- ROUGE-L is low, so the model is not copying the reference wording closely.
- BERTScore is good, so the answers are usually semantically close to the references.
- LLM-as-a-Judge is about 4/5, so the answers are generally correct but may have wording differences, omissions, or extra details.

If the actual MedQuAD XML/JSON files are added to this repo, the evaluation set should be regenerated from real MedQuAD rows instead of representative MedQuAD-style examples.

## AWS Deployment: EC2 + Docker Compose

The simplest AWS path for this project is one EC2 instance running Docker Compose. The production Compose file exposes only the frontend on port `80`; Nginx proxies `/chat` and `/health` to the backend container privately.

### Files Used For AWS

```text
docker-compose.prod.yml
frontend/nginx.conf
frontend/Dockerfile
backend/Dockerfile
backend/.env
```

### 1. Prepare AWS EC2

Create an EC2 instance:

- AMI: Ubuntu Server 22.04 or 24.04 LTS
- Instance type: `t3.small` or larger
- Security group inbound rules:
  - SSH: port `22` from your IP only
  - HTTP: port `80` from `0.0.0.0/0`
  - Optional HTTPS: port `443` from `0.0.0.0/0`

### 2. Install Docker On EC2

SSH into the instance, then run:

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-plugin git
sudo systemctl enable docker
sudo systemctl start docker
sudo usermod -aG docker ubuntu
```

Log out and SSH back in so the Docker group permission applies.

### 3. Upload Or Clone The Project

If using GitHub:

```bash
git clone YOUR_REPO_URL
cd medscriptai-app
```

If uploading manually, copy the project folder to the instance, then `cd` into it.

### 4. Configure Environment Variables

Create `backend/.env` on the EC2 instance:

```env
VLLM_URL=https://YOUR-RUNPOD-URL/v1/chat/completions
VLLM_API_KEY=your-api-key
MODEL_NAME=medscriptai

LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key
LANGFUSE_SECRET_KEY=sk-lf-your-secret-key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Do not commit `backend/.env`. It contains secrets.

### 5. Start The App

```bash
docker compose -f docker-compose.prod.yml up --build -d
```

Check containers:

```bash
docker compose -f docker-compose.prod.yml ps
```

Open in browser:

```text
http://YOUR_EC2_PUBLIC_IP
```

Health check:

```text
http://YOUR_EC2_PUBLIC_IP/health
```

### 6. View Logs

```bash
docker compose -f docker-compose.prod.yml logs -f backend
```

```bash
docker compose -f docker-compose.prod.yml logs -f frontend
```

### 7. Update Deployment

After changing code:

```bash
git pull
docker compose -f docker-compose.prod.yml up --build -d
```

### Important Cloud Note

The frontend uses relative `/chat` requests in production. This is required on AWS because browser-side `localhost` means the user's computer, not the EC2 instance. Nginx receives `/chat` and forwards it to the backend container at `http://backend:8080/chat`.
