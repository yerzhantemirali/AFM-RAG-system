# AFM-RAG-system

## Как запустить
```bash
docker compose up --build
```

## Переменные окружения
Создайте `.env` файл в корне проекта:

```env
APP_NAME=AFM RAG System
APP_VERSION=0.1.0
DEBUG=true

POSTGRES_HOST=postgres
POSTGRES_PORT=5432
POSTGRES_USER=rag_user
POSTGRES_PASSWORD=rag_password
POSTGRES_DB=rag_db

QDRANT_HOST=qdrant
QDRANT_PORT=6333
QDRANT_GRPC_PORT=6334
QDRANT_COLLECTION=afm_documents

EMBEDDING_MODEL=all-MiniLM-L6-v2
SPARSE_EMBEDDING_MODEL=Qdrant/bm25

CHUNK_SIZE=512
CHUNK_OVERLAP=64

RETRIEVAL_K=20
RERANK_K=5
RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

OPENAI_API_KEY=your_openai_api_key
```

## Индексация документов
После запуска вызовите эндпоинт `/api/v1/ingest/bulk` — без параметров, просто нажать. Подождите 20-30 секунд, система загрузит 100 документов в PostgreSQL и Qdrant.

## API

### GET `/health`
Проверка статуса сервиса.

### POST `/api/v1/query`
Задать вопрос системе. 

**Request:**
```json
{
  "question": "I want to know how to set up a table and connect it to my collection in Wix Studio.",
  "top_k": 5
}
```

**Response:**
```json
{
  "answer": "To set up a table...",
  "sources": [
    {
      "document_id": "c847ec20...",
      "chunk_id": "c847ec20..._001",
      "text_preview": "Add and set up a table..."
    }
  ],
  "retrieved_chunks": [
    {
      "chunk_id": "c847ec20..._001",
      "retrieval_score": 0.8333,
      "rerank_score": 3.61
    }
  ]
}
```

### POST `/api/v1/ingest/bulk`
Запускает индексацию всех документов из `data/docs/`.

## Как устроен pipeline
Гибридный retrieval в два этапа:
1. **Retrieval** — dense поиск через `all-MiniLM-L6-v2` + sparse через BM25, результаты объединяются через RRF fusion → топ-20 кандидатов
2. **Reranking** — `cross-encoder/ms-marco-MiniLM-L-6-v2` переранжирует кандидатов → оставляем топ-5

Топ-5 чанков передаются как контекст в GPT-4o mini. Системный промпт ограничивает модель отвечать только по контексту — если ответа нет, так и говорит. (история запросов и ответов сохраняются в таблице chat_history в Postgres)

Обе модели выбраны за то, что лёгкие, быстрые и не требуют GPU.

## Тестирование
В `data/qas` лежат 30 вопросов с правильными ответами (из датасета) — можно использовать для проверки качества.