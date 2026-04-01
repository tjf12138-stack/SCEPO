# API Integration Guide

This document explains how to integrate your own APIs into GraphQA.

## Overview

GraphQA requires two types of external services:

1. **Search API**: For path validation (checking if entities are searchable)
2. **LLM APIs**: For QA generation, text processing, and quality evaluation

## 1. Search API Integration

### Location
`graphqa/search/search_client.py`

### Interface

```python
class SearchClient(BaseSearchClient):
    async def search(self, query: str, target: str) -> bool:
        """
        Check if searching 'query' returns results containing 'target'

        Returns:
            True if target found, False otherwise
        """
        pass
```

### Implementation Examples

#### Example 1: Web Search API

```python
import aiohttp

class WebSearchClient(BaseSearchClient):
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.search-provider.com/v1/search"

    async def search(self, query: str, target: str) -> bool:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        params = {"q": query, "limit": 10}

        async with aiohttp.ClientSession() as session:
            async with session.get(self.base_url, headers=headers, params=params) as resp:
                if resp.status == 200:
                    data = await resp.json()

                    # Check if target appears in results
                    for result in data.get("results", []):
                        text = result.get("snippet", "") + result.get("title", "")
                        if target in text:
                            return True

        return False
```

#### Example 2: Knowledge Base Search

```python
class KnowledgeBaseSearchClient(BaseSearchClient):
    def __init__(self, kb_connection):
        self.kb = kb_connection

    async def search(self, query: str, target: str) -> bool:
        # Query your knowledge base
        results = await self.kb.query(query, limit=10)

        # Check if target appears
        for result in results:
            if target in result.text or target in result.metadata.get("entities", []):
                return True

        return False
```

#### Example 3: Vector Database Search

```python
from sentence_transformers import SentenceTransformer
import faiss

class VectorSearchClient(BaseSearchClient):
    def __init__(self, index_path: str):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = faiss.read_index(index_path)
        # Load your document store
        self.documents = self.load_documents()

    async def search(self, query: str, target: str) -> bool:
        # Encode query
        query_embedding = self.model.encode([query])

        # Search vector index
        distances, indices = self.index.search(query_embedding, k=10)

        # Check if target appears in top results
        for idx in indices[0]:
            doc = self.documents[idx]
            if target in doc.text:
                return True

        return False
```

#### Example 4: Elasticsearch

```python
from elasticsearch import AsyncElasticsearch

class ElasticsearchClient(BaseSearchClient):
    def __init__(self, es_host: str):
        self.es = AsyncElasticsearch([es_host])

    async def search(self, query: str, target: str) -> bool:
        # Search Elasticsearch
        result = await self.es.search(
            index="knowledge_base",
            body={
                "query": {
                    "match": {
                        "content": query
                    }
                },
                "size": 10
            }
        )

        # Check if target in results
        for hit in result['hits']['hits']:
            if target in hit['_source']['content']:
                return True

        return False
```

### Configuration

Add search settings to `config/config.yaml`:

```yaml
search:
  type: "web_search"  # or "knowledge_base", "vector_db", etc.
  api_key: "${SEARCH_API_KEY}"
  endpoint: "https://api.search-provider.com/v1"
  timeout: 60
  max_results: 10
```

## 2. LLM API Integration

### Location
`graphqa/models/llm_client.py`

### Configuration
`config/llm_endpoints.yaml`

### Interface

```python
async def call_llm(
    model_name: str,
    prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 16384
) -> dict:
    """
    Call LLM API

    Returns:
        {
            "success": True,
            "content": "LLM response text",
            "error": None
        }
    """
    pass
```

### Implementation Examples

#### Example 1: OpenAI API

```python
import aiohttp

async def call_openai(prompt: str, api_key: str, model: str = "gpt-4") -> dict:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": 16384
    }

    async with aiohttp.ClientSession() as session:
        async with session.post(url, json=payload, headers=headers) as resp:
            if resp.status == 200:
                data = await resp.json()
                return {
                    "success": True,
                    "content": data["choices"][0]["message"]["content"],
                    "error": None
                }
            else:
                error_text = await resp.text()
                return {
                    "success": False,
                    "content": None,
                    "error": error_text
                }
```

#### Example 2: Azure OpenAI

```python
async def call_azure_openai(prompt: str, config: dict) -> dict:
    url = f"{config['endpoint']}/openai/deployments/{config['deployment']}/chat/completions?api-version=2024-02-15"
    headers = {
        "api-key": config['api_key'],
        "Content-Type": "application/json"
    }
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": 16384
    }

    async with aiohttp.ClientSession() as session:
        async with session.post(url, json=payload, headers=headers) as resp:
            # Similar handling as OpenAI
            ...
```

#### Example 3: Self-Hosted Model

```python
async def call_self_hosted(prompt: str, endpoint: str) -> dict:
    url = f"{endpoint}/v1/completions"
    payload = {
        "prompt": prompt,
        "temperature": 0.3,
        "max_tokens": 16384
    }

    async with aiohttp.ClientSession() as session:
        async with session.post(url, json=payload) as resp:
            if resp.status == 200:
                data = await resp.json()
                return {
                    "success": True,
                    "content": data["text"],
                    "error": None
                }
```

### Endpoint Configuration

Edit `config/llm_endpoints.yaml`:

```yaml
models:
  gpt_4o:
    - url: "https://api.openai.com/v1/chat/completions"
      api_key: "${OPENAI_API_KEY}"
      qps_limit: 3.0
      daily_limit: 100000

  gemini:
    - url: "https://your-gemini-endpoint.com/v1/generate"
      api_key: "${GOOGLE_API_KEY}"
      qps_limit: 5.0
      daily_limit: 500000
```

## 3. Authentication

### Environment Variables

```bash
# .env file
SEARCH_API_KEY=your_search_api_key
OPENAI_API_KEY=your_openai_key
GOOGLE_API_KEY=your_google_key
```

Load in Python:

```python
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("SEARCH_API_KEY")
```

### Configuration File

Use `${VAR_NAME}` syntax in YAML:

```yaml
search:
  api_key: "${SEARCH_API_KEY}"
```

Will be automatically replaced with environment variable value.

## 4. Testing Your Integration

### Test Search API

```python
async def test_search():
    client = YourSearchClient()

    result = await client.search(
        query="Albert Einstein",
        target="Theory of Relativity"
    )

    assert result == True, "Search failed"
    print("Search API test passed!")
```

### Test LLM API

```python
async def test_llm():
    response = await call_llm(
        model_name="gpt_4o",
        prompt="What is 2+2?"
    )

    assert response["success"] == True, "LLM call failed"
    print(f"LLM response: {response['content']}")
```

## 5. Error Handling

Both interfaces should handle common errors:

```python
async def search(self, query: str, target: str) -> bool:
    try:
        # Your API call
        ...
    except aiohttp.ClientTimeout:
        logger.warning(f"Search timeout: {query}")
        return False
    except aiohttp.ClientError as e:
        logger.error(f"Search error: {e}")
        return False
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        return False
```

## 6. Rate Limiting

GraphQA includes built-in rate limiting. Configure in `llm_endpoints.yaml`:

```yaml
models:
  your_model:
    - url: "..."
      qps_limit: 10.0  # 10 queries per second
      daily_limit: 100000  # 100k queries per day
```

The system will automatically:
- Throttle requests to respect QPS limits
- Track daily usage
- Rotate to backup endpoints if limits exceeded

## 7. Monitoring

Enable request logging in config:

```yaml
settings:
  log_requests: true
```

This logs all API calls for debugging:

```
2024-01-01 12:00:00 - API Call: model=gpt_4o, latency=1.23s, success=True
2024-01-01 12:00:01 - API Call: model=gemini, latency=0.89s, success=True
```

## Summary Checklist

- [ ] Implement `SearchClient.search()` with your search API
- [ ] Implement `call_llm()` with your LLM provider
- [ ] Configure endpoints in `llm_endpoints.yaml`
- [ ] Set up environment variables for API keys
- [ ] Test both integrations
- [ ] Configure rate limits
- [ ] Enable logging for monitoring

## Support

For issues or questions:
- GitHub Issues: https://github.com/yourusername/graphqa/issues
- Documentation: https://github.com/yourusername/graphqa/docs
