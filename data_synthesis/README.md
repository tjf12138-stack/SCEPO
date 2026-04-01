# GraphQA: Knowledge Graph-Based Multi-Hop QA Generation Pipeline

<div align="center">

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-active-success)

**A scalable, asynchronous pipeline for generating high-quality multi-hop reasoning QA pairs from knowledge graphs.**

[Features](#features) • [Installation](#installation) • [Quick Start](#quick-start) • [Documentation](#documentation) • [Architecture](#architecture)

</div>

---

## Overview

GraphQA is an industrial-grade system designed to automatically generate multi-hop reasoning question-answer pairs from knowledge graphs. It solves key challenges in QA data generation:

- **Searchability Validation**: Ensures generated questions are answerable via search
- **Multi-hop Reasoning**: Creates questions requiring multiple inference steps
- **Quality Control**: 5-stage filtering pipeline with LLM-based evaluation
- **Scalability**: Asynchronous architecture with dynamic workload management

## Features

### Core Capabilities

- 🎯 **Intelligent Path Sampling**: Hub node suppression, diversity penalty, anti-shortcut detection
- ✅ **Path Validation**: 4-rule verification system with configurable success thresholds
- 🔄 **5-Stage Pipeline**: Graph sampling → QA generation → Text blurring → Answer filtering → Quality evaluation
- ⚡ **Async Processing**: Worker-based architecture with queue management
- 🔧 **LLM Load Balancing**: Multi-endpoint support with QPS limiting and failover
- 📊 **Real-time Monitoring**: Rich progress tracking with statistics dashboard

### Quality Assurance

1. **Path Connectivity**: Validates all edges are searchable
2. **No Shortcuts**: Ensures remote nodes can't directly reach the answer
3. **No Skipping**: Prevents intermediate node bypassing
4. **Branch Independence**: Verifies multiple paths remain distinct

## Installation

### Prerequisites

- Python 3.8+
- NetworkX 2.6+
- AsyncIO support

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/graphqa.git
cd graphqa

# Install dependencies
pip install -r requirements.txt

# Configure your settings
cp config/config.yaml.template config/config.yaml
cp config/llm_endpoints.yaml.template config/llm_endpoints.yaml

# Edit configuration files with your API keys and endpoints
vim config/config.yaml
vim config/llm_endpoints.yaml
```

## Quick Start

### 1. Prepare Your Knowledge Graph Data

Create a JSON file with your entities and relationships:

```json
[
  {
    "title": "Albert Einstein",
    "information": "{profession=Physicist, nationality=German, birth_place=Ulm}"
  },
  {
    "title": "Theory of Relativity",
    "information": "{author=Albert Einstein, year=1915, field=Physics}"
  }
]
```

### 2. Implement Your Search API

Create `graphqa/search/search_client.py` with your search implementation:

```python
class SearchClient:
    async def search(self, query: str, target: str) -> bool:
        """
        Check if searching 'query' returns results containing 'target'

        Args:
            query: Search query
            target: Target text to find in results

        Returns:
            True if target found in search results, False otherwise
        """
        # TODO: Implement your search logic here
        # Example: Call your search API, check if target appears in results
        pass
```

### 3. Configure LLM Endpoints

Edit `config/llm_endpoints.yaml`:

```yaml
models:
  gpt_4o:
    - url: "https://your-api-endpoint.com/v1/chat/completions"
      qps_limit: 1.0
      daily_limit: 10000
  gemini:
    - url: "https://your-gemini-endpoint.com/generate"
      qps_limit: 1.5
      daily_limit: 50000
```

### 4. Run the Pipeline

```bash
# Basic usage
python -m graphqa.main --data_limit 100 --graph_max_hops 2 --paths_per_qa 1

# Advanced configuration
python -m graphqa.main \
  --data_limit 1000 \
  --graph_max_hops 3 \
  --paths_per_qa 2 \
  --stage_workers "25,20,25,15,25" \
  --output_dir ./output
```

### Command-Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--data_limit` | Number of QA pairs to generate | 4000 |
| `--graph_max_hops` | Maximum hops in reasoning path | 2 |
| `--paths_per_qa` | Number of paths per QA | 1 |
| `--stage_workers` | Workers for each stage (comma-separated) | "25,20,25,15,25" |
| `--output_dir` | Output directory path | Auto-generated |
| `--no_global_filter` | Disable global deduplication | False |

## Architecture

### Pipeline Stages

```
┌─────────────────────────────────────────────────────────────┐
│  Stage 1: Graph Sampling & Path Validation (No Model)      │
│  ├─ Sample multi-hop paths from knowledge graph            │
│  ├─ Apply intelligent weighting (hub suppression, etc.)    │
│  └─ Validate paths with 4-rule checker (75% threshold)     │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Stage 2: Multi-Hop QA Generation (GPT-4o)                 │
│  ├─ Generate question from subgraph                        │
│  ├─ Ensure all nodes/edges are used                        │
│  └─ Validate answer appears in graph                       │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Stage 3: Text Blurring (Gemini)                           │
│  ├─ Rewrite question more naturally                        │
│  ├─ Remove direct entity references                        │
│  └─ Maintain logical consistency                           │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Stage 4: Direct Answer Filtering (GPT-4o)                 │
│  ├─ Test if LLM can answer directly                        │
│  ├─ Filter out too-easy questions                          │
│  └─ Keep only challenging QA pairs                         │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Stage 5: Quality Evaluation (Gemini)                      │
│  ├─ Logic check                                            │
│  ├─ Language quality check                                 │
│  ├─ Answer reasonability check                             │
│  └─ Final accept/reject decision                           │
└─────────────────────────────────────────────────────────────┘
```

### Key Components

#### 1. Knowledge Graph (`graphqa/core/knowledge_graph.py`)

- **Smart Path Sampling**: Goldilocks zone (degree 10-50), hub suppression
- **Diversity Enforcement**: Global edge usage tracking
- **Noise Filtering**: Runtime validation with regex patterns

#### 2. Path Validator (`graphqa/core/validators.py`)

- **Rule 1**: Forward connectivity (all edges searchable)
- **Rule 2**: No shortcuts (distant nodes can't directly reach answer)
- **Rule 3**: No skipping (intermediate nodes are necessary)
- **Rule 4**: Branch independence (multiple paths remain distinct)

#### 3. LLM Load Balancer (`graphqa/models/load_balancer.py`)

- Multi-endpoint management
- QPS rate limiting
- Daily quota tracking
- Exponential backoff retry
- Statistics collection

## Configuration

### Knowledge Graph Settings

```yaml
knowledge_graph:
  excluded_relations:
    - "ISBN"
    - "邮政编码"
    - "统一社会信用代码"

  bad_value_patterns:
    - '^\d{2,4}(年|月|日).*$'  # Dates
    - '^\d+\s*(cm|kg|元).*$'    # Measurements

  sampling:
    goldilocks_min: 10
    goldilocks_max: 50
    hub_threshold: 100
```

### Validation Rules

```yaml
validation:
  enabled_rules:
    - rule1  # Forward connectivity
    - rule2  # No shortcuts
  success_threshold: 0.75  # 75% pass rate
```

### Stage Configuration

```yaml
pipeline:
  workers:
    stage1: 25  # Graph sampling
    stage2: 20  # QA generation
    stage3: 25  # Text blurring
    stage4: 15  # Answer filtering
    stage5: 25  # Quality evaluation

  queue:
    initial_batch_size: 250
    min_buffer_size: 75
    max_queue_size: 500
```

## Output Format

The pipeline generates JSONL files for each stage:

```json
{
  "item_id": "abc123",
  "item_idx": 0,
  "original_data": {"title": "Albert Einstein", "information": "..."},
  "final_qa": {
    "question": "A physicist born in Germany who developed which famous theory?",
    "answer": "Theory of Relativity",
    "graph": {
      "Albert Einstein": [["profession", "Physicist"], ["nationality", "German"]],
      "Theory of Relativity": [["author", "Albert Einstein"]]
    }
  },
  "validation": {
    "is_valid": true,
    "success_rate": 0.85,
    "difficulty_level": "medium"
  },
  "is_passed": true
}
```

## Customization Guide

### Implement Your Search Function

The most critical component is the search function used for path validation:

```python
# graphqa/search/search_client.py

class SearchClient:
    """
    Implement this class with your actual search API
    """

    async def search(self, query: str, target: str) -> bool:
        """
        IMPORTANT: This function must check if searching 'query'
        returns results containing 'target'

        Example implementations:
        1. Web search: Call your search engine API
        2. Vector DB: Query embedding similarity
        3. ElasticSearch: Full-text search
        4. Custom logic: Your domain-specific retrieval

        Args:
            query: The search query (starting entity)
            target: The target text to find (destination entity)

        Returns:
            bool: True if target found, False otherwise
        """
        # Example 1: Web search API
        response = await your_search_api.search(query)
        return target in response.text

        # Example 2: Vector database
        results = await vector_db.query(query, top_k=10)
        return any(target in r.text for r in results)

        # Example 3: Knowledge base
        kb_results = knowledge_base.lookup(query)
        return self._fuzzy_match(target, kb_results)
```

### Add Custom LLM Providers

```python
# graphqa/models/llm_client.py

class CustomLLMClient(BaseLLMClient):
    """Add support for your LLM provider"""

    async def call(self, prompt: str, **kwargs) -> dict:
        # Implement your LLM API call
        response = await your_llm_api.complete(prompt)

        return {
            "success": True,
            "content": response.text,
            "model": "your-model-name"
        }
```

### Customize Prompts

Edit the markdown files in `prompts/`:

- `stage2_qa_generation.md`: Control QA generation style
- `stage3_text_blur.md`: Adjust text rewriting strategy
- `stage4_answer_filter.md`: Modify filtering criteria
- `stage5_quality_eval.md`: Define quality metrics

### Extend Validation Rules

```python
# graphqa/core/validators.py

class CustomValidator(ReasoningPathValidator):
    """Add your own validation rules"""

    async def validate_custom_rule(self, paths):
        # Implement custom logic
        # Return: {'passed': bool, 'reason': str, ...}
        pass
```

## Performance Tips

1. **Tune Worker Counts**: Adjust based on your API rate limits
   ```bash
   --stage_workers "30,20,30,10,30"  # Increase if APIs allow
   ```

2. **Batch Size Optimization**:
   - Small batches (100-200): Lower memory, more API calls
   - Large batches (500-1000): Higher throughput, more memory

3. **Success Threshold**:
   - Lower (0.5): More data, potentially lower quality
   - Higher (0.9): Less data, higher quality

4. **Path Parameters**:
   - `--graph_max_hops 2`: Easier questions, faster
   - `--graph_max_hops 3-4`: Harder questions, slower

## Monitoring

The system provides real-time monitoring:

- **Progress bars**: Per-stage completion
- **Endpoint stats**: Success rate, latency, active requests
- **Processing speed**: Items/minute tracking
- **Queue status**: Current queue sizes

## Troubleshooting

### Common Issues

1. **"No valid paths found"**
   - Check knowledge graph density
   - Reduce `graph_max_hops` or `paths_per_qa`

2. **"Validation timeout"**
   - Increase search API timeout
   - Reduce `success_threshold`

3. **"LLM rate limit exceeded"**
   - Add more endpoints to `llm_endpoints.yaml`
   - Reduce worker counts

4. **"Memory issues"**
   - Reduce `max_queue_size` in config
   - Lower `initial_batch_size`

### Debug Mode

```bash
# Enable verbose logging
python -m graphqa.main --debug --log_level DEBUG
```

## Documentation

- [Architecture Guide](docs/ARCHITECTURE.md): Detailed system design
- [API Integration](docs/API_INTEGRATION.md): Connect your services
- [Customization Guide](docs/CUSTOMIZATION.md): Extend functionality

## Examples

See `examples/` directory for:

- `sample_data.json`: Example knowledge graph data
- `run_example.py`: Complete usage example
- `custom_search.py`: Search implementation example
- `custom_llm.py`: LLM provider example

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## Citation

If you use GraphQA in your research, please cite:

```bibtex
@software{graphqa2024,
  title={GraphQA: Knowledge Graph-Based Multi-Hop QA Generation Pipeline},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/graphqa}
}
```

## License

This project is licensed under the Apache License 2.0 License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with NetworkX for graph operations
- AsyncIO for concurrent processing
- Rich for beautiful terminal UI

## Contact

- Issues: [GitHub Issues](https://github.com/yourusername/graphqa/issues)
- Email: your.email@example.com

---

<div align="center">
Made with ❤️ for the NLP community
</div>
