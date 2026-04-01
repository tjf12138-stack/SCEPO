"""
GraphQA: Multi-Hop QA Generation from Knowledge Graphs

This package provides tools for generating high-quality multi-hop QA pairs
from knowledge graphs with intelligent path sampling and validation.
"""

__version__ = '1.0.0'
__author__ = 'GraphQA Contributors'

# Core components
from graphqa.core.knowledge_graph import KnowledgeGraph
from graphqa.core.validators import ReasoningPathValidator
from graphqa.core.pipeline import (
    PipelineManager,
    PipelineTask,
    Stage1Processor,
    Stage2Processor,
    Stage3Processor,
    Stage4Processor,
    Stage5Processor
)

# Model components
from graphqa.models.llm_client import (
    BaseLLMClient,
    LLMClient,
    OpenAILLMClient,
    AzureOpenAIClient,
    SelfHostedLLMClient,
    MockLLMClient
)
from graphqa.models.load_balancer import LLMLoadBalancer, EndpointManager

# Search components
from graphqa.search.search_client import (
    BaseSearchClient,
    SearchClient,
    FuzzySearchClient,
    MockSearchClient
)

# Utility components
from graphqa.utils.config_loader import ConfigLoader, load_env_file
from graphqa.utils.data_loader import DataLoader, KnowledgeGraphDataLoader
from graphqa.utils.progress import ProgressTracker, AsyncProgressTracker

# Expose main components
__all__ = [
    # Core
    'KnowledgeGraph',
    'ReasoningPathValidator',
    'PipelineManager',
    'PipelineTask',
    'Stage1Processor',
    'Stage2Processor',
    'Stage3Processor',
    'Stage4Processor',
    'Stage5Processor',

    # Models
    'BaseLLMClient',
    'LLMClient',
    'OpenAILLMClient',
    'AzureOpenAIClient',
    'SelfHostedLLMClient',
    'MockLLMClient',
    'LLMLoadBalancer',
    'EndpointManager',

    # Search
    'BaseSearchClient',
    'SearchClient',
    'FuzzySearchClient',
    'MockSearchClient',

    # Utils
    'ConfigLoader',
    'load_env_file',
    'DataLoader',
    'KnowledgeGraphDataLoader',
    'ProgressTracker',
    'AsyncProgressTracker',
]
