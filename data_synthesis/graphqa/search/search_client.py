"""
Search Client Module

This module provides the interface for search-based path validation.
Users MUST implement the SearchClient class with their own search API.
"""

import logging
from typing import Optional
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseSearchClient(ABC):
    """
    Abstract base class for search clients.

    Users must inherit from this class and implement the search() method
    with their actual search API.
    """

    @abstractmethod
    async def search(self, query: str, target: str) -> bool:
        """
        Check if searching 'query' returns results containing 'target'.

        This is the CORE function that validates whether knowledge graph paths
        are actually searchable in your system.

        Args:
            query: The search query (starting entity)
            target: The target text to find in results (destination entity)

        Returns:
            bool: True if target found in search results, False otherwise

        Example Implementation:
            ```python
            async def search(self, query: str, target: str) -> bool:
                # Call your search API
                response = await your_search_api.query(query)

                # Check if target appears in results
                for result in response.results:
                    if target in result.text or target in result.title:
                        return True

                return False
            ```
        """
        pass


class SearchClient(BaseSearchClient):
    """
    Default search client implementation.

    IMPORTANT: This is a PLACEHOLDER. You MUST replace this with your actual
    search implementation.

    Examples of search backends you might use:
    1. Web search APIs (Google, Bing, etc.)
    2. Knowledge base search
    3. Vector database search
    4. Elasticsearch/OpenSearch
    5. Custom retrieval systems
    """

    def __init__(self, config: Optional[dict] = None):
        """
        Initialize search client.

        Args:
            config: Configuration dict with search settings
                Example: {
                    "api_url": "https://your-search-api.com",
                    "api_key": "your-api-key",
                    "timeout": 60,
                    "max_results": 10
                }
        """
        self.config = config or {}
        logger.info("SearchClient initialized")
        logger.warning(
            "⚠️  Default SearchClient is a placeholder. "
            "Please implement your own search logic in graphqa/search/search_client.py"
        )

    async def search(self, query: str, target: str) -> bool:
        """
        Placeholder search implementation.

        YOU MUST IMPLEMENT THIS METHOD WITH YOUR ACTUAL SEARCH API.

        Args:
            query: Search query
            target: Target text to find

        Returns:
            bool: Always returns False (placeholder)

        Implementation Steps:
        1. Call your search API with 'query'
        2. Parse the search results
        3. Check if 'target' appears in any result
        4. Return True if found, False otherwise

        Example Implementation:
        ```python
        async def search(self, query: str, target: str) -> bool:
            import aiohttp

            url = self.config.get("api_url")
            headers = {"Authorization": f"Bearer {self.config.get('api_key')}"}
            params = {"q": query, "limit": self.config.get("max_results", 10)}

            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, params=params) as resp:
                    if resp.status == 200:
                        data = await resp.json()

                        # Check if target appears in results
                        for result in data.get("results", []):
                            text = result.get("text", "") + result.get("title", "")
                            if target in text:
                                return True

            return False
        ```
        """
        logger.error(
            f"SearchClient.search() is not implemented. "
            f"Query: {query}, Target: {target}"
        )

        raise NotImplementedError(
            "You must implement the search() method in SearchClient. "
            "See graphqa/search/search_client.py for instructions."
        )


# ============================================================================
# Fuzzy Matching Utilities (Optional Enhancement)
# ============================================================================

def normalize_text(text: str) -> str:
    """
    Normalize text for fuzzy matching.

    Args:
        text: Original text

    Returns:
        Normalized text
    """
    if not text:
        return ""

    text = str(text)

    # Remove brackets and quotes
    for char in ['《', '》', '(', ')', '（', '）', '[', ']', '【', '】', '"', '"', "'", "'", '「', '」']:
        text = text.replace(char, '')

    # Remove whitespace and punctuation
    text = text.replace(' ', '').replace('\t', '').replace('\n', '')
    import re
    text = re.sub(r'[，。、；：！？,.;:!?·—\-]', '', text)

    return text.lower()


class FuzzySearchClient(BaseSearchClient):
    """
    Enhanced search client with fuzzy matching support.

    This version supports:
    - Normalized text matching (removing punctuation, etc.)
    - Bidirectional search (A→B and B→A)
    - Optional fuzzy matching with fuzzywuzzy

    To use fuzzy matching, install: pip install fuzzywuzzy python-Levenshtein
    """

    def __init__(self, config: Optional[dict] = None):
        """
        Initialize fuzzy search client.

        Args:
            config: Configuration dict with:
                - enable_bidirectional: Enable bidirectional search (default: True)
                - fuzzy_threshold: Fuzzy match threshold 0-100 (default: 85)
                - use_fuzzy: Enable fuzzy matching (default: False)
        """
        self.config = config or {}
        self.enable_bidirectional = self.config.get('enable_bidirectional', True)
        self.fuzzy_threshold = self.config.get('fuzzy_threshold', 85)
        self.use_fuzzy = self.config.get('use_fuzzy', False)

        if self.use_fuzzy:
            try:
                from fuzzywuzzy import fuzz
                self.fuzz = fuzz
            except ImportError:
                logger.warning("fuzzywuzzy not installed. Install with: pip install fuzzywuzzy python-Levenshtein")
                self.use_fuzzy = False

        logger.info(f"FuzzySearchClient initialized (bidirectional={self.enable_bidirectional}, fuzzy={self.use_fuzzy})")

    async def search(self, query: str, target: str) -> bool:
        """
        Enhanced search with normalization and bidirectional support.

        Args:
            query: Search query
            target: Target text

        Returns:
            bool: True if match found, False otherwise
        """
        # Try forward search
        if await self._search_direction(query, target):
            return True

        # Try reverse search if enabled
        if self.enable_bidirectional:
            if await self._search_direction(target, query):
                return True

        return False

    async def _search_direction(self, query: str, target: str) -> bool:
        """
        Search in one direction.

        STILL NEEDS IMPLEMENTATION: Replace this with your actual search API call.

        Args:
            query: Search query
            target: Target text

        Returns:
            bool: True if found, False otherwise
        """
        # TODO: Implement your actual search API call here
        raise NotImplementedError("Implement your search API call in _search_direction()")

    def _fuzzy_match(self, source_text: str, target: str) -> bool:
        """
        Check if target fuzzy matches source text.

        Args:
            source_text: Source text
            target: Target text

        Returns:
            bool: True if fuzzy match, False otherwise
        """
        # Direct substring match
        if target in source_text:
            return True

        # Normalized match
        normalized_source = normalize_text(source_text)
        normalized_target = normalize_text(target)
        if normalized_target in normalized_source:
            return True

        # Fuzzy match (if enabled)
        if self.use_fuzzy and self.fuzz:
            partial_ratio = self.fuzz.partial_ratio(normalized_source, normalized_target)
            if partial_ratio >= self.fuzzy_threshold:
                return True

        return False


# ============================================================================
# Mock Search Client (For Testing Only)
# ============================================================================

class MockSearchClient(BaseSearchClient):
    """
    Mock search client for testing.

    Always returns True. DO NOT use in production.
    """

    async def search(self, query: str, target: str) -> bool:
        """Always returns True for testing."""
        logger.debug(f"MockSearchClient: {query} -> {target} = True")
        return True
