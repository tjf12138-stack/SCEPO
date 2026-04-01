"""
Data Loader Module

This module provides utilities for loading and processing data files.
Supports JSON, JSONL, and streaming large files.
"""

import json
import logging
from typing import Dict, Any, List, Iterator, Optional
from pathlib import Path
import ijson

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Data loader with support for various formats and streaming.
    """

    @staticmethod
    def load_json(filepath: str) -> List[Dict[str, Any]]:
        """
        Load data from JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            List of data items

        Raises:
            FileNotFoundError: If file doesn't exist
            json.JSONDecodeError: If JSON is invalid
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        logger.info(f"Loading data from: {filepath}")

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if not isinstance(data, list):
            data = [data]

        logger.info(f"Loaded {len(data)} items from {filepath}")
        return data

    @staticmethod
    def load_jsonl(filepath: str) -> List[Dict[str, Any]]:
        """
        Load data from JSONL (JSON Lines) file.

        Args:
            filepath: Path to JSONL file

        Returns:
            List of data items

        Raises:
            FileNotFoundError: If file doesn't exist
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        logger.info(f"Loading data from JSONL: {filepath}")

        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    item = json.loads(line)
                    data.append(item)
                except json.JSONDecodeError as e:
                    logger.warning(f"Invalid JSON at line {line_num}: {e}")
                    continue

        logger.info(f"Loaded {len(data)} items from {filepath}")
        return data

    @staticmethod
    def stream_json(filepath: str, buffer_size: int = 1000) -> Iterator[List[Dict[str, Any]]]:
        """
        Stream large JSON file in batches.

        Useful for processing very large files that don't fit in memory.

        Args:
            filepath: Path to JSON file
            buffer_size: Number of items per batch

        Yields:
            Batches of data items

        Raises:
            FileNotFoundError: If file doesn't exist
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        logger.info(f"Streaming data from: {filepath} (buffer_size={buffer_size})")

        with open(filepath, 'rb') as f:
            # Use ijson for streaming JSON parsing
            parser = ijson.items(f, 'item')

            batch = []
            total_count = 0

            for item in parser:
                batch.append(item)
                total_count += 1

                if len(batch) >= buffer_size:
                    yield batch
                    batch = []

            # Yield remaining items
            if batch:
                yield batch

        logger.info(f"Streamed {total_count} items from {filepath}")

    @staticmethod
    def stream_jsonl(filepath: str, buffer_size: int = 1000) -> Iterator[List[Dict[str, Any]]]:
        """
        Stream large JSONL file in batches.

        Args:
            filepath: Path to JSONL file
            buffer_size: Number of items per batch

        Yields:
            Batches of data items

        Raises:
            FileNotFoundError: If file doesn't exist
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        logger.info(f"Streaming data from JSONL: {filepath} (buffer_size={buffer_size})")

        batch = []
        total_count = 0

        with open(filepath, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    item = json.loads(line)
                    batch.append(item)
                    total_count += 1

                    if len(batch) >= buffer_size:
                        yield batch
                        batch = []

                except json.JSONDecodeError as e:
                    logger.warning(f"Invalid JSON at line {line_num}: {e}")
                    continue

        # Yield remaining items
        if batch:
            yield batch

        logger.info(f"Streamed {total_count} items from {filepath}")

    @staticmethod
    def save_json(data: List[Dict[str, Any]], filepath: str, indent: int = 2):
        """
        Save data to JSON file.

        Args:
            data: List of data items
            filepath: Output file path
            indent: JSON indentation (default: 2)
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving {len(data)} items to: {filepath}")

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)

        logger.info(f"Data saved to {filepath}")

    @staticmethod
    def save_jsonl(data: List[Dict[str, Any]], filepath: str):
        """
        Save data to JSONL file.

        Args:
            data: List of data items
            filepath: Output file path
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving {len(data)} items to JSONL: {filepath}")

        with open(filepath, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        logger.info(f"Data saved to {filepath}")

    @staticmethod
    def auto_load(filepath: str) -> List[Dict[str, Any]]:
        """
        Automatically detect file format and load data.

        Supports: .json, .jsonl

        Args:
            filepath: Path to data file

        Returns:
            List of data items

        Raises:
            ValueError: If file format not supported
        """
        filepath = Path(filepath)
        suffix = filepath.suffix.lower()

        if suffix == '.json':
            return DataLoader.load_json(str(filepath))
        elif suffix == '.jsonl':
            return DataLoader.load_jsonl(str(filepath))
        else:
            raise ValueError(
                f"Unsupported file format: {suffix}. "
                f"Supported formats: .json, .jsonl"
            )

    @staticmethod
    def validate_items(
        data: List[Dict[str, Any]],
        required_fields: Optional[List[str]] = None
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Validate data items and separate valid/invalid.

        Args:
            data: List of data items
            required_fields: List of required fields (default: ['title', 'information'])

        Returns:
            Tuple of (valid_items, invalid_items)
        """
        if required_fields is None:
            required_fields = ['title', 'information']

        valid_items = []
        invalid_items = []

        for item in data:
            # Check if all required fields present
            missing_fields = [field for field in required_fields if field not in item]

            if missing_fields:
                invalid_items.append({
                    'item': item,
                    'reason': f"Missing fields: {missing_fields}"
                })
            elif not item.get('title') or not item.get('title').strip():
                invalid_items.append({
                    'item': item,
                    'reason': "Empty title"
                })
            else:
                valid_items.append(item)

        if invalid_items:
            logger.warning(
                f"Validation: {len(valid_items)} valid, {len(invalid_items)} invalid items"
            )

        return valid_items, invalid_items


class KnowledgeGraphDataLoader:
    """
    Specialized data loader for knowledge graph construction.
    """

    @staticmethod
    def load_and_build_graph(filepath: str, graph_instance):
        """
        Load data and build knowledge graph.

        Args:
            filepath: Path to data file
            graph_instance: KnowledgeGraph instance

        Returns:
            KnowledgeGraph instance (same as input, for chaining)
        """
        from graphqa.core.knowledge_graph import KnowledgeGraph

        if not isinstance(graph_instance, KnowledgeGraph):
            raise TypeError("graph_instance must be a KnowledgeGraph instance")

        # Load data
        data = DataLoader.auto_load(filepath)

        # Validate
        valid_items, invalid_items = DataLoader.validate_items(data)

        logger.info(f"Building knowledge graph from {len(valid_items)} valid items")

        # Add items to graph
        for item in valid_items:
            graph_instance.add_item(item)

        # Print statistics
        stats = graph_instance.get_statistics()
        logger.info(
            f"Knowledge graph built: {stats['total_nodes']} nodes, "
            f"{stats['total_edges']} edges"
        )

        if invalid_items:
            logger.warning(
                f"Skipped {len(invalid_items)} invalid items. "
                f"See logs for details."
            )
            for invalid in invalid_items[:5]:  # Show first 5
                logger.debug(f"Invalid item: {invalid}")

        return graph_instance

    @staticmethod
    def load_from_multiple_files(
        filepaths: List[str],
        graph_instance
    ):
        """
        Load data from multiple files and build graph.

        Args:
            filepaths: List of file paths
            graph_instance: KnowledgeGraph instance

        Returns:
            KnowledgeGraph instance
        """
        logger.info(f"Loading data from {len(filepaths)} files")

        for filepath in filepaths:
            try:
                KnowledgeGraphDataLoader.load_and_build_graph(filepath, graph_instance)
            except Exception as e:
                logger.error(f"Failed to load {filepath}: {e}")
                continue

        stats = graph_instance.get_statistics()
        logger.info(
            f"Final graph: {stats['total_nodes']} nodes, "
            f"{stats['total_edges']} edges"
        )

        return graph_instance
