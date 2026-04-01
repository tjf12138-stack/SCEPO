"""
Knowledge Graph Module

This module provides intelligent path sampling from knowledge graphs with:
- Hub node suppression
- Diversity enforcement
- Runtime noise filtering
- Anti-shortcut detection
"""

import networkx as nx
import pickle
import random
import re
from typing import Dict, List, Any, Optional, Tuple, Set
from collections import Counter
import logging

logger = logging.getLogger(__name__)


class KnowledgeGraph:
    """
    Knowledge Graph with intelligent path sampling.

    Solves 4 key problems in QA generation:
    1. Weak conditions -> Enhanced regex filtering
    2. Shortcut leakage -> Reverse uniqueness detection
    3. Unreasonable blurring -> Hub node suppression
    4. Non-unique answers -> Diversity penalty
    """

    # Relations to exclude (metadata that doesn't help reasoning)
    EXCLUDED_RELATIONS = {
        "ISBN", "拼音", "注音", "外文名", "邮政编码",
        "统一社会信用代码", "门票价格", "开放时间",
        "imdb编号", "备案号", "身高", "体重", "血型",
        "定价", "装帧", "丛书"
    }

    # Regex patterns to filter weak condition nodes
    BAD_VALUE_PATTERNS = [
        r'^\d+$',  # Pure numbers
        r'^[a-zA-Z0-9\s\W]+$',  # Only alphanumeric/symbols
        r'^(无|未知|不详|待定|null|None)$',  # Placeholders
        r'^\d{2,4}(年|月|日|世纪).*$',  # Dates
        r'^\d+(\.\d+)?\s*(cm|kg|元|万|集|岁|分)[\u4e00-\u9fa5]*$',  # Measurements
        r'^\d+\s*[\u4e00-\u9fa5]{1,2}$',  # Short numeric descriptions
    ]

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize knowledge graph.

        Args:
            config: Configuration dict with optional fields:
                - excluded_relations: List of relations to exclude
                - bad_value_patterns: List of regex patterns for filtering
                - goldilocks_min: Min degree for ideal nodes (default: 10)
                - goldilocks_max: Max degree for ideal nodes (default: 50)
        """
        self.graph = nx.MultiDiGraph()

        if config:
            self.EXCLUDED_RELATIONS.update(config.get('excluded_relations', []))
            self.BAD_VALUE_PATTERNS.extend(config.get('bad_value_patterns', []))
            self.goldilocks_min = config.get('goldilocks_min', 10)
            self.goldilocks_max = config.get('goldilocks_max', 50)
            self.hub_threshold = config.get('hub_threshold', 100)
            self.superhub_threshold = config.get('superhub_threshold', 500)
        else:
            self.goldilocks_min = 10
            self.goldilocks_max = 50
            self.hub_threshold = 100
            self.superhub_threshold = 500

    def add_item(self, item: Dict[str, Any]):
        """
        Add an item to the knowledge graph.

        Args:
            item: Dict with 'title' and 'information' fields
                Example: {
                    "title": "Albert Einstein",
                    "information": "{profession=Physicist, nationality=German}"
                }
        """
        title = item.get('title', '')
        if not title:
            return

        self.graph.add_node(title)

        info_str = item.get('information', '')
        if info_str:
            for key, value in self._parse_information(info_str):
                if not value or key in self.EXCLUDED_RELATIONS:
                    continue
                self.graph.add_node(value)
                self.graph.add_edge(title, value, relation=key)

    def _parse_information(self, info_str: str) -> List[Tuple[str, str]]:
        """
        Parse information string into key-value pairs.

        Args:
            info_str: String like "{key1=value1, key2=value2}"

        Returns:
            List of (key, value) tuples
        """
        kvps = []
        if not info_str:
            return kvps

        info_str = info_str.strip()
        if info_str.startswith('{') and info_str.endswith('}'):
            info_str = info_str[1:-1]

        parts = info_str.split(',')
        for part in parts:
            part = part.strip()
            if '=' in part:
                key, value = part.split('=', 1)
                kvps.append((key.strip(), value.strip()))

        return kvps

    def _is_valid_node(self, node: str) -> bool:
        """
        Check if node is valid (runtime filtering).

        Args:
            node: Node name

        Returns:
            True if valid, False otherwise
        """
        if not isinstance(node, str):
            return False

        node = node.strip()
        if len(node) < 2:
            return False

        for pattern in self.BAD_VALUE_PATTERNS:
            if re.match(pattern, node, re.IGNORECASE):
                return False

        return True

    def _get_valid_edge_relation(self, u: str, v: str) -> Optional[str]:
        """
        Get valid relation for edge (handles MultiDiGraph).

        Args:
            u: Source node
            v: Target node

        Returns:
            Valid relation name or None
        """
        if not self.graph.has_edge(u, v):
            return None

        edges_data = self.graph.get_edge_data(u, v)
        valid_relations = []

        for key, attr in edges_data.items():
            rel = attr.get('relation', '')
            if rel and rel not in self.EXCLUDED_RELATIONS:
                valid_relations.append(rel)

        return valid_relations[0] if valid_relations else None

    def _calculate_node_weight(
        self,
        node: str,
        is_intermediate: bool,
        edge_usage_count: int,
        is_first_hop: bool,
        low_weight: float = 0.01
    ) -> float:
        """
        Calculate node sampling weight with intelligent penalties.

        Args:
            node: Target node
            is_intermediate: Whether node is intermediate in path
            edge_usage_count: How many times this edge was used in previous paths
            is_first_hop: Whether this is the first hop in the path
            low_weight: Suppression coefficient (default: 0.01)

        Returns:
            Sampling weight (higher = more likely to be selected)
        """
        degree = self.graph.degree(node)

        # Base weight with hub suppression
        if degree > self.superhub_threshold:
            weight = low_weight  # Super hubs (e.g., "movie", "USA")
        elif degree > self.hub_threshold:
            weight = 10 * low_weight  # Regular hubs
        elif self.goldilocks_min <= degree <= self.goldilocks_max:
            weight = 10.0  # Goldilocks zone (ideal nodes)
        else:
            weight = 0.1  # Default low weight

        # Shortcut suppression (for intermediate nodes)
        if is_intermediate and degree <= 1:
            weight = 5 * low_weight  # Dead-end or unique path

        # Diversity penalty (encourage exploration of new edges)
        if edge_usage_count > 0:
            if is_first_hop:
                weight *= 0.001  # Strongly avoid reusing first hop
            else:
                weight *= (0.2 ** edge_usage_count)  # Exponential decay

        return weight

    def sample_subgraph_paths(
        self,
        start_entity: str,
        num_paths: int = 5,
        path_length: int = 3,
        max_attempts: int = 1000,
        max_layer_size: int = 500
    ) -> List[Dict[str, Any]]:
        """
        Sample diverse multi-hop paths from the knowledge graph.

        This is the core algorithm that generates reasoning paths with:
        - Hub node suppression (avoid generic nodes like "movie")
        - Diversity enforcement (avoid path homogeneity)
        - Runtime filtering (exclude weak condition nodes)
        - Anti-shortcut detection (prevent trivial paths)

        Args:
            start_entity: Starting node (usually the answer entity)
            num_paths: Number of paths to sample
            path_length: Length of each path (number of hops)
            max_attempts: Maximum sampling attempts
            max_layer_size: Maximum nodes per BFS layer

        Returns:
            List of path dicts, each containing:
                - nodes: List of node names in path
                - edges: List of edge dicts with 'from', 'to', 'relation'
        """
        # Validate start entity
        if start_entity not in self.graph or not self._is_valid_node(start_entity):
            logger.warning(f"Invalid start entity: {start_entity}")
            return []

        # Step 1: Layered BFS with runtime filtering
        layers = {0: [start_entity]}
        visited = {start_entity}
        max_reachable_level = 0

        for level in range(1, path_length + 1):
            layers[level] = []

            for node in layers[level - 1]:
                # Get neighbors (both forward and backward)
                neighbors = list(self.graph.successors(node)) + list(self.graph.predecessors(node))

                for neigh in neighbors:
                    if neigh not in visited and self._is_valid_node(neigh):
                        layers[level].append(neigh)
                        visited.add(neigh)

            # Limit layer size
            if len(layers[level]) > max_layer_size:
                layers[level] = random.sample(layers[level], max_layer_size)

            if layers[level]:
                max_reachable_level = level
            else:
                break

        if max_reachable_level < path_length:
            logger.warning(f"Cannot reach depth {path_length} from {start_entity}")
            return []

        # Step 2: Random walks with intelligent weighting
        paths_set = set()
        results = []
        attempts = 0
        consecutive_failures = 0

        # Global edge usage counter (for diversity)
        global_edge_usage = Counter()

        while len(results) < num_paths and attempts < max_attempts:
            attempts += 1
            path_nodes = [start_entity]
            path_edges = []
            current = start_entity
            path_success = True

            current_path_edges_signature = []

            # Build path step by step
            for level in range(1, path_length + 1):
                fwd_neighbors = list(self.graph.successors(current))
                rev_neighbors = list(self.graph.predecessors(current))
                candidates = []

                # Collect forward edges
                for neigh in fwd_neighbors:
                    if neigh in path_nodes or not self._is_valid_node(neigh):
                        continue
                    rel = self._get_valid_edge_relation(current, neigh)
                    if rel:
                        candidates.append({
                            'node': neigh,
                            'dir': 'fwd',
                            'from': current,
                            'to': neigh,
                            'rel': rel
                        })

                # Collect reverse edges
                for neigh in rev_neighbors:
                    if neigh in path_nodes or not self._is_valid_node(neigh):
                        continue
                    rel = self._get_valid_edge_relation(neigh, current)
                    if rel:
                        candidates.append({
                            'node': neigh,
                            'dir': 'rev',
                            'from': neigh,
                            'to': current,
                            'rel': rel
                        })

                # BFS guidance (prefer nodes from target layer)
                if level in layers and layers[level]:
                    layer_candidates = [c for c in candidates if c['node'] in layers[level]]
                    if layer_candidates:
                        candidates = layer_candidates

                if not candidates:
                    path_success = False
                    break

                # Calculate weights for each candidate
                is_intermediate = (level < path_length)
                is_first_hop = (level == 1)

                weights = []
                for cand in candidates:
                    edge_sig = tuple(sorted((cand['from'], cand['to'])))
                    usage_count = global_edge_usage[edge_sig]

                    w = self._calculate_node_weight(
                        cand['node'],
                        is_intermediate,
                        usage_count,
                        is_first_hop,
                        low_weight=0.01
                    )

                    # Anti-shortcut penalty
                    if cand['dir'] == 'rev' and self.graph.out_degree(cand['node']) == 1:
                        w *= 0.1

                    weights.append(w)

                # Normalize weights
                total_w = sum(weights)
                if total_w == 0:
                    weights = [1.0] * len(candidates)

                # Sample next node
                selected = random.choices(candidates, weights=weights, k=1)[0]

                # Record edge
                edge_info = {
                    'from': selected['from'],
                    'to': selected['to'],
                    'relation': selected['rel']
                }
                if selected['dir'] == 'rev':
                    edge_info['reverse'] = True

                path_nodes.append(selected['node'])
                path_edges.append(edge_info)

                edge_sig = tuple(sorted((selected['from'], selected['to'])))
                current_path_edges_signature.append(edge_sig)

                current = selected['node']

            # Check if path is complete and unique
            if path_success and len(path_nodes) == path_length + 1:
                path_tuple = tuple(path_nodes)

                if path_tuple not in paths_set:
                    paths_set.add(path_tuple)
                    results.append({
                        'nodes': path_nodes,
                        'edges': path_edges
                    })

                    # Update global edge usage (diversity enforcement)
                    for sig in current_path_edges_signature:
                        global_edge_usage[sig] += 1

                    consecutive_failures = 0
                else:
                    consecutive_failures += 1
            else:
                consecutive_failures += 1

            # Early termination if stuck
            if consecutive_failures >= 50:
                break

        logger.info(f"Sampled {len(results)} paths from {start_entity} after {attempts} attempts")
        return results

    def save_graph(self, filepath: str):
        """Save graph to pickle file."""
        data = {'graph': self.graph}
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"Graph saved to {filepath}")

    def load_graph(self, filepath: str):
        """Load graph from pickle file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.graph = data['graph']
        logger.info(f"Graph loaded from {filepath}")

    def get_statistics(self) -> Dict[str, int]:
        """Get graph statistics."""
        return {
            'total_nodes': self.graph.number_of_nodes(),
            'total_edges': self.graph.number_of_edges(),
        }
