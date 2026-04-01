"""
Reasoning Path Validator

This module implements 4-rule validation for multi-hop reasoning paths:
- Rule1: Forward connectivity (all edges searchable)
- Rule2: No shortcuts (distant nodes can't directly reach answer)
- Rule3: No skipping (intermediate nodes are necessary)
- Rule4: Branch independence (multiple paths remain distinct)
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)


class ReasoningPathValidator:
    """
    Validates reasoning paths using search-based verification.

    This validator ensures that generated QA pairs require genuine multi-hop
    reasoning by checking that intermediate steps are truly necessary.
    """

    def __init__(
        self,
        search_client,
        enabled_rules: Optional[List[str]] = None,
        success_threshold: float = 0.75
    ):
        """
        Initialize path validator.

        Args:
            search_client: Instance of SearchClient for path verification
            enabled_rules: List of rules to enable (default: all 4 rules)
            success_threshold: Minimum success rate to pass validation (0.0-1.0)
        """
        self.search_client = search_client
        self.enabled_rules = enabled_rules or ['rule1', 'rule2', 'rule3', 'rule4']
        self.success_threshold = success_threshold

        logger.info(
            f"ReasoningPathValidator initialized with rules: {self.enabled_rules}, "
            f"threshold: {success_threshold}"
        )

    async def validate_path(
        self,
        path: Dict[str, Any],
        verbose: bool = False
    ) -> Dict[str, Any]:
        """
        Validate a single reasoning path.

        Args:
            path: Path dict with 'nodes' and 'edges' fields
                Example: {
                    'nodes': ['A', 'B', 'C', 'D'],
                    'edges': [
                        {'from': 'A', 'to': 'B', 'relation': 'rel1'},
                        {'from': 'B', 'to': 'C', 'relation': 'rel2'},
                        {'from': 'C', 'to': 'D', 'relation': 'rel3'}
                    ]
                }
            verbose: Enable detailed logging

        Returns:
            Validation result dict with:
                - success: bool (True if passed validation)
                - rules_passed: Dict[str, bool] (results for each rule)
                - success_rate: float (ratio of rules passed)
                - difficulty_level: int (1-4, based on rules passed)
                - details: Dict (detailed validation information)
        """
        if not path or 'nodes' not in path or 'edges' not in path:
            return {
                'success': False,
                'rules_passed': {},
                'success_rate': 0.0,
                'difficulty_level': 0,
                'details': {'error': 'Invalid path format'}
            }

        nodes = path['nodes']
        edges = path['edges']

        if len(nodes) < 2:
            return {
                'success': False,
                'rules_passed': {},
                'success_rate': 0.0,
                'difficulty_level': 0,
                'details': {'error': 'Path too short'}
            }

        # Extract start and end entities
        start_entity = nodes[0]
        answer_entity = nodes[-1]
        intermediate_nodes = nodes[1:-1] if len(nodes) > 2 else []

        # Run validation rules
        rules_passed = {}
        details = {}

        if 'rule1' in self.enabled_rules:
            rule1_result = await self._validate_rule1(start_entity, nodes, edges)
            rules_passed['rule1'] = rule1_result['passed']
            details['rule1'] = rule1_result['details']
            if verbose:
                logger.info(f"Rule1 (Forward Connectivity): {rule1_result['passed']}")

        if 'rule2' in self.enabled_rules:
            rule2_result = await self._validate_rule2(start_entity, answer_entity, intermediate_nodes)
            rules_passed['rule2'] = rule2_result['passed']
            details['rule2'] = rule2_result['details']
            if verbose:
                logger.info(f"Rule2 (No Shortcuts): {rule2_result['passed']}")

        if 'rule3' in self.enabled_rules:
            rule3_result = await self._validate_rule3(start_entity, answer_entity, intermediate_nodes)
            rules_passed['rule3'] = rule3_result['passed']
            details['rule3'] = rule3_result['details']
            if verbose:
                logger.info(f"Rule3 (No Skipping): {rule3_result['passed']}")

        if 'rule4' in self.enabled_rules and len(intermediate_nodes) > 0:
            rule4_result = await self._validate_rule4(intermediate_nodes, answer_entity)
            rules_passed['rule4'] = rule4_result['passed']
            details['rule4'] = rule4_result['details']
            if verbose:
                logger.info(f"Rule4 (Branch Independence): {rule4_result['passed']}")

        # Calculate success rate
        total_rules = len(rules_passed)
        passed_count = sum(1 for passed in rules_passed.values() if passed)
        success_rate = passed_count / total_rules if total_rules > 0 else 0.0

        # Determine difficulty level (more rules passed = harder question)
        difficulty_level = passed_count

        # Overall success
        success = success_rate >= self.success_threshold

        return {
            'success': success,
            'rules_passed': rules_passed,
            'success_rate': success_rate,
            'difficulty_level': difficulty_level,
            'details': details
        }

    async def _validate_rule1(
        self,
        start_entity: str,
        nodes: List[str],
        edges: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """
        Rule1: Forward Connectivity

        All edges in the path should be searchable in forward direction.
        For each edge (A -> B), searching A should return B.

        Args:
            start_entity: Starting node
            nodes: All nodes in path
            edges: All edges in path

        Returns:
            Dict with 'passed' (bool) and 'details' (dict)
        """
        searchable_edges = []
        failed_edges = []

        for edge in edges:
            from_node = edge['from']
            to_node = edge['to']

            # Check if searching from_node returns to_node
            try:
                found = await self.search_client.search(query=from_node, target=to_node)

                if found:
                    searchable_edges.append(edge)
                else:
                    failed_edges.append(edge)

            except Exception as e:
                logger.error(f"Search error in Rule1: {e}")
                failed_edges.append(edge)

        passed = len(failed_edges) == 0

        return {
            'passed': passed,
            'details': {
                'total_edges': len(edges),
                'searchable_edges': len(searchable_edges),
                'failed_edges': len(failed_edges),
                'failed_edge_list': failed_edges
            }
        }

    async def _validate_rule2(
        self,
        start_entity: str,
        answer_entity: str,
        intermediate_nodes: List[str]
    ) -> Dict[str, Any]:
        """
        Rule2: No Shortcuts

        Distant nodes (not directly connected) should NOT directly reach the answer.
        This ensures the path isn't trivially simple.

        Args:
            start_entity: Starting node
            answer_entity: Answer node
            intermediate_nodes: Intermediate nodes in path

        Returns:
            Dict with 'passed' (bool) and 'details' (dict)
        """
        shortcuts_found = []

        # Check if any intermediate node can directly reach answer
        for node in intermediate_nodes:
            try:
                found = await self.search_client.search(query=node, target=answer_entity)

                if found:
                    shortcuts_found.append({
                        'from': node,
                        'to': answer_entity
                    })

            except Exception as e:
                logger.error(f"Search error in Rule2: {e}")

        # No shortcuts found = passed
        passed = len(shortcuts_found) == 0

        return {
            'passed': passed,
            'details': {
                'shortcuts_found': len(shortcuts_found),
                'shortcut_list': shortcuts_found
            }
        }

    async def _validate_rule3(
        self,
        start_entity: str,
        answer_entity: str,
        intermediate_nodes: List[str]
    ) -> Dict[str, Any]:
        """
        Rule3: No Skipping

        Intermediate nodes should be necessary - you shouldn't be able to
        go directly from start to answer.

        Args:
            start_entity: Starting node
            answer_entity: Answer node
            intermediate_nodes: Intermediate nodes in path

        Returns:
            Dict with 'passed' (bool) and 'details' (dict)
        """
        # Check if start can directly reach answer
        direct_reachable = False

        try:
            found = await self.search_client.search(query=start_entity, target=answer_entity)
            direct_reachable = found

        except Exception as e:
            logger.error(f"Search error in Rule3: {e}")

        # NOT directly reachable = passed (intermediate nodes are necessary)
        passed = not direct_reachable

        return {
            'passed': passed,
            'details': {
                'direct_reachable': direct_reachable,
                'intermediate_nodes_necessary': passed
            }
        }

    async def _validate_rule4(
        self,
        intermediate_nodes: List[str],
        answer_entity: str
    ) -> Dict[str, Any]:
        """
        Rule4: Branch Independence

        If there are multiple intermediate nodes, they should represent
        independent reasoning branches (not all directly connected to answer).

        Args:
            intermediate_nodes: Intermediate nodes in path
            answer_entity: Answer node

        Returns:
            Dict with 'passed' (bool) and 'details' (dict)
        """
        if len(intermediate_nodes) <= 1:
            # Single intermediate node - rule doesn't apply
            return {
                'passed': True,
                'details': {
                    'reason': 'Only one intermediate node, rule N/A'
                }
            }

        # Count how many intermediate nodes can directly reach answer
        direct_connections = []

        for node in intermediate_nodes:
            try:
                found = await self.search_client.search(query=node, target=answer_entity)

                if found:
                    direct_connections.append(node)

            except Exception as e:
                logger.error(f"Search error in Rule4: {e}")

        # If ALL intermediate nodes connect directly to answer, paths aren't independent
        all_connected = len(direct_connections) == len(intermediate_nodes)
        passed = not all_connected

        return {
            'passed': passed,
            'details': {
                'total_intermediate': len(intermediate_nodes),
                'direct_connections': len(direct_connections),
                'all_connected': all_connected,
                'independent_branches': passed
            }
        }

    async def validate_paths_batch(
        self,
        paths: List[Dict[str, Any]],
        verbose: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Validate multiple paths in batch.

        Args:
            paths: List of path dicts
            verbose: Enable detailed logging

        Returns:
            List of validation results
        """
        results = []

        for i, path in enumerate(paths):
            if verbose:
                logger.info(f"Validating path {i+1}/{len(paths)}")

            result = await self.validate_path(path, verbose=verbose)
            results.append(result)

        return results

    def get_statistics(self, validation_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate statistics from validation results.

        Args:
            validation_results: List of validation result dicts

        Returns:
            Statistics dict with aggregated metrics
        """
        if not validation_results:
            return {}

        total = len(validation_results)
        passed = sum(1 for r in validation_results if r['success'])

        # Rule-wise statistics
        rule_stats = defaultdict(lambda: {'passed': 0, 'failed': 0})

        for result in validation_results:
            for rule, passed_flag in result.get('rules_passed', {}).items():
                if passed_flag:
                    rule_stats[rule]['passed'] += 1
                else:
                    rule_stats[rule]['failed'] += 1

        # Difficulty distribution
        difficulty_dist = defaultdict(int)
        for result in validation_results:
            level = result.get('difficulty_level', 0)
            difficulty_dist[level] += 1

        # Average success rate
        avg_success_rate = sum(r['success_rate'] for r in validation_results) / total

        return {
            'total_paths': total,
            'passed_paths': passed,
            'failed_paths': total - passed,
            'pass_rate': passed / total,
            'average_success_rate': avg_success_rate,
            'rule_statistics': dict(rule_stats),
            'difficulty_distribution': dict(difficulty_dist)
        }
