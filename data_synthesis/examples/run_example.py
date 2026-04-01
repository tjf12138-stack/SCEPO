"""
Example: Complete GraphQA Pipeline Usage

This example demonstrates how to use GraphQA with your own data and APIs.
"""

import asyncio
import sys
sys.path.insert(0, '..')

from graphqa import KnowledgeGraph
from graphqa.search.search_client import SearchClient


# ============================================================================
# Step 1: Implement Your Search Client
# ============================================================================

class MySearchClient(SearchClient):
    """
    Example search client implementation.

    Replace this with your actual search API integration.
    """

    async def search(self, query: str, target: str) -> bool:
        """
        Implement your search logic here.

        Example implementation options:
        1. Web search API (Google, Bing)
        2. Knowledge base search
        3. Vector database query
        4. Custom retrieval system
        """
        # Example: Simple mock implementation
        print(f"Searching: query='{query}', target='{target}'")

        # TODO: Replace with your actual search API call
        # Example:
        # response = await your_search_api.search(query)
        # return target in response.text

        # For now, return True for demonstration
        return True


# ============================================================================
# Step 2: Build Knowledge Graph
# ============================================================================

def build_knowledge_graph(data_path: str) -> KnowledgeGraph:
    """
    Build knowledge graph from your data.

    Args:
        data_path: Path to JSON file with entity data

    Returns:
        KnowledgeGraph instance
    """
    import json

    # Initialize graph with config
    config = {
        'goldilocks_min': 10,
        'goldilocks_max': 50,
        'hub_threshold': 100,
    }
    kg = KnowledgeGraph(config=config)

    # Load data
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Add items to graph
    for item in data:
        kg.add_item(item)

    # Print statistics
    stats = kg.get_statistics()
    print(f"\nKnowledge Graph Statistics:")
    print(f"  Nodes: {stats['total_nodes']}")
    print(f"  Edges: {stats['total_edges']}")

    return kg


# ============================================================================
# Step 3: Sample Paths
# ============================================================================

def sample_paths_example(kg: KnowledgeGraph):
    """
    Demonstrate path sampling from knowledge graph.

    Args:
        kg: Knowledge graph instance
    """
    print("\n" + "="*60)
    print("Path Sampling Example")
    print("="*60)

    # Sample paths from "Albert Einstein"
    paths = kg.sample_subgraph_paths(
        start_entity="Albert Einstein",
        num_paths=2,
        path_length=2,
        max_attempts=100
    )

    print(f"\nSampled {len(paths)} paths:")
    for i, path in enumerate(paths, 1):
        print(f"\nPath {i}:")
        print(f"  Nodes: {' → '.join(path['nodes'])}")
        print(f"  Edges:")
        for edge in path['edges']:
            print(f"    - {edge['from']} --[{edge['relation']}]--> {edge['to']}")


# ============================================================================
# Step 4: Validate Paths (Optional)
# ============================================================================

async def validate_paths_example():
    """
    Demonstrate path validation with search client.
    """
    print("\n" + "="*60)
    print("Path Validation Example")
    print("="*60)

    # Initialize search client
    search_client = MySearchClient()

    # Test search functionality
    result = await search_client.search(
        query="Albert Einstein",
        target="Theory of Relativity"
    )

    print(f"\nSearch Test:")
    print(f"  Query: 'Albert Einstein'")
    print(f"  Target: 'Theory of Relativity'")
    print(f"  Result: {'Found' if result else 'Not Found'}")


# ============================================================================
# Main Function
# ============================================================================

async def main():
    """Main execution function."""
    print("GraphQA Example - Complete Pipeline")
    print("="*60)

    # Step 1: Build knowledge graph
    print("\n1. Building knowledge graph...")
    kg = build_knowledge_graph('sample_data.json')

    # Save/load graph (optional)
    print("\n2. Saving graph...")
    kg.save_graph('sample_graph.pkl')

    print("\n3. Loading graph...")
    kg_loaded = KnowledgeGraph()
    kg_loaded.load_graph('sample_graph.pkl')

    # Step 2: Sample paths
    print("\n4. Sampling paths...")
    sample_paths_example(kg_loaded)

    # Step 3: Validate paths
    print("\n5. Validating paths...")
    await validate_paths_example()

    print("\n" + "="*60)
    print("Example completed!")
    print("\nNext steps:")
    print("1. Implement MySearchClient with your actual search API")
    print("2. Configure LLM endpoints in config/llm_endpoints.yaml")
    print("3. Run the full pipeline with: python -m graphqa.main")


if __name__ == "__main__":
    asyncio.run(main())
