"""
GraphQA Main Entry Point

This module provides the main CLI for running the GraphQA pipeline.
"""

import asyncio
import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

# Import core components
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

# Import models
from graphqa.models.llm_client import LLMClient
from graphqa.models.load_balancer import LLMLoadBalancer

# Import search
from graphqa.search.search_client import SearchClient

# Import utilities
from graphqa.utils.config_loader import ConfigLoader, load_env_file
from graphqa.utils.data_loader import KnowledgeGraphDataLoader, DataLoader
from graphqa.utils.progress import ProgressTracker

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class GraphQA:
    """
    Main GraphQA application class.
    """

    def __init__(self, config_dir: Optional[str] = None):
        """
        Initialize GraphQA application.

        Args:
            config_dir: Directory containing configuration files
        """
        self.config_loader = ConfigLoader(config_dir=config_dir)
        self.config = None
        self.endpoints_config = None
        self.kg = None
        self.validator = None
        self.llm_client = None
        self.load_balancer = None
        self.pipeline_manager = None

        logger.info("GraphQA initialized")

    def load_configuration(self):
        """Load and validate configuration."""
        logger.info("Loading configuration...")

        try:
            self.config, self.endpoints_config = self.config_loader.load_and_validate()
            logger.info("Configuration loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            raise

    def initialize_knowledge_graph(self, data_path: str):
        """
        Initialize knowledge graph from data file.

        Args:
            data_path: Path to data file (JSON or JSONL)
        """
        logger.info(f"Initializing knowledge graph from: {data_path}")

        # Create knowledge graph
        kg_config = self.config.get('knowledge_graph', {})
        self.kg = KnowledgeGraph(config=kg_config)

        # Load data and build graph
        KnowledgeGraphDataLoader.load_and_build_graph(data_path, self.kg)

        stats = self.kg.get_statistics()
        logger.info(
            f"Knowledge graph initialized: {stats['total_nodes']} nodes, "
            f"{stats['total_edges']} edges"
        )

    def initialize_search_client(self):
        """Initialize search client."""
        logger.info("Initializing search client...")

        search_config = self.config.get('search', {})
        self.search_client = SearchClient(config=search_config)

        logger.info("Search client initialized")
        logger.warning(
            "⚠️  Using placeholder SearchClient. "
            "Please implement your own search integration!"
        )

    def initialize_validator(self):
        """Initialize path validator."""
        logger.info("Initializing path validator...")

        validation_config = self.config.get('validation', {})

        self.validator = ReasoningPathValidator(
            search_client=self.search_client,
            enabled_rules=validation_config.get('enabled_rules', ['rule1', 'rule2', 'rule3', 'rule4']),
            success_threshold=validation_config.get('success_threshold', 0.75)
        )

        logger.info("Path validator initialized")

    def initialize_llm_client(self):
        """Initialize LLM client and load balancer."""
        logger.info("Initializing LLM client...")

        # Create LLM client
        self.llm_client = LLMClient()

        # Create load balancer
        models_config = self.endpoints_config.get('models', {})
        self.load_balancer = LLMLoadBalancer(endpoints_config=models_config)

        logger.info("LLM client and load balancer initialized")
        logger.warning(
            "⚠️  Using placeholder LLMClient. "
            "Please implement your own LLM integration!"
        )

    def load_prompts(self) -> Dict[int, str]:
        """
        Load prompt templates for all stages.

        Returns:
            Dict mapping stage number to prompt text
        """
        logger.info("Loading prompt templates...")

        prompts = {}

        prompt_files = {
            2: 'stage2_qa_generation.md',
            3: 'stage3_text_blur.md',
            4: 'stage4_answer_filter.md',
            5: 'stage5_quality_eval.md'
        }

        for stage_num, filename in prompt_files.items():
            try:
                prompt = self.config_loader.load_prompt(filename)
                prompts[stage_num] = prompt
                logger.info(f"Loaded prompt for stage {stage_num}")
            except FileNotFoundError:
                logger.error(f"Prompt file not found: {filename}")
                raise

        return prompts

    def initialize_pipeline(self):
        """Initialize pipeline processors and manager."""
        logger.info("Initializing pipeline...")

        # Load prompts
        prompts = self.load_prompts()

        # Get pipeline configuration
        pipeline_config = self.config.get('pipeline', {})

        # Create stage processors
        processors = {
            1: Stage1Processor(
                knowledge_graph=self.kg,
                validator=self.validator,
                config=pipeline_config.get('stage1', {})
            ),
            2: Stage2Processor(
                llm_client=self.llm_client,
                load_balancer=self.load_balancer,
                prompt_template=prompts[2],
                config=pipeline_config.get('stage2', {})
            ),
            3: Stage3Processor(
                llm_client=self.llm_client,
                load_balancer=self.load_balancer,
                prompt_template=prompts[3],
                config=pipeline_config.get('stage3', {})
            ),
            4: Stage4Processor(
                llm_client=self.llm_client,
                load_balancer=self.load_balancer,
                config=pipeline_config.get('stage4', {})
            ),
            5: Stage5Processor(
                llm_client=self.llm_client,
                load_balancer=self.load_balancer,
                prompt_template=prompts[5],
                config=pipeline_config.get('stage5', {})
            )
        }

        # Create pipeline manager
        self.pipeline_manager = PipelineManager(
            config=pipeline_config,
            processors=processors
        )

        logger.info("Pipeline initialized")

    def create_tasks_from_entities(self, entities: List[str]) -> List[PipelineTask]:
        """
        Create pipeline tasks from entity list.

        Args:
            entities: List of entity names to start from

        Returns:
            List of pipeline tasks
        """
        tasks = []

        for i, entity in enumerate(entities):
            task = PipelineTask(
                task_id=f"task_{i}",
                data={'start_entity': entity}
            )
            tasks.append(task)

        logger.info(f"Created {len(tasks)} pipeline tasks")
        return tasks

    async def run_pipeline(self, entities: List[str]):
        """
        Run the full pipeline.

        Args:
            entities: List of starting entities
        """
        logger.info(f"Starting pipeline with {len(entities)} entities...")

        # Create tasks
        tasks = self.create_tasks_from_entities(entities)

        # Run pipeline
        await self.pipeline_manager.run(tasks)

        # Get results
        results = await self.pipeline_manager.get_results()

        logger.info(f"Pipeline completed. Generated {len(results)} results.")

        return results

    def save_results(self, results: List[PipelineTask], output_path: str):
        """
        Save pipeline results to file.

        Args:
            results: List of completed pipeline tasks
            output_path: Output file path
        """
        logger.info(f"Saving results to: {output_path}")

        # Extract QA pairs from results
        qa_pairs = []

        for task in results:
            stage5_result = task.get_result(5)

            if stage5_result and stage5_result.get('success'):
                pairs = stage5_result.get('qa_pairs', [])
                qa_pairs.extend(pairs)

        # Save to file
        DataLoader.save_json(qa_pairs, output_path)

        logger.info(f"Saved {len(qa_pairs)} QA pairs to {output_path}")


async def main_async(args):
    """
    Async main function.

    Args:
        args: Command-line arguments
    """
    # Load environment variables
    if Path('.env').exists():
        load_env_file('.env')

    # Initialize GraphQA
    app = GraphQA(config_dir=args.config_dir)

    try:
        # Load configuration
        app.load_configuration()

        # Initialize components
        app.initialize_knowledge_graph(args.data_path)
        app.initialize_search_client()
        app.initialize_validator()
        app.initialize_llm_client()
        app.initialize_pipeline()

        # Prepare entities
        if args.entities:
            entities = [e.strip() for e in args.entities.split(',')]
        elif args.entities_file:
            with open(args.entities_file, 'r', encoding='utf-8') as f:
                entities = [line.strip() for line in f if line.strip()]
        else:
            logger.error("Must provide either --entities or --entities-file")
            sys.exit(1)

        logger.info(f"Processing {len(entities)} entities")

        # Run pipeline
        results = await app.run_pipeline(entities)

        # Save results
        app.save_results(results, args.output)

        logger.info("GraphQA execution completed successfully!")

    except Exception as e:
        logger.error(f"GraphQA execution failed: {e}", exc_info=True)
        sys.exit(1)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='GraphQA: Multi-Hop QA Generation from Knowledge Graphs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with comma-separated entities
  python -m graphqa.main --data data.json --entities "Albert Einstein,Isaac Newton" --output results.json

  # Run with entities from file
  python -m graphqa.main --data data.json --entities-file entities.txt --output results.json

  # Specify custom config directory
  python -m graphqa.main --data data.json --entities "Entity1" --config-dir ./my_config --output results.json
        """
    )

    parser.add_argument(
        '--data-path',
        '-d',
        required=True,
        help='Path to knowledge graph data file (JSON or JSONL)'
    )

    parser.add_argument(
        '--entities',
        '-e',
        help='Comma-separated list of starting entities'
    )

    parser.add_argument(
        '--entities-file',
        '-ef',
        help='File containing list of entities (one per line)'
    )

    parser.add_argument(
        '--output',
        '-o',
        default='output_qa_pairs.json',
        help='Output file path (default: output_qa_pairs.json)'
    )

    parser.add_argument(
        '--config-dir',
        '-c',
        help='Configuration directory (default: ./config)'
    )

    parser.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Enable verbose logging'
    )

    args = parser.parse_args()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Print banner
    print("\n" + "="*60)
    print("GraphQA: Multi-Hop QA Generation from Knowledge Graphs")
    print("="*60 + "\n")

    # Run async main
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        sys.exit(0)


if __name__ == '__main__':
    main()
