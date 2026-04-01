"""
Pipeline Module

This module implements the 5-stage async processing pipeline:
- Stage 1: Graph sampling & path validation
- Stage 2: QA generation (GPT-4o)
- Stage 3: Text blurring (Gemini)
- Stage 4: Direct answer filtering (GPT-4o)
- Stage 5: Quality evaluation (Gemini)
"""

import asyncio
import logging
from typing import Dict, Any, List, Optional
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)


class PipelineTask:
    """
    Represents a single task flowing through the pipeline.
    """

    def __init__(self, task_id: str, data: Dict[str, Any]):
        """
        Initialize pipeline task.

        Args:
            task_id: Unique task identifier
            data: Task data dict
        """
        self.task_id = task_id
        self.data = data
        self.stage_results = {}
        self.current_stage = 0
        self.status = 'pending'  # pending, processing, completed, failed

    def update_result(self, stage: int, result: Dict[str, Any]):
        """Update result for a stage."""
        self.stage_results[stage] = result

    def get_result(self, stage: int) -> Optional[Dict[str, Any]]:
        """Get result for a stage."""
        return self.stage_results.get(stage)


class PipelineQueue:
    """
    Async queue with dynamic refilling support.
    """

    def __init__(self, maxsize: int = 0):
        """
        Initialize pipeline queue.

        Args:
            maxsize: Maximum queue size (0 = unlimited)
        """
        self.queue = asyncio.Queue(maxsize=maxsize)
        self.completed_count = 0
        self.failed_count = 0

    async def put(self, item: Any):
        """Put item into queue."""
        await self.queue.put(item)

    async def get(self) -> Any:
        """Get item from queue."""
        return await self.queue.get()

    def task_done(self):
        """Mark task as done."""
        self.queue.task_done()

    def qsize(self) -> int:
        """Get current queue size."""
        return self.queue.qsize()

    def empty(self) -> bool:
        """Check if queue is empty."""
        return self.queue.empty()

    def record_completed(self):
        """Record completed task."""
        self.completed_count += 1

    def record_failed(self):
        """Record failed task."""
        self.failed_count += 1


class Stage1Processor:
    """Stage 1: Graph sampling and path validation."""

    def __init__(self, knowledge_graph, validator, config: Dict[str, Any]):
        """
        Initialize Stage 1 processor.

        Args:
            knowledge_graph: KnowledgeGraph instance
            validator: ReasoningPathValidator instance
            config: Configuration dict
        """
        self.kg = knowledge_graph
        self.validator = validator
        self.config = config

        # Sampling parameters
        self.num_paths = config.get('num_paths', 5)
        self.path_length = config.get('path_length', 3)
        self.max_attempts = config.get('max_attempts', 1000)

        logger.info("Stage1Processor initialized")

    async def process(self, task: PipelineTask) -> Dict[str, Any]:
        """
        Process Stage 1: Sample and validate paths.

        Args:
            task: Pipeline task

        Returns:
            Result dict with sampled paths
        """
        start_entity = task.data.get('start_entity')

        if not start_entity:
            return {
                'success': False,
                'error': 'Missing start_entity',
                'paths': []
            }

        # Sample paths
        paths = self.kg.sample_subgraph_paths(
            start_entity=start_entity,
            num_paths=self.num_paths,
            path_length=self.path_length,
            max_attempts=self.max_attempts
        )

        if not paths:
            return {
                'success': False,
                'error': f'No valid paths found for {start_entity}',
                'paths': []
            }

        # Validate paths
        validation_results = await self.validator.validate_paths_batch(paths)

        # Filter successful paths
        valid_paths = []
        for path, validation in zip(paths, validation_results):
            if validation['success']:
                valid_paths.append({
                    'path': path,
                    'validation': validation
                })

        if not valid_paths:
            return {
                'success': False,
                'error': 'No paths passed validation',
                'paths': []
            }

        return {
            'success': True,
            'start_entity': start_entity,
            'paths': valid_paths,
            'total_sampled': len(paths),
            'total_valid': len(valid_paths)
        }


class Stage2Processor:
    """Stage 2: QA generation using LLM."""

    def __init__(self, llm_client, load_balancer, prompt_template: str, config: Dict[str, Any]):
        """
        Initialize Stage 2 processor.

        Args:
            llm_client: LLM client instance
            load_balancer: LLM load balancer instance
            prompt_template: QA generation prompt template
            config: Configuration dict
        """
        self.llm_client = llm_client
        self.load_balancer = load_balancer
        self.prompt_template = prompt_template
        self.config = config

        # Model configuration
        self.model_name = config.get('model_name', 'gpt_4o')
        self.temperature = config.get('temperature', 0.3)
        self.max_tokens = config.get('max_tokens', 16384)

        logger.info(f"Stage2Processor initialized (model={self.model_name})")

    async def process(self, task: PipelineTask) -> Dict[str, Any]:
        """
        Process Stage 2: Generate QA pairs from paths.

        Args:
            task: Pipeline task

        Returns:
            Result dict with generated QA pairs
        """
        stage1_result = task.get_result(1)

        if not stage1_result or not stage1_result.get('success'):
            return {
                'success': False,
                'error': 'Stage 1 failed or missing',
                'qa_pairs': []
            }

        paths = stage1_result.get('paths', [])
        qa_pairs = []

        for path_data in paths:
            path = path_data['path']

            # Format prompt with path information
            prompt = self._format_prompt(path)

            # Call LLM with load balancing
            result = await self.load_balancer.call_with_load_balancing(
                llm_client=self.llm_client,
                prompt=prompt,
                model_name=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )

            if result['success']:
                # Parse QA pair from response
                qa_pair = self._parse_qa_response(result['content'], path)

                if qa_pair:
                    qa_pairs.append({
                        'question': qa_pair['question'],
                        'answer': qa_pair['answer'],
                        'path': path,
                        'validation': path_data['validation']
                    })

        if not qa_pairs:
            return {
                'success': False,
                'error': 'Failed to generate QA pairs',
                'qa_pairs': []
            }

        return {
            'success': True,
            'qa_pairs': qa_pairs
        }

    def _format_prompt(self, path: Dict[str, Any]) -> str:
        """Format prompt with path information."""
        nodes = path['nodes']
        edges = path['edges']

        # Build subgraph description
        subgraph_desc = "Subgraph:\n"
        subgraph_desc += f"Nodes: {', '.join(nodes)}\n\n"
        subgraph_desc += "Edges:\n"

        for edge in edges:
            subgraph_desc += f"- {edge['from']} --[{edge['relation']}]--> {edge['to']}\n"

        # Replace placeholder in template
        prompt = self.prompt_template.replace('{subgraph}', subgraph_desc)
        prompt = prompt.replace('{answer}', nodes[0])  # Start entity is the answer

        return prompt

    def _parse_qa_response(self, response: str, path: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Parse QA pair from LLM response."""
        # Simple parsing - you may need more sophisticated parsing
        lines = [line.strip() for line in response.strip().split('\n') if line.strip()]

        question = None
        answer = None

        for line in lines:
            if line.startswith('Question:') or line.startswith('Q:'):
                question = line.split(':', 1)[1].strip()
            elif line.startswith('Answer:') or line.startswith('A:'):
                answer = line.split(':', 1)[1].strip()

        if question and answer:
            return {
                'question': question,
                'answer': answer
            }

        # Fallback: treat first line as question, second as answer
        if len(lines) >= 2:
            return {
                'question': lines[0],
                'answer': lines[1]
            }

        return None


class Stage3Processor:
    """Stage 3: Text blurring (question rewriting)."""

    def __init__(self, llm_client, load_balancer, prompt_template: str, config: Dict[str, Any]):
        """Initialize Stage 3 processor."""
        self.llm_client = llm_client
        self.load_balancer = load_balancer
        self.prompt_template = prompt_template
        self.config = config

        self.model_name = config.get('model_name', 'gemini')
        self.temperature = config.get('temperature', 0.3)

        logger.info(f"Stage3Processor initialized (model={self.model_name})")

    async def process(self, task: PipelineTask) -> Dict[str, Any]:
        """
        Process Stage 3: Rewrite questions to be more natural.

        Args:
            task: Pipeline task

        Returns:
            Result dict with blurred questions
        """
        stage2_result = task.get_result(2)

        if not stage2_result or not stage2_result.get('success'):
            return {
                'success': False,
                'error': 'Stage 2 failed or missing',
                'qa_pairs': []
            }

        qa_pairs = stage2_result.get('qa_pairs', [])
        blurred_pairs = []

        for qa_pair in qa_pairs:
            original_question = qa_pair['question']

            # Format prompt
            prompt = self.prompt_template.replace('{question}', original_question)

            # Call LLM
            result = await self.load_balancer.call_with_load_balancing(
                llm_client=self.llm_client,
                prompt=prompt,
                model_name=self.model_name,
                temperature=self.temperature
            )

            if result['success']:
                blurred_question = result['content'].strip()

                blurred_pairs.append({
                    **qa_pair,
                    'original_question': original_question,
                    'blurred_question': blurred_question
                })

        return {
            'success': len(blurred_pairs) > 0,
            'qa_pairs': blurred_pairs
        }


class Stage4Processor:
    """Stage 4: Direct answer filtering."""

    def __init__(self, llm_client, load_balancer, config: Dict[str, Any]):
        """Initialize Stage 4 processor."""
        self.llm_client = llm_client
        self.load_balancer = load_balancer
        self.config = config

        self.model_name = config.get('model_name', 'gpt_4o')

        logger.info(f"Stage4Processor initialized (model={self.model_name})")

    async def process(self, task: PipelineTask) -> Dict[str, Any]:
        """
        Process Stage 4: Filter out questions that are too easy.

        LLM attempts to answer without tools. If successful, question is rejected.

        Args:
            task: Pipeline task

        Returns:
            Result dict with filtered QA pairs
        """
        stage3_result = task.get_result(3)

        if not stage3_result or not stage3_result.get('success'):
            return {
                'success': False,
                'error': 'Stage 3 failed or missing',
                'qa_pairs': []
            }

        qa_pairs = stage3_result.get('qa_pairs', [])
        filtered_pairs = []

        for qa_pair in qa_pairs:
            question = qa_pair.get('blurred_question', qa_pair.get('question'))
            expected_answer = qa_pair['answer']

            # Simple prompt: just ask the question
            prompt = f"Question: {question}\nAnswer:"

            # Call LLM
            result = await self.load_balancer.call_with_load_balancing(
                llm_client=self.llm_client,
                prompt=prompt,
                model_name=self.model_name,
                temperature=0.0  # Deterministic
            )

            if result['success']:
                llm_answer = result['content'].strip()

                # Check if LLM got the answer (simple substring match)
                # You may need more sophisticated matching
                if expected_answer.lower() not in llm_answer.lower():
                    # LLM couldn't answer directly - question is hard enough
                    filtered_pairs.append({
                        **qa_pair,
                        'direct_answer_test': {
                            'passed': True,
                            'llm_answer': llm_answer
                        }
                    })
                else:
                    logger.debug(f"Question too easy (directly answerable): {question}")
            else:
                # If LLM call failed, keep the question (assume it's hard)
                filtered_pairs.append(qa_pair)

        return {
            'success': True,
            'qa_pairs': filtered_pairs,
            'filtered_count': len(qa_pairs) - len(filtered_pairs)
        }


class Stage5Processor:
    """Stage 5: Quality evaluation."""

    def __init__(self, llm_client, load_balancer, prompt_template: str, config: Dict[str, Any]):
        """Initialize Stage 5 processor."""
        self.llm_client = llm_client
        self.load_balancer = load_balancer
        self.prompt_template = prompt_template
        self.config = config

        self.model_name = config.get('model_name', 'gemini')

        logger.info(f"Stage5Processor initialized (model={self.model_name})")

    async def process(self, task: PipelineTask) -> Dict[str, Any]:
        """
        Process Stage 5: Evaluate QA pair quality.

        Args:
            task: Pipeline task

        Returns:
            Result dict with quality scores
        """
        stage4_result = task.get_result(4)

        if not stage4_result or not stage4_result.get('success'):
            return {
                'success': False,
                'error': 'Stage 4 failed or missing',
                'qa_pairs': []
            }

        qa_pairs = stage4_result.get('qa_pairs', [])
        evaluated_pairs = []

        for qa_pair in qa_pairs:
            question = qa_pair.get('blurred_question', qa_pair.get('question'))
            answer = qa_pair['answer']

            # Format evaluation prompt
            prompt = self.prompt_template.replace('{question}', question)
            prompt = prompt.replace('{answer}', answer)

            # Call LLM
            result = await self.load_balancer.call_with_load_balancing(
                llm_client=self.llm_client,
                prompt=prompt,
                model_name=self.model_name,
                temperature=0.0
            )

            if result['success']:
                # Parse quality score
                quality_score = self._parse_quality_score(result['content'])

                evaluated_pairs.append({
                    **qa_pair,
                    'quality_evaluation': {
                        'score': quality_score,
                        'feedback': result['content']
                    }
                })

        return {
            'success': True,
            'qa_pairs': evaluated_pairs
        }

    def _parse_quality_score(self, response: str) -> float:
        """Parse quality score from evaluation response."""
        # Simple parsing - look for score in response
        import re

        # Look for patterns like "Score: 8/10" or "Quality: 4.5"
        patterns = [
            r'Score:\s*(\d+(?:\.\d+)?)',
            r'Quality:\s*(\d+(?:\.\d+)?)',
            r'Rating:\s*(\d+(?:\.\d+)?)',
            r'(\d+(?:\.\d+)?)\s*/\s*10',
        ]

        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                score = float(match.group(1))
                # Normalize to 0-1
                if score > 1:
                    score = score / 10.0
                return min(max(score, 0.0), 1.0)

        # Default score if parsing fails
        return 0.5


class PipelineManager:
    """
    Main pipeline manager that coordinates all stages.
    """

    def __init__(self, config: Dict[str, Any], processors: Dict[int, Any]):
        """
        Initialize pipeline manager.

        Args:
            config: Pipeline configuration
            processors: Dict mapping stage number to processor instance
        """
        self.config = config
        self.processors = processors

        # Worker counts per stage
        self.worker_counts = config.get('workers', {
            'stage1': 25,
            'stage2': 20,
            'stage3': 25,
            'stage4': 15,
            'stage5': 25
        })

        # Create queues between stages
        self.queues = {
            1: PipelineQueue(maxsize=500),
            2: PipelineQueue(maxsize=500),
            3: PipelineQueue(maxsize=500),
            4: PipelineQueue(maxsize=500),
            5: PipelineQueue(maxsize=500),
            'output': PipelineQueue()
        }

        self.running = False
        self.workers = []

        logger.info("PipelineManager initialized")

    async def stage_worker(self, stage_num: int):
        """
        Worker for processing tasks in a specific stage.

        Args:
            stage_num: Stage number (1-5)
        """
        input_queue = self.queues[stage_num]
        output_queue = self.queues[stage_num + 1] if stage_num < 5 else self.queues['output']
        processor = self.processors[stage_num]

        logger.info(f"Stage {stage_num} worker started")

        while self.running:
            try:
                # Get task from input queue
                task = await asyncio.wait_for(input_queue.get(), timeout=1.0)

                # Process task
                try:
                    result = await processor.process(task)
                    task.update_result(stage_num, result)

                    if result.get('success'):
                        task.current_stage = stage_num + 1

                        # Forward to next stage
                        if stage_num < 5:
                            await output_queue.put(task)
                        else:
                            # Final stage - output
                            await output_queue.put(task)
                            output_queue.record_completed()

                        input_queue.record_completed()
                    else:
                        # Task failed at this stage
                        task.status = 'failed'
                        input_queue.record_failed()
                        logger.warning(
                            f"Task {task.task_id} failed at stage {stage_num}: "
                            f"{result.get('error')}"
                        )

                except Exception as e:
                    logger.error(f"Error processing task in stage {stage_num}: {e}")
                    input_queue.record_failed()

                finally:
                    input_queue.task_done()

            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Worker error in stage {stage_num}: {e}")

        logger.info(f"Stage {stage_num} worker stopped")

    async def run(self, input_tasks: List[PipelineTask]):
        """
        Run pipeline with input tasks.

        Args:
            input_tasks: List of initial pipeline tasks
        """
        self.running = True

        # Start workers for all stages
        for stage_num in range(1, 6):
            worker_count = self.worker_counts.get(f'stage{stage_num}', 10)

            for _ in range(worker_count):
                worker = asyncio.create_task(self.stage_worker(stage_num))
                self.workers.append(worker)

        logger.info(f"Started {len(self.workers)} workers across 5 stages")

        # Feed input tasks to Stage 1
        for task in input_tasks:
            await self.queues[1].put(task)

        logger.info(f"Queued {len(input_tasks)} input tasks")

        # Wait for all queues to be processed
        for stage_num in range(1, 6):
            await self.queues[stage_num].queue.join()

        # Stop workers
        self.running = False

        # Wait for workers to finish
        await asyncio.gather(*self.workers, return_exceptions=True)

        logger.info("Pipeline execution completed")

    async def get_results(self) -> List[PipelineTask]:
        """
        Get completed tasks from output queue.

        Returns:
            List of completed pipeline tasks
        """
        results = []

        while not self.queues['output'].empty():
            task = await self.queues['output'].get()
            results.append(task)

        return results
