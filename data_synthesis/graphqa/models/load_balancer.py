"""
LLM Load Balancer Module

This module provides intelligent load balancing across multiple LLM endpoints with:
- QPS (Queries Per Second) limiting
- Daily quota management
- Automatic endpoint rotation
- Failure handling and retry logic
"""

import asyncio
import time
import logging
from typing import Dict, List, Any, Optional
from collections import defaultdict
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class EndpointManager:
    """
    Manages a single LLM endpoint with rate limiting.
    """

    def __init__(
        self,
        endpoint_id: str,
        url: str,
        api_key: str,
        qps_limit: float = 1.0,
        daily_limit: int = 100000
    ):
        """
        Initialize endpoint manager.

        Args:
            endpoint_id: Unique identifier for this endpoint
            url: API endpoint URL
            api_key: API key for authentication
            qps_limit: Queries per second limit
            daily_limit: Maximum queries per day
        """
        self.endpoint_id = endpoint_id
        self.url = url
        self.api_key = api_key
        self.qps_limit = qps_limit
        self.daily_limit = daily_limit

        # Rate limiting state
        self.last_request_time = 0.0
        self.request_count_today = 0
        self.last_reset_date = datetime.now().date()

        # Statistics
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0

        # Semaphore for QPS control
        self.min_interval = 1.0 / qps_limit if qps_limit > 0 else 0.0
        self.semaphore = asyncio.Semaphore(1)

        logger.info(
            f"Endpoint {endpoint_id} initialized: "
            f"QPS={qps_limit}, Daily={daily_limit}"
        )

    async def acquire(self) -> bool:
        """
        Acquire permission to make a request.

        Returns:
            True if acquired, False if limit exceeded
        """
        # Reset daily counter if date changed
        today = datetime.now().date()
        if today > self.last_reset_date:
            self.request_count_today = 0
            self.last_reset_date = today
            logger.info(f"Endpoint {self.endpoint_id}: Daily counter reset")

        # Check daily limit
        if self.request_count_today >= self.daily_limit:
            logger.warning(
                f"Endpoint {self.endpoint_id}: Daily limit reached "
                f"({self.request_count_today}/{self.daily_limit})"
            )
            return False

        # Acquire semaphore
        await self.semaphore.acquire()

        # QPS throttling
        current_time = time.time()
        time_since_last = current_time - self.last_request_time

        if time_since_last < self.min_interval:
            sleep_time = self.min_interval - time_since_last
            await asyncio.sleep(sleep_time)

        self.last_request_time = time.time()
        self.request_count_today += 1
        self.total_requests += 1

        return True

    def release(self):
        """Release the semaphore after request completes."""
        self.semaphore.release()

    def record_success(self):
        """Record a successful request."""
        self.successful_requests += 1

    def record_failure(self):
        """Record a failed request."""
        self.failed_requests += 1

    def is_available(self) -> bool:
        """Check if endpoint is available (not rate limited)."""
        # Reset daily counter if needed
        today = datetime.now().date()
        if today > self.last_reset_date:
            return True

        return self.request_count_today < self.daily_limit

    def get_statistics(self) -> Dict[str, Any]:
        """Get endpoint statistics."""
        success_rate = (
            self.successful_requests / self.total_requests
            if self.total_requests > 0
            else 0.0
        )

        return {
            'endpoint_id': self.endpoint_id,
            'total_requests': self.total_requests,
            'successful_requests': self.successful_requests,
            'failed_requests': self.failed_requests,
            'success_rate': success_rate,
            'today_usage': self.request_count_today,
            'daily_limit': self.daily_limit,
            'available': self.is_available()
        }


class LLMLoadBalancer:
    """
    Load balancer for distributing LLM requests across multiple endpoints.

    Features:
    - Round-robin endpoint selection
    - Automatic failover to backup endpoints
    - QPS and daily quota management
    - Request retry with backoff
    """

    def __init__(self, endpoints_config: Dict[str, List[Dict[str, Any]]]):
        """
        Initialize load balancer.

        Args:
            endpoints_config: Configuration dict with format:
                {
                    'gpt_4o': [
                        {
                            'url': 'https://api.openai.com/v1/chat/completions',
                            'api_key': 'key1',
                            'qps_limit': 3.0,
                            'daily_limit': 100000
                        },
                        {
                            'url': 'https://backup-endpoint.com/v1/chat/completions',
                            'api_key': 'key2',
                            'qps_limit': 5.0,
                            'daily_limit': 200000
                        }
                    ],
                    'gemini': [...]
                }
        """
        self.endpoints = defaultdict(list)
        self.current_index = defaultdict(int)

        # Initialize endpoint managers
        for model_name, endpoint_list in endpoints_config.items():
            for i, ep_config in enumerate(endpoint_list):
                endpoint_id = f"{model_name}_ep{i}"
                manager = EndpointManager(
                    endpoint_id=endpoint_id,
                    url=ep_config['url'],
                    api_key=ep_config['api_key'],
                    qps_limit=ep_config.get('qps_limit', 1.0),
                    daily_limit=ep_config.get('daily_limit', 100000)
                )
                self.endpoints[model_name].append(manager)

        logger.info(
            f"LLMLoadBalancer initialized with {len(self.endpoints)} model types, "
            f"{sum(len(eps) for eps in self.endpoints.values())} total endpoints"
        )

    def _get_next_endpoint(self, model_name: str) -> Optional[EndpointManager]:
        """
        Get next available endpoint for model using round-robin.

        Args:
            model_name: Model identifier

        Returns:
            EndpointManager instance or None if no endpoints available
        """
        if model_name not in self.endpoints:
            logger.error(f"No endpoints configured for model: {model_name}")
            return None

        endpoint_list = self.endpoints[model_name]
        if not endpoint_list:
            return None

        # Try all endpoints in round-robin order
        start_index = self.current_index[model_name]

        for i in range(len(endpoint_list)):
            index = (start_index + i) % len(endpoint_list)
            endpoint = endpoint_list[index]

            if endpoint.is_available():
                # Update index for next request
                self.current_index[model_name] = (index + 1) % len(endpoint_list)
                return endpoint

        # No available endpoints
        logger.warning(f"All endpoints for {model_name} are rate limited")
        return None

    async def call_with_load_balancing(
        self,
        llm_client,
        prompt: str,
        model_name: str,
        temperature: float = 0.3,
        max_tokens: int = 16384,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Make LLM request with load balancing and retry logic.

        Args:
            llm_client: LLM client instance with call_llm() method
            prompt: Input prompt
            model_name: Model identifier
            temperature: Sampling temperature
            max_tokens: Max tokens to generate
            max_retries: Maximum retry attempts
            retry_delay: Initial delay between retries (exponential backoff)
            **kwargs: Additional parameters for LLM call

        Returns:
            Result dict from LLM call
        """
        for attempt in range(max_retries):
            # Get next available endpoint
            endpoint = self._get_next_endpoint(model_name)

            if endpoint is None:
                if attempt < max_retries - 1:
                    # Wait and retry
                    wait_time = retry_delay * (2 ** attempt)
                    logger.warning(
                        f"No available endpoints for {model_name}, "
                        f"waiting {wait_time}s before retry {attempt + 1}/{max_retries}"
                    )
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    # Final attempt failed
                    return {
                        'success': False,
                        'content': None,
                        'error': f'No available endpoints for model {model_name}'
                    }

            # Acquire rate limit permission
            acquired = await endpoint.acquire()

            if not acquired:
                endpoint.release()
                continue

            try:
                # Make LLM request
                # NOTE: In production, you would pass endpoint-specific credentials here
                # For now, this assumes llm_client handles credentials internally
                result = await llm_client.call_llm(
                    prompt=prompt,
                    model_name=model_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs
                )

                # Release endpoint
                endpoint.release()

                # Record result
                if result.get('success'):
                    endpoint.record_success()
                    logger.debug(
                        f"Request succeeded via endpoint {endpoint.endpoint_id}"
                    )
                    return result
                else:
                    endpoint.record_failure()
                    logger.warning(
                        f"Request failed via endpoint {endpoint.endpoint_id}: "
                        f"{result.get('error')}"
                    )

                    # Retry on failure
                    if attempt < max_retries - 1:
                        wait_time = retry_delay * (2 ** attempt)
                        await asyncio.sleep(wait_time)
                        continue
                    else:
                        return result

            except Exception as e:
                # Release endpoint on exception
                endpoint.release()
                endpoint.record_failure()

                logger.error(
                    f"Exception in LLM call via endpoint {endpoint.endpoint_id}: {e}"
                )

                if attempt < max_retries - 1:
                    wait_time = retry_delay * (2 ** attempt)
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    return {
                        'success': False,
                        'content': None,
                        'error': str(e)
                    }

        # Should not reach here
        return {
            'success': False,
            'content': None,
            'error': 'Max retries exceeded'
        }

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get load balancer statistics.

        Returns:
            Statistics dict with per-model and per-endpoint metrics
        """
        stats = {
            'models': {},
            'endpoints': []
        }

        for model_name, endpoint_list in self.endpoints.items():
            model_stats = {
                'total_endpoints': len(endpoint_list),
                'available_endpoints': sum(1 for ep in endpoint_list if ep.is_available()),
                'total_requests': sum(ep.total_requests for ep in endpoint_list),
                'successful_requests': sum(ep.successful_requests for ep in endpoint_list),
                'failed_requests': sum(ep.failed_requests for ep in endpoint_list),
            }

            if model_stats['total_requests'] > 0:
                model_stats['success_rate'] = (
                    model_stats['successful_requests'] / model_stats['total_requests']
                )
            else:
                model_stats['success_rate'] = 0.0

            stats['models'][model_name] = model_stats

            # Collect per-endpoint stats
            for ep in endpoint_list:
                stats['endpoints'].append(ep.get_statistics())

        return stats

    def print_statistics(self):
        """Print formatted statistics."""
        stats = self.get_statistics()

        print("\n" + "="*60)
        print("LLM Load Balancer Statistics")
        print("="*60)

        for model_name, model_stats in stats['models'].items():
            print(f"\nModel: {model_name}")
            print(f"  Total Endpoints: {model_stats['total_endpoints']}")
            print(f"  Available: {model_stats['available_endpoints']}")
            print(f"  Total Requests: {model_stats['total_requests']}")
            print(f"  Success Rate: {model_stats['success_rate']:.2%}")

        print("\nPer-Endpoint Statistics:")
        print("-"*60)
        for ep_stats in stats['endpoints']:
            print(f"\n{ep_stats['endpoint_id']}:")
            print(f"  Total: {ep_stats['total_requests']}")
            print(f"  Success: {ep_stats['successful_requests']}")
            print(f"  Failed: {ep_stats['failed_requests']}")
            print(f"  Today: {ep_stats['today_usage']}/{ep_stats['daily_limit']}")
            print(f"  Available: {ep_stats['available']}")

        print("\n" + "="*60)
