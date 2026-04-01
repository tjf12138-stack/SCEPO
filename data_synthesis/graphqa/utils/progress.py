"""
Progress Tracking Module

This module provides progress tracking and visualization using Rich library.
"""

import logging
from typing import Dict, Any, Optional
from collections import defaultdict
import asyncio

try:
    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeRemainingColumn
    from rich.table import Table
    from rich.live import Live
    from rich.layout import Layout
    from rich.panel import Panel
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    logging.warning("Rich library not available. Install with: pip install rich")

logger = logging.getLogger(__name__)


class ProgressTracker:
    """
    Progress tracker for pipeline stages.

    Provides real-time progress visualization and statistics tracking.
    """

    def __init__(self, use_rich: bool = True):
        """
        Initialize progress tracker.

        Args:
            use_rich: Use Rich library for formatted output (default: True)
        """
        self.use_rich = use_rich and RICH_AVAILABLE

        if self.use_rich:
            self.console = Console()
        else:
            self.console = None

        # Statistics tracking
        self.stage_stats = defaultdict(lambda: {
            'total': 0,
            'completed': 0,
            'failed': 0,
            'in_progress': 0
        })

        self.start_time = None
        self.end_time = None

        logger.info(f"ProgressTracker initialized (rich={self.use_rich})")

    def update_stage(self, stage: str, status: str, increment: int = 1):
        """
        Update stage statistics.

        Args:
            stage: Stage name (e.g., 'stage1', 'stage2')
            status: Status type ('total', 'completed', 'failed', 'in_progress')
            increment: Amount to increment (default: 1)
        """
        self.stage_stats[stage][status] += increment

    def get_stage_stats(self, stage: str) -> Dict[str, int]:
        """
        Get statistics for a specific stage.

        Args:
            stage: Stage name

        Returns:
            Statistics dict
        """
        return dict(self.stage_stats[stage])

    def get_overall_stats(self) -> Dict[str, Any]:
        """
        Get overall statistics across all stages.

        Returns:
            Overall statistics dict
        """
        total_completed = sum(stats['completed'] for stats in self.stage_stats.values())
        total_failed = sum(stats['failed'] for stats in self.stage_stats.values())
        total_processed = total_completed + total_failed

        return {
            'total_processed': total_processed,
            'total_completed': total_completed,
            'total_failed': total_failed,
            'success_rate': total_completed / total_processed if total_processed > 0 else 0.0,
            'stages': dict(self.stage_stats)
        }

    def print_progress(self):
        """Print current progress to console."""
        if self.use_rich:
            self._print_rich_progress()
        else:
            self._print_simple_progress()

    def _print_rich_progress(self):
        """Print formatted progress using Rich."""
        table = Table(title="Pipeline Progress")

        table.add_column("Stage", style="cyan", no_wrap=True)
        table.add_column("Total", style="magenta")
        table.add_column("Completed", style="green")
        table.add_column("Failed", style="red")
        table.add_column("In Progress", style="yellow")
        table.add_column("Success Rate", style="blue")

        for stage, stats in sorted(self.stage_stats.items()):
            total = stats['total']
            completed = stats['completed']
            failed = stats['failed']
            in_progress = stats['in_progress']

            processed = completed + failed
            success_rate = completed / processed if processed > 0 else 0.0

            table.add_row(
                stage,
                str(total),
                str(completed),
                str(failed),
                str(in_progress),
                f"{success_rate:.1%}"
            )

        self.console.print(table)

    def _print_simple_progress(self):
        """Print simple text progress."""
        print("\n" + "="*60)
        print("Pipeline Progress")
        print("="*60)

        for stage, stats in sorted(self.stage_stats.items()):
            processed = stats['completed'] + stats['failed']
            success_rate = stats['completed'] / processed if processed > 0 else 0.0

            print(f"\n{stage}:")
            print(f"  Total: {stats['total']}")
            print(f"  Completed: {stats['completed']}")
            print(f"  Failed: {stats['failed']}")
            print(f"  In Progress: {stats['in_progress']}")
            print(f"  Success Rate: {success_rate:.1%}")

        print("\n" + "="*60)

    def print_summary(self):
        """Print final summary."""
        overall = self.get_overall_stats()

        if self.use_rich:
            self._print_rich_summary(overall)
        else:
            self._print_simple_summary(overall)

    def _print_rich_summary(self, overall: Dict[str, Any]):
        """Print formatted summary using Rich."""
        self.console.print("\n[bold]Pipeline Execution Summary[/bold]\n")

        summary_table = Table(show_header=False, box=None)
        summary_table.add_column("Metric", style="cyan")
        summary_table.add_column("Value", style="green")

        summary_table.add_row("Total Processed", str(overall['total_processed']))
        summary_table.add_row("Completed", str(overall['total_completed']))
        summary_table.add_row("Failed", str(overall['total_failed']))
        summary_table.add_row("Success Rate", f"{overall['success_rate']:.1%}")

        self.console.print(summary_table)

        # Stage breakdown
        self.console.print("\n[bold]Stage Breakdown[/bold]\n")
        self._print_rich_progress()

    def _print_simple_summary(self, overall: Dict[str, Any]):
        """Print simple text summary."""
        print("\n" + "="*60)
        print("Pipeline Execution Summary")
        print("="*60)
        print(f"Total Processed: {overall['total_processed']}")
        print(f"Completed: {overall['total_completed']}")
        print(f"Failed: {overall['total_failed']}")
        print(f"Success Rate: {overall['success_rate']:.1%}")
        print("\nStage Breakdown:")
        self._print_simple_progress()


class AsyncProgressTracker:
    """
    Async progress tracker with live updates.

    Provides real-time dashboard that updates automatically.
    """

    def __init__(self, refresh_rate: float = 0.5):
        """
        Initialize async progress tracker.

        Args:
            refresh_rate: Dashboard refresh rate in seconds (default: 0.5)
        """
        if not RICH_AVAILABLE:
            raise ImportError("Rich library required for AsyncProgressTracker")

        self.console = Console()
        self.refresh_rate = refresh_rate

        # Statistics
        self.stage_stats = defaultdict(lambda: {
            'total': 0,
            'completed': 0,
            'failed': 0,
            'in_progress': 0,
            'rate': 0.0  # Items per second
        })

        self.last_update_time = {}
        self.last_completed_count = {}

        self.running = False

        logger.info("AsyncProgressTracker initialized")

    def update_stage(self, stage: str, status: str, increment: int = 1):
        """
        Update stage statistics.

        Args:
            stage: Stage name
            status: Status type
            increment: Amount to increment
        """
        import time

        self.stage_stats[stage][status] += increment

        # Calculate processing rate
        if status == 'completed':
            current_time = time.time()

            if stage not in self.last_update_time:
                self.last_update_time[stage] = current_time
                self.last_completed_count[stage] = self.stage_stats[stage]['completed']
            else:
                time_diff = current_time - self.last_update_time[stage]

                if time_diff >= 1.0:  # Update rate every second
                    completed_diff = self.stage_stats[stage]['completed'] - self.last_completed_count[stage]
                    rate = completed_diff / time_diff

                    self.stage_stats[stage]['rate'] = rate

                    self.last_update_time[stage] = current_time
                    self.last_completed_count[stage] = self.stage_stats[stage]['completed']

    def _create_dashboard(self) -> Layout:
        """
        Create dashboard layout.

        Returns:
            Rich Layout with progress information
        """
        layout = Layout()

        # Create progress table
        table = Table(title="Pipeline Progress (Live)", expand=True)

        table.add_column("Stage", style="cyan", no_wrap=True)
        table.add_column("Total", style="magenta", justify="right")
        table.add_column("Completed", style="green", justify="right")
        table.add_column("Failed", style="red", justify="right")
        table.add_column("In Progress", style="yellow", justify="right")
        table.add_column("Rate (items/s)", style="blue", justify="right")
        table.add_column("Progress", style="white")

        for stage, stats in sorted(self.stage_stats.items()):
            total = stats['total']
            completed = stats['completed']
            failed = stats['failed']
            in_progress = stats['in_progress']
            rate = stats['rate']

            processed = completed + failed
            progress_pct = processed / total if total > 0 else 0.0

            # Progress bar
            bar_length = 20
            filled = int(bar_length * progress_pct)
            bar = "█" * filled + "░" * (bar_length - filled)

            table.add_row(
                stage,
                str(total),
                str(completed),
                str(failed),
                str(in_progress),
                f"{rate:.2f}",
                f"{bar} {progress_pct:.1%}"
            )

        layout.update(Panel(table, border_style="blue"))
        return layout

    async def run_dashboard(self):
        """Run live dashboard (call this in async context)."""
        self.running = True

        with Live(self._create_dashboard(), console=self.console, refresh_per_second=1/self.refresh_rate) as live:
            while self.running:
                live.update(self._create_dashboard())
                await asyncio.sleep(self.refresh_rate)

    def stop_dashboard(self):
        """Stop live dashboard."""
        self.running = False

    def get_overall_stats(self) -> Dict[str, Any]:
        """Get overall statistics."""
        total_completed = sum(stats['completed'] for stats in self.stage_stats.values())
        total_failed = sum(stats['failed'] for stats in self.stage_stats.values())
        total_processed = total_completed + total_failed

        return {
            'total_processed': total_processed,
            'total_completed': total_completed,
            'total_failed': total_failed,
            'success_rate': total_completed / total_processed if total_processed > 0 else 0.0,
            'stages': dict(self.stage_stats)
        }
