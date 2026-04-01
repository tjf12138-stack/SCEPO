"""
Configuration Loader Module

This module handles loading and validating configuration from YAML files
with environment variable substitution.
"""

import os
import yaml
import logging
import re
from typing import Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class ConfigLoader:
    """
    Configuration loader with environment variable substitution.

    Supports ${VAR_NAME} syntax for environment variables in YAML files.
    """

    def __init__(self, config_dir: Optional[str] = None):
        """
        Initialize config loader.

        Args:
            config_dir: Directory containing config files (default: ./config)
        """
        if config_dir is None:
            # Default to config directory relative to project root
            self.config_dir = Path(__file__).parent.parent.parent / 'config'
        else:
            self.config_dir = Path(config_dir)

        logger.info(f"ConfigLoader initialized with directory: {self.config_dir}")

    def load_config(self, config_file: str = 'config.yaml') -> Dict[str, Any]:
        """
        Load main configuration file.

        Args:
            config_file: Config filename (default: config.yaml)

        Returns:
            Configuration dict

        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        config_path = self.config_dir / config_file

        if not config_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {config_path}\n"
                f"Please copy config.yaml.template to config.yaml and configure it."
            )

        logger.info(f"Loading configuration from: {config_path}")

        with open(config_path, 'r', encoding='utf-8') as f:
            config_str = f.read()

        # Substitute environment variables
        config_str = self._substitute_env_vars(config_str)

        # Parse YAML
        config = yaml.safe_load(config_str)

        logger.info("Configuration loaded successfully")
        return config

    def load_llm_endpoints(self, config_file: str = 'llm_endpoints.yaml') -> Dict[str, Any]:
        """
        Load LLM endpoints configuration.

        Args:
            config_file: Endpoints config filename (default: llm_endpoints.yaml)

        Returns:
            Endpoints configuration dict

        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        config_path = self.config_dir / config_file

        if not config_path.exists():
            raise FileNotFoundError(
                f"LLM endpoints configuration not found: {config_path}\n"
                f"Please copy llm_endpoints.yaml.template to llm_endpoints.yaml and configure it."
            )

        logger.info(f"Loading LLM endpoints from: {config_path}")

        with open(config_path, 'r', encoding='utf-8') as f:
            config_str = f.read()

        # Substitute environment variables
        config_str = self._substitute_env_vars(config_str)

        # Parse YAML
        config = yaml.safe_load(config_str)

        logger.info("LLM endpoints loaded successfully")
        return config

    def _substitute_env_vars(self, text: str) -> str:
        """
        Replace ${VAR_NAME} with environment variable values.

        Args:
            text: Text with ${VAR_NAME} placeholders

        Returns:
            Text with variables substituted

        Raises:
            ValueError: If required environment variable is not set
        """
        # Pattern to match ${VAR_NAME}
        pattern = r'\$\{([^}]+)\}'

        def replace_var(match):
            var_name = match.group(1)
            var_value = os.getenv(var_name)

            if var_value is None:
                raise ValueError(
                    f"Environment variable '{var_name}' is not set. "
                    f"Please set it in your .env file or environment."
                )

            return var_value

        return re.sub(pattern, replace_var, text)

    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        Validate configuration structure.

        Args:
            config: Configuration dict to validate

        Returns:
            True if valid

        Raises:
            ValueError: If configuration is invalid
        """
        required_sections = ['knowledge_graph', 'pipeline']

        for section in required_sections:
            if section not in config:
                raise ValueError(
                    f"Missing required configuration section: '{section}'"
                )

        # Validate knowledge_graph section
        kg_config = config.get('knowledge_graph', {})
        if 'sampling' not in kg_config:
            raise ValueError(
                "Missing 'sampling' section in knowledge_graph configuration"
            )

        # Validate pipeline section
        pipeline_config = config.get('pipeline', {})
        if 'workers' not in pipeline_config:
            raise ValueError(
                "Missing 'workers' section in pipeline configuration"
            )

        logger.info("Configuration validation passed")
        return True

    def validate_llm_endpoints(self, endpoints_config: Dict[str, Any]) -> bool:
        """
        Validate LLM endpoints configuration.

        Args:
            endpoints_config: Endpoints configuration dict to validate

        Returns:
            True if valid

        Raises:
            ValueError: If configuration is invalid
        """
        if 'models' not in endpoints_config:
            raise ValueError(
                "Missing 'models' section in LLM endpoints configuration"
            )

        models = endpoints_config['models']

        for model_name, endpoint_list in models.items():
            if not isinstance(endpoint_list, list):
                raise ValueError(
                    f"Model '{model_name}' endpoints must be a list"
                )

            if len(endpoint_list) == 0:
                raise ValueError(
                    f"Model '{model_name}' has no endpoints configured"
                )

            for i, endpoint in enumerate(endpoint_list):
                required_fields = ['url', 'api_key']
                for field in required_fields:
                    if field not in endpoint:
                        raise ValueError(
                            f"Endpoint {i} for model '{model_name}' "
                            f"missing required field: '{field}'"
                        )

        logger.info("LLM endpoints validation passed")
        return True

    def load_and_validate(self) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Load and validate both configuration files.

        Returns:
            Tuple of (main_config, endpoints_config)

        Raises:
            FileNotFoundError: If config files don't exist
            ValueError: If validation fails
        """
        # Load configurations
        main_config = self.load_config()
        endpoints_config = self.load_llm_endpoints()

        # Validate
        self.validate_config(main_config)
        self.validate_llm_endpoints(endpoints_config)

        return main_config, endpoints_config

    @staticmethod
    def load_prompt(prompt_file: str) -> str:
        """
        Load prompt from markdown file.

        Args:
            prompt_file: Path to prompt .md file

        Returns:
            Prompt text

        Raises:
            FileNotFoundError: If prompt file doesn't exist
        """
        prompt_path = Path(prompt_file)

        if not prompt_path.exists():
            # Try relative to prompts directory
            prompts_dir = Path(__file__).parent.parent.parent / 'prompts'
            prompt_path = prompts_dir / prompt_file

            if not prompt_path.exists():
                raise FileNotFoundError(
                    f"Prompt file not found: {prompt_file}"
                )

        logger.debug(f"Loading prompt from: {prompt_path}")

        with open(prompt_path, 'r', encoding='utf-8') as f:
            prompt = f.read()

        return prompt

    @staticmethod
    def create_default_configs(output_dir: Optional[str] = None):
        """
        Create default configuration files from templates.

        Args:
            output_dir: Directory to create configs in (default: ./config)
        """
        if output_dir is None:
            output_dir = Path(__file__).parent.parent.parent / 'config'
        else:
            output_dir = Path(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)

        # Define template -> output mappings
        configs_to_create = [
            ('config.yaml.template', 'config.yaml'),
            ('llm_endpoints.yaml.template', 'llm_endpoints.yaml')
        ]

        for template_name, output_name in configs_to_create:
            template_path = output_dir / template_name
            output_path = output_dir / output_name

            if output_path.exists():
                logger.info(f"Configuration already exists: {output_path}")
                continue

            if not template_path.exists():
                logger.warning(f"Template not found: {template_path}")
                continue

            # Copy template to config file
            with open(template_path, 'r', encoding='utf-8') as f:
                content = f.read()

            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(content)

            logger.info(f"Created configuration file: {output_path}")

        print("\nDefault configuration files created!")
        print("Please edit the following files with your settings:")
        for _, output_name in configs_to_create:
            print(f"  - {output_dir / output_name}")


def load_env_file(env_file: str = '.env'):
    """
    Load environment variables from .env file.

    Args:
        env_file: Path to .env file (default: .env in project root)
    """
    env_path = Path(env_file)

    if not env_path.exists():
        # Try project root
        project_root = Path(__file__).parent.parent.parent
        env_path = project_root / '.env'

    if not env_path.exists():
        logger.warning(f".env file not found: {env_file}")
        return

    logger.info(f"Loading environment variables from: {env_path}")

    with open(env_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()

            # Skip comments and empty lines
            if not line or line.startswith('#'):
                continue

            # Parse KEY=VALUE
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()

                # Remove quotes if present
                if value.startswith('"') and value.endswith('"'):
                    value = value[1:-1]
                elif value.startswith("'") and value.endswith("'"):
                    value = value[1:-1]

                # Set environment variable (don't override existing ones)
                if key not in os.environ:
                    os.environ[key] = value

    logger.info("Environment variables loaded")
