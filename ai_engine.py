"""
AI Calculation Engine - Main Entry Point

⭐ START HERE - This is the main entry point for the application.

A professional-grade AI/ML calculation tool featuring matrix operations,
activation functions, loss calculations, and tensor utilities with both
CLI and GUI interfaces.

Usage:
    python ai_engine.py
    
This will launch the main menu with options for:
    1. Getting Started Guide
    2. AI Calculator (CLI)
    3. GUI Tensor Editor
    4. AI/ML Quiz
    5. Exit

For more information, see README.md in the project root.
"""

import sys
from src.cli import main as cli_main


def main() -> None:
    """
    Application entry point.
    
    This function is the main entry point for the AI Calculation Engine.
    It launches the CLI interface which provides access to all features.
    """
    try:
        cli_main()
    except KeyboardInterrupt:
        print("\nApplication terminated by user.")
        sys.exit(0)
    except Exception as e:  # noqa: BLE001
        print(f"Fatal error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    # ⭐ Entry point: Run the main function when executed directly
    main()
