"""
CLI interface for AI Calculation Engine.
"""

import sys
import textwrap
from typing import Optional
import numpy as np

from . import operations
from .parser import parse_matrix_input, format_matrix


# Color codes for terminal styling
class Colors:
    """ANSI color codes for terminal output."""
    CYAN = '\033[96m'
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    MAGENTA = '\033[95m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    END = '\033[0m'
    DIM = '\033[2m'


def print_header(title: str, style: str = "main") -> None:
    """Print a styled header."""
    if style == "main":
        print(f"\n{Colors.CYAN}{Colors.BOLD}{'═' * len(title)}{Colors.END}")
        print(f"{Colors.CYAN}{Colors.BOLD}{title}{Colors.END}")
        print(f"{Colors.CYAN}{Colors.BOLD}{'═' * len(title)}{Colors.END}")
    else:
        print(f"\n{Colors.BLUE}{title}{Colors.END}")
        print(f"{Colors.DIM}{'─' * len(title)}{Colors.END}")


def print_menu_option(number: str, text: str, highlight: bool = False) -> None:
    """Print a styled menu option."""
    if highlight:
        print(f"{Colors.CYAN}{Colors.BOLD}{number}) {text}{Colors.END}")
    else:
        print(f"{Colors.DIM}{number}){Colors.END} {text}")


def print_success(message: str) -> None:
    """Print a success message."""
    print(f"{Colors.GREEN}✓{Colors.END} {message}")


def print_error(message: str) -> None:
    """Print an error message."""
    print(f"{Colors.RED}✗{Colors.END} {message}")


def print_info(message: str) -> None:
    """Print an info message."""
    print(f"{Colors.CYAN}ℹ{Colors.END} {message}")


def pause() -> None:
    """Wait for user input."""
    print(f"\n{Colors.DIM}Press Enter to continue...{Colors.END}", end="")
    input()


def prompt_matrix(name: str, existing: Optional[np.ndarray] = None) -> np.ndarray:
    """Prompt user for a matrix."""
    if existing is not None:
        print(f"\n{Colors.YELLOW}Current {name}:{Colors.END}")
        print(f"{Colors.DIM}{existing}{Colors.END}")
        raw = input(f"{Colors.CYAN}Enter new {name} or press Enter to keep:{Colors.END} ").strip()
        if not raw:
            return existing
    else:
        raw = input(f"{Colors.CYAN}Enter {name} (rows with ';' between):{Colors.END} ")
    return parse_matrix_input(raw)


def show_welcome() -> None:
    """Display welcome message."""
    print(f"\n{Colors.CYAN}{Colors.BOLD}{'═' * 60}{Colors.END}")
    print(f"{Colors.CYAN}{Colors.BOLD}{'AI CALCULATION ENGINE':^60}{Colors.END}")
    print(f"{Colors.CYAN}{Colors.BOLD}{'v1.0':^60}{Colors.END}")
    print(f"{Colors.CYAN}{Colors.BOLD}{'═' * 60}{Colors.END}")
    
    print(f"\n{Colors.GREEN}{Colors.BOLD}Professional AI/ML Tensor & Matrix Operations{Colors.END}")
    
    print(f"\n{Colors.YELLOW}✨ Features:{Colors.END}")
    features = [
        "🔢 Linear Algebra (add, subtract, multiply, transpose)",
        "⚡ Activation Functions (ReLU, Sigmoid, Tanh, Softmax)",
        "📊 Loss Functions (MSE, MAE, Cross-Entropy)",
        "🎯 Tensor Utilities (normalize, standardize)",
        "📁 Data Import/Export (CSV, JSON, TXT)"
    ]
    for feature in features:
        print(f"  {Colors.CYAN}•{Colors.END} {feature}")


def show_getting_started() -> None:
    """Display getting started guide."""
    print_header("Getting Started Guide", "section")
    
    print(f"\n{Colors.YELLOW}{Colors.BOLD}📚 LINEAR ALGEBRA{Colors.END}")
    print(f"{Colors.DIM}Operations:{Colors.END}")
    print("  • Matrix add, subtract, multiply, divide")
    print("  • Matrix transpose")
    print("  • Batch operations for 3D tensors")
    
    print(f"\n{Colors.YELLOW}{Colors.BOLD}⚡ ACTIVATION FUNCTIONS{Colors.END}")
    print(f"{Colors.DIM}Available functions:{Colors.END}")
    print("  • ReLU (Rectified Linear Unit)")
    print("  • Leaky ReLU")
    print("  • Sigmoid")
    print("  • Tanh")
    print("  • Softmax")
    
    print(f"\n{Colors.YELLOW}{Colors.BOLD}📊 LOSS FUNCTIONS{Colors.END}")
    print(f"{Colors.DIM}For model evaluation:{Colors.END}")
    print("  • Mean Squared Error (MSE)")
    print("  • Mean Absolute Error (MAE)")
    print("  • Cross-Entropy Loss")
    
    print(f"\n{Colors.YELLOW}{Colors.BOLD}🚀 WORKFLOW{Colors.END}")
    workflow = [
        "1. Select 'AI Calculator' from main menu",
        "2. Input your matrices (e.g., '1 2; 3 4')",
        "3. Choose from 17 available operations",
        "4. View results instantly",
        "5. Export data for further use"
    ]
    for step in workflow:
        print(f"  {step}")
    
    print(f"\n{Colors.GREEN}{Colors.BOLD}💡 Example:{Colors.END}")
    print(f"{Colors.DIM}  Build a 3x3 weight matrix → Apply ReLU activation")
    print(f"  → Compute loss against target outputs{Colors.END}")
    
    pause()


def run_ai_calculator() -> None:
    """Run interactive AI calculator."""
    print_header("AI Calculator - Tensor Operations", "main")
    print_info("Perform AI/ML operations on matrices")
    print(f"{Colors.DIM}Enter matrices with rows separated by ';' (e.g., 1 2; 3 4){Colors.END}\n")

    matrix_a: Optional[np.ndarray] = None
    matrix_b: Optional[np.ndarray] = None

    while True:
        print(f"\n{Colors.CYAN}{Colors.BOLD}{'═' * 50}{Colors.END}")
        print(f"{Colors.CYAN}{Colors.BOLD}{'AI CALCULATOR MENU':^50}{Colors.END}")
        print(f"{Colors.CYAN}{Colors.BOLD}{'═' * 50}{Colors.END}\n")
        
        # Input section
        print(f"{Colors.YELLOW}📝 INPUT{Colors.END}")
        print_menu_option("1", "Enter/Replace Matrix A", matrix_a is None)
        print_menu_option("2", "Enter/Replace Matrix B", matrix_b is None)
        
        # Linear algebra section
        print(f"\n{Colors.YELLOW}🔢 LINEAR ALGEBRA{Colors.END}")
        print_menu_option("3", "Add A + B")
        print_menu_option("4", "Subtract A - B")
        print_menu_option("5", "Multiply A × B")
        print_menu_option("6", "Divide A ÷ B")
        print_menu_option("7", "Transpose A")
        print_menu_option("8", "Transpose B")
        
        # Activations section
        print(f"\n{Colors.YELLOW}⚡ ACTIVATION FUNCTIONS{Colors.END}")
        print_menu_option("9", "ReLU(A)")
        print_menu_option("10", "Sigmoid(A)")
        print_menu_option("11", "Tanh(A)")
        print_menu_option("12", "Leaky ReLU(A)")
        print_menu_option("13", "Softmax(A)")
        
        # Utilities section
        print(f"\n{Colors.YELLOW}🎯 UTILITIES{Colors.END}")
        print_menu_option("14", "Normalize A")
        print_menu_option("15", "Standardize A")
        print_menu_option("16", "Show Matrices")
        print_menu_option("17", "◄ Back to Main Menu")
        
        choice = input(f"\n{Colors.CYAN}{Colors.BOLD}Selection ▶{Colors.END} ").strip()

        try:
            if choice == "1":
                matrix_a = prompt_matrix("Matrix A", matrix_a)
                print_success(f"Matrix A set (shape: {matrix_a.shape})")
            elif choice == "2":
                matrix_b = prompt_matrix("Matrix B", matrix_b)
                print_success(f"Matrix B set (shape: {matrix_b.shape})")
            elif choice == "3":
                if matrix_a is None or matrix_b is None:
                    print_error("Please set both Matrix A and B first")
                    continue
                result = operations.add_matrices(matrix_a, matrix_b)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (A + B):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "4":
                if matrix_a is None or matrix_b is None:
                    print_error("Please set both Matrix A and B first")
                    continue
                result = operations.subtract_matrices(matrix_a, matrix_b)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (A - B):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "5":
                if matrix_a is None or matrix_b is None:
                    print_error("Please set both Matrix A and B first")
                    continue
                result = operations.multiply_matrices(matrix_a, matrix_b)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (A × B):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "6":
                if matrix_a is None or matrix_b is None:
                    print_error("Please set both Matrix A and B first")
                    continue
                result = operations.divide_matrices(matrix_a, matrix_b)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (A ÷ B):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "7":
                if matrix_a is None:
                    print_error("Please set Matrix A first")
                    continue
                result = operations.transpose(matrix_a)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (Transpose A):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "8":
                if matrix_b is None:
                    print_error("Please set Matrix B first")
                    continue
                result = operations.transpose(matrix_b)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (Transpose B):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "9":
                if matrix_a is None:
                    print_error("Please set Matrix A first")
                    continue
                result = operations.relu(matrix_a)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (ReLU):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "10":
                if matrix_a is None:
                    print_error("Please set Matrix A first")
                    continue
                result = operations.sigmoid(matrix_a)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (Sigmoid):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "11":
                if matrix_a is None:
                    print_error("Please set Matrix A first")
                    continue
                result = operations.tanh_activation(matrix_a)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (Tanh):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "12":
                if matrix_a is None:
                    print_error("Please set Matrix A first")
                    continue
                result = operations.leaky_relu(matrix_a)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (Leaky ReLU):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "13":
                if matrix_a is None:
                    print_error("Please set Matrix A first")
                    continue
                result = operations.softmax(matrix_a)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (Softmax):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "14":
                if matrix_a is None:
                    print_error("Please set Matrix A first")
                    continue
                result = operations.normalize(matrix_a)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (Normalized):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "15":
                if matrix_a is None:
                    print_error("Please set Matrix A first")
                    continue
                result = operations.standardize(matrix_a)
                print(f"\n{Colors.GREEN}{Colors.BOLD}Result (Standardized):{Colors.END}")
                print(f"{Colors.CYAN}{result}{Colors.END}")
            elif choice == "16":
                if matrix_a is not None:
                    print(f"\n{Colors.YELLOW}{Colors.BOLD}Matrix A (shape {matrix_a.shape}):{Colors.END}")
                    print(f"{Colors.CYAN}{matrix_a}{Colors.END}")
                else:
                    print_info("Matrix A is not set")
                if matrix_b is not None:
                    print(f"\n{Colors.YELLOW}{Colors.BOLD}Matrix B (shape {matrix_b.shape}):{Colors.END}")
                    print(f"{Colors.CYAN}{matrix_b}{Colors.END}")
                else:
                    print_info("Matrix B is not set")
            elif choice == "17":
                return
            else:
                print_error("Please choose 1-17")
        except ValueError as exc:
            print_error(f"Input/shape error: {exc}")
        except Exception as exc:  # noqa: BLE001
            print_error(f"Unexpected error: {exc}")


def run_quiz() -> None:
    """Run AI/ML knowledge quiz."""
    print_header("AI/ML Knowledge Quiz", "main")
    print_info("Test your understanding of AI/ML concepts\n")
    
    questions = [
        {
            "q": "What does ReLU activation do?",
            "options": ["Outputs max(0, x)", "Outputs sigmoid(x)", "Normalizes data", "Computes gradient"],
            "answer": 0,
        },
        {
            "q": "Which function is used for multiclass classification?",
            "options": ["Sigmoid", "Softmax", "ReLU", "Tanh"],
            "answer": 1,
        },
        {
            "q": "What does standardization do?",
            "options": [
                "Scales values to [0, 1]",
                "Creates zero mean and unit variance",
                "Applies activation function",
                "Computes loss",
            ],
            "answer": 1,
        },
        {
            "q": "MSE loss is best suited for?",
            "options": ["Classification", "Regression", "Clustering", "Encoding"],
            "answer": 1,
        },
    ]

    score = 0
    for idx, item in enumerate(questions, start=1):
        print(f"\n{Colors.YELLOW}{Colors.BOLD}Question {idx}/4:{Colors.END} {item['q']}")
        for i, opt in enumerate(item["options"], start=1):
            print(f"  {Colors.DIM}{i}){Colors.END} {opt}")
        choice = input(f"{Colors.CYAN}Your answer (1-4):{Colors.END} ").strip()
        try:
            if int(choice) - 1 == item["answer"]:
                print_success("Correct!")
                score += 1
            else:
                correct = item["options"][item["answer"]]
                print_error(f"Incorrect. Correct answer: {correct}")
        except ValueError:
            print_error("Please enter a number 1-4")

    print(f"\n{Colors.CYAN}{Colors.BOLD}{'═' * 40}{Colors.END}")
    print(f"{Colors.YELLOW}{Colors.BOLD}Final Score: {score}/{len(questions)}{Colors.END}")
    if score == len(questions):
        print(f"{Colors.GREEN}🎉 Perfect! You're an AI/ML expert!{Colors.END}")
    elif score >= len(questions) // 2:
        print(f"{Colors.YELLOW}👍 Good job! Keep learning!{Colors.END}")
    else:
        print(f"{Colors.BLUE}📚 Review the concepts and try again!{Colors.END}")
    print(f"{Colors.CYAN}{Colors.BOLD}{'═' * 40}{Colors.END}")
    pause()


def main() -> None:
    """Main CLI entry point."""
    show_welcome()

    while True:
        print(f"\n{Colors.CYAN}{Colors.BOLD}{'═' * 60}{Colors.END}")
        print(f"{Colors.CYAN}{Colors.BOLD}{'MAIN MENU':^60}{Colors.END}")
        print(f"{Colors.CYAN}{Colors.BOLD}{'═' * 60}{Colors.END}\n")
        
        print_menu_option("1", "📚 Getting Started Guide")
        print_menu_option("2", "🔢 AI Calculator (CLI)")
        print_menu_option("3", "🖥️  GUI Tensor Editor")
        print_menu_option("4", "🎯 AI/ML Quiz")
        print_menu_option("5", "🚪 Exit")

        selection = input(f"\n{Colors.CYAN}{Colors.BOLD}Selection ▶{Colors.END} ").strip()

        if selection == "1":
            show_getting_started()
        elif selection == "2":
            run_ai_calculator()
        elif selection == "3":
            try:
                from .gui import launch_gui
                print_info("Launching GUI...")
                launch_gui()
            except ImportError:
                print_error("GUI module not available. Install tkinter: pip install tk")
        elif selection == "4":
            run_quiz()
        elif selection == "5":
            print(f"\n{Colors.GREEN}{Colors.BOLD}Thank you for using AI Calculation Engine!{Colors.END}")
            print(f"{Colors.DIM}Built with ❤️  for AI/ML enthusiasts{Colors.END}\n")
            sys.exit(0)
        else:
            print_error("Please choose 1-5")
