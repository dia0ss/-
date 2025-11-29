"""
Calculator App
Architecture: Layered (Presentation - Controller - Core - Storage)
ISO/IEC 25023 Metrics Optimized Version
"""

import json
import math
from abc import ABC, abstractmethod
from typing import List, Union, Dict, Any


# ==================== CONFIGURATION ====================
class CalculatorConfig:
    """Configuration parameters to reduce duplication"""
    ALLOWED_OPERATORS = {'+', '-', '*', '/', '^', 'sqrt', 'sin', 'cos', 'tan'}
    HISTORY_FILE = 'calculator_history.json'
    MAX_HISTORY_SIZE = 100


# ==================== CORE LAYER ====================
class Token:
    """Represents a token in the expression"""
    def __init__(self, type: str, value: Union[str, float]):
        self.type = type
        self.value = value
    
    def __repr__(self) -> str:
        return f"Token({self.type}, {self.value})"


class Tokenizer:
    """Converts input string into tokens"""
    
    def tokenize(self, expression: str) -> List[Token]:
        """
        Convert mathematical expression into tokens
        
        Args:
            expression: Input mathematical expression
            
        Returns:
            List of Token objects
            
        Raises:
            ValueError: If invalid characters found
        """
        tokens = []
        i = 0
        expression = expression.replace(' ', '')
        
        while i < len(expression):
            char = expression[i]
            
            if char.isdigit() or char == '.':
                tokens.append(self._read_number(expression, i))
                i = tokens[-1].end_index
            elif char in '+-*/^()':
                tokens.append(Token('OPERATOR', char))
                i += 1
            elif char.isalpha():
                token = self._read_function(expression, i)
                tokens.append(token)
                i = token.end_index
            else:
                raise ValueError(f"Invalid character: {char}")
        
        return tokens
    
    def _read_number(self, expression: str, start: int) -> Token:
        """Extract number from expression"""
        i = start
        while i < len(expression) and (expression[i].isdigit() or expression[i] == '.'):
            i += 1
        
        value = float(expression[start:i])
        token = Token('NUMBER', value)
        token.end_index = i
        return token
    
    def _read_function(self, expression: str, start: int) -> Token:
        """Extract function name from expression"""
        i = start
        while i < len(expression) and expression[i].isalpha():
            i += 1
        
        func_name = expression[start:i]
        if func_name not in CalculatorConfig.ALLOWED_OPERATORS:
            raise ValueError(f"Unsupported function: {func_name}")
        
        token = Token('FUNCTION', func_name)
        token.end_index = i
        return token


class ASTNode(ABC):
    """Abstract Syntax Tree Node base class"""
    
    @abstractmethod
    def evaluate(self) -> float:
        """Evaluate the node"""
        pass


class NumberNode(ASTNode):
    """Represents a number in AST"""
    
    def __init__(self, value: float):
        self.value = value
    
    def evaluate(self) -> float:
        """Return number value"""
        return self.value


class BinaryOperationNode(ASTNode):
    """Represents binary operations in AST"""
    
    def __init__(self, left: ASTNode, operator: str, right: ASTNode):
        self.left = left
        self.operator = operator
        self.right = right
    
    def evaluate(self) -> float:
        """Evaluate binary operation"""
        left_val = self.left.evaluate()
        right_val = self.right.evaluate()
        
        # Strategy pattern for operations
        operations = {
            '+': lambda x, y: x + y,
            '-': lambda x, y: x - y,
            '*': lambda x, y: x * y,
            '/': lambda x, y: x / y if y != 0 else self._handle_division_by_zero(),
            '^': lambda x, y: x ** y
        }
        
        if self.operator in operations:
            return operations[self.operator](left_val, right_val)
        else:
            raise ValueError(f"Unsupported operator: {self.operator}")
    
    def _handle_division_by_zero(self) -> None:
        """Handle division by zero error"""
        raise ValueError("Division by zero is not allowed")


class FunctionNode(ASTNode):
    """Represents function calls in AST"""
    
    def __init__(self, func_name: str, argument: ASTNode):
        self.func_name = func_name
        self.argument = argument
    
    def evaluate(self) -> float:
        """Evaluate mathematical function"""
        arg_val = self.argument.evaluate()
        
        functions = {
            'sqrt': lambda x: math.sqrt(x) if x >= 0 else self._handle_negative_sqrt(),
            'sin': lambda x: math.sin(x),
            'cos': lambda x: math.cos(x),
            'tan': lambda x: math.tan(x)
        }
        
        if self.func_name in functions:
            return functions[self.func_name](arg_val)
        else:
            raise ValueError(f"Unsupported function: {self.func_name}")
    
    def _handle_negative_sqrt(self) -> None:
        """Handle negative square root error"""
        raise ValueError("Square root of negative number is not allowed")


class Parser:
    """Parses tokens into Abstract Syntax Tree"""
    
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.current_token = None
        self.token_index = -1
        self.advance()
    
    def advance(self) -> None:
        """Move to next token"""
        self.token_index += 1
        if self.token_index < len(self.tokens):
            self.current_token = self.tokens[self.token_index]
        else:
            self.current_token = None
    
    def parse(self) -> ASTNode:
        """Parse tokens into AST"""
        return self.expression()
    
    def expression(self) -> ASTNode:
        """Parse addition and subtraction"""
        node = self.term()
        
        while self.current_token and self.current_token.value in ('+', '-'):
            operator = self.current_token.value
            self.advance()
            node = BinaryOperationNode(node, operator, self.term())
        
        return node
    
    def term(self) -> ASTNode:
        """Parse multiplication and division"""
        node = self.factor()
        
        while self.current_token and self.current_token.value in ('*', '/'):
            operator = self.current_token.value
            self.advance()
            node = BinaryOperationNode(node, operator, self.factor())
        
        return node
    
    def factor(self) -> ASTNode:
        """Parse exponents and functions"""
        node = self.atom()
        
        while self.current_token and self.current_token.value == '^':
            operator = self.current_token.value
            self.advance()
            node = BinaryOperationNode(node, operator, self.factor())
        
        return node
    
    def atom(self) -> ASTNode:
        """Parse numbers, parentheses, and functions"""
        token = self.current_token
        
        if token.type == 'NUMBER':
            self.advance()
            return NumberNode(token.value)
        
        elif token.type == 'FUNCTION':
            func_name = token.value
            self.advance()
            self.advance()  # Skip '('
            arg = self.expression()
            self.advance()  # Skip ')'
            return FunctionNode(func_name, arg)
        
        elif token.value == '(':
            self.advance()
            node = self.expression()
            if self.current_token.value != ')':
                raise ValueError("Missing closing parenthesis")
            self.advance()
            return node
        
        else:
            raise ValueError(f"Unexpected token: {token}")


class Evaluator:
    """Evaluates mathematical expressions using AST"""
    
    def __init__(self):
        self.tokenizer = Tokenizer()
        self.history = HistoryManager()
    
    def evaluate_expression(self, expression: str) -> float:
        """
        Evaluate mathematical expression
        
        Args:
            expression: Mathematical expression to evaluate
            
        Returns:
            float: Result of evaluation
            
        Raises:
            ValueError: If expression is invalid
        """
        try:
            # Tokenize and parse
            tokens = self.tokenizer.tokenize(expression)
            parser = Parser(tokens)
            ast = parser.parse()
            
            # Evaluate
            result = ast.evaluate()
            
            # Save to history
            self.history.add_entry(expression, result)
            
            return result
        
        except Exception as e:
            error_msg = f"Evaluation error: {str(e)}"
            self.history.add_entry(expression, error_msg)
            raise ValueError(error_msg)


# ==================== STORAGE LAYER ====================
class HistoryManager:
    """Manages calculation history storage"""
    
    def __init__(self):
        self.history_file = CalculatorConfig.HISTORY_FILE
    
    def add_entry(self, expression: str, result: Union[float, str]) -> None:
        """Add entry to calculation history"""
        history = self.load_history()
        
        entry = {
            'expression': expression,
            'result': str(result),
            'timestamp': self._get_timestamp()
        }
        
        history.append(entry)
        
        # Keep only recent entries
        if len(history) > CalculatorConfig.MAX_HISTORY_SIZE:
            history = history[-CalculatorConfig.MAX_HISTORY_SIZE:]
        
        self._save_history(history)
    
    def load_history(self) -> List[Dict[str, Any]]:
        """Load calculation history from file"""
        try:
            with open(self.history_file, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []
    
    def clear_history(self) -> None:
        """Clear calculation history"""
        self._save_history([])
    
    def _save_history(self, history: List[Dict[str, Any]]) -> None:
        """Save history to JSON file"""
        with open(self.history_file, 'w') as f:
            json.dump(history, f, indent=2)
    
    def _get_timestamp(self) -> str:
        """Get current timestamp (simplified)"""
        from datetime import datetime
        return datetime.now().isoformat()


# ==================== CONTROLLER LAYER ====================
class CalculatorController:
    """Mediates between UI and core functionality"""
    
    def __init__(self):
        self.evaluator = Evaluator()
    
    def calculate(self, expression: str) -> str:
        """
        Calculate expression result
        
        Args:
            expression: Mathematical expression
            
        Returns:
            str: Formatted result or error message
        """
        try:
            result = self.evaluator.evaluate_expression(expression)
            return f"Result: {result}"
        except ValueError as e:
            return f"Error: {str(e)}"
    
    def show_history(self) -> List[Dict[str, Any]]:
        """Get calculation history"""
        return self.evaluator.history.load_history()
    
    def clear_history(self) -> str:
        """Clear calculation history"""
        self.evaluator.history.clear_history()
        return "History cleared"


# ==================== PRESENTATION LAYER ====================
class CalculatorCLI:
    """Command Line Interface for calculator"""
    
    def __init__(self):
        self.controller = CalculatorController()
    
    def display_menu(self) -> None:
        """Display main menu options"""
        print("\n" + "="*50)
        print("           SCIENTIFIC CALCULATOR")
        print("="*50)
        print("Operations: +, -, *, /, ^, sqrt(), sin(), cos(), tan()")
        print("Commands:")
        print("  'history' - Show calculation history")
        print("  'clear' - Clear history")
        print("  'quit' - Exit calculator")
        print("-"*50)
    
    def run(self) -> None:
        """Main application loop"""
        print("Welcome to Calculator App!")
        
        while True:
            self.display_menu()
            user_input = input("Enter expression or command: ").strip()
            
            if user_input.lower() == 'quit':
                print("Thank you for using Calculator App!")
                break
            
            elif user_input.lower() == 'history':
                self._show_history()
            
            elif user_input.lower() == 'clear':
                result = self.controller.clear_history()
                print(result)
            
            elif user_input:
                self._evaluate_expression(user_input)
    
    def _evaluate_expression(self, expression: str) -> None:
        """Evaluate and display expression result"""
        try:
            result = self.controller.calculate(expression)
            print(result)
        except Exception as e:
            print(f"Unexpected error: {str(e)}")
    
    def _show_history(self) -> None:
        """Display calculation history"""
        history = self.controller.show_history()
        
        if not history:
            print("No history available")
            return
        
        print("\nCalculation History:")
        print("-" * 50)
        for i, entry in enumerate(history[-10:], 1):  # Show last 10 entries
            print(f"{i}. {entry['expression']} = {entry['result']}")
            print(f"   Time: {entry['timestamp']}")


# ==================== MAIN APPLICATION ====================
def main() -> None:
    """Main application entry point"""
    try:
        app = CalculatorCLI()
        app.run()
    except KeyboardInterrupt:
        print("\n\nApplication interrupted by user")
    except Exception as e:
        print(f"Fatal error: {str(e)}")


if __name__ == "__main__":
    main()