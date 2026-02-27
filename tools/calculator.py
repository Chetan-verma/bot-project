"""
Calculator Tool — simple & safe math evaluator for agents.

Usage:
    from tools.calculator import Calculator

    calc = Calculator()
    print(calc.calculate("(25 * 4) + 10 / 2"))  # 105.0
"""

import math


class Calculator:
    """Safely evaluate math expressions using Python's eval with a restricted namespace."""

    _SAFE_NAMESPACE = {
        "__builtins__": {},
        "abs": abs, "round": round, "pow": pow,
        "sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor,
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "log": math.log, "log10": math.log10, "log2": math.log2,
        "exp": math.exp, "factorial": math.factorial,
        "pi": math.pi, "e": math.e,
    }

    def calculate(self, expression: str) -> str:
        """Evaluate a math expression and return the result as a string."""
        try:
            result = eval(expression, self._SAFE_NAMESPACE)
            return str(result)
        except ZeroDivisionError:
            return "Error: division by zero."
        except Exception as e:
            return f"Error: {e}"


if __name__ == "__main__":
    calc = Calculator()

    tests = ["2 + 3", "(10 * 5) - 20 / 4", "sqrt(144)", "sin(pi / 2)", "10 / 0"]
    print("\n🧮  Calculator Tests\n")
    for expr in tests:
        print(f"  {expr:30s} = {calc.calculate(expr)}")
