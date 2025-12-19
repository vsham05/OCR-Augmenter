import random

class RandomMathExpression:
    DEFAULT_TYPES = ['basic', 'sum', 'prod', 'int', 'matrix', 'limit', 'derivative']
    
    def __init__(self, seed=None):
        if seed is not None:
            random.seed(seed)
        self.variables = ['x', 'y', 'z', 't', 'u', 'v', 'a', 'b', 'c']
        self.constants = ['1', '2', '3', '4', '5', '0', '\\pi', 'e']
        self.functions = [
            ('\\sin', 1), ('\\cos', 1), ('\\tan', 1), ('\\ln', 1),
            ('\\log', 1), ('\\exp', 1), ('\\sqrt', 1)
        ]
        self.operators = ['+', '-', '*', '/']
        self.binary_ops = {
            '+': ' {} + {} ',
            '-': ' {} - {} ',
            '*': ' {} \\cdot {} ',
            '/': ' \\frac{{{}}}{{{}}} '
        }
        self.type_to_method = {
            'basic': self._generate_basic,
            'sum': self._generate_sum,
            'prod': self._generate_prod,
            'int': self._generate_int,
            'matrix': self._generate_matrix,
            'limit': self._generate_limit,
            'derivative': self._generate_derivative
        }

    def _rand(self, choices):
        return random.choice(choices)

    def atom(self):
        return self._rand(self.variables + self.constants)

    def power(self, expr):
        if random.random() < 0.3:
            exp = self.atom() if random.random() < 0.7 else self.integer()
            return f"{{{expr}}}^{{{exp}}}"
        return expr

    def integer(self, max_val=9):
        return str(random.randint(1, max_val))

    def function(self, expr):
        if random.random() < 0.4:
            func_name, _ = self._rand(self.functions)
            if func_name == '\\sqrt':
                return f"\\sqrt{{{expr}}}"
            else:
                return f"{func_name}({expr})"
        return expr

    def term(self, depth=0, max_depth=3):
        if depth >= max_depth:
            return self.power(self.atom())

        node_type = self._rand(['atom', 'binary', 'function', 'power', 'brackets'])

        if node_type == 'atom':
            return self.power(self.atom())

        elif node_type == 'binary':
            left = self.term(depth + 1, max_depth)
            right = self.term(depth + 1, max_depth)
            op = self._rand(list(self.binary_ops.keys()))
            return self.binary_ops[op].format(left, right)

        elif node_type == 'function':
            inner = self.term(depth + 1, max_depth)
            return self.function(inner)

        elif node_type == 'power':
            base = self.term(depth + 1, max_depth)
            return self.power(base)

        elif node_type == 'brackets':
            inner = self.term(depth + 1, max_depth)
            if random.random() < 0.5:
                return f"\\left( {inner} \\right)"
            else:
                return f"({inner})"

    def _generate_basic(self, max_depth=3):
        return self.term(max_depth=max_depth)

    def _generate_sum(self, max_depth=3):
        var = self._rand(self.variables)
        lower = self._rand(['0', '1', 'a', '-\\infty'])
        upper = self._rand(['n', '\\infty', 'b', '10'])
        expr = self.term(1, max_depth=3)
        return f"\\sum_{{{var}={lower}}}^{{{upper}}} {expr}"

    def _generate_prod(self, max_depth=3):
        var = self._rand(self.variables)
        lower = self._rand(['0', '1', 'a', '1'])
        upper = self._rand(['n', 'N', 'b', '10'])
        expr = self.term(1, max_depth=3)
        return f"\\prod_{{{var}={lower}}}^{{{upper}}} {expr}"

    def _generate_int(self, max_depth=3):
        var = self._rand(self.variables)
        lower = self._rand(['0', '1', 'a', '-\\infty'])
        upper = self._rand(['n', '\\infty', 'b', '10'])
        expr = self.term(1, max_depth=3)
        return f"\\int_{{{lower}}}^{{{upper}}} {expr} \\, d{var}"

    def _generate_matrix(self, max_depth=3):
        size = random.choice([2, 3])
        rows = []
        for _ in range(size):
            row = []
            for _ in range(size):
                row.append(self.term(depth=0, max_depth=1))
            rows.append(" & ".join(row))
        matrix_content = " \\\\ ".join(rows)
        return f"\\begin{{pmatrix}} {matrix_content} \\end{{pmatrix}}"

    def _generate_limit(self, max_depth=3):
        var = self._rand(self.variables)
        point = self._rand(['0', '1', '\\infty', 'a'])
        expr = self.term(1, max_depth=2)
        approach = "\\to" if point != "\\infty" else "\\rightarrow"
        return f"\\lim_{{{var} {approach} {point}}} {expr}"

    def _generate_derivative(self, max_depth=3):
        var = self._rand(self.variables)
        order = random.choice([1, 2])
        expr = self.term(0, max_depth=2)
        
        if order == 1:
            return f"\\frac{{d}}{{d{var}}} {expr}"
        else:
            return f"\\frac{{d^{order}}}{{d{var}^{order}}} {expr}"

    def _generate_single(self, expr_type):
        if expr_type not in self.type_to_method:
            raise ValueError(f"Unknown expression type: {expr_type}. Available types: {list(self.type_to_method.keys())}")
        return self.type_to_method[expr_type]()

    def generate(self, n, types=None, strategy='each'):
     
        if not isinstance(n, int) or n < 0:
            raise ValueError("n must be a non-negative integer")
        
        if types is None:
            types = self.DEFAULT_TYPES
        elif not isinstance(types, list) or not all(t in self.DEFAULT_TYPES for t in types):
            raise ValueError(f"Invalid types specified. Available types: {self.DEFAULT_TYPES}")
        
        if strategy not in ['each', 'total']:
            raise ValueError("Strategy must be 'each' or 'total'")
        
        if not types:
            return []
        
        results = []
        
        if strategy == 'each':
            for expr_type in types:
                for _ in range(n):
                    results.append(self._generate_single(expr_type))
        
        elif strategy == 'total':
            all_types = []
            base_count = n // len(types)
            remainder = n % len(types)
            
            for i, expr_type in enumerate(types):
                count = base_count + (1 if i < remainder else 0)
                all_types.extend([expr_type] * count)
            
            random.shuffle(all_types)
            
            for expr_type in all_types:
                results.append(self._generate_single(expr_type))
        
        return results

