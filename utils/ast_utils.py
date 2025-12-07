# utils/ast_utils.py
"""
AST-based utilities for:
- Code entity extraction (functions, classes, variables)
- API call extraction with import/alias resolution
"""

import ast
from typing import Set, Dict, List, Tuple


class EntityCollector(ast.NodeVisitor):
    """
    Collects code entities (functions, classes, variable assignments).
    Used for ETF (Entity Tracing Framework) ground truth extraction.
    """

    def __init__(self):
        self.functions: Set[str] = set()
        self.classes: Set[str] = set()
        self.variables: Set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self.functions.add(node.name)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        self.functions.add(node.name)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef):
        self.classes.add(node.name)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign):
        for target in node.targets:
            self._handle_target(target)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        self._handle_target(node.target)
        self.generic_visit(node)

    def _handle_target(self, target: ast.expr):
        if isinstance(target, ast.Name):
            self.variables.add(target.id)
        elif isinstance(target, ast.Attribute):
            # e.g. self.x = 1 -> we capture "x"
            if isinstance(target.attr, str):
                self.variables.add(target.attr)


class ImportCollector(ast.NodeVisitor):
    """
    Collects import statements to build an alias -> module mapping.
    e.g. "import pandas as pd" -> {"pd": "pandas"}
    """

    def __init__(self):
        self.aliases: Dict[str, str] = {}

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            name = alias.name
            asname = alias.asname or name.split(".")[0]
            self.aliases[asname] = name

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module is None:
            return
        module = node.module
        for alias in node.names:
            full_name = f"{module}.{alias.name}"
            asname = alias.asname or alias.name
            self.aliases[asname] = full_name


class CallCollector(ast.NodeVisitor):
    """
    Collects function/method calls and resolves them to dot-separated strings,
    e.g. pd.DataFrame(...), torch.nn.Linear(...).
    """

    def __init__(self, alias_map: Dict[str, str]):
        self.alias_map = alias_map
        self.calls: List[str] = []

    def visit_Call(self, node: ast.Call):
        full_name = self._resolve_call_name(node.func)
        if full_name:
            self.calls.append(full_name)
        self.generic_visit(node)

    def _resolve_call_name(self, node: ast.expr) -> str:
        if isinstance(node, ast.Name):
            # Direct function: foo()
            return self.alias_map.get(node.id, node.id)
        elif isinstance(node, ast.Attribute):
            parts = []
            while isinstance(node, ast.Attribute):
                parts.append(node.attr)
                node = node.value
            if isinstance(node, ast.Name):
                base = self.alias_map.get(node.id, node.id)
                parts.append(base)
                parts.reverse()
                return ".".join(parts)
        return ""


def extract_entities_from_code(code: str) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Parse Python code and return (functions, classes, variables).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set(), set(), set()
    collector = EntityCollector()
    collector.visit(tree)
    return collector.functions, collector.classes, collector.variables


def extract_api_calls_from_code(code: str) -> List[str]:
    """
    Parse Python code and return a list of resolved API call names.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    import_collector = ImportCollector()
    import_collector.visit(tree)

    call_collector = CallCollector(import_collector.aliases)
    call_collector.visit(tree)
    return call_collector.calls
