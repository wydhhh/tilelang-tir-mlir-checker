"""Line-indexed static observations; never infer runtime support from IR text."""
import ast

from .diagnostics import finding
from .trace_io import STAGES


def name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return name(node.value) + '.' + node.attr
    return ''


def _facts():
    return {key: [] for key in ('loops', 'reductions', 'conversions', 'operations', 'allocations')}


def tir_inventory(source, stage):
    facts = _facts()
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return facts, [finding('INDEX-TIR-SYNTAX', 'uncertain', 'static', str(exc), stage=stage, line=exc.lineno)]
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                 and any(name(decorator) == 'T.prim_func' for decorator in node.decorator_list)]

    def walk(node, loops=()):
        if isinstance(node, (ast.For, ast.While)):
            facts['loops'].append({'line': node.lineno, 'text': ast.unparse(node).splitlines()[0],
                                   'enclosing_loops': list(loops)})
            loops = (*loops, node.lineno)
        if isinstance(node, ast.Call):
            op = name(node.func)
            if op in {'T.func_attr', 'T.block_attr'}:
                return
            facts['operations'].append({'line': node.lineno, 'operation': op})
            record = {'line': node.lineno, 'text': ast.unparse(node), 'enclosing_loops': list(loops)}
            if op == 'T.reduce':
                facts['reductions'].append({**record, 'arguments': [ast.unparse(a) for a in node.args]})
            if op == 'T.Cast':
                facts['conversions'].append({**record, 'target': ast.unparse(node.args[0]) if node.args else '?'})
            if op in {'T.match_buffer', 'T.alloc_buffer'} or op.startswith('T.alloc_'):
                facts['allocations'].append(record)
        for child in ast.iter_child_nodes(node):
            walk(child, loops)

    for function in functions:
        for statement in function.body:
            walk(statement)
    return facts, []


def mlir_inventory(observed):
    facts = _facts()
    facts['operations'] = observed['events']
    for event in observed['events']:
        op = event['operation']
        if op in {'scf.for', 'scf.parallel', 'scf.while'}:
            facts['loops'].append(event)
        if op in {'scf.reduce', 'linalg.reduce'}:
            facts['reductions'].append(event)
        if op in {'memref.alloc', 'memref.alloca', 'linalg.fill'}:
            facts['allocations'].append(event)
        if op.startswith(('arith.ext', 'arith.trunc', 'arith.index_cast')) or op in {
                'arith.sitofp', 'arith.uitofp', 'arith.fptosi', 'arith.fptoui', 'arith.bitcast'}:
            facts['conversions'].append(event)
    return facts


def analyze_rules(group, observed):
    facts, findings = {}, []
    for stage in STAGES:
        if stage in STAGES[:3]:
            facts[stage], issues = tir_inventory(group.text[stage], stage)
            findings.extend(issues)
        else:
            facts[stage] = mlir_inventory(observed[stage])
    for left, right in zip(STAGES[:2], STAGES[1:3]):
        a, b = facts[left]['reductions'], facts[right]['reductions']
        if [r['arguments'] for r in a] != [r['arguments'] for r in b]:
            findings.append(finding('REDUCE-CONTRACT-DIFFERENCE', 'uncertain', 'static',
                'TIR 阶段的归约描述有变化，需要核对轴、初始化和区域映射',
                locations=[{'stage': s, 'line': r['line']} for s, rs in [(left, a), (right, b)] for r in rs],
                details={'left': a, 'right': b}, scope='归约描述差异不自动表示数学不等价。'))
    return {'facts': facts, 'findings': findings}
