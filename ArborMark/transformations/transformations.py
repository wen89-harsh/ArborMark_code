import os
import io
import sys
import ast
import libcst as cst
import json
import gzip
import copy
import tqdm
import astor
import random
import itertools
import multiprocessing
import re
import keyword
try:
    from mxeval.data import write_jsonl, read_problems, get_data
except ImportError:
    def _missing_mxeval(*args, **kwargs):
        raise ImportError("mxeval is required for this utility entrypoint.")
    write_jsonl = _missing_mxeval
    read_problems = _missing_mxeval
    get_data = _missing_mxeval
# Fixed vocabulary from the supplied attack protocol; independent of WordNet.
WORDS = tuple("""
alpha beta gamma delta epsilon zeta theta iota kappa lambda mu nu xi omicron
rho sigma tau upsilon phi chi psi omega apple berry cedar eagle field grove
harbor island jungle kernel ledger matrix nectar orbit panda quartz river
signal token vector window yellow zephyr anchor bridge carbon domain engine
fabric garden hidden import joiner letter marker number object packet random
sample tensor update value worker syntax parser module function element record
result buffer source target context branch choice depth encode format helper
index local node option prefix query round schema state table unit valid water
xvalue yvalue zvalue
""".split())

def generate_random_identifier(psi = 5):
   i = 0
   identifier = []
   while i < psi:
      word = random.choice(WORDS)
      if (i == 0 and (not word[0].islower() or word in keyword.kwlist)) or re.search(r'[^a-zA-Z0-9]', word):
        continue 
      identifier.append(word)
      i += 1
   return '_'.join(identifier)
   

def remove_comments(og_code):

  class CommentRemover(cst.CSTTransformer):
    def leave_Comment(self, original_node, updated_node):
        return cst.RemoveFromParent()
    
  module = cst.parse_module(og_code)
  module.visit(CommentRemover())
  return module.code

def t_remove_comments(module, uid = 1, psi = 5):
   
   
   class CommentCollector(cst.CSTVisitor):
      def __init__(self):
          self.comments = 0

      def visit_Comment(self, node):
          self.comments += 1
   
   class CommentRemover(cst.CSTTransformer):
      def __init__(self, choice):
          self.count = 0
          self.choice = choice
      
      def leave_Comment(self, original_node, updated_node):
          if self.count == self.choice:
            return cst.RemoveFromParent()
          self.count += 1
          return updated_node
    
   collector = CommentCollector()  
   module.visit(collector)
   
   if not collector.comments:
      return False, module.code
   
   choice = random.randrange(0, collector.comments)
   
   module.visit(CommentRemover(choice))
   
   return True, module.code
          

   

def t_rename_variable_in_iterator(module, uid = 1, psi = 5):
  class VariableVisitor(cst.CSTVisitor):
    def __init__(self):
       self.iter_vars = []
    def  visit_For(self, node):
          try:
            self.iter_vars.append(node.target.value)
          except:
             pass
    def visit_While(self, node):
       if hasattr(node, "target"):
          self.iter_vars.append(node.target.value)
    

  
  class VariableRenamer(cst.CSTTransformer):
    def __init__(self, selection):
      self.selection = selection
      self.uid = uid
      
    def leave_For(self, original_node, updated_node):
      return self._rename_loop_variables(updated_node)

    def leave_While(self, original_node, updated_node):
      return self._rename_loop_variables(updated_node)
    



    def _rename_loop_variables(self, node):
      updated_node = node
      if hasattr(node, "target") and isinstance(node.target, cst.Name) and node.target.value == self.selection:
          updated_node = node.with_changes(target=cst.Name(generate_random_identifier(psi)))

      return updated_node.visit(VariableReferenceRenamer(self.selection))
    




  class VariableReferenceRenamer(cst.CSTTransformer):
    def __init__(self, selection):
        self.selection = selection
        self.uid = uid
        

    def leave_Name(self, original_node, updated_node):
        if updated_node.value == self.selection:
            return updated_node.with_changes(value= generate_random_identifier(psi))
        return updated_node
  
  visitor = VariableVisitor()
  module.visit(visitor)
  iter_vars = visitor.iter_vars
  if len(iter_vars) == 0:
     return False, module.code
  selection = random.choice(iter_vars)
  transformer = VariableRenamer(selection)
  module = module.visit(transformer)
  return True, module.code


  

    

def t_rename_parameters(module, uid=1, psi = 5):
  class FunctionParameterCollector(cst.CSTVisitor):
    def __init__(self):
        self.function_parameters = {}
        self.idx = 0

    def visit_FunctionDef(self, node):
        function_name = node.name.value
        parameters = [param.name.value for param in node.params.params if param != 'self']
        self.function_parameters[self.idx] = (function_name, parameters)
        self.idx += 1
    
  class ParameterNameReplacer(cst.CSTTransformer):
      def __init__(self, selection):
          self.uid = uid
          self.selection = selection
          super().__init__()

      
      def leave_Param(self, node: cst.Param, updated_node: cst.Name) -> cst.Param:
        if updated_node.name.value == self.selection:
             return updated_node.with_changes(value= generate_random_identifier(psi))
        return updated_node
      
      
      def leave_Name(self, node: cst.Name, updated_node: cst.Name) -> cst.CSTNode:
        if updated_node.value == self.selection:
          return updated_node.with_changes(value= generate_random_identifier(psi))
        
        return updated_node

  visitor = FunctionParameterCollector()

  module.visit(visitor)

  params = visitor.function_parameters[0][1]

  if len(params) == 0:
    return False, module.code
  
  selection = random.choice(params)
  transformer = ParameterNameReplacer(selection)
  module = module.visit(transformer)
  return True, module.code
  




def t_rename_local_variables(module, uid=1, psi = 5):
    """Rename one local binding and its references, including closure references."""
    from libcst.metadata import MetadataWrapper, ScopeProvider, PositionProvider
    from libcst.metadata.scope_provider import FunctionScope
    # Name-based reflection and global/nonlocal declarations need a richer model.
    tree = ast.parse(module.code)
    if any(isinstance(n, (ast.Global, ast.Nonlocal)) or
           isinstance(n, ast.Name) and n.id in {'eval', 'exec', 'locals', 'globals', 'vars'}
           for n in ast.walk(tree)):
        return False, module.code
    wrapper = MetadataWrapper(module)
    scopes = wrapper.resolve(ScopeProvider)
    positions = wrapper.resolve(PositionProvider)
    names = {node.value for node in positions if isinstance(node, cst.Name)}
    candidates = []
    for scope in set(scopes.values()):
        if not isinstance(scope, FunctionScope):
            continue
        for name in sorted({assignment.name for assignment in scope.assignments}):
            assignments = set(scope.assignments[name])
            if not assignments or not all(isinstance(a.node, cst.Name) for a in assignments):
                continue  # Preserve parameters, imports, and function/class definitions.
            references = {ref for a in assignments for ref in a.references}
            if not references or any(not isinstance(ref.node, cst.Name) or
                                     not set(ref.referents).issubset(assignments) for ref in references):
                continue
            nodes = {a.node for a in assignments} | {ref.node for ref in references}
            location = min((positions[n].start.line, positions[n].start.column) for n in nodes)
            candidates.append((location, name, nodes))
    if not candidates:
        return False, module.code
    candidates.sort(key=lambda item: (item[0], item[1]))
    _, _, selected = random.choice(candidates)
    replacement = generate_random_identifier(psi)
    while replacement in names:
        replacement = generate_random_identifier(psi)

    class Renamer(cst.CSTTransformer):
        def leave_Name(self, original_node, updated_node):
            return updated_node.with_changes(value=replacement) if original_node in selected else updated_node

    result = wrapper.module.visit(Renamer()).code
    return result != module.code, result


def t_unroll_whiles(module, uid=1, psi = 5):
    """Peel one iteration while preserving zero-iteration and while-else behavior."""
    tree = ast.parse(module.code)
    candidates = [node for node in ast.walk(tree) if isinstance(node, ast.While) and
                  not any(isinstance(child, (ast.Break, ast.Continue))
                          for statement in node.body for child in ast.walk(statement))]
    if not candidates:
        return False, module.code
    selected = random.choice(candidates)

    class Unroller(ast.NodeTransformer):
        def visit_While(self, node):
            if node is selected:
                return ast.copy_location(ast.If(test=copy.deepcopy(node.test),
                    body=copy.deepcopy(node.body) + [copy.deepcopy(node)],
                    orelse=copy.deepcopy(node.orelse)), node)
            return self.generic_visit(node)

    result = astor.to_source(ast.fix_missing_locations(Unroller().visit(tree)))
    return True, result







def _can_wrap_statement(node):
    # Preserve docstrings and the required placement of future imports.
    return not any(
        isinstance(statement, cst.Expr) and isinstance(statement.value, (cst.SimpleString, cst.ConcatenatedString)) or
        isinstance(statement, cst.ImportFrom) and isinstance(statement.module, cst.Name) and
        statement.module.value == '__future__'
        for statement in node.body)


def t_wrap_try_catch(module, uid=1, psi = 5):
  if len(module.body) == 0:
    return False, module.code


  class SimpleStatementVisitor(cst.CSTVisitor):
     def __init__(self):
          self.count = 0
          super().__init__()
     
     def visit_SimpleStatementLine(self, node: cst.Name) -> cst.CSTNode:
          self.count += int(_can_wrap_statement(node))
  
  class AddPrintStatements(cst.CSTTransformer):
      def __init__(self, selection):
          self.uid = uid
          self.selection = selection
          self.count = 0
          super().__init__()

      def leave_SimpleStatementLine(self, node: cst.Name, updated_node: cst.Name) -> cst.CSTNode:
          if not _can_wrap_statement(node):
              return updated_node
          self.count += 1
          if self.count == self.selection:
            

            return cst.Try(
              body= cst.IndentedBlock([updated_node]),
              handlers=[
                  cst.ExceptHandler(
                      body= cst.IndentedBlock([
                            cst.SimpleStatementLine([cst.Raise()])
                        ])
                    )
                ]

          )

          return updated_node
      
  visitor = SimpleStatementVisitor()

  module.visit(visitor)

  if visitor.count == 0:
     return False, module.code

  transformer = AddPrintStatements(random.randint(1, visitor.count))
  module = module.visit(transformer)

  return True, module.code

def t_add_dead_code(module, uid=1, psi = 5):
  if len(module.body) == 0:
    return False, module.code

  class SimpleStatementVisitor(cst.CSTVisitor):
     def __init__(self):
          self.count = 0
          super().__init__()
     
     def visit_SimpleStatementLine(self, node: cst.Name) -> cst.CSTNode:
          self.count += int(_can_wrap_statement(node))
  
  class AddPrintStatements(cst.CSTTransformer):
      def __init__(self, selection):
          self.uid = uid
          self.selection = selection
          self.count = 0
          super().__init__()

      def leave_SimpleStatementLine(self, node: cst.Name, updated_node: cst.Name) -> cst.CSTNode:
          if not _can_wrap_statement(node):
              return updated_node
          self.count += 1
          if self.count == self.selection:
            identifier = generate_random_identifier(psi)
            while re.search(r'\b' + re.escape(identifier) + r'\b', module.code):
                identifier = generate_random_identifier(psi)
            try:
              new_code = cst.parse_module(f"""{identifier} = 1 \nif {identifier} != {identifier}: \n  {generate_random_identifier(psi)} = {random.random()}""").body
            except Exception:
               return updated_node
            return cst.FlattenSentinel([*new_code, updated_node])
          return updated_node
      

  visitor = SimpleStatementVisitor()

  module.visit(visitor)

  if visitor.count == 0:
     return False, module.code



  max_retry = min(8, max(1, visitor.count))
  for _ in range(max_retry):
    selection = random.randint(1, visitor.count)
    transformer = AddPrintStatements(selection)
    new_module = module.visit(transformer)
    try:
      ast.parse(new_module.code)
      if new_module.code != module.code:
        return True, new_module.code
    except Exception:
      continue

  return False, module.code

  


def t_insert_print_statements(module, uid=1, psi = 5):
  if len(module.body) == 0:
    return False, module.code

  
  class SimpleStatementVisitor(cst.CSTVisitor):
     def __init__(self):
          self.count = 0
          super().__init__()
     
     def visit_SimpleStatementLine(self, node: cst.Name) -> cst.CSTNode:
          self.count += 1
  
  class AddPrintStatements(cst.CSTTransformer):
      def __init__(self, selection):
          self.uid = uid
          self.selection = selection
          self.count = 0
          super().__init__()

      def leave_SimpleStatementLine(self, node: cst.Name, updated_node: cst.Name) -> cst.CSTNode:
          self.count += 1
          if self.count == self.selection:
            new_code = cst.parse_module(f"print('{generate_random_identifier(psi)}')\n").body
            return cst.FlattenSentinel([updated_node, *new_code])
          return updated_node
      
  
  visitor = SimpleStatementVisitor()
  module.visit(visitor)

  if visitor.count == 0:
     return False, module.code

  
  transformer = AddPrintStatements(random.randint(1, visitor.count))
  module = module.visit(transformer)
  return True, module.code

def t_random_transform(module, uid = 1, psi = 5):
   i = random.randrange(0, 4)
   if i == 0:
      return t_insert_print_statements(module, uid, psi)
   elif i == 1:
      return t_add_dead_code(module, uid, psi)
   elif i == 2:
      j = random.randrange(0, 3)
      if j == 0:
        return t_rename_parameters(module, uid, psi)
      elif j == 1:
        return t_rename_variable_in_iterator(module, uid, psi)
      else:
        return t_rename_local_variables(module, uid, psi)

   return t_wrap_try_catch(module, uid, psi)

def t_replace_true_false(module, uid=1, psi = 5):
  class BoolVisitCounter(cst.CSTVisitor):
      def __init__(self):
          self.count = 0
          super().__init__()

      def visit_Name(self, node: cst.Name) -> cst.CSTNode:
           if node.value in {'True', 'False'}:
              self.count += 1
           

  class ReplaceTrueFalse(cst.CSTTransformer):
      def __init__(self, selection):
          self.uid = uid
          self.selection = selection
          self.count = 0
          super().__init__()

      def leave_Name(self, node: cst.Name, updated_node: cst.Name) -> cst.CSTNode:
          if node.value in {'True', 'False'}:
            self.count += 1
          if self.count == self.selection:
            if updated_node.value == 'True':
                identifier = generate_random_identifier(psi)
                expr = f"{identifier} == {identifier}"
                self.count += 1
                return cst.parse_expression(expr)

            elif updated_node.value == 'False':
              identifier = generate_random_identifier(psi)
              expr = f"{identifier} != {identifier}"
              self.count += 1
              return cst.parse_expression(expr)

          return updated_node

  visitor = BoolVisitCounter()

  module.visit(visitor)

  if visitor.count == 0:
     return False, module.code

  selection = random.randint(1, visitor.count)
  transformer = ReplaceTrueFalse(selection)

  module = module.visit(transformer)

  return True, module.code


class t_seq(object):
  def __init__(self, transforms, psi):
    self.transforms = transforms
    self.psi = psi
  def __call__(self, the_ast):
    did_change = False
    cur_ast = the_ast
    for i,t in enumerate(self.transforms):
      
      cur_ast = cst.parse_module(cur_ast)
      changed, cur_ast = t(cur_ast, i+1, self.psi) 
      
      if changed:
        did_change = True
    return did_change, cur_ast




def t_identity(module, uid = 1, psi = 5):
  return True, module.code


def perturb(og_code, int_id = None, depth = 1, samples = 1, psi = 5):
    transforms = []
    DEPTH = depth
    NUM_SAMPLES = samples

    for s in range(NUM_SAMPLES):
      the_seq = []
      for i in range(DEPTH):
        if int_id == None:
          int_id = random.randint(1, 7)
        if int_id == 0:
          the_seq.append(t_identity)
        if int_id == 1:
          the_seq.append(t_replace_true_false)
        elif int_id == 2:
          the_seq.append(t_rename_local_variables)
        elif int_id == 3:
          the_seq.append(t_add_dead_code)
        elif int_id == 4:
          the_seq.append(t_unroll_whiles)
        elif int_id == 5:
          the_seq.append(t_insert_print_statements)
        elif int_id == 6:
          the_seq.append(t_wrap_try_catch)
        elif int_id == 7:
          the_seq.append(t_random_transform)

      transforms.append(('depth-{}-sample-{}'.format(DEPTH, s+1), t_seq(the_seq, psi), the_seq))
      
    results = []
    for t_name, t_func, the_seq in transforms:
        try:
            ast.parse(og_code)
        except Exception:
            results.append({'changed': False, 't_name': t_name, 'the_seq': the_seq, 'result': og_code})
            continue
        try:
           cst.parse_module(og_code)
        except:
           og_code = astor.to_source(ast.parse(og_code))

        changed, result = t_func(og_code)
        results.append({'changed': changed, 't_name': t_name, 'the_seq': the_seq, 'result': result})
    return results


if __name__ == "__main__":
    problems = get_data()
    n = len(problems)
    keys = list(problems.keys())[:n]
    for i in range(n):
        og_code = problems[keys[i]]['prompt'] + problems[keys[i]]['canonical_solution']
        res = perturb(og_code)
        print('original code:')
        print(og_code)
        print('perturbed code 1:' + str(res[0]['the_seq']))
        print(res[0]['result'])

        




        
