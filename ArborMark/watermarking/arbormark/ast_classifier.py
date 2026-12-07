
try:
    import tree_sitter_python
    _HAS_PYTHON = True
except ImportError:
    _HAS_PYTHON = False

try:
    import tree_sitter_cpp
    _HAS_CPP = True
except ImportError:
    _HAS_CPP = False

try:
    import tree_sitter_java
    _HAS_JAVA = True
except ImportError:
    _HAS_JAVA = False

if _HAS_PYTHON or _HAS_CPP or _HAS_JAVA:
    from tree_sitter import Language, Parser








PYTHON_KEYWORDS = {
    "def", "class", "if", "elif", "else", "for", "while", "return",
    "import", "from", "try", "except", "finally", "with", "as",
    "raise", "pass", "break", "continue", "yield", "lambda",
    "global", "nonlocal", "assert", "del", "and", "or", "not",
    "is", "in", "True", "False", "None", "async", "await",
}

PYTHON_OPERATORS = {
    "+", "-", "*", "/", "%", "**", "//", "=", "==", "!=", ">", "<",
    ">=", "<=", "+=", "-=", "*=", "/=", "%=", "//=", "**=", "&", "|",
    "<<", ">>", "^", "~", ":=",
}

PYTHON_DELIMITERS = {
    "(", ")", "[", "]", "{", "}", ",", ":", ".", ";", "@", "->", "...",
}

CPP_KEYWORDS = {
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
    "break", "case", "catch", "class", "compl", "concept", "const", "consteval",
    "constexpr", "constinit", "const_cast", "continue", "co_await", "co_return",
    "co_yield", "decltype", "default", "delete", "do", "dynamic_cast",
    "else", "enum", "explicit", "export", "extern", "false", "for",
    "friend", "goto", "if", "inline", "mutable", "namespace", "new",
    "noexcept", "not", "not_eq", "nullptr", "operator", "or", "or_eq",
    "private", "protected", "public", "register", "reinterpret_cast",
    "requires", "return", "sizeof", "static", "static_assert",
    "static_cast", "struct", "switch", "template",
    "this", "thread_local", "throw", "true", "try", "typedef", "typeid",
    "typename", "union", "using", "virtual", "volatile", "while",
    "xor", "xor_eq", "override",
}

CPP_OPERATORS = {
    "+", "-", "*", "/", "%", "++", "--", "=", "==", "!=", ">", "<",
    ">=", "<=", "&&", "||", "!", "&", "|", "^", "~", "<<", ">>", "+=",
    "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", ".*", "->*",
}

CPP_DELIMITERS = {
    "(", ")", "[", "]", "{", "}", ",", ":", ".", ";", "->", "::", "...",
}


CPP_TYPE_NAMED_NODES = {
    "primitive_type", "sized_type_specifier",
}

JAVA_KEYWORDS = {
    "abstract", "assert", "break", "case", "catch", "class", "const",
    "continue", "default", "do", "else", "enum", "extends", "final",
    "finally", "for", "goto", "if", "implements", "import", "instanceof",
    "interface", "native", "new", "null", "package", "private",
    "protected", "public", "return", "static", "strictfp", "super",
    "switch", "synchronized", "this", "throw", "throws", "transient",
    "try", "void", "volatile", "while", "true", "false",
}

JAVA_OPERATORS = {
    "+", "-", "*", "/", "%", "++", "--", "=", "==", "!=", ">", "<",
    ">=", "<=", "&&", "||", "!", "&", "|", "^", "~", "<<", ">>", ">>>",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", ">>>=",
}

JAVA_DELIMITERS = {
    "(", ")", "[", "]", "{", "}", ",", ":", ".", ";", "@", "->", "::", "...",
}

JAVA_TYPE_NAMED_NODES = {
    "integral_type", "floating_point_type", "boolean_type", "void_type",
}


LANGUAGE_MAPS = {
    "python": {
        "keywords": PYTHON_KEYWORDS,
        "operators": PYTHON_OPERATORS,
        "delimiters": PYTHON_DELIMITERS,
        "type_named_nodes": set(),
    },
    "cpp": {
        "keywords": CPP_KEYWORDS,
        "operators": CPP_OPERATORS,
        "delimiters": CPP_DELIMITERS,
        "type_named_nodes": CPP_TYPE_NAMED_NODES,
    },
    "java": {
        "keywords": JAVA_KEYWORDS,
        "operators": JAVA_OPERATORS,
        "delimiters": JAVA_DELIMITERS,
        "type_named_nodes": JAVA_TYPE_NAMED_NODES,
    },
}


UNIVERSAL_FALLBACK_KEYWORDS = {
    "def", "class", "if", "else", "for", "while", "return", "import",
    "from", "try", "except", "finally", "with", "break", "continue",
    "switch", "case", "struct", "enum", "public", "private", "static",
    "void", "int", "float", "double", "bool", "char", "True", "False",
    "None", "true", "false", "null", "nullptr",
}


class TreeSitterClassifier:

    def __init__(self, language: str):
        self.language = language
        self._parser = None
        self._available = False

        lang_module_map = {
            "python": (_HAS_PYTHON, lambda: tree_sitter_python.language()),
            "cpp": (_HAS_CPP, lambda: tree_sitter_cpp.language()),
            "java": (_HAS_JAVA, lambda: tree_sitter_java.language()),
        }

        if language not in lang_module_map:
            raise ValueError(f"Unsupported ArborMark language: {language!r}")

        has_module, get_lang = lang_module_map[language]
        if not has_module:
            raise ImportError(f"ArborMark requires the tree-sitter-{language} grammar.")

        self._parser = Parser(Language(get_lang()))
        self._available = True
        self._lang_map = LANGUAGE_MAPS[language]

    @property
    def available(self) -> bool:
        return self._available

    def parse(self, source_bytes: bytes, old_tree=None):
        if not self._available:
            return None
        if old_tree is not None:
            return self._parser.parse(source_bytes, old_tree)
        return self._parser.parse(source_bytes)

    def _classify_node(self, node, token_text: str) -> str:
        if node is None:
            return "unknown"


        if node.type == "ERROR" or node.is_missing:
            stripped = token_text.strip()
            if stripped in UNIVERSAL_FALLBACK_KEYWORDS:
                return "keyword"
            return "unknown"


        if not node.is_named:
            node_type = node.type
            if node_type in self._lang_map["keywords"]:
                return "keyword"
            if node_type in self._lang_map["operators"]:
                return "operator"
            if node_type in self._lang_map["delimiters"]:
                return "delimiter"

            return "delimiter"


        named_type = node.type
        if named_type in self._lang_map["type_named_nodes"]:
            return "type_keyword"
        if named_type == "identifier":
            return "identifier"
        if named_type in ("integer", "float", "number_literal",
                          "decimal_integer_literal", "decimal_floating_point_literal",
                          "hex_integer_literal", "octal_integer_literal",
                          "binary_integer_literal", "character_literal", "char_literal",
                          "hex_floating_point_literal", "raw_string_literal"):
            return "literal"
        if named_type in ("string_content", "string_fragment",
                          "escape_sequence"):
            return "literal"
        if named_type in ("comment", "line_comment", "block_comment"):
            return "comment"
        if named_type in ("string", "string_literal", "concatenated_string",
                          "template_string"):

            return "literal"
        if named_type in ("true", "false", "none"):
            return "keyword"


        return "unknown"

    def token_node(self, source_bytes, byte_start, byte_end, tree):
        # Subword tokens can carry leading spaces that belong to no syntax node.
        segment = source_bytes[byte_start:byte_end]
        start = byte_start + len(segment) - len(segment.lstrip())
        end = byte_end - len(segment) + len(segment.rstrip())
        if start >= end:
            return None
        return tree.root_node.descendant_for_byte_range(start, end)

    @staticmethod
    def function_scope(node):
        while node is not None:
            if node.type in {
                "function_definition", "method_declaration", "constructor_declaration",
                "compact_constructor_declaration", "lambda", "lambda_expression",
            }:
                return node.type, node.start_byte
            node = node.parent
        return None

    def token_scope(self, source, start, end, tree):
        node = self.token_node(source, start, end, tree)
        scope = self.function_scope(node)
        if scope is not None or self.language == "python" or not tree.root_node.has_error:
            return scope
        # An unfinished C++ or Java body can be a single ERROR node until its
        # closing brace arrives. Close outstanding delimiters for scope lookup
        # only. The observed bytes and insertion eligibility are unchanged.
        closes = {"(": b")", "[": b"]", "{": b"}"}
        pending, nodes = [], [tree.root_node]
        while nodes:
            current = nodes.pop()
            if current.child_count:
                nodes.extend(reversed(current.children))
            elif not current.is_missing:
                if current.type in closes:
                    pending.append(closes[current.type])
                elif pending and current.type in (")", "]", "}") and current.type.encode() == pending[-1]:
                    pending.pop()
        if b"}" not in pending:
            return None
        suffix = b"".join(reversed(pending)).replace(b"}", b";}", 1)
        completed = self.parse(source + b"\n" + suffix)
        return self.function_scope(self.token_node(source, start, end, completed))

    def classify_token(self, source_bytes, token_text, byte_start, byte_end, tree=None):
        if not token_text.strip():
            return "whitespace"
        if tree is None:
            tree = self.parse(source_bytes)
        node = self.token_node(source_bytes, byte_start, byte_end, tree)
        return self._classify_node(node, token_text)

    def classify_all_tokens(self, source_bytes, token_byte_ranges, token_texts):
        tree = self.parse(source_bytes)
        return [
            self.classify_token(source_bytes, text, start, end, tree)
            for (start, end), text in zip(token_byte_ranges, token_texts)
        ]
