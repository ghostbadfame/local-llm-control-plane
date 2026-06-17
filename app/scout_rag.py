import argparse
import ast
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


SUPPORTED_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".go",
    ".rs",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
}

IGNORED_DIRECTORIES = {
    ".git",
    ".hg",
    ".idea",
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".next",
    ".turbo",
    "node_modules",
    "dist",
    "build",
    "__pycache__",
}

GENERIC_DECLARATION_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    ".js": [
        re.compile(r"^\s*(export\s+)?(async\s+)?function\s+([A-Za-z_]\w*)"),
        re.compile(
            r"^\s*(export\s+)?(const|let|var)\s+([A-Za-z_]\w*)\s*=\s*(async\s*)?\("
        ),
        re.compile(r"^\s*(export\s+)?class\s+([A-Za-z_]\w*)"),
    ],
    ".jsx": [
        re.compile(r"^\s*(export\s+)?(async\s+)?function\s+([A-Za-z_]\w*)"),
        re.compile(
            r"^\s*(export\s+)?(const|let|var)\s+([A-Za-z_]\w*)\s*=\s*(async\s*)?\("
        ),
        re.compile(r"^\s*(export\s+)?class\s+([A-Za-z_]\w*)"),
    ],
    ".ts": [
        re.compile(r"^\s*(export\s+)?(async\s+)?function\s+([A-Za-z_]\w*)"),
        re.compile(
            r"^\s*(export\s+)?(const|let|var)\s+([A-Za-z_]\w*)\s*=\s*(async\s*)?\("
        ),
        re.compile(r"^\s*(export\s+)?class\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*(export\s+)?interface\s+([A-Za-z_]\w*)"),
    ],
    ".tsx": [
        re.compile(r"^\s*(export\s+)?(async\s+)?function\s+([A-Za-z_]\w*)"),
        re.compile(
            r"^\s*(export\s+)?(const|let|var)\s+([A-Za-z_]\w*)\s*=\s*(async\s*)?\("
        ),
        re.compile(r"^\s*(export\s+)?class\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*(export\s+)?interface\s+([A-Za-z_]\w*)"),
    ],
    ".java": [
        re.compile(r"^\s*(public|protected|private)?\s*(abstract\s+)?class\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*(public|protected|private)?\s*interface\s+([A-Za-z_]\w*)"),
        re.compile(
            r"^\s*(public|protected|private)?\s*(static\s+)?[\w<>\[\], ?]+\s+([A-Za-z_]\w*)\s*\("
        ),
    ],
    ".go": [
        re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+struct\b"),
        re.compile(r"^\s*func\s+(\([^)]+\)\s*)?([A-Za-z_]\w*)\s*\("),
    ],
    ".rs": [
        re.compile(r"^\s*(pub\s+)?struct\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*(pub\s+)?enum\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*(pub\s+)?fn\s+([A-Za-z_]\w*)\s*\("),
        re.compile(r"^\s*impl(\s*<[^>]+>)?\s+([A-Za-z_]\w*)"),
    ],
    ".c": [
        re.compile(r"^\s*(typedef\s+)?struct\s+([A-Za-z_]\w*)?"),
        re.compile(r"^\s*[\w\*\s]+\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*\{"),
    ],
    ".cc": [
        re.compile(r"^\s*(template\s*<[^>]+>\s*)?(class|struct)\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*[\w:\<\>\*\&\s]+\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*(const)?\s*\{"),
    ],
    ".cpp": [
        re.compile(r"^\s*(template\s*<[^>]+>\s*)?(class|struct)\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*[\w:\<\>\*\&\s]+\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*(const)?\s*\{"),
    ],
    ".h": [
        re.compile(r"^\s*(typedef\s+)?struct\s+([A-Za-z_]\w*)?"),
        re.compile(r"^\s*[\w\*\s]+\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*;"),
    ],
    ".hpp": [
        re.compile(r"^\s*(template\s*<[^>]+>\s*)?(class|struct)\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*[\w:\<\>\*\&\s]+\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*(const)?\s*[;{]"),
    ],
}


@dataclass(frozen=True)
class CodeChunk:
    content: str
    symbol: str
    chunk_type: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class SearchHit:
    path: str
    symbol: str
    chunk_type: str
    score: float
    start_line: int
    end_line: int
    snippet: str

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "symbol": self.symbol,
            "chunk_type": self.chunk_type,
            "score": self.score,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "snippet": self.snippet,
        }


class CodeAwareChunker:
    def chunk_file(self, path: Path) -> list[CodeChunk]:
        source = path.read_text(encoding="utf-8", errors="ignore")
        if not source.strip():
            return []

        if path.suffix == ".py":
            chunks = self._chunk_python(source)
        else:
            chunks = self._chunk_generic(source, path.suffix)

        return chunks or [
            CodeChunk(
                content=source,
                symbol=path.stem,
                chunk_type="file",
                start_line=1,
                end_line=len(source.splitlines()) or 1,
            )
        ]

    def _chunk_python(self, source: str) -> list[CodeChunk]:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []

        lines = source.splitlines()
        chunks: list[CodeChunk] = []
        definitions = self._collect_python_definitions(tree.body)

        if definitions and definitions[0][0].lineno > 1:
            preamble = self._slice_lines(lines, 1, definitions[0][0].lineno - 1)
            if preamble.strip():
                chunks.append(
                    CodeChunk(
                        content=preamble,
                        symbol="module_preamble",
                        chunk_type="module",
                        start_line=1,
                        end_line=definitions[0][0].lineno - 1,
                    )
                )

        for node, qualified_name, chunk_type in definitions:
            end_lineno = getattr(node, "end_lineno", node.lineno)
            if end_lineno is None:
                end_lineno = node.lineno
            content = self._slice_lines(lines, node.lineno, end_lineno)
            chunks.append(
                CodeChunk(
                    content=content,
                    symbol=qualified_name,
                    chunk_type=chunk_type,
                    start_line=node.lineno,
                    end_line=end_lineno,
                )
            )

        return chunks

    def _collect_python_definitions(
        self,
        nodes: list[ast.stmt],
        parent_name: str | None = None,
    ) -> list[tuple[ast.AST, str, str]]:
        definitions: list[tuple[ast.AST, str, str]] = []
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                qualified_name = self._qualified_name(parent_name, node.name)
                definitions.append((node, qualified_name, "class"))
                definitions.extend(
                    self._collect_python_definitions(node.body, parent_name=qualified_name)
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualified_name = self._qualified_name(parent_name, node.name)
                definitions.append((node, qualified_name, "function"))
                definitions.extend(
                    self._collect_python_definitions(node.body, parent_name=qualified_name)
                )
        return definitions

    def _qualified_name(self, parent_name: str | None, symbol: str) -> str:
        if not parent_name:
            return symbol
        return f"{parent_name}.{symbol}"

    def _chunk_generic(self, source: str, suffix: str) -> list[CodeChunk]:
        lines = source.splitlines()
        patterns = GENERIC_DECLARATION_PATTERNS.get(suffix, [])
        if not patterns:
            return []

        matches: list[tuple[int, str, str]] = []
        for index, line in enumerate(lines, start=1):
            for pattern in patterns:
                match = pattern.match(line)
                if match:
                    symbol = self._extract_symbol(match)
                    chunk_type = self._infer_chunk_type(line)
                    matches.append((index, symbol, chunk_type))
                    break

        if not matches:
            return []

        chunks: list[CodeChunk] = []
        if matches[0][0] > 1:
            header = self._slice_lines(lines, 1, matches[0][0] - 1)
            if header.strip():
                chunks.append(
                    CodeChunk(
                        content=header,
                        symbol="file_header",
                        chunk_type="module",
                        start_line=1,
                        end_line=matches[0][0] - 1,
                    )
                )

        for index, (start_line, symbol, chunk_type) in enumerate(matches):
            next_start = matches[index + 1][0] - 1 if index + 1 < len(matches) else len(lines)
            content = self._slice_lines(lines, start_line, next_start)
            chunks.append(
                CodeChunk(
                    content=content,
                    symbol=symbol,
                    chunk_type=chunk_type,
                    start_line=start_line,
                    end_line=next_start,
                )
            )

        return chunks

    def _extract_symbol(self, match: re.Match[str]) -> str:
        groups = [group for group in match.groups() if group and re.search(r"[A-Za-z_]", group)]
        return groups[-1].strip() if groups else "anonymous_symbol"

    def _infer_chunk_type(self, line: str) -> str:
        normalized = line.strip().lower()
        if "class " in normalized or normalized.startswith("interface ") or " struct " in f" {normalized} ":
            return "class"
        return "function"

    def _slice_lines(self, lines: list[str], start_line: int, end_line: int) -> str:
        return "\n".join(lines[start_line - 1 : end_line]).strip("\n")


class ScoutCodeRAG:
    def __init__(
        self,
        code_dir: str | Path,
        persist_dir: str | Path = ".chroma/scout",
        collection_name: str = "scout_code",
        embedding_model: str = "nomic-embed-text",
        ollama_base_url: str | None = None,
    ) -> None:
        self.code_dir = Path(code_dir).resolve()
        self.persist_dir = Path(persist_dir).resolve()
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.ollama_base_url = ollama_base_url or os.getenv(
            "OLLAMA_BASE_URL",
            "http://127.0.0.1:11434",
        )
        self.chunker = CodeAwareChunker()
        self.embeddings = OllamaEmbeddings(
            model=self.embedding_model,
            base_url=self.ollama_base_url,
        )
        chroma_host = os.getenv("CHROMA_HOST")
        if chroma_host:
            chroma_port = int(os.getenv("CHROMA_PORT", "8000"))
            self.client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
        else:
            self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.vector_store = self._build_vector_store()

    def index_codebase(self, reset: bool = False) -> int:
        if reset:
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                pass
            self.vector_store = self._build_vector_store()

        documents = self._load_documents()
        if not documents:
            return 0

        ids = [self._document_id(document) for document in documents]
        self.vector_store.add_documents(documents=documents, ids=ids)
        return len(documents)

    def search(
        self,
        query: str,
        k: int = 5,
        extension: str | None = None,
    ) -> list[SearchHit]:
        filters = {"extension": extension} if extension else None
        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
            filter=filters,
        )
        return [
            SearchHit(
                path=document.metadata["path"],
                symbol=document.metadata["symbol"],
                chunk_type=document.metadata["chunk_type"],
                score=float(score),
                start_line=int(document.metadata["start_line"]),
                end_line=int(document.metadata["end_line"]),
                snippet=document.page_content,
            )
            for document, score in results
        ]

    def search_as_json(
        self,
        query: str,
        k: int = 5,
        extension: str | None = None,
    ) -> str:
        return json.dumps(
            [hit.to_dict() for hit in self.search(query=query, k=k, extension=extension)],
            indent=2,
        )

    def _build_vector_store(self) -> Chroma:
        return Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
        )

    def _load_documents(self) -> list[Document]:
        documents: list[Document] = []
        for path in self._iter_code_files():
            relative_path = path.relative_to(self.code_dir).as_posix()
            for chunk in self.chunker.chunk_file(path):
                documents.append(
                    Document(
                        page_content=chunk.content,
                        metadata={
                            "path": relative_path,
                            "extension": path.suffix,
                            "symbol": chunk.symbol,
                            "chunk_type": chunk.chunk_type,
                            "start_line": chunk.start_line,
                            "end_line": chunk.end_line,
                        },
                    )
                )
        return documents

    def _iter_code_files(self) -> list[Path]:
        files: list[Path] = []
        for path in self.code_dir.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix not in SUPPORTED_EXTENSIONS:
                continue
            if any(part in IGNORED_DIRECTORIES for part in path.parts):
                continue
            files.append(path)
        return sorted(files)

    def _document_id(self, document: Document) -> str:
        path = str(document.metadata["path"])
        start_line = str(document.metadata["start_line"])
        end_line = str(document.metadata["end_line"])
        digest = hashlib.sha256(document.page_content.encode("utf-8")).hexdigest()[:16]
        return f"{path}:{start_line}:{end_line}:{digest}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Index and search a local codebase with ChromaDB for the Scout agent."
    )
    parser.add_argument(
        "--code-dir",
        default=".",
        help="Local code directory to index.",
    )
    parser.add_argument(
        "--persist-dir",
        default=".chroma/scout",
        help="Directory used by ChromaDB for persistence.",
    )
    parser.add_argument(
        "--collection-name",
        default="scout_code",
        help="Chroma collection name.",
    )
    parser.add_argument(
        "--embedding-model",
        default="nomic-embed-text",
        help="Local Ollama embedding model name.",
    )
    parser.add_argument(
        "--ollama-base-url",
        default=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        help="Base URL for the local Ollama server.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index the target code directory.")
    index_parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and rebuild the Chroma collection before indexing.",
    )

    search_parser = subparsers.add_parser("search", help="Search indexed code snippets.")
    search_parser.add_argument("--query", required=True, help="Search query for the Scout agent.")
    search_parser.add_argument("--k", type=int, default=5, help="Number of results to return.")
    search_parser.add_argument(
        "--extension",
        default=None,
        help="Optional exact file extension filter, for example .py or .ts.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    rag = ScoutCodeRAG(
        code_dir=args.code_dir,
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        ollama_base_url=args.ollama_base_url,
    )

    if args.command == "index":
        indexed = rag.index_codebase(reset=args.reset)
        print(f"Indexed {indexed} code chunks into '{args.collection_name}'.")
        return

    if args.command == "search":
        print(rag.search_as_json(query=args.query, k=args.k, extension=args.extension))


if __name__ == "__main__":
    main()
