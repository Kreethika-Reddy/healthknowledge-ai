"""Phase 1 environment check: confirms core libraries import and work."""
import sys

def check(name, fn):
    try:
        result = fn()
        print(f"[OK]   {name}: {result}")
    except Exception as e:
        print(f"[FAIL] {name}: {e}")

print(f"Python: {sys.version.split()[0]}\n")

check("numpy", lambda: __import__("numpy").__version__)
check("pandas", lambda: __import__("pandas").__version__)
check("scikit-learn", lambda: __import__("sklearn").__version__)
check("torch", lambda: __import__("torch").__version__)
check("CUDA available", lambda: __import__("torch").cuda.is_available())
check("transformers", lambda: __import__("transformers").__version__)
check("chromadb", lambda: __import__("chromadb").__version__)

def embed_test():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    vec = model.encode("What are the symptoms of diabetes?")
    return f"embedding dimension = {len(vec)}"

check("sentence-transformers (downloads a ~90MB model on first run)", embed_test)