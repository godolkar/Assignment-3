from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text(text: str, chunk_size: int = 50, chunk_overlap: int = 10) -> dict:
    """
    Split input text into chunks using RecursiveCharacterTextSplitter.

    Args:
        text: The text to split.
        chunk_size: Maximum size of each chunk (default 50).
        chunk_overlap: Overlap between consecutive chunks (default 10).

    Returns:
        A dict with the list of chunks and total chunk count.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_text(text)
    return {
        "chunks": chunks,
        "total_chunks": len(chunks),
    }
