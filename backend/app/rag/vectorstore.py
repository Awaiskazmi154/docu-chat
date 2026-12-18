"""STEP 3 + 4 — EMBED and STORE (the vector database does both)

A vector database stores each chunk's text, metadata and embedding vector, and
finds the chunks whose vectors are closest to the question's vector
(nearest-neighbour search).

Here the DATABASE creates the embeddings: Weaviate Cloud runs Weaviate Embeddings
(a Snowflake Arctic model) on its own servers. Our backend therefore needs no
embedding library, no PyTorch, and no local disk, which makes it a good fit for
serverless hosting such as Vercel.

You send plain text in, you send a plain-text question in, and you get the
closest chunks back.
"""

import uuid
from collections import Counter

from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableLambda

from app.config import get_settings

METADATA_FIELDS = ("source_name", "page", "chunk_index")


def _to_uuid(chunk_id: str) -> str:
    """Weaviate needs UUID object IDs, so turn "file.md::3" into one.

    uuid5 is deterministic: the same chunk always gets the same UUID.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _clean_metadata(meta: dict) -> dict:
    """Keep only simple values (str/int) our schema knows about."""
    return {k: meta[k] for k in METADATA_FIELDS if meta.get(k) is not None}


class WeaviateBackend:
    name = "weaviate"

    # Stored on the collection so we can tell it was created by this version of the code
    # (server-side embeddings) and not by an older one (vectors computed locally).
    MARKER = "docuchat: weaviate-embeddings"

    def __init__(self) -> None:
        import weaviate
        from weaviate.classes.init import Auth

        settings = get_settings()
        if not settings.weaviate_url or not settings.weaviate_api_key:
            raise RuntimeError(
                "WEAVIATE_URL / WEAVIATE_API_KEY are not set. "
                "Copy them from your cluster in console.weaviate.cloud into backend/.env"
            )

        # The console shows the URL as a bare hostname or with https://; accept both.
        host = (
            settings.weaviate_url.strip()
            .removeprefix("https://")
            .removeprefix("http://")
            .rstrip("/")
        )
        # Weaviate collection names must start with a capital letter.
        name = settings.collection_name
        self.collection_name = name[:1].upper() + name[1:]
        self._embedding_model = settings.weaviate_embedding_model
        self._problem: str | None = None

        self.client = weaviate.connect_to_weaviate_cloud(
            cluster_url=host,
            auth_credentials=Auth.api_key(settings.weaviate_api_key),
        )
        try:
            self._ensure_collection()
            self.collection = self.client.collections.get(self.collection_name)
        except Exception:
            self.client.close()
            raise

    def _ensure_collection(self) -> None:
        from weaviate.classes.config import Configure, DataType, Property, Tokenization

        if self.client.collections.exists(self.collection_name):
            description = self.client.collections.get(self.collection_name).config.get().description
            if description != self.MARKER:
                # Don't delete someone's data automatically; explain how to fix it instead.
                self._problem = (
                    f"The Weaviate collection '{self.collection_name}' was created by an older "
                    "version of this project (vectors computed on your machine), so it has no "
                    "server-side embedding model. Clear it with:  python -m app.cli reset --yes  "
                    "(free Weaviate plans allow only one collection)."
                )
            return

        self.client.collections.create(
            name=self.collection_name,
            description=self.MARKER,
            # Weaviate Embeddings: Weaviate turns the "text" property into a vector on
            # import, and turns the question into a vector at query time.
            # Only "text" is embedded, not the file name. Default distance is cosine.
            vector_config=Configure.Vectors.text2vec_weaviate(
                model=self._embedding_model,
                source_properties=["text"],
            ),
            properties=[
                Property(name="text", data_type=DataType.TEXT),
                # FIELD tokenization = exact whole-value match. With the default word
                # tokenization, filtering on "a.md" could also match "a_b.md" and delete
                # the wrong file's chunks.
                Property(
                    name="source_name",
                    data_type=DataType.TEXT,
                    tokenization=Tokenization.FIELD,
                ),
                Property(name="page", data_type=DataType.INT),
                Property(name="chunk_index", data_type=DataType.INT),
            ],
        )

    def _ready(self) -> None:
        if self._problem:
            raise RuntimeError(self._problem)

    def add(self, chunks: list[Document], ids: list[str]) -> None:
        """Embed and store chunks. Same id = overwrite."""
        from weaviate.classes.data import DataObject

        self._ready()
        objects = [
            DataObject(
                properties={"text": c.page_content, **_clean_metadata(c.metadata)},
                uuid=_to_uuid(i),
            )
            for c, i in zip(chunks, ids)
        ]
        result = self.collection.data.insert_many(objects)
        if result.has_errors:
            first = next(iter(result.errors.values()))
            raise RuntimeError(f"Weaviate import failed: {first.message}")

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """k most similar chunks with a similarity score (higher = more similar)."""
        from weaviate.classes.query import MetadataQuery

        self._ready()
        # near_text: Weaviate embeds the query with the same model, then finds nearest vectors.
        response = self.collection.query.near_text(
            query=query,
            limit=k,
            return_metadata=MetadataQuery(distance=True),
        )
        results = []
        for obj in response.objects:
            props = obj.properties or {}
            distance = obj.metadata.distance if obj.metadata else None
            score = 1.0 - float(distance) if distance is not None else 0.0
            results.append(
                (
                    Document(
                        page_content=props.get("text", ""),
                        metadata=_clean_metadata(props),
                    ),
                    score,
                )
            )
        return results

    def list_documents(self) -> dict[str, int]:
        """{source file name: number of chunks}"""
        self._ready()
        counts: Counter = Counter()
        # Streams every object, fetching only the file-name field (fine at demo scale).
        for obj in self.collection.iterator(return_properties=["source_name"]):
            source = (obj.properties or {}).get("source_name")
            if source:
                counts[source] += 1
        return dict(counts)

    def delete_document(self, name: str) -> int:
        """Delete all chunks of one file. Returns how many were removed."""
        from weaviate.classes.query import Filter

        self._ready()
        result = self.collection.data.delete_many(
            where=Filter.by_property("source_name").equal(name)
        )
        return int(result.successful)

    def is_empty(self) -> bool:
        self._ready()
        total = self.collection.aggregate.over_all(total_count=True).total_count
        return (total or 0) == 0

    def reset(self) -> None:
        """Delete ALL indexed data in this store."""
        self.client.collections.delete(self.collection_name)
        self._problem = None
        self._ensure_collection()
        self.collection = self.client.collections.get(self.collection_name)

    def close(self) -> None:
        """Release the connection on shutdown."""
        self.client.close()

    def retriever(self, k: int) -> Runnable:
        """A LangChain 'retriever': question string in -> list of Documents out.

        Any Runnable with that shape can sit at the start of the RAG chain.
        """
        return RunnableLambda(
            lambda query: [doc for doc, _ in self.search(query, k)]
        ).with_config(run_name="retriever")


def get_backend() -> WeaviateBackend:
    return WeaviateBackend()
